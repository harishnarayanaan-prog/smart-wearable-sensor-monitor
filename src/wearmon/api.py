"""FastAPI backend for simulated wearable telemetry, storage, alerts, and WebSocket streaming."""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import threading
from collections import deque
from dataclasses import asdict
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from wearmon import DISCLAIMER, __version__
from wearmon.alerts import DEFAULT_BATTERY_LOW_RULE, DEFAULT_HR_HIGH_RULE, AlertEngine, Severity
from wearmon.dsp import detect_falls
from wearmon.protocol import ProtocolError, SequenceTracker, TelemetryPacket, TLVType, decode_packet
from wearmon.storage import TelemetryRow, WearableStorage


class AckRequest(BaseModel):
    ack_by: str = Field(default="operator", min_length=1, max_length=64)


class DeviceState:
    """Thread-safe per-device rolling buffer for real-time activity and fall checks."""

    def __init__(self, maxlen: int = 250) -> None:
        self.tracker = SequenceTracker()
        self.accel_buf: deque[tuple[float, float, float]] = deque(maxlen=maxlen)
        self.gyro_buf: deque[tuple[float, float, float]] = deque(maxlen=maxlen)
        self.hr_buf: deque[float] = deque(maxlen=maxlen)


class MonitorService:
    """Thread-safe coordinator for decoding, DSP, alerts, storage, and WS subscribers."""

    def __init__(self, db_path: str = ":memory:", max_ingest_bytes: int = 65536) -> None:
        self.storage = WearableStorage(db_path=db_path)
        self.alerts = AlertEngine()
        self.max_ingest_bytes = max_ingest_bytes
        self._lock = threading.Lock()
        self._devices: dict[int, DeviceState] = {}
        self._ws_clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _infer_activity(self, accel_buf: deque[tuple[float, float, float]], hr: float) -> str:
        if len(accel_buf) < 10:
            return "sitting" if hr < 90 else "walking"
        arr = np.asarray(accel_buf, dtype=np.float64)
        mags = np.linalg.norm(arr[-50:], axis=1)
        std = float(np.std(mags))
        if std < 0.08:
            return "sleeping"
        if std < 0.55:
            return "sitting"
        if std < 2.8:
            return "walking"
        return "running"

    def ingest_bytes(self, raw: bytes) -> dict[str, Any]:
        if len(raw) > self.max_ingest_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Payload size {len(raw)} exceeds limit {self.max_ingest_bytes}",
            )

        decoded = decode_packet(raw)
        if isinstance(decoded, ProtocolError):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": str(decoded.code),
                    "message": decoded.message,
                    "source": "simulated",
                },
            )

        assert isinstance(decoded, TelemetryPacket)
        ax = ay = az = gx = gy = gz = 0.0
        hr = 0.0
        temp = 36.5
        battery = 100
        status_flags = 0

        for rec in decoded.records:
            if rec.tlv_type == TLVType.ACCEL_XYZ:
                ax, ay, az = rec.value  # type: ignore[misc]
            elif rec.tlv_type == TLVType.GYRO_XYZ:
                gx, gy, gz = rec.value  # type: ignore[misc]
            elif rec.tlv_type == TLVType.HEART_RATE:
                hr = float(rec.value)  # type: ignore[arg-type]
            elif rec.tlv_type == TLVType.SKIN_TEMP:
                temp = float(rec.value)  # type: ignore[arg-type]
            elif rec.tlv_type == TLVType.BATTERY:
                battery = int(rec.value)  # type: ignore[arg-type]
            elif rec.tlv_type == TLVType.STATUS_FLAGS:
                status_flags = int(rec.value)  # type: ignore[arg-type]

        if any(math.isnan(v) or math.isinf(v) for v in (ax, ay, az, gx, gy, gz, hr, temp)):
            raise HTTPException(status_code=422, detail="Non-finite sensor value in packet")

        raised_alerts: list[dict[str, Any]] = []
        with self._lock:
            dev = self._devices.setdefault(decoded.device_id, DeviceState())
            seq_status = dev.tracker.observe(decoded.seq)
            self.storage.record_link_event(
                decoded.device_id,
                received=1,
                seq_gap=1 if seq_status.status == "gap" else 0,
                missed=seq_status.missed_count,
                duplicate=1 if seq_status.status == "duplicate" else 0,
                reordered=1 if seq_status.status == "reordered" else 0,
            )

            dev.accel_buf.append((ax, ay, az))
            dev.gyro_buf.append((gx, gy, gz))
            dev.hr_buf.append(hr)
            activity = self._infer_activity(dev.accel_buf, hr)

            row = TelemetryRow(
                device_id=decoded.device_id,
                seq=decoded.seq,
                timestamp_ms=decoded.timestamp_ms,
                accel_x=ax,
                accel_y=ay,
                accel_z=az,
                gyro_x=gx,
                gyro_y=gy,
                gyro_z=gz,
                heart_rate=hr,
                skin_temp=temp,
                battery=battery,
                status_flags=status_flags,
                activity=activity,
            )
            self.storage.insert_telemetry(row)

            hr_alert = self.alerts.evaluate_metric(
                decoded.device_id,
                DEFAULT_HR_HIGH_RULE,
                hr,
                decoded.timestamp_ms,
                f"Simulated high heart rate: {hr:.1f} bpm",
            )
            if hr_alert:
                self.storage.upsert_alert(hr_alert)
                raised_alerts.append(asdict(hr_alert))

            bat_alert = self.alerts.evaluate_metric(
                decoded.device_id,
                DEFAULT_BATTERY_LOW_RULE,
                float(battery),
                decoded.timestamp_ms,
                f"Simulated low battery: {battery}%",
            )
            if bat_alert:
                self.storage.upsert_alert(bat_alert)
                raised_alerts.append(asdict(bat_alert))

            if len(dev.accel_buf) >= 120:
                acc_arr = np.asarray(dev.accel_buf, dtype=np.float64)
                gyro_arr = np.asarray(dev.gyro_buf, dtype=np.float64)
                falls = detect_falls(acc_arr[-120:], gyro_arr[-120:], fs=50.0)
                if falls:
                    fall_alert = self.alerts.raise_event_alert(
                        decoded.device_id,
                        "FALL_DETECTED",
                        Severity.CRITICAL,
                        "Simulated fall impact + post-fall stillness detected",
                        event_time_ms=decoded.timestamp_ms,
                        raised_time_ms=decoded.timestamp_ms,
                        cooldown_ms=5000,
                    )
                    if fall_alert:
                        self.storage.upsert_alert(fall_alert)
                        raised_alerts.append(asdict(fall_alert))

        event_payload = {
            "source": "simulated",
            "type": "telemetry",
            "telemetry": asdict(row),
            "seq_status": seq_status.status,
            "alerts": raised_alerts,
        }
        self._schedule_broadcast(event_payload)

        return {
            "source": "simulated",
            "status": "accepted",
            "device_id": decoded.device_id,
            "seq": decoded.seq,
            "seq_status": seq_status.status,
            "activity": activity,
            "alerts_raised": len(raised_alerts),
        }

    def _schedule_broadcast(self, payload: dict[str, Any]) -> None:
        if self._loop and self._ws_clients:
            for ws in list(self._ws_clients):
                with contextlib.suppress(RuntimeError):
                    asyncio.run_coroutine_threadsafe(ws.send_json(payload), self._loop)


def create_app(db_path: str | None = None, max_ingest_bytes: int | None = None) -> FastAPI:
    resolved_db = db_path or os.getenv("WEARMON_DB_PATH", ":memory:")
    resolved_max = max_ingest_bytes or int(os.getenv("WEARMON_MAX_INGEST_BYTES", "65536"))
    cors_env = os.getenv("WEARMON_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    allowed_origins = [o.strip() for o in cors_env.split(",") if o.strip()]

    service = MonitorService(db_path=resolved_db, max_ingest_bytes=resolved_max)
    app = FastAPI(
        title="Smart Wearable Sensor Monitor (Simulated)",
        version=__version__,
        description=DISCLAIMER,
    )
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "source": "simulated",
            "disclaimer": DISCLAIMER,
        }

    @app.post("/api/ingest")
    async def ingest(request: Request) -> dict[str, Any]:
        service.set_loop(asyncio.get_running_loop())
        raw = await request.body()
        return service.ingest_bytes(raw)

    @app.get("/api/devices")
    async def list_devices() -> dict[str, Any]:
        return {
            "source": "simulated",
            "disclaimer": DISCLAIMER,
            "devices": service.storage.list_devices(),
        }

    @app.get("/api/devices/{device_id}/telemetry")
    async def get_device_telemetry(device_id: int, limit: int = 200) -> dict[str, Any]:
        if not service.storage.device_exists(device_id):
            raise HTTPException(status_code=404, detail=f"Device {device_id} not found")
        bounded = max(1, min(limit, 2000))
        return {
            "source": "simulated",
            "device_id": device_id,
            "telemetry": service.storage.get_telemetry(device_id, limit=bounded),
        }

    @app.get("/api/devices/{device_id}/alerts")
    async def get_device_alerts(device_id: int) -> dict[str, Any]:
        if not service.storage.device_exists(device_id):
            raise HTTPException(status_code=404, detail=f"Device {device_id} not found")
        return {
            "source": "simulated",
            "device_id": device_id,
            "alerts": service.storage.list_alerts(device_id=device_id),
        }

    @app.post("/api/alerts/{alert_id}/ack")
    async def ack_alert(alert_id: str, body: AckRequest | None = None) -> dict[str, Any]:
        existing = service.storage.get_alert(alert_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        if existing.acknowledged:
            raise HTTPException(status_code=409, detail=f"Alert {alert_id} already acknowledged")
        ack_by = body.ack_by if body else "operator"
        updated = service.alerts.acknowledge(
            alert_id, ack_time_ms=existing.raised_time_ms + 1, ack_by=ack_by
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
        service.storage.upsert_alert(updated)
        return {"source": "simulated", "alert": asdict(updated)}

    @app.get("/api/devices/{device_id}/link-stats")
    async def get_link_stats(device_id: int) -> dict[str, Any]:
        stats = service.storage.get_link_stats(device_id)
        if stats is None:
            raise HTTPException(status_code=404, detail=f"Device {device_id} not found")
        return {"source": "simulated", "device_id": device_id, "link_stats": stats}

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        service.set_loop(asyncio.get_running_loop())
        service._ws_clients.add(websocket)
        await websocket.send_json(
            {"source": "simulated", "type": "connected", "disclaimer": DISCLAIMER}
        )
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            service._ws_clients.discard(websocket)

    return app


app = create_app()
