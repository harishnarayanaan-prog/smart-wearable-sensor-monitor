"""Tests for wearmon.api: endpoints, status codes, WS, concurrency, simulated source, safety."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from wearmon.api import create_app
from wearmon.protocol import PacketType, TelemetryPacket, TLVRecord, TLVType, encode_packet


def _make_packet(device_id: int = 1001, seq: int = 1, ts_ms: int = 1000, hr: float = 72.0) -> bytes:
    return encode_packet(
        TelemetryPacket(
            device_id=device_id,
            seq=seq,
            timestamp_ms=ts_ms,
            packet_type=PacketType.TELEMETRY,
            records=(
                TLVRecord(TLVType.ACCEL_XYZ, (0.1, 0.2, 9.81)),
                TLVRecord(TLVType.GYRO_XYZ, (0.5, -0.5, 0.1)),
                TLVRecord(TLVType.HEART_RATE, hr),
                TLVRecord(TLVType.SKIN_TEMP, 36.4),
                TLVRecord(TLVType.BATTERY, 90),
                TLVRecord(TLVType.STATUS_FLAGS, 0),
            ),
        )
    )


def test_api_health_and_disclaimer() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "simulated"
    assert "Not a medical device" in body["disclaimer"]


def test_ingest_errors_and_404_409() -> None:
    app = create_app(db_path=":memory:", max_ingest_bytes=128)
    client = TestClient(app)

    # Oversized -> 413
    r_big = client.post("/api/ingest", content=b"A" * 200)
    assert r_big.status_code == 413

    # Malformed -> 422
    r_bad = client.post("/api/ingest", content=b"BAD_BYTES")
    assert r_bad.status_code == 422

    # Missing device -> 404
    assert client.get("/api/devices/9999/telemetry").status_code == 404
    assert client.get("/api/devices/9999/alerts").status_code == 404
    assert client.get("/api/devices/9999/link-stats").status_code == 404
    assert client.post("/api/alerts/no-such-alert/ack").status_code == 404


def test_ingest_telemetry_alerts_ack_and_ws() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    # Trigger HR_HIGH alert (debounce=3, >=140)
    for seq in range(1, 5):
        r = client.post(
            "/api/ingest", content=_make_packet(1001, seq=seq, ts_ms=seq * 1000, hr=155.0)
        )
        assert r.status_code == 200
        assert r.json()["source"] == "simulated"

    devs = client.get("/api/devices").json()
    assert devs["source"] == "simulated"
    assert len(devs["devices"]) == 1

    tel = client.get("/api/devices/1001/telemetry").json()
    assert tel["source"] == "simulated"
    assert len(tel["telemetry"]) == 4

    stats = client.get("/api/devices/1001/link-stats").json()
    assert stats["source"] == "simulated"
    assert stats["link_stats"]["packets_received"] == 4

    alerts_resp = client.get("/api/devices/1001/alerts").json()
    assert alerts_resp["source"] == "simulated"
    assert len(alerts_resp["alerts"]) == 1
    alert_id = alerts_resp["alerts"][0]["alert_id"]

    ack1 = client.post(f"/api/alerts/{alert_id}/ack", json={"ack_by": "tester"})
    assert ack1.status_code == 200
    assert ack1.json()["source"] == "simulated"
    assert ack1.json()["alert"]["acknowledged"] is True

    # Second ack -> 409 conflict
    ack2 = client.post(f"/api/alerts/{alert_id}/ack")
    assert ack2.status_code == 409

    with client.websocket_connect("/ws/telemetry") as ws:
        hello = ws.receive_json()
        assert hello["source"] == "simulated"
        assert hello["type"] == "connected"


def test_concurrent_ingest_multiple_devices() -> None:
    app = create_app(db_path=":memory:")
    client = TestClient(app)

    def send_batch(dev_id: int) -> None:
        for seq in range(10):
            r = client.post("/api/ingest", content=_make_packet(dev_id, seq=seq, ts_ms=seq * 100))
            assert r.status_code == 200

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(send_batch, [1001, 1002, 1003, 1004]))

    devs = client.get("/api/devices").json()["devices"]
    assert len(devs) == 4
