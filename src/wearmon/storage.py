"""Thread-safe SQLite storage for simulated wearable devices, telemetry, alerts, and link stats."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wearmon.alerts import Alert, Severity


@dataclass(frozen=True, slots=True)
class TelemetryRow:
    device_id: int
    seq: int
    timestamp_ms: int
    accel_x: float
    accel_y: float
    accel_z: float
    gyro_x: float
    gyro_y: float
    gyro_z: float
    heart_rate: float
    skin_temp: float
    battery: int
    status_flags: int
    activity: str


class WearableStorage:
    """Thread-safe SQLite persistence layer."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    device_id INTEGER PRIMARY KEY,
                    last_seq INTEGER NOT NULL,
                    last_seen_ms INTEGER NOT NULL,
                    battery INTEGER NOT NULL,
                    activity TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id INTEGER NOT NULL,
                    seq INTEGER NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    accel_x REAL NOT NULL,
                    accel_y REAL NOT NULL,
                    accel_z REAL NOT NULL,
                    gyro_x REAL NOT NULL,
                    gyro_y REAL NOT NULL,
                    gyro_z REAL NOT NULL,
                    heart_rate REAL NOT NULL,
                    skin_temp REAL NOT NULL,
                    battery INTEGER NOT NULL,
                    status_flags INTEGER NOT NULL,
                    activity TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_telemetry_dev_ts
                    ON telemetry(device_id, timestamp_ms);
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    device_id INTEGER NOT NULL,
                    rule_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    event_time_ms INTEGER NOT NULL,
                    raised_time_ms INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    acknowledged INTEGER NOT NULL,
                    ack_time_ms INTEGER,
                    ack_by TEXT
                );
                CREATE TABLE IF NOT EXISTS link_stats (
                    device_id INTEGER PRIMARY KEY,
                    packets_received INTEGER NOT NULL DEFAULT 0,
                    decode_errors INTEGER NOT NULL DEFAULT 0,
                    seq_gaps INTEGER NOT NULL DEFAULT 0,
                    missed_packets INTEGER NOT NULL DEFAULT 0,
                    duplicates INTEGER NOT NULL DEFAULT 0,
                    reordered INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def insert_telemetry(self, row: TelemetryRow) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry (
                    device_id, seq, timestamp_ms,
                    accel_x, accel_y, accel_z,
                    gyro_x, gyro_y, gyro_z,
                    heart_rate, skin_temp, battery, status_flags, activity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.device_id,
                    row.seq,
                    row.timestamp_ms,
                    row.accel_x,
                    row.accel_y,
                    row.accel_z,
                    row.gyro_x,
                    row.gyro_y,
                    row.gyro_z,
                    row.heart_rate,
                    row.skin_temp,
                    row.battery,
                    row.status_flags,
                    row.activity,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO devices (device_id, last_seq, last_seen_ms, battery, activity)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    last_seq = excluded.last_seq,
                    last_seen_ms = excluded.last_seen_ms,
                    battery = excluded.battery,
                    activity = excluded.activity
                """,
                (row.device_id, row.seq, row.timestamp_ms, row.battery, row.activity),
            )
            self._conn.commit()

    def list_devices(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT device_id, last_seq, last_seen_ms, battery, activity FROM devices ORDER BY device_id"
            ).fetchall()
            return [dict(r) for r in rows]

    def device_exists(self, device_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
            return row is not None

    def get_telemetry(self, device_id: int, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT device_id, seq, timestamp_ms, accel_x, accel_y, accel_z,
                       gyro_x, gyro_y, gyro_z, heart_rate, skin_temp, battery,
                       status_flags, activity
                FROM telemetry
                WHERE device_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (device_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def upsert_alert(self, alert: Alert) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, device_id, rule_name, severity, message,
                    event_time_ms, raised_time_ms, latency_ms,
                    acknowledged, ack_time_ms, ack_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(alert_id) DO UPDATE SET
                    acknowledged = excluded.acknowledged,
                    ack_time_ms = excluded.ack_time_ms,
                    ack_by = excluded.ack_by
                """,
                (
                    alert.alert_id,
                    alert.device_id,
                    alert.rule_name,
                    str(alert.severity),
                    alert.message,
                    alert.event_time_ms,
                    alert.raised_time_ms,
                    alert.latency_ms,
                    int(alert.acknowledged),
                    alert.ack_time_ms,
                    alert.ack_by,
                ),
            )
            self._conn.commit()

    def list_alerts(self, device_id: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if device_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM alerts ORDER BY raised_time_ms DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM alerts WHERE device_id = ? ORDER BY raised_time_ms DESC",
                    (device_id,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["acknowledged"] = bool(d["acknowledged"])
                out.append(d)
            return out

    def get_alert(self, alert_id: str) -> Alert | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if r is None:
                return None
            return Alert(
                alert_id=r["alert_id"],
                device_id=r["device_id"],
                rule_name=r["rule_name"],
                severity=Severity(r["severity"]),
                message=r["message"],
                event_time_ms=r["event_time_ms"],
                raised_time_ms=r["raised_time_ms"],
                latency_ms=r["latency_ms"],
                acknowledged=bool(r["acknowledged"]),
                ack_time_ms=r["ack_time_ms"],
                ack_by=r["ack_by"],
            )

    def record_link_event(
        self,
        device_id: int,
        received: int = 0,
        decode_error: int = 0,
        seq_gap: int = 0,
        missed: int = 0,
        duplicate: int = 0,
        reordered: int = 0,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO link_stats (
                    device_id, packets_received, decode_errors,
                    seq_gaps, missed_packets, duplicates, reordered
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    packets_received = link_stats.packets_received + excluded.packets_received,
                    decode_errors = link_stats.decode_errors + excluded.decode_errors,
                    seq_gaps = link_stats.seq_gaps + excluded.seq_gaps,
                    missed_packets = link_stats.missed_packets + excluded.missed_packets,
                    duplicates = link_stats.duplicates + excluded.duplicates,
                    reordered = link_stats.reordered + excluded.reordered
                """,
                (device_id, received, decode_error, seq_gap, missed, duplicate, reordered),
            )
            self._conn.commit()

    def get_link_stats(self, device_id: int) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM link_stats WHERE device_id = ?", (device_id,)
            ).fetchone()
            return dict(r) if r else None
