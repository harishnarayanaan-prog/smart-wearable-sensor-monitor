"""Deterministic synthetic wearable sensor simulator (NOT a medical device)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from wearmon.protocol import PacketType, TelemetryPacket, TLVRecord, TLVType

ScenarioName = Literal[
    "sitting",
    "walking",
    "running",
    "sleeping",
    "fall_event",
    "hard_sit",
    "device_drop",
    "arm_wave",
    "sensor_dropout",
    "motion_artifact",
    "hr_anomaly",
    "mixed_day",
]

ACTIVITY_CLASSES = ("sitting", "walking", "running", "sleeping")


@dataclass
class SimulationRun:
    seed: int
    device_id: int
    scenario: str
    sample_rate_hz: float
    timestamps_ms: np.ndarray
    accel: np.ndarray  # shape (N, 3) m/s^2
    gyro: np.ndarray  # shape (N, 3) deg/s
    heart_rate: np.ndarray  # shape (N,) bpm
    skin_temp: np.ndarray  # shape (N,) deg C
    battery: np.ndarray  # shape (N,) 0..100 int
    status_flags: np.ndarray  # shape (N,) uint16
    activity_labels: list[str]
    true_steps: int
    fall_times_s: list[float]
    hr_anomaly_times_s: list[float]


def _activity_target_hr(activity: str) -> float:
    return {
        "sleeping": 56.0,
        "sitting": 70.0,
        "walking": 102.0,
        "running": 146.0,
    }.get(activity, 72.0)


def simulate_scenario(
    scenario: ScenarioName | str = "walking",
    duration_s: float = 30.0,
    sample_rate_hz: float = 50.0,
    seed: int = 42,
    device_id: int = 1001,
) -> SimulationRun:
    """Generate a deterministic synthetic multi-sensor wearable run with ground truth."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sample_rate_hz)))
    dt = 1.0 / sample_rate_hz
    t = np.arange(n, dtype=np.float64) * dt
    timestamps_ms = np.round(t * 1000.0).astype(np.int64)

    accel = np.zeros((n, 3), dtype=np.float64)
    gyro = np.zeros((n, 3), dtype=np.float64)
    heart_rate = np.zeros(n, dtype=np.float64)
    skin_temp = np.zeros(n, dtype=np.float64)
    status_flags = np.zeros(n, dtype=np.uint16)
    activity_labels: list[str] = []

    # Per-run sensor bias drift
    accel_bias = rng.normal(0.0, 0.08, size=3)
    gyro_bias = rng.normal(0.0, 0.3, size=3)
    base_temp = 36.2 + rng.uniform(-0.3, 0.4)

    # Determine per-sample base activity
    if scenario == "mixed_day":
        seg_len = max(1, n // 4)
        for i in range(n):
            idx = min(3, i // seg_len)
            activity_labels.append(["sitting", "walking", "running", "sleeping"][idx])
    elif scenario in ACTIVITY_CLASSES:
        activity_labels = [scenario] * n
    else:
        # Event scenarios occur on a sitting/walking background
        base_act = "walking" if scenario in ("fall_event", "motion_artifact") else "sitting"
        activity_labels = [base_act] * n

    true_steps = 0
    step_phase = 0.0
    hr_current = _activity_target_hr(activity_labels[0])

    for i in range(n):
        act = activity_labels[i]
        ti = t[i]
        if act == "sleeping":
            ax = rng.normal(0.0, 0.03)
            ay = rng.normal(0.0, 0.03)
            az = 9.81 + rng.normal(0.0, 0.03)
            gx, gy, gz = rng.normal(0.0, 0.2, size=3)
        elif act == "sitting":
            ax = rng.normal(0.0, 0.12)
            ay = rng.normal(0.0, 0.12)
            az = 9.81 + rng.normal(0.0, 0.12)
            gx, gy, gz = rng.normal(0.0, 1.2, size=3)
        elif act == "walking":
            freq = 1.9
            prev_phase = step_phase
            step_phase += 2.0 * np.pi * freq * dt
            if int(step_phase / (2.0 * np.pi)) > int(prev_phase / (2.0 * np.pi)):
                true_steps += 1
            ax = 1.4 * np.sin(step_phase) + rng.normal(0.0, 0.25)
            ay = 0.8 * np.cos(0.5 * step_phase) + rng.normal(0.0, 0.2)
            az = 9.81 + 3.2 * np.sin(step_phase) + rng.normal(0.0, 0.3)
            gx = 18.0 * np.sin(step_phase) + rng.normal(0.0, 2.0)
            gy = 12.0 * np.cos(step_phase) + rng.normal(0.0, 2.0)
            gz = 8.0 * np.sin(0.5 * step_phase) + rng.normal(0.0, 1.5)
        else:  # running
            freq = 3.0
            prev_phase = step_phase
            step_phase += 2.0 * np.pi * freq * dt
            if int(step_phase / (2.0 * np.pi)) > int(prev_phase / (2.0 * np.pi)):
                true_steps += 1
            ax = 3.5 * np.sin(step_phase) + rng.normal(0.0, 0.4)
            ay = 2.0 * np.cos(step_phase) + rng.normal(0.0, 0.35)
            az = 9.81 + 7.5 * np.sin(step_phase) + rng.normal(0.0, 0.5)
            gx = 42.0 * np.sin(step_phase) + rng.normal(0.0, 3.5)
            gy = 28.0 * np.cos(step_phase) + rng.normal(0.0, 3.0)
            gz = 16.0 * np.sin(0.5 * step_phase) + rng.normal(0.0, 2.5)

        accel[i] = np.array([ax, ay, az]) + accel_bias + 0.0005 * ti
        gyro[i] = np.array([gx, gy, gz]) + gyro_bias

        target_hr = _activity_target_hr(act)
        hr_current += (target_hr - hr_current) * (0.15 * dt) + rng.normal(0.0, 0.15)
        heart_rate[i] = np.clip(hr_current, 40.0, 200.0)
        skin_temp[i] = base_temp + 0.003 * ti + rng.normal(0.0, 0.02)

    fall_times_s: list[float] = []
    hr_anomaly_times_s: list[float] = []

    # Inject scenario-specific events
    if scenario == "fall_event" and duration_s >= 10.0:
        fall_t = min(duration_s - 5.0, max(4.0, duration_s * 0.45))
        fall_idx = int(fall_t * sample_rate_hz)
        fall_times_s.append(float(t[fall_idx]))
        # Pre-fall free fall (0.2s)
        ff_start = max(0, fall_idx - int(0.2 * sample_rate_hz))
        accel[ff_start:fall_idx] = rng.normal(0.0, 0.4, size=(fall_idx - ff_start, 3))
        # High-g impact (0.16s)
        imp_end = min(n, fall_idx + int(0.16 * sample_rate_hz))
        accel[fall_idx:imp_end] = np.array([18.0, -14.0, 28.0]) + rng.normal(
            0.0, 1.0, size=(imp_end - fall_idx, 3)
        )
        gyro[fall_idx:imp_end] = np.array([210.0, -180.0, 95.0])
        # Post-fall lying stillness (3.5s)
        still_end = min(n, imp_end + int(3.5 * sample_rate_hz))
        accel[imp_end:still_end] = np.array([9.75, 0.2, 0.8]) + rng.normal(
            0.0, 0.04, size=(still_end - imp_end, 3)
        )
        gyro[imp_end:still_end] = rng.normal(0.0, 0.3, size=(still_end - imp_end, 3))
        for k in range(fall_idx, still_end):
            activity_labels[k] = "sitting"

    elif scenario == "hard_sit" and duration_s >= 8.0:
        idx = int((duration_s * 0.45) * sample_rate_hz)
        imp_end = min(n, idx + int(0.12 * sample_rate_hz))
        accel[idx:imp_end] = np.array([2.5, -1.5, 19.5])
        gyro[idx:imp_end] = np.array([45.0, -35.0, 15.0])
        # Followed by active upright fidgeting (not flat stillness)
        post_end = min(n, imp_end + int(2.5 * sample_rate_hz))
        for k in range(imp_end, post_end):
            accel[k] = np.array([0.8 * np.sin(k * 0.2), 0.5, 9.81 + 0.6 * np.cos(k * 0.3)])
            gyro[k] = np.array([18.0 * np.sin(k * 0.2), 12.0, 6.0])

    elif scenario == "device_drop" and duration_s >= 8.0:
        idx = int((duration_s * 0.45) * sample_rate_hz)
        imp_end = min(n, idx + int(0.08 * sample_rate_hz))
        # Sharp spike then immediate pickup motion after 0.6s
        accel[idx:imp_end] = np.array([22.0, 19.0, -24.0])
        gyro[idx:imp_end] = np.array([320.0, -260.0, 180.0])
        pickup_start = min(n, imp_end + int(0.6 * sample_rate_hz))
        pickup_end = min(n, pickup_start + int(2.0 * sample_rate_hz))
        for k in range(pickup_start, pickup_end):
            accel[k] = np.array([2.2 * np.sin(k * 0.3), 1.8 * np.cos(k * 0.25), 9.81 + 1.5])
            gyro[k] = np.array([55.0 * np.sin(k * 0.3), 40.0, 25.0])

    elif scenario == "arm_wave" and duration_s >= 8.0:
        start = int((duration_s * 0.35) * sample_rate_hz)
        end = min(n, start + int(3.0 * sample_rate_hz))
        for k in range(start, end):
            accel[k] = np.array(
                [12.0 * np.sin(k * 0.4), 8.0 * np.cos(k * 0.4), 9.81 + 6.0 * np.sin(k * 0.4)]
            )
            gyro[k] = np.array([160.0 * np.cos(k * 0.4), 120.0 * np.sin(k * 0.4), 60.0])

    elif scenario == "sensor_dropout" and duration_s >= 8.0:
        start = int((duration_s * 0.4) * sample_rate_hz)
        end = min(n, start + int(2.5 * sample_rate_hz))
        accel[start:end] = 0.0
        heart_rate[start:end] = 0.0
        status_flags[start:end] |= 0x0001  # sensor dropout flag

    elif scenario == "motion_artifact" and duration_s >= 8.0:
        idx = int((duration_s * 0.5) * sample_rate_hz)
        end = min(n, idx + int(0.3 * sample_rate_hz))
        heart_rate[idx:end] = 195.0
        accel[idx:end] += rng.normal(0.0, 6.0, size=(end - idx, 3))

    elif scenario == "hr_anomaly" and duration_s >= 12.0:
        start = int((duration_s * 0.45) * sample_rate_hz)
        end = min(n, start + int(4.0 * sample_rate_hz))
        hr_anomaly_times_s.append(float(t[start]))
        heart_rate[start:end] = 152.0 + rng.normal(0.0, 1.5, size=end - start)

    battery = np.clip(np.round(98.0 - 0.02 * t), 0, 100).astype(np.int64)

    return SimulationRun(
        seed=seed,
        device_id=device_id,
        scenario=str(scenario),
        sample_rate_hz=sample_rate_hz,
        timestamps_ms=timestamps_ms,
        accel=accel,
        gyro=gyro,
        heart_rate=heart_rate,
        skin_temp=skin_temp,
        battery=battery,
        status_flags=status_flags,
        activity_labels=activity_labels,
        true_steps=true_steps,
        fall_times_s=fall_times_s,
        hr_anomaly_times_s=hr_anomaly_times_s,
    )


def run_to_packets(run: SimulationRun, stride: int = 1) -> list[TelemetryPacket]:
    """Convert a SimulationRun into protocol TelemetryPacket objects."""
    packets: list[TelemetryPacket] = []
    for seq_idx, i in enumerate(range(0, len(run.timestamps_ms), stride)):
        ax, ay, az = run.accel[i]
        gx, gy, gz = run.gyro[i]
        records = (
            TLVRecord(TLVType.ACCEL_XYZ, (float(ax), float(ay), float(az))),
            TLVRecord(TLVType.GYRO_XYZ, (float(gx), float(gy), float(gz))),
            TLVRecord(TLVType.HEART_RATE, float(run.heart_rate[i])),
            TLVRecord(TLVType.SKIN_TEMP, float(run.skin_temp[i])),
            TLVRecord(TLVType.BATTERY, int(run.battery[i])),
            TLVRecord(TLVType.STATUS_FLAGS, int(run.status_flags[i])),
        )
        packets.append(
            TelemetryPacket(
                device_id=run.device_id,
                seq=seq_idx & 0xFFFF,
                timestamp_ms=int(run.timestamps_ms[i]),
                packet_type=PacketType.TELEMETRY,
                records=records,
            )
        )
    return packets
