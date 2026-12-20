"""Simulator v3: 9 activity classes, posture-change falls, and harder confounders."""

from __future__ import annotations

import numpy as np

from wearmon.sim import SimulationRun
from wearmon.sim_v2 import SubjectProfile

ACTIVITY_CLASSES_V3: tuple[str, ...] = (
    "sitting",
    "standing",
    "lying",
    "walking",
    "running",
    "sleeping",
    "stairs",
    "cycling",
    "jumping",
)

FALL_TYPES_V3: tuple[str, ...] = (
    "fall_forward",
    "fall_backward",
    "fall_sideways",
    "fall_slow_collapse",
    "fall_soft_bed",
)

CONFOUNDERS_V3: tuple[str, ...] = (
    "sitting",
    "standing",
    "lying",
    "walking",
    "running",
    "sleeping",
    "stairs",
    "cycling",
    "jumping",
    "sit_to_stand",
    "lying_down",
    "sleep_transition",
    "arm_wave",
    "device_drop",
)


def simulate_v3_run(
    scenario: str,
    subject: SubjectProfile,
    *,
    duration_s: float = 24.0,
    sample_rate_hz: float = 50.0,
    seed: int = 3000,
    inject_artifacts: bool = True,
) -> SimulationRun:
    """Deterministic v3 synthetic sensor run with 9 activity classes and posture-change falls."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sample_rate_hz)))
    dt = 1.0 / sample_rate_hz
    t = np.arange(n, dtype=np.float64) * dt
    timestamps_ms = np.round(t * 1000.0).astype(np.int64)

    amp = subject.amplitude_scale
    cad = subject.cadence_hz

    if scenario in ACTIVITY_CLASSES_V3:
        base_act = scenario
    elif scenario in FALL_TYPES_V3:
        base_act = "walking"
    elif scenario in ("sit_to_stand", "lying_down", "arm_wave", "device_drop"):
        base_act = "sitting"
    elif scenario == "sleep_transition":
        base_act = "sleeping"
    else:
        base_act = "sitting"

    accel = np.zeros((n, 3), dtype=np.float64)
    gyro = np.zeros((n, 3), dtype=np.float64)
    status_flags = np.zeros(n, dtype=np.uint16)
    true_steps = 0

    if base_act == "sleeping":
        accel[:, 0] = 9.75
        accel[:, 2] = 0.85
        accel += rng.normal(0.0, 0.04, size=(n, 3))
        gyro += rng.normal(0.0, 0.3, size=(n, 3))
        target_hr = subject.resting_hr - 8.0
    elif base_act == "lying":
        accel[:, 0] = 9.68
        accel[:, 1] = 0.45
        accel[:, 2] = 1.25
        accel += rng.normal(0.0, 0.08, size=(n, 3))
        gyro += rng.normal(0.0, 1.2, size=(n, 3))
        target_hr = subject.resting_hr - 3.0
    elif base_act == "sitting":
        accel[:, 2] = 9.81
        accel += rng.normal(0.0, subject.accel_noise_std * 0.5, size=(n, 3))
        gyro += rng.normal(0.0, subject.gyro_noise_std * 0.6, size=(n, 3))
        target_hr = subject.resting_hr
    elif base_act == "standing":
        accel[:, 1] = 0.4 * np.sin(0.5 * t)
        accel[:, 2] = 9.80 + 0.15 * np.sin(1.2 * t)
        accel += rng.normal(0.0, subject.accel_noise_std * 0.8, size=(n, 3))
        gyro += rng.normal(0.0, subject.gyro_noise_std * 1.4 + 1.5, size=(n, 3))
        target_hr = subject.resting_hr + 8.0
    elif base_act == "walking":
        phase = 2.0 * np.pi * cad * t
        true_steps = int(np.floor(cad * duration_s))
        accel[:, 0] = 1.4 * amp * np.sin(phase)
        accel[:, 1] = 0.8 * amp * np.cos(0.5 * phase)
        accel[:, 2] = 9.81 + 3.0 * amp * np.sin(phase)
        accel += rng.normal(0.0, subject.accel_noise_std, size=(n, 3))
        gyro[:, 0] = 18.0 * amp * np.sin(phase)
        gyro[:, 1] = 12.0 * amp * np.cos(phase)
        gyro[:, 2] = 8.0 * amp * np.sin(0.5 * phase)
        gyro += rng.normal(0.0, subject.gyro_noise_std, size=(n, 3))
        target_hr = subject.resting_hr + 26.0
    elif base_act == "stairs":
        st_cad = cad * 0.90
        phase = 2.0 * np.pi * st_cad * t
        true_steps = int(np.floor(st_cad * duration_s))
        accel[:, 0] = 2.2 * amp * np.sin(phase)
        accel[:, 1] = 1.2 * amp * np.cos(phase)
        accel[:, 2] = 9.81 + 4.4 * amp * np.abs(np.sin(phase))
        accel += rng.normal(0.0, subject.accel_noise_std * 1.1, size=(n, 3))
        gyro[:, 0] = 34.0 * amp * np.sin(phase)
        gyro[:, 1] = 22.0 * amp * np.cos(phase)
        gyro[:, 2] = 11.0 * amp * np.sin(0.5 * phase)
        gyro += rng.normal(0.0, subject.gyro_noise_std, size=(n, 3))
        target_hr = subject.resting_hr + 46.0
    elif base_act == "cycling":
        cyc_freq = 1.35
        phase = 2.0 * np.pi * cyc_freq * t
        accel[:, 0] = 0.7 * amp * np.sin(phase)
        accel[:, 1] = 0.4 * amp * np.cos(phase)
        accel[:, 2] = 9.81 + 0.9 * amp * np.cos(phase)
        accel += rng.normal(0.0, subject.accel_noise_std * 0.7, size=(n, 3))
        gyro[:, 0] = 16.0 * amp * np.sin(phase)
        gyro[:, 1] = 10.0 * amp * np.cos(phase)
        gyro[:, 2] = 5.0 * amp * np.sin(phase)
        gyro += rng.normal(0.0, subject.gyro_noise_std * 0.9, size=(n, 3))
        target_hr = subject.resting_hr + 38.0
    elif base_act == "jumping":
        j_freq = 1.5
        phase = 2.0 * np.pi * j_freq * t
        accel[:, 0] = 2.0 * amp * np.sin(phase)
        accel[:, 1] = 1.5 * amp * np.cos(phase)
        accel[:, 2] = 9.81 + 11.5 * amp * np.maximum(0.0, np.sin(phase)) ** 2
        accel += rng.normal(0.0, subject.accel_noise_std * 1.5, size=(n, 3))
        gyro[:, 0] = 58.0 * amp * np.sin(phase)
        gyro[:, 1] = 42.0 * amp * np.cos(phase)
        gyro[:, 2] = 20.0 * amp * np.sin(0.5 * phase)
        gyro += rng.normal(0.0, subject.gyro_noise_std * 1.4, size=(n, 3))
        target_hr = subject.resting_hr + 78.0
    else:  # running
        run_cad = min(3.4, cad * 1.35)
        phase = 2.0 * np.pi * run_cad * t
        true_steps = int(np.floor(run_cad * duration_s))
        accel[:, 0] = 3.2 * amp * np.sin(phase)
        accel[:, 1] = 1.8 * amp * np.cos(phase)
        accel[:, 2] = 9.81 + 6.8 * amp * np.sin(phase)
        accel += rng.normal(0.0, subject.accel_noise_std * 1.4, size=(n, 3))
        gyro[:, 0] = 40.0 * amp * np.sin(phase)
        gyro[:, 1] = 26.0 * amp * np.cos(phase)
        gyro[:, 2] = 14.0 * amp * np.sin(0.5 * phase)
        gyro += rng.normal(0.0, subject.gyro_noise_std * 1.5, size=(n, 3))
        target_hr = subject.resting_hr + 68.0

    accel += subject.bias_drift_rate * t[:, None]
    heart_rate = np.clip(
        target_hr + rng.normal(0.0, 2.0, size=n) + 0.5 * np.sin(0.1 * t),
        40.0,
        200.0,
    )
    skin_temp = subject.skin_temp_base + 0.002 * t + rng.normal(0.0, 0.03, size=n)

    fall_times_s: list[float] = []
    if scenario in FALL_TYPES_V3 and duration_s >= 10.0:
        fall_idx = int(0.40 * n)
        fall_times_s.append(float(t[fall_idx]))
        imp_end = min(n, fall_idx + int(0.20 * sample_rate_hz))
        still_end = min(n, imp_end + int(5.0 * sample_rate_hz))

        if scenario == "fall_forward":
            accel[fall_idx:imp_end] = np.array([22.0, 4.0, 18.0]) * amp
            gyro[fall_idx:imp_end] = np.array([190.0, -140.0, 60.0])
        elif scenario == "fall_backward":
            accel[fall_idx:imp_end] = np.array([-21.0, 5.0, 17.0]) * amp
            gyro[fall_idx:imp_end] = np.array([-185.0, 130.0, 55.0])
        elif scenario == "fall_sideways":
            accel[fall_idx:imp_end] = np.array([5.0, 23.0, 16.0]) * amp
            gyro[fall_idx:imp_end] = np.array([95.0, 200.0, -80.0])
        elif scenario == "fall_slow_collapse":
            # Gradual slump with moderate transient + full horizontal posture change
            accel[fall_idx:imp_end] = np.array([10.5, 6.0, 8.5]) * amp
            gyro[fall_idx:imp_end] = np.array([65.0, 50.0, 25.0])
        else:  # fall_soft_bed: damped impact onto soft surface + posture change
            accel[fall_idx:imp_end] = np.array([9.0, -6.5, 9.5]) * amp
            gyro[fall_idx:imp_end] = np.array([72.0, -55.0, 30.0])

        # Sustained horizontal lying posture after fall
        accel[imp_end:still_end] = np.array([9.7, 0.3, 0.9]) + rng.normal(
            0.0, 0.06, size=(still_end - imp_end, 3)
        )
        gyro[imp_end:still_end] = rng.normal(0.0, 0.5, size=(still_end - imp_end, 3))

    elif scenario == "lying_down" and duration_s >= 10.0:
        # Deliberate slow lie-down onto a bed: low transient + sustained lying posture
        idx = int(0.40 * n)
        tr_end = min(n, idx + int(0.8 * sample_rate_hz))
        accel[idx:tr_end] = np.array([6.0, 2.0, 8.0])
        gyro[idx:tr_end] = np.array([35.0, 20.0, 10.0])
        accel[tr_end:] = np.array([9.7, 0.3, 0.9]) + rng.normal(0.0, 0.05, size=(n - tr_end, 3))
        gyro[tr_end:] = rng.normal(0.0, 0.4, size=(n - tr_end, 3))
    elif scenario == "sleep_transition" and duration_s >= 10.0:
        idx = int(0.45 * n)
        tr_end = min(n, idx + int(0.5 * sample_rate_hz))
        accel[idx:tr_end] = np.array([3.0, 8.0, 5.0])
        gyro[idx:tr_end] = np.array([50.0, 35.0, 20.0])
        accel[tr_end:] = np.array([0.8, 9.6, 1.2]) + rng.normal(0.0, 0.05, size=(n - tr_end, 3))
        gyro[tr_end:] = rng.normal(0.0, 0.4, size=(n - tr_end, 3))
    elif scenario == "sit_to_stand" and duration_s >= 6.0:
        idx = int(0.45 * n)
        end = min(n, idx + int(0.6 * sample_rate_hz))
        accel[idx:end] = np.array([3.5, 1.5, 15.5]) * amp
        gyro[idx:end] = np.array([65.0, 30.0, 15.0])
    elif scenario == "arm_wave" and duration_s >= 6.0:
        s0, s1 = int(0.35 * n), int(0.65 * n)
        accel[s0:s1] = np.array([14.0, 9.0, 12.0]) * np.sin(0.4 * np.arange(s1 - s0))[:, None]
        gyro[s0:s1] = np.array([165.0, 125.0, 60.0])
    elif scenario == "device_drop" and duration_s >= 6.0:
        idx = int(0.45 * n)
        imp = min(n, idx + int(0.08 * sample_rate_hz))
        accel[idx:imp] = np.array([24.0, 20.0, -25.0])
        gyro[idx:imp] = np.array([310.0, -250.0, 170.0])
        p0, p1 = min(n, imp + int(0.5 * sample_rate_hz)), min(n, imp + int(2.0 * sample_rate_hz))
        accel[p0:p1] += 3.0
        gyro[p0:p1] += 60.0

    if inject_artifacts and n > 100:
        if rng.random() < 0.15:
            a_idx = int(rng.integers(10, n - 15))
            heart_rate[a_idx : a_idx + 10] = 192.0
        if rng.random() < 0.10:
            d_idx = int(rng.integers(10, n - 15))
            accel[d_idx : d_idx + 8] = 0.0
            status_flags[d_idx : d_idx + 8] |= 0x0001

    accel = accel @ subject.rotation_matrix.T
    gyro = gyro @ subject.rotation_matrix.T
    battery = np.clip(np.round(98.0 - 0.015 * t), 0, 100).astype(np.int64)
    skin_temp = np.clip(skin_temp, 30.0, 42.0)

    return SimulationRun(
        seed=seed,
        device_id=1000 + subject.subject_id,
        scenario=scenario,
        sample_rate_hz=sample_rate_hz,
        timestamps_ms=timestamps_ms,
        accel=accel,
        gyro=gyro,
        heart_rate=heart_rate,
        skin_temp=skin_temp,
        battery=battery,
        status_flags=status_flags,
        activity_labels=[base_act] * n,
        true_steps=true_steps,
        fall_times_s=fall_times_s,
        hr_anomaly_times_s=[],
    )
