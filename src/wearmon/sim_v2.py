"""Harder wearable simulator v2 with per-subject variability, rotations, new falls, and hard negatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wearmon.sim import SimulationRun

FALL_TYPES_V2 = (
    "fall_forward",
    "fall_backward",
    "fall_sideways",
    "fall_slow_collapse",
    "fall_soft_bed",
)

HARD_NEGATIVES_V2 = (
    "sit_to_stand",
    "stairs",
    "jumping",
    "cycling",
    "arm_wave",
    "device_drop",
)


@dataclass(frozen=True, slots=True)
class SubjectProfile:
    subject_id: int
    cadence_hz: float
    amplitude_scale: float
    rotation_matrix: np.ndarray  # 3x3 SO(3)
    accel_noise_std: float
    gyro_noise_std: float
    bias_drift_rate: float
    resting_hr: float
    skin_temp_base: float


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a deterministic 3D rotation matrix via QR decomposition."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.sign(np.diag(r))
    q = q * d
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def make_subject_profile(subject_id: int) -> SubjectProfile:
    """Deterministically generate a synthetic subject's biomechanics and sensor placement."""
    rng = np.random.default_rng(50_000 + subject_id)
    return SubjectProfile(
        subject_id=subject_id,
        cadence_hz=float(rng.uniform(1.2, 2.8)),
        amplitude_scale=float(rng.uniform(0.70, 1.40)),
        rotation_matrix=_random_rotation_matrix(rng),
        accel_noise_std=float(rng.uniform(0.10, 0.45)),
        gyro_noise_std=float(rng.uniform(0.8, 3.5)),
        bias_drift_rate=float(rng.uniform(-0.002, 0.002)),
        resting_hr=float(rng.uniform(52.0, 82.0)),
        skin_temp_base=float(rng.uniform(35.5, 37.2)),
    )


def simulate_v2_run(
    scenario: str,
    subject: SubjectProfile,
    *,
    duration_s: float = 20.0,
    sample_rate_hz: float = 50.0,
    seed: int = 1000,
    inject_artifacts: bool = True,
) -> SimulationRun:
    """Vectorized v2 synthetic sensor run with subject variability and harder events."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(duration_s * sample_rate_hz)))
    dt = 1.0 / sample_rate_hz
    t = np.arange(n, dtype=np.float64) * dt
    timestamps_ms = np.round(t * 1000.0).astype(np.int64)

    amp = subject.amplitude_scale
    cad = subject.cadence_hz

    # Map scenario to base activity class
    if scenario in ("sitting", "walking", "running", "sleeping"):
        base_act = scenario
    elif scenario in ("stairs", "jumping", "cycling"):
        base_act = "walking" if scenario != "jumping" else "running"
    elif scenario in ("fall_forward", "fall_backward", "fall_sideways"):
        base_act = "walking"
    else:
        base_act = "sitting"

    accel = np.zeros((n, 3), dtype=np.float64)
    gyro = np.zeros((n, 3), dtype=np.float64)
    status_flags = np.zeros(n, dtype=np.uint16)
    true_steps = 0

    if base_act == "sleeping":
        accel[:, 2] = 9.81
        accel += rng.normal(0.0, 0.04, size=(n, 3))
        gyro += rng.normal(0.0, 0.3, size=(n, 3))
        target_hr = subject.resting_hr - 8.0
    elif base_act == "sitting":
        accel[:, 2] = 9.81
        accel += rng.normal(0.0, subject.accel_noise_std * 0.5, size=(n, 3))
        gyro += rng.normal(0.0, subject.gyro_noise_std * 0.6, size=(n, 3))
        target_hr = subject.resting_hr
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
        target_hr = subject.resting_hr + 28.0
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

    # Apply per-subject bias drift
    accel += subject.bias_drift_rate * t[:, None]
    heart_rate = np.clip(
        target_hr + rng.normal(0.0, 2.0, size=n) + 0.5 * np.sin(0.1 * t), 40.0, 200.0
    )
    skin_temp = subject.skin_temp_base + 0.002 * t + rng.normal(0.0, 0.03, size=n)

    fall_times_s: list[float] = []
    if scenario in FALL_TYPES_V2 and duration_s >= 8.0:
        fall_idx = int(0.45 * n)
        fall_times_s.append(float(t[fall_idx]))
        imp_end = min(n, fall_idx + int(0.16 * sample_rate_hz))
        still_end = min(n, imp_end + int(3.0 * sample_rate_hz))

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
            # Harder: lower impact peak and lower angular velocity
            accel[fall_idx:imp_end] = np.array([11.0, 9.0, 14.5]) * amp
            gyro[fall_idx:imp_end] = np.array([75.0, 65.0, 30.0])
        else:  # fall_soft_bed: damped impact + slight settling bounce
            accel[fall_idx:imp_end] = np.array([9.0, -8.0, 13.0]) * amp
            gyro[fall_idx:imp_end] = np.array([85.0, -70.0, 40.0])

        accel[imp_end:still_end] = np.array([9.7, 0.3, 0.9]) + rng.normal(
            0.0, 0.06, size=(still_end - imp_end, 3)
        )
        gyro[imp_end:still_end] = rng.normal(0.0, 0.5, size=(still_end - imp_end, 3))

    elif scenario == "sit_to_stand" and duration_s >= 6.0:
        idx = int(0.45 * n)
        end = min(n, idx + int(0.6 * sample_rate_hz))
        accel[idx:end] = np.array([3.5, 1.5, 15.5]) * amp
        gyro[idx:end] = np.array([65.0, 30.0, 15.0])
    elif scenario == "stairs" and duration_s >= 6.0:
        accel[:, 2] += 2.4 * amp * np.abs(np.sin(2.0 * np.pi * cad * t))
        gyro[:, 0] += 35.0 * np.sin(2.0 * np.pi * cad * t)
    elif scenario == "jumping" and duration_s >= 6.0:
        idx = int(0.4 * n)
        for j in range(3):
            j0 = min(n, idx + j * int(0.8 * sample_rate_hz))
            j1 = min(n, j0 + int(0.15 * sample_rate_hz))
            accel[j0:j1] = np.array([4.0, -3.0, 27.0]) * amp
            gyro[j0:j1] = np.array([130.0, -90.0, 40.0])
    elif scenario == "cycling":
        accel[:, 0] = 0.6 * np.sin(2.0 * np.pi * 1.3 * t)
        accel[:, 2] = 9.81 + 0.8 * np.cos(2.0 * np.pi * 1.3 * t)
        true_steps = 0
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

    # Inject occasional motion artifact, dropout, or saturation
    if inject_artifacts and n > 100:
        if rng.random() < 0.15:
            a_idx = int(rng.integers(10, n - 15))
            heart_rate[a_idx : a_idx + 10] = 192.0
        if rng.random() < 0.10:
            d_idx = int(rng.integers(10, n - 15))
            accel[d_idx : d_idx + 8] = 0.0
            status_flags[d_idx : d_idx + 8] |= 0x0001
        if rng.random() < 0.08:
            s_idx = int(rng.integers(10, n - 5))
            accel[s_idx : s_idx + 3, 2] = 40.0

    # Apply random 3D sensor orientation rotation
    accel = accel @ subject.rotation_matrix.T
    gyro = gyro @ subject.rotation_matrix.T
    battery = np.clip(np.round(98.0 - 0.015 * t), 0, 100).astype(np.int64)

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
