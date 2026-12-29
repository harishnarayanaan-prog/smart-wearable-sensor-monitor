"""Simulator v5: barometric-altitude channel, optional chest IMU, and new confounders.

All noise, drift, and bias parameters below are ILLUSTRATIVE ASSUMPTIONS for
synthetic algorithm development — NOT hardware datasheet values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wearmon.sim import SimulationRun
from wearmon.sim_v2 import SubjectProfile
from wearmon.sim_v3 import CONFOUNDERS_V3, FALL_TYPES_V3, simulate_v3_run

# Illustrative sensor-model assumptions (not datasheet specifications):
BARO_NOISE_STD_M = 0.08
BARO_DRIFT_MPS = 0.002
CHEST_ACCEL_NOISE_STD = 0.12
CHEST_GYRO_NOISE_STD = 1.5

NEW_CONFOUNDERS_V5: tuple[str, ...] = (
    "deliberate_bed_lying",
    "sitting_down",
    "elevator_down",
)

CONFOUNDERS_V5: tuple[str, ...] = CONFOUNDERS_V3 + NEW_CONFOUNDERS_V5


@dataclass(frozen=True)
class MultiSensorRun:
    """SimulationRun augmented with barometric altitude [m] and chest-mounted IMU."""

    base: SimulationRun
    altitude_m: np.ndarray
    chest_accel: np.ndarray
    chest_gyro: np.ndarray


def simulate_v5_run(
    scenario: str,
    subject: SubjectProfile,
    *,
    duration_s: float = 24.0,
    sample_rate_hz: float = 50.0,
    seed: int = 5000,
    inject_artifacts: bool = True,
) -> MultiSensorRun:
    """Simulate wrist IMU + barometric altitude + chest IMU for v5 scenarios."""
    base_scenario = "sitting" if scenario in NEW_CONFOUNDERS_V5 else scenario
    base = simulate_v3_run(
        base_scenario,
        subject,
        duration_s=duration_s,
        sample_rate_hz=sample_rate_hz,
        seed=seed,
        inject_artifacts=inject_artifacts,
    )
    # Preserve exact v5 scenario label
    base = SimulationRun(
        seed=base.seed,
        device_id=base.device_id,
        scenario=scenario,
        sample_rate_hz=base.sample_rate_hz,
        timestamps_ms=base.timestamps_ms,
        accel=base.accel,
        gyro=base.gyro,
        heart_rate=base.heart_rate,
        skin_temp=base.skin_temp,
        battery=base.battery,
        status_flags=base.status_flags,
        activity_labels=base.activity_labels,
        true_steps=base.true_steps,
        fall_times_s=base.fall_times_s,
        hr_anomaly_times_s=base.hr_anomaly_times_s,
    )

    rng = np.random.default_rng(seed + 777)
    n = len(base.timestamps_ms)
    dt = 1.0 / sample_rate_hz
    t = np.arange(n, dtype=np.float64) * dt

    # Default upright chest IMU + steady barometric baseline
    altitude_m = 10.0 + BARO_DRIFT_MPS * t + rng.normal(0.0, BARO_NOISE_STD_M, size=n)
    chest_accel = np.zeros((n, 3), dtype=np.float64)
    chest_accel[:, 2] = 9.81
    chest_accel += rng.normal(0.0, CHEST_ACCEL_NOISE_STD, size=(n, 3))
    chest_gyro = rng.normal(0.0, CHEST_GYRO_NOISE_STD, size=(n, 3))

    if scenario in FALL_TYPES_V3 and duration_s >= 10.0:
        fall_idx = int(0.40 * n)
        imp_end = min(n, fall_idx + int(0.20 * sample_rate_hz))
        still_end = min(n, imp_end + int(5.0 * sample_rate_hz))

        # Subject-dependent drop height: ~0.95 m for floor falls, ~0.62 m for soft-bed
        if scenario == "fall_soft_bed":
            drop_m = float(np.clip(0.62 * subject.amplitude_scale, 0.45, 0.85))
        elif scenario == "fall_slow_collapse":
            drop_m = float(np.clip(0.95 * subject.amplitude_scale, 0.70, 1.25))
        else:
            drop_m = float(np.clip(1.00 * subject.amplitude_scale, 0.75, 1.30))

        # Smooth ramp down over 0.4 s
        ramp_end = min(n, fall_idx + int(0.40 * sample_rate_hz))
        ramp = np.linspace(0.0, drop_m, max(1, ramp_end - fall_idx))
        altitude_m[fall_idx:ramp_end] -= ramp
        altitude_m[ramp_end:] -= drop_m

        # Chest experiences impact (for hard falls) and sustained horizontal posture
        if scenario in ("fall_forward", "fall_backward", "fall_sideways"):
            chest_accel[fall_idx:imp_end] = np.array([19.0, 4.0, 15.0]) * subject.amplitude_scale
            chest_gyro[fall_idx:imp_end] = np.array([150.0, -110.0, 40.0])
        else:
            chest_accel[fall_idx:imp_end] = np.array([8.5, 3.0, 7.5]) * subject.amplitude_scale
            chest_gyro[fall_idx:imp_end] = np.array([55.0, 40.0, 15.0])

        chest_accel[imp_end:still_end] = np.array([9.7, 0.2, 0.8]) + rng.normal(
            0.0, 0.05, size=(still_end - imp_end, 3)
        )
        chest_gyro[imp_end:still_end] = rng.normal(0.0, 0.4, size=(still_end - imp_end, 3))

    elif scenario == "stairs":
        # Steady ascent/descent on stairs without sudden horizontal chest collapse
        altitude_m += 0.25 * t * (1.0 if (seed % 2 == 0) else -1.0)

    elif scenario == "deliberate_bed_lying" and duration_s >= 10.0:
        idx = int(0.40 * n)
        tr_end = min(n, idx + int(1.0 * sample_rate_hz))
        drop_m = float(np.clip(0.35 * subject.amplitude_scale, 0.22, 0.48))
        altitude_m[idx:tr_end] -= np.linspace(0.0, drop_m, max(1, tr_end - idx))
        altitude_m[tr_end:] -= drop_m
        # Both wrist and chest tilt to horizontal lying posture
        base.accel[idx:tr_end] = np.array([5.5, 2.0, 8.0])
        base.accel[tr_end:] = np.array([9.7, 0.3, 0.9]) + rng.normal(0.0, 0.05, size=(n - tr_end, 3))
        base.gyro[tr_end:] = rng.normal(0.0, 0.4, size=(n - tr_end, 3))
        chest_accel[idx:tr_end] = np.array([5.0, 1.5, 8.2])
        chest_accel[tr_end:] = np.array([9.7, 0.2, 0.8]) + rng.normal(0.0, 0.05, size=(n - tr_end, 3))
        chest_gyro[tr_end:] = rng.normal(0.0, 0.4, size=(n - tr_end, 3))

    elif scenario == "sitting_down" and duration_s >= 6.0:
        idx = int(0.40 * n)
        tr_end = min(n, idx + int(0.8 * sample_rate_hz))
        drop_m = 0.42
        altitude_m[idx:tr_end] -= np.linspace(0.0, drop_m, max(1, tr_end - idx))
        altitude_m[tr_end:] -= drop_m
        # Chest remains upright!

    elif scenario == "elevator_down" and duration_s >= 10.0:
        idx = int(0.25 * n)
        tr_end = min(n, idx + int(4.0 * sample_rate_hz))
        drop_m = 6.0
        altitude_m[idx:tr_end] -= np.linspace(0.0, drop_m, max(1, tr_end - idx))
        altitude_m[tr_end:] -= drop_m
        # Chest remains upright!

    elif scenario in ("lying", "sleeping", "lying_down", "sleep_transition"):
        # Lying/sleeping on bed: chest is horizontal, no sudden drop during steady lying
        if scenario in ("lying", "sleeping"):
            chest_accel[:] = np.array([9.7, 0.2, 0.8]) + rng.normal(0.0, 0.04, size=(n, 3))
        elif scenario == "lying_down" and duration_s >= 10.0:
            idx = int(0.40 * n)
            tr_end = min(n, idx + int(0.8 * sample_rate_hz))
            chest_accel[tr_end:] = np.array([9.7, 0.2, 0.8]) + rng.normal(0.0, 0.05, size=(n - tr_end, 3))

    return MultiSensorRun(
        base=base,
        altitude_m=altitude_m,
        chest_accel=chest_accel,
        chest_gyro=chest_gyro,
    )
