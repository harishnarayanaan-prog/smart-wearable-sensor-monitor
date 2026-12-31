"""Simulator v7: adds 3 new confounders (floor_stretching, hugging, vigorous_hair_brushing).

All parameters below are ILLUSTRATIVE ASSUMPTIONS for synthetic algorithm
development and stress-testing — NOT hardware datasheet or clinical values.
"""

from __future__ import annotations

import numpy as np

from wearmon.sim import SimulationRun
from wearmon.sim_v2 import SubjectProfile
from wearmon.sim_v5 import MultiSensorRun, simulate_v5_run
from wearmon.sim_v6 import CONFOUNDERS_V6, simulate_v6_run

# Illustrative v7 confounder parameters (synthetic assumptions):
FLOOR_STRETCH_DROP_M = 0.80
HUG_IMPACT_ACCEL = 12.5
HAIR_BRUSH_FREQ_HZ = 3.5

NEW_CONFOUNDERS_V7: tuple[str, ...] = (
    "floor_stretching",
    "hugging",
    "vigorous_hair_brushing",
)

CONFOUNDERS_V7: tuple[str, ...] = CONFOUNDERS_V6 + NEW_CONFOUNDERS_V7


def simulate_v7_run(
    scenario: str,
    subject: SubjectProfile,
    *,
    duration_s: float = 24.0,
    sample_rate_hz: float = 50.0,
    seed: int = 7000,
    inject_artifacts: bool = True,
) -> MultiSensorRun:
    """Simulate v6 channels plus 3 new v7 confounders."""
    if scenario not in NEW_CONFOUNDERS_V7:
        return simulate_v6_run(
            scenario,
            subject,
            duration_s=duration_s,
            sample_rate_hz=sample_rate_hz,
            seed=seed,
            inject_artifacts=inject_artifacts,
        )

    run = simulate_v5_run(
        "sitting",
        subject,
        duration_s=duration_s,
        sample_rate_hz=sample_rate_hz,
        seed=seed,
        inject_artifacts=inject_artifacts,
    )
    base_old = run.base
    base = SimulationRun(
        seed=base_old.seed,
        device_id=base_old.device_id,
        scenario=scenario,
        sample_rate_hz=base_old.sample_rate_hz,
        timestamps_ms=base_old.timestamps_ms,
        accel=base_old.accel.copy(),
        gyro=base_old.gyro.copy(),
        heart_rate=base_old.heart_rate,
        skin_temp=base_old.skin_temp,
        battery=base_old.battery,
        status_flags=base_old.status_flags,
        activity_labels=base_old.activity_labels,
        true_steps=base_old.true_steps,
        fall_times_s=base_old.fall_times_s,
        hr_anomaly_times_s=base_old.hr_anomaly_times_s,
    )

    rng = np.random.default_rng(seed + 999)
    n = len(base.timestamps_ms)
    fs = sample_rate_hz
    t = np.arange(n, dtype=np.float64) / fs
    altitude_m = run.altitude_m.copy()
    chest_accel = run.chest_accel.copy()
    chest_gyro = run.chest_gyro.copy()

    if n < int(10.0 * fs):
        return MultiSensorRun(
            base=base, altitude_m=altitude_m, chest_accel=chest_accel, chest_gyro=chest_gyro
        )

    idx = int(0.40 * n)

    if scenario == "floor_stretching":
        # Slow descent to floor, horizontal stretch for 3.0 s, then recovery
        bend_end = min(n, idx + int(3.0 * fs))
        rec_end = min(n, bend_end + int(1.0 * fs))
        drop_m = FLOOR_STRETCH_DROP_M * subject.amplitude_scale
        altitude_m[idx:bend_end] -= np.linspace(0.0, drop_m, bend_end - idx)
        altitude_m[bend_end:rec_end] -= np.linspace(drop_m, 0.0, rec_end - bend_end)
        chest_accel[idx:bend_end] = np.array([9.4, 0.8, 2.2]) + rng.normal(
            0.0, 0.2, size=(bend_end - idx, 3)
        )
        chest_gyro[idx:bend_end] = rng.normal(0.0, 8.0, size=(bend_end - idx, 3))
        base.accel[idx:bend_end] = np.array([9.0, 1.5, 2.5]) + rng.normal(
            0.0, 0.35, size=(bend_end - idx, 3)
        )
        base.gyro[idx:bend_end] = rng.normal(0.0, 15.0, size=(bend_end - idx, 3))

    elif scenario == "hugging":
        # Brief chest-to-chest impact + upright hold
        imp_end = min(n, idx + int(0.25 * fs))
        hold_end = min(n, imp_end + int(2.0 * fs))
        base.accel[idx:imp_end] = np.array([HUG_IMPACT_ACCEL, 4.0, 6.0]) * subject.amplitude_scale
        base.gyro[idx:imp_end] = np.array([75.0, 45.0, 30.0])
        chest_accel[idx:imp_end] = np.array([2.0, 1.0, 11.2])
        chest_accel[imp_end:hold_end] = np.array([1.2, 0.3, 9.7]) + rng.normal(
            0.0, 0.15, size=(hold_end - imp_end, 3)
        )

    elif scenario == "vigorous_hair_brushing":
        # Repetitive high-frequency wrist oscillation while upright
        end_idx = min(n, idx + int(2.5 * fs))
        seg_t = t[idx:end_idx] - t[idx]
        osc = np.sin(2.0 * np.pi * HAIR_BRUSH_FREQ_HZ * seg_t)
        base.accel[idx:end_idx, 0] = 6.0 + 13.5 * osc * subject.amplitude_scale
        base.accel[idx:end_idx, 1] = 4.0 + 4.0 * np.cos(2.0 * np.pi * HAIR_BRUSH_FREQ_HZ * seg_t)
        base.accel[idx:end_idx, 2] = 6.5 + rng.normal(0.0, 0.8, size=end_idx - idx)
        base.gyro[idx:end_idx, 0] = 135.0 * osc
        base.gyro[idx:end_idx, 1] = 65.0 * osc
        chest_accel[idx:end_idx] = np.array([0.8, 0.2, 9.75]) + rng.normal(
            0.0, 0.15, size=(end_idx - idx, 3)
        )

    return MultiSensorRun(
        base=base, altitude_m=altitude_m, chest_accel=chest_accel, chest_gyro=chest_gyro
    )
