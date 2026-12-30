"""Simulator v6: adds chest-relevant confounders on top of v5 multi-sensor runs.

All parameters below are ILLUSTRATIVE ASSUMPTIONS for synthetic algorithm
development and stress-testing — NOT hardware datasheet or clinical values.
"""

from __future__ import annotations

import numpy as np

from wearmon.sim_v2 import SubjectProfile
from wearmon.sim_v5 import CONFOUNDERS_V5, MultiSensorRun, simulate_v5_run

# Illustrative chest-confounder parameters (synthetic assumptions):
SHOE_TIE_DROP_M = 0.48
PICK_OBJECT_DROP_M = 0.55
ABRUPT_SIT_DROP_M = 0.42
COUCH_LYING_DROP_M = 0.52
PUSHUP_DROP_M = 0.85
CAR_VIB_FREQ_HZ = 6.0

NEW_CONFOUNDERS_V6: tuple[str, ...] = (
    "tying_shoes",
    "picking_object",
    "abrupt_sitting",
    "couch_lying",
    "pushups_floor",
    "car_vibration",
)

CONFOUNDERS_V6: tuple[str, ...] = CONFOUNDERS_V5 + NEW_CONFOUNDERS_V6


def simulate_v6_run(
    scenario: str,
    subject: SubjectProfile,
    *,
    duration_s: float = 24.0,
    sample_rate_hz: float = 50.0,
    seed: int = 6000,
    inject_artifacts: bool = True,
) -> MultiSensorRun:
    """Simulate v5 channels plus 6 chest-relevant confounders."""
    if scenario not in NEW_CONFOUNDERS_V6:
        return simulate_v5_run(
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
    base = run.base
    # Preserve exact v6 scenario label
    from wearmon.sim import SimulationRun

    base = SimulationRun(
        seed=base.seed,
        device_id=base.device_id,
        scenario=scenario,
        sample_rate_hz=base.sample_rate_hz,
        timestamps_ms=base.timestamps_ms,
        accel=base.accel.copy(),
        gyro=base.gyro.copy(),
        heart_rate=base.heart_rate,
        skin_temp=base.skin_temp,
        battery=base.battery,
        status_flags=base.status_flags,
        activity_labels=base.activity_labels,
        true_steps=base.true_steps,
        fall_times_s=base.fall_times_s,
        hr_anomaly_times_s=base.hr_anomaly_times_s,
    )

    rng = np.random.default_rng(seed + 888)
    n = len(base.timestamps_ms)
    fs = sample_rate_hz
    t = np.arange(n, dtype=np.float64) / fs
    altitude_m = run.altitude_m.copy()
    chest_accel = run.chest_accel.copy()
    chest_gyro = run.chest_gyro.copy()

    if n < int(10.0 * fs):
        return MultiSensorRun(base=base, altitude_m=altitude_m, chest_accel=chest_accel, chest_gyro=chest_gyro)

    idx = int(0.40 * n)

    if scenario == "tying_shoes":
        # Bend forward: chest tilts ~70 deg for ~2.2 s, then returns upright
        bend_end = min(n, idx + int(2.2 * fs))
        rec_end = min(n, bend_end + int(0.8 * fs))
        drop_m = SHOE_TIE_DROP_M * subject.amplitude_scale
        altitude_m[idx:bend_end] -= np.linspace(0.0, drop_m, bend_end - idx)
        altitude_m[bend_end:rec_end] -= np.linspace(drop_m, 0.0, rec_end - bend_end)
        chest_accel[idx:bend_end] = np.array([8.8, 1.5, 4.0]) + rng.normal(0.0, 0.25, size=(bend_end - idx, 3))
        chest_gyro[idx:bend_end] = rng.normal(0.0, 12.0, size=(bend_end - idx, 3))
        base.accel[idx:bend_end] = np.array([8.5, 3.0, 3.5]) + rng.normal(0.0, 1.2, size=(bend_end - idx, 3))
        base.gyro[idx:bend_end] = rng.normal(0.0, 45.0, size=(bend_end - idx, 3))

    elif scenario == "picking_object":
        # Quick crouch/bend: chest tilts ~75 deg for ~1.4 s with brief wrist reach, then recovers
        bend_end = min(n, idx + int(1.4 * fs))
        rec_end = min(n, bend_end + int(0.6 * fs))
        drop_m = PICK_OBJECT_DROP_M * subject.amplitude_scale
        altitude_m[idx:bend_end] -= np.linspace(0.0, drop_m, bend_end - idx)
        altitude_m[bend_end:rec_end] -= np.linspace(drop_m, 0.0, rec_end - bend_end)
        chest_accel[idx:bend_end] = np.array([9.2, 1.0, 3.1]) + rng.normal(0.0, 0.35, size=(bend_end - idx, 3))
        chest_gyro[idx:bend_end] = rng.normal(0.0, 22.0, size=(bend_end - idx, 3))
        base.accel[idx : min(n, idx + int(0.3 * fs))] = np.array([12.5, 4.0, 6.0])
        base.gyro[idx : min(n, idx + int(0.3 * fs))] = np.array([75.0, 40.0, 25.0])

    elif scenario == "abrupt_sitting":
        # Abrupt impact into chair (~14 m/s^2) + altitude drop, chest remains upright (~20 deg recline)
        imp_end = min(n, idx + int(0.25 * fs))
        altitude_m[idx:imp_end] -= np.linspace(0.0, ABRUPT_SIT_DROP_M, imp_end - idx)
        altitude_m[imp_end:] -= ABRUPT_SIT_DROP_M
        chest_accel[idx:imp_end] = np.array([4.5, 1.0, 14.2]) * subject.amplitude_scale
        chest_gyro[idx:imp_end] = np.array([35.0, -25.0, 10.0])
        chest_accel[imp_end:] = np.array([3.2, 0.2, 9.2]) + rng.normal(0.0, 0.12, size=(n - imp_end, 3))
        base.accel[idx:imp_end] = np.array([11.0, 4.0, 9.5]) * subject.amplitude_scale
        base.gyro[idx:imp_end] = np.array([85.0, 50.0, 30.0])

    elif scenario == "couch_lying":
        # Lying down on a couch: chest tilts horizontal (~82 deg) + altitude drop + sustained stillness
        tr_end = min(n, idx + int(0.9 * fs))
        drop_m = COUCH_LYING_DROP_M * subject.amplitude_scale
        altitude_m[idx:tr_end] -= np.linspace(0.0, drop_m, tr_end - idx)
        altitude_m[tr_end:] -= drop_m
        chest_accel[idx:tr_end] = np.array([6.0, 1.5, 7.8]) + rng.normal(0.0, 0.4, size=(tr_end - idx, 3))
        chest_accel[tr_end:] = np.array([9.7, 0.3, 1.1]) + rng.normal(0.0, 0.06, size=(n - tr_end, 3))
        chest_gyro[tr_end:] = rng.normal(0.0, 0.5, size=(n - tr_end, 3))
        base.accel[idx:tr_end] = np.array([10.5, 3.0, 6.5])
        base.accel[tr_end:] = np.array([9.6, 0.4, 1.2]) + rng.normal(0.0, 0.08, size=(n - tr_end, 3))
        base.gyro[tr_end:] = rng.normal(0.0, 0.6, size=(n - tr_end, 3))

    elif scenario == "pushups_floor":
        # Floor exercise: chest horizontal + altitude drop, but periodic high-variance push-up motion
        ex_end = min(n, idx + int(8.0 * fs))
        altitude_m[idx:ex_end] -= PUSHUP_DROP_M
        osc = np.sin(2.0 * np.pi * 0.8 * t[idx:ex_end])
        chest_accel[idx:ex_end, 0] = 9.5 + 1.8 * osc
        chest_accel[idx:ex_end, 2] = 2.0 + 2.2 * osc
        chest_accel[idx:ex_end] += rng.normal(0.0, 0.5, size=(ex_end - idx, 3))
        chest_gyro[idx:ex_end] = rng.normal(0.0, 30.0, size=(ex_end - idx, 3))
        base.accel[idx:ex_end, 2] = 9.8 + 3.5 * osc
        base.gyro[idx:ex_end] = rng.normal(0.0, 55.0, size=(ex_end - idx, 3))

    elif scenario == "car_vibration":
        # Upright chest in moving vehicle with 6 Hz seat vibration + road bumps
        vib = 1.4 * np.sin(2.0 * np.pi * CAR_VIB_FREQ_HZ * t)
        chest_accel[:, 2] += vib + rng.normal(0.0, 0.6, size=n)
        chest_accel[:, 0] += 0.6 * np.cos(2.0 * np.pi * 3.5 * t)
        base.accel[:, 2] += 1.8 * np.sin(2.0 * np.pi * CAR_VIB_FREQ_HZ * t)
        # Occasional road bump
        bump_idx = int(0.50 * n)
        chest_accel[bump_idx : bump_idx + 5, 2] += 7.0
        base.accel[bump_idx : bump_idx + 5, 2] += 9.0

    return MultiSensorRun(base=base, altitude_m=altitude_m, chest_accel=chest_accel, chest_gyro=chest_gyro)
