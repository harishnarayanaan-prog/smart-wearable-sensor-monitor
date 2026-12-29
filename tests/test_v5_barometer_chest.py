"""Tests for Phase 3 (v5): barometer + chest IMU simulator, detector v4, and eval_v5."""

from __future__ import annotations

import numpy as np

from wearmon.dsp_v4 import FallV4Params, detect_falls_v4
from wearmon.eval import EvalV3Config
from wearmon.eval_v4 import EvalV4Config
from wearmon.eval_v5 import EvalV5Config, compute_v5_manifest_sha256, run_eval_v5
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v5 import NEW_CONFOUNDERS_V5, simulate_v5_run


def test_sim_v5_channels_and_new_confounders() -> None:
    prof = make_subject_profile(1)
    fall_run = simulate_v5_run("fall_slow_collapse", prof, duration_s=24.0, seed=10)
    assert fall_run.altitude_m.shape == (len(fall_run.base.timestamps_ms),)
    assert fall_run.chest_accel.shape == (len(fall_run.base.timestamps_ms), 3)
    assert fall_run.chest_gyro.shape == (len(fall_run.base.timestamps_ms), 3)
    # Altitude drops by > 0.5 m during slow collapse
    assert float(np.mean(fall_run.altitude_m[:100]) - np.mean(fall_run.altitude_m[-100:])) > 0.5

    for conf in NEW_CONFOUNDERS_V5:
        c_run = simulate_v5_run(conf, prof, duration_s=24.0, seed=20)
        assert c_run.base.scenario == conf
        assert c_run.base.fall_times_s == []
        # All three new confounders drop altitude
        assert float(np.mean(c_run.altitude_m[:100]) - np.mean(c_run.altitude_m[-100:])) > 0.2


def test_detect_falls_v4_ablation_and_confounder_rejection() -> None:
    prof = make_subject_profile(2)
    params = FallV4Params(alt_drop_thresh_m=0.45, posture_angle_deg=55.0, soft_accel_thresh=10.5)

    slow_fall = simulate_v5_run("fall_slow_collapse", prof, duration_s=24.0, seed=31)
    dets_full = detect_falls_v4(
        slow_fall.base.accel,
        slow_fall.base.gyro,
        altitude_m=slow_fall.altitude_m,
        chest_accel=slow_fall.chest_accel,
        chest_gyro=slow_fall.chest_gyro,
        fs=slow_fall.base.sample_rate_hz,
        params=params,
    )
    assert len(dets_full) >= 1

    # Elevator and sitting_down drop altitude but keep chest upright -> rejected by full v4
    for conf in ("elevator_down", "sitting_down"):
        c_run = simulate_v5_run(conf, prof, duration_s=24.0, seed=32)
        dets_conf = detect_falls_v4(
            c_run.base.accel,
            c_run.base.gyro,
            altitude_m=c_run.altitude_m,
            chest_accel=c_run.chest_accel,
            chest_gyro=c_run.chest_gyro,
            fs=c_run.base.sample_rate_hz,
            params=params,
        )
        assert dets_conf == []

    # Empty input guard
    assert detect_falls_v4(np.empty((0, 3)), np.empty((0, 3))) == []


def test_v5_manifest_disjoint_and_smoke_eval() -> None:
    c3 = EvalV3Config()
    c4 = EvalV4Config()
    c5 = EvalV5Config()
    assert len(c5.test_subjects) >= 30
    assert set(c5.test_subjects).isdisjoint(set(c3.dev_subjects))
    assert set(c5.test_subjects).isdisjoint(set(c3.test_subjects))
    assert set(c5.test_subjects).isdisjoint(set(c4.test_subjects))
    assert c5.fall_runs_per_type * 5 >= 150
    assert c5.normal_runs_count * c5.normal_run_duration_s / 3600.0 >= 200.0

    small_cfg = EvalV5Config(
        test_subjects=tuple(range(600, 605)),
        fall_runs_per_type=1,
        normal_runs_count=5,
        normal_run_duration_s=24.0,
    )
    res = run_eval_v5(
        small_cfg,
        dev_falls_per_type=1,
        dev_normal_count=4,
        dev_normal_dur_s=24.0,
    )
    assert res["manifest_sha256"] == compute_v5_manifest_sha256(small_cfg)
    assert "test_v5_detectors" in res
    assert "test_v5_ablation" in res
