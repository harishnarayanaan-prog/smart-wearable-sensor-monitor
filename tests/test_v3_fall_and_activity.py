"""Tests for v3 multi-stage fall detector, 9-class simulator, and Protocol v3 split."""

from __future__ import annotations

import numpy as np
import pytest

from wearmon.dsp import FallV3Params, detect_falls_v3, orientation_angle_deg
from wearmon.eval import (
    EvalV3Config,
    compute_v3_manifest_sha256,
    run_evaluation_v3,
    tune_fall_v3_on_dev,
)
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v3 import ACTIVITY_CLASSES_V3, FALL_TYPES_V3, simulate_v3_run


@pytest.mark.parametrize(
    ("v1", "v2", "expected_deg"),
    [
        ([0.0, 0.0, 9.81], [0.0, 0.0, 9.81], 0.0),
        ([0.0, 0.0, 9.81], [9.81, 0.0, 0.0], 90.0),
        ([0.0, 0.0, 9.81], [0.0, 0.0, -9.81], 180.0),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 9.81], 0.0),
    ],
    ids=["upright_0deg", "lying_90deg", "inverted_180deg", "zero_vec_guard"],
)
def test_orientation_angle_deg_analytic(
    v1: list[float], v2: list[float], expected_deg: float
) -> None:
    ang = orientation_angle_deg(np.array(v1), np.array(v2))
    assert ang == pytest.approx(expected_deg, abs=1e-4)


def test_detect_falls_v3_posture_change_and_confirmation_timing() -> None:
    fs = 50.0
    n = int(12.0 * fs)
    accel = np.zeros((n, 3), dtype=np.float64)
    gyro = np.zeros((n, 3), dtype=np.float64)
    accel[:, 2] = 9.81

    # Posture-change fall at t=4.0s (idx 200): moderate 13 m/s^2 transient -> sustained lying
    t_idx = 200
    accel[t_idx : t_idx + 10] = np.array([8.0, 5.0, 9.0])
    gyro[t_idx : t_idx + 10] = np.array([45.0, 30.0, 15.0])
    accel[t_idx + 10 :] = np.array([9.7, 0.2, 0.8])

    params = FallV3Params(soft_accel_thresh=11.0, posture_angle_deg=45.0, confirm_duration_s=2.0)
    events = detect_falls_v3(accel, gyro, fs=fs, params=params)
    assert len(events) == 1
    trig_s, conf_s = events[0]
    assert trig_s == pytest.approx(4.0, abs=0.25)
    assert conf_s - trig_s == pytest.approx(params.post_delay_s + params.confirm_duration_s, abs=0.05)


def test_sim_v3_determinism_and_9_classes() -> None:
    prof = make_subject_profile(120)
    for cls in ACTIVITY_CLASSES_V3:
        r1 = simulate_v3_run(cls, prof, duration_s=10.0, seed=777, inject_artifacts=False)
        r2 = simulate_v3_run(cls, prof, duration_s=10.0, seed=777, inject_artifacts=False)
        assert np.allclose(r1.accel, r2.accel)
        assert r1.activity_labels[0] == cls

    for ft in FALL_TYPES_V3:
        rf = simulate_v3_run(ft, prof, duration_s=20.0, seed=888, inject_artifacts=False)
        assert len(rf.fall_times_s) == 1


def test_eval_v3_split_disjoint_and_dev_tuning() -> None:
    cfg = EvalV3Config()
    assert set(cfg.dev_subjects).isdisjoint(set(cfg.test_subjects))
    assert len(cfg.test_subjects) >= 30
    assert cfg.fall_runs_per_type * len(FALL_TYPES_V3) >= 150
    assert cfg.normal_runs_count * cfg.normal_run_duration_s / 3600.0 >= 48.0
    assert len(compute_v3_manifest_sha256(cfg)) == 64

    best, grid = tune_fall_v3_on_dev(cfg.dev_subjects[:2])
    assert len(grid) == 12
    assert isinstance(best, FallV3Params)


def test_run_evaluation_v3_end_to_end_tiny() -> None:
    tiny_cfg = EvalV3Config(
        dev_subjects=(0, 1),
        test_subjects=(120, 121),
        fall_runs_per_type=1,
        normal_runs_count=2,
        normal_run_duration_s=24.0,
    )
    res = run_evaluation_v3(tiny_cfg)
    assert res["n_test_subjects"] == 2
    assert "v3_detector" in res["fall_detectors_comparison"]
    assert res["fall_detectors_comparison"]["v3_detector"]["overall_total"] == 5
