"""Tests for Phase 2 (v4) false-alarm diagnosis, budget selection, and intervals."""

from __future__ import annotations

import pytest

from wearmon.dsp import FallV3Params
from wearmon.eval import EvalV3Config, poisson_rate_ci, wilson_ci
from wearmon.eval_v4 import (
    EvalV4Config,
    compute_v4_manifest_sha256,
    diagnose_false_alarms,
    run_evaluation_v4,
    select_operating_point,
    sweep_operating_points_on_dev,
)
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v3 import simulate_v3_run


def test_wilson_and_poisson_intervals() -> None:
    p, lo, hi = wilson_ci(150, 150)
    assert p == 1.0
    assert lo < 1.0 <= hi

    rate, p_lo, p_hi = poisson_rate_ci(0, 200.0)
    assert rate == 0.0
    assert p_lo == 0.0
    assert p_hi == pytest.approx(0.01844, abs=1e-4)

    rate2, p_lo2, p_hi2 = poisson_rate_ci(20, 48.0)
    assert rate2 == pytest.approx(20.0 / 48.0)
    assert p_lo2 < rate2 < p_hi2


def test_select_operating_point_budget_and_tiebreak() -> None:
    rows = [
        {
            "params": {"soft_accel_thresh": 11.0, "confirm_duration_s": 2.0},
            "overall_sensitivity": 1.0,
            "false_alarms_per_hour": 0.42,
        },
        {
            "params": {"soft_accel_thresh": 14.0, "confirm_duration_s": 2.0},
            "overall_sensitivity": 0.80,
            "false_alarms_per_hour": 0.05,
        },
        {
            "params": {"soft_accel_thresh": 17.0, "confirm_duration_s": 3.0},
            "overall_sensitivity": 0.80,
            "false_alarms_per_hour": 0.02,
        },
    ]
    chosen = select_operating_point(rows, max_fa_per_hour=0.1)
    assert chosen["false_alarms_per_hour"] == 0.02
    assert chosen["params"]["soft_accel_thresh"] == 17.0

    with pytest.raises(ValueError, match="false-alarm budget"):
        select_operating_point(rows[:1], max_fa_per_hour=0.1)


def test_v4_manifest_disjoint_subjects() -> None:
    c3 = EvalV3Config()
    c4 = EvalV4Config()
    assert len(c4.test_subjects) >= 30
    assert set(c4.test_subjects).isdisjoint(set(c3.dev_subjects))
    assert set(c4.test_subjects).isdisjoint(set(c3.test_subjects))
    assert c4.fall_runs_per_type * 5 >= 150
    assert c4.normal_runs_count * c4.normal_run_duration_s / 3600.0 >= 200.0
    assert compute_v4_manifest_sha256(c4) == compute_v4_manifest_sha256(c4)


def test_diagnose_and_sweep_on_small_dev() -> None:
    prof = make_subject_profile(1)
    dev_falls = {
        "fall_forward": [simulate_v3_run("fall_forward", prof, duration_s=24.0, seed=1)],
        "fall_slow_collapse": [simulate_v3_run("fall_slow_collapse", prof, duration_s=24.0, seed=2)],
    }
    dev_normals = [
        simulate_v3_run("arm_wave", prof, duration_s=60.0, seed=3),
        simulate_v3_run("sitting", prof, duration_s=60.0, seed=4),
    ]
    diag = diagnose_false_alarms(
        dev_normals, FallV3Params(soft_accel_thresh=11.0, posture_angle_deg=45.0, confirm_duration_s=2.0)
    )
    assert "by_confounder" in diag
    assert "by_stage" in diag

    params, rows, chosen = sweep_operating_points_on_dev(
        dev_falls, dev_normals, normal_hours=10.0, max_fa_per_hour=0.5
    )
    assert isinstance(params, FallV3Params)
    assert len(rows) == 10
    assert chosen["false_alarms_per_hour"] <= 0.5


def test_build_dev_v4_and_run_eval_v4_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "wearmon.eval_v4.EvalV3Config",
        lambda: EvalV3Config(
            test_subjects=(300, 301),
            fall_runs_per_type=1,
            normal_runs_count=4,
            normal_run_duration_s=24.0,
        ),
    )

    small_cfg = EvalV4Config(
        test_subjects=tuple(range(500, 505)),
        fall_runs_per_type=1,
        normal_runs_count=6,
        normal_run_duration_s=24.0,
    )
    res = run_evaluation_v4(small_cfg)
    assert res["manifest_sha256"] == compute_v4_manifest_sha256(small_cfg)
    assert "test_v4_comparison" in res
    assert set(res["test_v4_comparison"].keys()) == {
        "v1_detector",
        "v2_detector",
        "v3_detector",
        "v3_budgeted",
    }
