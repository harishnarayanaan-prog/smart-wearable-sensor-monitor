"""Tests for wearmon.sim_v2 variability, leave-subject-out split, and eval.py coverage."""

from __future__ import annotations

import numpy as np
import pytest

from wearmon.eval import (
    EvalSeeds,
    EvalSeedsV2,
    bootstrap_ci,
    compute_v2_manifest_sha256,
    evaluate_protocol_robustness,
    poisson_rate_ci,
    run_evaluation,
    run_evaluation_v2,
    wilson_ci,
)
from wearmon.sim_v2 import FALL_TYPES_V2, make_subject_profile, simulate_v2_run


def test_subject_profile_variability_and_rotation_orthogonality() -> None:
    p1 = make_subject_profile(100)
    p2 = make_subject_profile(101)
    assert p1.cadence_hz != p2.cadence_hz
    assert p1.resting_hr != p2.resting_hr
    assert 1.2 <= p1.cadence_hz <= 2.8
    assert np.allclose(p1.rotation_matrix @ p1.rotation_matrix.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(p1.rotation_matrix) == pytest.approx(1.0, abs=1e-6)


def test_sim_v2_deterministic_by_seed() -> None:
    prof = make_subject_profile(105)
    r1 = simulate_v2_run("walking", prof, duration_s=10.0, seed=1001)
    r2 = simulate_v2_run("walking", prof, duration_s=10.0, seed=1001)
    assert np.allclose(r1.accel, r2.accel)
    assert np.allclose(r1.heart_rate, r2.heart_rate)
    assert r1.true_steps == r2.true_steps


@pytest.mark.parametrize("fall_type", FALL_TYPES_V2)
def test_sim_v2_fall_types_record_ground_truth(fall_type: str) -> None:
    prof = make_subject_profile(102)
    run = simulate_v2_run(fall_type, prof, duration_s=12.0, seed=1002)
    assert len(run.fall_times_s) == 1


def test_leave_subject_out_rejects_overlap() -> None:
    bad = EvalSeedsV2(dev_subjects=(0, 1, 100), test_subjects=(100, 101))
    with pytest.raises(ValueError, match="disjoint"):
        run_evaluation_v2(bad)


def test_eval_edge_cases_and_hand_computed_metrics() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)
    assert poisson_rate_ci(0, 0.0) == (0.0, 0.0, 0.0)
    assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
    assert bootstrap_ci([3.5]) == (3.5, 3.5, 3.5)
    assert len(compute_v2_manifest_sha256()) == 64

    grid = evaluate_protocol_robustness(loss_rates=(0.0, 0.1), corruption_rates=(0.0,), seed=100)
    assert len(grid) == 2
    assert all(r["decoder_crashes"] == 0 for r in grid)


def test_eval_v1_dev_and_v2_smoke() -> None:
    res_v1 = run_evaluation(
        EvalSeeds(dev_train_seeds=(1,), dev_val_seeds=(10,), test_seeds=(100,)),
        eval_split="dev",
    )
    assert res_v1["split"] == "dev"
    assert res_v1["fall_detection"]["sensitivity"] == 1.0

    res_v2 = run_evaluation_v2(
        EvalSeedsV2(
            dev_subjects=(0, 1),
            test_subjects=(100, 101),
            test_seeds=(1000, 1001),
        )
    )
    assert res_v2["n_test_subjects"] == 2
    assert res_v2["fall_detection"]["normal_hours_evaluated"] == 24.0
