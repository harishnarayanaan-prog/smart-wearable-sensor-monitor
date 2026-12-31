"""Tests for v7 confounders, LOCO, minimax selection, and manifest hashing."""

from __future__ import annotations

from wearmon.eval_v7 import compute_v7_manifest_sha256, run_loco_and_minimax_on_dev
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v7 import NEW_CONFOUNDERS_V7, simulate_v7_run


def test_v7_confounders_and_manifest() -> None:
    subj = make_subject_profile(801)
    for sc in NEW_CONFOUNDERS_V7:
        run = simulate_v7_run(sc, subj, duration_s=24.0, seed=7001)
        assert run.base.scenario == sc
        assert len(run.altitude_m) == len(run.base.timestamps_ms)
    h1 = compute_v7_manifest_sha256()
    h2 = compute_v7_manifest_sha256()
    assert h1 == h2 and len(h1) == 64


def test_loco_and_minimax_on_dev() -> None:
    res = run_loco_and_minimax_on_dev()
    assert len(res["loco_table"]) > 0
    assert res["worst_loco"]["fa_per_hour"] >= 0.0
    assert "impact_accel_thresh" in res["minimax_params"]
