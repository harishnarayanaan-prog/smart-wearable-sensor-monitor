"""Tests for wearmon.eval: interval math, manifest hash lock, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from wearmon.eval import (
    EvalSeeds,
    bootstrap_ci,
    compute_manifest_sha256,
    poisson_rate_ci,
    wilson_ci,
)


def test_wilson_ci_known_values() -> None:
    p, lo, hi = wilson_ci(8, 10)
    assert p == pytest.approx(0.8)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)
    assert lo <= p <= hi


def test_poisson_rate_ci_known_values() -> None:
    rate, lo, hi = poisson_rate_ci(0, 2.0)
    assert rate == 0.0
    assert lo == 0.0
    assert hi == pytest.approx(1.8444, abs=1e-3)

    rate2, lo2, hi2 = poisson_rate_ci(4, 2.0)
    assert rate2 == 2.0
    assert lo2 <= rate2 <= hi2


def test_bootstrap_ci_contains_point_estimate() -> None:
    vals = [0.85, 0.90, 0.88, 0.92, 0.87, 0.91]
    pt, lo, hi = bootstrap_ci(vals, stat_fn=np.mean, n_boot=300, seed=42)
    assert lo <= pt <= hi


def test_locked_test_manifest_hash_is_stable() -> None:
    seeds = EvalSeeds()
    h1 = compute_manifest_sha256(list(seeds.test_seeds))
    h2 = compute_manifest_sha256(list(seeds.test_seeds))
    assert h1 == h2
    assert len(h1) == 64
