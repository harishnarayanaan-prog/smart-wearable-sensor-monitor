"""Tests for wearmon.sim: determinism and ground-truth consistency."""

from __future__ import annotations

import numpy as np
import pytest

from wearmon.sim import run_to_packets, simulate_scenario


def test_sim_deterministic_by_seed() -> None:
    r1 = simulate_scenario("walking", duration_s=12.0, seed=77)
    r2 = simulate_scenario("walking", duration_s=12.0, seed=77)
    assert np.array_equal(r1.timestamps_ms, r2.timestamps_ms)
    assert np.allclose(r1.accel, r2.accel)
    assert np.allclose(r1.heart_rate, r2.heart_rate)
    assert r1.true_steps == r2.true_steps


@pytest.mark.parametrize(
    "scenario,expected_fall",
    [
        pytest.param("sitting", False, id="sitting"),
        pytest.param("walking", False, id="walking"),
        pytest.param("running", False, id="running"),
        pytest.param("sleeping", False, id="sleeping"),
        pytest.param("fall_event", True, id="fall_event"),
        pytest.param("hard_sit", False, id="hard_sit"),
        pytest.param("device_drop", False, id="device_drop"),
        pytest.param("arm_wave", False, id="arm_wave"),
    ],
)
def test_ground_truth_labels_consistent(scenario: str, expected_fall: bool) -> None:
    run = simulate_scenario(scenario, duration_s=15.0, seed=10)
    assert len(run.activity_labels) == len(run.timestamps_ms)
    assert (len(run.fall_times_s) > 0) == expected_fall
    if scenario == "walking":
        assert 20 <= run.true_steps <= 40
    elif scenario == "running":
        assert 35 <= run.true_steps <= 60
    elif scenario in ("sitting", "sleeping"):
        assert run.true_steps == 0

    packets = run_to_packets(run, stride=10)
    assert len(packets) == len(run.timestamps_ms) // 10
