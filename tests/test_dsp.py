"""Tests for wearmon.dsp: analytic DSP checks, resampling, steps, falls, quality, classifier."""

from __future__ import annotations

import numpy as np
import pytest

from wearmon.dsp import (
    ActivityClassifier,
    assess_data_quality,
    butter_bandpass_filter,
    detect_falls,
    detect_hr_anomalies,
    detect_steps,
    extract_window_features,
    resample_uniform,
)
from wearmon.sim import simulate_scenario


def test_analytic_sine_frequency_and_filter_attenuation() -> None:
    fs = 50.0
    t = np.arange(0.0, 6.0, 1.0 / fs)
    in_band = np.sin(2.0 * np.pi * 2.0 * t)  # 2.0 Hz (inside 0.8..4.0 Hz)
    out_band = np.sin(2.0 * np.pi * 15.0 * t)  # 15.0 Hz (outside passband)

    feats = extract_window_features(
        np.column_stack([np.zeros_like(t), np.zeros_like(t), 9.81 + in_band]),
        np.zeros((len(t), 3)),
        np.full(len(t), 70.0),
        fs=fs,
    )
    assert feats[6] == pytest.approx(2.0, abs=0.25)  # dominant frequency

    filtered_in = butter_bandpass_filter(in_band, fs=fs, low_hz=0.8, high_hz=4.0)
    filtered_out = butter_bandpass_filter(out_band, fs=fs, low_hz=0.8, high_hz=4.0)
    assert np.std(filtered_in[50:-50]) > 0.65
    assert np.std(filtered_out[50:-50]) < 0.03


def test_resample_uniform_handles_unsorted_and_large_gaps() -> None:
    ts = np.array([0.0, 40.0, 20.0, 60.0, 1000.0, 1020.0])
    vals = np.array([0.0, 2.0, 1.0, 3.0, 50.0, 51.0])
    grid, out, gap_mask = resample_uniform(ts, vals, target_hz=50.0, max_gap_ms=200.0)
    assert np.all(np.diff(grid) > 0)
    assert np.any(gap_mask)
    assert np.all(np.isnan(out[gap_mask]))
    assert out[1] == pytest.approx(1.0, abs=1e-6)


def test_step_detector_on_synthetic_walk() -> None:
    run = simulate_scenario("walking", duration_s=20.0, seed=21)
    detected, _ = detect_steps(run.accel, fs=run.sample_rate_hz)
    rel_err = abs(detected - run.true_steps) / max(1, run.true_steps)
    assert rel_err < 0.15


@pytest.mark.parametrize(
    "scenario,expect_fall",
    [
        pytest.param("fall_event", True, id="true_fall"),
        pytest.param("hard_sit", False, id="hard_sit_neg"),
        pytest.param("device_drop", False, id="device_drop_neg"),
        pytest.param("arm_wave", False, id="arm_wave_neg"),
        pytest.param("walking", False, id="walking_neg"),
    ],
)
def test_fall_detector_vs_hard_negatives(scenario: str, expect_fall: bool) -> None:
    run = simulate_scenario(scenario, duration_s=15.0, seed=15)
    falls = detect_falls(run.accel, run.gyro, fs=run.sample_rate_hz)
    assert (len(falls) > 0) == expect_fall


def test_hr_anomaly_and_quality_flags() -> None:
    run_anom = simulate_scenario("hr_anomaly", duration_s=16.0, seed=33)
    events = detect_hr_anomalies(run_anom.heart_rate, fs=run_anom.sample_rate_hz)
    assert len(events) >= 1

    run_drop = simulate_scenario("sensor_dropout", duration_s=12.0, seed=33)
    q = assess_data_quality(run_drop.accel, run_drop.heart_rate, run_drop.skin_temp)
    assert np.any(q.dropout_mask)
    assert q.any_issue_fraction > 0.05


def test_activity_classifier_run_level_split() -> None:
    train_runs = [
        simulate_scenario(act, duration_s=12.0, seed=s)
        for act in ("sitting", "walking", "running", "sleeping")
        for s in (1, 2)
    ]
    test_runs = [
        simulate_scenario(act, duration_s=12.0, seed=99)
        for act in ("sitting", "walking", "running", "sleeping")
    ]
    clf = ActivityClassifier(random_state=42).fit(train_runs)
    for run in test_runs:
        preds = clf.predict_run(run)
        assert len(preds) > 0
        assert preds.count(run.scenario) / len(preds) >= 0.8
