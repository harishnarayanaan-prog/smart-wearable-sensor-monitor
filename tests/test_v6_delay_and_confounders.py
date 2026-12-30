"""Tests for corrected detection delay, chest-relevant confounders, and TEST v6 manifest."""

from __future__ import annotations

import numpy as np

from wearmon.dsp_v4 import FallV4Params, detect_falls_v4
from wearmon.eval import EvalV3Config
from wearmon.eval_v4 import EvalV4Config
from wearmon.eval_v5 import EvalV5Config
from wearmon.eval_v6 import EvalV6Config, compute_v6_manifest_sha256, run_eval_v6
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v6 import NEW_CONFOUNDERS_V6, simulate_v6_run


def test_hand_computed_detection_delay_v4() -> None:
    """Verify detect_falls_v4 emits confirmation-completion time, not impact-onset time."""
    fs = 50.0
    n = int(20.0 * fs)
    wrist_acc = np.zeros((n, 3), dtype=np.float64)
    wrist_acc[:, 2] = 9.81
    wrist_gyro = np.zeros((n, 3), dtype=np.float64)
    chest_acc = np.zeros((n, 3), dtype=np.float64)
    chest_acc[:, 2] = 9.81
    alt = np.full(n, 10.0, dtype=np.float64)

    # Synthetic fall onset at exactly t = 8.0 s (sample 400)
    onset_s = 8.0
    onset_idx = int(onset_s * fs)
    wrist_acc[onset_idx : onset_idx + 5] = np.array([25.0, 0.0, 5.0])
    wrist_gyro[onset_idx : onset_idx + 5] = np.array([150.0, 0.0, 0.0])
    # Horizontal lying posture after onset
    chest_acc[onset_idx + 5 :] = np.array([9.81, 0.0, 0.0])
    alt[onset_idx + 10 :] = 9.0

    params = FallV4Params(confirm_duration_s=2.0)
    dets = detect_falls_v4(
        wrist_acc,
        wrist_gyro,
        altitude_m=alt,
        chest_accel=chest_acc,
        fs=fs,
        params=params,
    )
    assert len(dets) >= 1
    alarm_s = dets[0][0]
    # Hand-computed: onset (8.0s) + int(round(0.25 * 50))/50 (0.24s) + confirm_duration (2.0s) = 10.24s
    expected_delay_s = int(round(0.25 * fs)) / fs + params.confirm_duration_s
    assert abs((alarm_s - onset_s) - expected_delay_s) < 1e-6


def test_sim_v6_new_chest_confounders() -> None:
    prof = make_subject_profile(7)
    for conf in NEW_CONFOUNDERS_V6:
        run = simulate_v6_run(conf, prof, duration_s=24.0, seed=40)
        assert run.base.scenario == conf
        assert run.base.fall_times_s == []
        assert run.chest_accel.shape == (len(run.base.timestamps_ms), 3)


def test_v6_manifest_disjoint_and_smoke() -> None:
    c3 = EvalV3Config()
    c4 = EvalV4Config()
    c5 = EvalV5Config()
    c6 = EvalV6Config()
    assert len(c6.test_subjects) >= 30
    assert set(c6.test_subjects).isdisjoint(set(c3.dev_subjects))
    assert set(c6.test_subjects).isdisjoint(set(c3.test_subjects))
    assert set(c6.test_subjects).isdisjoint(set(c4.test_subjects))
    assert set(c6.test_subjects).isdisjoint(set(c5.test_subjects))
    assert c6.fall_runs_per_type * 5 >= 150
    assert c6.normal_runs_count * c6.normal_run_duration_s / 3600.0 >= 200.0

    small_cfg = EvalV6Config(
        test_subjects=tuple(range(700, 705)),
        fall_runs_per_type=1,
        normal_runs_count=6,
        normal_run_duration_s=24.0,
    )
    res = run_eval_v6(
        small_cfg,
        dev_falls_per_type=1,
        dev_normal_count=6,
        dev_normal_dur_s=24.0,
    )
    assert res["manifest_sha256"] == compute_v6_manifest_sha256(small_cfg)
    assert "v4_wrist_plus_barometer_plus_chest" in res["test_v6_detectors"]
