"""Phase 3 (v5): DEV threshold selection for v4 and locked TEST v5 evaluation + ablation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from wearmon.dsp import FallParams, FallV3Params, detect_falls, detect_falls_v3
from wearmon.dsp_v4 import FallV4Params, detect_falls_v4
from wearmon.eval import EVAL_LABEL, poisson_rate_ci, wilson_ci
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v3 import FALL_TYPES_V3
from wearmon.sim_v5 import CONFOUNDERS_V5, MultiSensorRun, simulate_v5_run


@dataclass(frozen=True)
class EvalV5Config:
    """Locked TEST v5 manifest (35 disjoint subjects, 150 falls, 200.0 normal hours)."""

    test_subjects: tuple[int, ...] = tuple(range(600, 635))
    fall_runs_per_type: int = 30
    normal_runs_count: int = 1200
    normal_run_duration_s: float = 600.0
    fall_seed_base: int = 23000
    normal_seed_base: int = 24000
    max_fa_per_hour_budget: float = 0.1


def compute_v5_manifest_sha256(cfg: EvalV5Config | None = None) -> str:
    """Return deterministic SHA-256 hash of the locked TEST v5 manifest."""
    c = cfg or EvalV5Config()
    payload = {
        "test_subjects": list(c.test_subjects),
        "fall_types": list(FALL_TYPES_V3),
        "confounders": list(CONFOUNDERS_V5),
        "fall_runs_per_type": c.fall_runs_per_type,
        "normal_runs_count": c.normal_runs_count,
        "normal_run_duration_s": c.normal_run_duration_s,
        "fall_seed_base": c.fall_seed_base,
        "normal_seed_base": c.normal_seed_base,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _eval_multisensor_detector(
    falls_by_type: dict[str, list[MultiSensorRun]],
    normal_runs: list[MultiSensorRun],
    detector_fn: Callable[[MultiSensorRun], list[tuple[float, float]]],
    normal_hours: float,
) -> dict[str, Any]:
    total_tp = 0
    total_falls = 0
    delays: list[float] = []
    per_fall_type: dict[str, Any] = {}

    for ft, runs in falls_by_type.items():
        tp = 0
        for run in runs:
            dets = detector_fn(run)
            true_t = run.base.fall_times_s[0]
            det_times = [d[0] if isinstance(d, tuple) else float(d) for d in dets]
            matched = [t for t in det_times if -1.0 <= (t - true_t) <= 6.0]
            if matched:
                tp += 1
                delays.append(max(0.0, matched[0] - true_t))
        n_ft = len(runs)
        total_tp += tp
        total_falls += n_ft
        sens, lo, hi = wilson_ci(tp, n_ft)
        per_fall_type[ft] = {
            "tp": tp,
            "total": n_ft,
            "sensitivity": sens,
            "wilson_95": [lo, hi],
        }

    fa = 0
    fa_by_confounder: dict[str, int] = {}
    for run in normal_runs:
        dets = detector_fn(run)
        if dets:
            fa += len(dets)
            fa_by_confounder[run.base.scenario] = (
                fa_by_confounder.get(run.base.scenario, 0) + len(dets)
            )

    ov_sens, ov_lo, ov_hi = wilson_ci(total_tp, total_falls)
    fa_rate, fa_lo, fa_hi = poisson_rate_ci(fa, normal_hours)
    return {
        "tp": total_tp,
        "total_falls": total_falls,
        "overall_sensitivity": ov_sens,
        "overall_sensitivity_wilson_95": [ov_lo, ov_hi],
        "per_fall_type": per_fall_type,
        "false_alarms": fa,
        "false_alarms_by_confounder": fa_by_confounder,
        "false_alarms_per_hour": fa_rate,
        "false_alarms_per_hour_poisson_95": [fa_lo, fa_hi],
        "delay_median_s": float(np.median(delays)) if delays else None,
        "delay_p90_s": float(np.percentile(delays, 90)) if delays else None,
        "delay_max_s": float(np.max(delays)) if delays else None,
    }


def build_dev_v5_dataset(
    falls_per_type: int = 10,
    normal_count: int = 300,
    normal_dur_s: float = 120.0,
) -> tuple[dict[str, list[MultiSensorRun]], list[MultiSensorRun], float]:
    """Build DEV dataset using subjects 100..119 (disjoint from TEST v5 600..634)."""
    dev_subjects = [make_subject_profile(sid) for sid in range(100, 120)]
    falls: dict[str, list[MultiSensorRun]] = {ft: [] for ft in FALL_TYPES_V3}
    for ft_idx, ft in enumerate(FALL_TYPES_V3):
        for i in range(falls_per_type):
            subj = dev_subjects[(ft_idx * falls_per_type + i) % len(dev_subjects)]
            falls[ft].append(simulate_v5_run(ft, subj, duration_s=24.0, seed=21000 + ft_idx * 100 + i))

    normals: list[MultiSensorRun] = []
    for i in range(normal_count):
        subj = dev_subjects[i % len(dev_subjects)]
        sc = CONFOUNDERS_V5[i % len(CONFOUNDERS_V5)]
        normals.append(simulate_v5_run(sc, subj, duration_s=normal_dur_s, seed=22000 + i))

    return falls, normals, (normal_count * normal_dur_s) / 3600.0


def sweep_v4_on_dev(
    dev_falls: dict[str, list[MultiSensorRun]],
    dev_normals: list[MultiSensorRun],
    normal_hours: float,
    max_fa_per_hour: float = 0.1,
) -> tuple[FallV4Params, list[dict[str, Any]]]:
    """Sweep pre-registered fixed grid of FallV4Params on DEV under FA budget."""
    fixed_grid = [
        (0.30, 50.0, 10.0),
        (0.35, 50.0, 10.0),
        (0.45, 55.0, 10.5),
        (0.50, 55.0, 10.5),
        (0.55, 60.0, 11.0),
        (0.65, 60.0, 11.5),
    ]
    rows: list[dict[str, Any]] = []
    for alt_drop, ang, soft_a in fixed_grid:
        cand = FallV4Params(
            alt_drop_thresh_m=alt_drop,
            posture_angle_deg=ang,
            soft_accel_thresh=soft_a,
        )
        m = _eval_multisensor_detector(
            dev_falls,
            dev_normals,
            lambda r, p=cand: detect_falls_v4(
                r.base.accel,
                r.base.gyro,
                altitude_m=r.altitude_m,
                chest_accel=r.chest_accel,
                chest_gyro=r.chest_gyro,
                fs=r.base.sample_rate_hz,
                params=p,
            ),
            normal_hours,
        )
        rows.append(
            {
                "params": asdict(cand),
                "overall_sensitivity": m["overall_sensitivity"],
                "false_alarms": m["false_alarms"],
                "false_alarms_per_hour": m["false_alarms_per_hour"],
            }
        )

    eligible = [r for r in rows if r["false_alarms_per_hour"] <= max_fa_per_hour]
    if not eligible:
        eligible = rows
    best = max(
        eligible,
        key=lambda r: (
            r["overall_sensitivity"],
            -r["false_alarms_per_hour"],
            r["params"]["alt_drop_thresh_m"],
        ),
    )
    return FallV4Params(**best["params"]), rows


def run_eval_v5(
    cfg: EvalV5Config | None = None,
    *,
    dev_falls_per_type: int = 10,
    dev_normal_count: int = 300,
    dev_normal_dur_s: float = 120.0,
) -> dict[str, Any]:
    """Run DEV threshold selection and single-shot locked TEST v5 evaluation + ablation."""
    c = cfg or EvalV5Config()
    manifest_sha = compute_v5_manifest_sha256(c)

    dev_falls, dev_normals, dev_hours = build_dev_v5_dataset(
        falls_per_type=dev_falls_per_type,
        normal_count=dev_normal_count,
        normal_dur_s=dev_normal_dur_s,
    )
    v4_params, dev_sweep = sweep_v4_on_dev(
        dev_falls, dev_normals, dev_hours, max_fa_per_hour=c.max_fa_per_hour_budget
    )

    subjects = [make_subject_profile(sid) for sid in c.test_subjects]
    test_falls: dict[str, list[MultiSensorRun]] = {ft: [] for ft in FALL_TYPES_V3}
    for ft_idx, ft in enumerate(FALL_TYPES_V3):
        for i in range(c.fall_runs_per_type):
            subj = subjects[(ft_idx * c.fall_runs_per_type + i) % len(subjects)]
            test_falls[ft].append(
                simulate_v5_run(
                    ft,
                    subj,
                    duration_s=24.0,
                    seed=c.fall_seed_base + ft_idx * 100 + i,
                )
            )

    test_normals: list[MultiSensorRun] = []
    for i in range(c.normal_runs_count):
        subj = subjects[i % len(subjects)]
        sc = CONFOUNDERS_V5[i % len(CONFOUNDERS_V5)]
        test_normals.append(
            simulate_v5_run(
                sc,
                subj,
                duration_s=c.normal_run_duration_s,
                seed=c.normal_seed_base + i,
            )
        )
    test_hours = (c.normal_runs_count * c.normal_run_duration_s) / 3600.0

    v3_budgeted = FallV3Params(
        impact_accel_thresh=24.0,
        impact_gyro_thresh=120.0,
        soft_accel_thresh=25.0,
        posture_angle_deg=75.0,
        confirm_duration_s=3.0,
    )

    detectors = {
        "v1_detector": lambda r: detect_falls(r.base.accel, r.base.gyro, fs=r.base.sample_rate_hz),
        "v2_detector": lambda r: detect_falls(
            r.base.accel,
            r.base.gyro,
            fs=r.base.sample_rate_hz,
            params=FallParams(impact_accel_thresh=26.0, impact_gyro_thresh=140.0),
        ),
        "v3_default": lambda r: detect_falls_v3(r.base.accel, r.base.gyro, fs=r.base.sample_rate_hz),
        "v3_budgeted": lambda r: detect_falls_v3(
            r.base.accel, r.base.gyro, fs=r.base.sample_rate_hz, params=v3_budgeted
        ),
        "v4_full": lambda r: detect_falls_v4(
            r.base.accel,
            r.base.gyro,
            altitude_m=r.altitude_m,
            chest_accel=r.chest_accel,
            chest_gyro=r.chest_gyro,
            fs=r.base.sample_rate_hz,
            params=v4_params,
        ),
    }

    ablation = {
        "wrist_only": lambda r: detect_falls_v4(
            r.base.accel, r.base.gyro, fs=r.base.sample_rate_hz, params=v4_params
        ),
        "wrist_plus_barometer": lambda r: detect_falls_v4(
            r.base.accel,
            r.base.gyro,
            altitude_m=r.altitude_m,
            fs=r.base.sample_rate_hz,
            params=v4_params,
        ),
        "wrist_plus_chest": lambda r: detect_falls_v4(
            r.base.accel,
            r.base.gyro,
            chest_accel=r.chest_accel,
            chest_gyro=r.chest_gyro,
            fs=r.base.sample_rate_hz,
            params=v4_params,
        ),
        "full_v4": detectors["v4_full"],
    }

    return {
        "label": EVAL_LABEL,
        "manifest_sha256": manifest_sha,
        "n_test_subjects": len(c.test_subjects),
        "test_hours": test_hours,
        "dev_hours": dev_hours,
        "dev_selected_v4_params": asdict(v4_params),
        "dev_sweep": dev_sweep,
        "test_v5_detectors": {
            name: _eval_multisensor_detector(test_falls, test_normals, fn, test_hours)
            for name, fn in detectors.items()
        },
        "test_v5_ablation": {
            name: _eval_multisensor_detector(test_falls, test_normals, fn, test_hours)
            for name, fn in ablation.items()
        },
    }
