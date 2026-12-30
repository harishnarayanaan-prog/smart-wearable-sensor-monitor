"""Phase 4 (v6): Corrected detection delay, chest confounders, DEV tuning, and locked TEST v6."""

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
from wearmon.sim_v5 import MultiSensorRun
from wearmon.sim_v6 import CONFOUNDERS_V6, simulate_v6_run


@dataclass(frozen=True)
class EvalV6Config:
    """Locked TEST v6 manifest (35 disjoint subjects, 150 falls, 200.0 normal hours)."""

    test_subjects: tuple[int, ...] = tuple(range(700, 735))
    fall_runs_per_type: int = 30
    normal_runs_count: int = 1200
    normal_run_duration_s: float = 600.0
    fall_seed_base: int = 33000
    normal_seed_base: int = 34000
    max_fa_per_hour_budget: float = 0.1


def compute_v6_manifest_sha256(cfg: EvalV6Config | None = None) -> str:
    """Return deterministic SHA-256 hash of the locked TEST v6 manifest."""
    c = cfg or EvalV6Config()
    payload = {
        "test_subjects": list(c.test_subjects),
        "fall_types": list(FALL_TYPES_V3),
        "confounders": list(CONFOUNDERS_V6),
        "fall_runs_per_type": c.fall_runs_per_type,
        "normal_runs_count": c.normal_runs_count,
        "normal_run_duration_s": c.normal_run_duration_s,
        "fall_seed_base": c.fall_seed_base,
        "normal_seed_base": c.normal_seed_base,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _eval_detector_v6(
    falls_by_type: dict[str, list[MultiSensorRun]],
    normal_runs: list[MultiSensorRun],
    alarm_time_fn: Callable[[MultiSensorRun], list[float]],
    normal_hours: float,
) -> dict[str, Any]:
    total_tp = 0
    total_falls = 0
    delays: list[float] = []
    per_fall_type: dict[str, Any] = {}

    for ft, runs in falls_by_type.items():
        tp = 0
        for run in runs:
            alarm_times = alarm_time_fn(run)
            true_t = run.base.fall_times_s[0]
            matched = [t for t in alarm_times if -0.5 <= (t - true_t) <= 8.0]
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
        alarms = alarm_time_fn(run)
        if alarms:
            fa += len(alarms)
            fa_by_confounder[run.base.scenario] = (
                fa_by_confounder.get(run.base.scenario, 0) + len(alarms)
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
        "delay_median_s": round(float(np.median(delays)), 4) if delays else None,
        "delay_p90_s": round(float(np.percentile(delays, 90)), 4) if delays else None,
        "delay_max_s": round(float(np.max(delays)), 4) if delays else None,
    }


def build_dev_v6_dataset(
    falls_per_type: int = 10,
    normal_count: int = 360,
    normal_dur_s: float = 120.0,
) -> tuple[dict[str, list[MultiSensorRun]], list[MultiSensorRun], float]:
    """Build DEV dataset using subjects 100..119 and all CONFOUNDERS_V6."""
    dev_subjects = [make_subject_profile(sid) for sid in range(100, 120)]
    falls: dict[str, list[MultiSensorRun]] = {ft: [] for ft in FALL_TYPES_V3}
    for ft_idx, ft in enumerate(FALL_TYPES_V3):
        for i in range(falls_per_type):
            subj = dev_subjects[(ft_idx * falls_per_type + i) % len(dev_subjects)]
            falls[ft].append(simulate_v6_run(ft, subj, duration_s=24.0, seed=31000 + ft_idx * 100 + i))

    normals: list[MultiSensorRun] = []
    for i in range(normal_count):
        subj = dev_subjects[i % len(dev_subjects)]
        sc = CONFOUNDERS_V6[i % len(CONFOUNDERS_V6)]
        normals.append(simulate_v6_run(sc, subj, duration_s=normal_dur_s, seed=32000 + i))

    return falls, normals, (normal_count * normal_dur_s) / 3600.0


def sweep_v4_on_dev_v6(
    dev_falls: dict[str, list[MultiSensorRun]],
    dev_normals: list[MultiSensorRun],
    normal_hours: float,
    max_fa_per_hour: float = 0.1,
) -> tuple[FallV4Params, list[dict[str, Any]]]:
    """Select FallV4Params on DEV v6 under <= max_fa_per_hour budget."""
    fixed_grid = [
        FallV4Params(alt_drop_thresh_m=0.35, posture_angle_deg=50.0, soft_accel_thresh=9.5),
        FallV4Params(alt_drop_thresh_m=0.45, posture_angle_deg=55.0, soft_accel_thresh=10.5),
        FallV4Params(alt_drop_thresh_m=0.55, posture_angle_deg=55.0, soft_accel_thresh=11.0),
        FallV4Params(alt_drop_thresh_m=0.60, posture_angle_deg=60.0, soft_accel_thresh=11.5),
        FallV4Params(alt_drop_thresh_m=0.70, posture_angle_deg=60.0, soft_accel_thresh=12.0),
        FallV4Params(
            alt_drop_thresh_m=0.75,
            posture_angle_deg=60.0,
            soft_accel_thresh=12.0,
            post_inactivity_std=0.40,
        ),
    ]
    sweep_rows: list[dict[str, Any]] = []
    best_under_budget: tuple[float, float, FallV4Params] | None = None
    best_fallback: tuple[float, float, FallV4Params] | None = None

    for params in fixed_grid:
        res = _eval_detector_v6(
            dev_falls,
            dev_normals,
            lambda r, prm=params: [
                d[0]
                for d in detect_falls_v4(
                    r.base.accel,
                    r.base.gyro,
                    altitude_m=r.altitude_m,
                    chest_accel=r.chest_accel,
                    chest_gyro=r.chest_gyro,
                    fs=r.base.sample_rate_hz,
                    params=prm,
                )
            ],
            normal_hours,
        )
        sens = float(res["overall_sensitivity"])
        fa_hr = float(res["false_alarms_per_hour"])
        sweep_rows.append(
            {
                "params": asdict(params),
                "sensitivity": sens,
                "fa_per_hour": fa_hr,
                "fa_by_confounder": res["false_alarms_by_confounder"],
            }
        )
        if fa_hr <= max_fa_per_hour and (
            best_under_budget is None
            or (sens, -fa_hr) > (best_under_budget[0], best_under_budget[1])
        ):
            best_under_budget = (sens, -fa_hr, params)
        if best_fallback is None or (-fa_hr, sens) > (best_fallback[0], best_fallback[1]):
            best_fallback = (-fa_hr, sens, params)

    chosen = best_under_budget[2] if best_under_budget is not None else best_fallback[2]  # type: ignore[index]
    return chosen, sweep_rows


def run_eval_v6(
    cfg: EvalV6Config | None = None,
    *,
    dev_falls_per_type: int = 10,
    dev_normal_count: int = 360,
    dev_normal_dur_s: float = 120.0,
) -> dict[str, Any]:
    """Run DEV threshold selection, then evaluate locked TEST v6 ONCE."""
    c = cfg or EvalV6Config()
    manifest_hash = compute_v6_manifest_sha256(c)

    dev_falls, dev_normals, dev_hours = build_dev_v6_dataset(
        falls_per_type=dev_falls_per_type,
        normal_count=dev_normal_count,
        normal_dur_s=dev_normal_dur_s,
    )
    chosen_v4, dev_sweep = sweep_v4_on_dev_v6(
        dev_falls,
        dev_normals,
        dev_hours,
        max_fa_per_hour=c.max_fa_per_hour_budget,
    )

    test_subjects = [make_subject_profile(sid) for sid in c.test_subjects]
    test_falls: dict[str, list[MultiSensorRun]] = {ft: [] for ft in FALL_TYPES_V3}
    for ft_idx, ft in enumerate(FALL_TYPES_V3):
        for i in range(c.fall_runs_per_type):
            subj = test_subjects[(ft_idx * c.fall_runs_per_type + i) % len(test_subjects)]
            test_falls[ft].append(
                simulate_v6_run(
                    ft,
                    subj,
                    duration_s=24.0,
                    seed=c.fall_seed_base + ft_idx * 1000 + i,
                )
            )

    test_hours = (c.normal_runs_count * c.normal_run_duration_s) / 3600.0

    v1_params = FallParams()
    v2_params = FallParams(
        impact_accel_thresh=20.0,
        impact_gyro_thresh=105.0,
        post_accel_std_max=1.6,
        post_gyro_mean_max=20.0,
    )
    v3_default = FallV3Params()
    v3_budgeted = FallV3Params(
        impact_accel_thresh=23.5,
        impact_gyro_thresh=130.0,
        soft_accel_thresh=15.0,
        posture_angle_deg=65.0,
        confirm_duration_s=3.5,
        post_accel_std_max=0.65,
        post_gyro_mean_max=10.0,
    )

    v1_delay = v1_params.post_delay_s + v1_params.post_window_s
    v2_delay = v2_params.post_delay_s + v2_params.post_window_s

    detectors: dict[str, Callable[[MultiSensorRun], list[float]]] = {
        "v1_default": lambda r: [
            t + v1_delay for t in detect_falls(r.base.accel, r.base.gyro, r.base.sample_rate_hz, v1_params)
        ],
        "v2_tuned": lambda r: [
            t + v2_delay for t in detect_falls(r.base.accel, r.base.gyro, r.base.sample_rate_hz, v2_params)
        ],
        "v3_default": lambda r: [
            d[1] for d in detect_falls_v3(r.base.accel, r.base.gyro, r.base.sample_rate_hz, v3_default)
        ],
        "v3_budgeted": lambda r: [
            d[1] for d in detect_falls_v3(r.base.accel, r.base.gyro, r.base.sample_rate_hz, v3_budgeted)
        ],
        "v4_wrist_only": lambda r: [
            d[1] if isinstance(d, tuple) else float(d)
            for d in detect_falls_v3(
                r.base.accel,
                r.base.gyro,
                fs=r.base.sample_rate_hz,
                params=FallV3Params(
                    impact_accel_thresh=chosen_v4.impact_accel_thresh,
                    impact_gyro_thresh=chosen_v4.impact_gyro_thresh,
                    soft_accel_thresh=chosen_v4.soft_accel_thresh,
                    posture_angle_deg=chosen_v4.posture_angle_deg,
                    confirm_duration_s=chosen_v4.confirm_duration_s,
                    refractory_s=chosen_v4.cooldown_s,
                ),
            )
        ],
        "v4_wrist_plus_barometer": lambda r: [
            d[0]
            for d in detect_falls_v4(
                r.base.accel,
                r.base.gyro,
                altitude_m=r.altitude_m,
                fs=r.base.sample_rate_hz,
                params=chosen_v4,
            )
        ],
        "v4_wrist_plus_chest": lambda r: [
            d[0]
            for d in detect_falls_v4(
                r.base.accel,
                r.base.gyro,
                chest_accel=r.chest_accel,
                chest_gyro=r.chest_gyro,
                fs=r.base.sample_rate_hz,
                params=chosen_v4,
            )
        ],
        "v4_wrist_plus_barometer_plus_chest": lambda r: [
            d[0]
            for d in detect_falls_v4(
                r.base.accel,
                r.base.gyro,
                altitude_m=r.altitude_m,
                chest_accel=r.chest_accel,
                chest_gyro=r.chest_gyro,
                fs=r.base.sample_rate_hz,
                params=chosen_v4,
            )
        ],
    }

    # Evaluate falls first (150 short 24s runs), then stream normal runs to keep RAM bounded.
    test_results: dict[str, dict[str, Any]] = {}
    fa_counts: dict[str, int] = {name: 0 for name in detectors}
    fa_by_conf: dict[str, dict[str, int]] = {name: {} for name in detectors}

    for name, fn in detectors.items():
        test_results[name] = _eval_detector_v6(test_falls, [], fn, test_hours)

    for i in range(c.normal_runs_count):
        subj = test_subjects[i % len(test_subjects)]
        sc = CONFOUNDERS_V6[i % len(CONFOUNDERS_V6)]
        nrun = simulate_v6_run(
            sc,
            subj,
            duration_s=c.normal_run_duration_s,
            seed=c.normal_seed_base + i,
        )
        for name, fn in detectors.items():
            alarms = fn(nrun)
            if alarms:
                fa_counts[name] += len(alarms)
                fa_by_conf[name][sc] = fa_by_conf[name].get(sc, 0) + len(alarms)

    for name in detectors:
        fa = fa_counts[name]
        fa_rate, fa_lo, fa_hi = poisson_rate_ci(fa, test_hours)
        test_results[name]["false_alarms"] = fa
        test_results[name]["false_alarms_by_confounder"] = fa_by_conf[name]
        test_results[name]["false_alarms_per_hour"] = fa_rate
        test_results[name]["false_alarms_per_hour_poisson_95"] = [fa_lo, fa_hi]

    return {
        "label": EVAL_LABEL,
        "manifest_sha256": manifest_hash,
        "test_subjects_count": len(c.test_subjects),
        "total_test_falls": sum(len(v) for v in test_falls.values()),
        "total_test_normal_hours": test_hours,
        "dev_hours": dev_hours,
        "chosen_v4_params": asdict(chosen_v4),
        "dev_sweep": dev_sweep,
        "test_v6_detectors": test_results,
    }
