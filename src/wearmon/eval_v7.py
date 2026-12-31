"""Phase 3 (v7): Leave-one-confounder-out (LOCO), minimax operating point, and locked TEST v7."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

from wearmon.dsp import FallV3Params, detect_falls_v3
from wearmon.dsp_v4 import FallV4Params, detect_falls_v4
from wearmon.eval import EVAL_LABEL, poisson_rate_ci
from wearmon.eval_v6 import _eval_detector_v6, build_dev_v6_dataset
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v3 import FALL_TYPES_V3
from wearmon.sim_v5 import MultiSensorRun
from wearmon.sim_v6 import CONFOUNDERS_V6
from wearmon.sim_v7 import CONFOUNDERS_V7, simulate_v7_run


@dataclass(frozen=True)
class EvalV7Config:
    """Locked TEST v7 manifest (35 disjoint subjects, 150 falls, 200.0 normal hours)."""

    test_subjects: tuple[int, ...] = tuple(range(800, 835))
    fall_runs_per_type: int = 30
    normal_runs_count: int = 1200
    normal_run_duration_s: float = 600.0
    fall_seed_base: int = 43000
    normal_seed_base: int = 44000
    max_fa_per_hour_budget: float = 0.1


def compute_v7_manifest_sha256(cfg: EvalV7Config | None = None) -> str:
    """Compute deterministic SHA-256 of the locked TEST v7 manifest."""
    c = cfg or EvalV7Config()
    payload = {
        "test_subjects": list(c.test_subjects),
        "fall_types": list(FALL_TYPES_V3),
        "confounders": list(CONFOUNDERS_V7),
        "fall_runs_per_type": c.fall_runs_per_type,
        "normal_runs_count": c.normal_runs_count,
        "normal_run_duration_s": c.normal_run_duration_s,
        "fall_seed_base": c.fall_seed_base,
        "normal_seed_base": c.normal_seed_base,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _v4_fixed_grid() -> list[FallV4Params]:
    return [
        FallV4Params(alt_drop_thresh_m=0.35, posture_angle_deg=50.0, soft_accel_thresh=9.5),
        FallV4Params(alt_drop_thresh_m=0.45, posture_angle_deg=55.0, soft_accel_thresh=10.5),
        FallV4Params(alt_drop_thresh_m=0.55, posture_angle_deg=55.0, soft_accel_thresh=11.0),
        FallV4Params(alt_drop_thresh_m=0.70, posture_angle_deg=60.0, soft_accel_thresh=12.0),
        FallV4Params(
            alt_drop_thresh_m=0.75,
            posture_angle_deg=60.0,
            soft_accel_thresh=12.0,
            post_inactivity_std=0.40,
        ),
    ]


def _v4_alarm_times(run: MultiSensorRun, params: FallV4Params) -> list[float]:
    return [
        d[0]
        for d in detect_falls_v4(
            run.base.accel,
            run.base.gyro,
            altitude_m=run.altitude_m,
            chest_accel=run.chest_accel,
            chest_gyro=run.chest_gyro,
            fs=run.base.sample_rate_hz,
            params=params,
        )
    ]


def run_loco_and_minimax_on_dev(max_fa_per_hour: float = 0.1) -> dict[str, Any]:
    """Run Leave-One-Confounder-Out (LOCO) on DEV (v6) and select minimax operating point."""
    dev_falls, dev_normals, _ = build_dev_v6_dataset(
        falls_per_type=10, normal_count=230, normal_dur_s=120.0
    )
    grid = _v4_fixed_grid()

    by_conf: dict[str, list[MultiSensorRun]] = {c: [] for c in CONFOUNDERS_V6}
    for run in dev_normals:
        by_conf.setdefault(run.base.scenario, []).append(run)

    grid_evals: list[dict[str, Any]] = []
    for params in grid:
        fn = lambda r, prm=params: _v4_alarm_times(r, prm)  # noqa: E731
        fall_res = _eval_detector_v6(dev_falls, [], fn, 0.0)
        conf_fa: dict[str, tuple[int, float]] = {}
        for c, runs in by_conf.items():
            hrs = (len(runs) * 120.0) / 3600.0
            fa_cnt = sum(len(fn(r)) for r in runs)
            rate = fa_cnt / hrs if hrs > 0 else 0.0
            conf_fa[c] = (fa_cnt, rate)
        grid_evals.append(
            {
                "params": params,
                "sensitivity": float(fall_res["overall_sensitivity"]),
                "conf_fa": conf_fa,
            }
        )

    loco_rows: list[dict[str, Any]] = []
    for withheld in CONFOUNDERS_V6:
        best_pt: dict[str, Any] | None = None
        fallback_pt: dict[str, Any] | None = None
        for ge in grid_evals:
            other_fa = sum(cnt for c, (cnt, _) in ge["conf_fa"].items() if c != withheld)
            other_hrs = sum(
                (len(by_conf[c]) * 120.0) / 3600.0 for c in CONFOUNDERS_V6 if c != withheld
            )
            other_rate = other_fa / other_hrs if other_hrs > 0 else 0.0
            sens = ge["sensitivity"]
            if other_rate <= max_fa_per_hour and (
                best_pt is None
                or (sens, -other_rate)
                > (
                    best_pt["sensitivity"],
                    -best_pt["other_rate"],
                )
            ):
                best_pt = {"ge": ge, "sensitivity": sens, "other_rate": other_rate}
            if fallback_pt is None or (-other_rate, sens) > (
                -fallback_pt["other_rate"],
                fallback_pt["sensitivity"],
            ):
                fallback_pt = {"ge": ge, "sensitivity": sens, "other_rate": other_rate}

        chosen = (best_pt or fallback_pt)["ge"]  # type: ignore[index]
        w_cnt, w_rate = chosen["conf_fa"][withheld]
        w_hrs = (len(by_conf[withheld]) * 120.0) / 3600.0
        _, po_lo, po_hi = poisson_rate_ci(w_cnt, w_hrs)
        loco_rows.append(
            {
                "confounder": withheld,
                "withheld_hours": round(w_hrs, 4),
                "withheld_fa": w_cnt,
                "fa_per_hour": round(w_rate, 4),
                "poisson_95": [po_lo, po_hi],
                "sensitivity": round(chosen["sensitivity"], 4),
            }
        )

    worst_loco = max(loco_rows, key=lambda r: r["fa_per_hour"])

    minimax_candidates = []
    for ge in grid_evals:
        worst_c_rate = max(rate for _, rate in ge["conf_fa"].values())
        minimax_candidates.append(
            (worst_c_rate <= max_fa_per_hour, -worst_c_rate, ge["sensitivity"], ge)
        )
    minimax_candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    minimax_ge = minimax_candidates[0][3]

    return {
        "loco_table": loco_rows,
        "worst_loco": worst_loco,
        "minimax_params": asdict(minimax_ge["params"]),
        "minimax_dev_sensitivity": minimax_ge["sensitivity"],
        "minimax_worst_dev_confounder_fa_per_hour": max(
            rate for _, rate in minimax_ge["conf_fa"].values()
        ),
    }


def _eval_one_normal_run(args: tuple[int, int, str, float, int, dict[str, Any]]) -> tuple[str, dict[str, int]]:
    idx, sid, sc, dur_s, seed, mm_dict = args
    subj = make_subject_profile(sid)
    run = simulate_v7_run(sc, subj, duration_s=dur_s, seed=seed)

    v3_b = FallV3Params(
        impact_accel_thresh=23.5,
        impact_gyro_thresh=130.0,
        soft_accel_thresh=15.0,
        posture_angle_deg=65.0,
        confirm_duration_s=3.5,
        post_accel_std_max=0.65,
        post_gyro_mean_max=10.0,
    )
    v4_old = FallV4Params(alt_drop_thresh_m=0.45, posture_angle_deg=55.0, soft_accel_thresh=10.5)
    v4_mm = FallV4Params(**mm_dict)

    fa_counts = {
        "v3_budgeted": len(detect_falls_v3(run.base.accel, run.base.gyro, run.base.sample_rate_hz, v3_b)),
        "v4_budgeted_v5": len(_v4_alarm_times(run, v4_old)),
        "v4_minimax": len(_v4_alarm_times(run, v4_mm)),
    }
    return sc, fa_counts


def run_eval_v7(cfg: EvalV7Config | None = None) -> dict[str, Any]:
    """Run LOCO + minimax selection on DEV, then evaluate locked TEST v7 ONCE."""
    c = cfg or EvalV7Config()
    manifest_hash = compute_v7_manifest_sha256(c)
    loco_res = run_loco_and_minimax_on_dev(max_fa_per_hour=c.max_fa_per_hour_budget)
    mm_dict = loco_res["minimax_params"]

    v3_b = FallV3Params(
        impact_accel_thresh=23.5,
        impact_gyro_thresh=130.0,
        soft_accel_thresh=15.0,
        posture_angle_deg=65.0,
        confirm_duration_s=3.5,
        post_accel_std_max=0.65,
        post_gyro_mean_max=10.0,
    )
    v4_old = FallV4Params(alt_drop_thresh_m=0.45, posture_angle_deg=55.0, soft_accel_thresh=10.5)
    v4_mm = FallV4Params(**mm_dict)

    test_subjects = [make_subject_profile(sid) for sid in c.test_subjects]
    test_falls: dict[str, list[MultiSensorRun]] = {ft: [] for ft in FALL_TYPES_V3}
    for ft_idx, ft in enumerate(FALL_TYPES_V3):
        for i in range(c.fall_runs_per_type):
            subj = test_subjects[(ft_idx * c.fall_runs_per_type + i) % len(test_subjects)]
            test_falls[ft].append(
                simulate_v7_run(
                    ft, subj, duration_s=24.0, seed=c.fall_seed_base + ft_idx * 1000 + i
                )
            )

    fall_fns = {
        "v3_budgeted": lambda r: [
            d[0] + v3_b.confirm_duration_s
            for d in detect_falls_v3(r.base.accel, r.base.gyro, r.base.sample_rate_hz, v3_b)
        ],
        "v4_budgeted_v5": lambda r: _v4_alarm_times(r, v4_old),
        "v4_minimax": lambda r: _v4_alarm_times(r, v4_mm),
    }

    fall_summaries = {
        name: _eval_detector_v6(test_falls, [], fn, 0.0) for name, fn in fall_fns.items()
    }

    tasks = [
        (
            i,
            c.test_subjects[i % len(c.test_subjects)],
            CONFOUNDERS_V7[i % len(CONFOUNDERS_V7)],
            c.normal_run_duration_s,
            c.normal_seed_base + i,
            mm_dict,
        )
        for i in range(c.normal_runs_count)
    ]

    hours_by_conf: dict[str, float] = {}
    fa_by_det_conf: dict[str, dict[str, int]] = {name: {} for name in fall_fns}
    workers = min(os.cpu_count() or 4, 8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sc, counts in pool.map(_eval_one_normal_run, tasks, chunksize=15):
            hours_by_conf[sc] = hours_by_conf.get(sc, 0.0) + c.normal_run_duration_s / 3600.0
            for name, cnt in counts.items():
                if cnt:
                    fa_by_det_conf[name][sc] = fa_by_det_conf[name].get(sc, 0) + cnt

    test_hours = (c.normal_runs_count * c.normal_run_duration_s) / 3600.0
    test_results: dict[str, Any] = {}
    for name, fsum in fall_summaries.items():
        fa_total = sum(fa_by_det_conf[name].values())
        fa_rate, fa_lo, fa_hi = poisson_rate_ci(fa_total, test_hours)
        fa_rates_by_conf: dict[str, Any] = {}
        for conf, hrs in sorted(hours_by_conf.items()):
            cnt = fa_by_det_conf[name].get(conf, 0)
            rate, lo, hi = poisson_rate_ci(cnt, hrs)
            fa_rates_by_conf[conf] = {
                "fa": cnt,
                "hours": round(hrs, 2),
                "fa_per_hour": rate,
                "poisson_95": [lo, hi],
            }
        test_results[name] = {
            **fsum,
            "false_alarms": fa_total,
            "false_alarms_by_confounder": fa_by_det_conf[name],
            "false_alarms_per_hour": fa_rate,
            "false_alarms_per_hour_poisson_95": [fa_lo, fa_hi],
            "fa_rates_by_confounder": fa_rates_by_conf,
        }

    return {
        "label": EVAL_LABEL,
        "manifest_sha256": manifest_hash,
        "test_subjects_count": len(c.test_subjects),
        "total_test_falls": sum(len(v) for v in test_falls.values()),
        "total_test_normal_hours": test_hours,
        "loco": loco_res,
        "test_v7_detectors": test_results,
    }


if __name__ == "__main__":
    res = run_eval_v7()
    with open("docs/results_v7.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("LOCO WORST:", res["loco"]["worst_loco"])
    print("MINIMAX PARAMS:", res["loco"]["minimax_params"])
    for name, d in res["test_v7_detectors"].items():
        print(
            name,
            "sens:",
            d["overall_sensitivity"],
            d["overall_sensitivity_wilson_95"],
            "FA/h:",
            d["false_alarms_per_hour"],
            d["false_alarms_per_hour_poisson_95"],
            "by_conf:",
            d["false_alarms_by_confounder"],
        )
