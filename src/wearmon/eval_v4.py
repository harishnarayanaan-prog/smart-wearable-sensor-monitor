"""Phase 2 (v4) false-alarm diagnosis, DEV operating-point sweep, and locked TEST v4 evaluation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from wearmon.dsp import FallParams, FallV3Params, detect_falls, detect_falls_v3
from wearmon.eval import EVAL_LABEL, EvalV3Config, _eval_detector_on_runs
from wearmon.sim import SimulationRun
from wearmon.sim_v2 import make_subject_profile
from wearmon.sim_v3 import CONFOUNDERS_V3, FALL_TYPES_V3, simulate_v3_run


def diagnose_false_alarms(
    normal_runs: list[SimulationRun],
    params: FallV3Params,
) -> dict[str, Any]:
    """Break false alarms down by confounder type and by detector stage (impact vs posture)."""
    by_confounder: Counter[str] = Counter()
    by_stage: Counter[str] = Counter()
    by_pair: Counter[str] = Counter()
    total = 0

    for run in normal_runs:
        dets = detect_falls_v3(run.accel, run.gyro, fs=run.sample_rate_hz, params=params)
        if not dets:
            continue
        acc_mag = np.linalg.norm(run.accel, axis=1)
        gyro_mag = np.linalg.norm(run.gyro, axis=1)
        for trig_s, _ in dets:
            idx = min(len(acc_mag) - 1, max(0, int(round(trig_s * run.sample_rate_hz))))
            is_impact = (
                acc_mag[idx] >= params.impact_accel_thresh
                and gyro_mag[idx] >= params.impact_gyro_thresh
            )
            stage = "impact" if is_impact else "posture"
            by_confounder[run.scenario] += 1
            by_stage[stage] += 1
            by_pair[f"{run.scenario}:{stage}"] += 1
            total += 1

    return {
        "total_false_alarms": total,
        "by_confounder": dict(by_confounder),
        "by_stage": dict(by_stage),
        "by_confounder_and_stage": dict(by_pair),
    }


def select_operating_point(
    sweep_rows: list[dict[str, Any]],
    max_fa_per_hour: float = 0.1,
) -> dict[str, Any]:
    """Select the operating point meeting max_fa_per_hour with highest sensitivity."""
    eligible = [r for r in sweep_rows if r["false_alarms_per_hour"] <= max_fa_per_hour]
    if not eligible:
        raise ValueError(
            f"No operating point meets false-alarm budget <= {max_fa_per_hour}/hr"
        )
    return max(
        eligible,
        key=lambda r: (
            r["overall_sensitivity"],
            -r["false_alarms_per_hour"],
            r["params"]["soft_accel_thresh"],
            r["params"]["confirm_duration_s"],
        ),
    )


def sweep_operating_points_on_dev(
    dev_falls_by_type: dict[str, list[SimulationRun]],
    dev_normals: list[SimulationRun],
    normal_hours: float,
    max_fa_per_hour: float = 0.1,
) -> tuple[FallV3Params, list[dict[str, Any]], dict[str, Any]]:
    """Sweep FallV3Params on DEV and choose the operating point within the FA budget."""
    rows: list[dict[str, Any]] = []
    grid = [
        (19.5, 105.0, 11.0, 45.0, 2.0),
        (19.5, 105.0, 14.0, 55.0, 2.0),
        (19.5, 105.0, 17.0, 60.0, 3.0),
        (22.0, 115.0, 17.0, 60.0, 3.0),
        (22.0, 115.0, 20.0, 65.0, 3.0),
        (24.0, 120.0, 17.0, 60.0, 3.0),
        (24.0, 120.0, 20.0, 65.0, 3.0),
        (24.0, 120.0, 22.0, 70.0, 3.0),
        (26.0, 140.0, 25.0, 75.0, 3.0),
        (28.0, 150.0, 999.0, 75.0, 3.0),
    ]
    for imp_a, imp_g, soft_a, ang, conf_s in grid:
        cand = FallV3Params(
            impact_accel_thresh=imp_a,
            impact_gyro_thresh=imp_g,
            soft_accel_thresh=soft_a,
            posture_angle_deg=ang,
            confirm_duration_s=conf_s,
        )
        metrics = _eval_detector_on_runs(
            dev_falls_by_type,
            dev_normals,
            lambda r, p=cand: detect_falls_v3(
                r.accel, r.gyro, fs=r.sample_rate_hz, params=p
            ),
            normal_hours,
        )
        rows.append(
            {
                "params": {
                    "impact_accel_thresh": cand.impact_accel_thresh,
                    "impact_gyro_thresh": cand.impact_gyro_thresh,
                    "soft_accel_thresh": cand.soft_accel_thresh,
                    "posture_angle_deg": cand.posture_angle_deg,
                    "confirm_duration_s": cand.confirm_duration_s,
                },
                "overall_sensitivity": metrics["overall_sensitivity"],
                "false_alarms": metrics["false_alarms"],
                "false_alarms_per_hour": metrics["false_alarms_per_hour"],
                "per_fall_type_sensitivity": {
                    ft: v["sensitivity"] for ft, v in metrics["per_fall_type"].items()
                },
            }
        )

    chosen = select_operating_point(rows, max_fa_per_hour=max_fa_per_hour)
    chosen_params = FallV3Params(**chosen["params"])
    return chosen_params, rows, chosen


@dataclass(frozen=True)
class EvalV4Config:
    """Locked TEST v4 manifest (disjoint subjects, >=150 falls, >=200 normal hours)."""

    test_subjects: tuple[int, ...] = tuple(range(500, 535))
    fall_runs_per_type: int = 30
    normal_runs_count: int = 1200
    normal_run_duration_s: float = 600.0
    fall_seed_base: int = 13000
    normal_seed_base: int = 14000
    max_fa_per_hour_budget: float = 0.1


def compute_v4_manifest_sha256(cfg: EvalV4Config | None = None) -> str:
    """Return deterministic SHA-256 hash of the locked TEST v4 manifest."""
    c = cfg or EvalV4Config()
    payload = {
        "test_subjects": list(c.test_subjects),
        "fall_types": list(FALL_TYPES_V3),
        "confounders": list(CONFOUNDERS_V3),
        "fall_runs_per_type": c.fall_runs_per_type,
        "normal_runs_count": c.normal_runs_count,
        "normal_run_duration_s": c.normal_run_duration_s,
        "fall_seed_base": c.fall_seed_base,
        "normal_seed_base": c.normal_seed_base,
        "max_fa_per_hour_budget": c.max_fa_per_hour_budget,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _build_v3_as_dev_runs() -> tuple[dict[str, list[SimulationRun]], list[SimulationRun], float]:
    """Reconstruct TEST v3 (now DEV) runs for diagnosis and threshold sweep."""
    c3 = EvalV3Config()
    dev_falls: dict[str, list[SimulationRun]] = {ft: [] for ft in FALL_TYPES_V3}
    seed_cursor = c3.fall_seed_base
    for ft in FALL_TYPES_V3:
        for i in range(c3.fall_runs_per_type):
            sid = c3.test_subjects[i % len(c3.test_subjects)]
            dev_falls[ft].append(
                simulate_v3_run(ft, make_subject_profile(sid), duration_s=24.0, seed=seed_cursor)
            )
            seed_cursor += 1

    dev_normals: list[SimulationRun] = []
    for i in range(c3.normal_runs_count):
        sid = c3.test_subjects[i % len(c3.test_subjects)]
        scen = CONFOUNDERS_V3[i % len(CONFOUNDERS_V3)]
        dev_normals.append(
            simulate_v3_run(
                scen,
                make_subject_profile(sid),
                duration_s=c3.normal_run_duration_s,
                seed=c3.normal_seed_base + i,
            )
        )
    normal_hours = c3.normal_runs_count * c3.normal_run_duration_s / 3600.0
    return dev_falls, dev_normals, normal_hours


def run_evaluation_v4(cfg: EvalV4Config | None = None) -> dict[str, Any]:
    """Diagnose v3 on DEV, sweep operating point under 0.1/hr budget, evaluate ONCE on TEST v4."""
    c = cfg or EvalV4Config()
    manifest_sha = compute_v4_manifest_sha256(c)

    # 1. DEV (former TEST v3): diagnose v3 and sweep operating point
    dev_falls, dev_normals, dev_hours = _build_v3_as_dev_runs()
    v3_params = FallV3Params(soft_accel_thresh=11.0, posture_angle_deg=45.0, confirm_duration_s=2.0)
    diagnosis = diagnose_false_alarms(dev_normals, v3_params)
    budgeted_params, dev_sweep, chosen_dev_row = sweep_operating_points_on_dev(
        dev_falls, dev_normals, dev_hours, max_fa_per_hour=c.max_fa_per_hour_budget
    )

    # 2. Locked TEST v4: 150 falls + 200.0 normal hours on 35 disjoint subjects
    test_falls: dict[str, list[SimulationRun]] = {ft: [] for ft in FALL_TYPES_V3}
    seed_cursor = c.fall_seed_base
    for ft in FALL_TYPES_V3:
        for i in range(c.fall_runs_per_type):
            sid = c.test_subjects[i % len(c.test_subjects)]
            test_falls[ft].append(
                simulate_v3_run(ft, make_subject_profile(sid), duration_s=24.0, seed=seed_cursor)
            )
            seed_cursor += 1

    test_normals: list[SimulationRun] = []
    for i in range(c.normal_runs_count):
        sid = c.test_subjects[i % len(c.test_subjects)]
        scen = CONFOUNDERS_V3[i % len(CONFOUNDERS_V3)]
        test_normals.append(
            simulate_v3_run(
                scen,
                make_subject_profile(sid),
                duration_s=c.normal_run_duration_s,
                seed=c.normal_seed_base + i,
            )
        )
    test_hours = c.normal_runs_count * c.normal_run_duration_s / 3600.0

    v1_params = FallParams(impact_accel_thresh=18.0, impact_gyro_thresh=90.0)
    v2_params = FallParams()

    detectors = {
        "v1_detector": _eval_detector_on_runs(
            test_falls,
            test_normals,
            lambda r: [
                (t, t + v1_params.post_delay_s + v1_params.post_window_s)
                for t in detect_falls(r.accel, r.gyro, fs=r.sample_rate_hz, params=v1_params)
            ],
            test_hours,
        ),
        "v2_detector": _eval_detector_on_runs(
            test_falls,
            test_normals,
            lambda r: [
                (t, t + v2_params.post_delay_s + v2_params.post_window_s)
                for t in detect_falls(r.accel, r.gyro, fs=r.sample_rate_hz, params=v2_params)
            ],
            test_hours,
        ),
        "v3_detector": _eval_detector_on_runs(
            test_falls,
            test_normals,
            lambda r: detect_falls_v3(r.accel, r.gyro, fs=r.sample_rate_hz, params=v3_params),
            test_hours,
        ),
        "v3_budgeted": _eval_detector_on_runs(
            test_falls,
            test_normals,
            lambda r: detect_falls_v3(r.accel, r.gyro, fs=r.sample_rate_hz, params=budgeted_params),
            test_hours,
        ),
    }

    return {
        "label": EVAL_LABEL,
        "manifest_sha256": manifest_sha,
        "n_test_subjects": len(c.test_subjects),
        "test_hours": round(test_hours, 2),
        "dev_diagnosis_v3": diagnosis,
        "dev_sweep": dev_sweep,
        "chosen_operating_point": chosen_dev_row,
        "chosen_params": asdict(budgeted_params),
        "test_v4_comparison": detectors,
    }
