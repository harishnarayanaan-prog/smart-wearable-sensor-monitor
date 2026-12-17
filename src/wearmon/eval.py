"""Pre-registered evaluation metrics, Wilson/Poisson/bootstrap intervals, and protocol robustness."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import confusion_matrix, f1_score

from wearmon.alerts import DEFAULT_HR_HIGH_RULE, AlertEngine, Severity
from wearmon.dsp import ActivityClassifier, detect_falls, detect_steps, windows_from_run
from wearmon.link import LinkConfig, SimulatedLink
from wearmon.protocol import TelemetryPacket, decode_packet, encode_packet
from wearmon.sim import ACTIVITY_CLASSES, SimulationRun, run_to_packets, simulate_scenario
from wearmon.sim_v2 import (
    FALL_TYPES_V2,
    HARD_NEGATIVES_V2,
    make_subject_profile,
    simulate_v2_run,
)

EVAL_LABEL = "simulated; synthetic data; not validated on real wearers"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def poisson_rate_ci(
    events: int, exposure: float, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Exact Poisson 95% confidence interval for event rate (events / exposure)."""
    if exposure <= 0.0:
        return 0.0, 0.0, 0.0
    rate = events / exposure
    lo = 0.0 if events == 0 else float(0.5 * chi2.ppf(alpha / 2.0, 2 * events) / exposure)
    hi = float(0.5 * chi2.ppf(1.0 - alpha / 2.0, 2 * (events + 1)) / exposure)
    return rate, lo, hi


def bootstrap_ci(
    values: list[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap 95% CI; ensures point estimate is bracketed in normal cases."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(stat_fn(arr))
    if len(arr) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boots[i] = float(stat_fn(sample))
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return point, min(lo, point), max(hi, point)


def test_manifest_payload(test_seeds: list[int]) -> dict[str, Any]:
    return {
        "label": EVAL_LABEL,
        "test_seeds": test_seeds,
        "scenarios": [
            "sitting",
            "walking",
            "running",
            "sleeping",
            "fall_event",
            "hard_sit",
            "device_drop",
            "arm_wave",
        ],
        "duration_s": 20.0,
        "sample_rate_hz": 50.0,
        "protocol_grid": {
            "loss_rates": [0.0, 0.05, 0.15],
            "corruption_rates": [0.0, 0.05, 0.15],
        },
    }


def compute_manifest_sha256(test_seeds: list[int]) -> str:
    raw = json.dumps(test_manifest_payload(test_seeds), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class EvalSeeds:
    dev_train_seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    dev_val_seeds: tuple[int, ...] = (10, 11, 12, 13, 14, 15)
    test_seeds: tuple[int, ...] = tuple(range(100, 115))


def evaluate_protocol_robustness(
    loss_rates: tuple[float, ...] = (0.0, 0.05, 0.15),
    corruption_rates: tuple[float, ...] = (0.0, 0.05, 0.15),
    seed: int = 100,
) -> list[dict[str, Any]]:
    """Measure packet recovery fraction across a grid of loss & corruption rates."""
    run = simulate_scenario("walking", duration_s=10.0, sample_rate_hz=50.0, seed=seed)
    packets = run_to_packets(run, stride=1)
    encoded = [encode_packet(p) for p in packets]

    rows: list[dict[str, Any]] = []
    for loss in loss_rates:
        for corrupt in corruption_rates:
            link = SimulatedLink(LinkConfig(seed=seed, loss_rate=loss, corruption_rate=corrupt))
            recovered = 0
            crashes = 0
            crc_rejected = 0
            for pkt, raw in zip(packets, encoded, strict=True):
                for d in link.transmit(raw, pkt.timestamp_ms):
                    try:
                        res = decode_packet(d.payload)
                    except Exception:
                        crashes += 1
                        continue
                    if isinstance(res, TelemetryPacket):
                        if not d.duplicated:
                            recovered += 1
                    else:
                        crc_rejected += 1
            rows.append(
                {
                    "loss_rate": loss,
                    "corruption_rate": corrupt,
                    "sent": len(packets),
                    "recovered": recovered,
                    "recovery_fraction": round(recovered / max(1, len(packets)), 4),
                    "crc_rejected": crc_rejected,
                    "decoder_crashes": crashes,
                }
            )
    return rows


def run_evaluation(seeds: EvalSeeds | None = None, eval_split: str = "test") -> dict[str, Any]:
    """Run the full pre-registered evaluation on DEV-val or locked TEST seeds."""
    cfg = seeds or EvalSeeds()
    eval_seeds = list(cfg.test_seeds if eval_split == "test" else cfg.dev_val_seeds)

    # 1. Train activity classifier strictly on DEV train seeds
    train_runs: list[SimulationRun] = [
        simulate_scenario(act, duration_s=20.0, seed=s)
        for act in ACTIVITY_CLASSES
        for s in cfg.dev_train_seeds
    ]
    clf = ActivityClassifier(random_state=42).fit(train_runs)

    # 2. Evaluate Activity Classification (run-level macro-F1 + bootstrap CI + confusion matrix)
    run_f1s: list[float] = []
    all_y_true: list[str] = []
    all_y_pred: list[str] = []
    for s in eval_seeds:
        y_true_run: list[str] = []
        y_pred_run: list[str] = []
        for act in ACTIVITY_CLASSES:
            run = simulate_scenario(act, duration_s=20.0, seed=s)
            _, y_w = windows_from_run(run)
            preds = clf.predict_run(run)
            y_true_run.extend(y_w)
            y_pred_run.extend(preds)
        run_f1s.append(
            float(f1_score(y_true_run, y_pred_run, labels=list(ACTIVITY_CLASSES), average="macro"))
        )
        all_y_true.extend(y_true_run)
        all_y_pred.extend(y_pred_run)

    overall_f1 = float(
        f1_score(all_y_true, all_y_pred, labels=list(ACTIVITY_CLASSES), average="macro")
    )
    _, f1_lo, f1_hi = bootstrap_ci(run_f1s, stat_fn=np.mean, n_boot=500, seed=42)
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(ACTIVITY_CLASSES)).tolist()

    # 3. Evaluate Fall Detection (true falls vs normal + hard negatives)
    tp = fn = tn = fp = 0
    normal_hours = 0.0
    false_alarms = 0
    alert_latencies_ms: list[float] = []
    engine = AlertEngine()

    for s in eval_seeds:
        fall_run = simulate_scenario("fall_event", duration_s=20.0, seed=s)
        det_falls = detect_falls(fall_run.accel, fall_run.gyro, fs=fall_run.sample_rate_hz)
        if det_falls and fall_run.fall_times_s:
            tp += 1
            # Record alert latency from fall impact timestamp to detection + alert raise
            det_ms = int(round(det_falls[0] * 1000.0))
            true_ms = int(round(fall_run.fall_times_s[0] * 1000.0))
            a = engine.raise_event_alert(
                fall_run.device_id,
                "FALL_DETECTED",
                Severity.CRITICAL,
                "Fall detected",
                event_time_ms=true_ms,
                raised_time_ms=max(true_ms, det_ms),
                cooldown_ms=0,
            )
            if a:
                alert_latencies_ms.append(float(a.latency_ms))
        else:
            fn += 1

        for neg_scen in ("sitting", "walking", "running", "hard_sit", "device_drop", "arm_wave"):
            neg_run = simulate_scenario(neg_scen, duration_s=20.0, seed=s)
            normal_hours += 20.0 / 3600.0
            det = detect_falls(neg_run.accel, neg_run.gyro, fs=neg_run.sample_rate_hz)
            if det:
                fp += 1
                false_alarms += len(det)
            else:
                tn += 1

    sens, sens_lo, sens_hi = wilson_ci(tp, tp + fn)
    spec, spec_lo, spec_hi = wilson_ci(tn, tn + fp)
    fa_rate, fa_lo, fa_hi = poisson_rate_ci(false_alarms, normal_hours)

    # 4. Step-count error (MAPE per walking/running run)
    step_apes: list[float] = []
    for s in eval_seeds:
        for act in ("walking", "running"):
            run = simulate_scenario(act, duration_s=20.0, seed=s)
            pred_steps, _ = detect_steps(run.accel, fs=run.sample_rate_hz)
            ape = abs(pred_steps - run.true_steps) / max(1, run.true_steps) * 100.0
            step_apes.append(ape)
    step_med, step_lo, step_hi = bootstrap_ci(step_apes, stat_fn=np.median, n_boot=500, seed=42)

    # 5. HR alert latency check
    for s in eval_seeds[:5]:
        hr_run = simulate_scenario("hr_anomaly", duration_s=20.0, seed=s)
        eng = AlertEngine()
        for ts_ms, hr_val in zip(hr_run.timestamps_ms, hr_run.heart_rate, strict=True):
            al = eng.evaluate_metric(
                hr_run.device_id, DEFAULT_HR_HIGH_RULE, float(hr_val), int(ts_ms), "HR high"
            )
            if al:
                alert_latencies_ms.append(float(al.latency_ms))

    lat_med, lat_lo, lat_hi = bootstrap_ci(
        alert_latencies_ms or [0.0], stat_fn=np.median, n_boot=300, seed=42
    )

    # 6. Protocol robustness grid
    proto_grid = evaluate_protocol_robustness(seed=eval_seeds[0])

    return {
        "label": EVAL_LABEL,
        "split": eval_split,
        "manifest_sha256": compute_manifest_sha256(list(cfg.test_seeds)),
        "activity_classification": {
            "macro_f1": round(overall_f1, 4),
            "run_mean_f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
            "classes": list(ACTIVITY_CLASSES),
            "confusion_matrix": cm,
        },
        "fall_detection": {
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
            "sensitivity": round(sens, 4),
            "sensitivity_wilson_ci95": [round(sens_lo, 4), round(sens_hi, 4)],
            "specificity": round(spec, 4),
            "specificity_wilson_ci95": [round(spec_lo, 4), round(spec_hi, 4)],
            "false_alarms_per_hour": round(fa_rate, 4),
            "false_alarms_poisson_ci95": [round(fa_lo, 4), round(fa_hi, 4)],
            "normal_hours_evaluated": round(normal_hours, 4),
        },
        "step_count_mape_pct": {
            "median": round(step_med, 2),
            "ci95": [round(step_lo, 2), round(step_hi, 2)],
        },
        "alert_latency_ms": {
            "median": round(lat_med, 1),
            "ci95": [round(lat_lo, 1), round(lat_hi, 1)],
            "p95": round(float(np.percentile(alert_latencies_ms or [0.0], 95)), 1),
        },
        "protocol_robustness": proto_grid,
    }


@dataclass(frozen=True, slots=True)
class EvalSeedsV2:
    dev_subjects: tuple[int, ...] = tuple(range(0, 8))
    dev_seeds: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15)
    test_subjects: tuple[int, ...] = tuple(range(100, 120))
    test_seeds: tuple[int, ...] = tuple(range(1000, 1100))


def compute_v2_manifest_sha256(cfg: EvalSeedsV2 | None = None) -> str:
    c = cfg or EvalSeedsV2()
    payload = {
        "label": EVAL_LABEL,
        "dev_subjects": list(c.dev_subjects),
        "test_subjects": list(c.test_subjects),
        "test_seeds": list(c.test_seeds),
        "fall_types": list(FALL_TYPES_V2),
        "hard_negatives": list(HARD_NEGATIVES_V2),
        "normal_hours_target": 24.0,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_evaluation_v2(cfg: EvalSeedsV2 | None = None) -> dict[str, Any]:
    """Run leave-subject-out v2 evaluation on 20 disjoint subjects & >=24h normal activity."""
    c = cfg or EvalSeedsV2()
    if not set(c.dev_subjects).isdisjoint(c.test_subjects):
        raise ValueError("DEV and TEST subjects must be disjoint")

    # 1. Train ActivityClassifier strictly on DEV subjects
    train_runs: list[SimulationRun] = []
    for sid in c.dev_subjects:
        prof = make_subject_profile(sid)
        for act in ACTIVITY_CLASSES:
            train_runs.append(simulate_v2_run(act, prof, duration_s=20.0, seed=100 + sid * 10))
    clf = ActivityClassifier(random_state=42).fit(train_runs)

    # 2. Activity classification on 20 disjoint TEST subjects (100+ runs)
    subj_f1s: list[float] = []
    all_y_true: list[str] = []
    all_y_pred: list[str] = []
    for idx, sid in enumerate(c.test_subjects):
        prof = make_subject_profile(sid)
        y_t_sub: list[str] = []
        y_p_sub: list[str] = []
        for a_idx, act in enumerate(ACTIVITY_CLASSES):
            seed = c.test_seeds[(idx * 4 + a_idx) % len(c.test_seeds)]
            run = simulate_v2_run(act, prof, duration_s=20.0, seed=seed)
            _, y_w = windows_from_run(run)
            preds = clf.predict_run(run)
            y_t_sub.extend(y_w)
            y_p_sub.extend(preds)
        subj_f1s.append(
            float(f1_score(y_t_sub, y_p_sub, labels=list(ACTIVITY_CLASSES), average="macro"))
        )
        all_y_true.extend(y_t_sub)
        all_y_pred.extend(y_p_sub)

    overall_f1 = float(
        f1_score(all_y_true, all_y_pred, labels=list(ACTIVITY_CLASSES), average="macro")
    )
    _, f1_lo, f1_hi = bootstrap_ci(subj_f1s, stat_fn=np.mean, n_boot=500, seed=42)
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(ACTIVITY_CLASSES)).tolist()

    # 3. Fall sensitivity per fall type & overall (100 fall runs = 20 subjects * 5 fall types)
    per_fall_type: dict[str, dict[str, Any]] = {}
    tp_all = fn_all = 0
    alert_latencies_ms: list[float] = []
    engine = AlertEngine()

    for ftype in FALL_TYPES_V2:
        tp_f = fn_f = 0
        for idx, sid in enumerate(c.test_subjects):
            prof = make_subject_profile(sid)
            seed = c.test_seeds[(idx * 5 + FALL_TYPES_V2.index(ftype)) % len(c.test_seeds)]
            run = simulate_v2_run(ftype, prof, duration_s=20.0, seed=seed)
            det = detect_falls(run.accel, run.gyro, fs=run.sample_rate_hz)
            if det:
                tp_f += 1
                tp_all += 1
                det_ms = int(round(det[0] * 1000.0))
                true_ms = int(round(run.fall_times_s[0] * 1000.0))
                al = engine.raise_event_alert(
                    run.device_id,
                    "FALL_DETECTED",
                    Severity.CRITICAL,
                    "Fall",
                    event_time_ms=true_ms,
                    raised_time_ms=max(true_ms, det_ms),
                    cooldown_ms=0,
                )
                if al:
                    alert_latencies_ms.append(float(al.latency_ms))
            else:
                fn_f += 1
                fn_all += 1
        s_val, s_lo, s_hi = wilson_ci(tp_f, tp_f + fn_f)
        per_fall_type[ftype] = {
            "tp": tp_f,
            "total": tp_f + fn_f,
            "sensitivity": round(s_val, 4),
            "wilson_ci95": [round(s_lo, 4), round(s_hi, 4)],
        }

    sens_all, sens_lo, sens_hi = wilson_ci(tp_all, tp_all + fn_all)

    # 4. >= 24 simulated hours of normal activity + hard negatives (120 runs * 720s = 24.0h)
    normal_scenarios = ACTIVITY_CLASSES + HARD_NEGATIVES_V2
    tn = fp = false_alarms = 0
    normal_hours = 0.0
    n_normal_runs = 120
    run_dur_s = 720.0
    for r_idx in range(n_normal_runs):
        sid = c.test_subjects[r_idx % len(c.test_subjects)]
        prof = make_subject_profile(sid)
        scen = normal_scenarios[r_idx % len(normal_scenarios)]
        seed = c.test_seeds[r_idx % len(c.test_seeds)] + r_idx
        run = simulate_v2_run(scen, prof, duration_s=run_dur_s, seed=seed)
        normal_hours += run_dur_s / 3600.0
        det = detect_falls(run.accel, run.gyro, fs=run.sample_rate_hz)
        if det:
            fp += 1
            false_alarms += len(det)
        else:
            tn += 1

    spec, spec_lo, spec_hi = wilson_ci(tn, tn + fp)
    fa_rate, fa_lo, fa_hi = poisson_rate_ci(false_alarms, normal_hours)

    # 5. Step-count error distribution + per-cadence-bucket error
    step_apes: list[float] = []
    buckets: dict[str, list[float]] = {"slow_1.2_1.7": [], "medium_1.7_2.2": [], "fast_2.2_2.8": []}
    for idx, sid in enumerate(c.test_subjects):
        prof = make_subject_profile(sid)
        for rep in range(3):
            seed = c.test_seeds[(idx * 3 + rep) % len(c.test_seeds)]
            run = simulate_v2_run(
                "walking", prof, duration_s=20.0, seed=seed, inject_artifacts=False
            )
            pred_steps, _ = detect_steps(run.accel, fs=run.sample_rate_hz)
            ape = abs(pred_steps - run.true_steps) / max(1, run.true_steps) * 100.0
            step_apes.append(ape)
            if prof.cadence_hz < 1.7:
                buckets["slow_1.2_1.7"].append(ape)
            elif prof.cadence_hz < 2.2:
                buckets["medium_1.7_2.2"].append(ape)
            else:
                buckets["fast_2.2_2.8"].append(ape)

    bucket_stats = {
        k: {
            "count": len(v),
            "median_mape_pct": round(float(np.median(v)), 2) if v else 0.0,
            "p90_mape_pct": round(float(np.percentile(v, 90)), 2) if v else 0.0,
        }
        for k, v in buckets.items()
    }

    lat_arr = alert_latencies_ms or [0.0]
    return {
        "label": EVAL_LABEL,
        "manifest_sha256": compute_v2_manifest_sha256(c),
        "n_test_subjects": len(c.test_subjects),
        "activity_classification": {
            "macro_f1": round(overall_f1, 4),
            "subject_bootstrap_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
            "classes": list(ACTIVITY_CLASSES),
            "confusion_matrix": cm,
        },
        "fall_detection": {
            "overall_tp": tp_all,
            "overall_total": tp_all + fn_all,
            "overall_sensitivity": round(sens_all, 4),
            "overall_sensitivity_wilson_ci95": [round(sens_lo, 4), round(sens_hi, 4)],
            "per_fall_type": per_fall_type,
            "specificity": round(spec, 4),
            "specificity_wilson_ci95": [round(spec_lo, 4), round(spec_hi, 4)],
            "false_alarms": false_alarms,
            "normal_hours_evaluated": round(normal_hours, 2),
            "false_alarms_per_hour": round(fa_rate, 4),
            "false_alarms_poisson_ci95": [round(fa_lo, 4), round(fa_hi, 4)],
        },
        "step_count_mape_pct": {
            "median": round(float(np.median(step_apes)), 2),
            "p90": round(float(np.percentile(step_apes, 90)), 2),
            "max": round(float(np.max(step_apes)), 2),
            "by_cadence_bucket": bucket_stats,
        },
        "alert_latency_ms": {
            "median": round(float(np.median(lat_arr)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
            "max": round(float(np.max(lat_arr)), 1),
        },
        "protocol_robustness": evaluate_protocol_robustness(seed=c.test_seeds[0]),
    }
