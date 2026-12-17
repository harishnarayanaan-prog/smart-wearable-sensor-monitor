# Pre-Registered Evaluation Protocol (`wearmon`)

> **Disclaimer**: All data in this evaluation is **simulated; synthetic data; not validated on real wearers**. The author wrote both the simulator and the detectors, so these results characterise the internal software pipeline, not real-world clinical or hardware accuracy.

## 1. Seed Splits (Run-Level Isolation)

Splits are strictly by simulation run (never by sample):
- **DEV train seeds**: `1, 2, 3, 4, 5, 6` (used to fit the `ActivityClassifier` and its `StandardScaler` inside an `sklearn.pipeline.Pipeline`).
- **DEV validation seeds**: `10, 11, 12, 13, 14, 15` (used to verify detector thresholds and filter settings).
- **Locked TEST seeds**: `100..114` (15 independent runs per scenario, evaluated **once** after freezing thresholds).

Locked TEST manifest SHA-256:
```
5367ee52bc776f84487f9e117527030e6662b7bddcdf783203d33f780cc87d23
```

## 2. Metrics & Statistical Intervals

1. **Fall Detection**:
   - Sensitivity & Specificity with **Wilson 95% confidence intervals**.
   - False alarms per simulated hour of normal activity (`sitting`, `walking`, `running`) and hard negatives (`hard_sit`, `device_drop`, `arm_wave`) with **exact Poisson 95% CI**.
2. **Activity Classification**:
   - 4-class macro-F1 (`sitting`, `walking`, `running`, `sleeping`) with **run-level bootstrap 95% CI** and full confusion matrix.
3. **Step-Count Error**:
   - Median Absolute Percentage Error (MAPE %) per `walking` and `running` run with bootstrap 95% CI.
4. **Alert Latency**:
   - Median and p95 latency (ms) from simulated event onset to alert creation.
5. **Protocol Robustness**:
   - Packet recovery fraction and decoder crash count across a fixed 3×3 grid of `loss_rate` ∈ `{0.0, 0.05, 0.15}` × `corruption_rate` ∈ `{0.0, 0.05, 0.15}`.

---

## 3. Harder Simulator v2 Protocol (Leave-Subject-Out)

> **Label**: `simulated; synthetic; not validated on real wearers`.
> Prior v1 results are retained and labelled **"easy simulator v1"**.

- **Locked TEST v2 Manifest SHA-256**: `3f8aafcd0a8cdb4f155fc8c00ebe4427b96e460cf7bb7555bc8cf40c3e2bf55e`
- **Leave-Subject-Out Split (zero subject overlap)**:
  - **DEV**: subjects `0..7` (previously used DEV seeds `1..6, 10..15`), used to train `ActivityClassifier` and freeze thresholds.
  - **TEST v2**: 20 disjoint subjects `100..119`, new disjoint seeds `1000..1099`, evaluated **once** after freezing.
- **Subject Variability**: cadence `1.2–2.8 Hz`, amplitude `0.7–1.4x`, random 3D SO(3) sensor rotation, per-subject noise, bias drift, resting HR (`52–82 bpm`), skin temp (`35.5–37.2 °C`), plus occasional motion artifacts, dropouts, and saturation.
- **Metrics**:
  - Activity macro-F1 with **subject-level bootstrap 95% CI** and confusion matrix.
  - Fall sensitivity **per fall type** (`fall_forward`, `fall_backward`, `fall_sideways`, `fall_slow_collapse`, `fall_soft_bed`) and overall (Wilson 95% CI).
  - Specificity (Wilson 95% CI) and false alarms per simulated hour over **24.0 simulated hours** of normal activity + hard negatives (`sit_to_stand`, `stairs`, `jumping`, `cycling`, `arm_wave`, `device_drop`) with **exact Poisson 95% CI**.
  - Step-count error distribution (`median`, `p90`, `max`, and per-cadence-bucket `slow/medium/fast`).
  - Alert latency distribution (`median`, `p95`, `max`).
