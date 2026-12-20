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

---

## Evaluation Protocol v3 (Multi-Stage Fall Detector & 9 Activity Classes)

> **Label**: All numbers produced under Protocol v3 are **simulated; synthetic; not validated on real wearers**.

- **DEV Split**: Earlier subjects `0..7` and former TEST v2 subjects `100..119` (`28` subjects total) are now DEV. Used to train the 9-class `ActivityClassifier` (subject-held-out, train-only `StandardScaler`) and select `FallV3Params` from the pre-registered grid.
- **Pre-Registered v3 Fall Grid (tuned on DEV only)**:
  - `soft_accel_thresh` ∈ `{11.0, 12.5, 14.0}` m/s²
  - `posture_angle_deg` ∈ `{45.0, 55.0}` deg
  - `confirm_duration_s` ∈ `{2.0, 2.5}` s
  - `impact_accel_thresh = 19.5` m/s², `impact_gyro_thresh = 105.0` deg/s, `post_accel_std_max = 1.2` m/s², `post_gyro_mean_max = 15.0` deg/s.
- **Locked TEST v3 Split (evaluated ONCE after freezing)**:
  - **Subjects**: `30` NEW disjoint subjects `120..149` (seeds `3000+`).
  - **Fall runs**: `150` fall runs (`30` per fall type across `fall_forward`, `fall_backward`, `fall_sideways`, `fall_slow_collapse`, `fall_soft_bed`).
  - **Normal & Confounder runs**: `48.0` simulated hours (`288` runs × `600 s`, or `576` runs × `300 s` — specifically `576` runs × `300 s` = `48.0` hours) covering `sitting`, `standing`, `lying` (deliberate slow lie-down), `walking`, `running`, `sleeping` (with sleep transitions), `stairs`, `cycling`, `jumping`, `sit_to_stand`, `arm_wave`, `device_drop`.
  - **Activity classes (9)**: `sitting`, `standing`, `lying`, `walking`, `running`, `sleeping`, `stairs`, `cycling`, `jumping` (subject-held-out evaluation).
- **Comparisons**: Evaluate `v1/v2` impact-only detector (`FallParams`) alongside `v3` multi-stage detector (`FallV3Params`) on the exact same locked TEST v3 data. Report per-fall-type sensitivity (Wilson 95%), specificity (Wilson 95%), false alarms/hour (exact Poisson 95% CI; note that `0` alarms over `48 h` only bounds the rate below `~0.0625/h`), detection delay distribution, activity macro-F1 (subject-level bootstrap 95% CI), per-class F1, and confusion matrix.
