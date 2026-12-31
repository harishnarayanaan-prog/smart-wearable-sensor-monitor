# Evaluation Results (`wearmon`)

> **Label**: `simulated; synthetic data; not validated on real wearers` (**NOT A MEDICAL DEVICE**).
> The author wrote both the simulator and the detectors; these results characterise the internal software pipeline only.
> **Key finding:** A false-alarm budget estimated on known confounders can fail when new confounders appear.

## Evaluation v7 (Leave-One-Confounder-Out, Minimax Operating Point, and Locked TEST v7: 35 Disjoint Subjects, 150 Falls, 200.0 Normal Hours)

- **DEV designation:** TEST v6 is now **DEV**.
- **Locked TEST v7 manifest SHA-256**: `e613ca4b06c32f1f8348acfd08633af3ee519d5cf2b000a01cb4f1c378a76bcb` (`docs/results_v7.json`, evaluated once; subjects `800..834`).
- **New v7 confounders (`sim_v7.py`, illustrative assumptions):** `floor_stretching` (0.80 m slow drop + horizontal hold), `hugging` (12.5 m/s^2 brief chest-to-chest impact, upright), `vigorous_hair_brushing` (3.5 Hz wrist oscillation at 13.5 m/s^2, upright).

### 1. Leave-One-Confounder-Out (LOCO) on DEV (`FallV4Params`, `<= 0.1/h` budget)

- All 22 confounders other than `couch_lying`: `0` FA (`0.0000/h`, exact Poisson 95% CI `[0.0000, 11.0663]` over `0.3333 h` each) at `1.0000` DEV sensitivity.
- **Worst-case withheld confounder (`couch_lying`):** `7` FA over `0.3333 h` = **`21.0000/h`** (exact Poisson 95% CI `[8.4431, 43.2680]`), sensitivity `1.0000`.
- **Minimax operating point (`v4_minimax`, selected before TEST v7):** `alt_drop_thresh_m = 0.70 m`, `posture_angle_deg = 60.0 deg`, `soft_accel_thresh = 12.0 m/s^2`, `confirm_duration_s = 2.0 s`, `post_inactivity_std = 0.55 m/s^2` (worst-case DEV confounder FA = `0.0000/h`; sensitivity cost on DEV = `1.0000 -> 0.8067` on v6).

### 2. Locked TEST v7 Comparison (`150` falls, `200.0` normal hours across 26 confounders)

| Detector | TP / Total | Overall Sensitivity [Wilson 95%] | FA / 200h | FA Rate (/h) [Poisson 95%] | FA Breakdown by Confounder |
|---|---:|---:|---:|---:|---|
| `v3_budgeted` (wrist-only) | `131 / 150` | `0.8733` `[0.8106, 0.9174]` | `87` | `0.4350` `[0.3484, 0.5366]` | `arm_wave: 46` (`5.92/h`), `vigorous_hair_brushing: 35` (`4.57/h`), `pushups_floor: 6` (`0.78/h`) |
| `v4_budgeted_v5` (old v5 budget) | `150 / 150` | `1.0000` `[0.9750, 1.0000]` | `34` | `0.1700` `[0.1177, 0.2376]` | `couch_lying: 34` (`4.44/h`) |
| `v4_minimax` (minimax rule) | `129 / 150` | `0.8600` `[0.7954, 0.9066]` | `1` | `0.0050` `[0.0001, 0.0279]` | `couch_lying: 1` (`0.13/h`); `0` on all 3 new v7 confounders |

Per-fall-type sensitivity on TEST v7 (`30` runs per type, Wilson 95% CI):
- `v3_budgeted`: `fall_forward` `30/30` (`1.0000` `[0.8865, 1.0000]`), `fall_backward` `29/30` (`0.9667` `[0.8333, 0.9941]`), `fall_sideways` `30/30` (`1.0000` `[0.8865, 1.0000]`), `fall_slow_collapse` `21/30` (`0.7000` `[0.5212, 0.8334]`), `fall_soft_bed` `21/30` (`0.7000` `[0.5212, 0.8334]`).
- `v4_budgeted_v5`: `30/30` (`1.0000` `[0.8865, 1.0000]`) on all 5 fall types.
- `v4_minimax`: `fall_forward` `30/30` (`1.0000` `[0.8865, 1.0000]`), `fall_backward` `30/30` (`1.0000` `[0.8865, 1.0000]`), `fall_sideways` `30/30` (`1.0000` `[0.8865, 1.0000]`), `fall_slow_collapse` `25/30` (`0.8333` `[0.6644, 0.9266]`), `fall_soft_bed` `14/30` (`0.4667` `[0.3023, 0.6386]`).

---

## Evaluation v6 (Now DEV — Corrected Detection Delay & Chest-Relevant Confounders, 35 Disjoint Subjects, 150 Falls, 200.0 Normal Hours)

- **Supersedes TEST v5**: In v5, detection delay was reported as `0.0 s` because `eval_v5.py` measured candidate-onset timestamp instead of confirmation-completion timestamp, and the chest IMU had no chest-tilting confounders (`couch_lying`, `tying_shoes`, etc.). TEST v5 is now designated **DEV**.
- **Detection delay definition**: `alarm_time_s - fall_onset_time_s`, where `alarm_time_s` is the confirmation-window completion timestamp (`onset + 0.24 s + confirm_duration_s` for `v4`, `confirm_s` for `v3`, `trigger + 2.2 s` for `v1`/`v2`).
- **Locked TEST v6 manifest SHA-256**: `e625198ff3e9c7df274fa81f6e953ea926d2c5b29f0de5b58855388e33ec38bb` (`docs/results_v6.json`, evaluated once).
- **DEV-tuned `FallV4Params`** (chosen on DEV subjects `100..119` under `<= 0.1/hr` FA budget): `alt_drop_thresh_m = 0.70 m`, `posture_angle_deg = 60.0 deg`, `soft_accel_thresh = 12.0 m/s^2`, `confirm_duration_s = 2.0 s`, `post_inactivity_std = 0.55 m/s^2`.
- **New chest-relevant confounders in TEST v6 (`sim_v6.py`, illustrative assumptions)**: `tying_shoes`, `picking_object`, `abrupt_sitting`, `couch_lying`, `pushups_floor`, `car_vibration` (in addition to v5 confounders).

### 1. Detector Comparison on TEST v6 (`150` falls, `200.0` normal hours)

| Detector | TP / Total | Overall Sensitivity [Wilson 95%] | FA / 200h | FA Rate (/h) [Poisson 95%] | Delay (med / p90 / max s) |
|---|---:|---:|---:|---:|---:|
| `v1_default` | `60 / 150` | `0.4000` `[0.3250, 0.4800]` | `0` | `0.0000` `[0.0000, 0.0184]` | `2.20 / 2.20 / 2.20` |
| `v2_tuned` | `85 / 150` | `0.5667` `[0.4867, 0.6433]` | `52` (`arm_wave: 52`) | `0.2600` `[0.1942, 0.3410]` | `2.20 / 2.20 / 2.20` |
| `v3_default` | `125 / 150` | `0.8333` `[0.7655, 0.8845]` | `122` (`arm_wave: 52`, `couch_lying: 42`, `pushups_floor: 26`, `tying_shoes: 2`) | `0.6100` `[0.5066, 0.7283]` | `2.90 / 2.90 / 2.90` |
| `v3_budgeted` | `111 / 150` | `0.7400` `[0.6644, 0.8036]` | `71` (`arm_wave: 52`, `pushups_floor: 19`) | `0.3550` `[0.2773, 0.4478]` | `3.90 / 3.90 / 3.90` |
| `v4_full` (wrist+baro+chest) | `121 / 150` | `0.8067` `[0.7361, 0.8619]` | `0` | `0.0000` `[0.0000, 0.0184]` | `2.24 / 2.24 / 2.24` |

Per-fall-type sensitivity on TEST v6 (`30` runs per type):
| Detector | `fall_forward` | `fall_backward` | `fall_sideways` | `fall_slow_collapse` | `fall_soft_bed` |
|---|---:|---:|---:|---:|---:|
| `v1_default` | `21/30 (0.7000)` | `18/30 (0.6000)` | `21/30 (0.7000)` | `0/30 (0.0000)` | `0/30 (0.0000)` |
| `v2_tuned` | `30/30 (1.0000)` | `26/30 (0.8667)` | `29/30 (0.9667)` | `0/30 (0.0000)` | `0/30 (0.0000)` |
| `v3_default` | `30/30 (1.0000)` | `29/30 (0.9667)` | `29/30 (0.9667)` | `19/30 (0.6333)` | `18/30 (0.6000)` |
| `v3_budgeted` | `30/30 (1.0000)` | `29/30 (0.9667)` | `29/30 (0.9667)` | `12/30 (0.4000)` | `11/30 (0.3667)` |
| `v4_wrist_only` | `30/30 (1.0000)` | `29/30 (0.9667)` | `29/30 (0.9667)` | `25/30 (0.8333)` | `25/30 (0.8333)` |
| `v4_wrist_plus_barometer` | `20/30 (0.6667)` | `21/30 (0.7000)` | `19/30 (0.6333)` | `13/30 (0.4333)` | `8/30 (0.2667)` |
| `v4_wrist_plus_chest` | `30/30 (1.0000)` | `30/30 (1.0000)` | `30/30 (1.0000)` | `24/30 (0.8000)` | `24/30 (0.8000)` |
| `v4_full` (wrist+baro+chest) | `30/30 (1.0000)` | `30/30 (1.0000)` | `30/30 (1.0000)` | `21/30 (0.7000)` | `10/30 (0.3333)` |

### 2. Sensor Ablation on TEST v6

| Configuration | TP / Total | Sensitivity [Wilson 95%] | FA / 200h | FA Rate (/h) [Poisson 95%] | FA Breakdown | Delay (med / p90 / max s) |
|---|---:|---:|---:|---:|---|---:|
| `v4_wrist_only` | `138 / 150` | `0.9200` `[0.8654, 0.9536]` | `121` | `0.6050` `[0.5020, 0.7229]` | `arm_wave: 52`, `couch_lying: 39`, `pushups_floor: 26`, `tying_shoes: 4` | `2.30 / 2.40 / 2.40` |
| `v4_wrist_plus_barometer` | `81 / 150` | `0.5400` `[0.4602, 0.6178]` | `0` | `0.0000` `[0.0000, 0.0184]` | none | `2.24 / 2.24 / 2.24` |
| `v4_wrist_plus_chest` | `138 / 150` | `0.9200` `[0.8654, 0.9536]` | `52` | `0.2600` `[0.1942, 0.3410]` | `couch_lying: 52` | `2.24 / 2.24 / 2.24` |
| `v4_full` (wrist+baro+chest) | `121 / 150` | `0.8067` `[0.7361, 0.8619]` | `0` | `0.0000` `[0.0000, 0.0184]` | none | `2.24 / 2.24 / 2.24` |

> **Honest finding on chest-sensor confounders:** Adding `couch_lying` causes `v4_wrist_plus_chest` to emit `52` false alarms (`0.2600/h`, exceeding the `0.1/h` budget). Raising `alt_drop_thresh_m` to `0.70 m` on DEV eliminates `couch_lying` false alarms (`0.0000/h`), at the cost of lowering `fall_soft_bed` sensitivity to `10/30` (`0.3333`) and overall `v4_full` sensitivity to `0.8067`.

---

## Evaluation v5 (Superseded by v6; Now DEV — Barometer + Chest IMU Fusion, 35 Disjoint Subjects, 150 Falls, 200.0 Normal Hours)

- **Locked TEST v5 manifest SHA-256**: `02b34b5bd1087e15538cea8926da8d39e46112b78cabdaf7ccdbcf9752bd180f` (recorded before evaluation; evaluated once).
- **DEV-tuned `FallV4Params`** (chosen on DEV subjects `100..119` under `<= 0.1/hr` FA budget): `alt_drop_thresh_m = 0.45 m`, `posture_angle_deg = 55.0 deg`, `soft_accel_thresh = 10.5 m/s^2`, `confirm_duration_s = 2.0 s`, `post_inactivity_std = 0.55 m/s^2`.
- **New confounders in TEST v5**: `deliberate_bed_lying`, `sitting_down`, `elevator_down`, plus `stairs` and all v3 confounders.

### 1. Detector Comparison on TEST v5 (`150` falls, `200.0` normal hours)

| Detector | TP / Total | Overall Sensitivity [Wilson 95%] | FA / 200h | FA Rate (/h) [Poisson 95%] | Delay (med / p90 / max s) |
|---|---:|---:|---:|---:|---:|
| `v1_detector` | `68 / 150` | `0.4533` `[0.3758, 0.5332]` | `0` | `0.0000` `[0.0000, 0.0184]` | `0.0 / 0.0 / 0.0` |
| `v2_detector` | `59 / 150` | `0.3933` `[0.3188, 0.4732]` | `0` | `0.0000` `[0.0000, 0.0184]` | `0.0 / 0.0 / 0.0` |
| `v3_default` | `136 / 150` | `0.9067` `[0.8494, 0.9436]` | `70` (`arm_wave: 70`) | `0.3500` `[0.2728, 0.4422]` | `0.0 / 0.0 / 0.0` |
| `v3_budgeted` | `68 / 150` | `0.4533` `[0.3758, 0.5332]` | `0` | `0.0000` `[0.0000, 0.0184]` | `0.0 / 0.0 / 0.0` |
| `v4_full` | `149 / 150` | `0.9933` `[0.9632, 0.9988]` | `0` | `0.0000` `[0.0000, 0.0184]` | `0.0 / 0.0 / 0.0` |

Per-fall-type sensitivity (`30` runs per type):
- `v1_detector` & `v3_budgeted`: `fall_forward` `23/30` (`0.7667`), `fall_backward` `23/30` (`0.7667`), `fall_sideways` `22/30` (`0.7333`), `fall_slow_collapse` `0/30` (`0.0000`), `fall_soft_bed` `0/30` (`0.0000`).
- `v2_detector`: `fall_forward` `20/30`, `fall_backward` `20/30`, `fall_sideways` `19/30`, `fall_slow_collapse` `0/30`, `fall_soft_bed` `0/30`.
- `v3_default`: `fall_forward` `30/30`, `fall_backward` `29/30`, `fall_sideways` `30/30`, `fall_slow_collapse` `23/30` (`0.7667`), `fall_soft_bed` `24/30` (`0.8000`).
- `v4_full`: `fall_forward` `30/30`, `fall_backward` `30/30`, `fall_sideways` `30/30`, `fall_slow_collapse` `30/30` (`1.0000`), `fall_soft_bed` `29/30` (`0.9667`; 1 miss due to subject `amplitude_scale` yielding `< 0.45 m` altitude drop).

### 2. Sensor Ablation on TEST v5

| Configuration | TP / Total | Sensitivity [Wilson 95%] | FA / 200h | FA Rate (/h) [Poisson 95%] | FA Breakdown |
|---|---:|---:|---:|---:|---|
| `wrist_only` (v4 params) | `149 / 150` | `0.9933` `[0.9632, 0.9988]` | `78` | `0.3900` `[0.3083, 0.4867]` | `arm_wave: 70`, `deliberate_bed_lying: 6`, `lying_down: 2` |
| `wrist_plus_barometer` | `120 / 150` | `0.8000` `[0.7289, 0.8562]` | `4` | `0.0200` `[0.0054, 0.0512]` | `elevator_down: 4` |
| `wrist_plus_chest` | `149 / 150` | `0.9933` `[0.9632, 0.9988]` | `0` | `0.0000` `[0.0000, 0.0184]` | none |
| `full_v4` (wrist+baro+chest) | `149 / 150` | `0.9933` `[0.9632, 0.9988]` | `0` | `0.0000` `[0.0000, 0.0184]` | none |

> **Honest limitation:** In `sim_v5`, `deliberate_bed_lying` is modeled with a gentler transient (`~9.7 m/s^2 < 10.5 m/s^2` `soft_accel_thresh`) and smaller altitude drop (`~0.35 m`) than `fall_soft_bed`; real-world brisk plopping onto a bed could still overlap with `fall_soft_bed`.

---

## Evaluation v3 (30 Disjoint Subjects, 150 Falls, 48.0 Normal Hours, 9 Activity Classes — Now DEV)

- **Locked TEST v3 manifest SHA-256**: `b682b40dc989c1536d85a345a3ff9d39140e40155a86b77ec69fcccc6103432d` (`docs/results_v3.json`)
- **DEV-tuned frozen `FallV3Params`**: `soft_accel_thresh = 11.0 m/s^2`, `posture_angle_deg = 45.0 deg`, `confirm_duration_s = 2.0 s`

### 1. Fall Detectors Comparison on TEST v3 (`150` falls, `48.0` normal hours)

| Detector | Overall TP / Total | Sensitivity [Wilson 95%] | Specificity [Wilson 95%] | False Alarms / 48h | FA Rate (/h) [Poisson 95%] | Delay (med / p90 / max s) |
|---|---:|---:|---:|---:|---:|---:|
| `v1_detector` | `94 / 150` | `0.6267` `[0.5470, 0.7000]` | `0.9306` | `20` | `0.4167` `[0.2545, 0.6435]` | `2.2 / 2.2 / 2.2` |
| `v2_detector` | `77 / 150` | `0.5133` `[0.4340, 0.5920]` | `1.0000` | `0` | `0.0000` `[0.0000, 0.0769]` | `2.2 / 2.2 / 2.2` |
| `v3_detector` | `150 / 150` | `1.0000` `[0.9750, 1.0000]` | `0.9306` | `20` | `0.4167` `[0.2545, 0.6435]` | `2.3 / 2.4 / 2.4` |

Per-fall-type sensitivity (`30` runs per type):
- `v1_detector`: `fall_forward` `30/30`, `fall_backward` `30/30`, `fall_sideways` `30/30`, `fall_slow_collapse` `0/30`, `fall_soft_bed` `4/30`.
- `v2_detector`: `fall_forward` `26/30`, `fall_backward` `25/30`, `fall_sideways` `26/30`, `fall_slow_collapse` `0/30`, `fall_soft_bed` `0/30`.
- `v3_detector`: `30/30` (`1.0000`, Wilson `[0.8865, 1.0000]`) across all 5 fall types (`fall_forward`, `fall_backward`, `fall_sideways`, `fall_slow_collapse`, `fall_soft_bed`).
- **False-alarm trade-off & sensing note**: With `48.0` normal hours, even `0` false alarms only bounds the true rate below `~0.077/h` (`~0.06/h`). Adding posture-change detection (`v3`) captures `slow_collapse` and `soft_bed` in simulation at the cost of `20` false alarms (`0.4167/h`) on hard confounders (`lying_down`, `sit_to_stand`, `device_drop`). Real-world disambiguation of slow collapses vs deliberate lying down would require additional sensing such as **barometric altitude change** or **heart-rate recovery context**.

### 2. 9-Class Activity Classification on TEST v3 (Subject-Held-Out, 30 Subjects)

- **Macro-F1**: `0.9936` (subject-level bootstrap 95% CI: `[0.9899, 0.9961]`)
- **Per-class F1**: `sitting 0.9810`, `standing 1.0000`, `lying 0.9804`, `walking 1.0000`, `running 0.9930`, `sleeping 1.0000`, `stairs 0.9938`, `cycling 1.0000`, `jumping 0.9939` (confusion matrix in `docs/results_v3.json`).

---

## Historical Evaluation v1 (Easy Simulator)

- **Evaluation split (easy simulator v1)**: Locked `test` (seeds `100..114`)
- **Locked TEST manifest SHA-256**: `5367ee52bc776f84487f9e117527030e6662b7bddcdf783203d33f780cc87d23`

## 1. Activity Classification (4-class, run-level split)

- **Macro-F1**: `1.0` (run-level bootstrap 95% CI: `[1.0, 1.0]`)
- **Confusion Matrix** (`[sitting, walking, running, sleeping]`):
  - `sitting`: `[285, 0, 0, 0]`
  - `walking`: `[0, 285, 0, 0]`
  - `running`: `[0, 0, 285, 0]`
  - `sleeping`: `[0, 0, 0, 285]`

## 2. Fall Detection (including hard negatives: `hard_sit`, `device_drop`, `arm_wave`)

- **TP / FN / TN / FP**: `15 / 0 / 90 / 0`
- **Sensitivity**: `1.0` (Wilson 95% CI: `[0.7961, 1.0]`)
- **Specificity**: `1.0` (Wilson 95% CI: `[0.9591, 1.0]`)
- **False Alarms / Simulated Hour**: `0.0` over `0.5` normal hours (exact Poisson 95% CI: `[0.0, 7.3778]`)

## 3. Step Count Error & Alert Latency

- **Step Count MAPE (%)**: median `0.0%` (bootstrap 95% CI: `[0.0, 0.0]`)
- **Alert Latency (ms)**: median `40.0 ms` (bootstrap 95% CI: `[20.0, 40.0]`), p95 `40.0 ms`

## 4. Protocol Robustness (500 packets per cell, 0 decoder crashes)

| Loss Rate | Corruption Rate | Sent | Recovered | Recovery Fraction | CRC Rejected | Decoder Crashes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.00 | 500 | 500 | 1.000 | 0 | 0 |
| 0.00 | 0.05 | 500 | 469 | 0.938 | 31 | 0 |
| 0.00 | 0.15 | 500 | 430 | 0.860 | 70 | 0 |
| 0.05 | 0.00 | 500 | 470 | 0.940 | 0 | 0 |
| 0.05 | 0.05 | 500 | 445 | 0.890 | 26 | 0 |
| 0.05 | 0.15 | 500 | 416 | 0.832 | 64 | 0 |
| 0.15 | 0.00 | 500 | 429 | 0.858 | 0 | 0 |
| 0.15 | 0.05 | 500 | 405 | 0.810 | 28 | 0 |
| 0.15 | 0.15 | 500 | 368 | 0.736 | 61 | 0 |

---

## 5. Harder Simulator v2 Results (Leave-Subject-Out, 20 Disjoint Subjects, 24.0 Normal Hours)

> **Label**: `simulated; synthetic data; not validated on real wearers`.
> **Locked TEST v2 Manifest SHA-256**: `3f8aafcd0a8cdb4f155fc8c00ebe4427b96e460cf7bb7555bc8cf40c3e2bf55e`

### Activity Classification (Leave-Subject-Out, 20 Subjects)
- **Macro-F1**: `0.9960` (subject-level bootstrap 95% CI: `[0.9907, 1.0000]`)
- **Confusion Matrix** (`[sitting, walking, running, sleeping]`): `[[374, 2, 0, 4], [0, 380, 0, 0], [0, 0, 380, 0], [0, 0, 0, 380]]`

### Fall Detection (100 Fall Runs Across 5 Types + 24.0 Simulated Normal Hours)
- **Overall Sensitivity**: `48 / 100 = 0.4800` (Wilson 95% CI: `[0.3846, 0.5768]`)
  - `fall_forward`: `16 / 20` (`0.8000`, Wilson 95% CI `[0.5840, 0.9193]`)
  - `fall_backward`: `16 / 20` (`0.8000`, Wilson 95% CI `[0.5840, 0.9193]`)
  - `fall_sideways`: `16 / 20` (`0.8000`, Wilson 95% CI `[0.5840, 0.9193]`)
  - `fall_slow_collapse`: `0 / 20` (`0.0000`, Wilson 95% CI `[0.0000, 0.1611]`) — low-impact collapses fall below the `24 m/s^2` threshold
  - `fall_soft_bed`: `0 / 20` (`0.0000`, Wilson 95% CI `[0.0000, 0.1611]`) — damped impacts fall below threshold
- **Specificity (120 normal + hard-negative runs, 24.0 hours)**: `120 / 120 = 1.0000` (Wilson 95% CI: `[0.9690, 1.0000]`)
- **False Alarms / Simulated Hour**: `0 / 24.0 = 0.0000` (exact Poisson 95% CI: `[0.0000, 0.1537]`)

### Step-Count Error Distribution & Per-Cadence-Bucket MAPE
- **Overall MAPE**: median `2.28%`, p90 `3.37%`, max `4.17%`
- **By Cadence Bucket**:
  - `slow (1.2–1.7 Hz, n=21)`: median `3.33%`, p90 `4.17%`
  - `medium (1.7–2.2 Hz, n=18)`: median `2.44%`, p90 `2.56%`
  - `fast (2.2–2.8 Hz, n=21)`: median `0.00%`, p90 `2.17%`

### Alert Latency Distribution (v2)
- Median `0.0 ms`, p95 `0.0 ms`, max `0.0 ms` (event timestamp == detection timestamp at impact index).

---

## Protocol v4: False-Alarm Budget (<= 0.1/hr) Operating Point & Locked TEST v4

> **Label**: `simulated; synthetic data; not validated on real wearers`.
> **Pre-Registered Locked TEST v4 Manifest SHA-256**: `f81dd27e2c3c1625b5ab7c89d84e81ba176df2e9ace52fa4de19ec4b68e1b5fe`
> **Dataset**: 35 disjoint subjects (`500..534`), 150 fall runs (30 per type × 5 types), 200.0 simulated normal hours (1,200 × 600s runs across all confounders).

### 1. Diagnosis of v3 False Alarms on DEV (Former TEST v3, 48.0 Hours)
- **Total false alarms**: `20` (`0.4167/hr`)
- **By confounder**: `arm_wave`: `20` (all other confounders: `0`)
- **By stage**: `posture`: `20`, `impact`: `0` (`arm_wave:posture: 20`)
- Raising `soft_accel_thresh` alone shifts `arm_wave` triggers to the `impact` stage (`19.5 m/s^2`, `105 deg/s`) unless both stages are tightened together.

### 2. DEV Threshold Sweep (Pre-Registered Budget: <= 0.1 FA/hr)

| `impact` (acc, gyro) | `soft_accel` | `posture_deg` | `confirm_s` | DEV Sens | DEV FA | DEV FA/hr | Meets Budget |
|---:|---:|---:|---:|---:|---:|---:|---|
| `(19.5, 105.0)` | `11.0` | `45.0` | `2.0` | `1.0000` | `20` | `0.4167` | No |
| `(19.5, 105.0)` | `14.0` | `55.0` | `2.0` | `0.9000` | `20` | `0.4167` | No |
| `(19.5, 105.0)` | `17.0` | `60.0` | `3.0` | `0.6867` | `20` | `0.4167` | No |
| `(22.0, 115.0)` | `17.0` | `60.0` | `3.0` | `0.6867` | `20` | `0.4167` | No |
| **`(22.0, 115.0)`** | **`20.0`** | **`65.0`** | **`3.0`** | **`0.6000`** | **`0`** | **`0.0000`** | **Yes (Chosen)** |
| `(24.0, 120.0)` | `17.0` | `60.0` | `3.0` | `0.6867` | `20` | `0.4167` | No |
| `(24.0, 120.0)` | `20.0` | `65.0` | `3.0` | `0.6000` | `0` | `0.0000` | Yes |
| `(24.0, 120.0)` | `22.0` | `70.0` | `3.0` | `0.5467` | `0` | `0.0000` | Yes |
| `(26.0, 140.0)` | `25.0` | `75.0` | `3.0` | `0.4867` | `0` | `0.0000` | Yes |
| `(28.0, 150.0)` | `999.0` | `75.0` | `3.0` | `0.4067` | `0` | `0.0000` | Yes |

### 3. Locked TEST v4 Comparison (Evaluated Once)

| Detector | Overall Sens (95% Wilson CI) | FA (200h) | FA/hr (Exact 95% Poisson CI) | Delay (med / p90 / max) |
|---|---|---:|---|---|
| `v1_detector` | `0.6200` `[0.5402, 0.6938]` | `85` | `0.4250` `[0.3395, 0.5255]` (upper `0.5255`) | `2.2 / 2.2 / 2.2 s` |
| `v2_detector` | `0.4733` `[0.3951, 0.5529]` | `0` | `0.0000` `[0.0000, 0.0184]` (upper `0.0184`) | `2.2 / 2.2 / 2.2 s` |
| `v3_detector` | `0.9933` `[0.9632, 0.9988]` | `85` | `0.4250` `[0.3395, 0.5255]` (upper `0.5255`) | `2.3 / 2.4 / 2.4 s` |
| **`v3_budgeted`** | **`0.5800` `[0.5000, 0.6560]`** | **`0`** | **`0.0000` `[0.0000, 0.0184]` (upper `0.0184`)** | **`3.4 / 3.4 / 3.4 s`** |

#### `v3_budgeted` Per-Fall-Type Sensitivity on TEST v4 (95% Wilson CI)
- `fall_forward`: `28 / 30 = 0.9333` (`[0.7868, 0.9815]`)
- `fall_backward`: `28 / 30 = 0.9333` (`[0.7868, 0.9815]`)
- `fall_sideways`: `29 / 30 = 0.9667` (`[0.8333, 0.9941]`)
- `fall_slow_collapse`: `1 / 30 = 0.0333` (`[0.0059, 0.1667]`)
- `fall_soft_bed`: `1 / 30 = 0.0333` (`[0.0059, 0.1667]`)

> **Honest Limitation & Extra Sensor Requirement:** At the `<= 0.1` FA/hr operating point, `fall_slow_collapse` and `fall_soft_bed` sensitivity collapses from `1.0000` to `0.0333` because low-impact wrist posture transitions overlap kinematically with `arm_wave`. Recovering slow collapses and soft-bed falls without raising wrist-motion false alarms requires an additional **barometric pressure sensor** (altitude drop) and/or a **chest/waist-mounted IMU** (true trunk orientation).
