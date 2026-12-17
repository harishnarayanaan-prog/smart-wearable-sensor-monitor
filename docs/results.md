# Evaluation Results (`wearmon`)

> **Label**: `simulated; synthetic data; not validated on real wearers`.
> The author wrote both the simulator and the detectors; these results characterise the internal software pipeline only.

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
