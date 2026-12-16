# Evaluation Results (`wearmon`)

> **Label**: `simulated; synthetic data; not validated on real wearers`.
> The author wrote both the simulator and the detectors; these results characterise the internal software pipeline only.

- **Evaluation split**: Locked `test` (seeds `100..114`)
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
