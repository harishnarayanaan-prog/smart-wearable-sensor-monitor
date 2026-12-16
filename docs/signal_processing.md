# Signal Processing Pipeline (`wearmon.dsp`)

1. **Alignment & Resampling (`resample_uniform`)**: Sorts incoming timestamps, deduplicates, and linearly interpolates onto a uniform 50 Hz grid. Gaps exceeding `max_gap_ms` (500 ms) are marked `NaN` rather than interpolated across.
2. **Filtering (`butter_bandpass_filter`, `butter_lowpass_filter`)**: Zero-phase 3rd-order Butterworth SOS filters (`sosfiltfilt`) with short-signal guards.
3. **Data Quality (`assess_data_quality`)**: Flags dropouts (`|a| < 0.5` or `HR <= 0`), stuck values (zero variance over 15 samples), saturation (`|a| >= 39` or `HR >= 210`), and out-of-range vitals.
4. **Step Detection (`detect_steps`)**: Bandpass-filters (0.8–4.0 Hz) the centered acceleration magnitude and runs `scipy.signal.find_peaks` with prominence and minimum step interval constraints.
5. **Fall Detection (`detect_falls`)**: Requires both high-g impact (`|a| >= 24.0 m/s^2`) and high angular velocity (`|g| >= 120 deg/s`), followed by a post-impact stillness window (`0.4s..2.2s` after impact with `std(|a|) <= 1.2` and `mean(|g|) <= 15 deg/s`) to reject hard-sit, device-drop, and arm-wave hard negatives.
6. **Activity Classification (`ActivityClassifier`)**: Extracts 10 time/frequency features over 2 s windows (1 s step) and fits a `StandardScaler` + `RandomForestClassifier` pipeline strictly on DEV training runs.
