"""Signal processing: resampling, filtering, quality flags, step/fall/HR-anomaly detection, activity ML."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wearmon.sim import ACTIVITY_CLASSES, SimulationRun


@dataclass(frozen=True, slots=True)
class QualityFlags:
    dropout_mask: np.ndarray
    stuck_mask: np.ndarray
    saturation_mask: np.ndarray
    out_of_range_mask: np.ndarray

    @property
    def any_issue_fraction(self) -> float:
        combined = (
            self.dropout_mask | self.stuck_mask | self.saturation_mask | self.out_of_range_mask
        )
        return float(np.mean(combined)) if len(combined) else 0.0


def resample_uniform(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    target_hz: float = 50.0,
    max_gap_ms: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align timestamps and resample values to a uniform grid; gaps > max_gap_ms become NaN.

    Returns (grid_ms, resampled_values, gap_mask).
    """
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if len(ts) == 0:
        return np.array([]), np.array([]), np.array([], dtype=bool)

    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    vals = vals[order]
    unique_mask = np.concatenate(([True], np.diff(ts) > 0))
    ts = ts[unique_mask]
    vals = vals[unique_mask]

    step_ms = 1000.0 / target_hz
    grid_ms = np.arange(ts[0], ts[-1] + 0.5 * step_ms, step_ms, dtype=np.float64)
    if len(ts) == 1:
        out = np.repeat(vals, len(grid_ms), axis=0)
        return grid_ms, out, np.zeros(len(grid_ms), dtype=bool)

    # Identify grid points falling inside large gaps
    idx_right = np.searchsorted(ts, grid_ms, side="right")
    idx_left = np.clip(idx_right - 1, 0, len(ts) - 1)
    idx_right_clamped = np.clip(idx_right, 0, len(ts) - 1)
    dt_neighbors = ts[idx_right_clamped] - ts[idx_left]
    gap_mask = (idx_right > 0) & (idx_right < len(ts)) & (dt_neighbors > max_gap_ms)

    if vals.ndim == 1:
        resampled = np.interp(grid_ms, ts, vals)
        resampled[gap_mask] = np.nan
    else:
        resampled = np.column_stack(
            [np.interp(grid_ms, ts, vals[:, c]) for c in range(vals.shape[1])]
        )
        resampled[gap_mask, :] = np.nan

    return grid_ms, resampled, gap_mask


def butter_bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float = 0.8,
    high_hz: float = 4.0,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter with short-signal guard."""
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < 16 or fs <= 2.0 * high_hz:
        return arr.copy()
    nyq = 0.5 * fs
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, arr)


def butter_lowpass_filter(
    signal: np.ndarray,
    fs: float,
    cutoff_hz: float = 5.0,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth lowpass filter."""
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < 16 or fs <= 2.0 * cutoff_hz:
        return arr.copy()
    nyq = 0.5 * fs
    sos = butter(order, cutoff_hz / nyq, btype="lowpass", output="sos")
    return sosfiltfilt(sos, arr)


def assess_data_quality(
    accel: np.ndarray,
    heart_rate: np.ndarray,
    skin_temp: np.ndarray,
    stuck_window: int = 15,
) -> QualityFlags:
    """Detect dropout, stuck values, sensor saturation, and out-of-range readings."""
    acc_mag = np.linalg.norm(accel, axis=1)
    dropout = np.isnan(acc_mag) | np.isnan(heart_rate) | (acc_mag < 0.5) | (heart_rate <= 0.0)

    stuck = np.zeros(len(acc_mag), dtype=bool)
    if len(acc_mag) >= stuck_window:
        for i in range(stuck_window, len(acc_mag) + 1):
            win = acc_mag[i - stuck_window : i]
            if not np.any(np.isnan(win)) and np.std(win) < 1e-6:
                stuck[i - stuck_window : i] = True

    saturation = (np.max(np.abs(accel), axis=1) >= 39.0) | (heart_rate >= 210.0)
    out_of_range = (
        ((heart_rate > 0.0) & ((heart_rate < 30.0) | (heart_rate > 220.0)))
        | (skin_temp < 25.0)
        | (skin_temp > 43.0)
    )
    return QualityFlags(
        dropout_mask=dropout,
        stuck_mask=stuck,
        saturation_mask=saturation,
        out_of_range_mask=out_of_range,
    )


def detect_steps(
    accel: np.ndarray,
    fs: float = 50.0,
    min_prominence: float = 1.1,
    min_step_interval_s: float = 0.25,
) -> tuple[int, np.ndarray]:
    """Detect steps from 3-axis accelerometer using bandpass filtering and peak detection."""
    if len(accel) < int(fs):
        return 0, np.array([], dtype=np.int64)

    mag = np.linalg.norm(accel, axis=1)
    mag_clean = np.nan_to_num(mag, nan=9.81)
    # Only count segments with dynamic motion (std > 0.45 m/s^2)
    filtered = butter_bandpass_filter(
        mag_clean - np.mean(mag_clean), fs=fs, low_hz=0.8, high_hz=4.0
    )
    min_dist = max(1, int(round(min_step_interval_s * fs)))
    peaks, _ = find_peaks(filtered, prominence=min_prominence, distance=min_dist)

    # Filter out isolated single-event spikes (like falls) by requiring local energy
    valid_peaks = []
    half_win = max(1, int(fs))
    for p in peaks:
        lo = max(0, p - half_win)
        hi = min(len(mag_clean), p + half_win)
        if np.std(mag_clean[lo:hi]) > 0.65:
            valid_peaks.append(p)
    arr = np.array(valid_peaks, dtype=np.int64)
    return int(len(arr)), arr


@dataclass(frozen=True, slots=True)
class FallParams:
    impact_accel_thresh: float = 24.0
    impact_gyro_thresh: float = 120.0
    post_delay_s: float = 0.4
    post_window_s: float = 1.8
    post_accel_std_max: float = 1.2
    post_gyro_mean_max: float = 15.0
    refractory_s: float = 4.0


def detect_falls(
    accel: np.ndarray,
    gyro: np.ndarray,
    fs: float = 50.0,
    params: FallParams | None = None,
) -> list[float]:
    """Detect fall events (high-g impact + rotation followed by post-impact stillness).

    Returns list of detected fall timestamps in seconds.
    """
    cfg = params or FallParams()
    n = len(accel)
    if n < int((cfg.post_delay_s + cfg.post_window_s) * fs):
        return []

    acc_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    delay_n = int(round(cfg.post_delay_s * fs))
    win_n = int(round(cfg.post_window_s * fs))
    refractory_n = int(round(cfg.refractory_s * fs))

    limit = n - delay_n - win_n
    if limit <= 0:
        return []
    candidates = np.flatnonzero(
        (acc_mag[:limit] >= cfg.impact_accel_thresh)
        & (gyro_mag[:limit] >= cfg.impact_gyro_thresh)
    )
    falls_s: list[float] = []
    next_i = 0
    for idx in candidates:
        i = int(idx)
        if i < next_i:
            continue
        post_slice = slice(i + delay_n, i + delay_n + win_n)
        post_acc = acc_mag[post_slice]
        post_gyro = gyro_mag[post_slice]
        if (
            not np.any(np.isnan(post_acc))
            and np.mean(post_acc) > 5.0  # not sensor dropout
            and np.std(post_acc) <= cfg.post_accel_std_max
            and np.mean(post_gyro) <= cfg.post_gyro_mean_max
        ):
            falls_s.append(i / fs)
            next_i = i + refractory_n
    return falls_s


@dataclass
class FallV3Params:
    """Parameters for the multi-stage v3 fall detector (impact OR posture-change + confirmation)."""

    impact_accel_thresh: float = 19.5
    impact_gyro_thresh: float = 105.0
    soft_accel_thresh: float = 12.5
    posture_angle_deg: float = 55.0
    pre_window_s: float = 1.5
    post_delay_s: float = 0.4
    confirm_duration_s: float = 2.5
    post_accel_std_max: float = 1.2
    post_gyro_mean_max: float = 15.0
    refractory_s: float = 4.0


def orientation_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return angle in degrees [0, 180] between two 3D vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def detect_falls_v3(
    accel: np.ndarray,
    gyro: np.ndarray,
    fs: float = 50.0,
    params: FallV3Params | None = None,
) -> list[tuple[float, float]]:
    """Multi-stage fall detector returning (trigger_time_s, confirmed_time_s) pairs.

    Stage 1: impact trigger OR posture-change trigger (soft_accel + gravity angle shift).
    Stage 2: sustained stillness + lying posture confirmation for confirm_duration_s.
    """
    cfg = params or FallV3Params()
    n = len(accel)
    pre_n = max(1, int(round(cfg.pre_window_s * fs)))
    delay_n = int(round(cfg.post_delay_s * fs))
    confirm_n = max(1, int(round(cfg.confirm_duration_s * fs)))
    refractory_n = max(1, int(round(cfg.refractory_s * fs)))
    if n < pre_n + delay_n + confirm_n:
        return []

    acc_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    limit = n - delay_n - confirm_n
    if limit <= pre_n:
        return []
    impact_mask = (acc_mag[pre_n:limit] >= cfg.impact_accel_thresh) & (
        gyro_mag[pre_n:limit] >= cfg.impact_gyro_thresh
    )
    idx_slice = np.arange(pre_n, limit)
    posture_mask = ((idx_slice % 5) == 0) & (acc_mag[pre_n:limit] >= cfg.soft_accel_thresh)
    candidates = np.flatnonzero(impact_mask | posture_mask) + pre_n

    events: list[tuple[float, float]] = []
    next_i = pre_n
    for idx in candidates:
        i = int(idx)
        if i < next_i:
            continue
        impact_hit = bool(
            acc_mag[i] >= cfg.impact_accel_thresh and gyro_mag[i] >= cfg.impact_gyro_thresh
        )
        pre_vec = np.mean(accel[i - pre_n : i], axis=0)
        post_slice = slice(i + delay_n, i + delay_n + confirm_n)
        post_acc = acc_mag[post_slice]
        post_gyro = gyro_mag[post_slice]
        post_vec = np.mean(accel[post_slice], axis=0)
        angle = orientation_angle_deg(pre_vec, post_vec)
        stage1_ok = impact_hit or (angle >= cfg.posture_angle_deg)
        stage2_ok = (
            not np.any(np.isnan(post_acc))
            and float(np.mean(post_acc)) > 5.0
            and float(np.std(post_acc)) <= cfg.post_accel_std_max
            and float(np.mean(post_gyro)) <= cfg.post_gyro_mean_max
            and (impact_hit or angle >= 45.0)
        )
        if stage1_ok and stage2_ok:
            trigger_s = i / fs
            confirm_s = (i + delay_n + confirm_n) / fs
            events.append((trigger_s, confirm_s))
            next_i = i + refractory_n
    return events


def detect_hr_anomalies(
    heart_rate: np.ndarray,
    fs: float = 50.0,
    baseline_window_s: float = 10.0,
    delta_bpm: float = 35.0,
    min_duration_s: float = 2.0,
) -> list[float]:
    """Detect sustained heart-rate anomalies relative to a rolling median baseline."""
    n = len(heart_rate)
    min_samples = max(1, int(round(min_duration_s * fs)))
    if n < min_samples:
        return []

    valid = (heart_rate > 25.0) & (heart_rate < 220.0) & (~np.isnan(heart_rate))
    baseline = float(np.median(heart_rate[valid])) if np.any(valid) else 70.0
    half_win = max(1, int(round(0.5 * baseline_window_s * fs)))

    anomalous = np.zeros(n, dtype=bool)
    for i in range(n):
        if not valid[i]:
            continue
        lo = max(0, i - half_win)
        hi = min(n, i + half_win)
        local_valid = heart_rate[lo:hi][valid[lo:hi]]
        local_base = float(np.median(local_valid)) if len(local_valid) > 10 else baseline
        if (
            abs(heart_rate[i] - local_base) > delta_bpm
            or heart_rate[i] > 145.0
            or heart_rate[i] < 42.0
        ):
            anomalous[i] = True

    events_s: list[float] = []
    run_len = 0
    for i, flag in enumerate(anomalous):
        if flag:
            run_len += 1
            if run_len == min_samples:
                events_s.append((i - min_samples + 1) / fs)
        else:
            run_len = 0
    return events_s


def extract_window_features(
    accel: np.ndarray,
    gyro: np.ndarray,
    heart_rate: np.ndarray,
    fs: float = 50.0,
) -> np.ndarray:
    """Extract a 10-element feature vector from a sensor window."""
    acc_mag = np.linalg.norm(accel, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    acc_centered = acc_mag - np.mean(acc_mag)
    zcr = float(np.mean(np.diff(np.signbit(acc_centered)))) if len(acc_centered) > 1 else 0.0

    if len(acc_centered) >= 8:
        freqs = np.fft.rfftfreq(len(acc_centered), d=1.0 / fs)
        spectrum = np.abs(np.fft.rfft(acc_centered))
        spectrum[0] = 0.0
        dom_freq = float(freqs[int(np.argmax(spectrum))])
    else:
        dom_freq = 0.0

    return np.array(
        [
            float(np.mean(acc_mag)),
            float(np.std(acc_mag)),
            float(np.min(acc_mag)),
            float(np.max(acc_mag)),
            float(np.sqrt(np.mean(acc_centered**2))),
            zcr,
            dom_freq,
            float(np.mean(gyro_mag)),
            float(np.std(gyro_mag)),
            float(np.mean(heart_rate)),
        ],
        dtype=np.float64,
    )


def windows_from_run(
    run: SimulationRun,
    window_s: float = 2.0,
    step_s: float = 1.0,
) -> tuple[np.ndarray, list[str]]:
    """Slice a SimulationRun into overlapping feature windows and majority labels."""
    win_n = max(4, int(round(window_s * run.sample_rate_hz)))
    step_n = max(1, int(round(step_s * run.sample_rate_hz)))
    feats: list[np.ndarray] = []
    labels: list[str] = []
    for start in range(0, len(run.timestamps_ms) - win_n + 1, step_n):
        end = start + win_n
        feats.append(
            extract_window_features(
                run.accel[start:end],
                run.gyro[start:end],
                run.heart_rate[start:end],
                fs=run.sample_rate_hz,
            )
        )
        win_labels = run.activity_labels[start:end]
        # Majority label in window
        counts = {lbl: win_labels.count(lbl) for lbl in set(win_labels)}
        labels.append(max(counts, key=lambda k: counts[k]))
    if not feats:
        return np.empty((0, 10), dtype=np.float64), []
    return np.vstack(feats), labels


class ActivityClassifier:
    """Train-only scaled RandomForest activity classifier over windowed sensor features."""

    def __init__(self, random_state: int = 42, n_estimators: int = 60) -> None:
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=8,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.is_fitted = False

    def fit(self, runs: list[SimulationRun]) -> ActivityClassifier:
        x_parts: list[np.ndarray] = []
        y_parts: list[str] = []
        for run in runs:
            x_w, y_w = windows_from_run(run)
            if len(x_w) > 0:
                x_parts.append(x_w)
                y_parts.extend(y_w)
        x_all = np.vstack(x_parts)
        self.pipeline.fit(x_all, y_parts)
        self.is_fitted = True
        return self

    def predict_windows(self, x_windows: np.ndarray) -> list[str]:
        if not self.is_fitted:
            raise RuntimeError("ActivityClassifier must be fitted before calling predict_windows")
        if len(x_windows) == 0:
            return []
        return list(self.pipeline.predict(x_windows))

    def predict_run(self, run: SimulationRun) -> list[str]:
        x_w, _ = windows_from_run(run)
        return self.predict_windows(x_w)

    @staticmethod
    def classes() -> tuple[str, ...]:
        return ACTIVITY_CLASSES
