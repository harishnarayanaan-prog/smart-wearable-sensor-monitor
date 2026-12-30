"""Fall detector v4: sensor fusion of wrist IMU, barometric altitude, and chest IMU."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wearmon.dsp import FallV3Params, detect_falls_v3


@dataclass(frozen=True)
class FallV4Params:
    """Parameters for multi-sensor fall detector v4."""

    impact_accel_thresh: float = 22.0
    impact_gyro_thresh: float = 115.0
    soft_accel_thresh: float = 10.5
    posture_angle_deg: float = 55.0
    confirm_duration_s: float = 2.0
    alt_drop_thresh_m: float = 0.45
    post_inactivity_std: float = 0.55
    cooldown_s: float = 4.0


def _tilt_angle_deg(accel: np.ndarray) -> np.ndarray:
    """Angle [deg] between local acceleration vector and upright +Z axis."""
    mag = np.maximum(np.linalg.norm(accel, axis=1), 1e-6)
    cos_theta = np.clip(accel[:, 2] / mag, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def _altitude_drop_before_after(
    altitude_m: np.ndarray,
    idx: int,
    fs: float,
    pre_s: float = 1.5,
    post_s: float = 1.5,
) -> float:
    """Compute altitude drop (mean pre - mean post) around sample index idx."""
    pre_n = max(1, int(round(pre_s * fs)))
    post_n = max(1, int(round(post_s * fs)))
    p0 = max(0, idx - pre_n)
    p1 = max(p0 + 1, idx)
    q0 = min(len(altitude_m) - 1, idx + int(round(0.4 * fs)))
    q1 = min(len(altitude_m), q0 + post_n)
    if q1 <= q0:
        return 0.0
    return float(np.mean(altitude_m[p0:p1]) - np.mean(altitude_m[q0:q1]))


def detect_falls_v4(
    wrist_accel: np.ndarray,
    wrist_gyro: np.ndarray,
    *,
    altitude_m: np.ndarray | None = None,
    chest_accel: np.ndarray | None = None,
    chest_gyro: np.ndarray | None = None,
    fs: float = 50.0,
    params: FallV4Params | None = None,
) -> list[tuple[float, float]]:
    """Detect falls using wrist IMU optionally fused with barometer and/or chest IMU."""
    p = params or FallV4Params()
    if len(wrist_accel) == 0:
        return []

    # Wrist-only ablation delegates to v3 posture/impact logic
    if altitude_m is None and chest_accel is None:
        v3p = FallV3Params(
            impact_accel_thresh=p.impact_accel_thresh,
            impact_gyro_thresh=p.impact_gyro_thresh,
            soft_accel_thresh=p.soft_accel_thresh,
            posture_angle_deg=p.posture_angle_deg,
            confirm_duration_s=p.confirm_duration_s,
            refractory_s=p.cooldown_s,
        )
        return detect_falls_v3(wrist_accel, wrist_gyro, fs=fs, params=v3p)

    wrist_mag = np.linalg.norm(wrist_accel, axis=1)
    wrist_gyro_mag = np.linalg.norm(wrist_gyro, axis=1)

    posture_src = chest_accel if chest_accel is not None else wrist_accel
    posture_mag = np.linalg.norm(posture_src, axis=1)
    tilt_deg = _tilt_angle_deg(posture_src)

    # Fast-path early exit when posture never tilts past threshold
    if float(np.max(tilt_deg)) < p.posture_angle_deg:
        return []

    conf_n = max(1, int(round(p.confirm_duration_s * fs)))
    step_n = max(1, int(round(0.2 * fs)))
    cool_n = max(1, int(round(p.cooldown_s * fs)))

    # Vectorized pre-filter over step_n grid to skip quiet samples
    grid_idx = np.arange(0, len(wrist_accel) - conf_n, step_n)
    high_arr = (wrist_mag[grid_idx] >= p.impact_accel_thresh) & (
        wrist_gyro_mag[grid_idx] >= p.impact_gyro_thresh
    )
    soft_arr = (wrist_mag[grid_idx] >= p.soft_accel_thresh) | (
        posture_mag[grid_idx] >= p.soft_accel_thresh
    )
    cand_indices = grid_idx[high_arr | soft_arr]

    detections: list[tuple[float, float]] = []
    last_det_idx = -cool_n - 1

    for idx_np in cand_indices:
        idx = int(idx_np)
        if idx - last_det_idx < cool_n:
            continue

        # Branch 1: high-impact fall
        high_impact = bool(
            wrist_mag[idx] >= p.impact_accel_thresh
            and wrist_gyro_mag[idx] >= p.impact_gyro_thresh
        )

        # Post-event posture & inactivity window
        post_start = min(len(posture_src) - 1, idx + int(round(0.25 * fs)))
        post_end = min(len(posture_src), post_start + conf_n)
        if post_end <= post_start:
            continue

        mean_tilt = float(np.mean(tilt_deg[post_start:post_end]))
        inactivity_std = float(np.std(posture_mag[post_start:post_end]))
        posture_ok = mean_tilt >= p.posture_angle_deg and inactivity_std <= p.post_inactivity_std

        if not posture_ok:
            continue

        # Pre-event upright check if chest IMU is available (filters out already-lying/sleeping)
        if chest_accel is not None and idx >= int(round(1.0 * fs)):
            pre_tilt = float(np.mean(tilt_deg[idx - int(round(1.0 * fs)) : idx]))
            if pre_tilt >= p.posture_angle_deg:
                continue

        # Barometer check if altitude is available
        if altitude_m is not None:
            drop_m = _altitude_drop_before_after(altitude_m, idx, fs=fs)
            if not high_impact and drop_m < p.alt_drop_thresh_m:
                continue

        trig_s = post_end / fs
        conf = 0.95 if high_impact else 0.85
        detections.append((trig_s, conf))
        last_det_idx = idx

    return detections
