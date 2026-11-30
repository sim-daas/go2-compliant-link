"""Metric functions on logged arrays. Pure numpy; each takes uniformly sampled signals with step `dt`."""

from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def force_norm(f: np.ndarray) -> np.ndarray:
    """(N,3) force samples to magnitudes."""
    return np.linalg.norm(f, axis=1)


def jerk_rms(pos: np.ndarray, dt: float) -> float:
    """RMS of the third time derivative (finite differences) of a (N,3) or (N,) position signal, m/s^3."""
    j = np.diff(pos, n=3, axis=0) / dt**3
    return rms(np.linalg.norm(j, axis=1) if j.ndim > 1 else j)


def unwrap_yaw(yaw: np.ndarray) -> np.ndarray:
    return np.unwrap(yaw)


def lag(ref: np.ndarray, sig: np.ndarray, dt: float, max_lag: float = 1.0) -> float:
    """Delay (s) of `sig` behind `ref`, from the peak of the cross-correlation of their mean-removed increments.

    Positive means `sig` follows `ref`. Increments (not levels) are used so a constant offset or a slow drift
    does not bias the estimate. Returns nan if either signal is flat.
    """
    a, b = np.diff(ref), np.diff(sig)
    a, b = a - a.mean(), b - b.mean()
    if np.allclose(a, 0) or np.allclose(b, 0):
        return float("nan")
    n = int(round(max_lag / dt))
    best, best_c = 0, -np.inf
    for k in range(-n, n + 1):
        x, y = (a[: len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[: len(b) + k])
        if len(x) < 3:
            continue
        c = float(np.dot(x, y))
        if c > best_c:
            best, best_c = k, c
    return best * dt


def energy(tau: np.ndarray, qd: np.ndarray, dt: float) -> float:
    """Positive mechanical work of the joints, J: sum of max(0, tau * qd) * dt over all joints and samples."""
    return float(np.sum(np.maximum(0.0, tau * qd)) * dt)


def path_error(pos: np.ndarray, ref: np.ndarray) -> float:
    """RMS distance (m) between time-aligned position samples."""
    return rms(np.linalg.norm(pos - ref, axis=1))


def completion_time(t: np.ndarray, yaw: np.ndarray, target: float, frac: float = 0.95) -> float:
    """Time from the first sample until the unwrapped yaw has turned `frac` of `target` rad (either sign).

    nan if the turn is never completed.
    """
    turned = np.abs(unwrap_yaw(yaw) - yaw[0])
    hit = np.nonzero(turned >= frac * abs(target))[0]
    return float(t[hit[0]] - t[0]) if hit.size else float("nan")


def turn_fraction(yaw: np.ndarray, target: float) -> float:
    """Fraction of the commanded turn actually achieved by the end of the run (1.0 = complete, can exceed 1)."""
    return float(abs(unwrap_yaw(yaw)[-1] - yaw[0]) / abs(target))


def heading_error(yaw: np.ndarray, yaw_ref: np.ndarray) -> float:
    """RMS difference (rad) between the robot's unwrapped heading and the planned heading, both relative to their start."""
    a, b = unwrap_yaw(yaw), unwrap_yaw(yaw_ref)
    return rms((a - a[0]) - (b - b[0]))


def stop_distance(t: np.ndarray, pos: np.ndarray, t_stop: float) -> float:
    """Horizontal distance (m) the robot travels from `t_stop` to the end of the run."""
    i = int(np.searchsorted(t, t_stop))
    if i >= len(t):
        return float("nan")
    return float(np.linalg.norm(pos[-1, :2] - pos[i, :2]))


def mean_ci95(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% confidence half-width (Student t) across seeds; half-width is nan for fewer than 2 samples."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size < 2:
        return float(x.mean()), float("nan")
    t975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    tcrit = t975.get(x.size - 1, 2.0 if x.size > 30 else 2.1)
    return float(x.mean()), float(tcrit * x.std(ddof=1) / np.sqrt(x.size))
