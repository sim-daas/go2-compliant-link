import numpy as np

from go2_stick import metrics as m

DT = 0.02


def test_rms_and_force_norm():
    assert np.isclose(m.rms(np.array([3.0, -3.0])), 3.0)
    assert np.allclose(m.force_norm(np.array([[3.0, 4, 0], [0, 0, 2]])), [5.0, 2.0])


def test_jerk_of_cubic_is_constant():
    t = np.arange(0, 2, DT)
    p = np.stack([t**3, 0 * t, 0 * t], 1)
    assert np.isclose(m.jerk_rms(p, DT), 6.0)


def test_jerk_of_smooth_motion_is_zero():
    t = np.arange(0, 2, DT)
    assert m.jerk_rms(0.4 * t + 1.0, DT) < 1e-6 and m.jerk_rms(t**2, DT) < 1e-6


def test_lag_recovers_known_delay():
    t = np.arange(0, 10, DT)
    ref = np.sin(2 * np.pi * 0.3 * t) + 0.5 * np.sin(2 * np.pi * 0.11 * t)
    k = 12
    sig = np.concatenate([np.full(k, ref[0]), ref[:-k]])
    assert np.isclose(m.lag(ref, sig, DT), k * DT)
    assert np.isclose(m.lag(sig, ref, DT), -k * DT)


def test_lag_flat_signal_is_nan():
    assert np.isnan(m.lag(np.zeros(100), np.arange(100.0), DT))


def test_energy_counts_only_positive_work():
    tau = np.array([[2.0, -2.0], [1.0, 1.0]])
    qd = np.array([[3.0, 3.0], [-1.0, 2.0]])
    # products: 6, -6, -1, 2 -> positive 6 + 2
    assert np.isclose(m.energy(tau, qd, 0.5), 4.0)


def test_path_error():
    ref = np.zeros((4, 3))
    pos = ref + np.array([0.0, 0.1, 0.0])
    assert np.isclose(m.path_error(pos, ref), 0.1)


def test_completion_time_and_wraparound():
    t = np.arange(0, 4, DT)
    yaw = np.angle(np.exp(1j * (0.5 * t + 2.5)))  # wraps through pi
    tc = m.completion_time(t, yaw, target=1.0, frac=0.95)
    assert abs(tc - 0.95 / 0.5) < 2 * DT
    assert np.isnan(m.completion_time(t, yaw, target=10.0))


def test_mean_ci95():
    mean, hw = m.mean_ci95(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(mean, 2.0) and np.isclose(hw, 4.303 / np.sqrt(3))
    assert np.isnan(m.mean_ci95(np.array([1.0]))[1])


def test_turn_fraction():
    yaw = np.linspace(0, 0.75, 50)
    assert np.isclose(m.turn_fraction(yaw, 1.5), 0.5) and np.isclose(m.turn_fraction(-yaw, -1.5), 0.5)


def test_heading_error_and_stop_distance():
    from go2_stick.metrics import heading_error, stop_distance
    yaw = np.linspace(0, 1, 50)
    assert np.isclose(heading_error(yaw + 0.3, yaw), 0.0) and np.isclose(heading_error(2 * yaw, yaw), np.sqrt(np.mean(yaw**2)))
    t = np.arange(100) * 0.1
    pos = np.c_[np.minimum(t, 5.0), np.zeros(100), np.zeros(100)]
    assert np.isclose(stop_distance(t, pos, 4.0), 1.0) and np.isnan(stop_distance(t, pos, 20.0))
