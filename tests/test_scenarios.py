import numpy as np

from go2_stick.link.stick import StickParams
from go2_stick.scenarios import (delayed, inplace_turn, intended_hand_path, nominal_trajectory, s_curve, sudden_stop,
                                 walk_straight, walk_turn)


def test_straight_goes_forward_at_speed():
    sc = walk_straight(0.4, 5.0)
    t, pos, yaw, _ = nominal_trajectory(sc, np.zeros(3), 0.0)
    assert np.isclose(pos[-1, 0], 0.4 * 5.0, atol=0.01) and np.allclose(yaw, 0)


def test_turn_total_yaw_and_direction():
    for d in (1, -1):
        sc = walk_turn(d)
        _, _, yaw, _ = nominal_trajectory(sc, np.zeros(3), 0.0)
        assert np.isclose(yaw[-1], d * np.pi / 2, atol=0.02)
        assert np.isclose(sc.turn_angle, d * np.pi / 2)


def test_command_schedule():
    sc = walk_turn(1, lead=1.0, tail=1.0)
    assert sc.command(0.5)[2] == 0.0 and sc.command(2.0)[2] == 0.5 and sc.command(100.0) == (0.0, 0.0, 0.0)


def test_hand_path_starts_at_rest_point_and_is_velocity_consistent():
    p = StickParams.flexible()
    path = intended_hand_path(walk_turn(1), np.array([1.0, 2.0, 0.3]), 0.0, p, t0=10.0)
    x0, _ = path(10.0)
    assert np.allclose(x0, np.array([1.0, 2.0, 0.3]) + p.harness + p.rest)
    ts = np.arange(10.0, 15.0, 0.02)
    xs = np.array([path(t)[0] for t in ts])
    vs = np.array([path(t)[1] for t in ts])
    num = np.gradient(xs, 0.02, axis=0)
    err = np.linalg.norm(num[5:-5] - vs[5:-5], axis=1)
    assert np.percentile(err, 95) < 0.01  # exact except across the command steps, where the finite difference smears


def test_delayed_shifts_turn_keeps_duration():
    sc = walk_turn(1)
    d = delayed(sc, 0.4)
    assert np.isclose(d.duration, sc.duration) and np.isclose(d.turn_angle, sc.turn_angle)
    assert sc.command(sc.segments[0][0] + 0.1)[2] != 0 and d.command(sc.segments[0][0] + 0.1)[2] == 0
    assert delayed(walk_straight(), 0.4) is not None and delayed(sc, 0.0) is sc


def test_inplace_turn_stays_put_and_turns():
    sc = inplace_turn(1)
    _, pos, yaw, _ = nominal_trajectory(sc, np.zeros(3), 0.0)
    assert np.allclose(pos, 0) and np.isclose(yaw[-1], np.pi / 2, atol=0.02)


def test_sudden_stop_halts_and_delay_moves_stop():
    sc = sudden_stop(0.4, walk=3.0, decel=0.3, hold=3.0)
    _, pos, _, vel = nominal_trajectory(sc, np.zeros(3), 0.0)
    assert np.isclose(pos[-1, 0], 0.4 * 3.0 + 0.2 * 0.3, atol=0.02) and np.allclose(vel[-10:], 0)
    d = delayed(sc, 0.4)
    assert np.isclose(d.stop_at, 3.4) and np.isclose(d.duration, sc.duration) and d.command(3.2)[0] == 0.4


def test_s_curve_returns_to_start_heading():
    sc = s_curve(angle=np.pi / 3)
    _, _, yaw, _ = nominal_trajectory(sc, np.zeros(3), 0.0)
    assert np.isclose(yaw.max(), np.pi / 3, atol=0.03) and np.isclose(yaw[-1], 0.0, atol=0.03)
    d = delayed(sc, 0.3)
    assert len(d.segments) == 4 and np.isclose(d.duration, sc.duration)
