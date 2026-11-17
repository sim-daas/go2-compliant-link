import numpy as np
import pytest

from go2_stick.isaac.session import quat_to_rot
from go2_stick.link.stick import StickLink, StickParams

Z = np.zeros(3)
I3 = np.eye(3)


def make(params=None):
    return StickLink(params or StickParams.flexible())


def test_no_force_at_rest():
    link = make()
    p = np.array([1.0, 2.0, 0.3])
    hand = link.rest_point(p, I3)
    r = link.evaluate(p, I3, Z, Z, hand, Z)
    assert np.allclose(r.force_on_hand, 0) and np.allclose(r.force_on_robot, 0)


def test_static_displacement_is_spring_force_per_axis():
    link = make()
    p = np.zeros(3)
    rest = link.rest_point(p, I3)
    for axis in range(3):
        d = np.zeros(3)
        d[axis] = 0.1
        r = link.evaluate(p, I3, Z, Z, rest + d, Z)
        assert r.force_on_hand[axis] == pytest.approx(-link.p.k[axis] * 0.1)
        assert np.count_nonzero(np.abs(r.force_on_hand) > 1e-9) == 1


def test_newton_third_law_and_damping():
    link = make()
    p = np.zeros(3)
    rest = link.rest_point(p, I3)
    r = link.evaluate(p, I3, Z, Z, rest, np.array([0.5, 0, 0]))  # hand moving away: damper resists
    assert r.force_on_hand[0] == pytest.approx(-link.p.c[0] * 0.5)
    assert np.allclose(r.force_on_hand + r.force_on_robot, 0)


def test_stiffness_follows_robot_yaw():
    """A hand offset along the robot's own y axis feels the y stiffness, whatever the robot heading."""
    link = make()
    rot = quat_to_rot(np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]))  # robot yawed 90 deg
    p = np.zeros(3)
    rest = link.rest_point(p, rot)
    r = link.evaluate(p, rot, Z, Z, rest + rot @ np.array([0, 0.1, 0]), Z)
    assert np.allclose(r.force_on_hand, rot @ np.array([0, -link.p.k[1] * 0.1, 0]))


def test_robot_moving_with_hand_gives_no_damping_force():
    link = make()
    p = np.zeros(3)
    v = np.array([0.4, 0, 0])
    r = link.evaluate(p, I3, v, Z, link.rest_point(p, I3), v)
    assert np.allclose(r.force_on_hand, 0)


def test_lever_arm_moment():
    link = make()
    p = np.zeros(3)
    rest = link.rest_point(p, I3)
    r = link.evaluate(p, I3, Z, Z, rest + np.array([0, 0.1, 0]), Z)  # pushes robot toward +y at the stick tip
    assert r.force_on_robot[1] > 0
    assert np.allclose(r.mount_moment, np.cross(link.p.rest, r.force_on_robot))


def test_rigid_is_much_stiffer():
    assert StickParams.rigid().k.min() > 10 * StickParams.flexible().k.max()


def test_explicit_stability_guard():
    """Go2 trunk pitch/yaw inertia is about 0.1 kg m^2 and physics runs at 5 ms."""
    inertia, dt = 0.1, 0.005
    assert StickParams.flexible().explicit_stable(inertia, dt)
    assert StickParams.rigid().explicit_stable(inertia, dt)
    unstable = StickParams(c=np.full(3, 60.0))  # the damping that made the first rigid run chatter
    assert not unstable.explicit_stable(inertia, dt)
