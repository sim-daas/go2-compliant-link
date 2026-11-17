import numpy as np

from go2_stick.isaac.session import quat_to_rot


def test_identity_quaternion():
    assert np.allclose(quat_to_rot(np.array([1.0, 0, 0, 0])), np.eye(3))


def test_quarter_turn_about_z():
    r = quat_to_rot(np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]))
    assert np.allclose(r @ [1, 0, 0], [0, 1, 0])  # x axis maps to y
    assert np.allclose(r.T @ r, np.eye(3))
