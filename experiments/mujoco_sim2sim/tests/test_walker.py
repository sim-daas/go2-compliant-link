import numpy as np
import pytest

from go2 import GO2_XML, MJ_FROM_POLICY, POLICY

pytestmark = pytest.mark.skipif(
    not (GO2_XML.exists() and POLICY.exists()), reason="run experiments/mujoco_sim2sim/fetch_menagerie.sh and fetch_go2_policy.sh"
)


def test_joint_remap_is_a_permutation():
    assert sorted(MJ_FROM_POLICY) == list(range(12))


def test_stands_and_tracks_lateral_command():
    from go2 import Go2Walker

    w = Go2Walker()
    for _ in range(100):  # 2 s settle
        w.step((0, 0, 0))
    assert not w.fallen()
    assert np.linalg.norm(w.base_velocity_body()) < 0.05
    vs = []
    for _ in range(250):  # 5 s lateral walk
        w.step((0, 0.3, 0))
        vs.append(w.base_velocity_body()[1])
    assert not w.fallen()
    assert np.mean(vs[100:]) > 0.15
