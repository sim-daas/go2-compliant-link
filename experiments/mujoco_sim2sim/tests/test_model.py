from pathlib import Path

import mujoco
import pytest

GO2 = Path(__file__).parents[3] / "third_party/mujoco_menagerie/unitree_go2/scene.xml"


@pytest.mark.skipif(not GO2.exists(), reason="run experiments/mujoco_sim2sim/fetch_menagerie.sh")
def test_go2_loads():
    m = mujoco.MjModel.from_xml_path(str(GO2))
    assert m.nu == 12  # 4 legs x (hip, thigh, calf)
