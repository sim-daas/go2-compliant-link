"""Per-policy-step run logger: robot state, hand kinematics, stick force, joint effort and velocity.

Call `record(sim)` after each `sim.step(...)` while a stick is attached. Arrays are exposed as numpy arrays and can
be saved to a compressed npz for later analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class RunLogger:
    def __init__(self):
        self._rows: dict[str, list] = {k: [] for k in ("t", "pos", "yaw", "hand", "hand_vel", "f_hand", "delta", "tau", "qd", "cmd")}

    def record(self, sim, cmd, hand_vel: np.ndarray | None = None) -> None:
        if not sim.link_log:
            return
        s, r = sim.state(), sim.link_log[-1]
        self._rows["t"].append(r["t"])
        self._rows["pos"].append(s.pos)
        self._rows["yaw"].append(float(np.arctan2(s.rot[1, 0], s.rot[0, 0])))
        self._rows["hand"].append(r["hand"])
        self._rows["hand_vel"].append(np.zeros(3) if hand_vel is None else hand_vel)
        self._rows["f_hand"].append(r["f_hand"])
        self._rows["delta"].append(r["delta"])
        self._rows["tau"].append(s.tau)
        self._rows["qd"].append(s.qd)
        self._rows["cmd"].append(np.asarray(cmd, float))

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, float) for k, v in self._rows.items()}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays())
        return path
