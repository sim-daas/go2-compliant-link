"""Legged Go2 backend: body-velocity command (vx, vy, wz) -> joint torques.

Runs the Go2 flat-terrain policy bundled with Isaac Sim inside MuJoCo (sim-to-sim). The policy contract
(observation order, action scale, PD gains, motor limits) is documented in docs/NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).parents[2]
GO2_XML = ROOT / "third_party/mujoco_menagerie/unitree_go2/scene.xml"
POLICY = ROOT / "third_party/go2_policy/physx_policy.pt"

# Policy joint order is type-major (4 hips, 4 thighs, 4 calves; FL FR RL RR).
# Menagerie actuator order is leg-major (FL hip/thigh/calf, FR ..., RL ..., RR ...).
_LEGS, _TYPES = 4, 3
MJ_FROM_POLICY = np.array([leg * _TYPES + typ for typ in range(_TYPES) for leg in range(_LEGS)])

DEFAULT_Q = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])  # policy order
ACTION_SCALE = 0.25
KP, KD = 25.0, 0.5
EFFORT_LIMIT, VELOCITY_LIMIT = 23.5, 30.0  # Isaac DCMotor: saturation effort equals effort limit
POLICY_DT = 0.02  # physics 0.005 s x decimation 4 in training
INIT_HEIGHT = 0.35


@dataclass
class Go2Config:
    """Physics overrides that make Menagerie match the training model. Each is logged in docs/NOTES.md."""

    joint_damping: float = 0.0  # Menagerie ships 2.0; training used 0
    joint_frictionloss: float = 0.0  # Menagerie ships 0.2; training used 0
    joint_armature: float | None = 0.0  # Menagerie ships 0.01; the training asset has none
    foot_friction: float | None = 1.0  # sliding friction; training used 1.0 (ground x foot, multiplied)
    foot_condim: int | None = 3  # Menagerie uses 6 (torsional + rolling friction)


class Go2Walker:
    def __init__(self, cfg: Go2Config | None = None, xml: Path = GO2_XML, policy: Path = POLICY):
        self.cfg = cfg or Go2Config()
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self._apply_overrides()
        self.base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.n_sub = round(POLICY_DT / self.model.opt.timestep)
        self.policy = torch.jit.load(str(policy), map_location="cpu").eval()
        self.last_action = np.zeros(12)
        self.energy = 0.0  # J, sum of max(0, tau * qdot) dt over the leg joints
        self.reset()

    def _apply_overrides(self) -> None:
        m, c = self.model, self.cfg
        m.dof_damping[6:] = c.joint_damping
        m.dof_frictionloss[6:] = c.joint_frictionloss
        if c.joint_armature is not None:
            m.dof_armature[6:] = c.joint_armature
        for leg in ("FL", "FR", "RL", "RR"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, leg)
            if c.foot_friction is not None:
                m.geom_friction[g, 0] = c.foot_friction
            if c.foot_condim is not None:
                m.geom_condim[g] = c.foot_condim

    # state helpers -----------------------------------------------------------------------------
    def joint_pos(self) -> np.ndarray:
        """Joint positions in policy order."""
        return self.data.qpos[7:][MJ_FROM_POLICY]

    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[6:][MJ_FROM_POLICY]

    def rot(self) -> np.ndarray:
        """Base-to-world rotation matrix."""
        return self.data.xmat[self.base].reshape(3, 3)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = (0.0, 0.0, INIT_HEIGHT)
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qpos[7:][MJ_FROM_POLICY] = DEFAULT_Q
        mujoco.mj_forward(self.model, self.data)
        self.last_action[:] = 0.0
        self.energy = 0.0

    # policy ------------------------------------------------------------------------------------
    def observation(self, cmd: np.ndarray) -> np.ndarray:
        r = self.rot()
        lin_vel_b = r.T @ self.data.qvel[:3]  # free-joint linear velocity is in the world frame
        ang_vel_b = self.data.qvel[3:6]  # free-joint angular velocity is in the body frame
        gravity_b = r.T @ np.array([0.0, 0.0, -1.0])
        return np.concatenate(
            [lin_vel_b, ang_vel_b, gravity_b, cmd, self.joint_pos() - DEFAULT_Q, self.joint_vel(), self.last_action]
        ).astype(np.float32)

    def _torque(self, q_target: np.ndarray) -> np.ndarray:
        """PD torque with Isaac's DC-motor speed-torque clipping, in policy order."""
        q, qd = self.joint_pos(), self.joint_vel()
        tau = KP * (q_target - q) - KD * qd
        top = np.clip(EFFORT_LIMIT * (1.0 - qd / VELOCITY_LIMIT), 0.0, EFFORT_LIMIT)
        bottom = np.clip(EFFORT_LIMIT * (-1.0 - qd / VELOCITY_LIMIT), -EFFORT_LIMIT, 0.0)
        return np.clip(tau, bottom, top)

    def step(self, cmd=(0.0, 0.0, 0.0)) -> np.ndarray:
        """Advance one policy period (0.02 s). Returns the applied joint torques in policy order."""
        cmd = np.asarray(cmd, dtype=np.float64)
        with torch.no_grad():
            action = self.policy(torch.from_numpy(self.observation(cmd))[None])[0].numpy().astype(np.float64)
        self.last_action = action
        q_target = DEFAULT_Q + ACTION_SCALE * action
        dt = self.model.opt.timestep
        for _ in range(self.n_sub):
            tau = self._torque(q_target)
            self.data.ctrl[MJ_FROM_POLICY] = tau
            self.energy += float(np.sum(np.maximum(0.0, tau * self.joint_vel()))) * dt
            mujoco.mj_step(self.model, self.data)
        return tau

    # convenience -------------------------------------------------------------------------------
    def base_velocity_body(self) -> np.ndarray:
        """(vx, vy, wz) in the body frame."""
        return np.array([*(self.rot().T @ self.data.qvel[:3])[:2], self.data.qvel[5]])

    def fallen(self) -> bool:
        """Training-style termination: the trunk touches the ground, or the body is tilted past ~60 degrees.

        Base height is not used: the policy legitimately crouches to ~0.15 m while walking.
        """
        m, d = self.model, self.data
        for c in d.contact[: d.ncon]:
            bodies = (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
            if self.base in bodies and 0 in bodies:  # body 0 is the world (floor)
                return True
        return self.rot()[2, 2] < 0.5
