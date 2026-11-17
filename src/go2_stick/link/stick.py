"""Lumped compliant stick between the robot's harness and the human's hand.

The stick is a 3-axis spring-damper. Its rest handle position is fixed in the robot's base frame
(`harness + rest`). When the hand is displaced from that point the stick pulls the hand back and pushes the
robot with the equal and opposite force, applied at the rest point so the robot also feels the lever-arm moment.

Pure numpy: no simulator imports, so it is unit-testable and reusable by any backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class StickParams:
    harness: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.08]))  # mount, base frame, m
    rest: np.ndarray = field(default_factory=lambda: np.array([-0.5, 0.0, 0.3]))  # handle rest, from mount, m
    k: np.ndarray = field(default_factory=lambda: np.array([300.0, 150.0, 300.0]))  # N/m per base axis (x, y, z)
    c: np.ndarray = field(default_factory=lambda: np.array([8.0, 6.0, 8.0]))  # N s/m per base axis

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.rest))

    @classmethod
    def flexible(cls, **kw) -> "StickParams":
        return cls(**kw)

    @classmethod
    def rigid(cls, **kw) -> "StickParams":
        """Very stiff link: the hand and robot are close to rigidly coupled.

        Damping stays low: the force is applied explicitly at the end of a lever arm on a light trunk, and a larger
        damper makes the coupling chatter (see `explicit_stable`).
        """
        return cls(k=np.full(3, 5000.0), c=np.full(3, 15.0), **kw)

    def explicit_stable(self, trunk_inertia: float, dt: float) -> bool:
        """Conservative stability check for applying the stick force explicitly each physics tick.

        The force acts on the trunk's rotation through the lever arm, so stiffness and damping are scaled by
        length squared against the trunk inertia. Requires `c L^2 dt / I < 1` and `k L^2 dt^2 / I < 1`.
        """
        lever2 = self.length**2
        return bool(
            self.c.max() * lever2 * dt / trunk_inertia < 1.0 and self.k.max() * lever2 * dt**2 / trunk_inertia < 1.0
        )


@dataclass
class LinkResult:
    force_on_hand: np.ndarray  # world frame, N
    force_on_robot: np.ndarray  # world frame, N (equal and opposite)
    rest_point: np.ndarray  # world position where the robot-side force acts
    mount_moment: np.ndarray  # world frame moment of the robot-side force about the harness point, N m
    delta_base: np.ndarray  # hand displacement from rest, base frame, m

    @property
    def handle_force(self) -> float:
        return float(np.linalg.norm(self.force_on_hand))


class StickLink:
    def __init__(self, params: StickParams | None = None):
        self.p = params or StickParams.flexible()

    def mount_point(self, base_pos: np.ndarray, base_rot: np.ndarray) -> np.ndarray:
        return base_pos + base_rot @ self.p.harness

    def rest_point(self, base_pos: np.ndarray, base_rot: np.ndarray) -> np.ndarray:
        return base_pos + base_rot @ (self.p.harness + self.p.rest)

    def evaluate(
        self,
        base_pos: np.ndarray,
        base_rot: np.ndarray,
        base_lin_vel: np.ndarray,
        base_ang_vel: np.ndarray,
        hand_pos: np.ndarray,
        hand_vel: np.ndarray,
    ) -> LinkResult:
        """All inputs and outputs in the world frame; stiffness is applied along the base axes."""
        r_world = base_rot @ (self.p.harness + self.p.rest)
        rest = base_pos + r_world
        rest_vel = base_lin_vel + np.cross(base_ang_vel, r_world)
        delta_b = base_rot.T @ (hand_pos - rest)
        ddelta_b = base_rot.T @ (hand_vel - rest_vel)
        f_hand = base_rot @ (-(self.p.k * delta_b + self.p.c * ddelta_b))
        f_robot = -f_hand
        lever = base_rot @ self.p.rest
        return LinkResult(f_hand, f_robot, rest, np.cross(lever, f_robot), delta_b)
