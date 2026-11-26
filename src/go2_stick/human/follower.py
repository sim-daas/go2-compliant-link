"""Simulated human: a hand that tries to follow an intended path but yields to the stick force.

The hand is a point mass on a spring-damper anchored to the intended hand path:

    m a = k_h (x_des - x) + c_h (v_des - v) + F_link

`k_h` is the *reaction stiffness*: how firmly the person holds the hand on their intended path. A large value
approaches the prescribed (infinitely stiff) hand used in M2; a small value lets the hand be pulled by the stick.
Parameters are given as natural frequency and damping ratio so the step response is easy to check against theory.

Pure numpy, no simulator imports. Usable as the `hand(t)` callable of `Go2Session.attach_stick`: the session passes
the stick force back through `observe`, and the hand integrates up to time `t` using the last observed force.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Path = Callable[[float], tuple[np.ndarray, np.ndarray]]  # t -> (position, velocity), world frame


@dataclass(frozen=True)
class HumanParams:
    mass: float = 2.0  # effective hand/arm mass, kg
    wn: float = 2 * np.pi * 2.0  # natural frequency of the hand on its path, rad/s
    zeta: float = 0.7  # damping ratio

    @property
    def k(self) -> float:
        """Reaction stiffness, N/m."""
        return self.mass * self.wn**2

    @property
    def c(self) -> float:
        return 2.0 * self.zeta * self.mass * self.wn

    @classmethod
    def from_stiffness(cls, k: float, mass: float = 2.0, zeta: float = 0.7) -> "HumanParams":
        return cls(mass=mass, wn=float(np.sqrt(k / mass)), zeta=zeta)

    def explicit_stable(self, dt: float) -> bool:
        """Semi-implicit Euler is stable for `wn dt < 2` and `c dt / m < 2`; require a margin of 5x."""
        return bool(self.wn * dt < 0.4 and self.c * dt / self.mass < 0.4)


class SimulatedHuman:
    """Stateful hand. `path` is the intended hand trajectory; `observe` feeds back the stick force on the hand."""

    def __init__(self, params: HumanParams, path: Path, t0: float = 0.0, noise: float = 0.0, seed: int = 0):
        """`noise` is the std (N) of a white random force on the hand per physics tick, standing in for tremor."""
        self.p = params
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.path = path
        self.t = t0
        x0, _ = path(t0)
        self.x = np.array(x0, float)
        self.v = np.zeros(3)
        self.force = np.zeros(3)

    def observe(self, force_on_hand: np.ndarray) -> None:
        self.force = np.asarray(force_on_hand, float)

    def step(self, dt: float, force_on_hand: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if force_on_hand is not None:
            self.force = np.asarray(force_on_hand, float)
        x_des, v_des = self.path(self.t)
        f = self.force + self.rng.normal(0.0, self.noise, 3) if self.noise else self.force
        a = (self.p.k * (np.asarray(x_des, float) - self.x) + self.p.c * (np.asarray(v_des, float) - self.v) + f) / self.p.mass
        self.v = self.v + a * dt  # semi-implicit Euler
        self.x = self.x + self.v * dt
        self.t += dt
        return self.x.copy(), self.v.copy()

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Advance to time `t` (using the last observed force) and return the hand state."""
        dt = t - self.t
        if dt > 0:
            self.step(dt)
        return self.x.copy(), self.v.copy()
