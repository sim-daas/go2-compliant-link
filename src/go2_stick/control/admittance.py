"""Admittance controller: the robot's body-velocity command yields to the force the person puts on the stick.

Two channels, each `M dv + D v + K x = F_ext - F_ref` where x integrates v. With K = 0 (pure admittance) the offset
never returns; with K > 0 (impedance) it relaxes back to the planned path when the force goes away.
For K = 0 this is a first-order lag with gain 1/D and time constant M/D:
  surge: F_ext is the stick force on the robot along its forward axis (N)  -> adds to vx
  yaw:   F_ext is the stick moment on the robot about the vertical axis (N m) -> adds to wz
The command is `v_cmd = v_path + v`, then clamped. Safety layers, in order:
  1. clamp each admittance velocity and the final command;
  2. a floor on forward speed while turning along a path that moves forward (the Go2 policy freezes at slow turns, see docs/NOTES.md);
  3. a latched force-limit stop: zero command while the handle force exceeds `force_limit`, released below
     `release_frac * force_limit`. Each engagement counts as one trip.
Pure numpy; units tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdmittanceParams:
    m_surge: float = 10.0  # kg
    d_surge: float = 50.0  # N s/m
    m_yaw: float = 1.0  # kg m^2
    d_yaw: float = 10.0  # N m s/rad
    k_surge: float = 0.0  # N/m restoring stiffness on the surge offset (0 = pure admittance)
    k_yaw: float = 0.0  # N m/rad restoring stiffness on the heading offset (0 = pure admittance)
    f_ref: float = 0.0  # surge preload, N (positive pulls the robot forward)
    max_adm_v: float = 0.3  # clamp on the admittance surge velocity, m/s
    max_adm_w: float = 0.5  # clamp on the admittance yaw rate, rad/s
    vx_range: tuple[float, float] = (0.0, 0.6)  # final forward command, m/s
    wz_max: float = 0.8  # final yaw-rate command magnitude, rad/s
    turn_floor_vx: float = 0.25  # minimum forward speed while |wz| > turn_wz_thresh
    turn_wz_thresh: float = 0.1
    floor_min_path_vx: float = 0.05  # the floor only applies when the planned path itself moves forward
    force_limit: float = 40.0  # N, handle force that triggers the stop
    release_frac: float = 0.5


class AdmittanceController:
    def __init__(self, params: AdmittanceParams | None = None):
        self.p = params or AdmittanceParams()
        self.reset()

    def reset(self) -> None:
        self.v_adm = 0.0
        self.w_adm = 0.0
        self.x_adm = 0.0  # integrated surge offset from the planned path, m
        self.th_adm = 0.0  # integrated heading offset from the planned path, rad
        self.stopped = False
        self.trips = 0

    def update(self, dt: float, f_surge: float, m_yaw: float, handle_force: float,
               v_path: tuple[float, float, float]) -> tuple[float, float, float]:
        """One control step. `f_surge` and `m_yaw` are the stick force/moment on the robot in its body frame."""
        p = self.p
        self.v_adm += dt * (f_surge - p.f_ref - p.d_surge * self.v_adm - p.k_surge * self.x_adm) / p.m_surge
        self.w_adm += dt * (m_yaw - p.d_yaw * self.w_adm - p.k_yaw * self.th_adm) / p.m_yaw
        self.v_adm = float(np.clip(self.v_adm, -p.max_adm_v, p.max_adm_v))
        self.w_adm = float(np.clip(self.w_adm, -p.max_adm_w, p.max_adm_w))
        self.x_adm += dt * self.v_adm
        self.th_adm += dt * self.w_adm

        vx = float(np.clip(v_path[0] + self.v_adm, *p.vx_range))
        wz = float(np.clip(v_path[2] + self.w_adm, -p.wz_max, p.wz_max))
        if abs(wz) > p.turn_wz_thresh and v_path[0] > p.floor_min_path_vx:
            vx = max(vx, p.turn_floor_vx)

        if not self.stopped and handle_force > p.force_limit:
            self.stopped = True
            self.trips += 1
        elif self.stopped and handle_force < p.release_frac * p.force_limit:
            self.stopped = False
        if self.stopped:
            return 0.0, 0.0, 0.0
        return vx, float(v_path[1]), wz
