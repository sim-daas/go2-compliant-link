"""Scenario definitions: an open-loop body-velocity command schedule and the hand path a person would intend.

The intended hand path is the stick's rest point carried along the nominal (open-loop, unicycle) robot trajectory, so a
person who walks exactly with the robot would feel zero stick force. Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from go2_stick.link.stick import StickParams


@dataclass(frozen=True)
class Scenario:
    name: str
    segments: tuple[tuple[float, float, float, float], ...]  # (duration s, vx, vy, wz)
    turn_angle: float = 0.0  # signed total yaw change, rad (0 for straight)
    stop_at: float | None = None  # time (s from start) at which the command stops, for stop scenarios

    @property
    def duration(self) -> float:
        return sum(s[0] for s in self.segments)

    def command(self, t: float) -> tuple[float, float, float]:
        """Body-velocity command at time `t` since the start of the scenario (holds the last segment afterwards)."""
        acc = 0.0
        for dur, vx, vy, wz in self.segments:
            if t < acc + dur:
                return vx, vy, wz
            acc += dur
        return 0.0, 0.0, 0.0


def walk_straight(speed: float = 0.4, duration: float = 6.0) -> Scenario:
    return Scenario("walk_straight", ((duration, speed, 0.0, 0.0),))


def walk_turn(direction: int = 1, speed: float = 0.4, rate: float = 0.5, angle: float = np.pi / 2,
              lead: float = 1.5, tail: float = 2.0) -> Scenario:
    """Walk, turn through `angle` while walking, walk on. `direction` +1 is left, -1 is right."""
    d = float(np.sign(direction))
    return Scenario(
        f"walk_turn_{'L' if d > 0 else 'R'}",
        ((lead, speed, 0.0, 0.0), (angle / rate, speed, 0.0, d * rate), (tail, speed, 0.0, 0.0)),
        turn_angle=d * angle,
    )


def inplace_turn(direction: int = 1, rate: float = 1.0, angle: float = np.pi / 2, lead: float = 1.5, tail: float = 2.0) -> Scenario:
    """Stand, turn on the spot through `angle` at `rate`, stand. `direction` +1 is left."""
    d = float(np.sign(direction))
    return Scenario(f"inplace_turn_{'L' if d > 0 else 'R'}", ((lead, 0.0, 0.0, 0.0), (angle / rate, 0.0, 0.0, d * rate), (tail, 0.0, 0.0, 0.0)),
                    turn_angle=d * angle)


def sudden_stop(speed: float = 0.4, walk: float = 3.0, decel: float = 0.3, hold: float = 3.0) -> Scenario:
    """Walk, then stop for an obstacle: one short half-speed step, then a zero command. The stop is unannounced."""
    return Scenario("sudden_stop", ((walk, speed, 0.0, 0.0), (decel, speed / 2, 0.0, 0.0), (hold, 0.0, 0.0, 0.0)),
                    stop_at=walk)


def s_curve(speed: float = 0.4, rate: float = 0.5, angle: float = np.pi / 3, lead: float = 1.5, tail: float = 2.0) -> Scenario:
    """Walk, turn left through `angle`, then right through `angle`, walk on. Net heading change is zero."""
    dur = angle / rate
    return Scenario("s_curve", ((lead, speed, 0.0, 0.0), (dur, speed, 0.0, rate), (dur, speed, 0.0, -rate), (tail, speed, 0.0, 0.0)))


def delayed(sc: Scenario, delay: float) -> Scenario:
    """The same scenario with every manoeuvre starting `delay` s later: a person who reacts late.

    The first segment is lengthened and the last shortened by `delay`, so the total duration is unchanged. Only valid
    for scenarios shaped lead / manoeuvre... / tail; a single-segment (straight) scenario is returned unchanged.
    """
    if len(sc.segments) < 3 or delay == 0.0:
        return sc
    (d0, *r0), *mid, (dn, *rn) = sc.segments
    if dn < delay:
        raise ValueError("delay longer than the tail segment")
    stop = None if sc.stop_at is None else sc.stop_at + delay
    return Scenario(sc.name, ((d0 + delay, *r0), *mid, (dn - delay, *rn)), sc.turn_angle, stop)


def nominal_trajectory(sc: Scenario, pos0: np.ndarray, yaw0: float, dt: float = 0.02):
    """Integrate the command as a unicycle from the start pose. Returns (t, pos (N,3), yaw (N,), v_world (N,3))."""
    n = int(round(sc.duration / dt)) + 1
    t = np.arange(n) * dt
    pos, yaw, vel = np.tile(pos0.astype(float), (n, 1)), np.full(n, yaw0, float), np.zeros((n, 3))
    for i in range(n - 1):
        vx, vy, wz = sc.command(t[i])
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        vel[i] = (c * vx - s * vy, s * vx + c * vy, 0.0)
        pos[i + 1] = pos[i] + vel[i] * dt
        yaw[i + 1] = yaw[i] + wz * dt
    vel[-1] = vel[-2]
    return t, pos, yaw, vel


def intended_hand_path(sc: Scenario, pos0: np.ndarray, yaw0: float, params: StickParams, t0: float = 0.0):
    """Return `path(t) -> (position, velocity)` for the hand, with `t` in simulator time and the scenario starting at `t0`."""
    t, pos, yaw, vel = nominal_trajectory(sc, pos0, yaw0)
    wz = np.array([sc.command(ti)[2] for ti in t])
    off = params.harness + params.rest

    def path(ts: float):
        tt = float(np.clip(ts - t0, 0.0, t[-1]))
        i = min(int(round(tt / (t[1] - t[0]))), len(t) - 1)
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        r = np.array([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]])
        v = vel[i] + np.cross([0.0, 0.0, wz[i]], r)
        return pos[i] + r, v

    return path
