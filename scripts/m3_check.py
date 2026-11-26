"""M3 sim check: the robot walks 0.4 m/s with a *yielding* simulated human holding the stick.

Usage (Isaac Sim env): PYTHONPATH=src python scripts/m3_check.py [--no-video]
Compares link type x human reaction stiffness; the prescribed (M2) hand is the reference.
"""

import argparse
from pathlib import Path

import numpy as np

from go2_stick.human.follower import HumanParams, SimulatedHuman
from go2_stick.link.stick import StickLink, StickParams

SPEED, T, SETTLE_S = 0.4, 6.0, 2.0


def run(sim, params: StickParams, human_k: float | None):
    link = StickLink(params)
    sim.reset()
    for _ in range(int(SETTLE_S / 0.02)):
        sim.step((0, 0, 0))
    sim.frames.clear()
    s = sim.state()
    rest0, t0 = link.rest_point(s.pos, s.rot), s.t

    def path(t):
        tt = max(t - t0, 0.0)
        return rest0 + np.array([SPEED * tt, 0, 0]), np.array([SPEED, 0, 0]) * (t >= t0)

    hand = path if human_k is None else SimulatedHuman(HumanParams.from_stiffness(human_k), path, t0=t0)
    sim.attach_stick(link, hand)
    fell = False
    for _ in range(int(T / 0.02)):
        sim.step((SPEED, 0, 0))
        if sim.fallen():
            fell = True
            break
    log = sim.link_log
    track = np.mean([np.linalg.norm(r["hand"] - path(r["t"])[0]) for r in log]) if log else float("nan")
    sim.detach_stick()
    return log, fell, track


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=Path("results/m3"))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    from go2_stick.isaac.session import Go2Session

    sim = Go2Session(video_size=None if a.no_video else (640, 480))
    print(f"{'link':9s} {'human k':>8s} {'rms F N':>8s} {'peak F N':>9s} {'hand-path m':>12s}  status")
    for lname, params in (("flexible", StickParams.flexible()), ("rigid", StickParams.rigid())):
        for k in (None, 2000.0, 300.0, 100.0):
            log, fell, track = run(sim, params, k)
            f = np.array([np.linalg.norm(r["f_hand"]) for r in log])
            lab = "prescribed" if k is None else f"{k:.0f}"
            print(f"{lname:9s} {lab:>8s} {np.sqrt(np.mean(f**2)):8.1f} {f.max():9.1f} {track:12.3f}  {'FELL' if fell else 'ok'}")
            if not a.no_video and k in (None, 100.0):
                sim.save_video(a.video / f"m3_{lname}_{lab}.mp4")
            sim.frames.clear()
    sim.close()


if __name__ == "__main__":
    main()
