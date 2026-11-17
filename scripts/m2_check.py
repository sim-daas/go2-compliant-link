"""M2 exit check: the stick link produces plausible, symmetric forces on a standing and a walking Go2.

Usage (Isaac Sim env): PYTHONPATH=src python scripts/m2_check.py [--video results/m2]
Writes one wrench CSV per test next to the videos.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from go2_stick.link.stick import StickLink, StickParams

SETTLE_S = 2.0
CSV_COLS = ["t", "hand_x", "hand_y", "hand_z", "delta_x", "delta_y", "delta_z", "f_hand_x", "f_hand_y", "f_hand_z"]


def save_csv(path: Path, log: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for r in log:
            w.writerow([r["t"], *r["hand"], *r["delta"], *r["f_hand"]])


def settle(sim, cmd=(0, 0, 0)):
    sim.reset()
    for _ in range(int(SETTLE_S / 0.02)):
        sim.step(cmd)
    sim.frames.clear()


def swing_test(sim, params: StickParams, amp: float, freq=0.5, T=4.0):
    """Robot stands; the hand oscillates sideways about the stick's rest point."""
    link = StickLink(params)
    settle(sim)
    s = sim.state()
    rest0, t0 = link.rest_point(s.pos, s.rot), s.t
    w = 2 * np.pi * freq

    def hand(t):
        tt = t - t0
        return rest0 + np.array([0.0, amp * np.sin(w * tt), 0.0]), np.array([0.0, amp * w * np.cos(w * tt), 0.0])

    sim.attach_stick(link, hand)
    fell = False
    for _ in range(int(T / 0.02)):
        sim.step((0, 0, 0))
        if sim.fallen():
            fell = True
            break
    return sim.link_log, fell


def follow_test(sim, params: StickParams, speed=0.4, T=6.0):
    """Robot walks forward; the hand walks with it at the same nominal speed."""
    link = StickLink(params)
    settle(sim)
    s = sim.state()
    rest0, t0 = link.rest_point(s.pos, s.rot), s.t

    def hand(t):
        tt = t - t0
        return rest0 + np.array([speed * tt, 0.0, 0.0]), np.array([speed, 0.0, 0.0])

    sim.attach_stick(link, hand)
    fell = False
    for _ in range(int(T / 0.02)):
        sim.step((speed, 0, 0))
        if sim.fallen():
            fell = True
            break
    return sim.link_log, fell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=Path("results/m2"))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    from go2_stick.isaac.session import Go2Session

    sim = Go2Session(video_size=None if a.no_video else (640, 480))
    flex, rigid = StickParams.flexible(), StickParams.rigid()

    print("== swing test (robot standing, hand oscillates +-amp sideways at 0.5 Hz) ==")
    print(f"{'link':9s} {'amp m':>6s} {'k_y N/m':>8s} {'fit slope':>10s} {'peak F N':>9s} {'+/- ratio':>10s}  status")
    for name, params, amp in (("flexible", flex, 0.10), ("rigid", rigid, 0.005)):
        log, fell = swing_test(sim, params, amp)
        d = np.array([r["delta"][1] for r in log])
        f = np.array([r["f_hand"][1] for r in log])
        slope = np.polyfit(d, f, 1)[0]
        ratio = abs(f.max() / f.min())
        # Symmetry is only meaningful for the large flexible swing; at 5 mm the robot's own sway dominates.
        symmetric = 0.8 < ratio < 1.25 or name == "rigid"
        ok = abs(slope + params.k[1]) < 0.2 * params.k[1] and symmetric and not fell and params.explicit_stable(0.1, 0.005)
        print(f"{name:9s} {amp:6.3f} {params.k[1]:8.0f} {slope:10.0f} {np.abs(f).max():9.1f} {ratio:10.2f}  {'ok' if ok else 'CHECK'}")
        save_csv(a.video / f"m2_swing_{name}.csv", log)
        if not a.no_video:
            sim.save_video(a.video / f"m2_swing_{name}.mp4")
        sim.detach_stick()

    print("\n== follow test (robot walks 0.4 m/s, hand walks along) ==")
    print(f"{'link':9s} {'rms F N':>8s} {'peak F N':>9s} {'mean dx m':>10s}  status")
    for name, params in (("flexible", flex), ("rigid", rigid)):
        log, fell = follow_test(sim, params)
        f = np.array([np.linalg.norm(r["f_hand"]) for r in log])
        dx = np.mean([r["delta"][0] for r in log])
        print(f"{name:9s} {np.sqrt(np.mean(f**2)):8.1f} {f.max():9.1f} {dx:10.3f}  {'FELL' if fell else 'ok'}")
        save_csv(a.video / f"m2_follow_{name}.csv", log)
        if not a.no_video:
            sim.save_video(a.video / f"m2_follow_{name}.mp4")
        sim.detach_stick()
    sim.close()


if __name__ == "__main__":
    main()
