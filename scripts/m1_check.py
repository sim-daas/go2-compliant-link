"""M1 exit check: the Go2 tracks body-velocity commands in Isaac Sim without falling, with video.

Usage (Isaac Sim env): python scripts/m1_check.py [--video results/m1] [--policy-run <Isaac Lab run dir>] [--turns]
--turns adds the slow-turn cases that freeze the bundled policy (dead zone, docs/NOTES.md); use it to check a policy
trained with training/.
"""

import argparse
from pathlib import Path

import numpy as np

CASES = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "lateral": (0.0, 0.3, 0.0),
    "yaw_left": (0.0, 0.0, 1.0),
    "yaw_right": (0.0, 0.0, -1.0),
    "turn": (0.2, 0.0, 0.8),
    "arc": (0.4, 0.0, 0.4),
}
TURN_CASES = {
    "yaw_l_0.5": (0.0, 0.0, 0.5),
    "yaw_r_0.5": (0.0, 0.0, -0.5),
    "yaw_l_0.8": (0.0, 0.0, 0.8),
    "yaw_r_0.8": (0.0, 0.0, -0.8),
    "slow_r": (0.1, 0.0, -0.8),
}
SETTLE_S, RUN_S = 2.0, 8.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=None, help="directory for per-case mp4s")
    ap.add_argument("--policy-run", type=Path, default=None, help="policy trained in training/ (default: bundled)")
    ap.add_argument("--turns", action="store_true", help="also run the slow-turn dead-zone cases")
    a = ap.parse_args()

    from go2_stick.isaac.session import POLICY_DT, Go2Session

    sim = Go2Session(video_size=(640, 480) if a.video else None, policy_run=a.policy_run)
    cases = {**CASES, **(TURN_CASES if a.turns else {})}
    print(f"{'case':8s} {'cmd (vx,vy,wz)':20s} {'measured (vx,vy,wz)':24s} {'mech W':>7s}  status")
    for name, cmd in cases.items():
        sim.reset()
        for _ in range(int(SETTLE_S / POLICY_DT)):
            sim.step((0, 0, 0))
        sim.frames.clear()
        vel, power, fell_at = [], [], None
        for i in range(int(RUN_S / POLICY_DT)):
            sim.step(cmd)
            s = sim.state()
            vel.append(s.vel_cmd_space)
            power.append(np.sum(np.maximum(0.0, s.tau * s.qd)))
            if sim.fallen(s):
                fell_at = i * POLICY_DT
                break
        v = np.mean(vel[len(vel) // 4 :], axis=0)
        status = f"FELL at {fell_at:.1f}s" if fell_at is not None else "ok"
        print(f"{name:8s} {str(cmd):20s} {np.array2string(v, precision=2):24s} {np.mean(power):7.1f}  {status}")
        if a.video:
            sim.save_video(a.video / f"isaac_{name}.mp4")
    sim.close()


if __name__ == "__main__":
    main()
