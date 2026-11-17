"""M1 exit check: the Go2 tracks velocity commands in MuJoCo without falling. Optionally records videos."""

import argparse
from pathlib import Path

import numpy as np

from go2 import Go2Config, Go2Walker

CASES = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "lateral": (0.0, 0.3, 0.0),
    "yaw": (0.0, 0.0, 0.8),
    "arc": (0.4, 0.0, 0.4),
}


def run(cmd, seconds=8.0, settle=2.0, cfg=None, recorder_cls=None):
    w = Go2Walker(cfg)
    rec = recorder_cls(w.model) if recorder_cls else None
    for _ in range(int(settle / 0.02)):
        w.step((0, 0, 0))
        if rec:
            rec.capture(w.data)
    w.energy = 0.0
    vels, fell_at = [], None
    for i in range(int(seconds / 0.02)):
        w.step(cmd)
        vels.append(w.base_velocity_body())
        if rec:
            rec.capture(w.data)
        if w.fallen():
            fell_at = i * 0.02
            break
    v = np.mean(vels[len(vels) // 4 :], axis=0)
    return v, fell_at, w.energy / max(len(vels) * 0.02, 1e-9), rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--damping", type=float, default=0.0)
    ap.add_argument("--friction", type=float, default=0.0)
    ap.add_argument("--armature", type=float, default=None)
    ap.add_argument("--foot-friction", type=float, default=None)
    ap.add_argument("--foot-condim", type=int, default=None)
    ap.add_argument("--video", type=Path, default=None, help="directory for per-case mp4s")
    a = ap.parse_args()
    cfg = Go2Config(a.damping, a.friction, a.armature, a.foot_friction, a.foot_condim)
    rec_cls = None
    if a.video:
        from video import Recorder as rec_cls
    print(f"{'case':8s} {'cmd (vx,vy,wz)':22s} {'measured (vx,vy,wz)':26s} {'mech power W':>12s}  status")
    for name, cmd in CASES.items():
        v, fell, p, rec = run(cmd, cfg=cfg, recorder_cls=rec_cls)
        status = f"FELL at {fell:.1f}s" if fell is not None else "ok"
        print(f"{name:8s} {str(cmd):22s} {np.array2string(v, precision=2):26s} {p:12.1f}  {status}")
        if rec:
            rec.save(a.video / f"mujoco_{name}.mp4")
