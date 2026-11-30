"""M4 runner: link type x human reaction stiffness x seed x scenario -> one CSV row of metrics per run.

Usage (Isaac Sim env; default human stiffness 300 N/m, links rigid flexible admittance):
  PYTHONPATH=src python scripts/run_all.py --seeds 3 --out results/m4 [--scenarios walk_turn_L walk_turn_R] [--video]
Per-run logs go to <out>/logs/*.npz; the summary is <out>/runs.csv (existing rows are kept, finished runs are skipped).
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from go2_stick import metrics as m
from go2_stick.control.links import parse_link
from go2_stick.human.follower import HumanParams, SimulatedHuman
from go2_stick.link.stick import StickLink
from go2_stick.logger import RunLogger
from go2_stick.scenarios import (delayed, inplace_turn, intended_hand_path, nominal_trajectory, s_curve, sudden_stop,
                                 walk_straight, walk_turn)

SETTLE_S, DT = 2.0, 0.02
MAX_TURN_DELAY = 0.5  # s: each seed draws a late-turn offset in [0, MAX_TURN_DELAY]; the same draw is used for every link
SCENARIOS = {"walk_straight": lambda: walk_straight(), "walk_turn_L": lambda: walk_turn(1), "walk_turn_R": lambda: walk_turn(-1),
             "inplace_turn_L": lambda: inplace_turn(1),  # right in-place turns freeze the policy, so only left is offered
             "inplace_turn_R": lambda: inplace_turn(-1),  # only with a policy trained in training/ (--policy-run)
             "sudden_stop": lambda: sudden_stop(), "s_curve": lambda: s_curve()}
COLS = ["scenario", "link", "human_k", "seed", "fell", "rms_force", "peak_force", "hand_jerk", "lag", "energy",
        "hand_path_err", "turn_time", "turn_frac", "heading_err", "stop_dist", "trips", "human_delay", "duration"]


def run_one(sim, scenario, link_name, human_k, seed, noise, video=None):
    sc = SCENARIOS[scenario]()
    params, ctrl = parse_link(link_name)
    delay = 0.0 if human_k is None else MAX_TURN_DELAY * float(np.random.default_rng(1000 + seed).random())
    link = StickLink(params)
    sim.reset()
    for _ in range(int(SETTLE_S / DT)):
        sim.step((0, 0, 0))
    sim.frames.clear()
    s = sim.state()
    yaw0 = float(np.arctan2(s.rot[1, 0], s.rot[0, 0]))
    t0 = s.t
    path = intended_hand_path(delayed(sc, delay), s.pos, yaw0, params, t0=t0)
    hand = path if human_k is None else SimulatedHuman(HumanParams.from_stiffness(human_k), path, t0=t0, noise=noise, seed=seed)
    sim.attach_stick(link, hand)
    log, fell = RunLogger(), False
    for _ in range(int(sc.duration / DT)):
        st = sim.state()
        cmd = sc.command(st.t - t0)
        if ctrl is not None and sim.link_log:
            r = sim.link_log[-1]
            f_body, mz = st.rot.T @ r["f_robot"], (st.rot.T @ r["moment"])[2]
            cmd = ctrl.update(DT, f_body[0], mz, float(np.linalg.norm(r["f_hand"])), cmd)
        sim.step(cmd)
        log.record(sim, cmd, getattr(hand, "v", None))
        if sim.fallen():
            fell = True
            break
    sim.detach_stick()
    if video is not None:
        sim.save_video(video)
    a = log.arrays()
    ref = np.array([path(t)[0] for t in a["t"]])
    yaw = m.unwrap_yaw(a["yaw"])
    bearing = m.unwrap_yaw(np.arctan2(a["pos"][:, 1] - a["hand"][:, 1], a["pos"][:, 0] - a["hand"][:, 0]))
    f = m.force_norm(a["f_hand"])
    t_nom, _, yaw_nom, _ = nominal_trajectory(sc, s.pos, yaw0)  # the robot's own plan (not delayed)
    yaw_ref = np.interp(a["t"] - t0, t_nom, yaw_nom)
    row = dict(
        scenario=scenario, link=link_name, human_k="prescribed" if human_k is None else human_k, seed=seed, fell=int(fell),
        rms_force=m.rms(f), peak_force=f.max(), hand_jerk=m.jerk_rms(a["hand"], DT),
        lag=m.lag(yaw, bearing, DT) if sc.turn_angle else float("nan"),
        energy=m.energy(a["tau"], a["qd"], DT), hand_path_err=m.path_error(a["hand"], ref),
        turn_time=m.completion_time(a["t"], a["yaw"], sc.turn_angle) if sc.turn_angle else float("nan"),
        turn_frac=m.turn_fraction(a["yaw"], sc.turn_angle) if sc.turn_angle else float("nan"),
        heading_err=m.heading_error(a["yaw"], yaw_ref),
        stop_dist=m.stop_distance(a["t"], a["pos"], t0 + sc.stop_at) if sc.stop_at is not None else float("nan"),
        trips=ctrl.trips if ctrl else 0, human_delay=delay,
        duration=float(a["t"][-1] - a["t"][0]),
    )
    return row, log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/m4"))
    ap.add_argument("--scenarios", nargs="+", default=["walk_turn_L", "walk_turn_R"], choices=list(SCENARIOS))
    ap.add_argument("--links", nargs="+", default=["rigid", "flexible", "admittance"],
                    help="link specs, e.g. rigid flexible admittance flexible:k0.5:c2 (see control/links.py)")
    ap.add_argument("--human-k", nargs="+", default=["300"],
                    help="reaction stiffness N/m, or 'prescribed' for the M2 hand")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0, help="first seed; use fresh seeds for evaluation after tuning")
    ap.add_argument("--noise", type=float, default=0.5, help="hand tremor force std, N per physics tick")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--policy-run", type=Path, help="Isaac Lab run folder of a policy trained in training/ (default: bundled)")
    a = ap.parse_args()

    csv_path = a.out / "runs.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            done = {(r["scenario"], r["link"], r["human_k"], r["seed"]) for r in csv.DictReader(f)}
    a.out.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()

    for spec in a.links:
        parse_link(spec)  # fail fast on a typo, before the simulator starts

    from go2_stick.isaac.session import Go2Session

    sim = Go2Session(video_size=(640, 480) if a.video else None, policy_run=a.policy_run)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new_file:
            w.writeheader()
        for sc, link, hk, seed in itertools.product(a.scenarios, a.links, a.human_k, range(a.seed_start, a.seed_start + a.seeds)):
            k = None if hk == "prescribed" else float(hk)
            if (sc, link, "prescribed" if k is None else str(k), str(seed)) in done:
                continue
            if k is None and seed > a.seed_start:
                continue  # the prescribed hand is deterministic: one run is enough
            tag = f"{sc}_{link}_{hk}_s{seed}"
            row, log = run_one(sim, sc, link, k, seed, a.noise, a.out / "videos" / f"{tag}.mp4" if a.video and seed == a.seed_start else None)
            log.save(a.out / "logs" / f"{tag}.npz")
            w.writerow(row)
            f.flush()
            print(tag, {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items() if k_ not in ("scenario", "link", "seed")})
    sim.close()


if __name__ == "__main__":
    main()
