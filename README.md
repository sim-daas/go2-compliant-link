# go2-compliant-link

A learning demo on physical human-robot guidance: how a quadruped guide robot's control of its end of a
**flexible physical link** changes what the human feels at the handle. It compares three links with a legged Unitree
Go2 in Isaac Sim:

1. **Rigid** stick
2. **Passive flexible** stick (swept stiffness and damping)
3. **Actively compliant** link: admittance control at the robot end, with force-limit safety

The topic is inspired by current research on robotic guide dogs (see [docs/NOTES.md](docs/NOTES.md)). This project does
not replicate or reproduce any published study. It is built to understand the problem: legged locomotion under a
velocity command, compliant links, force sensing and admittance control.

[![Comparison video: rigid, passive flexible and admittance-controlled links in a walking turn](docs/media/comparison.png)](docs/media/comparison.mp4)

*Click the image for the 36 s comparison video ([docs/media/comparison.mp4](docs/media/comparison.mp4)).*

## Scope (read this first)

- A learning demo, simulation only. Nothing here is a research result.
- The human is a parametric second-order follower, not a user model.
- Metrics are **proxies** for human workload (handle force, jerk, lag) and robot energy (joint mechanical work).
  They are not user-study results.
- Stick parameters are assumptions, not values from the reference study.
- The Go2 gait is the policy bundled with Isaac Sim. It cannot sustain slow in-place turns, so the primary turn is
  made while walking (details in NOTES.md).

## Quick start

```bash
conda env create -f environment.yml   # analysis + tests
conda activate go2-stick
pytest
```

Simulation needs a separate Isaac Sim 6.1 environment: Linux, an NVIDIA RTX GPU (tested on an RTX A4000, 16 GB) and
Python 3.12. The Go2 policy weights are downloaded by Isaac Sim on first use.

```bash
conda create -n isaac-go2 python=3.12 -y
conda activate isaac-go2
pip install "isaacsim[all,extscache]==6.1.0" --extra-index-url https://pypi.nvidia.com
pip install numpy scipy pandas matplotlib imageio imageio-ffmpeg
```

Then, from the repo root in that environment:

```bash
export PYTHONPATH=src
export OMNI_KIT_ACCEPT_EULA=YES                 # accept the Isaac Sim EULA non-interactively
python scripts/m1_check.py --video results/m1   # locomotion tracking table + videos
python scripts/m2_check.py                      # stick link: swing and follow tests, videos + wrench CSVs
python scripts/m3_check.py --no-video           # walking follow with a yielding simulated human
python scripts/run_all.py --out results/m6 --seeds 5 --seed-start 5 \
    --scenarios walk_turn_L walk_turn_R inplace_turn_L \
    --links rigid flexible admittance --human-k 100 300 1000   # experiment grid -> runs.csv + per-run npz logs
python scripts/run_all.py --out results/m6b --seeds 5 --seed-start 5 --scenarios sudden_stop s_curve \
    --human-k 100 300 1000
python scripts/summarize.py results/m6/runs.csv --md results/m6/summary.md   # mean ± 95% CI table (go2-stick env)
python scripts/plots.py                          # figures -> results/m7 (go2-stick env)
python scripts/make_video.py                     # comparison video -> results/m7/comparison.mp4 (Isaac Sim env)
```

A run takes about 15 s; the full M6 grid (135 runs) takes about 40 minutes. `run_all.py` skips runs already in
`runs.csv`, so an interrupted grid can be resumed. Link specs such as `flexible:k0.5:c2`, `admittance:g2:f10` and
`impedance:ks25:kw5` are documented in `src/go2_stick/control/links.py`.

## Layout

```
src/go2_stick/
  isaac/        headless Isaac Sim session: Go2 policy, velocity command, telemetry, video
  link/         compliant stick model and handle wrench
  human/        simulated hand: second-order follower with reaction stiffness and seeded tremor
  control/      admittance / impedance controller with clamps, turn-speed floor, force-limit stop; link specs
  scenarios.py  walking and in-place turns, sudden stop, S-curve, the human's intended hand path, late-reaction offset
  metrics.py    force, jerk, lag, energy, path and heading error, turn time and fraction, stop distance, 95% CI
  logger.py     per-step run logger (npz)
scripts/        milestone checks (m1-m3), experiment runner (run_all.py), summary table (summarize.py),
                figures (plots.py), comparison video (make_video.py)
training/       Isaac Lab task and launcher for a Go2 policy with in-place turn coverage (prepared, not trained)
experiments/    archived MuJoCo sim-to-sim attempt (code, videos)
results/        CSVs, plots, videos (generated, not committed)
docs/           NOTES.md (design + findings), TASKS.md (development plan), figures/ and media/ for the README
```

## Results (simulation proxies, see the scope above)

225 runs: five scenarios × three links × three simulated-hand stiffnesses (100, 300, 1000 N/m) × five seeds
(5-9, not used for tuning). Each seed draws how late the person reacts (0-0.5 s); that draw is the same for every link,
so the comparisons are paired. No run fell, and the 40 N force-limit stop never tripped. Tables:
`results/m6/summary.md` (90° turns), `results/m6b/summary.md` (sudden stop, S-curve). Regenerate the figures with
`python scripts/plots.py` and the video with `python scripts/make_video.py`.

![Metrics by scenario and link](docs/figures/metrics.png)

| Human k 300 N/m | Rigid RMS force | Flexible RMS force | Rigid jerk | Flexible jerk | Admittance heading error |
|---|---|---|---|---|---|
| Walking turn L / R | 11.1 / 12.0 N | 6.8 / 8.1 N | 62.6 / 61.1 m/s³ | 21.4 / 21.8 m/s³ | 0.34 / 0.31 rad (flexible 0.05 / 0.11) |
| In-place turn L | 5.0 N | 3.0 N | 63.8 | 35.3 | 0.28 rad (flexible 0.18) |
| Sudden stop | 8.1 N | 5.4 N | 43.2 | 18.1 | 0.00 rad (flexible 0.03) |
| S-curve | 9.6 N | 6.0 N | 70.8 | 26.6 | 0.44 rad (flexible 0.04) |

What the runs show:

- **Flexible beats rigid in every scenario.** RMS handle force is 32-40% lower, peak force 40-57% lower, and hand
  jerk 1.8-2.9x lower. Robot energy and turn time barely change. The study that inspired this demo reported the same
  pattern (workload down, turn speed almost equal), but this is a model, not a replication.
- **The flexible stick helps most when the person holds on firmly.** In walking turns, going from a hand stiffness of
  100 to 1000 N/m raises rigid-stick force from 5.8 to 19.6 N, against 4.0 to 9.3 N for the flexible stick.

  ![Handle force against hand stiffness](docs/figures/stiffness.png)

- **Admittance control does not beat the passive flexible stick.** Its force is clearly lower only in the right walking
  turn (6.6 vs 8.1 N RMS); it overlaps the passive stick elsewhere and is higher in the S-curve (7.7 vs 6.0 N RMS, 16.6 vs 9.2 N peak). Its heading drifts from the
  plan: it ends walking turns 55-60% past 90°, and in the S-curve it is off by 0.44 rad (25°). The yaw channel
  yields to the sideways pull of a person who reacts late and has no term that brings the heading back. Adding a
  restoring stiffness did not fix this, so the yaw channel needs a redesign.

  ![Force and heading traces](docs/figures/traces.png)

- **Sudden stop:** with admittance control the robot gives way to a person who keeps walking. It drifts about 9 cm
  after the stop command, against 6-7 cm for the passive sticks (the intervals overlap). That is the intended surge behaviour, but a real guide must
  not be pushed past an obstacle.
- **The force-limit stop** works in simulation, but a hard stop at a low limit (8 N) made 3 of 6 walking runs fall.
  A real stop needs a ramped slowdown.
- **Lag** is at or below one policy step (0.02 s) in walking turns, so it does not separate the links at this
  resolution.

**Video** ([docs/media/comparison.mp4](docs/media/comparison.mp4), 36 s): the walking left turn with each link in turn, a live trace of
handle force and heading next to the camera view, then all three side by side.

## Status

M0-M7 done, including the optional sudden-stop and S-curve scenarios. A Go2 policy with in-place turn coverage
is prepared in [training/](training/README.md) but not trained yet. Tracked in [docs/TASKS.md](docs/TASKS.md).
