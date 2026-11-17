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

Simulation needs an Isaac Sim 6.1 environment (pip install, NVIDIA GPU):

```bash
export PYTHONPATH=src
python scripts/m1_check.py --video results/m1   # locomotion tracking table + videos
python scripts/m2_check.py                      # stick link: swing and follow tests, videos + wrench CSVs
```

## Layout

```
src/go2_stick/
  isaac/        headless Isaac Sim session: Go2 policy, velocity command, telemetry, video
  link/         compliant stick model and handle wrench
  human/        simulated hand follower
  control/      rigid / passive / admittance link controllers, safety limits
scripts/        experiment runners
experiments/    archived MuJoCo sim-to-sim attempt (code, videos)
results/        CSVs, plots, videos (generated, not committed)
docs/           NOTES.md (design + findings), TASKS.md (development plan)
```

## Status

Tracked in [docs/TASKS.md](docs/TASKS.md).
