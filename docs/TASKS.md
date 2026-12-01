# Development tasks

Ordered milestones. Each is done only when its exit check passes.

## M0. Foundation
- [x] Conda env `go2-stick` for analysis and tests
- [x] Project layout, README, notes
- [x] Initial commit

## M1. Legged locomotion backend (Isaac Sim)
- [x] Reference: policy runs in MuJoCo (archived, see NOTES.md); simulator switched to Isaac Sim
- [x] `Go2Session`: headless app, Go2 policy, body-velocity command, telemetry, optional video
- [x] `scripts/m1_check.py`: tracking table and per-case videos
- [x] Exit check: stand, forward, lateral, arc, turn and left in-place yaw track without falling
- [x] Locomotion limits documented (dead zone for low-speed turning, NOTES.md)
- [x] Unit tests for the pure helpers (rotation math)

## M2. Link and sensing
- [x] Lumped spring-damper link (harness to handle) with flexible and rigid settings, unit tested
- [x] Link force applied to the Go2 base in Isaac; hand and stick drawn in the videos
- [x] Handle wrench logged to CSV
- [x] Explicit-coupling stability guard (rigid damping reduced after chatter)
- [x] Exit check: swing slope matches the set stiffness, symmetric force, stick visible in video (`scripts/m2_check.py`)

## M3. Simulated human
- [x] Second-order hand follower with reaction-stiffness parameter
- [x] Exit check: step response matches the configured lag

## M4. Metrics and runner
Exit check: `pytest` passes (31 tests at the time; 50 now) and `scripts/run_all.py` writes a CSV (smoke run in `results/m4_smoke`). Sim check of the yielding human: `scripts/m3_check.py`.
- [x] Logger for force, hand kinematics, joint effort and velocity
- [x] Metric functions with unit tests (jerk, lag, energy, path error)
- [x] `run_all.py`: conditions x human-resistance settings x seeds, writes CSV

## M5. Link controllers
Exit check met: 70 runs (`results/m5/`, table in `results/m5/summary.md`), no falls, no force-limit trips. Admittance gains are untuned first guesses.
- [x] Rigid and passive-flexible conditions (stiffness and damping sweep)
- [x] Admittance controller with clamps, force-limit stop, and a floor on turning forward speed
- [x] Exit check: turn results for all three link types, with confidence intervals

## M6. Scenarios
Required items done: 135 final runs in `results/m6/` (fresh seeds 5-9, summary in `results/m6/summary.md`); tuning runs in `results/m6_tune*`. Optional sudden stop and S-curve: 90 runs in `results/m6b/`. Open design issue: admittance over-turns the heading, see NOTES.md.
Decision recorded: the primary turn is **turning while walking** (forward speed 0.3 m/s or more), because the bundled
policy freezes at low-speed in-place turns. A left in-place turn at 1.0 rad/s is also run for reference.
- [x] Walking 90-degree turn, both directions, all conditions
- [x] Left in-place turn at 1.0 rad/s
- [x] Optional: sudden stop and S-curve, all links, 3 hand stiffnesses, 5 seeds (heading error and stop distance metrics added)
- [ ] Optional: pre-shaped turn cues
- [ ] Optional: train a Go2 policy with in-place turn coverage in Isaac Lab (removes the restriction)
  - [x] Task, launcher, deployment hook (`training/`, `Go2Session(policy_run=...)`, `--policy-run`)
  - [ ] Train (waiting for a free GPU), export, pass `m1_check.py --turns`, rerun in-place turns both directions

## M7. Results
- [x] Plots: force, jerk, lag, energy by condition (`scripts/plots.py`, plus peak force, heading error, stiffness sweep, traces)
- [x] 20-40 s comparison video with the force trace overlaid (`scripts/make_video.py`)
- [x] README results section with the scope statement kept intact

## Stretch
- [ ] ROS 2 wrapper publishing handle wrench and `cmd_vel` (dropped for now)
- [ ] Optional Cyberwave adapter (check challenge rules first)
