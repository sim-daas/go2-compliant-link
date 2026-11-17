# Development tasks

Ordered milestones. Each is done only when its exit check passes.

## M0. Foundation
- [x] Conda env `go2-stick` for analysis and tests
- [x] Project layout, README, notes
- [ ] Initial commit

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
- [ ] Second-order hand follower with reaction-stiffness parameter
- [ ] Exit check: step response matches the configured lag

## M4. Metrics and runner
- [ ] Logger for force, hand kinematics, joint effort and velocity
- [ ] Metric functions with unit tests (jerk, lag, energy, path error)
- [ ] `run_all.py`: conditions x human-resistance settings x seeds, writes CSV

## M5. Link controllers
- [ ] Rigid and passive-flexible conditions (stiffness and damping sweep)
- [ ] Admittance controller with clamps, force-limit stop, and a floor on turning forward speed
- [ ] Exit check: turn results for all three link types, with confidence intervals

## M6. Scenarios
Decision recorded: the primary turn is **turning while walking** (forward speed 0.3 m/s or more), because the bundled
policy freezes at low-speed in-place turns. A left in-place turn at 1.0 rad/s is also run for reference.
- [ ] Walking 90-degree turn, both directions, all conditions
- [ ] Left in-place turn at 1.0 rad/s
- [ ] Optional: sudden stop, S-curve, pre-shaped turn cues
- [ ] Optional: train a Go2 policy with in-place turn coverage in Isaac Lab (removes the restriction)

## M7. Results
- [ ] Plots: force, jerk, lag, energy by condition
- [ ] 20-40 s comparison video with the force trace overlaid
- [ ] README results section with the scope statement kept intact

## Stretch
- [ ] ROS 2 wrapper publishing handle wrench and `cmd_vel`
- [ ] Optional Cyberwave adapter (check challenge rules first)
