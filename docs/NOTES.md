# Notes

## Background (context only; this demo does not replicate it)

This is a learning demo. The study below motivated the topic, and the demo borrows its framing (rigid versus flexible
link) but none of its parameters or results.

Hudhud Mughrabi, Schulz, Faulkner, Seifi, Kuchenbecker (MPI-IS Haptic Intelligence),
"Enhancing quadruped guidance through a flexible physical link". 3-page poster, ICRA 2026 workshop
*Bridging the Gap between Robot Learning and HRI*. OpenReview forum id `ZzaTSMaEoN`.

**Verified (abstract only; the full text is private):**
- Compared a custom **flexible stick** with a **rigid stick** for guiding a blindfolded person with a knee-height quadruped.
- Task: **in-place turns**. Participants: **8 blindfolded adults** (preliminary results).
- Flexible stick lowered the human's task workload and the robot's energy use. Turn speed was almost identical.

**Not verified (do not cite as fact):** the robot model, stick material and dimensions, sensors, the robot controller,
the workload instrument, how energy was measured, turn angle, and any numbers (including any energy-reduction percentage).

## Design decisions

| Decision | Choice | Reason |
|---|---|---|
| Simulator | Isaac Sim 6.1 (PhysX), headless | Ships a working Go2 velocity policy. A MuJoCo port of that policy fell during forward walking (see Archived experiment) |
| Robot and controller | Go2 flat-terrain policy bundled with Isaac Sim, driven by a body-velocity command `(vx, vy, wz)` | Legged from the start, so robot energy is measurable |
| Link model | Lumped 6-DoF spring-damper between the harness and the handle (decided in M2) | Compact and gives the handle wrench directly |
| Human | Second-order follower with tunable reaction stiffness | Simple, parametric, honest about being a model |
| Verification | Every locomotion run can record a headless video | Visual check next to the numbers |
| Environments | `go2-stick` conda env for analysis and tests; an Isaac Sim 6.1 env for simulation | Isaac Sim is large, so the analysis code stays installable without it |

## Go2 policy (from its IO descriptor and env config)

| Item | Value |
|---|---|
| Observation | 48 values: base lin vel, base ang vel, projected gravity, command, joint pos (rel. default), joint vel, last action |
| Action | 12 joint-position targets: `q* = default + 0.25 · a` |
| Actuation | PD, Kp 25, Kd 0.5, DC-motor limit 23.5 N·m, 30 rad/s |
| Rates | physics 0.005 s, policy every 4 ticks (50 Hz) |
| Trained command range | vx, vy, wz each in [-1, 1] |

## Isaac Sim time base (pitfall)

`World.step()` advances one physics tick (0.005 s) with `render=False` but one full render period (0.02 s, four
ticks) with `render=True`. `Go2Session.step()` hides this: one call is always one policy period of 0.02 s.

## Locomotion findings (Isaac Sim, 8 s runs after a 2 s settle)

| Command (vx, vy, wz) | Measured | Result |
|---|---|---|
| stand | 0 | stable |
| forward (0.5, 0, 0) | 0.52 m/s | tracks |
| lateral (0, 0.3, 0) | 0.31 m/s | tracks |
| arc (0.4, 0, 0.4) | (0.40, 0.37) | tracks |
| turn (0.2, 0, 0.8) | (0.18, 0.65) | tracks, about 20% yaw shortfall |
| in-place left (0, 0, 1.0) | 0.95 rad/s | tracks |
| in-place right (0, 0, -1.0) | about 0 | **freezes** |

The policy has a dead zone for turning at low forward speed: it tracks for a while, then settles into a frozen stand
and stops responding (rates drop to exactly zero; the robot does not fall).
- In-place left at 0.5 and 0.8 rad/s freezes within 1-4 s. At 1.0 rad/s it holds.
- Right turns hold only with forward speed of about 0.2-0.3 m/s or more (`(0.3, 0, -0.8)` tracks at -0.81).
- `(0.1, 0, -0.8)` and `(-0.2, 0, -0.8)` freeze.

**Consequence for scenarios:** turns are run as turning-while-walking at 0.3 m/s or more, which also matches guided
walking. A true in-place turn is only available as a left turn at 1.0 rad/s. Decision recorded in TASKS.md (M6).

## Link model (`link/stick.py`)

- The stick is a 3-axis spring-damper. Its rest handle point is fixed in the robot's base frame: the harness is on the
  back (0, 0, 0.08 m) and the handle rests 0.5 m behind and 0.3 m above it (0.58 m long).
- A hand displaced from the rest point is pulled back by `-(K δ + C δ̇)` along the base axes. The robot receives the
  equal and opposite force, applied at the rest point on the base link every physics tick, so it also feels the
  lever-arm moment. The handle and mount wrenches are logged.
- Flexible defaults: k = (300, 150, 300) N/m, c = (8, 6, 8) N s/m. Rigid: k = 5000 N/m, c = 15 N s/m.
- **Explicit-coupling stability:** the force acts through a long lever on a light trunk (inertia about 0.1 kg m^2) at a
  5 ms step. Rigid damping of 60 N s/m made the robot chatter at 16 rad/s rms with 400 N damper forces, so rigid uses
  15. `StickParams.explicit_stable()` encodes the bound `c L² dt / I < 1` and `k L² dt² / I < 1` and is unit tested.
- Limitation: translation only. The stick does not transmit torque about the handle, and it has no mass of its own.

## M2 findings (standing swing and walking follow, hand position prescribed)

| Test | Flexible | Rigid |
|---|---|---|
| Swing, fitted force-vs-displacement slope | -156 N/m (set 150) | -5001 N/m (set 5000) |
| Swing, force symmetry (peak +/-) | 1.06 | not meaningful at 5 mm |
| Follow at 0.4 m/s: rms / peak handle force | 9.2 / 15.1 N | 17.4 / 43.6 N |

Early, and not a comparison of human experience: the hand is a perfect position source, so it is infinitely stiff.
M3 replaces it with a follower model that can yield.

## Admittance law

`M·dv + D·v + K·x = F_ext − F_ref` (x integrates v), then `v_cmd = v_path + v`. Implemented in
`control/admittance.py` with two channels: surge (stick force along the robot's forward axis, adds to vx) and yaw
(stick moment about the vertical axis, adds to wz). `admittance` uses K = 0; `impedance` uses K = 50 N/m and
10 N m/rad so offsets relax back to the planned path.
Safety: clamp the admittance velocities and the final command; keep forward speed at 0.25 m/s or more while turning
along a forward-moving path (policy dead zone); latched stop at a handle-force limit (40 N), released below half of it.
Known issue (M6): the yaw channel over-turns the heading when the human takes the corner late. See M6 results.

## Metrics (proxies)

| Quantity | Definition |
|---|---|
| Handle force | Peak and RMS of the handle wrench |
| Hand jerk | RMS of the third derivative of hand position |
| Lag | Delay between robot heading change and hand heading change |
| Robot energy | `Σ max(0, τ·q̇)·dt` over the 12 leg joints (efforts read from the articulation) |
| Guidance quality | Hand path error, turn completion time, RMS heading error from the robot's planned heading, stop distance (robot travel after the stop command) |
| Safety | Max handle force, force-limit trips |

Report means with 95% confidence intervals across seeds.

## Assumptions log

Every parameter that is a guess rather than a measurement goes here.

| Parameter | Value | Source |
|---|---|---|
| Settle time before each run | 2 s at zero command | Policy reaches its stand pose in about 1 s |
| Tracking camera | 2 m behind-left, 1 m up, 640x480 | Verification videos only |
| Stick parameters | flexible k=(300,150,300) N/m, c=(8,6,8); rigid k=5000, c=15 | M2, guesses |
| Human hand | 2 kg, zeta 0.7, reaction stiffness 100-2000 N/m (sweep) | M3, guesses |
| Hand tremor | white force, 0.5 N std per physics tick, seeded | M4. Larger values (4 N) make jerk noise-dominated |
| Walking-turn scenario | 0.4 m/s, 0.5 rad/s, 90 degrees, 1.5 s lead-in, 2 s tail; open-loop command | M4. `turn_time` is measured from scenario start, so it includes the lead-in |
| Human turn lateness | uniform 0-0.5 s per seed, same draw for every link (paired) | M5. Gives the seeds a real source of variation |
| Admittance gains | surge M 10 kg, D 50 N s/m; yaw M 1, D 10 (gain x2 from the M5 first guess, picked on seeds 0-2); clamps 0.3 m/s and 0.5 rad/s; stop at 40 N; turn speed floor 0.25 m/s | M5, untuned first guesses |
| Intended hand path | stick rest point carried along the nominal unicycle trajectory | M4 |
| Lag | cross-correlation of robot yaw and the hand-to-robot bearing | M4. Resolution is one policy step (0.02 s) |

## Decision log

- **Cyberwave SDK** (`cyberwave` 0.7.5): its locomotion calls publish velocity commands over MQTT to the Cyberwave
  platform. No gait controller or policy ships in the package; a `unitree/go2` twin runs on their service (API key
  required) and cannot carry our stick. Kept as a possible optional adapter, pending the challenge rules.
- **Isaac Lab Go2 tasks** (`Isaac-Velocity-{Flat,Rough}-Unitree-Go2-v0`) exist locally, but no trained checkpoint does.
  Unitree's `unitree_rl_gym` and `unitree_rl_lab` ship no Go2 weights.
- **Isaac Sim bundled policy**: `isaacsim.robot.policy.examples` provides `get_go2_spec()` (PhysX and Newton variants).
  Weights are fetched by Isaac Sim itself from the NVIDIA assets store.
- **Simulator choice**: Isaac Sim, after the MuJoCo port below failed to walk forward.

## Archived experiment: MuJoCo sim-to-sim

Code and videos are in `experiments/mujoco_sim2sim/`. The policy ran in MuJoCo (Menagerie Go2) with joint-order
remap, PD torque loop and Isaac's motor limits. Results: stand and lateral walking worked, in-place yaw tracked poorly,
and forward and arc walking fell within about 1-3 s (nose dive, front legs folding), while the same commands are
stable for 8 s in Isaac.

Ruled out: joint order and signs, mass and CoM (base, hip, thigh match Isaac's USD; calf 0.19 kg heavier in total),
rigid-body contacts (only the feet touch the floor), foot solimp, timestep, contact cone, torque limits. Foot friction
and `condim` change survival time (1 s to 8 s) without good tracking. Not resolved; the policy appears to rely on
PhysX contact behaviour.

## M5 results (walking 90-degree turn, human stiffness 300 N/m, 5 seeds, mean ± 95% CI)

| Link | Left RMS force N | Left jerk m/s^3 | Left energy J | Right RMS force N |
|---|---|---|---|---|
| rigid | 12.4 ± 1.9 | 62.9 ± 1.4 | 223.0 ± 2.1 | 13.1 ± 1.8 |
| passive flexible | 7.6 ± 1.4 | 20.7 ± 0.5 | 225.3 ± 1.5 | 9.2 ± 1.8 |
| flexible + admittance | 7.4 ± 0.7 | 20.8 ± 0.7 | 220.3 ± 2.3 | 7.5 ± 0.9 |

- Rigid versus flexible is the clear effect: about 40% less RMS force and 3x less hand jerk. Energy and turn time barely change, which echoes the shape of the reported study result (workload down, speed almost equal), though this is a model, not a replication.
- Admittance versus passive flexible is marginal: force differences overlap within the intervals (right turn is closest to separating), energy is about 2% lower on the left turn. Gains are untuned, so do not read this as the controller's limit.
- Stiffness sweep: force rises with stiffness (k x0.5: 5.6 N, x1: 7.6 N, x2: 9.7 N on the left turn). Damping x0.5 or x2 mainly moves jerk (19.7 to 23.4).
- No falls and no force-limit trips in any run, so the stop logic is only covered by unit tests.

## M6 results (human stiffness 300 N/m, seeds 5-9 chosen after tuning, mean ± 95% CI)

| Scenario | Link | RMS force N | Hand jerk m/s^3 | Energy J | Turn achieved (fraction of 90 deg) |
|---|---|---|---|---|---|
| walk turn L | rigid | 11.1 ± 0.8 | 62.6 | 221.6 | 1.22 |
| | passive flexible | 6.8 ± 0.6 | 21.4 | 224.9 | 1.10 |
| | admittance | 7.1 ± 0.3 | 21.5 | 220.3 | **1.61** |
| walk turn R | rigid | 12.0 ± 0.8 | 61.1 | 224.6 | 1.28 |
| | passive flexible | 8.1 ± 0.8 | 21.8 | 226.9 | 1.19 |
| | admittance | 6.6 ± 0.3 | 22.1 | 219.8 | **1.55** |
| in-place L (1.0 rad/s) | rigid | 5.0 ± 0.9 | 63.8 | 45.6 | 0.82 |
| | passive flexible | 3.0 ± 1.2 | 35.3 | 43.3 | 0.82 |
| | admittance | 4.6 ± 1.0 | 33.6 | 39.1 | 0.79 |

- **Rigid vs flexible holds up on fresh seeds and in the in-place turn:** 35-40% less force on walking turns, about 3x less
  jerk on walking turns and about 2x on the in-place turn. At human stiffness 100 / 300 / 1000 N/m the rigid walking-turn
  force is 5.8 / 11.1 / 19.6 N against 4.0 / 6.8 / 9.3 N for the flexible stick, so the benefit grows with a stiffer hand.
- **Admittance over-turns the heading.** It ends the walking turn 55-60% past the commanded 90 degrees (passive: 10-20%).
  Its lower force, lower energy and shorter turn time partly come from that, so they are not a clean win. Cause: a human who
  takes the corner late leaves a lasting sideways offset; the yaw channel yields to the resulting moment and has no
  restoring term. Adding restoring stiffness (`impedance`, yaw K of 5, 10 and 20 N m/rad, seeds 0-2) did not fix it
  (turn fraction 1.3-1.5) and raised force slightly. Needs a redesign, not more gain tuning.
- **In-place turn:** every link completes only 80% of 90 degrees in the time allowed. The policy tracks about 0.95 rad/s after a start-up lag; `turn_time` is blank because the 95% mark is never reached.
- **Force-limit stop is exercised in simulation** (trips = 1 at an 8 N limit), but a hard stop to zero command while the
  human keeps walking made 3 of 6 walking runs fall (peak force 55 N). The default 40 N limit never tripped. A real stop
  needs a ramped deceleration.
- Right in-place turns are not run: the policy freezes on them (see Go2 policy section).

## M6 optional scenarios (human stiffness 300 N/m, seeds 5-9, mean ± 95% CI; full table `results/m6b/summary.md`)

Sudden stop: walk 3 s at 0.4 m/s, one 0.3 s step at half speed, then zero command for 3 s. S-curve: 60° left then
60° right at 0.5 rad/s while walking 0.4 m/s. The person's late reaction (0-0.5 s per seed) delays the stop or both
bends. `delayed()` now handles any lead / manoeuvre... / tail shape.

| Scenario | Link | RMS force N | Peak force N | Hand jerk m/s^3 | Heading error rad | Stop distance m |
|---|---|---|---|---|---|---|
| sudden stop | rigid | 8.1 ± 0.2 | 11.9 ± 1.4 | 43.2 | 0.01 | 0.07 ± 0.03 |
| | passive flexible | 5.4 ± 0.8 | 7.0 ± 1.5 | 18.1 | 0.03 | 0.06 ± 0.02 |
| | admittance | 5.0 ± 0.3 | 6.6 ± 0.4 | 18.1 | 0.00 | 0.09 ± 0.03 |
| S-curve | rigid | 9.6 ± 0.2 | 18.5 ± 3.5 | 70.8 | 0.09 ± 0.03 | |
| | passive flexible | 6.0 ± 0.2 | 9.2 ± 1.5 | 26.6 | 0.04 ± 0.02 | |
| | admittance | 7.7 ± 0.4 | 16.6 ± 2.0 | 26.8 | 0.44 ± 0.04 | |

- Rigid vs flexible holds in both: 33-38% less RMS force, 2.4-2.7x less jerk. No falls, no force-limit trips (peak
  forces stay below 32 N at every hand stiffness).
- Admittance in the S-curve is the clearest failure so far: it keeps yawing into the first bend and then works against
  the reversal, ending 0.44 rad (25°) off the plan with nearly double the passive stick's peak force. At hand stiffness
  1000 N/m its peak force (31.5 N) exceeds the rigid stick's (29.3 N). The same missing heading-restoring behaviour as
  the walking turns.
- Sudden stop: admittance gives way to a person who keeps walking (about 9 cm of drift against 6-7 cm; intervals
  overlap). Small here, but a guide that can be pushed past an obstacle is the wrong default. A stop-aware mode (surge
  channel off or stiff while the plan says stop) is the obvious fix.

## M7 outputs

- `scripts/plots.py` -> `results/m7/{metrics,stiffness,traces}.png`; copies for the README in `docs/figures/`.
  Heading error for the M6 runs (whose CSV predates the column) is recomputed from their logs.
- `scripts/make_video.py` -> `results/m7/comparison.mp4` (copy in `docs/media/`): title card, one clip per link
  (camera view plus a live force and heading trace, earlier links drawn faint), then all three side by side.
  Same seed (5), hand stiffness 300 N/m and late-turn draw for every link.
- Colours: rigid blue `#2a78d6`, flexible orange `#eb6834`, admittance aqua `#1baf7a` (palette checked for colour-vision
  deficiency; aqua is below 3:1 contrast on the light background, so every figure has a legend).

## In-place turn policy (prepared, not trained)

`training/go2_turn_task.py` keeps the stock Isaac Lab Go2 flat task (same observation, action, rewards) and changes
only the command sampler: 30% pure in-place turns (|wz| 0.3-1.0 rad/s, both signs), 15% slow walking turns (vx 0-0.3),
the rest uniform with yaw as a direct rate instead of a heading controller. Command sampling checked on 20 000 draws
(29.7% in place, 15.2% slow turns, half of each direction). An exported checkpoint loads through
`Go2Session(policy_run=...)`, `run_all.py --policy-run` and `m1_check.py --policy-run --turns`; `inplace_turn_R` is
available in `run_all.py` for that policy. Not trained yet because the GPU was busy with another job; steps in
`training/README.md`.
