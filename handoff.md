# Handoff

State at the end of the M2 session. Design and findings are in `docs/NOTES.md`, milestones in `docs/TASKS.md`.

## Status
- M0, M1, M2 done. **Next: M3** (simulated human: second-order hand follower with reaction stiffness).
- **Nothing is committed.** `git status` shows everything untracked. Commit M0-M2 first when asked.
- `go2_stick_impedance_project.md` is a private working brief, gitignored on purpose. Do not commit it.

## Decisions made
- Learning demo, not a paper replication. Keep the README scope statement.
- Isaac Sim 6.1 is the simulator (the MuJoCo port fell while walking forward; archived in `experiments/mujoco_sim2sim/`).
- Primary turn is turning while walking (forward speed 0.3 m/s or more). The bundled Go2 policy freezes at slow in-place turns.
- Suggested repo name: `go2-compliant-link` (alternatives: `go2-guide-stick`, `compliant-guidance-sim`).

## Running things on this machine
- Analysis and unit tests: conda env `go2-stick` (`PYTHONPATH= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is set in the env so ROS Jazzy's pytest plugin is ignored). Run `pytest` from the repo root. 10 tests pass.
- Simulation: existing Isaac Sim 6.1 env `env_arena` (no new env was created), with `PYTHONPATH=src OMNI_KIT_ACCEPT_EULA=YES`.
  - `python scripts/m1_check.py --video results/m1`
  - `python scripts/m2_check.py`
- Outputs go to `results/` (gitignored). Videos are headless-rendered; a run takes a few minutes.
- The archived MuJoCo experiment needs its fetch scripts first (`experiments/mujoco_sim2sim/fetch_*.sh`) and its own extra packages (`requirements.txt`).

## Pitfalls worth remembering
- Isaac `World.step` is 0.005 s without rendering and 0.02 s with it; `Go2Session.step()` hides this.
- The stick force is applied explicitly through a lever arm. Keep `StickParams.explicit_stable()` true when changing stiffness or damping.
- The policy's low base height (about 0.15-0.25 m) is normal; fall detection uses tilt and ground contact.

## Open items
- Commit M0-M2 and pick the repo name.
- Cyberwave challenge rules were never found; the optional adapter in TASKS depends on them.
- M2 numbers use a prescribed (infinitely stiff) hand, so rigid-versus-flexible comparisons are not meaningful until M3.
