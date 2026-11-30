# In-place turn policy (prepared, not yet trained)

The Go2 policy bundled with Isaac Sim freezes on slow in-place turns and on right in-place turns (dead zone, see
`docs/NOTES.md`). This folder retrains the same policy interface with in-place turns in the command distribution, so
the stick experiments can use true in-place turns in both directions.

`go2_turn_task.py` registers `Go2Stick-Velocity-Flat-TurnInPlace-v0`. It is the stock Isaac Lab
`Isaac-Velocity-Flat-Unitree-Go2-v0` task (same 48-value observation, 12 joint targets at scale 0.25, rewards and
physics), with a different command sampler:

| Share of resamples | Command |
|---|---|
| 30% | in-place turn: vx = vy = 0, \|wz\| in [0.3, 1.0] rad/s, either direction |
| 15% | slow walking turn: vx in [0, 0.3] m/s, \|wz\| in [0.3, 1.0] |
| rest | stock uniform ranges, yaw as a direct rate (no heading controller); about 10% of these stand still |

Because the interface is unchanged, the exported checkpoint loads into `Go2Session(policy_run=...)` in place of the
bundled one.

## Run (env `env_isaaclab`, from the repo root)

```bash
# train: about 1500 iterations; the PPO settings are Isaac Lab's Go2 flat-terrain defaults
python training/run_isaaclab.py train --task Go2Stick-Velocity-Flat-TurnInPlace-v0 --headless \
    --num_envs 2048 --max_iterations 1500 --export_io_descriptors --run_name turn
# export policy.pt next to the checkpoint (writes <run>/exported/)
python training/run_isaaclab.py play --task Go2Stick-Velocity-Flat-TurnInPlace-Play-v0 --headless --num_envs 16 \
    --load_run <run folder name>
```

The run folder is under `logs/rsl_rl/unitree_go2_flat/<date>_turn/`. Then, in the Isaac Sim env:

```bash
python scripts/m1_check.py --turns --policy-run logs/rsl_rl/unitree_go2_flat/<run>   # dead-zone cases
python scripts/run_all.py --policy-run logs/rsl_rl/unitree_go2_flat/<run> --out results/m8 \
    --scenarios inplace_turn_L inplace_turn_R walk_turn_L walk_turn_R --seeds 5 --seed-start 5 --human-k 100 300 1000
```

Exit check: `m1_check.py --turns` tracks the in-place cases at 0.5 and 0.8 rad/s in both directions without freezing,
and the forward, lateral and arc cases still track.

Not run yet: the GPU was busy with another training job. 4096 environments need about 6-8 GB of GPU memory, so use 2048
or fewer while another job is running.
