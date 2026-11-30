"""Isaac Lab task: Go2 flat-terrain velocity tracking with in-place turn coverage.

The stock `Isaac-Velocity-Flat-Unitree-Go2-v0` task mostly drives yaw through a heading controller whose rate decays to
zero, so slow sustained turns at zero forward speed are rare in training. The bundled Isaac Sim policy (trained on a
task like it) freezes on them (docs/NOTES.md). This task keeps the stock observation (48 values), action (12 joint
targets, scale 0.25), rewards and physics, and changes only the command distribution:

  - yaw is a direct rate command in every env (no heading controller), uniform in [-1, 1] rad/s;
  - a fraction `rel_turn_in_place_envs` of resamples is a pure in-place turn: vx = vy = 0, |wz| in [0.3, 1.0], either sign;
  - a fraction `rel_slow_walk_turn_envs` is a slow walking turn: vx in [0, 0.3], vy = 0, |wz| in [0.3, 1.0];
  - 10% of envs stand still, as before.

Because the interface matches the bundled policy, an exported checkpoint drops into `Go2Session(policy_dir=...)`.
Registers `Go2Stick-Velocity-Flat-TurnInPlace-v0`.
"""

from __future__ import annotations

import gymnasium as gym
import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2 import agents
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    cfg: "TurnInPlaceVelocityCommandCfg"

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        if ids.numel() == 0:
            return
        u = torch.rand(ids.numel(), device=self.device)
        rate = torch.empty(ids.numel(), device=self.device).uniform_(*self.cfg.turn_rate_range)
        sign = torch.where(torch.rand(ids.numel(), device=self.device) < 0.5, -1.0, 1.0)
        inplace = u < self.cfg.rel_turn_in_place_envs
        slow = (u >= self.cfg.rel_turn_in_place_envs) & (u < self.cfg.rel_turn_in_place_envs + self.cfg.rel_slow_walk_turn_envs)
        turn_ids = ids[inplace | slow]
        self.vel_command_b[turn_ids, 2] = (sign * rate)[inplace | slow]
        self.vel_command_b[turn_ids, 1] = 0.0
        self.vel_command_b[ids[inplace], 0] = 0.0
        vx = torch.empty(ids.numel(), device=self.device).uniform_(*self.cfg.slow_walk_vx_range)
        self.vel_command_b[ids[slow], 0] = vx[slow]
        self.is_standing_env[turn_ids] = False


@configclass
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = TurnInPlaceVelocityCommand
    rel_turn_in_place_envs: float = 0.3
    rel_slow_walk_turn_envs: float = 0.15
    turn_rate_range: tuple[float, float] = (0.3, 1.0)
    slow_walk_vx_range: tuple[float, float] = (0.0, 0.3)


@configclass
class Go2TurnInPlaceEnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        old = self.commands.base_velocity
        self.commands.base_velocity = TurnInPlaceVelocityCommandCfg(
            asset_name=old.asset_name,
            resampling_time_range=old.resampling_time_range,
            rel_standing_envs=0.1,
            heading_command=False,
            debug_vis=old.debug_vis,
            ranges=TurnInPlaceVelocityCommandCfg.Ranges(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0)),
        )


@configclass
class Go2TurnInPlaceEnvCfg_PLAY(Go2TurnInPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


for _id, _cfg in (("Go2Stick-Velocity-Flat-TurnInPlace-v0", "Go2TurnInPlaceEnvCfg"),
                  ("Go2Stick-Velocity-Flat-TurnInPlace-Play-v0", "Go2TurnInPlaceEnvCfg_PLAY")):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:{_cfg}",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:UnitreeGo2FlatPPORunnerCfg"},
    )
