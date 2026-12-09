"""Isolated AER height-weight experiment, registered by the training callback."""

import sys

import gymnasium as gym
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass

from go2_demo.tasks.velocity.config.go2.env_cfg import GO2AERCurriculumEnvCfg, VelocitySceneCfg


@configclass
class NominalSceneCfg(VelocitySceneCfg):
    terrain = None
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))


@configclass
class HeightACfg(GO2AERCurriculumEnvCfg):
    scene: NominalSceneCfg = NominalSceneCfg(num_envs=4096, env_spacing=2.5)
    curriculum = None


@configclass
class HeightBCfg(HeightACfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_height.weight = 0.0


@configclass
class TrackingCCfg(HeightBCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.3


def register():
    for name, cfg in (("Go2-AER-Height-A-v0", "HeightACfg"), ("Go2-AER-Height-B-v0", "HeightBCfg"),
                      ("Go2-AER-Tracking-C-v0", "TrackingCCfg")):
        gym.register(
            id=name,
            entry_point="go2_demo.tasks.velocity.config.go2.aer_env:AERManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"aer_ab_experiment:{cfg}",
                "rsl_rl_cfg_entry_point": "go2_demo.tasks.velocity.config.go2.agents.rsl_rl_ppo_cfg:PPORunnerCfg",
            },
        )
    return sys.argv[1:]
