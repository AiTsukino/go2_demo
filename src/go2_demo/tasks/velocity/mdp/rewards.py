# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)

def energy_new_actual(env, asset_cfg : SceneEntityCfg, 
                      sigma_lin = 1000.0, sigma_ang = 500.0, clip_lin = 0.2, clip_ang = 0.2):
    """Penalize energy consumption based on the actual joint torques and velocities."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch
    joint_torques = asset.actuators.applied_effort.torch
    energy = torch.sum(torch.abs(joint_torques * joint_vel), dim=1)
    vx = asset.data.root_lin_vel_b.torch[:, 0]
    wz = asset.data.root_ang_vel_b.torch[:, 2]
    denom = (
        sigma_lin * vx.abs().clamp_min(clip_lin)
        + sigma_ang * wz.abs().clamp_min(clip_ang)
    )
    return torch.exp(-energy / denom)

# 辅助项奖励：脚底打滑（接收参数：环境实例，传感器的配置，机器人实体配置）
def feet_slip(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    sensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene[asset_cfg.name]

    forces = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    contacts = forces.norm(dim=-1).amax(dim=1) > 1.0
    feet_vel_xy = robot.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return (contacts * feet_vel_xy.square().sum(dim=-1)).sum(dim=-1)
    # contact_sensor = env.scene.sensors[sensor_cfg.name]
    # asset = env.scene[asset_cfg.name]

    # forces = contact_sensor.data.net_normal_forces_w_history.torch
    # foot_forces = forces[:, :, sensor_cfg.body_ids, :]
    # contacts = foot_forces.norm(dim=-1).amax(dim=1) > 1.0

    # feet_vel_xy = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    # return torch.sum(contacts * feet_vel_xy.square().sum(dim=-1), dim=1)