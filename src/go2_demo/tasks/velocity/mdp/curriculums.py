import torch

from isaaclab.managers import ManagerTermBase


class LinVelCommandLevels(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._last_check_step = 0
        self._reward_sum = torch.zeros((), device=env.device)
        self._ang_reward_sum = torch.zeros((), device=env.device)
        self._episode_count = 0
        self._score = 0.0
        self._ang_score = 0.0

    def __call__(
        self,
        env,
        env_ids,
        reward_name,
        limit_x,
        limit_y,
        increment,
        threshold,
        ang_reward_name=None,
        ang_threshold=0.7,
    ):
        manager = env.reward_manager
        ranges = env.command_manager.get_term("base_velocity").cfg.ranges
        step = env.common_step_counter

        if step > 0:
            finished = manager._episode_sums[reward_name][env_ids]
            self._reward_sum.add_(finished.sum())
            if ang_reward_name is not None:
                self._ang_reward_sum.add_(manager._episode_sums[ang_reward_name][env_ids].sum())
            self._episode_count += finished.numel()

        if step - self._last_check_step >= env.max_episode_length and self._episode_count > 0:
            weight = manager.get_term_cfg(reward_name).weight
            full_score = self._episode_count * env.max_episode_length_s * weight
            self._score = self._reward_sum.item() / full_score

            ang_ok = True
            if ang_reward_name is not None:
                ang_weight = manager.get_term_cfg(ang_reward_name).weight
                ang_full = self._episode_count * env.max_episode_length_s * ang_weight
                self._ang_score = self._ang_reward_sum.item() / ang_full
                ang_ok = self._ang_score > ang_threshold

            if self._score > threshold and ang_ok:
                low, high = ranges.lin_vel_x
                ranges.lin_vel_x = (max(limit_x[0], low - increment), min(limit_x[1], high + increment))

                low, high = ranges.lin_vel_y
                ranges.lin_vel_y = (max(limit_y[0], low - increment), min(limit_y[1], high + increment))

            self._last_check_step = step
            self._reward_sum.zero_()
            self._ang_reward_sum.zero_()
            self._episode_count = 0

        out = {
            "tracking_score": self._score,
            "lin_vel_x_min": ranges.lin_vel_x[0],
            "lin_vel_x_max": ranges.lin_vel_x[1],
            "lin_vel_y_max": ranges.lin_vel_y[1],
        }
        if ang_reward_name is not None:
            out["ang_tracking_score"] = self._ang_score
        return out
        
        

# # curriculums.py
# from __future__ import annotations

# from collections.abc import Sequence
# from typing import TYPE_CHECKING

# import torch

# if TYPE_CHECKING:
#     from isaaclab.envs import ManagerBasedRLEnv
 
 
# def lin_vel_cmd_levels(
#     env: ManagerBasedRLEnv,
#     env_ids: Sequence[int],
#     reward_term_name: str = "track_lin_vel_xy",
# ) -> torch.Tensor:
#     command_term = env.command_manager.get_term("base_velocity")
#     ranges = command_term.cfg.ranges
#     limit_ranges = command_term.cfg.limit_ranges
 
#     reward_term = env.reward_manager.get_term_cfg(reward_term_name)
#     reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s
 
#     if env.common_step_counter % env.max_episode_length == 0:
#         if reward > reward_term.weight * 0.8:
#             delta_command = torch.tensor([-0.1, 0.1], device=env.device)
#             ranges.lin_vel_x = torch.clamp(
#                 torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
#                 limit_ranges.lin_vel_x[0],
#                 limit_ranges.lin_vel_x[1],
#             ).tolist()
#             ranges.lin_vel_y = torch.clamp(
#                 torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
#                 limit_ranges.lin_vel_y[0],
#                 limit_ranges.lin_vel_y[1],
#             ).tolist()
 
#     return torch.tensor(ranges.lin_vel_x[1], device=env.device)