# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import DelayBuffer, configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action with physics-substep command delay.

    Delays the processed joint position target inside :meth:`apply_actions`, which runs at
    every physics substep (e.g., 200 Hz when ``sim.dt = 0.005`` and ``decimation = 4``), while
    keeping :attr:`raw_actions` unchanged and preserving Isaac Lab's native Newton-actuator
    :class:`~isaaclab.actuators.DCMotorCfg` execution path.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        if isinstance(cfg.min_delay, bool) or isinstance(cfg.max_delay, bool):
            raise ValueError("min_delay and max_delay must be integers, not booleans.")
        if cfg.min_delay < 0 or cfg.max_delay < cfg.min_delay:
            raise ValueError(
                f"Invalid actuator command delay bounds: min_delay={cfg.min_delay}, max_delay={cfg.max_delay}. "
                "Expected 0 <= min_delay <= max_delay."
            )
        self._delay_buffer = (
            DelayBuffer(cfg.max_delay, self.num_envs, device=self.device) if cfg.max_delay > 0 else None
        )
        self._reset_delay_buffer(None)

    @property
    def time_lags(self) -> torch.Tensor | None:
        """Current per-environment command lag in physics substeps."""
        return None if self._delay_buffer is None else self._delay_buffer.time_lags

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._reset_delay_buffer(env_ids)

    def apply_actions(self) -> None:
        target = self.processed_actions
        if self._delay_buffer is not None:
            target = self._delay_buffer.compute(target)
        joint_ids = None if isinstance(self._joint_ids, slice) else self._joint_ids
        self._asset.set_joint_position_target_index(target=target, joint_ids=joint_ids)

    def _reset_delay_buffer(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> None:
        if self._delay_buffer is None:
            return
        batch_ids: list[int] | None
        if isinstance(env_ids, torch.Tensor):
            batch_ids = env_ids.to(dtype=torch.long).tolist()
        elif isinstance(env_ids, slice):
            batch_ids = None if env_ids == slice(None) else list(range(self.num_envs)[env_ids])
        else:
            batch_ids = None if env_ids is None else list(env_ids)

        num_envs = self.num_envs if batch_ids is None else len(batch_ids)
        if num_envs == 0:
            return

        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self.device,
        )
        self._delay_buffer.set_time_lag(time_lags, batch_ids)
        self._delay_buffer.reset(batch_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for a joint position action term with physics-substep command delay."""

    class_type: type[DelayedJointPositionAction] = DelayedJointPositionAction

    min_delay: int = 0
    """Minimum command delay in physics substeps (``sim.dt``). Defaults to 0."""

    max_delay: int = 0
    """Maximum command delay in physics substeps (``sim.dt``). Defaults to 0."""
