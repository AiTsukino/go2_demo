# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right sagittal symmetry augmentation for the Unitree Go2 velocity task.

Under reflection across the body sagittal (x-z) plane (y -> -y):
- Linear velocity / projected gravity (true body vectors): (+x, -y, +z)
- Angular velocity (body pseudovector): (-wx, +wy, -wz)
- Velocity commands [vx, vy, wz]: (+vx, -vy, -wz)
- Joint positions / velocities / efforts / actions:
  - Swap left and right leg pairs: FL <-> FR, RL <-> RR
  - Hip joints rotate about +X in go2.usd -> negate sign (-1)
  - Thigh & calf joints rotate about +Y in go2.usd -> preserve sign (+1)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakKeyDictionary

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv

    from isaaclab.envs import ManagerBasedRLEnv


_VECTOR_3D_SIGNS: dict[str, tuple[float, float, float]] = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}

_JOINT_OBS_TERMS = frozenset({"joint_pos", "joint_vel", "joint_effort"})
_ACTION_OBS_TERMS = frozenset({"last_actions"})

_LEG_PREFIX_SWAP: dict[str, str] = {
    "FL_": "FR_",
    "FR_": "FL_",
    "RL_": "RR_",
    "RR_": "RL_",
}


@dataclass(frozen=True)
class _MirrorPlan:
    """Cached index permutations and sign vectors for a given env and device."""

    action_perm: torch.Tensor
    action_signs: torch.Tensor
    group_specs: dict[str, tuple[torch.Tensor, torch.Tensor]]


# Cache compiled signed-permutation plans per unwrapped env and torch.device.
_ENV_PLAN_CACHE: WeakKeyDictionary[Any, dict[torch.device, _MirrorPlan]] = WeakKeyDictionary()


def _build_joint_mirror_spec(joint_names: Sequence[str]) -> tuple[list[int], list[float]]:
    """Build left-right swap permutation and sign flips from Go2 joint names."""
    name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
    perm: list[int] = []
    signs: list[float] = []

    for name in joint_names:
        prefix = name[:3]
        if prefix not in _LEG_PREFIX_SWAP:
            raise ValueError(f"Unexpected Go2 joint name '{name}': expected prefix FL_/FR_/RL_/RR_.")
        partner_name = _LEG_PREFIX_SWAP[prefix] + name[3:]
        if partner_name not in name_to_idx:
            raise ValueError(f"Missing mirrored partner joint '{partner_name}' for '{name}' in {list(joint_names)}.")

        if name.endswith("_hip_joint"):
            # Hip joints rotate about +X in go2.usd, so sagittal y -> -y reflection negates angle/vel/torque.
            sign = -1.0
        elif name.endswith(("_thigh_joint", "_calf_joint")):
            # Thigh and calf joints rotate about +Y in go2.usd, preserving sign under y -> -y reflection.
            sign = 1.0
        else:
            raise ValueError(f"Unexpected Go2 joint suffix in '{name}': expected _hip/_thigh/_calf_joint.")

        perm.append(name_to_idx[partner_name])
        signs.append(sign)

    _assert_signed_involution(perm, signs, context="joint_mirror")
    return perm, signs


def _assert_signed_involution(perm: Sequence[int], signs: Sequence[float], context: str) -> None:
    """Verify M(M(x)) == x for a signed permutation."""
    n = len(perm)
    if len(signs) != n:
        raise ValueError(f"[{context}] Mismatched perm ({n}) and signs ({len(signs)}) lengths.")
    for i in range(n):
        j = perm[i]
        if not (0 <= j < n) or perm[j] != i:
            raise ValueError(f"[{context}] Permutation is not an involution at index {i} -> {j}.")
        if signs[i] * signs[j] != 1.0:
            raise ValueError(f"[{context}] Signs do not square to +1 for pair ({i}, {j}).")


def _resolve_action_joint_names(unwrapped: Any, robot_joint_names: Sequence[str]) -> list[str]:
    """Resolve the joint ordering of the environment's action vector."""
    action_mgr = getattr(unwrapped, "action_manager", None)
    if action_mgr is None:
        return list(robot_joint_names)

    resolved: list[str] = []
    for term_name in action_mgr.active_terms:
        term = action_mgr.get_term(term_name)
        term_joint_names = getattr(term, "_joint_names", None)
        if term_joint_names is None:
            raise ValueError(f"Action term '{term_name}' does not expose '_joint_names' for Go2 symmetry.")
        resolved.extend(term_joint_names)
    return resolved


def _resolve_term_joint_names(term_cfg: Any, robot_joint_names: Sequence[str]) -> list[str]:
    """Resolve joint names for an observation term (respecting asset_cfg.joint_ids if subsetted)."""
    asset_cfg = term_cfg.params.get("asset_cfg") if hasattr(term_cfg, "params") and term_cfg.params else None
    if asset_cfg is not None:
        joint_ids = getattr(asset_cfg, "joint_ids", slice(None))
        if isinstance(joint_ids, slice):
            joint_ids = range(*joint_ids.indices(len(robot_joint_names)))
        return [robot_joint_names[idx] for idx in joint_ids]
    return list(robot_joint_names)


def _build_term_mirror_spec(
    term_name: str,
    term_dim: int,
    term_cfg: Any,
    robot_joint_names: Sequence[str],
    action_joint_names: Sequence[str],
) -> tuple[list[int], list[float]]:
    """Build signed permutation for a single observation term (supporting flattened history)."""
    if term_name in _VECTOR_3D_SIGNS:
        if term_dim % 3 != 0:
            raise ValueError(f"Expected term '{term_name}' dim to be a multiple of 3, got {term_dim}.")
        steps = term_dim // 3
        base_signs = _VECTOR_3D_SIGNS[term_name]
        return list(range(term_dim)), list(base_signs) * steps

    if term_name in _JOINT_OBS_TERMS:
        joint_names = _resolve_term_joint_names(term_cfg, robot_joint_names)
        num_joints = len(joint_names)
        if num_joints == 0 or term_dim % num_joints != 0:
            raise ValueError(
                f"Expected term '{term_name}' dim ({term_dim}) to be a multiple of {num_joints} joints."
            )
        base_perm, base_signs = _build_joint_mirror_spec(joint_names)
        steps = term_dim // num_joints
        perm: list[int] = []
        signs: list[float] = []
        for step in range(steps):
            offset = step * num_joints
            perm.extend(offset + idx for idx in base_perm)
            signs.extend(base_signs)
        return perm, signs

    if term_name in _ACTION_OBS_TERMS:
        num_actions = len(action_joint_names)
        if num_actions == 0 or term_dim % num_actions != 0:
            raise ValueError(
                f"Expected term '{term_name}' dim ({term_dim}) to be a multiple of {num_actions} actions."
            )
        base_perm, base_signs = _build_joint_mirror_spec(action_joint_names)
        steps = term_dim // num_actions
        perm = []
        signs = []
        for step in range(steps):
            offset = step * num_actions
            perm.extend(offset + idx for idx in base_perm)
            signs.extend(base_signs)
        return perm, signs

    raise ValueError(
        f"Unsupported observation term '{term_name}' (dim={term_dim}) in Go2 left-right symmetry augmentation. "
        "Add its exact sagittal mirror rule in symmetry.py before enabling symmetry_cfg."
    )


def _build_group_mirror_spec(
    obs_mgr: Any,
    group_name: str,
    robot_joint_names: Sequence[str],
    action_joint_names: Sequence[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build signed permutation tensors for an entire concatenated observation group."""
    if not obs_mgr.group_obs_concatenate[group_name]:
        raise ValueError(f"Observation group '{group_name}' must have concatenate_terms=True for symmetry.")

    term_names = obs_mgr.active_terms[group_name]
    term_dims = obs_mgr.group_obs_term_dim[group_name]
    term_cfgs = obs_mgr._group_obs_term_cfgs[group_name]
    time_major = getattr(obs_mgr, "_group_obs_time_major", {}).get(group_name, False)

    if time_major:
        history_length = term_cfgs[0].history_length
        single_perm: list[int] = []
        single_signs: list[float] = []
        offset = 0
        for term_name, term_shape, term_cfg in zip(term_names, term_dims, term_cfgs, strict=True):
            if len(term_shape) != 1 or term_shape[0] % history_length != 0:
                raise ValueError(
                    f"Unsupported time-major term shape {term_shape} for '{group_name}/{term_name}'."
                )
            single_dim = term_shape[0] // history_length
            t_perm, t_signs = _build_term_mirror_spec(
                term_name, single_dim, term_cfg, robot_joint_names, action_joint_names
            )
            single_perm.extend(offset + idx for idx in t_perm)
            single_signs.extend(t_signs)
            offset += single_dim

        perm: list[int] = []
        signs: list[float] = []
        for step in range(history_length):
            step_offset = step * offset
            perm.extend(step_offset + idx for idx in single_perm)
            signs.extend(single_signs)
    else:
        perm = []
        signs = []
        offset = 0
        for term_name, term_shape, term_cfg in zip(term_names, term_dims, term_cfgs, strict=True):
            if len(term_shape) != 1:
                raise ValueError(
                    f"Expected 1D flattened term shape for '{group_name}/{term_name}', got {term_shape}."
                )
            term_dim = term_shape[0]
            t_perm, t_signs = _build_term_mirror_spec(
                term_name, term_dim, term_cfg, robot_joint_names, action_joint_names
            )
            perm.extend(offset + idx for idx in t_perm)
            signs.extend(t_signs)
            offset += term_dim

    _assert_signed_involution(perm, signs, context=f"obs_group:{group_name}")
    return (
        torch.tensor(perm, dtype=torch.long, device=device),
        torch.tensor(signs, dtype=torch.float32, device=device),
    )


def _get_mirror_plan(env: VecEnv | Any, device: torch.device) -> _MirrorPlan:
    """Get or build the cached mirror plan for an environment on the target device."""
    unwrapped = cast("ManagerBasedRLEnv", getattr(env, "unwrapped", env))
    device_cache: dict[torch.device, _MirrorPlan] | None = None
    try:
        device_cache = _ENV_PLAN_CACHE.setdefault(unwrapped, {})
    except TypeError:
        # Lightweight mock/test envs (e.g. SimpleNamespace) may not support weak references.
        device_cache = None

    if device_cache is not None:
        plan = device_cache.get(device)
        if plan is not None:
            return plan

    robot_joint_names = list(unwrapped.scene["robot"].joint_names)
    action_joint_names = _resolve_action_joint_names(unwrapped, robot_joint_names)

    action_perm_list, action_signs_list = _build_joint_mirror_spec(action_joint_names)
    action_perm = torch.tensor(action_perm_list, dtype=torch.long, device=device)
    action_signs = torch.tensor(action_signs_list, dtype=torch.float32, device=device)

    obs_mgr = unwrapped.observation_manager
    group_specs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for group_name in obs_mgr.active_terms:
        group_specs[group_name] = _build_group_mirror_spec(
            obs_mgr=obs_mgr,
            group_name=group_name,
            robot_joint_names=robot_joint_names,
            action_joint_names=action_joint_names,
            device=device,
        )

    plan = _MirrorPlan(
        action_perm=action_perm,
        action_signs=action_signs,
        group_specs=group_specs,
    )
    if device_cache is not None:
        device_cache[device] = plan
    return plan


def _apply_signed_perm(tensor: torch.Tensor, perm: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply a cached signed permutation along the last dimension."""
    if tensor.shape[-1] != perm.shape[0]:
        raise ValueError(
            f"Tensor last dimension ({tensor.shape[-1]}) does not match symmetry spec length ({perm.shape[0]})."
        )
    scale = signs if signs.dtype == tensor.dtype else signs.to(dtype=tensor.dtype)
    return tensor.index_select(-1, perm) * scale


def augment_go2(
    env: VecEnv | Any,
    obs: TensorDict | None,
    actions: torch.Tensor | None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Augment Go2 observations and actions by appending left-right mirrored samples.

    Matches the ``rsl_rl.extensions.symmetry.Symmetry`` callback contract:
    returns ``(obs_aug, actions_aug)`` where batch dimension 0 is doubled
    (``[original; mirrored]``) for whichever inputs are not ``None``.
    """
    if obs is None and actions is None:
        return None, None

    if actions is not None:
        target_device = actions.device
    else:
        assert obs is not None
        target_device = obs.device
        if target_device is None:
            first_group = next(iter(obs.values()))
            if not isinstance(first_group, torch.Tensor):
                raise TypeError("Go2 symmetry expects tensor-valued observation groups.")
            target_device = first_group.device

    plan = _get_mirror_plan(env, target_device)

    obs_aug: TensorDict | None = None
    if obs is not None:
        aug_dict: dict[str, torch.Tensor] = {}
        for group_name, group_tensor in obs.items():
            if not isinstance(group_tensor, torch.Tensor):
                raise TypeError(f"Observation group '{group_name}' must be a tensor for Go2 symmetry.")
            if group_name not in plan.group_specs:
                raise KeyError(
                    f"Observation group '{group_name}' not found in Go2 symmetry plan "
                    f"(available: {list(plan.group_specs.keys())})."
                )
            perm, signs = plan.group_specs[group_name]
            mirrored_group = _apply_signed_perm(group_tensor, perm, signs)
            aug_dict[group_name] = torch.cat([group_tensor, mirrored_group], dim=0)

        aug_batch_size = list(obs.batch_size)
        aug_batch_size[0] *= 2
        obs_aug = TensorDict(aug_dict, batch_size=aug_batch_size, device=obs.device)

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        mirrored_actions = _apply_signed_perm(actions, plan.action_perm, plan.action_signs)
        actions_aug = torch.cat([actions, mirrored_actions], dim=0)

    return obs_aug, actions_aug
