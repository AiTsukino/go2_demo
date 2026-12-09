# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.contrib.dr_legs.mdp.rewards import ActionRate2L2

from ... import mdp

##
# Pre-defined configs
##

from go2_demo.assets.robot.unitree import UNITREE_GO2_CFG as RobotCFG  # isort:skip


##
# Scene definition
##


@configclass
class VelocitySceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    # ground = AssetBaseCfg(
    #     prim_path="/World/ground",
    #     spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    # )
    # 超平坦地形
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    
    # robot
    robot: ArticulationCfg = replace(RobotCFG, prim_path="{ENV_REGEX_NS}/Robot")

    # 平地任务不需要 187 维射线高度图；保留字段为 None 便于后续粗糙地形子类覆写。
    height_scanner: RayCasterCfg | None = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##
@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale={".*_hip_joint": 0.125, ".*_thigh_joint": 0.25, ".*_calf_joint": 0.25},
        use_default_offset=True,
    )
    

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # observation terms (order preserved)
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0), scale=0.2
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0)
        )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), clip=(-100.0, 100.0))
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100.0, 100.0), scale=0.05
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100.0, 100.0))
        # 仅给动作项开 2 步原生历史（a_{t-2}, a_{t-1}，24 维），对齐 ActionRate2L2 二阶平滑与 wtw_new 的 observe_two_prev_actions。
        last_actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), history_length=2, flatten_history_dim=True)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
    # observation groups
    policy: PolicyCfg = PolicyCfg()
    
    @configclass
    class StudentCfg(ObsGroup):
        """Deployable observations used by the recurrent student policy."""

        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0), scale=0.2
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0)
        )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), clip=(-100.0, 100.0))
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100.0, 100.0), scale=0.05
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100.0, 100.0))
        last_actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    student: StudentCfg = StudentCfg()

    
    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), clip=(-100.0, 100.0), scale=1.0
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0), scale=0.2
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "base_velocity"}, clip=(-100.0, 100.0)
        )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), clip=(-100.0, 100.0))
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100.0, 100.0), scale=0.05
        )
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100.0, 100.0))
        last_actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), history_length=2, flatten_history_dim=True)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


# 事件配置
@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform, # 触发函数
        mode="reset", # 触发时机--复位
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-0.5, 0.5),
        },
    )


# @configclass
# class AEREventCfg(EventCfg):
#     robot_material = EventTerm(
#         func=mdp.randomize_rigid_body_material,
#         mode="startup",
#         params={
#             "asset_cfg": SceneEntityCfg("robot"),
#             "static_friction_range": (0.05, 1.5),
#             "dynamic_friction_range": (0.05, 1.5),
#             "restitution_range": (0.0, 0.0),
#             "num_buckets": 64,
#             "make_consistent": True,
#         },
#     )
#     base_mass = EventTerm(
#         func=mdp.randomize_rigid_body_mass,
#         mode="startup",
#         params={
#             "asset_cfg": SceneEntityCfg("robot", body_names="base"),
#             "mass_distribution_params": (-0.1, 3.0),
#             "operation": "add",
#         },
#     )

#     def __post_init__(self) -> None:
#         self.reset_base = replace(
#             self.reset_base,
#             params={
#                 **self.reset_base.params,
#                 "velocity_range": dict.fromkeys(self.reset_base.params["velocity_range"], (-0.5, 0.5)),
#             },
#         )
#         self.reset_robot_joints = replace(
#             self.reset_robot_joints,
#             params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
#         )


# 奖励函数
@configclass
class RewardsCfg:
    # 线速度追踪
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # 角速度追踪
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # 能量奖励
    energy_new_actual = RewTerm(
        func=mdp.energy_new_actual,
        weight=0.8,
        params={
                "asset_cfg": SceneEntityCfg("robot"),
                # 这个数值是论文里面给的
                "sigma_lin": 1000.0,
                "sigma_ang": 500.0,
                "clip_lin": 0.2,
                "clip_ang": 0.2,
            },
    )
    # 辅助项奖励
    # 运动平滑与安全惩罚
    # z轴线速度惩罚（上下颠簸）
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.05)
    # xy轴角速度惩罚（俯仰翻滚）
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.001)
    # 惩罚机身倾斜
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    # 惩罚关节输出力矩过大
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1e-4)
    # 惩罚关节速度
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    # 惩罚关节加速度
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # 惩罚相邻时刻动作变化过大
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_smoothness_2 = RewTerm(func=ActionRate2L2, weight=-0.01)
    # 惩罚脚接触地面时的滑动（水平速度）
    feet_slip = RewTerm(
        func=mdp.feet_slip,
        weight=-0.04,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    # 惩罚关节位置超出限位
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    # 惩罚不该接触地面的部位（如头部、髋部、大腿、小腿）接触地面
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Head_.*", ".*_hip", ".*_thigh", ".*_calf"]),
        },
    )
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-30.0,
        params={
            "target_height": 0.3,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": None,
        },
    )


@configclass
class AERCommandsCfg(CommandsCfg):
    # 对齐 AER 初始全向指令空间，打破纯前向并脚跳吸引子，并保持低速行走区间密度。
    base_velocity = replace(
        CommandsCfg().base_velocity,
        heading_command=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
            heading=None,
        ),
    )


# 终止条件
@configclass
class TerminationsCfg:
    # 时间终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 机身碰撞地面
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )
    # 倾斜角度
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})


@configclass
class CurriculumCfg:
    lin_vel_levels = CurrTerm(
        func=mdp.LinVelCommandLevels,
        params={
            "reward_name": "track_lin_vel_xy_exp",
            "ang_reward_name": "track_ang_vel_z_exp",
            "limit_x": (-1.5, 2.5),
            "limit_y": (-1.0, 1.0),
            "increment": 0.1,
            "threshold": 0.8,
            "ang_threshold": 0.7,
        },
    )


@configclass
class AERCurriculumCfg(CurriculumCfg):
    # 课程上限对齐 AER 论文图 2（0 -> 2.5 m/s），并同时以线速度 + 偏航跟踪达标为门控，避免过早稀释低速区间。
    lin_vel_levels = CurrTerm(
        func=mdp.LinVelCommandLevels,
        params={
            "reward_name": "track_lin_vel_xy_exp",
            "ang_reward_name": "track_ang_vel_z_exp",
            "limit_x": (-1.5, 2.5),
            "limit_y": (-0.6, 0.6),
            "increment": 0.1,
            "threshold": 0.8,
            "ang_threshold": 0.7,
        },
    )

##
# Environment configuration
##


# @configclass
# class GO2RobotDemoEnv(ManagerBasedRLEnvCfg):
#     """Configuration for the cart-pole environment."""

#     # Scene settings
#     scene: VelocitySceneCfg = VelocitySceneCfg(num_envs=4096, env_spacing=4.0)
#     # Basic settings
#     commands: CommandsCfg = CommandsCfg()
#     observations: ObservationsCfg = ObservationsCfg()
#     actions: ActionsCfg = ActionsCfg()
#     events: EventCfg = EventCfg()
#     # MDP settings
#     rewards: RewardsCfg = RewardsCfg()
#     terminations: TerminationsCfg = TerminationsCfg()

#     # Post initialization
#     def __post_init__(self) -> None:
#         """Post initialization."""
#         # general settings
#         self.decimation = 2
#         self.episode_length_s = 5
#         # visualizer camera settings
#         self.sim.visualizer_cfgs = VisualizerCfg(eye=(8.0, 0.0, 5.0))
#         # simulation settings
#         self.sim.dt = 1 / 120
#         self.sim.render_interval = self.decimation
#         self.sim.physics = PhysxCfg()

@configclass
class GO2RobotDemoEnv(ManagerBasedRLEnvCfg):
    """Go2 平地速度跟踪环境配置。"""

    scene: VelocitySceneCfg = VelocitySceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    
    def __post_init__(self) -> None:
        # 每 4 个物理步更新一次策略动作，控制频率为 50 Hz。
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(8.0, 0.0, 5.0))

        # 高度扫描跟随控制步，接触力跟随物理步。
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

@configclass
class GO2AERCurriculumEnvCfg(GO2RobotDemoEnv):
    commands: AERCommandsCfg = AERCommandsCfg()
    curriculum: AERCurriculumCfg = AERCurriculumCfg()
    # events: AEREventCfg = AEREventCfg()
