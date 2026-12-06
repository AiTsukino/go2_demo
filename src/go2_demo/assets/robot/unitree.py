import os

import isaaclab.sim as sim_utils

# from unitree_rl_lab.assets.robots import unitree_actuators
from isaaclab.actuators import DCMotorCfg, IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

UNITREE_MODEL_DIR = "E:/Issaclab/strinova_project/go2_demo/src/go2_demo/assets/robot/unitree_model"

UNITREE_GO2_CFG = ArticulationCfg(
    # spawn=UnitreeUrdfFileCfg(
    #     asset_path=f"{UNITREE_ROS_DIR}/robots/go2_description/urdf/go2_description.urdf",
    # ),
    soft_joint_pos_limit_factor=0.9,
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{UNITREE_MODEL_DIR}/Go2/usd/go2.usd",
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            ".*R_hip_joint": -0.1,
            ".*L_hip_joint": 0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "GO2HV": DCMotorCfg(
            joint_names_expr=[".*"],
            actuator_effort_limit=23.5,
            saturation_effort=23.5,
            actuator_velocity_limit=30.0,
            stiffness=25.0,
            damping=0.5,
            friction=0.01,
        ),
    },
    # # fmt: off
    # joint_sdk_names=[
    #     "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    #     "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    #     "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    #     "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"
    # ],
    # # fmt: on
)