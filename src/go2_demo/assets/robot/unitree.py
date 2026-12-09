from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg

UNITREE_MODEL_DIR = (Path(__file__).resolve().parent / "unitree_model").as_posix()

UNITREE_GO2_CFG = ArticulationCfg(
    soft_joint_pos_limit_factor=0.9,
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{UNITREE_MODEL_DIR}/Go2/usd/go2.usd",
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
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
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            # The Go2 calf sits behind an extra 1.92:1 knee reduction, giving higher
            # joint-side torque and lower no-load speed than hip/thigh (matches go2.usd).
            actuator_effort_limit={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
            saturation_effort={".*_hip_joint": 23.7, ".*_thigh_joint": 23.7, ".*_calf_joint": 45.43},
            actuator_velocity_limit={".*_hip_joint": 30.1, ".*_thigh_joint": 30.1, ".*_calf_joint": 15.70},
            # Mass-scaled PD gains for 16.09 kg Go2 (preserves Go1's Kp=20/Kd=0.5 damping ratio
            # without sagging below target height or turning legs into an underdamped pogo spring).
            stiffness=25.0,
            damping=0.7,
            friction=0.0,
            # Reflected rotor inertia (I_rotor * N^2) for 6.33:1 hip/thigh and ~12.15:1 calf gearing.
            armature={".*_hip_joint": 0.004, ".*_thigh_joint": 0.004, ".*_calf_joint": 0.015},
        ),
    },
)
