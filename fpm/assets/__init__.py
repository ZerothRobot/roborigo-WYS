import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

G1_USD_PATH = os.path.join(os.path.dirname(__file__), "data", "G1", "g1.usd")

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ


G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=G1_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            ".*_hip_pitch_joint": -0.18,
            ".*_knee_joint": 0.40,
            ".*_ankle_pitch_joint": -0.22,
            ".*_elbow_joint": 0.6,
            "left_shoulder_roll_joint": 0.2,
            "left_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            "right_shoulder_pitch_joint": 0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            effort_limit_sim={
                ".*_hip_yaw_joint": 88.0,
                ".*_hip_roll_joint": 139.0,
                ".*_hip_pitch_joint": 88.0,
                ".*_knee_joint": 139.0,
            },
            velocity_limit_sim={
                ".*_hip_yaw_joint": 32.0,
                ".*_hip_roll_joint": 20.0,
                ".*_hip_pitch_joint": 32.0,
                ".*_knee_joint": 20.0,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_7520_14,
                ".*_hip_roll_joint": STIFFNESS_7520_22,
                ".*_hip_yaw_joint": STIFFNESS_7520_14,
                ".*_knee_joint": STIFFNESS_7520_22,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_7520_14,
                ".*_hip_roll_joint": DAMPING_7520_22,
                ".*_hip_yaw_joint": DAMPING_7520_14,
                ".*_knee_joint": DAMPING_7520_22,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_7520_14,
                ".*_hip_roll_joint": ARMATURE_7520_22,
                ".*_hip_yaw_joint": ARMATURE_7520_14,
                ".*_knee_joint": ARMATURE_7520_22,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=37.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist": ImplicitActuatorCfg(
            effort_limit_sim=50,
            velocity_limit_sim=37.0,
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            stiffness=2.0 * STIFFNESS_5020,
            damping=2.0 * DAMPING_5020,
            armature=2.0 * ARMATURE_5020,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            effort_limit_sim=88,
            velocity_limit_sim=32.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_7520_14,
            damping=DAMPING_7520_14,
            armature=ARMATURE_7520_14,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_joint": 25.0,
                ".*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint": 5.0,
                ".*_wrist_yaw_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 37.0,
                ".*_shoulder_roll_joint": 37.0,
                ".*_shoulder_yaw_joint": 37.0,
                ".*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint": 22.0,
                ".*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_5020,
                ".*_shoulder_roll_joint": STIFFNESS_5020,
                ".*_shoulder_yaw_joint": STIFFNESS_5020,
                ".*_elbow_joint": STIFFNESS_5020,
                ".*_wrist_roll_joint": STIFFNESS_5020,
                ".*_wrist_pitch_joint": STIFFNESS_4010,
                ".*_wrist_yaw_joint": STIFFNESS_4010,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_5020,
                ".*_shoulder_roll_joint": DAMPING_5020,
                ".*_shoulder_yaw_joint": DAMPING_5020,
                ".*_elbow_joint": DAMPING_5020,
                ".*_wrist_roll_joint": DAMPING_5020,
                ".*_wrist_pitch_joint": DAMPING_4010,
                ".*_wrist_yaw_joint": DAMPING_4010,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_5020,
                ".*_shoulder_roll_joint": ARMATURE_5020,
                ".*_shoulder_yaw_joint": ARMATURE_5020,
                ".*_elbow_joint": ARMATURE_5020,
                ".*_wrist_roll_joint": ARMATURE_5020,
                ".*_wrist_pitch_joint": ARMATURE_4010,
                ".*_wrist_yaw_joint": ARMATURE_4010,
            },
        ),
    },
)


# ----------------------------------------------------------------------------------------
# Roborigo (21 DoF)：关节限位、增益与动作缩放取自 roborigo-description/config/*.yaml。
# USD 由 assets/data/Roborigo/urdf/Roborigo_v2_1.urdf 转换而来（scripts/convert_roborigo_urdf.py）。
# ----------------------------------------------------------------------------------------

ROBORIGO_USD_PATH = os.path.join(os.path.dirname(__file__), "data", "Roborigo", "roborigo.usd")

ROBORIGO_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBORIGO_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            # 自碰撞关闭：URDF 的连杆碰撞网格在默认站姿下互相穿插（实测 arm/knee/thigh 之间
            # 接触力达 1.8e3–2.8e3 N），开启会让机体被持续顶起、无法站立。
            # 该项为已知偏差，后续应以凸包或简化几何替换连杆碰撞体后再打开。
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # 零位站立高度 0.368 m；训练用微屈膝姿态。初始高度取 0.382 m：
        # 足底碰撞网格实际比踝关节原点低约 0.093 m，按 0.366 生成会穿地 1.6 cm。
        pos=(0.0, 0.0, 0.382),
        joint_pos={
            "left_thigh_pitch_joint": -0.12,
            "right_thigh_pitch_joint": 0.12,
            "left_knee_joint": 0.24,
            "right_knee_joint": -0.24,
            "left_ankle_pitch_joint": -0.12,
            "right_ankle_pitch_joint": 0.12,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    actuators={
        # 25 N·m 模组：thigh_pitch / thigh_roll / knee
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_thigh_pitch_joint", ".*_thigh_roll_joint", ".*_knee_joint"],
            effort_limit_sim=25.0,
            velocity_limit_sim=24.0,
            stiffness=100.0,
            damping=3.0,
            armature=0.02649,
        ),
        # 10 N·m 模组：thigh_yaw / torso
        "lateral": ImplicitActuatorCfg(
            joint_names_expr=[".*_thigh_yaw_joint", "torso_joint"],
            effort_limit_sim=10.0,
            velocity_limit_sim=24.0,
            stiffness=80.0,
            damping=2.5,
            armature=0.0067367,
        ),
        # 10 N·m 模组：踝（限速 12 rad/s）
        "ankle": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=10.0,
            velocity_limit_sim=12.0,
            stiffness=40.0,
            damping=1.5,
            armature=0.0067367,
        ),
        # 10 N·m 模组：手臂
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_arm_.*_joint", ".*_elbow_pitch_joint"],
            effort_limit_sim=10.0,
            velocity_limit_sim=24.0,
            stiffness=30.0,
            damping=1.2,
            armature=0.0067367,
        ),
    },
)

# 部署契约的动作缩放（逐关节），取自 roborigo-description/config/actuators.yaml
ROBORIGO_ACTION_SCALE = {
    ".*_thigh_pitch_joint": 0.125,
    ".*_thigh_roll_joint": 0.125,
    ".*_knee_joint": 0.125,
    ".*_thigh_yaw_joint": 0.0625,
    "torso_joint": 0.0625,
    ".*_ankle_pitch_joint": 0.25,
    ".*_ankle_roll_joint": 0.25,
    ".*_arm_pitch_joint": 0.0833333,
    ".*_arm_roll_joint": 0.0833333,
    ".*_arm_yaw_joint": 0.0833333,
    ".*_elbow_pitch_joint": 0.0833333,
}
