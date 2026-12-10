"""Roborigo（21 DoF）的 FPM 训练与回放环境。

在 G1 的 `FpmEnvCfg` 基础上替换机器人、地形尺度、扫描范围、关节分组与动作缩放；
观测/奖励/终止/事件的结构与 G1 版本保持一致，便于两侧对照。
"""

import copy
import math

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import patterns
from isaaclab.utils import configclass

from .assets import ROBORIGO_ACTION_SCALE, ROBORIGO_CFG
from .env_cfg import FpmEnvCfg
from .terrains import CORRIDOR_TERRAIN_NAMES
from .terrains.rg_terrains import (
    RG_CORRIDOR_TERRAINS_CFG,
    RG_LOCOMOTION_VALIDATION_TERRAINS_CFG,
    RG_TRAINING_TERRAINS_CFG,
    RG_TRAINING_TERRAINS_HARD,
)

# 足端在基座系下的横向偏置：thigh_pitch 关节原点 y = ±0.05535 m
RG_FOOT_Y = 0.055

# 腿部关节（G1 用 .*_hip_* 命名，Roborigo 为 .*_thigh_*）
RG_LEG_JOINTS = [
    ".*_thigh_pitch_joint",
    ".*_thigh_roll_joint",
    ".*_thigh_yaw_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
]

RG_SCAN_PARAMS = {
    "sensor_cfg": None,  # 在 __post_init__ 中填入 SceneEntityCfg("height_scanner")
    "scan_resolution": 0.025,
    "scan_size": (0.8, 0.5),
    "patch_size": 7,
    "bootstrap_footholds": ((0.0, RG_FOOT_Y), (0.0, -RG_FOOT_Y)),
}


@configclass
class RgEnvCfg(FpmEnvCfg):
    """训练环境：8192 环境、粗糙地形课程。"""

    def __post_init__(self):
        super().__post_init__()

        # ---- 机器人 ----
        self.scene.robot = ROBORIGO_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/torso_Link"
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=0.025, size=[0.8, 0.5])
        self.scene.terrain.terrain_generator = RG_TRAINING_TERRAINS_CFG

        # ---- 动作缩放：逐关节，取自 actuators.yaml ----
        self.actions = copy.deepcopy(self.actions)
        self.actions.joint_pos.scale = dict(ROBORIGO_ACTION_SCALE)

        # ---- 观测：扫描范围与自举足点按本体尺度缩小 ----
        self.observations = copy.deepcopy(self.observations)
        from isaaclab.managers import SceneEntityCfg

        scan_params = dict(RG_SCAN_PARAMS)
        scan_params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.observations.policy.foothold_scan.params.update(
            {
                "scan_resolution": scan_params["scan_resolution"],
                "scan_size": scan_params["scan_size"],
                "patch_size": scan_params["patch_size"],
                "bootstrap_footholds": scan_params["bootstrap_footholds"],
            }
        )
        self.observations.critic.foothold_scan.params.update(
            {
                "scan_resolution": scan_params["scan_resolution"],
                "scan_size": scan_params["scan_size"],
                "patch_size": scan_params["patch_size"],
                "bootstrap_footholds": scan_params["bootstrap_footholds"],
            }
        )

        # ---- 指令范围：小本体限速 ----
        self.commands = copy.deepcopy(self.commands)
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (-0.6, 0.8)
        cmd.ranges.lin_vel_y = (-0.3, 0.3)
        cmd.ranges.ang_vel_z = (-0.8, 0.8)

        # ---- 奖励：关节分组与站立髋高按 21 DoF 本体改写 ----
        self.rewards = copy.deepcopy(self.rewards)
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_thigh_roll_joint", ".*_thigh_yaw_joint"]
        )
        self.rewards.joint_deviation_waist.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*torso.*"])
        self.rewards.joint_deviation_arms.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_arm_.*_joint", ".*_elbow_pitch_joint"]
        )
        self.rewards.upright_posture.params["target_height"] = 0.29
        self.rewards.upright_posture.params["std"] = 0.03

        # ---- 事件：躯干与基座连杆名 ----
        self.events = copy.deepcopy(self.events)
        self.events.actuator_pd_gains.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=RG_LEG_JOINTS)
        self.events.joint_friction.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=RG_LEG_JOINTS)
        self.events.base_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_Link")
        self.events.gravity_assist.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_Link")
        self.events.constant_disturbance.params["asset_cfg"] = SceneEntityCfg("robot", body_names="base_link")
        # 本体 9.9 kg，外部扰动力按 G1 的 1/3 缩放
        self.events.constant_disturbance.params["force_range"] = (-2.5, 2.5)


@configclass
class RgEnvCfg_PLAY(RgEnvCfg):
    """回放环境：32 环境、无扰动、强制使用已训练 FPM。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.episode_length_s = 40.0
        self.scene.terrain.max_init_terrain_level = None

        self.observations.policy.enable_corruption = False
        for group in (self.observations.policy, self.observations.critic):
            group.foothold_scan.params.update(
                xy_drift_range=(0.0, 0.0), z_drift_range=(0.0, 0.0), train_fpm=False, force_model=True
            )

        self.events.gravity_assist = None
        self.events.push_robot = None
        self.events.actuator_pd_gains = None
        self.events.joint_friction = None
        self.events.constant_disturbance = None
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.2)
        self.events.physics_material.params["dynamic_friction_range"] = (0.8, 1.0)

        self.commands.base_velocity.resampling_time_range = (1e9, 1e9)
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.heading_control_stiffness = 0.0


# ----------------------------------------------------------------------------------------
# 验证环境（与 scripts/validate_*.py 配套）
# 地形类型编号与 G1 版本一致，仅尺度不同；因此验证脚本可原样复用，只需换 --task。
# ----------------------------------------------------------------------------------------


@configclass
class RgLocomotionValidationEnvCfg(RgEnvCfg_PLAY):
    """指令跟踪成功率与摔倒率：13 种地形各 200 个环境。"""

    episode_length: float = 10.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 13 * 200
        self.scene.env_spacing = 0.0
        self.scene.terrain.terrain_generator = RG_LOCOMOTION_VALIDATION_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None

        self.episode_length_s = self.episode_length
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (-0.6, 0.6)
        cmd.ranges.lin_vel_y = (-0.3, 0.3)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.resampling_time_range = (self.episode_length, self.episode_length)

        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)}
        self.events.reset_base.params["velocity_range"] = {
            k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
        }


@configclass
class RgFootPredValidationEnvCfg(RgEnvCfg_PLAY):
    """足点预测误差：13 种地形各 100 个环境。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 13 * 100
        self.scene.env_spacing = 0.0
        self.scene.terrain.terrain_generator = RG_LOCOMOTION_VALIDATION_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None


@configclass
class RgCorridorValidationEnvCfg(RgEnvCfg_PLAY):
    """走廊直行：3 种墙型 × 13 种地面，每种 20 个环境。"""

    robots_per_variant: int = 20
    goal_distance: float = 3.0

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = RG_CORRIDOR_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.scene.num_envs = len(CORRIDOR_TERRAIN_NAMES) * self.robots_per_variant
        self.scene.env_spacing = 0.0
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**22
        self.sim.physx.gpu_max_rigid_contact_count = 2**23
        self.episode_length_s = 12.0

        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (1.0e9, 1.0e9)
        cmd.rel_standing_envs = 0.0
        cmd.rel_turning_envs = 0.0
        cmd.ranges.lin_vel_x = (0.3, 0.6)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)
        cmd.ranges.heading = (0.0, 0.0)

        self.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "yaw": (math.pi / 2, math.pi / 2),
        }
        self.events.reset_base.params["velocity_range"] = {
            k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (1.0, 1.0)
        self.events.add_base_mass.params["mass_distribution_params"] = (1.0, 1.0)
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.8, 0.8)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        for group in (self.observations.policy, self.observations.critic):
            group.enable_corruption = False
            for term in group.__dict__.values():
                if isinstance(term, ObsTerm):
                    term.noise = None

        from isaaclab.managers import TerminationTermCfg as DoneTerm

        from .mdp import displacement_from_origin

        self.terminations.reached_goal = DoneTerm(
            func=displacement_from_origin, params={"distance": self.goal_distance}
        )


# ----------------------------------------------------------------------------------------
# 高难度地形（2026-12-10 起用）：用于从 model_30000 续训，检验加难后的适应性。
# 参数：台阶 0.04–0.14 m、箱体 0.04–0.18 m、坡 0–0.55、石块 0.10–0.22 m、缝隙 0.08–0.22 m。
# ----------------------------------------------------------------------------------------


@configclass
class RgEnvCfg_Hard(RgEnvCfg):
    """训练环境（高难度地形）。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = RG_TRAINING_TERRAINS_HARD


@configclass
class RgEnvCfg_Hard_PLAY(RgEnvCfg_PLAY):
    """回放 / 评测环境（高难度地形）。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = RG_TRAINING_TERRAINS_HARD
