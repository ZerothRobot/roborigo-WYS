"""Roborigo 训练地形。

G1 版本（`TRAINING_TERRAINS_CFG`）按整机 1.3 m、腿长 0.5 m 量级设计；
Roborigo 髋高 0.368 m、腿长约 0.29 m，台阶、缝隙、石块与坡度均按腿长比例缩小。
比例基准：G1 的最高台阶 0.25 m ≈ 腿长的 50%；Roborigo 取 0.08 m ≈ 腿长的 28%。
"""

import isaaclab.terrains as terrain_gen

from .generator import SeededTerrainGeneratorCfg
from .terrains_cfg import (
    ConcentricGapTerrainCfg,
    CorridorTerrainCfg,
    InvertedPyramidStairsTerrainCfg,
    PalletsTerrainCfg,
    PitGapTerrainCfg,
    PyramidStairsTerrainCfg,
    SteppingStonesTerrainCfg,
)

CORRIDOR_WALLS = ("straight", "stones", "blocks")
CORRIDOR_FLOORS = (
    "stairs",
    "stairs_inv",
    "boxes",
    "rough",
    "slope",
    "slope_inv",
    "stepping_stones",
    "pallets",
    "wave",
    "obstacles",
    "noise",
    "gaps",
    "flat",
)

RG_TRAINING_TERRAINS_CFG = SeededTerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=10.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.0025,
    slope_threshold=0.8,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": PyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.02, 0.08),
            step_width_range=(0.12, 0.18),
            platform_width=0.8,
            border_width=0.4,
        ),
        "pyramid_stairs_inv": InvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.02, 0.08),
            step_width_range=(0.12, 0.18),
            platform_width=0.8,
            border_width=0.4,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15, grid_width=0.23, grid_height_range=(0.02, 0.10), platform_width=0.8
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.05, noise_range=(0.01, 0.03), noise_step=0.01, border_width=0.1
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.075, slope_range=(0.0, 0.35), platform_width=0.8, border_width=0.1
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.35), platform_width=0.8, border_width=0.1
        ),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.025),
        "stepping_stones": SteppingStonesTerrainCfg(
            proportion=0.3,
            stone_height_limit=(-0.02, 0.02),
            stone_width_range=(0.30, 0.12),
            stone_distance_range=(0.05, 0.10),
            platform_width=0.8,
            holes_depth_range=(-0.2, -1.0),
        ),
        "pit": PitGapTerrainCfg(
            proportion=0.05,
            pit_depth_range=(0.05, 0.15),
            platform_height_range=(0.05, 0.15),
            gap_width_range=(0.05, 0.15),
            pit_width=1.2,
            ground_width=0.3,
            gap_depth=0.5,
            border_width=0.1,
        ),
    },
)


# ----------------------------------------------------------------------------------------
# 验证地形（与 scripts/validate_*.py 配套）
# 地形类型编号与 fpm/terrains/__init__.py 的 LOCOMOTION_TERRAIN_NAMES 一一对应（0-12），
# 因此验证脚本无需改动；这里只做尺度缩放。
# ----------------------------------------------------------------------------------------

RG_LOCOMOTION_VALIDATION_TERRAINS_CFG = SeededTerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=0.0,
    num_rows=1,
    num_cols=13,
    horizontal_scale=0.05,
    vertical_scale=0.0025,
    slope_threshold=0.8,
    curriculum=True,
    use_cache=False,
    seed=20260910,
    difficulty_range=(0.5, 0.5),
    sub_terrains={
        "train_pyramid_stairs": PyramidStairsTerrainCfg(
            proportion=1 / 13, step_height_range=(0.02, 0.08), step_width_range=(0.12, 0.18),
            platform_width=0.8, border_width=3.0,
        ),
        "train_pyramid_stairs_inv": InvertedPyramidStairsTerrainCfg(
            proportion=1 / 13, step_height_range=(0.02, 0.08), step_width_range=(0.12, 0.18),
            platform_width=0.8, border_width=3.0,
        ),
        "train_boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=1 / 13, grid_width=0.23, grid_height_range=(0.02, 0.06), platform_width=0.8
        ),
        "train_random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=1 / 13, noise_range=(0.01, 0.03), noise_step=0.01
        ),
        "train_hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1 / 13, slope_range=(0.0, 0.20), platform_width=0.8
        ),
        "train_hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=1 / 13, slope_range=(0.0, 0.20), platform_width=0.8
        ),
        "train_stepping_stones": SteppingStonesTerrainCfg(
            proportion=1 / 13,
            stone_height_limit=(0.0, 0.0),
            stone_width_range=(0.30, 0.12),
            stone_distance_range=(0.05, 0.08),
            platform_width=0.8,
            holes_depth_range=(-0.2, -1.0),
        ),
        "ood_pallets": PalletsTerrainCfg(
            proportion=1 / 13,
            pallet_height_range=(-0.02, 0.02),
            pallet_width_range=(0.12, 0.25),
            pallet_length_range=(0.12, 0.25),
            pallet_thickness=0.04,
            density=0.8,
            gap_distance=0.02,
            holes_depth=-0.5,
            platform_width=0.8,
        ),
        "ood_wave": terrain_gen.HfWaveTerrainCfg(proportion=1 / 13, amplitude_range=(0.01, 0.04), num_waves=4),
        "ood_obs": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=1 / 13,
            obstacle_width_range=(0.2, 0.4),
            obstacle_height_range=(0.02, 0.05),
            num_obstacles=20,
            platform_width=0.8,
        ),
        "ood_rand": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=1 / 13, noise_range=(0.01, 0.04), noise_step=0.01
        ),
        "ood_concentric_gaps": ConcentricGapTerrainCfg(
            proportion=1 / 13,
            gap_width_range=(0.05, 0.12),
            ground_width_range=(0.15, 0.30),
            ground_height_max=0.02,
            platform_width=0.8,
        ),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1 / 13),
    },
)

# 走廊验证：墙型 × 地面 共 39 种，顺序与 CORRIDOR_TERRAINS_CFG 一致。
# 走廊宽度按机宽缩放（G1 1.30 m → Roborigo 0.55 m），地面特征同步缩小。
RG_CORRIDOR_TERRAINS_CFG = SeededTerrainGeneratorCfg(
    size=(8.05, 8.05),
    border_width=5.0,
    num_rows=1,
    num_cols=39,
    horizontal_scale=0.025,
    vertical_scale=0.0025,
    slope_threshold=None,
    curriculum=True,
    use_cache=False,
    seed=20260907,
    difficulty_range=(1.0, 1.0),
    sub_terrains={
        f"{w}_{f}": CorridorTerrainCfg(
            proportion=1.0 / 39,
            wall_type=w,
            floor_variant=f,
            corridor_width_range=(0.55, 0.55),
            wall_height_range=(0.8, 1.2),
            platform_width=0.8,
            edge_taper=0.5,
            stone_wall_length=0.08,
            stone_wall_gap=0.03,
            stone_wall_height=0.8,
            wall_pit_depth=1.0,
            blocks_width=0.55,
            blocks_extra_width=0.10,
            block_length=0.15,
            block_height_range=(0.4, 0.6),
            stone_width=0.08,
            stone_gap_range=(0.08, 0.08),
            stone_gap_depth=1.0,
            box_height_range=(0.01, 0.05),
            box_width_range=(0.06, 0.15),
            rough_range=(0.01, 0.03),
            stair_rise_range=(0.02, 0.05),
            stair_run=0.15,
            noise_range=(0.01, 0.04),
            noise_step=0.01,
            noise_cell=0.05,
            slope_range=(0.0, 0.10),
            wave_amplitude_range=(0.01, 0.04),
            wave_period=2.0,
            obstacle_width_range=(0.2, 0.4),
            obstacle_height_range=(0.02, 0.05),
            obstacle_spacing_range=(0.5, 1.0),
            pallet_size_range=(0.12, 0.25),
            pallet_height_range=(-0.02, 0.02),
            pallet_gap=0.02,
            pallet_pit_depth=0.5,
            gap_ground_width_range=(0.15, 0.25),
            gap_width_range=(0.03, 0.08),
            gap_depth=0.3,
            gap_ground_height_max=0.02,
        )
        for w in CORRIDOR_WALLS
        for f in CORRIDOR_FLOORS
    },
)


def make_rg_training_terrains(
    step_height: tuple[float, float] = (0.02, 0.08),
    step_width: tuple[float, float] = (0.12, 0.18),
    box_height: tuple[float, float] = (0.02, 0.10),
    grid_width: float = 0.23,
    slope: float = 0.35,
    stone_width: tuple[float, float] = (0.30, 0.12),
    gap_width: tuple[float, float] = (0.05, 0.15),
) -> SeededTerrainGeneratorCfg:
    """按给定难度生成一份训练地形；用于难度标定与 A/B 实验。

    注意：`size / grid_width` 不能整除，否则随机网格地形边框为 0 会直接报错。
    """
    return SeededTerrainGeneratorCfg(
        size=(4.0, 4.0),
        border_width=10.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.05,
        vertical_scale=0.0025,
        slope_threshold=0.8,
        curriculum=True,
        use_cache=False,
        sub_terrains={
            "pyramid_stairs": PyramidStairsTerrainCfg(
                proportion=0.15, step_height_range=step_height, step_width_range=step_width,
                platform_width=0.8, border_width=0.4,
            ),
            "pyramid_stairs_inv": InvertedPyramidStairsTerrainCfg(
                proportion=0.15, step_height_range=step_height, step_width_range=step_width,
                platform_width=0.8, border_width=0.4,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.15, grid_width=grid_width, grid_height_range=box_height, platform_width=0.8
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.05, noise_range=(0.01, 0.03), noise_step=0.01, border_width=0.1
            ),
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.075, slope_range=(0.0, slope), platform_width=0.8, border_width=0.1
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.05, slope_range=(0.0, slope), platform_width=0.8, border_width=0.1
            ),
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.025),
            "stepping_stones": SteppingStonesTerrainCfg(
                proportion=0.3,
                stone_height_limit=(-0.02, 0.02),
                stone_width_range=stone_width,
                stone_distance_range=(0.05, 0.10),
                platform_width=0.8,
                holes_depth_range=(-0.2, -1.0),
            ),
            "pit": PitGapTerrainCfg(
                proportion=0.05,
                pit_depth_range=(0.05, 0.15),
                platform_height_range=(0.05, 0.15),
                gap_width_range=gap_width,
                pit_width=1.2,
                ground_width=0.3,
                gap_depth=0.5,
                border_width=0.1,
            ),
        },
    )


# 难度标定用的三档（对照基线的 0.02–0.08 m 台阶）
RG_TRAINING_TERRAINS_MID = make_rg_training_terrains(
    step_height=(0.03, 0.10), box_height=(0.03, 0.12), slope=0.42, stone_width=(0.26, 0.10),
    gap_width=(0.06, 0.18),
)
RG_TRAINING_TERRAINS_HARD = make_rg_training_terrains(
    step_height=(0.04, 0.14), step_width=(0.12, 0.16), box_height=(0.04, 0.18),
    grid_width=0.26, slope=0.55, stone_width=(0.22, 0.10), gap_width=(0.08, 0.22),
)
