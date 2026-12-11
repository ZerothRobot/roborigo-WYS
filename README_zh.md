# Watch Your Step: Anticipated Perception for Humanoid Locomotion

<p align="center">
  <a href="https://leggedrobotics.github.io/watch-your-step/"><b>项目主页</b></a> &nbsp;·&nbsp;
  <a href="https://youtu.be/3bLU6_OPv6s"><b>视频</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2610.29612"><b>arXiv</b></a> &nbsp;·&nbsp;
  <a href="#引用"><b>引用</b></a>
</p>

<p align="center">
  Matthias Heyrman, Chenhao Li, Ioannis Dadiotis, Marco Hutter<br>
  Robotic Systems Lab and ETH AI Center, ETH Zurich
</p>

<p align="center">
  <a href="README.md"><b>English</b></a>
</p>

<p align="center">
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/blocks.webp" alt="Blocks, with the two patches the policy reads" width="32%"></a>
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/gaps.webp" alt="Gaps" width="32%"></a>
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/drops.webp" alt="Drops" width="32%"></a>
  <br>
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/course.webp" alt="Obstacle course" width="32%"></a>
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/corridor.webp" alt="Walled corridor in simulation" width="32%"></a>
  <a href="https://leggedrobotics.github.io/watch-your-step/"><img src="https://leggedrobotics.github.io/watch-your-step/assets/readme/robot_view.webp" alt="The robot's onboard elevation map on stairs" width="32%"></a>
</p>

本仓库为 Isaac Lab 中 Unitree G1 的感知式人形行走训练与评测代码，核心是足点预测模型（FPM）。FPM 根据本体感知与速度指令预测接下来两个落脚点，策略只观测落脚点周围 7 x 7 的栅格高度图；FPM 与策略联合训练。策略可零样本迁移到实机，硬件实验与浏览器内策略见[项目主页](https://leggedrobotics.github.io/watch-your-step/)。

---

## Roborigo：21 DoF 移植

仓库同时包含 **Roborigo（21 DoF，URDF v2.2）** 的移植版本。本体宽 0.55 m、重 9.9 kg，髋高 0.37 m、腿长 0.29 m，约为 G1 腿长的 60%。移植保留 G1 环境的观测、奖励、终止与 FPM 结构，仅按本体尺度缩放与尺寸相关的部分：

- 地形按腿长等比缩放（台阶 0.02–0.08 m，方块 0.02–0.10 m，缝隙 0.05–0.15 m；硬地形最高 0.14 / 0.18 / 0.22 m）；
- 高度扫描 0.8 m x 0.5 m，分辨率 0.025 m，每个落脚点 7 x 7 栅格；
- 逐关节动作缩放取自执行器映射，髋高 0.29 m，指令范围 −0.6…0.8 m/s。

## 效果展示

以下为训练后的 Roborigo 策略在 Isaac Lab 中的录制：每种障碍行走 **10 s** 后切入下一种。单段 1280×720、25 fps，完整合集 66 s。

<table>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/01_staircase.gif" width="380"><br><sub><b>阶梯</b> —— 0.50 m/s，台阶高 0.05 m</sub></td>
    <td align="center"><img src="docs/assets/roborigo/02_boxes.gif" width="380"><br><sub><b>随机方块</b> —— 0.02–0.10 m</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/03_rough.gif" width="380"><br><sub><b>粗糙地面</b> —— 0.01–0.03 m 噪声</sub></td>
    <td align="center"><img src="docs/assets/roborigo/04_slope.gif" width="380"><br><sub><b>坡面</b> —— 梯度 0.0–0.35</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/05_stones.gif" width="380"><br><sub><b>踏石</b> —— 石块 0.12–0.30 m</sub></td>
    <td align="center"><img src="docs/assets/roborigo/06_pit.gif" width="380"><br><sub><b>坑与沟</b> —— 缝隙 0.05–0.15 m</sub></td>
  </tr>
</table>

<p align="center"><img src="docs/assets/roborigo/showcase.png" alt="六种障碍各取一帧" width="86%"></p>

完整视频与分段素材（本地产物，不纳入 git）：

- `demo/videos/roborigo_terrain_tour.mp4` —— Roborigo，66 s
- `demo/videos/g1_terrain_tour.mp4` —— Unitree G1，66 s
- `demo/videos/roborigo_segments/01..06_*.mp4` —— 每段 10.6 s

## 复现报告

### 环境

| 项 | 配置 |
|---|---|
| 主机 | 2 x NVIDIA RTX 4090（24 GB），AMD Ryzen 9 9950X，64 GB 内存，Ubuntu 24.04 |
| 仿真器 | Isaac Sim 5.1 |
| 框架 | Isaac Lab 2.3.0，`rsl-rl-lib==3.3.0`，Python 3.11 |
| 安装 | 在 Isaac Lab 的 Python 环境中执行 `pip install -e .` |

### 检查点

| 机器人 | 任务 | 检查点 | 训练 |
|---|---|---|---|
| Unitree G1（29 DoF） | `FPM-G1-v0` / `FPM-G1-Play-v0` | `logs/rsl_rl/g1_fpm/2026-12-09_11-09-15/model_39999.pt` | 从零训练 40 k 迭代 |
| Roborigo（21 DoF） | `FPM-Roborigo-v0` / `FPM-Roborigo-Hard-v0` | `logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt` | 30 k 基础地形 + 10 k 硬地形微调 |

### 训练设置

8192 个环境，每次迭代每个环境 24 步；PPO 5 个 epoch、4 个 mini-batch，自适应学习率（初始 1e-3，目标 KL 0.01），对称数据增强；FPM 每 500 次迭代重新训练。地形课程为 10 行 × 20 列，环境走过半块瓦片升一级，走不到指令距离的一半降一级。

### 收敛情况

各运行结束时的 TensorBoard 标量：

| 运行 | 地形 | 平均地形等级 | 摔倒率（`bad_orientation`） | 速度误差 |
|---|---|---|---|---|
| Unitree G1 | G1 训练地形（8 m 瓦片） | 5.83 / 10 | 8.3% | 0.33 m/s |
| Roborigo | 基础地形（4 m 瓦片） | 5.87 / 10 | 9.9% | 0.30 m/s |
| Roborigo | 硬地形（4 m 瓦片） | 5.55 / 10 | 18–22% | 0.35 m/s |

三条运行（包括 G1 参考）的地形课程都收敛在 **10 级中的 5.5–6 级**。该等级是相对难度索引（第 5.5 行约等于配置范围的 0.55），不是需要最大化的指标：升级判据是净位移，转身指令会压低净位移。硬地形在 10 级的几何上限（台阶 0.14 m、方块 0.18 m、缝隙 0.22 m）已与 G1 设计同比例（腿长的 50% / 60% / 80%），因此移植版不需要更大的地形范围。

### 固定难度评测

Roborigo 硬地形检查点，固定 0.5 m/s 前进，10 s 回合，固定地形种子，每个（等级、类型）组合 2 个环境。“成功率”为应走 5 m 的完成比例，“摔倒率”为提前终止的回合比例。

| 地形等级 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| 成功率（无扰动） | 79.8 | 81.1 | 77.4 | 68.4 | 76.1 | 67.7 | 65.0 |
| 摔倒率（无扰动） | 1.2 | 1.2 | 2.5 | 1.2 | 0.0 | 7.4 | 7.2 |
| 摔倒率（叠加训练扰动） | — | 1.2 | — | 1.2 | — | 3.8 | 4.9 |

在完整训练分布下（随机朝向 + 域随机化，20 s 回合），5 级摔倒 3.8%、7 级 7.4%；9–10 级（10 s 回合）升至 20–24%。策略的实际工作区间在 5–7 级，与上述课程收敛点一致。

### 视频生成

巡览视频由 `scripts/record_terrain_tour.py` 生成：为录制单独构建方形地形瓦片（Roborigo 14 m，G1 20 m，难度 0.50），把机器人放到瓦片中心，连续行走 10 s，并写入标题卡、角标与进度条；字体为 Times 等价衬线体 Nimbus Roman。

### 复现命令

```bash
pip install -e .

# Unitree G1（40 k 迭代）
python scripts/train.py --task FPM-G1-v0 --headless --seed 1

# Roborigo：先基础地形，再从 30 k 检查点做硬地形微调
python scripts/train.py --task FPM-Roborigo-v0 --headless --seed 1 --max_iterations 30000
python scripts/train.py --task FPM-Roborigo-Hard-v0 --headless \
  --resume logs/rsl_rl/rg_fpm/<base_run>/model_30000.pt --max_iterations 40000

# 固定难度评测
python scripts/eval_terrain_levels.py --task FPM-Roborigo-Play-v0 \
  --checkpoint logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt \
  --levels 5 7 9 10 --terrain_variant hard --cmd 0.5 --device cuda:1

# 地形巡览视频（Roborigo）
python scripts/record_terrain_tour.py --task FPM-Roborigo-Play-v0 \
  --checkpoint logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt \
  --output demo/videos/roborigo_terrain_tour.mp4 \
  --split_dir demo/videos/roborigo_segments \
  --cmd 0.5 --duration 10 --tile_size 14 --difficulty 0.5 \
  --types pyramid_stairs_inv boxes random_rough hf_pyramid_slope_inv stepping_stones pit \
  --eye_offset -2.2 1.7 0.9 --target_offset 0.4 0.0 0.10
```

### 限制

- 仅仿真验证；本次复现未对 G1 或 Roborigo 策略做实机验证。
- 评测每级约 80 个回合、固定地形种子，尚未给出按地形类型拆分的统计。
- 巡览视频位于 `demo/videos/`，属于本地产物，不纳入 git。

## 仓库结构

```
fpm/
  foot_pred/    FPM 模型、足点标签、重训练与调度
  mdp/          落脚点门控高度扫描、奖励、事件、指令、对称增强
  terrains/     训练、行走验证、走廊验证与 Roborigo 地形
  env_cfg.py    G1 的训练、回放与验证环境
  env_cfg_rg.py Roborigo（21 DoF）环境
  agents/       PPO 配置
  assets/       Unitree G1（29 DoF）与 Roborigo（21 DoF）USD 资产
scripts/
  train.py
  play.py
  validate_locomotion.py
  validate_corridor.py
  validate_foot_pred.py
  eval_terrain_levels.py
  export_policy.py
  record_terrain_tour.py
  record_video.py
demo/           演示策略与 FPM（非最终训练策略）
docs/assets/    Roborigo 展示 GIF
```

## 引用

```bibtex
@misc{heyrman2026watchstepanticipatedperception,
  title         = {Watch Your Step: Anticipated Perception for Humanoid Locomotion},
  author        = {Matthias Heyrman and Chenhao Li and Ioannis Dadiotis and Marco Hutter},
  year          = {2026},
  eprint        = {2610.29612},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.29612}
}
```

## 许可证

© 2026 ETH Zurich<br>
Created by: Matthias Heyrman, Chenhao Li, Ioannis Dadiotis, and Marco Hutter<br>
Licensed under the MIT License (see [LICENSE](LICENSE)).

第三方文件保留原许可证（见 [licenses/dependencies](licenses/dependencies)）：

- `fpm/assets/data/G1/` 为 [unitree_ros](https://github.com/unitreerobotics/unitree_ros) 的 Unitree G1（29 DoF, rev 1.0）模型，已转换为 USD，BSD-3-Clause。
