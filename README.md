# Watch Your Step: Anticipated Perception for Humanoid Locomotion

<p align="center">
  <a href="https://leggedrobotics.github.io/watch-your-step/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="https://youtu.be/3bLU6_OPv6s"><b>Video</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2610.29612"><b>arXiv</b></a> &nbsp;·&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

<p align="center">
  Matthias Heyrman, Chenhao Li, Ioannis Dadiotis, Marco Hutter<br>
  Robotic Systems Lab and ETH AI Center, ETH Zurich
</p>

<p align="center">
  <a href="README_zh.md"><b>中文说明</b></a>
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

Training and evaluation code for perceptive humanoid locomotion with a foothold prediction model (FPM) on the Unitree G1 in Isaac Lab. The FPM predicts the next two footholds from proprioception and the velocity command, and the policy observes the elevation map only in 7 x 7 patches around these footholds. The FPM and the policy are trained together. The policy transfers zero-shot to the real robot; see the [project page](https://leggedrobotics.github.io/watch-your-step/) for the hardware experiments and a version of the policy running in your browser.

---

## Roborigo: 21-DoF port

This repository also contains a **Roborigo (21 DoF, URDF v2.2)** port of the FPM pipeline. The robot is 0.55 m wide and 9.9 kg, with a 0.37 m hip height and a 0.29 m leg — roughly 60% of the G1 leg length. The port keeps the observation, reward, termination and FPM structure of the G1 environment, and rescales what depends on body size:

- terrain geometry scaled by leg length (stairs 0.02–0.08 m, boxes 0.02–0.10 m, gaps 0.05–0.15 m; hard variant up to 0.14 / 0.18 / 0.22 m);
- height scan 0.8 m x 0.5 m at 0.025 m, 7 x 7 patches per foothold;
- per-joint action scale from the actuator mapping, hip height 0.29 m, command range −0.6…0.8 m/s.

## Results showcase

Trained Roborigo policy in Isaac Lab, six obstacle types, **10 s of walking per type** before cutting to the next one. Each clip is 1280×720 at 25 fps; the full compilations are 66 s.

<table>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/01_staircase.gif" width="380"><br><sub><b>Staircase</b> — 0.50 m/s, 0.05 m rise</sub></td>
    <td align="center"><img src="docs/assets/roborigo/02_boxes.gif" width="380"><br><sub><b>Random boxes</b> — 0.02–0.10 m</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/03_rough.gif" width="380"><br><sub><b>Rough ground</b> — 0.01–0.03 m noise</sub></td>
    <td align="center"><img src="docs/assets/roborigo/04_slope.gif" width="380"><br><sub><b>Slope</b> — 0.0–0.35 gradient</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/assets/roborigo/05_stones.gif" width="380"><br><sub><b>Stepping stones</b> — 0.12–0.30 m stones</sub></td>
    <td align="center"><img src="docs/assets/roborigo/06_pit.gif" width="380"><br><sub><b>Pit and gap</b> — 0.05–0.15 m gaps</sub></td>
  </tr>
</table>

<p align="center"><img src="docs/assets/roborigo/showcase.png" alt="Six obstacle types, one frame each" width="86%"></p>

Full videos and per-obstacle clips (local artifacts, not tracked by git):

- `demo/videos/roborigo_terrain_tour.mp4` — Roborigo, 66 s
- `demo/videos/g1_terrain_tour.mp4` — Unitree G1, 66 s
- `demo/videos/roborigo_segments/01..06_*.mp4` — 10.6 s per obstacle

## Reproduction report

### Environment

| Item | Value |
|---|---|
| Host | 2 x NVIDIA RTX 4090 (24 GB), AMD Ryzen 9 9950X, 64 GB RAM, Ubuntu 24.04 |
| Simulator | Isaac Sim 5.1 |
| Framework | Isaac Lab 2.3.0, `rsl-rl-lib==3.3.0`, Python 3.11 |
| Install | `pip install -e .` inside the Isaac Lab Python environment |

### Checkpoints

| Robot | Task | Checkpoint | Training |
|---|---|---|---|
| Unitree G1 (29 DoF) | `FPM-G1-v0` / `FPM-G1-Play-v0` | `logs/rsl_rl/g1_fpm/2026-12-09_11-09-15/model_39999.pt` | 40 k iterations from scratch |
| Roborigo (21 DoF) | `FPM-Roborigo-v0` / `FPM-Roborigo-Hard-v0` | `logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt` | 30 k base + 10 k hard fine-tune |

### Training setup

8192 environments, 24 steps per environment per iteration, PPO with 5 epochs and 4 mini-batches, adaptive learning rate (initial 1e-3, target KL 0.01), symmetry augmentation; FPM retrained every 500 iterations. The terrain curriculum has 10 rows × 20 columns and promotes an environment when it walks more than half a tile, demotes it when it walks less than half the commanded distance.

### Convergence

Final training metrics (TensorBoard scalars at the end of each run):

| Run | Terrain | Mean terrain level | Falls (`bad_orientation`) | Velocity error |
|---|---|---|---|---|
| Unitree G1 | G1 training terrain (8 m tiles) | 5.83 / 10 | 8.3% | 0.33 m/s |
| Roborigo | base terrain (4 m tiles) | 5.87 / 10 | 9.9% | 0.30 m/s |
| Roborigo | hard terrain (4 m tiles) | 5.55 / 10 | 18–22% | 0.35 m/s |

The curriculum settles at **5.5–6 of 10** for all three runs, including the G1 reference. The level is a relative difficulty index (row 5.5 ≈ 0.55 of the configured range), not a score to maximize: the promotion rule is net displacement, which turning commands can suppress. The hard-terrain geometry ceiling (level 10: 0.14 m steps, 0.18 m boxes, 0.22 m gaps) is already proportional to the G1 design (50% / 60% / 80% of leg length), so the port does not need a larger terrain range.

### Fixed-difficulty evaluation

Roborigo hard checkpoint, 0.5 m/s forward command, 10 s episodes, fixed terrain seed, 2 environments per (level, type) cell. “Success” is the fraction of the commanded 5 m covered; “falls” is the fraction of episodes terminated before the time limit.

| Terrain level | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| Success %, no disturbance | 79.8 | 81.1 | 77.4 | 68.4 | 76.1 | 67.7 | 65.0 |
| Falls %, no disturbance | 1.2 | 1.2 | 2.5 | 1.2 | 0.0 | 7.4 | 7.2 |
| Falls %, with training disturbances | — | 1.2 | — | 1.2 | — | 3.8 | 4.9 |

With the full training distribution (random heading + domain randomization, 20 s episodes), falls are 3.8% at level 5 and 7.4% at level 7; at levels 9–10 (10 s episodes) they rise to 20–24%. The policy therefore operates comfortably around levels 5–7, consistent with the curriculum equilibrium above.

### Video production

The tour videos are generated by `scripts/record_terrain_tour.py`, which builds a dedicated recording terrain (one square tile per obstacle: 14 m for Roborigo, 20 m for G1, difficulty 0.50), places the robot at the tile center, walks it for 10 s, and writes title cards, labels and a progress bar with a Times-equivalent serif face (Nimbus Roman).

### Reproduction commands

```bash
pip install -e .

# Unitree G1 (40 k iterations)
python scripts/train.py --task FPM-G1-v0 --headless --seed 1

# Roborigo: base terrain, then hard-terrain fine-tune from the 30 k checkpoint
python scripts/train.py --task FPM-Roborigo-v0 --headless --seed 1 --max_iterations 30000
python scripts/train.py --task FPM-Roborigo-Hard-v0 --headless \
  --resume logs/rsl_rl/rg_fpm/<base_run>/model_30000.pt --max_iterations 40000

# Fixed-difficulty evaluation
python scripts/eval_terrain_levels.py --task FPM-Roborigo-Play-v0 \
  --checkpoint logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt \
  --levels 5 7 9 10 --terrain_variant hard --cmd 0.5 --device cuda:1

# Terrain tour video (Roborigo)
python scripts/record_terrain_tour.py --task FPM-Roborigo-Play-v0 \
  --checkpoint logs/rsl_rl/rg_fpm/2026-12-10_11-14-54_hard_ft/model_39999.pt \
  --output demo/videos/roborigo_terrain_tour.mp4 \
  --split_dir demo/videos/roborigo_segments \
  --cmd 0.5 --duration 10 --tile_size 14 --difficulty 0.5 \
  --types pyramid_stairs_inv boxes random_rough hf_pyramid_slope_inv stepping_stones pit \
  --eye_offset -2.2 1.7 0.9 --target_offset 0.4 0.0 0.10
```

### Limitations

- Simulation only; neither the G1 nor the Roborigo policy was validated on hardware in this reproduction.
- Evaluation uses about 80 episodes per level and a fixed terrain seed; a per-terrain-type breakdown is not yet reported.
- The tour videos are local artifacts under `demo/videos/` and are excluded from git.

## Repository structure

```
fpm/
  foot_pred/    FPM model, foothold labels, refitting and training schedule
  mdp/          foothold-gated height scan, rewards, events, commands, symmetry augmentation
  terrains/     training, locomotion validation, corridor validation and Roborigo terrains
  env_cfg.py    training, play and validation environments for the G1
  env_cfg_rg.py Roborigo environments (21 DoF)
  agents/       PPO configuration
  assets/       Unitree G1 (29 DoF) and Roborigo (21 DoF) USD assets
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
demo/           demonstration policy and FPM (not the final trained policy)
docs/assets/    Roborigo showcase GIFs
```

## Citation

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

## License

© 2026 ETH Zurich<br>
Created by: Matthias Heyrman, Chenhao Li, Ioannis Dadiotis, and Marco Hutter<br>
Licensed under the MIT License (see [LICENSE](LICENSE)).

Third-party files keep their original license (see [licenses/dependencies](licenses/dependencies)):

- `fpm/assets/data/G1/` is the Unitree G1 (29 DoF, rev 1.0) model from [unitree_ros](https://github.com/unitreerobotics/unitree_ros), converted to USD, BSD-3-Clause.
