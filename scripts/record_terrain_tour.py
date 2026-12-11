"""录制多地形巡览视频：逐段切换障碍类型，机器人每段连续行走 10 s。

内容：
    为录制单独生成一行方形地形瓦片，每种障碍一列；每段把机器人放到该瓦片中心，沿 +x 直线
    行走固定时长，段间插入标题卡。相机后上方跟随，画面采用衬线字体与极简标注。
    逐帧流式写入 mp4，可同时输出分段素材。

用法：
    python scripts/record_terrain_tour.py --task FPM-Roborigo-Play-v0 \
        --checkpoint logs/rsl_rl/rg_fpm/<run>/model_39999.pt \
        --output demo/videos/roborigo_terrain_tour.mp4 \
        --cmd 0.5 --duration 10 --tile_size 14 --level 5
"""

import argparse
import copy
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-Roborigo-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--split_dir", type=str, default=None, help="同时输出逐段 mp4 到该目录")
parser.add_argument("--robot_name", type=str, default=None, help="标题卡上的机器人名称")
parser.add_argument("--cmd", type=float, default=0.5, help="前进速度 m/s")
parser.add_argument("--duration", type=float, default=10.0, help="每段连续行走时长 s")
parser.add_argument("--distance", type=float, default=None, help="每段行走距离 m（给出时覆盖 duration）")
parser.add_argument("--tile_size", type=float, default=14.0, help="录制地形瓦片边长 m（方形）")
parser.add_argument("--difficulty", type=float, default=0.5, help="录制地形难度 0-1")
parser.add_argument("--level", type=int, default=5, help="兼容参数，仅用于标签展示")
parser.add_argument("--warmup", type=int, default=25, help="每段开录前的稳定步数")
parser.add_argument("--types", type=str, nargs="*", default=None, help="要展示的子地形名，默认自动选取")
parser.add_argument("--render_every", type=int, default=2, help="每 N 个仿真步渲染一帧")
parser.add_argument("--fps", type=int, default=25, help="输出视频帧率")
parser.add_argument("--eye_offset", type=float, nargs=3, default=(-2.2, 1.7, 0.9))
parser.add_argument("--target_offset", type=float, nargs=3, default=(0.4, 0.0, 0.10))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import carb  # noqa: E402

# 视口渲染分辨率：默认 1280x720，显存紧张时可调小
_settings = carb.settings.get_settings()
_settings.set("/app/window/width", int(os.environ.get("REC_W", "1280")))
_settings.set("/app/window/height", int(os.environ.get("REC_H", "720")))

import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import fpm  # noqa: F401,E402
from fpm.foot_pred import latest_foot_model  # noqa: E402
from fpm.vecenv import FiniteRslRlVecEnvWrapper  # noqa: E402

DEFAULT_TYPES = [
    "pyramid_stairs_inv",
    "boxes",
    "random_rough",
    "hf_pyramid_slope_inv",
    "stepping_stones",
    "pit",
]

DISPLAY_NAMES = {
    "pyramid_stairs": "Pyramid stairs",
    "pyramid_stairs_inv": "Staircase",
    "boxes": "Random boxes",
    "random_rough": "Rough ground",
    "hf_pyramid_slope": "Downhill slope",
    "hf_pyramid_slope_inv": "Slope",
    "stepping_stones": "Stepping stones",
    "pit": "Pit and gap",
    "flat": "Flat ground",
}

# Nimbus Roman 为 Times 的开源等价字体，版式接近论文插图
FONT_DIR = "/usr/share/fonts/opentype/urw-base35"
_FONTS = {}
INK = (243, 243, 243)
MUTED = (188, 188, 188)
ACCENT = (196, 158, 74)


def serif(size: int, bold: bool = False, italic: bool = False):
    key = (size, bold, italic)
    if key not in _FONTS:
        suffix = "BoldItalic" if bold and italic else "Bold" if bold else "Italic" if italic else "Regular"
        _FONTS[key] = ImageFont.truetype(os.path.join(FONT_DIR, f"NimbusRoman-{suffix}.otf"), size)
    return _FONTS[key]


def draw_centered(draw, text, font, y, fill, width):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((width - (right - left)) // 2 - left, y), text, font=font, fill=fill)


def title_card(kicker, title, subtitle, width, height, frames):
    """论文插图式标题卡：细分隔线 + 小号大写引题 + 大号衬线标题 + 斜体副题。"""
    img = Image.new("RGB", (width, height), (16, 16, 16))
    draw = ImageDraw.Draw(img)
    center = height // 2
    draw.line([(width // 2 - 230, center - 118), (width // 2 + 230, center - 118)], fill=(78, 78, 78), width=1)
    draw_centered(draw, kicker.upper(), serif(19), center - 96, (146, 146, 146), width)
    draw_centered(draw, title, serif(64, bold=True), center - 58, INK, width)
    draw_centered(draw, subtitle, serif(25, italic=True), center + 40, MUTED, width)
    draw.line([(width // 2 - 230, center + 96), (width // 2 + 230, center + 96)], fill=(52, 52, 52), width=1)
    frame = np.asarray(img)
    return [frame.copy() for _ in range(max(1, int(frames)))]


def overlay_frame(img, title, subtitle, progress):
    """左上角标题带与底部细进度线；衬线字体，低饱和度。"""
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    draw.rectangle([0, 0, pil.width, 76], fill=(0, 0, 0, 96))
    draw.text((26, 10), title, font=serif(28), fill=INK)
    draw.text((26, 45), subtitle, font=serif(19), fill=(206, 206, 206))
    y = pil.height - 15
    draw.line([(26, y), (pil.width - 26, y)], fill=(255, 255, 255, 55), width=2)
    draw.line([(26, y), (26 + int((pil.width - 52) * min(1.0, progress)), y)], fill=ACCENT + (235,), width=2)
    return np.asarray(pil)


def column_types(gen_cfg):
    """按生成器的比例规则还原“列 → 子地形名”的映射。"""
    proportions = np.array([c.proportion for c in gen_cfg.sub_terrains.values()], dtype=float)
    proportions /= proportions.sum()
    cumulative = np.cumsum(proportions)
    names = list(gen_cfg.sub_terrains.keys())
    mapping = []
    for index in range(gen_cfg.num_cols):
        idx = int(np.min(np.where(index / gen_cfg.num_cols + 0.001 < cumulative)[0]))
        mapping.append(names[idx])
    return mapping


def build_tour_terrain(gen_cfg, names, tile_size, difficulty):
    """为录制生成一行方形瓦片：每种障碍占一列，固定难度，边长足以连续行走 10 s。"""
    cfg = copy.deepcopy(gen_cfg)
    cfg.size = (float(tile_size), float(tile_size))
    cfg.num_rows = 1
    cfg.num_cols = len(names)
    cfg.border_width = 0.0
    cfg.difficulty_range = (float(difficulty), float(difficulty))
    cfg.seed = 20261211
    cfg.use_cache = False
    cfg.sub_terrains = {}
    for name in names:
        sub = copy.deepcopy(gen_cfg.sub_terrains[name])
        sub.proportion = 1.0 / len(names)
        cfg.sub_terrains[name] = sub
    return cfg


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    run_dir = os.path.dirname(os.path.abspath(args_cli.checkpoint))
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = 300.0
    env_cfg.curriculum.terrain_levels = None
    env_cfg.commands.base_velocity.debug_vis = False
    # 单环境录制时禁用随机站立/转向环境，避免整段指令被置零
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.rel_turning_envs = 0.0
    env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)

    # 录制专用地形：替换训练地形，保证每段有足够长度
    wanted = args_cli.types or DEFAULT_TYPES
    base_gen = env_cfg.scene.terrain.terrain_generator
    available = [name for name in wanted if name in base_gen.sub_terrains]
    if not available:
        raise RuntimeError(f"none of the requested terrain types exist: {wanted}")
    env_cfg.scene.terrain.terrain_generator = build_tour_terrain(
        base_gen, available, args_cli.tile_size, args_cli.difficulty
    )

    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    print(f"[INFO] policy {args_cli.checkpoint}\n[INFO] FPM {latest_foot_model(run_dir)}")

    env = FiniteRslRlVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array"), clip_actions=agent_cfg.clip_actions
    )
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    robot = u.scene["robot"]
    terrain = u.scene.terrain
    gen_cfg = terrain.cfg.terrain_generator
    mapping = column_types(gen_cfg)

    segments = []
    for name in available:
        cols = [i for i, n in enumerate(mapping) if n == name]
        if cols:
            segments.append((name, cols[0]))
    print(f"[INFO] segments: {[(s[0], s[1]) for s in segments]}")
    print(f"[INFO] tour terrain: {gen_cfg.num_cols} x {gen_cfg.num_rows} tiles, "
          f"{gen_cfg.size[0]:.1f} m square, difficulty {args_cli.difficulty:.2f}")

    level = 0
    step_dt = float(u.step_dt)
    if args_cli.distance is not None:
        duration = args_cli.distance / args_cli.cmd
    else:
        duration = args_cli.duration
    seg_steps = max(1, int(round(duration / step_dt)))
    distance = args_cli.cmd * seg_steps * step_dt
    render_every = max(1, args_cli.render_every)
    print(f"[INFO] {seg_steps} steps/segment ({seg_steps * step_dt:.2f} s, {distance:.2f} m), "
          f"render every {render_every} steps at {args_cli.fps} fps")

    cmd = torch.tensor([args_cli.cmd, 0.0, 0.0], device=u.device).repeat(1, 1)
    command = u.command_manager.get_term("base_velocity")
    eye_offset = np.array(args_cli.eye_offset, dtype=np.float32)
    target_offset = np.array(args_cli.target_offset, dtype=np.float32)
    init_z = float(env_cfg.scene.robot.init_state.pos[2])
    robot_name = args_cli.robot_name or args_cli.task

    def place_at(origin):
        pos = torch.tensor(
            [[origin[0], origin[1], float(origin[2]) + init_z, 1.0, 0.0, 0.0, 0.0]],
            device=u.device,
        )
        idx = torch.tensor([0], device=u.device)
        robot.write_root_pose_to_sim(pos, env_ids=idx)
        robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=u.device), env_ids=idx)
        robot.write_joint_state_to_sim(
            robot.data.default_joint_pos[0:1].clone(),
            torch.zeros(1, robot.num_joints, device=u.device),
            env_ids=idx,
        )

    def follow_camera():
        pos = robot.data.root_pos_w[0].cpu().numpy()
        u.sim.set_camera_view(pos + eye_offset, pos + target_offset)

    def make_writer(path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return imageio.get_writer(path, fps=args_cli.fps, codec="libx264", quality=8, pixelformat="yuv420p")

    # 取一帧确定渲染尺寸
    height, width = np.ascontiguousarray(u.render()).shape[:2]
    segment_card_frames = int(0.6 * args_cli.fps)

    main_writer = make_writer(args_cli.output)
    for card in title_card(
        "Multi-terrain locomotion tour",
        robot_name,
        f"{len(segments)} obstacle types  |  {duration:.0f} s per segment  |  "
        f"command {args_cli.cmd:.2f} m/s",
        width, height, int(1.2 * args_cli.fps),
    ):
        main_writer.append_data(card)

    total_moved = 0.0
    for seg_idx, (name, col) in enumerate(segments):
        terrain.terrain_levels = torch.tensor([level], device=u.device)
        terrain.terrain_types = torch.tensor([col], device=u.device)
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        u.scene.env_origins[:] = terrain.env_origins
        env.reset()
        origin = terrain.env_origins[0].cpu().numpy().copy()
        place_at(origin)
        command.is_standing_env[:] = False
        command.vel_command_b[:] = cmd
        obs = env.get_observations()

        # 开录前先稳定 warmup 步，并让相机跟上
        for _ in range(args_cli.warmup):
            with torch.no_grad():
                command.vel_command_b[:] = cmd
                follow_camera()
                obs, _, dones, _ = env.step(policy(obs))
            if dones[0].item():
                place_at(origin)
                obs = env.get_observations()

        command.vel_command_b[:] = cmd
        obs = env.get_observations()
        start_xy = robot.data.root_pos_w[0, :2].clone()

        split_writer = None
        if args_cli.split_dir:
            split_writer = make_writer(os.path.join(args_cli.split_dir, f"{seg_idx + 1:02d}_{name}.mp4"))
        for card in title_card(
            f"Obstacle {seg_idx + 1} of {len(segments)}",
            DISPLAY_NAMES.get(name, name),
            f"{duration:.0f} s  |  {args_cli.cmd:.2f} m/s  |  {distance:.1f} m  |  "
            f"difficulty {args_cli.difficulty:.2f}",
            width, height, segment_card_frames,
        ):
            main_writer.append_data(card)
            if split_writer is not None:
                split_writer.append_data(card)

        frames_out = 0
        fell = 0
        settle = 0
        for step in range(seg_steps):
            with torch.no_grad():
                command.vel_command_b[:] = cmd
                follow_camera()
                obs, _, dones, _ = env.step(policy(obs))
            if dones[0].item():
                fell += 1
                place_at(origin)
                obs = env.get_observations()
                settle = 8
            if settle > 0:
                settle -= 1
                continue
            if step % render_every != 0:
                continue
            img = np.ascontiguousarray(u.render())
            title = f"{DISPLAY_NAMES.get(name, name)}"
            subtitle = f"obstacle {seg_idx + 1}/{len(segments)}  |  {args_cli.cmd:.2f} m/s  |  " \
                       f"{duration:.0f} s  |  difficulty {args_cli.difficulty:.2f}"
            img = overlay_frame(img, title, subtitle, (step + 1) / seg_steps)
            main_writer.append_data(img)
            if split_writer is not None:
                split_writer.append_data(img)
            frames_out += 1
        moved = float(torch.linalg.norm(robot.data.root_pos_w[0, :2] - start_xy))
        total_moved += moved
        print(f"[INFO] {name} done: resets={fell}, frames={frames_out}, moved={moved:.2f} m")
        if split_writer is not None:
            split_writer.close()

    for card in title_card(
        "Tour complete",
        robot_name,
        f"{len(segments)} obstacle types  |  {total_moved:.1f} m walked  |  "
        f"{duration:.0f} s per segment",
        width, height, int(1.2 * args_cli.fps),
    ):
        main_writer.append_data(card)
    main_writer.close()
    print(f"[INFO] wrote {args_cli.output}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
