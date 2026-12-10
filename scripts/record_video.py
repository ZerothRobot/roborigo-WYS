"""录制策略演示视频（单环境、跟随相机、固定速度指令）。

内容：
    加载指定检查点与其 FPM，在训练地形上以固定指令运行策略，用跟随相机逐帧渲染，
    叠加指令与检查点信息后写为 mp4。不修改训练进程，也不写入运行目录以外的位置。

用法：
    python scripts/record_video.py --task FPM-Roborigo-Play-v0 \
        --checkpoint logs/rsl_rl/rg_fpm/<run>/model_10000.pt \
        --output demo/roborigo_10000.mp4 --cmd 0.5 0 0 --num_steps 600
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-G1-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--output", type=str, required=True)
parser.add_argument("--num_steps", type=int, default=600)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--cmd", type=float, nargs=3, default=(0.5, 0.0, 0.0), help="固定的 vx vy wz 指令")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--eye_offset", type=float, nargs=3, default=(1.4, 1.4, 0.8))
parser.add_argument("--target_offset", type=float, nargs=3, default=(0.1, 0.0, 0.15))
parser.add_argument("--max_level", type=int, default=1, help="初始地形等级上限，避免直接落在高台上")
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

import cv2
import gymnasium as gym
import imageio
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_tasks.utils.hydra import hydra_task_config

import fpm  # noqa: F401
from fpm.foot_pred import latest_foot_model
from fpm.vecenv import FiniteRslRlVecEnvWrapper


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    run_dir = os.path.dirname(os.path.abspath(args_cli.checkpoint))
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.terrain.max_init_terrain_level = args_cli.max_level
    env_cfg.commands.base_velocity.debug_vis = False
    # 录制只用 1 个环境：把 PhysX GPU 缓冲压到最小值，否则单实例会占用约 4 GB
    env_cfg.sim.physx.gpu_max_rigid_patch_count = 2**17
    env_cfg.sim.physx.gpu_collision_stack_size = 2**24
    env_cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**20
    env_cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device
    print(f"[INFO] policy {args_cli.checkpoint}\n[INFO] FPM {latest_foot_model(run_dir)}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    env = FiniteRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    robot = u.scene["robot"]
    command = u.command_manager.get_term("base_velocity")

    obs = env.get_observations()
    cmd = torch.tensor(args_cli.cmd, dtype=torch.float32, device=u.device).repeat(u.num_envs, 1)

    eye_offset = np.array(args_cli.eye_offset, dtype=np.float32)
    target_offset = np.array(args_cli.target_offset, dtype=np.float32)

    frames = []
    label = f"{args_cli.task}  {os.path.basename(args_cli.checkpoint)}  " \
            f"cmd=({args_cli.cmd[0]:+.2f}, {args_cli.cmd[1]:+.2f}, {args_cli.cmd[2]:+.2f})"
    for step in range(args_cli.num_steps):
        with torch.inference_mode():
            command.vel_command_b[:] = cmd
            pos = robot.data.root_pos_w[0].cpu().numpy()
            u.sim.set_camera_view(pos + eye_offset, pos + target_offset)
            obs, _, _, _ = env.step(policy(obs))
        img = np.ascontiguousarray(u.render())
        cv2.putText(img, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(img, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
        frames.append(img)
        if (step + 1) % 100 == 0:
            print(f"[INFO] {step + 1}/{args_cli.num_steps} frames")

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.output)), exist_ok=True)
    writer = imageio.get_writer(args_cli.output, fps=50, codec="libx264", quality=8, pixelformat="yuv420p")
    for img in frames:
        writer.append_data(img)
    writer.close()
    print(f"[INFO] wrote {args_cli.output} ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
