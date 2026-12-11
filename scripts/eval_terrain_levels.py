"""在指定地形等级上测策略的摔倒率。

内容：
    固定一组地形等级与地形类型，统计每级的成功率（按指令方向的行进比例）与摔倒率，
    用于判断当前地形难度设置是否低于策略的实际能力上限。

用法：
    python scripts/eval_terrain_levels.py --task FPM-Roborigo-Play-v0 \
        --checkpoint logs/rsl_rl/rg_fpm/<run>/model_30000.pt \
        --levels 5 6 7 8 9 10 --envs_per_cell 3 --device cuda:1
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-Roborigo-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--levels", type=int, nargs="+", default=[5, 6, 7, 8, 9, 10], help="地形等级（1 起）")
parser.add_argument("--envs_per_cell", type=int, default=3, help="每个（等级, 地形类型）组合的环境数")
parser.add_argument("--cmd", type=float, default=0.5, help="固定前进速度 m/s")
parser.add_argument("--num_steps", type=int, default=1100)
parser.add_argument("--episode_length", type=float, default=10.0)
parser.add_argument("--terrain_variant", type=str, default="base", choices=["base", "mid", "hard"])
parser.add_argument("--disturb", action="store_true", help="启用训练期的周期性推扰与常值外扰")
parser.add_argument("--train_like", action="store_true", help="使用训练配置：保留全部域随机化与观测噪声")
parser.add_argument("--min_episode_time", type=float, default=1.0, help="统计时过滤短于该时长的回合（秒）")
parser.add_argument("--reset_xy", type=float, default=None, help="覆写出生点 x/y 随机范围（米）")
parser.add_argument("--terrain_seed", type=int, default=None, help="固定地形随机种子，便于跨检查点对比")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import torch
from common import make_env_and_policy

from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args_cli.train_like:
        # 用训练配置复现训练期的完整扰动：质量/质心/摩擦/增益/关节摩擦随机化 + 观测噪声 + 足点漂移
        from fpm.env_cfg_rg import RgEnvCfg_Hard

        env_cfg = RgEnvCfg_Hard()
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.foothold_scan.params.update(train_fpm=False, force_model=True)
    if args_cli.terrain_seed is not None:
        env_cfg.scene.terrain.terrain_generator.seed = args_cli.terrain_seed
    levels = [l - 1 for l in args_cli.levels]  # 转成 0 基行号
    n_types = int(env_cfg.scene.terrain.terrain_generator.num_cols)
    env_cfg.scene.num_envs = len(levels) * n_types * args_cli.envs_per_cell
    env_cfg.episode_length_s = args_cli.episode_length
    env_cfg.curriculum.terrain_levels = None
    if args_cli.reset_xy is not None:
        env_cfg.events.reset_base.params["pose_range"] = {
            "x": (-args_cli.reset_xy, args_cli.reset_xy),
            "y": (-args_cli.reset_xy, args_cli.reset_xy),
            "yaw": (-3.14159, 3.14159),
        }
    if args_cli.disturb:
        from fpm.env_cfg_rg import RgEnvCfg as _RgTrainCfg

        _train_events = _RgTrainCfg().events
        env_cfg.events.push_robot = _train_events.push_robot
        env_cfg.events.constant_disturbance = _train_events.constant_disturbance
    if args_cli.terrain_variant != "base":
        from fpm.terrains.rg_terrains import RG_TRAINING_TERRAINS_HARD, RG_TRAINING_TERRAINS_MID

        env_cfg.scene.terrain.terrain_generator = (
            RG_TRAINING_TERRAINS_MID if args_cli.terrain_variant == "mid" else RG_TRAINING_TERRAINS_HARD
        )
    env_cfg.scene.terrain.max_init_terrain_level = None
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    env, policy, run_dir = make_env_and_policy(args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device)
    u = env.unwrapped
    terrain = u.scene.terrain
    n = u.num_envs

    per_cell = args_cli.envs_per_cell
    level_of = torch.arange(n, device=u.device) // (n_types * per_cell)
    type_of = (torch.arange(n, device=u.device) % (n_types * per_cell)) // per_cell
    level_ids = torch.tensor(levels, device=u.device)[level_of]

    terrain.terrain_levels = level_ids.long()
    terrain.terrain_types = type_of.long()
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    u.scene.env_origins[:] = terrain.env_origins
    env.reset()

    cmd_val = torch.tensor([args_cli.cmd, 0.0, 0.0], device=u.device).repeat(n, 1)
    command = u.command_manager.get_term("base_velocity")

    dt, ep_len = u.step_dt, u.max_episode_length_s
    dist = torch.zeros(n, device=u.device)
    time = torch.zeros(n, device=u.device)
    obs = env.get_observations()
    episodes = {l: [] for l in args_cli.levels}
    early = {l: 0 for l in args_cli.levels}
    falls = {l: [] for l in args_cli.levels}

    with torch.inference_mode():
        for step in range(args_cli.num_steps):
            command.vel_command_b[:] = cmd_val
            obs, _, dones, _ = env.step(policy(obs))
            vel_b = u.scene["robot"].data.root_lin_vel_b[:, :2]
            dist += vel_b[:, 0] * dt
            time += dt
            for i in dones.nonzero(as_tuple=False).squeeze(-1).tolist():
                lvl = args_cli.levels[level_of[i].item()]
                t_ep = time[i].item()
                is_fall = t_ep < ep_len - 2 * dt
                if t_ep >= args_cli.min_episode_time:  # 可过滤出生即终止的样本
                    episodes[lvl].append(min(1.0, max(0.0, dist[i].item() / (args_cli.cmd * ep_len))))
                    falls[lvl].append(is_fall)
                if is_fall and t_ep < 1.0:
                    early[lvl] += 1
            done_mask = dones.bool()
            dist[done_mask] = 0.0
            time[done_mask] = 0.0
            if (step + 1) % 200 == 0:
                print(f"[INFO] step {step + 1}/{args_cli.num_steps}")

    print(f"\n{'level':<8}{'success %':>10}{'falls %':>9}{'early_falls':>12}{'n':>7}")
    for lvl in args_cli.levels:
        acc, fl = episodes[lvl], falls[lvl]
        k = len(acc)
        s = 100 * sum(acc) / k if k else float("nan")
        f = 100 * sum(fl) / k if k else float("nan")
        print(f"{lvl:<8}{s:>10.1f}{f:>9.1f}{early[lvl]:>12}{k:>7}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
