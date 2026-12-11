"""导出策略与足点模型为 ONNX / TorchScript。

内容：
    加载指定检查点与其 FPM，导出 policy.pt、policy.onnx、foot_model.onnx 到运行目录的 exported/，
    不进入推理循环，导出后正常退出。

用法：
    python scripts/export_policy.py --task FPM-Roborigo-Hard-Play-v0 \
        --checkpoint logs/rsl_rl/rg_fpm/<run>/model_40000.pt --device cuda:1
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-Roborigo-Hard-Play-v0")
parser.add_argument("--checkpoint", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils.hydra import hydra_task_config

import fpm  # noqa: F401
from fpm.foot_pred import latest_foot_model
from fpm.mdp import current_foot_model_path
from fpm.vecenv import FiniteRslRlVecEnvWrapper


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    run_dir = os.path.dirname(os.path.abspath(args_cli.checkpoint))
    env_cfg.log_dir = run_dir
    env_cfg.load_run_dir = run_dir
    env_cfg.scene.num_envs = 1
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    env = FiniteRslRlVecEnvWrapper(
        gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions
    )
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    obs = env.get_observations()

    export_dir = os.path.join(run_dir, "exported")
    os.makedirs(export_dir, exist_ok=True)
    policy_nn = runner.alg.policy
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")

    foot_model = torch.jit.load(current_foot_model_path(), map_location="cpu").eval()
    torch.onnx.export(
        foot_model,
        obs["system_state"][:1].unsqueeze(1).cpu(),
        os.path.join(export_dir, "foot_model.onnx"),
        export_params=True,
        opset_version=11,
        input_names=["obs"],
        output_names=["pred"],
        dynamic_axes={"obs": {0: "batch_size"}, "pred": {0: "batch_size"}},
    )
    print(f"[INFO] exported to {export_dir}: policy.pt policy.onnx foot_model.onnx")
    print(f"[INFO] FPM {latest_foot_model(run_dir)}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
