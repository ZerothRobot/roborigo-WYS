import gymnasium as gym

_AGENT = f"{__name__}.agents.rsl_rl_ppo_cfg:FpmPPORunnerCfg"
_RG_AGENT = f"{__name__}.agents.rsl_rl_ppo_cfg:RgPPORunnerCfg"

for task_id, env_cfg in (
    ("FPM-G1-v0", "FpmEnvCfg"),
    ("FPM-G1-Play-v0", "FpmEnvCfg_PLAY"),
    ("FPM-G1-Validate-Locomotion-v0", "FpmLocomotionValidationEnvCfg"),
    ("FPM-G1-Validate-FootPred-v0", "FpmFootPredValidationEnvCfg"),
    ("FPM-G1-Validate-Corridor-v0", "FpmCorridorValidationEnvCfg"),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:{env_cfg}", "rsl_rl_cfg_entry_point": _AGENT},
    )

# Roborigo（21 DoF）：环境在 env_cfg_rg，PPO 在 RgPPORunnerCfg
for task_id, env_cfg in (
    ("FPM-Roborigo-v0", "fpm.env_cfg_rg:RgEnvCfg"),
    ("FPM-Roborigo-Play-v0", "fpm.env_cfg_rg:RgEnvCfg_PLAY"),
    ("FPM-Roborigo-Hard-v0", "fpm.env_cfg_rg:RgEnvCfg_Hard"),
    ("FPM-Roborigo-Hard-Play-v0", "fpm.env_cfg_rg:RgEnvCfg_Hard_PLAY"),
    ("FPM-Roborigo-Validate-Locomotion-v0", "fpm.env_cfg_rg:RgLocomotionValidationEnvCfg"),
    ("FPM-Roborigo-Validate-FootPred-v0", "fpm.env_cfg_rg:RgFootPredValidationEnvCfg"),
    ("FPM-Roborigo-Validate-Corridor-v0", "fpm.env_cfg_rg:RgCorridorValidationEnvCfg"),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": env_cfg, "rsl_rl_cfg_entry_point": _RG_AGENT},
    )
