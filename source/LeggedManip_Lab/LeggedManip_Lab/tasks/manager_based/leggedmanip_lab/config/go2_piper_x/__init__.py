import gymnasium as gym

from . import agents

# Whole-body control on rough terrain (the only Go2 + PiPER-X task)
gym.register(
    id="GO2-PIPER-X-WBC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:Go2PiperXWBCEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCPPORunnerCfg",
    },
)

gym.register(
    id="GO2-PIPER-X-WBC-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:Go2PiperXWBCEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCPPORunnerCfg",
    },
)

# Diagnostic / focused standing end-effector tracking variant
gym.register(
    id="GO2-PIPER-X-STAND",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:Go2PiperXStandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXStandPPORunnerCfg",
    },
)

# Rough-terrain WBC with the end-effector tracking fixes
gym.register(
    id="GO2-PIPER-X-WBC-V2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v2_env_cfg:Go2PiperXWBCV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCV2PPORunnerCfg",
    },
)

gym.register(
    id="GO2-PIPER-X-WBC-V2-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v2_env_cfg:Go2PiperXWBCV2EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCV2PPORunnerCfg",
    },
)
