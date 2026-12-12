import gymnasium as gym

from . import agents

# Whole-body control on rough terrain — THE default Go2 + PiPER-X task.
#
# This id is the one the README trains, so it must be the *best known* recipe, not the historical
# one. It therefore points at the current recipe: the arm-tracking fixes (random arm reset,
# position-dominant reward, standing height above the feet, terrain-relative z) plus the hard
# end-effector tracking constraint that prices a tracking failure the same as a fall.
#
# The base class `Go2PiperXWBCEnvCfg` (wbc_env_cfg.py) is still the upstream/unfixed reference
# implementation that the variants inherit from; it is no longer what this task id runs.
gym.register(
    id="GO2-PIPER-X-WBC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v3_env_cfg:Go2PiperXWBCV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCPPORunnerCfg",
    },
)

gym.register(
    id="GO2-PIPER-X-WBC-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v3_env_cfg:Go2PiperXWBCV3EnvCfg_PLAY",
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

# Explicit aliases for the same recipes (kept so old commands / notes keep working).
# They are identical to GO2-PIPER-X-WBC / -Play above except for the run directory they log to.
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

gym.register(
    id="GO2-PIPER-X-WBC-V3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v3_env_cfg:Go2PiperXWBCV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCV3PPORunnerCfg",
    },
)

gym.register(
    id="GO2-PIPER-X-WBC-V3-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_v3_env_cfg:Go2PiperXWBCV3EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCV3PPORunnerCfg",
    },
)

# The upstream (unfixed) recipe, kept only for reproducing the old measurements.
gym.register(
    id="GO2-PIPER-X-WBC-V1-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:Go2PiperXWBCEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2PiperXWBCPPORunnerCfg",
    },
)
