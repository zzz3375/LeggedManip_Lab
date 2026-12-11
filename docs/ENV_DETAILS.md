# Environment Details

- **Control frequency**: 50 Hz (simulation dt = 0.005s, decimation = 4)
- **Action space**: Joint position targets for all leg + arm joints
- **Observation space**: Proprioceptive (joint states, base velocity, projected gravity, terrain height scans on terrain tasks) with history length of 3
- **Commands**: End-effector pose tracking + base velocity commands

---

## Task Variants

Every platform registers the `Flat` and `WBC` tasks. The Go2 + PiPER-X platform is the exception: it
registers a single task, the WBC task trained on the rough terrain with the deployment observation
layout (see [Terrain Tasks](#terrain-tasks)).

| Task family | Registered ids |
|-------------|----------------|
| WBC (rough terrain) | `GO2-PIPER-X-WBC`, `GO2-PIPER-X-WBC-Play` |

---

## Terrain Tasks

The terrain is enabled by calling `configure_rough_terrain()` from `terrain_env_cfgs.py` in the
`__post_init__` of the platform config. The helper mutates an already initialised configuration and
applies:

| Aspect | Value for `GO2-PIPER-X-WBC` |
|--------|-----------------------------|
| Ground | Generated terrain grid (`terrain_type="generator"`) |
| Observation | No terrain term: the policy stays at 210 = 70 × 3 for deployment parity |
| Base height reward | Disabled (`track_base_height_exp = None`): a world-frame target would penalise climbing |
| `flat_orientation_l2` | `-0.4` |
| Curriculum | + `terrain_levels` |
| Terminations | + `terrain_out_of_bounds` |

### Terrain generation

`terrain_cfg.py` builds the terrain generator configurations. Each sub-terrain is 8 m × 8 m and the
grid row index is the difficulty level, which the terrain curriculum exploits:

- **Rough** — 10 × 10 grid, difficulty 0→1: pyramid stairs (4–18 cm), inverted pyramid stairs,
  single-flight straight stairs (4–16 cm), random boxes, random uniform bumps, and trapezoid slopes.
  This is the mix used by `GO2-PIPER-X-WBC`.

The custom `straight_stairs` sub-terrain lives in `mdp/terrains.py`. It builds a staircase that
descends symmetrically along ±x from a central landing, sitting on a solid slab so the surrounding
floor is flat. Step height follows the terrain difficulty; the staircase is narrower than the
sub-terrain so the robot can also walk around it.

---

## Project Structure

```
LeggedManip_Lab/
├── scripts/
│   ├── rsl_rl/
│   │   ├── train.py                     # Training entry point (RSL-RL PPO)
│   │   ├── play.py                      # Inference / policy evaluation
│   │   └── cli_args.py                  # CLI argument definitions
│   ├── list_envs.py                     # List all registered Gym environments
│   ├── check_terrain.py                 # Print terrain / observation layout of a task
│   ├── zero_agent.py                    # Zero-action agent for debugging
│   ├── random_agent.py                  # Random-action agent for debugging
├── source/LeggedManip_Lab/
│   ├── config/extension.toml            # Isaac Sim extension metadata
│   ├── setup.py                         # Package install script
│   └── LeggedManip_Lab/
│       ├── assets/                      # Robot model files (USD + articulation configs)
│       │   ├── go2_arx5/                #   Unitree Go2 + ARX5 arm
│       │   ├── go2_piper/               #   Unitree Go2 + AgileX Piper arm
│       │   ├── go2_piper_x/             #   Unitree Go2 + AgileX PiPER-X arm (spherical wrist)
│       │   ├── go1_arx5/                #   Unitree Go1 + ARX5 arm
│       │   ├── go1_wx250s/              #   Unitree Go1 + WX250S arm
│       │   ├── b2_z1/                   #   Unitree B2 + Z1 arm
│       │   ├── b1_z1/                   #   Unitree B1 + Z1 arm
│       │   └── ago_z1/                  #   Aliengo + Z1 arm
│       └── tasks/manager_based/leggedmanip_lab/
│           ├── leggedmanip_lab_env_cfg.py   # Core env config (scene, MDP, curriculum)
│           ├── terrain_cfg.py                # Rough / stairs terrain generator configs
│           ├── terrain_env_cfgs.py           # Turn a flat config into a terrain config
│           ├── mdp/
│           │   ├── rewards.py               # ~25 reward function implementations
│           │   ├── observations.py          # Observation term implementations
│           │   ├── events.py                # Domain randomization events
│           │   ├── curriculums.py           # Curriculum learning (terrain, velocity, pose)
│           │   ├── terrains.py              # Custom sub-terrain generators (straight stairs)
│           │   ├── pose_command_wbc.py      # WBC end-effector pose command generator
│           │   └── cfg/command_cfg.py       # Command configuration dataclasses
│           └── config/                      # Per-robot Gym registration + env variants
│               ├── go2_arx5/                #   flat_env_cfg / wbc_env_cfg
│               ├── go2_piper/
│               ├── go2_piper_x/             #   wbc_env_cfg.py (WBC on rough terrain)
│               ├── go1_arx5/
│               ├── go1_wx250s/
│               ├── b2_z1/
│               ├── b1_z1/
│               └── ago_z1/
└── mujoco/deploy/deploy_mujoco/         # MuJoCo deployment scripts per platform
    ├── go2_arx5/
    ├── go2_piper/
    ├── go1_arx5/
    ├── go1_wx250s/
    ├── b2_z1/
    ├── ago_z1/
    └── keyboard_controller.py           # Keyboard teleoperation for MuJoCo
```

## Key Files

| File | Description |
|------|-------------|
| `scripts/rsl_rl/train.py` | Training entry point. Supports `--task`, `--num_envs`, `--headless`, `--max_iterations`, `--experiment_name`, `--run_name`, `--resume`, `--video`. |
| `scripts/rsl_rl/play.py` | Inference entry point. Loads a checkpoint and exports to JIT/ONNX. |
| `scripts/check_terrain.py` | Prints the terrain grid, sub-terrain mix, curriculum levels and observation layout of a task, then steps it with zero actions. |
| `leggedmanip_lab_env_cfg.py` | Central environment configuration. Defines scene setup, observation space, action space, reward terms, termination conditions, domain randomization, and curriculum learning. All per-platform configs inherit from this. |
| `terrain_cfg.py` | Terrain generator configurations. Provides `rough_terrains_cfg()`, `stairs_terrains_cfg()` and the shared `make_terrain_cfg()` importer factory. |
| `terrain_env_cfgs.py` | `configure_rough_terrain()` / `configure_stairs_terrain()`: mutate a flat config into a terrain config (ground, height scan, height reward, curriculum, terminations). |
| `mdp/rewards.py` | All reward function implementations — end-effector tracking, velocity tracking, joint penalties, gait symmetry, foot clearance, etc. |
| `mdp/observations.py` | Observation terms including joint states, base velocity, projected gravity, height scans, and history stacking. |
| `mdp/terrains.py` | Custom terrain generators, currently the `straight_stairs` single-flight staircase with a top landing. |
| `mdp/curriculums.py` | Curriculum learning logic that progressively expands command ranges (velocity, pose) and terrain difficulty based on training performance. |
| `mdp/events.py` | Domain randomization — physics materials, mass, center of mass, actuator gains, inertia, and push events. |
| `config/{robot}/` | Each robot has two env configs (`flat_env_cfg.py`, `wbc_env_cfg.py`) and a PPO agent config (`agents/rsl_rl_ppo_cfg.py`). They inherit from the core `LeggedManipLabEnvCfg` and override robot-specific settings. Go2 + PiPER-X ships only `wbc_env_cfg.py` (WBC on rough terrain, deployable 210-dim observation). |
| `assets/{robot}/` | USD articulation files and Python articulation configs defining joint limits, actuator parameters, and collision geometry for each robot. |
