<p align="center">
  <img src="docs/imgs/readme_logo.png" alt="LeggedManip Lab" width="600">
</p>

# LeggedManip Lab

[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-blue.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-main%20branch-blue.svg)](https://github.com/isaac-sim/IsaacLab/tree/main)
[![RSL-RL](https://img.shields.io/badge/rsl--rl--lib-%3E%3D5.0.1-blue.svg)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2.7-orange.svg?logo=mujoco)](https://mujoco.org/)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

[English](README.md) | [中文](README_CN.md)


**A Reinforcement Learning (RL) framework for legged robots with manipulator arms**

Legged robots with manipulation arms present unique challenges — coordinating locomotion and dexterous manipulation simultaneously. LeggedManip Lab addresses this by providing a unified RL training framework built on Isaac Lab, supporting whole-body locomotion-manipulation policy training and deployment across 7 robot platforms, including Flat and Whole-Body Control (WBC) training modes.

<div align="center">

| <div align="center"> Isaac Lab </div> | <div align="center">  Mujoco </div> |  <div align="center"> Physical </div> |
|--- | --- | --- |
| <img src="docs/videos/isaaclab.gif" width="240px"> | <img src="docs/videos/mujoco.gif" width="240px"> | <img src="docs/videos/real.gif" width="240px"> |

</div>

---

## Supported Robots

| Platform | Legged Robot | Arm | Screenshot |
|----------|:-----------:|:---:|:----:|
| AGO-Z1 | Unitree Aliengo | Unitree Z1 | <img src="./docs/imgs/ago_z1.png" alt="ago_z1" width="75"> |
| B1-Z1 | Unitree B1 | Unitree Z1 | <img src="./docs/imgs/b1_z1.png" alt="b1_z1" width="75"> |
| B2-Z1 | Unitree B2 | Unitree Z1 | <img src="./docs/imgs/b2_z1.png" alt="b2_z1" width="75"> |
| GO1-ARX5 | Unitree Go1 | ARX-X5 | <img src="./docs/imgs/go1_arx5.png" alt="go1_arx5" width="75"> |
| GO1-WX250S | Unitree Go1 | WX250S | <img src="./docs/imgs/go1_wx250s.png" alt="go1_wx250s" width="75"> |
| GO2-ARX5 | Unitree Go2 | ARX-X5 | <img src="./docs/imgs/go2_arx5.png" alt="go2_arx5" width="75"> |
| GO2-PIPER | Unitree Go2 | Agilex Piper | <img src="./docs/imgs/go2_piper.png" alt="go2_piper" width="75"> |
| GO2-PIPER-X | Unitree Go2 | Agilex PiPER-X | <img src="./docs/imgs/go2_piper.png" alt="go2_piper_x" width="75"> |
| ... | ... | ... | ... |

Each platform supports the following **2** training modes:

- **Flat** — Locomotion + manipulation on flat terrain
- **WBC** — Whole-body control with end-effector pose tracking in a mixed frame

The Go2 + AgileX PiPER-X platform additionally supports terrain training:

- **Stairs** — Simple staircases (low steps, ascending and descending)
- **Rough** — Mixed rough terrain (stairs, boxes, bumps and slopes) with a terrain curriculum

See [Terrain Training](#terrain-training-go2--piper-x) for the task ids and the terrain setup.

---

## Roadmap

| Feature | Status |
|---------|--------|
| Flat terrain | ✅ Released |
| Whole-body control (WBC) | ✅ Released |
| Rough terrain & stairs | ✅ Released (Go2 + PiPER-X) |
| Sim-to-Sim transfer | ✅ Released |
| Sim-to-Real transfer | 🔜 Coming Soon |

---

## Installation

### Prerequisites

- Install Isaac Lab by following the [official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda installation as it simplifies calling Python scripts from the terminal.

> [!IMPORTANT]
> This repository currently targets the Isaac Lab `main` branch with the newer RSL-RL config API.
> Please do **not** use the Isaac Lab `v2.3.2` release tag, since it depends on `rsl-rl-lib==3.1.2` and is incompatible with the current agent configs.
>
> Required:
> - Isaac Sim: `5.1.0`
> - Isaac Lab: `main` branch
> - rsl-rl-lib: `>=5.0.1`
> - Python: `3.11`

**[Recommended one-click install](https://docs.robotsfan.com/isaaclab/source/setup/oneclick_installation.html)**:

```bash
wget -O install_isaaclab.sh https://docs.robotsfan.com/install_isaaclab.sh && bash install_isaaclab.sh
```

After installation, please verify the installed RSL-RL version:

```bash
python -m pip show rsl-rl-lib
```

The version should be `5.0.1` or newer. If it shows `3.1.2`, you are likely using the Isaac Lab `v2.3.2` release tag, which is not compatible with this repository.

### Install LeggedManip Lab

- Clone this repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

```bash
cd LeggedManip_Lab
python -m pip install -e source/LeggedManip_Lab
```

### Install Dependencies

- Install the additional Python dependencies for MuJoCo deployment and utilities:

```bash
pip install -r requirements.txt
```

---

## Quick Start

### List Available Environments

```bash
python scripts/list_envs.py
```

### Training

Train a policy with RSL-RL PPO:

```bash
# Flat terrain training
python scripts/rsl_rl/train.py --task GO2-PIPER-Flat --num_envs 4096 --headless --max_iterations 5000

# Whole-body control training
python scripts/rsl_rl/train.py --task GO2-PIPER-WBC --num_envs 4096 --headless --max_iterations 5000
```

The same commands work for every registered platform by swapping the `--task` id. For the Go2 + AgileX PiPER-X platform (spherical wrist, see [Supported Robots](#supported-robots)):

```bash
# Whole-body control on rough terrain (end-effector pose + base velocity)
python scripts/rsl_rl/train.py --task GO2-PIPER-X-WBC --num_envs 4096  --max_iterations 5000 --headless
```

> **Go2 + PiPER-X task.** The platform registers a single task family, `GO2-PIPER-X-WBC` (+
> `GO2-PIPER-X-WBC-Play`): whole-body control trained on the procedural rough terrain. The policy uses
> the **deployment observation layout — 210 = 70 × 3 historical frames, no terrain height scan** — and
> an **18-dimensional action** (12 leg joints + 6 arm joints), so the MuJoCo / real-robot pipeline in
> `mujoco/deploy` can run it unchanged. The end-effector pose command is the WBC one
> ([pose_command_wbc.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/mdp/pose_command_wbc.py)):
> the position is sampled in the `link0` frame (z in the world frame) and the commanded orientation is
> *derived from the target direction* instead of being sampled independently; the matching reward is
> `position_command_error_exp` (position `4.5`, orientation `-4.0`).
>
> ```bash
> python scripts/rsl_rl/play.py --task GO2-PIPER-X-WBC-Play --headless
> ```

### Play / Inference

```bash
python scripts/rsl_rl/play.py --task GO2-PIPER-Flat --headless
```

### Debug

```bash
python scripts/zero_agent.py --task GO2-PIPER-Flat    # Zero-action agent
python scripts/random_agent.py --task GO2-PIPER-Flat  # Random-action agent
```

---

## Rough-Terrain WBC (Go2 + PiPER-X)

`GO2-PIPER-X-WBC` is the only Go2 + PiPER-X task: whole-body control (end-effector pose + base
velocity) trained on the procedural rough terrain, with the terrain curriculum.

| Task id | Terrain | Step heights | Curriculum levels |
|---------|---------|--------------|-------------------|
| `GO2-PIPER-X-WBC` | Stairs, boxes, random bumps and slopes | 4–18 cm | 10 |
| `GO2-PIPER-X-WBC-Play` | Evaluation variant (50 envs, full command ranges, spawns anywhere) | — | — |

**`GO2-PIPER-X-WBC` runs the current recipe**, which includes the arm-tracking fixes and the hard
end-effector tracking constraint described below. The task id is what the training commands above use,
so it always resolves to the best known configuration rather than keeping a historical one. The
unmodified upstream recipe is still available as `wbc_env_cfg.py:Go2PiperXWBCEnvCfg` (and the
`GO2-PIPER-X-WBC-V1-Play` evaluation id) for reproducing the old measurements.

| Alias | What it is |
|-------|-------------|
| `GO2-PIPER-X-WBC-V2` / `-Play` | The recipe **without** the tracking constraint: arm-tracking fixes only (random arm reset, position-dominant reward, standing height above the feet, terrain-relative `z` command). Useful as a warm start. |
| `GO2-PIPER-X-WBC-V3` / `-Play` | Identical to `GO2-PIPER-X-WBC`; kept so the variant names in the docs keep working. Logs to a separate run directory. |

What the current recipe fixes, and why:

- **Arm tracking.** The upstream recipe rewarded "survive" more than "reach": in run
  `2026-12-12_13-54-13` (which is the *upstream* recipe — its hydra config records
  `config_name: GO2-PIPER-X-WBC`, before this change) the end-effector position error grew from 0.55 m
  to 0.86 m while the time-out termination rate rose to 0.83, and falling was the only hard failure, so
  holding the arm up as a counterweight was optimal. Missing the target had no failure semantics at all
  and no termination penalty was configured.
- **Hard tracking constraint** (`mdp.EndEffectorPoseTrackingOutOfTolerance`): staying outside the pose
  tolerance for more than 2 s terminates the episode, and a single `termination_penalty` charges a fall,
  a tip-over and a tracking failure the same amount. A deadband penalty supplies the gradient the
  exponential kernel lacks far from the target, and a tolerance curriculum tightens the radius as
  tracking improves.
- **From-scratch safety.** Because this id is trained from scratch, the constraint is warmed up
  (`warmup_time_s = 400 s` of global simulated time ≈ 830 iterations) and starts at a loose 0.40 m
  radius; without that, a fresh policy dies after 2 s every episode and never bootstraps. The
  tolerance curriculum that tightens the radius is rate limited (one step per 1000 global env steps),
  because tightening on every reset step otherwise collapses the radius to its floor within a handful
  of iterations. All of these are settings in
  [wbc_v3_env_cfg.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/go2_piper_x/wbc_v3_env_cfg.py),
  whose comments document each knob and the measurements behind it.

Verify the wiring without training:

```bash
scripts\run_env.bat scripts\check_ee_tracking_termination.py --num_envs 8 --headless
```

The terrain is configured by `configure_rough_terrain()` in
[terrain_env_cfgs.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/terrain_env_cfgs.py),
called from the platform config
[wbc_env_cfg.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/go2_piper_x/wbc_env_cfg.py).
Why the task looks the way it does:

- **Terrain** — the plane is replaced by a procedurally generated terrain
  ([terrain_cfg.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/terrain_cfg.py)).
  Sub-terrains are 8 m × 8 m; the grid row index is the difficulty level.
- **Terrain curriculum** — `terrain_levels` moves a robot up one row when it walks at least half a
  sub-terrain length, and down one row when it covers less than half the commanded distance. At
  reset, environments spawn on the easy rows only (`max_init_terrain_level=2`).
- **No height scan → 210-dim policy** — `configure_rough_terrain(use_height_scan=False)` keeps the
  deployment observation layout (no terrain term). The policy is blind to the terrain but runs on the
  real robot unchanged; a 63-ray height scan would make it 399-dim and require synthesizing the scan
  on hardware.
- **No base-height reward** — without a terrain estimate a world-frame height target would penalise
  climbing, so `track_base_height_exp` is removed. If the robot crouches during training, add a
  terrain-relative estimate (e.g. from the foot positions) rather than the world-frame term.
- **Orientation penalty** — `flat_orientation_l2` is relaxed from `-1.0` to `-0.4` so the torso may
  pitch while climbing.
- **Terminations** — `terrain_out_of_bounds` ends the episode at the terrain border, in addition to
  the existing base-contact and bad-orientation terms.

Resume a previous run of this task with `--resume --load_run <run> --checkpoint <model_*.pt>`; the
input/output layout is unchanged between runs.

### The simple stairs terrain

`straight_stairs`
([mdp/terrains.py](source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/mdp/terrains.py))
is a custom sub-terrain: a single-flight staircase of `num_steps` treads descending symmetrically
along ±x from a flat landing at the centre, sitting on a solid slab. The step height is interpolated
by the terrain difficulty, and the staircase is narrower than the sub-terrain so flat gutters remain
beside it. Robots spawn on the landing.

### Inspecting the task

```bash
python scripts/check_terrain.py --task GO2-PIPER-X-WBC --num_envs 8 --headless
```

The script prints the terrain grid, the sub-terrain mix, the curriculum levels, the observation
layout (policy `210`, action `18`) and the robot height above the terrain, then steps the environment
with zero actions.

---

## MuJoCo Deployment

### Run Trained Policies in MuJoCo

**Step 1 — Export the policy.** The play script automatically exports `policy.pt` (TorchScript) and `policy.onnx` upon loading your trained checkpoint:

```bash
python scripts/rsl_rl/play.py --task GO2-PIPER-Flat
```

The exported files are saved to `logs/rsl_rl/{experiment_name}/{run_name}/exported/`.

**Step 2 — Copy the policy** to the corresponding robot's policy folder:

```bash
cp logs/rsl_rl/{experiment_name}/{run_name}/exported/policy.pt mujoco/deploy/policy/{robot}/
```

**Step 3 — Run in MuJoCo** using the platform deployment script:

```bash
python mujoco/deploy/deploy_mujoco/{robot}/{robot}.py {config_name}.yaml
```

**Example: Running GO2-PIPER**

```bash
# 1. Export
python scripts/rsl_rl/play.py --task GO2-PIPER-Flat

# 2. Copy
cp logs/rsl_rl/go2_piper_flat/2026-01-01_00-00-00/exported/policy.pt mujoco/deploy/policy/go2_piper/

# 3. Deploy
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper.py config.yaml
```

### Keyboard Teleoperation

| Key | Robot Movement | Key | End-Effector Translation | Key | End-Effector Rotation |
|------|---------------|------|-------------------------|------|----------------------|
| W | Move forward | I | Move forward | 1 | Roll clockwise |
| S | Move backward | K | Move backward | 2 | Roll counterclockwise |
| A | Move left | J | Move left | 3 | Pitch clockwise |
| D | Move right | L | Move right | 4 | Pitch counterclockwise |
| Q | Turn left | U | Move up | 5 | Yaw clockwise |
| E | Turn right | O | Move down | 6 | Yaw counterclockwise |
| R | Reset all commands | | | | |

---

## Documentation

- [Environment Details, Project Structure & Key Files](docs/ENV_DETAILS.md)

---

## Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing. In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

> **Note: Replace `<path-to-isaac-lab>` with your own IsaacLab path.**

```json
{
    "python.languageServer": "Pylance",
    "python.analysis.extraPaths": [
        "${workspaceFolder}/source/LeggedManip_Lab",
        "/<path-to-isaac-lab>/source/isaaclab",
        "/<path-to-isaac-lab>/source/isaaclab_assets",
        "/<path-to-isaac-lab>/source/isaaclab_mimic",
        "/<path-to-isaac-lab>/source/isaaclab_rl",
        "/<path-to-isaac-lab>/source/isaaclab_tasks"
    ]
}
```

---

## Citation

Please cite the following if you use this code or parts of it:

```bibtex
@software{junjiezhu2026LeggedManip_Lab,
  author = {Junjie Zhu},
  title  = {LeggedManip_Lab: A Reinforcement Learning Framework for Legged Manipulation},
  url    = {https://github.com/zzzJie-Robot/LeggedManip_Lab},
  year   = {2026}
}
```

---

## Acknowledgements

The project uses some code from the following open-source code repositories:

- [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab)
- [unitreerobotics/unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)
- [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
