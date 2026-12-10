# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to print the terrain layout and the observation layout of a terrain task.

This is a lightweight sanity check for the terrain tasks: it builds the environment headlessly,
prints the generated sub-terrain grid (rows = curriculum levels) and the observation dimensions,
then steps the environment with zero actions for a few steps.

Example:
    python scripts/check_terrain.py --task GO2-PIPER-X-Stairs --num_envs 8 --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Print terrain and observation layout of a task.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=8, help="Number of environments to simulate.")
parser.add_argument("--steps", type=int, default=20, help="Number of zero-action steps to simulate.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import LeggedManip_Lab.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    """Print the terrain layout and step the environment with zero actions."""
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()

    print(f"[INFO] Task: {args_cli.task}")
    print(f"[INFO] Observation groups: { {k: tuple(v.shape) for k, v in obs.items()} }")
    print(f"[INFO] Action space: {env.action_space.shape}")

    terrain = env.unwrapped.scene.terrain
    terrain_cfg = env.unwrapped.scene.cfg.terrain
    print(f"[INFO] Terrain type: {terrain_cfg.terrain_type}")
    if terrain_cfg.terrain_generator is not None:
        generator_cfg = terrain_cfg.terrain_generator
        print(f"[INFO] Terrain grid: {generator_cfg.num_rows} rows x {generator_cfg.num_cols} cols")
        print(f"[INFO] Sub-terrain size: {generator_cfg.size} (m)")
        print(f"[INFO] Terrain curriculum: {generator_cfg.curriculum}")
        print(f"[INFO] Sub-terrain mix: {list(generator_cfg.sub_terrains.keys())}")
        print(f"[INFO] Number of curriculum levels: {terrain.max_terrain_level}")

    height_scanner = env.unwrapped.scene.sensors.get("height_scanner")
    if height_scanner is not None:
        scan = height_scanner.data.ray_hits_w
        print(
            f"[INFO] Height scanner: {height_scanner.num_rays} rays,"
            f" finite hits: {torch.isfinite(scan).float().mean().item():.4f}"
        )

    print(f"[INFO] Active reward terms: {list(env.unwrapped.reward_manager.active_terms)}")
    print(f"[INFO] Active termination terms: {list(env.unwrapped.termination_manager.active_terms)}")
    print(f"[INFO] Active curriculum terms: {list(env.unwrapped.curriculum_manager.active_terms)}")

    # simulate with zero actions
    for i in range(args_cli.steps):
        with torch.inference_mode():
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            obs, rew, terminated, truncated, _ = env.step(actions)
        if i % 5 == 0:
            print(
                f"[INFO] Step {i:4d}: reward mean {rew.mean().item():+.4f},"
                f" terminated {int(terminated.sum())}, truncated {int(truncated.sum())}"
            )

    root_z = env.unwrapped.scene["robot"].data.root_pos_w[:, 2]
    print(f"[INFO] Robot base height (world): {[round(v, 3) for v in root_z[:8].tolist()]}")
    if height_scanner is not None:
        terrain_z = height_scanner.data.ray_hits_w[..., 2].mean(dim=1)
        offset = root_z - terrain_z
        print(f"[INFO] Terrain height under base: {[round(v, 3) for v in terrain_z[:8].tolist()]}")
        print(f"[INFO] Base height above terrain: {[round(v, 3) for v in offset[:8].tolist()]}")

    print("[INFO] Terrain layout check passed.")
    # Isaac Sim swallows buffered stdout when the app closes, so flush before returning.
    sys.stdout.flush()
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        raise e
    finally:
        # close the simulator
        simulation_app.close()