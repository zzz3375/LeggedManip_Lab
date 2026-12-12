"""Verify the terrain-relative z command and the matching reward metric.

Builds a task with a few environments, applies zero actions for a handful of steps, and prints for
every environment:

* the base height and the local-ground estimate (mean world z of the feet),
* the sampled z command (height above the local ground for the WBC-V2 task),
* the world-frame target height that the command term derives from it,
* the command term's ``position_error`` metric next to the same quantity recomputed here with the
  mixed-frame definition (xy in ``link0``, z above the ground).

A zero difference between the last two columns means the command term, the reward and the metric use
one and the same z reference.

Example::

    python scripts/check_ground_z_command.py --task GO2-PIPER-X-WBC-V2-Play --num_envs 4 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the terrain-relative z command.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC-V2-Play")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=5)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    term = unwrapped.command_manager.get_term("ee_pose")
    ground_relative = bool(getattr(term.cfg, "ground_relative_z", False))
    ground_ids, ground_names = robot.find_bodies(getattr(term.cfg, "ground_body_name", ".*_foot"))

    print(f"[INFO] task                    : {args_cli.task}")
    print(f"[INFO] ground_relative_z       : {ground_relative}")
    print(f"[INFO] ground bodies           : {ground_names}")
    print(f"[INFO] terrain type            : {env_cfg.scene.terrain.terrain_type}")

    zero_actions = torch.zeros(args_cli.num_envs, unwrapped.action_manager.total_action_dim, device=unwrapped.device)
    for _ in range(args_cli.steps):
        env.step(zero_actions)

    term._update_metrics()
    metric = term.metrics["position_error"].clone()

    device = unwrapped.device
    ee_pos = robot.data.body_pos_w[:, term.body_idx]
    link0_pos = robot.data.body_pos_w[:, term.link0_idx]
    link0_quat = robot.data.body_state_w[:, term.link0_idx, 3:7]
    feet_z = robot.data.body_pos_w[:, ground_ids, 2].mean(dim=1)
    cmd = term.pose_command

    ee_in_link0 = quat_apply_inverse(link0_quat, ee_pos - link0_pos)
    z_err = (ee_pos[:, 2] - cmd[:, 2]) - (feet_z if ground_relative else 0.0)
    manual = torch.sqrt(torch.sum(torch.square(ee_in_link0[:, :2] - cmd[:, :2]), dim=-1) + z_err**2)

    print("\n env | base_z | ground_z | cmd_z | world_target_z | metric | manual | diff")
    for i in range(args_cli.num_envs):
        pos_b = torch.zeros(1, 3, device=device)
        pos_b[0, :2] = cmd[i, :2]
        target_w = link0_pos[i] + quat_apply(link0_quat[i : i + 1], pos_b)[0]
        target_w[2] = cmd[i, 2] + (feet_z[i] if ground_relative else 0.0)
        print(
            f" {i:3d} | {robot.data.root_pos_w[i, 2]:7.3f} | {feet_z[i]:8.3f} | {cmd[i, 2]:5.2f} | "
            f"{target_w[2]:14.3f} | {metric[i]:6.3f} | {manual[i]:6.3f} | {abs(metric[i] - manual[i]):.4f}"
        )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()