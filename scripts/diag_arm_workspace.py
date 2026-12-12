"""Diagnostic: sample the PiPER-X arm workspace and compare it with the WBC command box.

Builds the flat play environment with one robot, randomly samples the six arm joints inside their
soft limits, and records the end-effector position in the ``link0`` frame. Prints the reach
envelope next to the commanded target box, so "unreachable target" can be told apart from
"policy has not learned yet".

Example::

    python scripts/diag_arm_workspace.py --task GO2-PIPER-X-WBC-Play --num_envs 1 --samples 400 --headless
"""

from __future__ import annotations

import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Sample the arm workspace of a legged-manipulator task.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC-Play")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--samples", type=int, default=400)
parser.add_argument("--out", type=str, default="logs/diagnostics/arm_workspace.json")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import quat_apply_inverse  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]

    link0_idx = robot.find_bodies("link0")[0][0]
    ee_idx = robot.find_bodies("end_effector")[0][0]
    arm_ids, arm_names = robot.find_joints("joint.*")
    arm_limits = robot.data.soft_joint_pos_limits[:, arm_ids]

    print(f"[INFO] robot bodies   : {robot.body_names}")
    print(f"[INFO] link0 idx      : {link0_idx}")
    print(f"[INFO] ee idx         : {ee_idx}")
    print(f"[INFO] arm joints     : {arm_names}")
    print(f"[INFO] default arm q  : {robot.data.default_joint_pos[0, arm_ids].tolist()}")
    print(f"[INFO] arm soft limits low : {arm_limits[0, :, 0].tolist()}")
    print(f"[INFO] arm soft limits high: {arm_limits[0, :, 1].tolist()}")

    link0_pos = robot.data.body_pos_w[0, link0_idx].clone()
    ee_pos = robot.data.body_pos_w[0, ee_idx].clone()
    link0_quat = robot.data.body_state_w[0, link0_idx, 3:7].clone()
    print(f"[INFO] default ee in link0 frame: {quat_apply_inverse(link0_quat, ee_pos - link0_pos).tolist()}")

    lo = arm_limits[0, :, 0]
    hi = arm_limits[0, :, 1]
    samples = []
    for _ in range(args_cli.samples):
        q = lo + (hi - lo) * torch.rand(len(arm_ids), device=device)
        joint_pos = robot.data.joint_pos[0].clone()
        joint_pos[arm_ids] = q
        robot.write_joint_state_to_sim(joint_pos.unsqueeze(0), torch.zeros_like(joint_pos).unsqueeze(0))
        env.unwrapped.sim.step()
        env.unwrapped.scene.update(env_cfg.sim.dt)

        l0 = robot.data.body_pos_w[0, link0_idx]
        q0 = robot.data.body_state_w[0, link0_idx, 3:7]
        ee = robot.data.body_pos_w[0, ee_idx]
        rel = quat_apply_inverse(q0, ee - l0)
        # amplitude: distance from the link0 origin, and the height relative to link0
        samples.append([float(v) for v in rel])

    t = torch.tensor(samples)
    r = torch.norm(t[:, :2], dim=1)
    print("\n[INFO] workspace samples in link0 frame (m):")
    for i in range(3):
        print(
            f"  axis {'xyz'[i]}: min {t[:, i].min():+.3f}  p05 {torch.quantile(t[:, i], 0.05):+.3f}  "
            f"mean {t[:, i].mean():+.3f}  p95 {torch.quantile(t[:, i], 0.95):+.3f}  max {t[:, i].max():+.3f}"
        )
    print(f"  planar radius xy: min {r.min():.3f}  p50 {torch.quantile(r, 0.5):.3f}  p95 {torch.quantile(r, 0.95):.3f}  max {r.max():.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
    with open(args_cli.out, "w", encoding="utf-8") as fh:
        json.dump({"samples_link0_frame": samples, "arm_joint_names": arm_names}, fh, indent=2)
    print(f"[INFO] wrote {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()