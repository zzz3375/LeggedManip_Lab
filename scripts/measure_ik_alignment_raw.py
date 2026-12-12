"""Measure the raw per-step value of the IK-alignment reward (no training).

The logged ``Episode_Reward/*`` numbers are ``episodic_sum / max_episode_length_s``, so they look tiny
early in training simply because the episodes are short -- they are *not* the per-step reward. Judging
the usefulness of a term from the logged value therefore confuses two effects.

This script reports the quantity that actually matters for the gradient: the per-step value, its spread,
and what it contributes to the return relative to the other pose terms.

Example::

    scripts\\run_env.bat scripts\\measure_ik_alignment_raw.py --num_envs 64 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Measure the raw per-step IK-alignment reward.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=150)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402

RAW = "ee_pose_ik_alignment"


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped
    weights = unwrapped.reward_manager._term_cfgs  # parallel to `_term_names`
    names = unwrapped.reward_manager._term_names
    weight_of = {n: c.weight for n, c in zip(names, weights)}

    dt = unwrapped.step_dt
    print(f"[INFO] step_dt = {dt}, alignment weight = {weight_of[RAW]}")
    print(f"[INFO] per-step weight*dt contribution cap = {weight_of[RAW] * dt:+.4f}")

    # the term instance computes and publishes its raw value on the env
    cfg = unwrapped.reward_manager.get_term_cfg(RAW)
    term = cfg.func

    action_dim = unwrapped.action_manager.total_action_dim
    samples = []
    for _ in range(args_cli.steps):
        actions = (torch.rand(unwrapped.num_envs, action_dim, device=unwrapped.device) - 0.5) * 0.5
        env.step(actions)
        raw = getattr(unwrapped, "ee_ik_alignment", None)
        if raw is not None:
            samples.append(raw.float())

    raw = torch.stack(samples)
    per_step_return = raw * weight_of[RAW] * dt

    print("\n[RESULT] raw alignment (the term's own output, before weight*dt)")
    print(f"  mean={raw.mean():+.5f} std={raw.std():.5f} absmean={raw.abs().mean():.5f}")
    print(f"  p05={raw.flatten().quantile(0.05):+.4f} p95={raw.flatten().quantile(0.95):+.4f}")
    print(f"  fraction > 0 (right way): {(raw > 0).float().mean():.3f}")
    print("\n[RESULT] contribution to the per-step return (raw * weight * dt)")
    print(f"  mean={per_step_return.mean():+.6f} absmean={per_step_return.abs().mean():.6f}")
    print(f"  a 500-step episode accumulates ~{per_step_return.mean().item() * 500:+.3f}")

    # compare against the two pose terms this is supposed to complement
    print("\n[REFERENCE] other pose reward weights (per-step cap = weight * dt)")
    for name in ("end_effector_position_tracking_exp", "end_effector_orientation_tracking"):
        if name in weight_of:
            print(f"  {name:38s} weight={weight_of[name]:+7.2f}  cap={weight_of[name] * dt:+.5f}")

    env.close()
    simulation_app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())