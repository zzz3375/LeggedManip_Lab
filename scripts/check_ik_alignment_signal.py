"""Sanity-check that the IK-alignment reward actually predicts pose-error progress.

A direction-cosine reward can look perfectly reasonable in isolation (always in ``[-1, 1]``, clean
gradients) and still be useless if it does not correlate with the thing it is supposed to encourage.
This script measures that directly, without training:

1. roll the environment for a while with *random* actions, recording per-step
   ``(alignment, pose error norm)`` pairs;
2. report the correlation between the alignment and the change in pose error on the next step. A
   useful signal has a **negative** correlation with the error *increase* (moving the right way makes
   the error smaller), and a positive correlation with the total error magnitude is expected -- a large
   error gives a well-defined direction.

If the correlation is flat, the reward is noise and must not be trusted.

Example::

    scripts\\run_env.bat scripts\\check_ik_alignment_signal.py --num_envs 64 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check that the IK alignment predicts pose-error progress.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import rewards as reward_mod  # noqa: E402

REWARD_NAME = "ee_pose_ik_alignment"


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp(min=1e-12)
    return (a * b).sum().div(denom).item()


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped

    cfg = unwrapped.reward_manager.get_term_cfg(REWARD_NAME)
    params = dict(cfg.params)
    # the term is a stateful class: call the instance so its pose cache advances exactly as it does
    # during training
    term = cfg.func
    print(f"[INFO] term type: {type(term).__name__}")

    def pose_errors():
        err_params = {
            k: v
            for k, v in params.items()
            if k in ("command_name", "asset_cfg", "link0_name", "ground_relative_z", "ground_body_name")
        }
        pos, rot = reward_mod.end_effector_pose_error(unwrapped, **err_params)
        # combine using the same scales the reward uses, so this measures the objective the reward
        # is meant to decrease
        combined = torch.cat(
            [
                pos / float(params["position_scale"]),
                rot / float(params["rotation_scale"]),
            ],
            dim=1,
        ).norm(dim=1)
        return pos.norm(dim=1), rot.norm(dim=1), combined

    action_dim = unwrapped.action_manager.total_action_dim
    alphas, d_pos, d_rot, d_comb, pos_n, rot_n = [], [], [], [], [], []

    for _ in range(args_cli.steps):
        pos_before, rot_before, comb_before = pose_errors()
        actions = (torch.rand(unwrapped.num_envs, action_dim, device=unwrapped.device) - 0.5) * 0.5
        env.step(actions)
        # `env.step` already evaluated the term once (advancing its cache), so read the logged value
        # rather than calling it again -- a second call would compare against a one-step-later pose.
        alignment = getattr(unwrapped, "ee_ik_alignment", None)
        if alignment is None:
            alignment = term(unwrapped, **params)
        pos_after, rot_after, comb_after = pose_errors()

        alphas.append(alignment)
        d_pos.append(pos_after - pos_before)
        d_rot.append(rot_after - rot_before)
        d_comb.append(comb_after - comb_before)
        pos_n.append(pos_before)
        rot_n.append((rot_after - rot_before).abs() * 0 + rot_before)

    alpha = torch.stack(alphas)
    d_pos_t, d_rot_t, d_comb_t = torch.stack(d_pos), torch.stack(d_rot), torch.stack(d_comb)
    pos_n_t, rot_n_t = torch.stack(pos_n), torch.stack(rot_n)

    print(f"[INFO] alignment stats: mean={alpha.mean():+.4f} std={alpha.std():.4f} "
          f"min={alpha.min():+.3f} max={alpha.max():+.3f}")

    results = {
        "alignment vs d(position error)": corr(alpha, d_pos_t),
        "alignment vs d(rotation error)": corr(alpha, d_rot_t),
        "alignment vs d(combined error)": corr(alpha, d_comb_t),
        "alignment vs current position error": corr(alpha, pos_n_t),
        "alignment vs current rotation error": corr(alpha, rot_n_t),
    }
    for name, value in results.items():
        print(f"[INFO] {name:38s}: r = {value:+.4f}")

    # A useful alignment must anticorrelate with the error *increase*: moving along the IK direction
    # should shrink the error. Report the verdict instead of leaving the numbers to the reader.
    ok_combined = results["alignment vs d(combined error)"] < -0.05
    ok_rot = results["alignment vs d(rotation error)"] < -0.02
    print(f"\n[VERDICT] alignment anticorrelates with combined error increase : {ok_combined}")
    print(f"[VERDICT] alignment anticorrelates with rotation error increase  : {ok_rot}")
    if not ok_combined:
        print("[WARN] The alignment does not predict error progress. The term is not a useful signal as")
        print("       configured and its weight should not be trusted.")

    env.close()
    simulation_app.close()
    return 0 if ok_combined else 1


if __name__ == "__main__":
    sys.exit(main())