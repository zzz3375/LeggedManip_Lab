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

"""Standing end-effector tracking evaluation for the GO2-PIPER-X WBC policy.

The question this script answers is: *can the arm hold a commanded end-effector pose
stably while the quadruped keeps a quiet stance?*

How it works:

* the trained WBC policy is loaded from a checkpoint (``--checkpoint``, or the latest
  run of ``go2_piper_x_wbc_rough``),
* the base velocity command is forced to zero (**stand still**), and the terrain is
  replaced by a flat plane (``--terrain flat``) or kept as the rough terrain
  (``--terrain rough``),
* every environment gets one fixed end-effector target from a Cartesian grid, and the
  target is held for ``--hold_s`` seconds. The target orientation is derived from the
  target direction exactly like :class:`UniformPoseWBCCommand` does during training,
* the tracking error is measured in the same mixed frame as the training reward
  (xy in ``link0``, z in the world), plus base drift / height / tilt / velocity so that
  "standing still" can be checked separately from "tracking".

Notes on the numbers:

* ``err_cmd`` is the error w.r.t. the command as the policy sees it (xy relative to the
  current ``link0`` pose). ``err_world`` is the error w.r.t. the world-frame target that
  was frozen at the start of the hold, so it also exposes base drift.
* The reward kernel value is ``exp(-|err|^2 / std^2)`` with ``std = sqrt(0.1)`` m, the
  ``position_command_error_exp`` parameter used by the task.

Example::

    python scripts/eval_standing_tracking.py --task GO2-PIPER-X-WBC-Play --terrain flat \
        --checkpoint logs/rsl_rl/go2_piper_x_wbc_rough/<run>/model_8000.pt --out logs/eval/flat.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Standing end-effector tracking evaluation.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC-Play", help="Registered task id.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path (default: latest run of the task).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of envs (default: one per target).")
parser.add_argument("--terrain", choices=["flat", "rough"], default="flat", help="Evaluation terrain.")
parser.add_argument("--hold_s", type=float, default=3.0, help="Hold time per target (s).")
parser.add_argument("--settle_s", type=float, default=0.6, help="Time ignored at the start of each hold (s).")
parser.add_argument("--grid", type=str, default="3x3x3", help="Target grid as 'NXxNYxNZ'.")
parser.add_argument(
    "--target",
    type=str,
    nargs="+",
    default=None,
    help="Explicit targets as 'x,y,z' (overrides --grid); z is the world-frame height.",
)
parser.add_argument("--out", type=str, default=None, help="JSON output path (default: logs/eval/standing_tracking_<ts>.json).")
parser.add_argument("--seed", type=int, default=0, help="Seed.")
AppLauncher.add_app_launcher_args(parser)
# keep the hydra overrides separate: the @hydra_task_config decorator parses sys.argv itself
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_mul,
)

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import LeggedManip_Lab.tasks  # noqa: F401


# ---------------------------------------------------------------------------
# Target grid
# ---------------------------------------------------------------------------

# the reachable band of the WBC task (see WBCCommandsCfg.limit_ranges)
X_RANGE = (0.45, 0.70)
Y_RANGE = (-0.35, 0.35)
Z_RANGE = (0.25, 0.65)


def make_targets(grid: str) -> list[tuple[float, float, float]]:
    nx, ny, nz = (int(v) for v in grid.lower().split("x"))
    xs = [X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * i / max(nx - 1, 1) for i in range(nx)]
    ys = [Y_RANGE[0] + (Y_RANGE[1] - Y_RANGE[0]) * i / max(ny - 1, 1) for i in range(ny)]
    zs = [Z_RANGE[0] + (Z_RANGE[1] - Z_RANGE[0]) * i / max(nz - 1, 1) for i in range(nz)]
    # z is the slowest axis: keep the low targets together so a failure at one height does
    # not contaminate the statistics of the others.
    return [(x, y, z) for z in zs for y in ys for x in xs]


def find_latest_checkpoint(root: str) -> str | None:
    best = None
    if not os.path.isdir(root):
        return None
    for run in sorted(os.listdir(root)):
        run_dir = os.path.join(root, run)
        if not os.path.isdir(run_dir):
            continue
        for fname in os.listdir(run_dir):
            if fname.startswith("model_") and fname.endswith(".pt"):
                path = os.path.join(run_dir, fname)
                it = int(fname[len("model_") : -len(".pt")])
                key = (os.path.getmtime(path), it)
                if best is None or key > best[0]:
                    best = (key, path)
    return best[1] if best is not None else None


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg):
    targets = make_targets(args_cli.grid)
    if args_cli.target:
        targets = [tuple(float(v) for v in t.split(",")) for t in args_cli.target]
    num_envs = args_cli.num_envs if args_cli.num_envs is not None else len(targets)
    if num_envs != len(targets):
        raise ValueError(
            f"--num_envs ({num_envs}) must equal the number of grid targets ({len(targets)}): "
            "every environment holds one target."
        )

    # -- env overrides --------------------------------------------------------------------
    env_cfg.scene.num_envs = num_envs
    env_cfg.scene.env_spacing = 2.5
    env_cfg.seed = args_cli.seed
    # observation corruption is only for training
    env_cfg.observations.policy.enable_corruption = False
    # a standing robot must not be terminated by the training-time safety terms
    env_cfg.terminations.base_contact = None
    env_cfg.terminations.bad_orientation = None
    if getattr(env_cfg.terminations, "terrain_out_of_bounds", None) is not None:
        env_cfg.terminations.terrain_out_of_bounds = None

    # no curriculum during evaluation
    for name in ("lin_vel_cmd_levels", "ang_vel_cmd_levels", "pos_cmd_levels", "terrain_levels"):
        if getattr(env_cfg.curriculum, name, None) is not None:
            setattr(env_cfg.curriculum, name, None)

    # push events would hide whether the stance is intrinsically quiet
    env_cfg.events.push_robot = None
    # no external force / torque injection during the eval
    env_cfg.events.base_external_force_torque = None

    if args_cli.terrain == "flat":
        import isaaclab.sim as sim_utils

        plane = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.38)),
            debug_vis=False,
        )
        env_cfg.scene.terrain = plane
        env_cfg.sim.physics_material = plane.physics_material

    # -- checkpoint -----------------------------------------------------------------------
    if args_cli.checkpoint:
        resume_path = os.path.abspath(args_cli.checkpoint)
    else:
        root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = find_latest_checkpoint(root)
    if resume_path is None or not os.path.isfile(resume_path):
        raise FileNotFoundError(f"No checkpoint found ({resume_path}). Train first or pass --checkpoint.")

    print(f"[INFO] Task            : {args_cli.task}")
    print(f"[INFO] Checkpoint      : {resume_path}")
    print(f"[INFO] Terrain         : {args_cli.terrain}")
    print(f"[INFO] Targets         : {len(targets)} ({args_cli.grid})")
    print(f"[INFO] Hold/settle     : {args_cli.hold_s} / {args_cli.settle_s} s")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # drop the deprecated rsl-rl < 5.0 keys from the actor/critic configs
    import importlib.metadata as metadata

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    device = env.unwrapped.device
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    pose_term = unwrapped.command_manager.get_term("ee_pose")
    vel_term = unwrapped.command_manager.get_term("base_velocity")

    # The z command is either an absolute world height (upstream) or a height above the local
    # ground (WBC-V2). Follow whatever the task's command term was configured with, so the metric
    # matches the reward definition.
    z_frame = "ground" if getattr(pose_term.cfg, "ground_relative_z", False) else "world"
    ground_ids, _ = robot.find_bodies(getattr(pose_term.cfg, "ground_body_name", ".*_foot"))

    def ground_height() -> torch.Tensor:
        if z_frame == "ground" and len(ground_ids) > 0:
            return robot.data.body_pos_w[:, ground_ids, 2].mean(dim=1)
        return torch.zeros(num_envs, device=device)

    # freeze both commands: zero velocity (stand) and a fixed target per env
    def freeze_commands() -> None:
        """Zero the base-velocity command and stop both terms from resampling.

        Must run *after* every ``env.reset()``: the command manager resamples each command term on
        reset, which would silently restore the walking commands.
        """
        pose_term.cfg.resampling_time_range = (1.0e9, 1.0e9)
        pose_term.time_left[:] = 1.0e9
        vel_term.cfg.resampling_time_range = (1.0e9, 1.0e9)
        vel_term.time_left[:] = 1.0e9
        vel_term.vel_command_b[:] = 0.0

    freeze_commands()

    def set_targets() -> torch.Tensor:
        """Write the fixed grid targets into the command term; return world-frame targets."""
        link0_quat_w = robot.data.body_state_w[:, pose_term.link0_idx, 3:7].clone()
        link0_pos_w = robot.data.body_pos_w[:, pose_term.link0_idx].clone()

        tgt = torch.tensor(targets, device=device, dtype=torch.float32)
        pose_term.pose_command[:, :2] = tgt[:, :2]
        pose_term.pose_command[:, 2] = tgt[:, 2]

        pos_b = torch.zeros(num_envs, 3, device=device)
        pos_b[:, :2] = tgt[:, :2]
        target_w = link0_pos_w + quat_apply(link0_quat_w, pos_b)
        # world-frame target: z is either absolute or measured from the local ground
        target_w[:, 2] = tgt[:, 2] + (ground_height() if z_frame == "ground" else 0.0)

        delta_b = quat_apply_inverse(link0_quat_w, target_w - link0_pos_w)
        dist_xy = torch.sqrt(delta_b[:, 0] ** 2 + delta_b[:, 1] ** 2)
        pitch = -torch.atan2(delta_b[:, 2], dist_xy)
        yaw = torch.atan2(delta_b[:, 1], delta_b[:, 0])
        euler = torch.stack([torch.zeros_like(pitch), pitch, yaw], dim=-1)
        euler = torch.clamp(euler, -3.14 / 4, 3.14 / 3)
        pose_term.pose_command[:, 3:] = quat_from_euler_xyz(euler[:, 0], euler[:, 1], euler[:, 2])
        return target_w

    # ----------------------------------------------------------------------------------
    # Rollout
    # ----------------------------------------------------------------------------------
    env.reset()
    freeze_commands()
    target_w = set_targets()
    # let the observation history refill with the new commands before the hold starts
    obs = env.get_observations()
    for _ in range(3):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

    n_settle = int(round(args_cli.settle_s / unwrapped.step_dt))
    n_hold = int(round(args_cli.hold_s / unwrapped.step_dt))

    records = {
        k: []
        for k in (
            "err_cmd",
            "err_vec",
            "err_world",
            "ori_err",
            "base_pos",
            "base_quat",
            "lin_vel",
            "ang_vel",
            "proj_grav",
            "arm_torque",
            "arm_q",
        )
    }
    arm_joint_ids, _ = robot.find_joints("joint.*")
    start_wall = time.time()
    fell = torch.zeros(num_envs, dtype=torch.bool, device=device)

    for step in range(n_settle + n_hold):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            policy.reset(dones)

        ee_pos_w = robot.data.body_pos_w[:, pose_term.body_idx]
        link0_pos_w = robot.data.body_pos_w[:, pose_term.link0_idx]
        link0_quat_w = robot.data.body_state_w[:, pose_term.link0_idx, 3:7]
        cmd = pose_term.pose_command

        ee_in_link0 = quat_apply_inverse(link0_quat_w, ee_pos_w - link0_pos_w)
        err_z = (ee_pos_w[:, 2] - cmd[:, 2]).unsqueeze(1)
        if z_frame == "ground":
            err_z = err_z - ground_height().unsqueeze(1)
        err_cmd = torch.cat([ee_in_link0[:, :2] - cmd[:, :2], err_z], dim=-1)
        err_world = ee_pos_w - target_w

        des_quat_w = quat_mul(link0_quat_w, cmd[:, 3:7])
        ori_err = quat_error_magnitude(robot.data.body_quat_w[:, pose_term.body_idx], des_quat_w)

        records["err_cmd"].append(err_cmd.norm(dim=-1))
        records["err_vec"].append(err_cmd.clone())
        records["err_world"].append(err_world.norm(dim=-1))
        records["ori_err"].append(ori_err)
        records["base_pos"].append(robot.data.root_pos_w.clone())
        records["base_quat"].append(robot.data.root_quat_w.clone())
        records["lin_vel"].append(robot.data.root_lin_vel_b.norm(dim=-1))
        records["ang_vel"].append(robot.data.root_ang_vel_b.norm(dim=-1))
        records["proj_grav"].append(robot.data.projected_gravity_b.clone())
        records["arm_torque"].append(robot.data.applied_torque[:, arm_joint_ids].abs().mean(dim=-1))
        records["arm_q"].append(robot.data.joint_pos[:, arm_joint_ids].clone())

        tilt = torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0))
        fell |= (robot.data.root_pos_w[:, 2] < 0.15) | (tilt > 0.7)

    elapsed = time.time() - start_wall

    # ----------------------------------------------------------------------------------
    # Statistics over the hold window (settle window dropped)
    # ----------------------------------------------------------------------------------
    stats = {k: torch.stack(v)[n_settle:] for k, v in records.items()}
    base_pos = stats["base_pos"]
    proj_grav = stats["proj_grav"]

    err_cmd = stats["err_cmd"]
    err_world = stats["err_world"]
    ori_err = stats["ori_err"]

    tilt = torch.acos(torch.clamp(-proj_grav[:, :, 2], -1.0, 1.0))
    drift_xy = torch.norm(base_pos[-1, :, :2] - base_pos[0, :, :2], dim=-1)
    max_drift_xy = torch.norm(base_pos[:, :, :2] - base_pos[0:1, :, :2], dim=-1).max(dim=0).values

    rows = []
    for i in range(num_envs):
        rows.append(
            {
                "target": [round(v, 3) for v in targets[i]],
                "err_cmd_mean_m": float(err_cmd[:, i].mean()),
                "err_x_m": float(stats["err_vec"][:, i, 0].mean()),
                "err_y_m": float(stats["err_vec"][:, i, 1].mean()),
                "err_z_m": float(stats["err_vec"][:, i, 2].mean()),
                "err_cmd_rms_m": float(torch.sqrt((err_cmd[:, i] ** 2).mean())),
                "err_cmd_max_m": float(err_cmd[:, i].max()),
                "err_cmd_final_m": float(err_cmd[-1, i]),
                "err_world_mean_m": float(err_world[:, i].mean()),
                "ori_err_mean_rad": float(ori_err[:, i].mean()),
                "ori_err_max_rad": float(ori_err[:, i].max()),
                "base_drift_xy_m": float(drift_xy[i]),
                "base_drift_xy_max_m": float(max_drift_xy[i]),
                "base_height_mean_m": float(base_pos[:, i, 2].mean()),
                "base_height_std_m": float(base_pos[:, i, 2].std()),
                "tilt_max_rad": float(tilt[:, i].max()),
                "lin_vel_mean_m_s": float(stats["lin_vel"][:, i].mean()),
                "ang_vel_mean_rad_s": float(stats["ang_vel"][:, i].mean()),
                "arm_torque_mean_nm": float(stats["arm_torque"][:, i].mean()),
                "arm_q_mean_rad": [round(float(v), 3) for v in stats["arm_q"][:, i].mean(dim=0)],
                "fell": bool(fell[i]),
            }
        )

    def q(t: torch.Tensor, p: float) -> float:
        return float(torch.quantile(t.flatten().float(), p))

    summary = {
        "n_targets": num_envs,
        "err_cmd_median_m": q(err_cmd, 0.5),
        "err_cmd_p90_m": q(err_cmd, 0.9),
        "err_cmd_max_m": float(err_cmd.max()),
        "err_cmd_over_time_median_m": float(err_cmd[-1].median()),
        "err_world_median_m": q(err_world, 0.5),
        "ori_err_median_rad": q(ori_err, 0.5),
        "ori_err_p90_rad": q(ori_err, 0.9),
        "frac_err_cmd_lt_3cm": float((err_cmd < 0.03).float().mean()),
        "frac_err_cmd_lt_5cm": float((err_cmd < 0.05).float().mean()),
        "frac_targets_mean_lt_5cm": float(sum(1 for r in rows if r["err_cmd_mean_m"] < 0.05) / len(rows)),
        "frac_targets_mean_lt_8cm": float(sum(1 for r in rows if r["err_cmd_mean_m"] < 0.08) / len(rows)),
        "reward_kernel_median": float(torch.exp(-(err_cmd[-1] ** 2) / 0.1).median()),
        "base_drift_xy_median_m": float(drift_xy.median()),
        "base_drift_xy_max_m": float(drift_xy.max()),
        "base_height_median_m": float(base_pos[:, :, 2].median()),
        "base_height_std_max_m": float(base_pos[:, :, 2].std(dim=0).max()),
        "tilt_max_rad": float(tilt.max()),
        "lin_vel_mean_max_m_s": float(stats["lin_vel"].mean(dim=0).max()),
        "ang_vel_mean_max_rad_s": float(stats["ang_vel"].mean(dim=0).max()),
        "n_fell": int(fell.sum()),
        "elapsed_wall_s": elapsed,
        "sim_steps": n_settle + n_hold,
        "step_dt_s": unwrapped.step_dt,
        "terrain": args_cli.terrain,
        "z_frame": z_frame,
        "checkpoint": os.path.basename(resume_path),
        "checkpoint_path": resume_path,
    }

    payload = {"summary": summary, "rows": rows, "targets": targets, "args": vars(args_cli)}

    out_path = args_cli.out or os.path.join(
        "logs", "eval", f"standing_tracking_{args_cli.terrain}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # ----------------------------------------------------------------------------------
    # Report
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(f"Standing end-effector tracking  |  terrain={args_cli.terrain}  |  z_frame={z_frame}  |  targets={num_envs}")
    print("=" * 96)
    print(f"{'target x/y/z [m]':>22} {'err_cmd mean':>13} {'rms':>7} {'max':>7} {'err_world':>10} {'ori mean':>9} {'drift xy':>9} {'height':>8}")
    for r in sorted(rows, key=lambda r: r["err_cmd_mean_m"]):
        tx, ty, tz = r["target"]
        print(
            f"{tx:7.2f} {ty:6.2f} {tz:6.2f}   "
            f"{100 * r['err_cmd_mean_m']:10.2f} cm {100 * r['err_cmd_rms_m']:6.2f} {100 * r['err_cmd_max_m']:6.2f} "
            f"{100 * r['err_world_mean_m']:9.2f} {r['ori_err_mean_rad']:8.3f}r {r['base_drift_xy_m']:8.3f} {r['base_height_mean_m']:7.3f}"
        )
    print("-" * 96)
    print(f"median cmd-frame error      : {100 * summary['err_cmd_median_m']:.2f} cm")
    print(f"p90 cmd-frame error         : {100 * summary['err_cmd_p90_m']:.2f} cm")
    print(f"max cmd-frame error         : {100 * summary['err_cmd_max_m']:.2f} cm")
    print(f"targets with mean < 5 cm    : {100 * summary['frac_targets_mean_lt_5cm']:.0f} %")
    print(f"targets with mean < 8 cm    : {100 * summary['frac_targets_mean_lt_8cm']:.0f} %")
    print(f"median orientation error    : {summary['ori_err_median_rad']:.3f} rad")
    print(f"base drift xy (median/max)  : {100 * summary['base_drift_xy_median_m']:.1f} / {100 * summary['base_drift_xy_max_m']:.1f} cm")
    print(f"base height (median/stdmax): {summary['base_height_median_m']:.3f} / {summary['base_height_std_max_m']:.3f} m")
    print(f"base tilt max               : {summary['tilt_max_rad']:.3f} rad")
    print(f"falling envs                : {summary['n_fell']}")
    print(f"wall time                   : {elapsed:.1f} s ({summary['sim_steps']} policy steps)")
    print(f"json                        : {out_path}")
    print("=" * 96 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()