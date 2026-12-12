"""Identify the PhysX jacobian layout for the Go2 + PiPER-X end effector (no perturbation).

The IK-alignment reward needs ``J`` for the end effector **in the world frame**, restricted to the arm
joints. Getting the row block (which of the 25 link blocks is the end effector) or the column layout
(6 floating-base columns in front of the 18 joint columns) wrong does not raise -- it silently produces
a wrong "desired direction", and training still runs. So the layout has to be measured.

Perturbing a joint to finite-difference the twist is unreliable here: the robot keeps simulating, so the
base drifts between the two samples and the measured twist is dominated by that drift (it produced
~4 m/rad, which is unphysical). Instead this uses the *definition* of the PhysX jacobian -- it maps DOF
velocities to link velocities in the global frame::

    twist_ee = J_ee @ [v_base(6); q_dot(18)]

Every quantity on the right-hand side is available from a normal simulation step, so the correct row
block is the one whose prediction matches ``(body_lin_vel_w, body_ang_vel_w)`` of the end effector. No
perturbation, no frozen base, no drift.

Run headless::

    scripts\\run_env.bat scripts\\probe_ee_jacobian.py --num_envs 4 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Identify the end-effector jacobian layout.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=120, help="Number of random steps to collect.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]

    ee_ids, _ = robot.find_bodies("end_effector")
    ee_body = ee_ids[0]
    num_dof, num_bodies = robot.num_joints, robot.num_bodies
    is_fixed = robot.is_fixed_base
    arm_dof_ids, arm_joint_names = robot.find_joints("joint.*")

    print(f"[INFO] num_dof={num_dof} num_bodies={num_bodies} fixed_base={is_fixed}")
    print(f"[INFO] ee body id            : {ee_body}")
    print(f"[INFO] arm joints (dof ids)  : {list(zip(arm_joint_names, arm_dof_ids))}")

    raw0 = robot.root_physx_view.get_jacobians()
    num_links, num_cols = raw0.shape[1], raw0.shape[3]
    base_cols = 0 if is_fixed else num_cols - num_dof
    print(f"[INFO] jacobian shape        : {tuple(raw0.shape)}  -> links={num_links}, cols={num_cols}")
    print(f"[INFO] inferred base cols    : {base_cols}  (expect 6 for a floating base)")

    # -- collect (J, v_base, q_dot, actual ee twist) over a random rollout ------------------------
    action_dim = unwrapped.action_manager.total_action_dim
    scale = 0.25  # matches the action scale of this task
    js, vs, qds, actual = [], [], [], []
    for _ in range(args_cli.steps):
        actions = (torch.rand(unwrapped.num_envs, action_dim, device=unwrapped.device) - 0.5) * scale
        env.step(actions)
        jac = robot.root_physx_view.get_jacobians().clone()
        # Read AFTER the step so jacobian and velocities describe the same state.
        v_base = torch.cat(
            [robot.data.root_lin_vel_w, robot.data.root_ang_vel_w], dim=-1
        )  # (num_envs, 6), world frame
        q_dot = robot.data.joint_vel
        ee_twist = torch.cat(
            [
                robot.data.body_lin_vel_w[:, ee_body],
                robot.data.body_ang_vel_w[:, ee_body],
            ],
            dim=-1,
        )  # (num_envs, 6), world frame
        js.append(jac)
        vs.append(v_base)
        qds.append(q_dot)
        actual.append(ee_twist)

    J = torch.stack(js)            # (T, N, links, 6, cols)
    V = torch.stack(vs)            # (T, N, 6)
    Q = torch.stack(qds)           # (T, N, num_dof)
    T_actual = torch.stack(actual)  # (T, N, 6)
    J, V, Q, T_actual = J.reshape(-1, *J.shape[2:]), V.reshape(-1, 6), Q.reshape(-1, num_dof), T_actual.reshape(-1, 6)
    print(f"[INFO] samples               : {J.shape[0]}")

    def residual_for(link_idx, base_order):
        """Least-squares residual of predicting the ee twist from this link block."""
        jblk = J[:, link_idx, :, :]  # (S, 6, cols)
        if base_order == "lin_ang":
            dof = torch.cat([V, Q], dim=1)
        else:  # "ang_lin"
            dof = torch.cat([V[:, 3:], V[:, :3], Q], dim=1)
        pred = torch.einsum("sij,sj->si", jblk, dof)
        resid = torch.linalg.norm(pred - T_actual, dim=1)
        scale = torch.linalg.norm(T_actual, dim=1).clamp(min=1e-6)
        return (resid / scale).mean().item(), pred

    best = (float("inf"), None, None)
    print("\n[INFO] relative prediction error per candidate layout:")
    for base_order in ("lin_ang", "ang_lin"):
        for link_idx in range(num_links):
            rel, _ = residual_for(link_idx, base_order)
            if link_idx == ee_body or link_idx == ee_body - 1 or rel < 0.35:
                print(f"    base_order={base_order:8s} link={link_idx:2d}: rel_err={rel:.4f}")
            if rel < best[0]:
                best = (rel, base_order, link_idx)

    rel, base_order, link_idx = best
    print("\n[SUMMARY]")
    print(f"  best base column order     : {base_order}")
    print(f"  best ee link block         : link={link_idx} (rows {6 * link_idx}..{6 * link_idx + 5})")
    print(f"  relative prediction error  : {rel:.4f}  (<0.1 means the layout is confirmed)")
    print(f"  matches 'ee_body - 1'      : {link_idx == ee_body - 1}")
    print(f"  matches 'ee_body'          : {link_idx == ee_body}")

    env.close()
    simulation_app.close()
    return 0 if rel < 0.1 else 1


if __name__ == "__main__":
    sys.exit(main())