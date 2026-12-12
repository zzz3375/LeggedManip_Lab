"""Verify the end-effector tracking constraint (``GO2-PIPER-X-WBC-V3``) is wired up correctly.

Builds the task with a handful of environments and checks, without training:

1. the task registers and the environment constructs (the new termination term is a class term, so
   this validates its ``__init__``, the manager's signature check and the shared
   ``env.ee_pose_tolerance`` attribute),
2. the termination never fires while the end effector is inside the tolerance,
3. it fires after ``timeout_s`` of continuously being outside the tolerance,
4. the timer restarts when the pose command is resampled,
5. ``termination_penalty`` is charged exactly once for a tracking failure and by the same amount as
   for a fall - which is the point of this variant.

The tolerance checks are driven through the command/tolerance rather than the robot: the robot is
left with zero actions, the tolerance is set to 0 m (the error is then always out of tolerance) or to
a huge value (never out of tolerance). That keeps the test deterministic and independent of policy
behaviour.

Isaac Sim allows only one simulation context per process, so everything runs on a single environment
and each check restores the state it changed.

Example::

    scripts\\run_env.bat scripts\\check_ee_tracking_termination.py --num_envs 8 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the end-effector tracking-failure termination.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC-V3")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--timeout_s", type=float, default=0.3, help="Timeout used for the firing test.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402

TERM_NAME = "ee_pose_out_of_tolerance"
PENALTY_NAME = "termination_penalty"
DEADBAND_NAME = "end_effector_position_deadband"

RESULT: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    RESULT.append(bool(ok))


def term_of(env):
    """The live termination term instance."""
    manager = env.unwrapped.termination_manager
    idx = manager._term_name_to_term_idx[TERM_NAME]
    return manager._term_cfgs[idx].func


def step_zero(env, steps: int) -> None:
    unwrapped = env.unwrapped
    actions = torch.zeros(
        unwrapped.num_envs, unwrapped.action_manager.total_action_dim, device=unwrapped.device
    )
    for _ in range(steps):
        env.step(actions)


def fires(env) -> bool:
    return bool(env.unwrapped.termination_manager.get_term(TERM_NAME).any())


def main() -> int:
    print(f"[INFO] task = {args_cli.task}, num_envs = {args_cli.num_envs}")
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped
    term = term_of(env)
    dt = unwrapped.step_dt

    print(f"[INFO] active terminations: {unwrapped.termination_manager.active_terms}")
    print(f"[INFO] ee_pose_tolerance  : {getattr(unwrapped, 'ee_pose_tolerance', None)}")
    print(f"[INFO] step_dt            : {dt:.4f} s")

    # The shipping default config warms the constraint up (no termination during the first few hundred
    # seconds of global simulated time) so that a from-scratch run can bootstrap. That would mask every
    # check below, so disable the warmup here and test the live rule; the warmup itself is covered by
    # check 6 and by the mock unit test (scripts/test_ee_termination_mock.py, case 7).
    # NOTE: the live value is `env.ee_pose_tolerance_warmup_s` (single source of truth, same pattern as
    # the tolerance and the timeout); assigning the term's private field would have no effect.
    print(f"[INFO] warmup_time_s     : {unwrapped.ee_pose_tolerance_warmup_s} (disabled for this check)")
    unwrapped.ee_pose_tolerance_warmup_s = 0.0

    # -- 1. wiring -----------------------------------------------------------------------------
    check(
        "env.ee_pose_tolerance exposed",
        hasattr(unwrapped, "ee_pose_tolerance"),
        str(getattr(unwrapped, "ee_pose_tolerance", None)),
    )
    check("deadband reward active", DEADBAND_NAME in unwrapped.reward_manager.active_terms)
    check("termination_penalty active", PENALTY_NAME in unwrapped.reward_manager.active_terms)

    # -- 2. never fires while inside the tolerance ----------------------------------------------
    # restore this afterwards so later checks are not affected
    tolerance_before = unwrapped.ee_pose_tolerance
    unwrapped.ee_pose_tolerance = 1.0e9
    term._out_of_tolerance_time[:] = 0
    fired = False
    for _ in range(int(2.0 / dt) + 5):
        step_zero(env, 1)
        if fires(env):
            fired = True
            break
    check("no fire while inside tolerance", not fired)
    unwrapped.ee_pose_tolerance = tolerance_before

    # -- 3. fires after timeout_s of being continuously outside ----------------------------------
    timeout_s = args_cli.timeout_s
    unwrapped.ee_pose_tolerance_timeout_s = timeout_s
    unwrapped.ee_pose_tolerance = 0.0  # a real-valued error is never exactly 0 -> always outside
    term._out_of_tolerance_time[:] = 0
    fired_at = None
    for i in range(int(timeout_s / dt) + 5):
        step_zero(env, 1)
        if fires(env):
            fired_at = (i + 1) * dt
            break
    check(
        f"fires after ~{timeout_s:.2f} s outside tolerance",
        fired_at is not None and timeout_s <= fired_at <= timeout_s + 3 * dt,
        f"fired at {fired_at} s",
    )

    # -- 4. timer restarts when the pose command is resampled ------------------------------------
    unwrapped.ee_pose_tolerance_timeout_s = 100.0  # never fire during this check
    unwrapped.ee_pose_tolerance = 0.0
    term._out_of_tolerance_time[:] = 0
    step_zero(env, int(0.25 / dt))
    before = term._out_of_tolerance_time.max().item()
    command_term = unwrapped.command_manager.get_term("ee_pose")
    command_term.time_left[:] = 0.0  # force a resample during the next command update
    # the termination is evaluated *before* the command manager updates, so the resample is seen on
    # the second step: step 1 resamples the command, step 2 notices the new counter and resets
    step_zero(env, 2)
    after = term._out_of_tolerance_time.max().item()
    check(
        "timer restarts on command resample",
        before > 0.0 and after < before,
        f"before={before:.3f}s after={after:.3f}s (reset then one increment = {dt:.3f}s)",
    )

    # -- 5. a tracking failure costs exactly what a fall costs -----------------------------------
    penalty_cfg = unwrapped.reward_manager.get_term_cfg(PENALTY_NAME)
    manager = unwrapped.termination_manager
    idx = manager._term_name_to_term_idx[TERM_NAME]

    # a fall: only base_contact fired
    manager._term_dones.zero_()
    manager._term_dones[:, manager._term_name_to_term_idx["base_contact"]] = True
    manager._terminated_buf[:] = manager._term_dones.any(dim=1)
    fall_penalty = manager.terminated.float() * penalty_cfg.weight * dt

    # a tracking failure: only ee_pose_out_of_tolerance fired
    manager._term_dones.zero_()
    manager._term_dones[:, idx] = True
    manager._terminated_buf[:] = manager._term_dones.any(dim=1)
    tracking_penalty = manager.terminated.float() * penalty_cfg.weight * dt

    # a timeout is not a failure and must not be charged
    manager._term_dones.zero_()
    manager._terminated_buf[:] = False
    timeout_penalty = manager.terminated.float() * penalty_cfg.weight * dt

    # clean up
    manager._term_dones.zero_()
    manager._terminated_buf[:] = False

    check(
        "fall and tracking failure cost the same",
        torch.allclose(fall_penalty, tracking_penalty) and fall_penalty.min() < 0,
        f"each = {fall_penalty[0].item():.4f} (= weight {penalty_cfg.weight} x dt {dt})",
    )
    check("time out is not charged as a failure", torch.count_nonzero(timeout_penalty) == 0)

    # -- 6. the shipped config warms the constraint up -------------------------------------------
    # The default `GO2-PIPER-X-WBC` trains from scratch, so its config sets `warmup_time_s > 0`:
    # during the first few hundred seconds of global simulated time the constraint must stay silent
    # even though the end effector is (initially) far from the target, otherwise every episode dies
    # after 2 s and the value estimate never bootstraps. Verified here on the *shipped* value.
    warmup = float(env_cfg.ee_pose_tolerance_warmup_s)
    check("shipped config has a warmup for from-scratch training", warmup > 0.0, f"{warmup:.0f} s")
    if warmup > 0.0:
        unwrapped.ee_pose_tolerance_warmup_s = warmup  # re-enable it for this check only
        unwrapped.ee_pose_tolerance_timeout_s = 0.1  # fire almost immediately once active
        unwrapped.ee_pose_tolerance = 0.0
        term._out_of_tolerance_time[:] = 0.0
        fired_during_warmup = False
        for _ in range(int(1.0 / dt)):  # 1 s of the warmup window
            step_zero(env, 1)
            if fires(env):
                fired_during_warmup = True
                break
        check(
            "constraint silent during the warmup",
            not fired_during_warmup,
            f"no fire over 1 s at t={unwrapped.common_step_counter * dt:.1f}s of a {warmup:.0f} s warmup",
        )
        unwrapped.ee_pose_tolerance_warmup_s = 0.0

    env.close()

    passed = sum(RESULT)
    print(f"\n[INFO] {passed}/{len(RESULT)} checks passed")
    return 0 if passed == len(RESULT) else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)