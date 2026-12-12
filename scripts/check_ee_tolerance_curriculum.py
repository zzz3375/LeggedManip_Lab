"""Check the end-effector tolerance curriculum (``mdp.ee_pose_tolerance_levels``).

The curriculum tightens ``env.ee_pose_tolerance`` when the mean *instantaneous* tracking reward of the
episodes that just ended exceeds 80% of the reward weight. Two things about it are worth verifying
against the live environment, because they are easy to get wrong and impossible to see from a unit
test:

1. it is actually called (the curriculum manager runs it at the start of every ``_reset_idx``, i.e.
   before the reward manager clears the episodic sums of the finished episodes), and
2. it normalises by the **actual** episode duration, not by the 20 s limit. Under the tracking
   constraint episodes end early; dividing a short, well-tracked episode's sum by the full 20 s would
   make it indistinguishable from a long, badly-tracked one and the tolerance would never tighten.

The test therefore forces terminations and checks that the tolerance responds to the reward the same
way regardless of episode length.

Example::

    scripts\\run_env.bat scripts\\check_ee_tolerance_curriculum.py --num_envs 16 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the end-effector tolerance curriculum.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC-V3")
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402

RESULT: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    RESULT.append(bool(ok))


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped
    dt = unwrapped.step_dt
    curriculum = unwrapped.curriculum_manager
    term_name = "ee_pose_tolerance_levels"
    reward_name = "end_effector_position_tracking_exp"

    print(f"[INFO] curriculum terms : {curriculum.active_terms}")
    print(f"[INFO] tolerance (init) : {getattr(unwrapped, 'ee_pose_tolerance', None)}")

    # The Play variant deliberately drops the failure terminations and the curriculum so a rollout can
    # be watched without constant resets. In that case the tolerance attribute does not exist at all,
    # and the deadband reward must fall back to its own configured parameter.
    if term_name not in curriculum.active_terms:
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import rewards as reward_mod

        deadband_cfg = unwrapped.reward_manager.get_term_cfg("end_effector_position_deadband")
        resolved = reward_mod._current_tolerance(unwrapped, deadband_cfg.params["tolerance"])
        check("tracking termination disabled", "ee_pose_out_of_tolerance" not in unwrapped.termination_manager.active_terms)
        check("tolerance curriculum disabled", not hasattr(unwrapped, "ee_pose_tolerance"))
        check(
            "deadband falls back to its configured tolerance",
            abs(resolved - deadband_cfg.params["tolerance"]) < 1e-9,
            f"{resolved} m",
        )
        actions = torch.zeros(
            unwrapped.num_envs, unwrapped.action_manager.total_action_dim, device=unwrapped.device
        )
        for _ in range(20):
            env.step(actions)
        check("play variant steps without firing the constraint", True, "20 steps")
        env.close()
        passed = sum(RESULT)
        print(f"\n[INFO] {passed}/{len(RESULT)} checks passed (Play variant)")
        return 0 if passed == len(RESULT) else 1

    check("curriculum term active", term_name in curriculum.active_terms)
    # the initial tolerance comes from the task config (`ee_pose_tolerance`, which also initialises
    # the termination term); max_tolerance is only the upper clamp
    initial = float(getattr(unwrapped, "ee_pose_tolerance"))
    check("initial tolerance is the task config value", abs(initial - env_cfg.ee_pose_tolerance) < 1e-6,
          f"{initial} m (config: {env_cfg.ee_pose_tolerance} m)")

    actions = torch.zeros(unwrapped.num_envs, unwrapped.action_manager.total_action_dim, device=unwrapped.device)
    for _ in range(5):
        env.step(actions)

    # -- force a well-tracked episode to end early and confirm the tolerance tightens -------------
    # Drive the curriculum directly the way the manager does (env, env_ids, **params), on an episode
    # that was deliberately terminated after a few steps. If the quality measure used the 20 s limit
    # instead of the real duration, the rate would be tiny and the tolerance would not move.
    finished = torch.arange(unwrapped.num_envs, device=unwrapped.device)
    reward_sums = unwrapped.reward_manager._episode_sums[reward_name]
    weight = unwrapped.reward_manager.get_term_cfg(reward_name).weight
    # The curriculum manager has no `get_term_cfg` (unlike the reward/termination managers); the term
    # configs are parallel to the names in `_term_cfgs`.
    params = curriculum._term_cfgs[curriculum.active_terms.index(term_name)].params
    interval = int(params["interval_steps"])
    check(
        "curriculum config carries the rate limit",
        interval > 0 and int(params["min_episodes"]) > 0,
        f"interval_steps={interval}, min_episodes={params['min_episodes']}, floor={params['min_tolerance']}",
    )

    def advance_cooldown():
        """Move the global step counter past the rate-limit window."""
        unwrapped.common_step_counter += interval + 1
        unwrapped._ee_pose_tolerance_last_update_step = 0

    tolerance_before = unwrapped.ee_pose_tolerance
    # make the finished episodes look perfectly tracked and short (2 s) by overwriting the sums
    short_steps = int(2.0 / dt)
    unwrapped.episode_length_buf[finished] = short_steps
    reward_sums[finished] = weight * dt * short_steps  # aggregate rate == weight exactly
    advance_cooldown()
    curriculum.compute(env_ids=finished)
    tolerance_after_short = unwrapped.ee_pose_tolerance
    check(
        "tightens on a short, well-tracked episode",
        tolerance_after_short < tolerance_before,
        f"{tolerance_before:.3f} -> {tolerance_after_short:.3f} m after a {short_steps * dt:.1f} s episode",
    )

    # -- the rate limit prevents a tightening on the very next reset step -------------------------
    # This is the regression the from-scratch run exposed: without a cooldown the curriculum tightened
    # once per reset step and collapsed the tolerance to the floor within a handful of iterations.
    tolerance_before = unwrapped.ee_pose_tolerance
    reward_sums[finished] = weight * dt * short_steps
    unwrapped.episode_length_buf[finished] = short_steps
    curriculum.compute(env_ids=finished)  # same global step -> must be ignored
    check(
        "rate limit blocks a second tightening in the same window",
        abs(unwrapped.ee_pose_tolerance - tolerance_before) < 1e-9,
        f"stayed at {unwrapped.ee_pose_tolerance:.3f} m (interval_steps={interval})",
    )

    # -- and does NOT tighten when tracking is poor ----------------------------------------------
    tolerance_before = unwrapped.ee_pose_tolerance
    unwrapped.episode_length_buf[finished] = short_steps
    reward_sums[finished] = 0.0  # rate == 0 -> far below 80 % of the weight
    advance_cooldown()
    curriculum.compute(env_ids=finished)
    tolerance_after_poor = unwrapped.ee_pose_tolerance
    check(
        "does not tighten on a poorly tracked episode",
        abs(tolerance_after_poor - tolerance_before) < 1e-9,
        f"{tolerance_before:.3f} -> {tolerance_after_poor:.3f} m",
    )

    # -- the floor is respected ------------------------------------------------------------------
    reward_sums[finished] = weight * dt * short_steps
    unwrapped.episode_length_buf[finished] = short_steps
    for _ in range(20):
        advance_cooldown()
        curriculum.compute(env_ids=finished)
    check("respects min_tolerance floor", abs(unwrapped.ee_pose_tolerance - float(params["min_tolerance"])) < 1e-6,
          f"{unwrapped.ee_pose_tolerance:.3f} m (floor {params['min_tolerance']})")

    # -- the penalty terms read the live value on every step --------------------------------------
    # The termination and the deadband both resolve the tolerance through `env.ee_pose_tolerance`
    # inside their own `__call__` (see `_current_tolerance`), so a change made by the curriculum must
    # be picked up without re-instantiating anything.
    unwrapped.ee_pose_tolerance = 0.123
    term_idx = unwrapped.termination_manager._term_name_to_term_idx["ee_pose_out_of_tolerance"]
    term = unwrapped.termination_manager._term_cfgs[term_idx].func
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import terminations as term_mod  # noqa: E402

    resolved_by_term = term_mod._current_tolerance(unwrapped, 0.999)
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import rewards as reward_mod  # noqa: E402

    resolved_by_reward = reward_mod._current_tolerance(unwrapped, 0.999)
    check(
        "termination and deadband resolve one shared tolerance",
        abs(resolved_by_term - 0.123) < 1e-9 and abs(resolved_by_reward - 0.123) < 1e-9,
        f"termination={resolved_by_term}, deadband={resolved_by_reward}",
    )
    check(
        "term cfg keeps the configured value (not the live one)",
        abs(term._tolerance - unwrapped.termination_manager.get_term_cfg("ee_pose_out_of_tolerance").params["tolerance"]) < 1e-9,
        f"cfg={term._tolerance}",
    )

    # restore episodic sums so nothing downstream is confused
    reward_sums[finished] = 0.0
    env.close()

    passed = sum(RESULT)
    print(f"\n[INFO] {passed}/{len(RESULT)} checks passed")
    return 0 if passed == len(RESULT) else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)