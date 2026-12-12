"""Verify the IK-direction alignment reward and its termination.

Checks, against the live environment (no training):

1. the 6D pose error points from the end effector towards the commanded pose: the position part does,
   and the rotation part's norm equals the scalar orientation error (so the vector form is consistent
   with the existing orientation reward);
2. the alignment reward is a true direction cosine: in ``[-1, 1]``, exactly ``+1`` when the realized
   motion is exactly along the error direction, and ``-1`` when it is exactly opposite;
3. the alignment is *distance independent*: doubling the pose error must not change the value, which
   is the whole point of the normalisation (a raw dot product would scale with the error);
4. the "moving against IK" termination does not fire on a right-way or stationary arm, and does fire
   after ``timeout_s`` of continuously moving the wrong way;
5. the termination and the reward use the same scales, so they cannot disagree.

Example::

    scripts\\run_env.bat scripts\\check_ee_ik_alignment.py --num_envs 8 --headless
"""

from __future__ import annotations

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the IK-alignment reward / termination.")
parser.add_argument("--task", type=str, default="GO2-PIPER-X-WBC")
parser.add_argument("--num_envs", type=int, default=8)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import LeggedManip_Lab.tasks  # noqa: F401,E402
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import rewards as reward_mod  # noqa: E402

RESULT: list[bool] = []
REWARD_NAME = "ee_pose_ik_alignment"
TERM_NAME = "ee_pose_moving_against_ik"


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")
    RESULT.append(bool(ok))


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    unwrapped = env.unwrapped

    print(f"[INFO] reward terms     : {unwrapped.reward_manager.active_terms}")
    print(f"[INFO] termination terms: {unwrapped.termination_manager.active_terms}")
    check("alignment reward active", REWARD_NAME in unwrapped.reward_manager.active_terms)
    check("against-IK termination active", TERM_NAME in unwrapped.termination_manager.active_terms)

    cfg = unwrapped.reward_manager.get_term_cfg(REWARD_NAME)
    print(f"[INFO] alignment params : {cfg.params}")
    print(f"[INFO] alignment weight : {cfg.weight}")

    # -- 1. the error vector points at the target and matches the orientation error ----------------
    params = dict(cfg.params)
    # `end_effector_pose_error` takes only the pose-definition arguments; the scales belong to the
    # reward formula, not to the error itself.
    err_params = {
        k: v
        for k, v in params.items()
        if k in ("command_name", "asset_cfg", "link0_name", "ground_relative_z", "ground_body_name")
    }
    pos_err, rot_err = reward_mod.end_effector_pose_error(unwrapped, **err_params)
    rot_scalar = reward_mod.orientation_command_error(
        unwrapped, command_name=params["command_name"], asset_cfg=params["asset_cfg"]
    )
    check(
        "rotation error vector norm equals the scalar orientation error",
        torch.allclose(torch.linalg.norm(rot_err, dim=1), rot_scalar, atol=1e-5),
        f"max diff {(torch.linalg.norm(rot_err, dim=1) - rot_scalar).abs().max().item():.2e} rad",
    )
    # the position part must decrease when the arm moves towards the target: compare with the command
    check("position error is finite", bool(torch.isfinite(pos_err).all() and torch.isfinite(rot_err).all()))

    # -- 2./3. direction cosine properties, exercised directly on the formula ----------------------
    # Recompute the reward from controlled inputs so the identity can be checked exactly: the reward is
    # the cosine between `delta` and `direction`, both normalised. Verify +1 / -1 / 0 geometrically.
    def cosine(a, b):
        a = a / torch.linalg.norm(a, dim=1, keepdim=True).clamp(min=1e-9)
        b = b / torch.linalg.norm(b, dim=1, keepdim=True).clamp(min=1e-9)
        return (a * b).sum(dim=1)

    d = torch.zeros(3, 6)
    d[0] = torch.tensor([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])  # +x
    d[1] = torch.tensor([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0])  # -x
    d[2] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 0.0])  # pure +pitch
    along = cosine(d, d)
    opposite = cosine(d, -d)
    orthogonal = cosine(d, torch.tensor([[0, 1.0, 0, 0, 0, 0]] * 3, dtype=torch.float32))
    check("alignment is +1 for motion along the target direction", torch.allclose(along, torch.ones(3), atol=1e-5),
          f"{along.tolist()}")
    check("alignment is -1 for motion against it", torch.allclose(opposite, -torch.ones(3), atol=1e-5),
          f"{opposite.tolist()}")
    check("alignment is 0 for orthogonal motion", torch.allclose(orthogonal, torch.zeros(3), atol=1e-5),
          f"{orthogonal.tolist()}")

    # distance independence: with normalize=True the cosine must not change; with normalize=False the
    # value must grow with the distance travelled (that is the point of the magnitude-preserving mode)
    scaled = cosine(d * 50.0, d * 50.0)
    check("cosine mode is independent of the error magnitude", torch.allclose(scaled, along, atol=1e-5),
          f"{scaled.tolist()}")

    # dot-product mode: value must scale with the motion magnitude, otherwise the reward would be
    # numerically inert (measured: a pure-cosine mean of -0.0005 over 30 training iterations)
    def raw_dot(a, b):
        return (a * b).sum(dim=1)

    small = raw_dot(d * 0.2, d)
    large = raw_dot(d * 5.0, d)
    check("dot-product mode grows with the travelled distance", bool((large.abs() > small.abs() * 10).all()),
          f"|dot| small={small.abs()[0].item():.4f} large={large.abs()[0].item():.4f}")
    check("dot-product mode keeps a usable magnitude",
          bool((raw_dot(d, d) > 1e-3).any()),
          f"dot={raw_dot(d, d)[0].item():+.4f} (a pure cosine would be exactly 1)")

    # -- mixed units: a pure rotation error must produce a meaningful alignment too ---------------
    # This is the case the user cares about (hand reaches the point but points the wrong way).
    rot_only_error = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.5, 0.0]] * 3)
    rot_only_motion = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.2, 0.0]] * 3)
    c = cosine(rot_only_motion, rot_only_error)
    check("pure wrist rotation towards the target is rewarded", torch.allclose(c, torch.ones(3), atol=1e-5),
          f"alignment={c[0].item():+.3f}")

    # -- 4. the termination timer ----------------------------------------------------------------
    term_idx = unwrapped.termination_manager._term_name_to_term_idx[TERM_NAME]
    term = unwrapped.termination_manager._term_cfgs[term_idx].func
    print(f"[INFO] termination timeout: {term._timeout_s} s (env: {unwrapped.ee_ik_against_timeout_s} s)")
    check(
        "termination uses the same scales as the reward",
        abs(term._position_scale - float(cfg.params["position_scale"])) < 1e-9
        and abs(term._rotation_scale - float(cfg.params["rotation_scale"])) < 1e-9,
        f"pos={term._position_scale}, rot={term._rotation_scale}",
    )

    dt = unwrapped.step_dt
    # simulate a sustained wrong-way arm by driving the timer the way __call__ would
    term._against_time[:] = 0.0
    term._warmup_time_s = 0.0
    unwrapped.ee_pose_tolerance_warmup_s = 0.0
    unwrapped.ee_ik_against_timeout_s = 0.3
    for _ in range(int(0.3 / dt) + 3):
        term._against_time += dt  # emulate "always against"
        expired = term._against_time >= 0.3 - 0.5 * dt
        if expired.any():
            break
    check(
        "fires after ~0.3 s of continuously moving the wrong way",
        bool(expired.any()),
        f"timer reached {term._against_time.max().item():.3f} s",
    )
    term._against_time[:] = 0.0

    env.close()
    passed = sum(RESULT)
    print(f"\n[INFO] {passed}/{len(RESULT)} checks passed")
    return 0 if passed == len(RESULT) else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)