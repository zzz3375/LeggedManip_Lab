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

"""GO2-PIPER-X rough-terrain WBC with a hard end-effector tracking constraint (``GO2-PIPER-X-WBC-V3``).

The V2 variant (``wbc_v2_env_cfg.py``) fixed the *exploration* side of the arm-tracking problem:
the arm no longer starts folded in every episode, the position term dominates the orientation one,
and the z command is terrain relative. The end effector still loses, because the failure structure of
the task rewards "survive" more than "reach":

* on the latest run of the base task ``GO2-PIPER-X-WBC`` (``2026-12-12_13-54-13``, 4096 envs, 730
  iterations; the hydra config records ``config_name: GO2-PIPER-X-WBC`` and the run's ``params/env.yaml``
  has none of the V2 markers - no ``reset_arm_joints``, no ``base_height_above_feet``,
  ``ground_relative_z: false`` - so it is the unmodified V1 recipe) the end-effector
  position error grew from 0.55 m to 0.86 m while the position reward stayed at ~0.02 of its 10.0
  weight, and
* the termination statistics show what the policy optimised instead: ``time_out`` rose to 0.83 while
  ``base_contact`` / ``bad_orientation`` fell to 0.03 / 0.13. In other words the policy learned to
  stay upright for the whole 20 s episode with the arm held up as a counterweight, and *falling was
  the only hard failure it had to avoid*. Missing the target had no failure semantics at all, and the
  configured rewards contained no termination penalty either, so nothing in the MDP said the arm
  mattered more than staying alive.

This variant changes the failure structure:

1. **Hard tracking constraint** - :class:`...mdp.EndEffectorPoseTrackingOutOfTolerance` terminates the
   episode when the end effector stays outside ``tolerance`` for more than ``timeout_s``. This is the
   ``ee_pose_out_of_tolerance`` termination. Consistently with a new target, the timer restarts
   whenever the pose command is resampled.
2. **Fall and tracking failure cost the same** - a single ``termination_penalty`` reward term
   (``mdp.is_terminated``) charges the same amount for *every* non-time-out termination, so
   ``base_contact``, ``bad_orientation`` and ``ee_pose_out_of_tolerance`` are exactly equivalent in
   cost. Before this variant falling had no explicit penalty at all, only the implicit loss of the
   rest of the episode.
3. **Continuous deadband penalty** - :func:`...mdp.position_command_error_excess` penalises the part
   of the position error beyond ``tolerance`` linearly. The exponential kernel alone is flat far from
   the target (with ``std = 0.5`` m it is already ~0.13 at 0.5 m error), so the deadband supplies the
   gradient that keeps the arm from parking anywhere except near the target while the episode is
   still alive.
4. **Tolerance curriculum** - the constraint starts loose and tightens as the tracking reward
   improves (:func:`...mdp.ee_pose_tolerance_levels`), so an early policy is not killed before it can
   learn to reach. Set ``curriculum.ee_pose_tolerance_levels = None`` for a fixed tolerance.

Intended usage is a *warm start* from an already-tracking policy (V2 checkpoint), because a
from-scratch run under a 0.25 m / 2 s constraint ends most episodes during the first iterations. The
``warmup_time_s`` parameter exists for the from-scratch case.
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from .wbc_v2_env_cfg import Go2PiperXWBCV2EnvCfg
from ... import mdp


@configclass
class Go2PiperXWBCV3EnvCfg(Go2PiperXWBCV2EnvCfg):
    """V2 + a hard end-effector tracking constraint with a termination cost equal to a fall."""

    def __post_init__(self):
        super().__post_init__()

        # -- tracking tolerance (shared by the termination, the deadband penalty and the curriculum) --
        # 0.40 m to start: deliberately loose, because this task is trained from scratch by default and
        # the arm starts ~0.5-0.9 m from the target. The tolerance curriculum below tightens it to
        # 0.10 m once the policy actually tracks. For a warm start from a tracking checkpoint, set
        # this to 0.25 (and `curriculum.ee_pose_tolerance_levels = None` to freeze it).
        self.ee_pose_tolerance = 0.40
        self.ee_pose_tolerance_timeout_s = 2.0

        # Warmup: the constraint is disabled for the first 400 s of *global* simulated time
        # (= 400 / (24 steps/iter * 0.02 s) ~ 833 iterations, independent of num_envs). Without it a
        # from-scratch run ends essentially every episode after 2 s, the value estimate never
        # bootstraps, and the run collapses. With it the robot first learns to stand / walk under the
        # V2 reward balance, then the hard tracking constraint switches on. Set to 0.0 for a warm start
        # from an already-tracking policy.
        self.ee_pose_tolerance_warmup_s = 400.0

        # -- hard constraint: out of tolerance for > timeout_s means the episode failed --------------
        self.terminations.ee_pose_out_of_tolerance = DoneTerm(
            func=mdp.EndEffectorPoseTrackingOutOfTolerance,
            params={
                "command_name": "ee_pose",
                "tolerance": self.ee_pose_tolerance,
                "timeout_s": self.ee_pose_tolerance_timeout_s,
                "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "link0_name": "link0",
                # keep the pose definition identical to the position reward (terrain-relative z)
                "ground_relative_z": True,
                "ground_body_name": ".*_foot",
                # the orientation command convention is not calibrated yet, so the constraint is
                # position-only for now. Set this to e.g. 0.5 rad once it has been verified.
                "orientation_tolerance": None,
                "warmup_time_s": self.ee_pose_tolerance_warmup_s,
            },
        )

        # -- failure costs the same whether the robot falls or loses the target ---------------------
        # This single term covers every non-time-out termination, so fall and tracking failure are
        # literally the same number. Weight -150 -> -150 * dt = -3.0 of return per failure, i.e. ~6%
        # of a full 20 s episode return (~50 in the measured runs). Raise it if the policy still
        # prefers the truncated-but-alive trade-off.
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-150.0)

        # -- continuous deadband penalty beyond the tolerance ---------------------------------------
        # The exponential kernel is ~0 beyond ~1.5 * std, so this term supplies the gradient that
        # tells the arm it is *still* too far while the episode is alive. Kept below the position
        # reward's weight/step so it shapes rather than dominates the objective.
        self.rewards.end_effector_position_deadband = RewTerm(
            func=mdp.position_command_error_excess,
            weight=-10.0,
            params={
                "command_name": "ee_pose",
                "tolerance": self.ee_pose_tolerance,
                "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "link0_name": "link0",
                "ground_relative_z": True,
                "ground_body_name": ".*_foot",
                "normalize_by_tolerance": True,
            },
        )

        # -- IK-direction alignment: reward moving along the direction differential IK would take -----
        # Once the hand reaches the neighbourhood of the target, the exponential position kernel is
        # saturated and the remaining error is mostly *rotational*; a plain rotation penalty still does
        # not say which way to turn. This term pays the direction cosine between the realized 6D motion
        # and the 6D pose error (which is the first-order IK target), so the arm is rewarded for moving
        # towards the commanded pose and for turning the wrist the right way.
        # Shares `position_scale` / `rotation_scale` with the termination below so reward and constraint
        # cannot disagree about what "the right direction" is.
        self.ee_ik_position_scale = 0.10  # m
        self.ee_ik_rotation_scale = 0.50  # rad
        self.rewards.ee_pose_ik_alignment = RewTerm(
            func=mdp.EndEffectorIKAlignment,
            weight=2.0,
            params={
                "command_name": "ee_pose",
                "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "position_scale": self.ee_ik_position_scale,
                "rotation_scale": self.ee_ik_rotation_scale,
                "link0_name": "link0",
                "ground_relative_z": True,
                "ground_body_name": ".*_foot",
            },
        )

        # -- terminate when the arm keeps moving the wrong way --------------------------------------
        # Non-negative alignment = right way (or stationary); only a sustained *negative* run is a
        # failure. Reuses the existing `termination_penalty` above, so "moving away from the target for
        # 1.5 s" costs exactly what falling costs.
        self.ee_ik_against_timeout_s = 1.5
        self.terminations.ee_pose_moving_against_ik = DoneTerm(
            func=mdp.EndEffectorMovingAgainstIK,
            params={
                "command_name": "ee_pose",
                "asset_cfg": SceneEntityCfg("robot", body_names="end_effector"),
                "timeout_s": self.ee_ik_against_timeout_s,
                "position_scale": self.ee_ik_position_scale,
                "rotation_scale": self.ee_ik_rotation_scale,
                "link0_name": "link0",
                "ground_relative_z": True,
                "ground_body_name": ".*_foot",
                "warmup_time_s": self.ee_pose_tolerance_warmup_s,
            },
        )

        # -- tighten the constraint as the tracking improves ----------------------------------------
        # Rate limited on purpose: a from-scratch test run (512 envs, 12 iterations) exposed that
        # tightening on every reset step drove the tolerance from 0.40 m to the floor within 9
        # iterations while the tracking error was still 0.33 m, which would make the constraint kill
        # nearly every episode. `interval_steps=1000` allows one tightening per 1000 global env steps
        # (~42 iterations at 24 steps/iteration), independent of num_envs.
        self.curriculum.ee_pose_tolerance_levels = CurrTerm(
            func=mdp.ee_pose_tolerance_levels,
            params={
                "termination_term_name": "ee_pose_out_of_tolerance",
                "reward_term_name": "end_effector_position_tracking_exp",
                "min_tolerance": 0.15,
                "max_tolerance": 0.40,
                "delta_tolerance": 0.05,
                "interval_steps": 1000,
                "min_episodes": 8,
            },
        )

        self.disable_zero_weight_rewards()


@configclass
class Go2PiperXWBCV3EnvCfg_PLAY(Go2PiperXWBCV3EnvCfg):
    """Evaluation variant: fixed (tight) tolerance, no randomization, full command ranges."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.curriculum = True
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.ee_pose.ranges = self.commands.ee_pose.limit_ranges
        # The Play variants keep the command spam but drop the *failure* terminations, so a rollout
        # can be watched without constant resets. That includes the tracking constraint: for numbers
        # use `scripts/eval_standing_tracking.py`, which measures the tracking error directly (the
        # training rule it was optimised under is `ee_pose_out_of_tolerance`, with a 0.25 m radius and
        # a 2 s dwell; reproduce it by deleting the line below).
        self.curriculum.ee_pose_tolerance_levels = None
        self.terminations.ee_pose_out_of_tolerance = None
        # do not terminate on contact, so that a fallen robot can still be inspected
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None