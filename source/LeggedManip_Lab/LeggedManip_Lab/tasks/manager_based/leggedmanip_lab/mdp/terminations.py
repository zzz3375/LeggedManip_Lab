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

"""Task-specific terminations for the legged manipulation environments.

The functions and classes here complement :mod:`isaaclab.envs.mdp.terminations`; they are re-exported
through :mod:`LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp`, so a task config can refer to
them as ``mdp.<name>``.

The important one is :class:`EndEffectorPoseTrackingOutOfTolerance`. It turns "the end effector has
stayed off its target for too long" into an episode failure, i.e. into the same kind of event as
falling over, instead of something the policy can silently ignore.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.math import axis_angle_from_quat, quat_apply_inverse, quat_conjugate, quat_mul

from .rewards import (
    _current_tolerance,
    end_effector_position_error,
    end_effector_pose_error,
    orientation_command_error,
    DEFAULT_POSITION_SCALE,
    DEFAULT_ROTATION_SCALE,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class EndEffectorPoseTrackingOutOfTolerance(ManagerTermBase):
    """Terminate when the end effector stays outside its pose tolerance for longer than a timeout.

    This is a *stateful* termination term: it keeps a per-environment timer of how long the end
    effector has been continuously out of tolerance, and fires once that timer reaches ``timeout_s``.
    A stateless ``error > threshold`` termination would instead kill the episode on every transient
    overshoot, which makes the task unlearnable and destroys the value estimate.

    Why this term exists
    --------------------
    Measured on ``GO2-PIPER-X-WBC`` (run ``2026-12-12_13-54-13``, 4096 envs, rough terrain): over 730
    iterations the end-effector position error *grew* from 0.55 m to 0.86 m while the position reward
    stayed at ~0.02 of its 10.0 weight, and the termination distribution says why. ``time_out``
    climbed to 0.83 while ``base_contact``/``bad_orientation`` fell to 0.03/0.13: the policy learned
    to survive the full 20 s episode, holding the arm up as a counterweight, and falling was the only
    hard failure it had to avoid. Missing the target had no failure semantics at all.

    This term puts the manipulation objective on the same footing as the locomotion one: with it,
    "cannot reach the target" ends the episode exactly like "fell over" does, and the
    ``termination_penalty`` reward term charges the same price for both.

    Interaction with command resampling
    -----------------------------------
    A freshly sampled target is normally far from the current end-effector pose, so the timer is
    reset whenever the pose command changes (including the first sample after an episode reset). The
    constraint is therefore "reach each new target, and stop drifting off it for more than
    ``timeout_s``" rather than "never be far from anything".

    Tolerance source of truth
    -------------------------
    The accepted radius is read from ``env.ee_pose_tolerance`` when that attribute exists, so a
    curriculum term (``mdp.ee_pose_tolerance_levels``) can tighten it at runtime and the termination,
    the deadband penalty and the reward all agree on one number. The ``tolerance`` parameter is the
    fallback (and is what the term initialises the attribute from). The timeout is resolved the same
    way through ``env.ee_pose_tolerance_timeout_s``.

    Args:
        command_name: Name of the pose command term (``"ee_pose"``).
        tolerance: Accepted position error radius, in metres, in the same metric as the tracking
            reward (xy in the ``link0`` frame, z in the world frame or above the local ground
            depending on ``ground_relative_z``). It must use the same metric as
            ``position_command_error_exp`` / ``position_command_error_excess``, otherwise the
            termination would contradict the reward.
        timeout_s: How long the end effector may stay continuously outside ``tolerance`` before the
            episode is terminated, in seconds of simulated time.
        asset_cfg: The robot articulation.
        link0_name: Reference body for the xy part of the position error.
        ground_relative_z: Must match the pose command and position reward settings.
        ground_body_name: Bodies used to estimate the local ground when ``ground_relative_z``.
        orientation_tolerance: Accepted orientation error in radians, or ``None`` to ignore the
            orientation in this term. The WBC variants keep the orientation penalty deliberately
            loose because the orientation command convention of the PiPER-X end effector is not
            calibrated yet; a tight gate here would reintroduce the "folded arm is optimal" local
            optimum. ``None`` by default.
        warmup_time_s: Global simulated time during which this term never fires. Use it when the
            constraint is too strict for a from-scratch run (the robot first learns to stand and
            walk, then the hard tracking constraint switches on). ``0.0`` disables the warmup, i.e.
            the constraint is active from the first step.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._command_name: str = params["command_name"]
        self._tolerance: float = params["tolerance"]
        self._timeout_s: float = params["timeout_s"]
        self._asset_cfg: SceneEntityCfg = params["asset_cfg"]
        self._link0_name: str = params.get("link0_name", "link0")
        self._ground_relative_z: bool = params.get("ground_relative_z", False)
        self._ground_body_name: str = params.get("ground_body_name", ".*_foot")
        self._orientation_tolerance: float | None = params.get("orientation_tolerance", None)
        self._warmup_time_s: float = params.get("warmup_time_s", 0.0)

        # publish the tolerance as the single source of truth for the related reward terms
        if not hasattr(env, "ee_pose_tolerance"):
            env.ee_pose_tolerance = self._tolerance
        # same for the timeout and the warmup: kept on the environment so they can be adjusted at
        # runtime (and read by inspection scripts) without re-instantiating the term
        if not hasattr(env, "ee_pose_tolerance_timeout_s"):
            env.ee_pose_tolerance_timeout_s = self._timeout_s
        if not hasattr(env, "ee_pose_tolerance_warmup_s"):
            env.ee_pose_tolerance_warmup_s = self._warmup_time_s

        # per-environment timer of "continuously out of tolerance", in seconds
        self._out_of_tolerance_time = torch.zeros(self.num_envs, device=self.device)
        # command resample counter as seen at the previous step, used to detect a new target
        self._last_command_counter: torch.Tensor | None = None
        # debug quantities, readable by inspection scripts (not logged automatically)
        self.metrics: dict[str, torch.Tensor] = {}

    def reset(self, env_ids=None) -> None:
        """Clear the timers of the environments that are reset."""
        if env_ids is None:
            self._out_of_tolerance_time[:] = 0.0
        else:
            self._out_of_tolerance_time[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        tolerance: float,
        timeout_s: float,
        asset_cfg: SceneEntityCfg,
        link0_name: str = "link0",
        ground_relative_z: bool = False,
        ground_body_name: str = ".*_foot",
        orientation_tolerance: float | None = None,
        warmup_time_s: float = 0.0,
    ) -> torch.Tensor:
        # The manager validates this signature against the configured params, so every parameter has
        # to be listed. They were consumed in __init__; only the ones that may change at runtime (the
        # tolerance, which a curriculum tightens) are re-read from their live source.
        del command_name, timeout_s, asset_cfg, link0_name, ground_body_name, warmup_time_s
        tolerance = _current_tolerance(env, tolerance)

        # -- position error, with the exact same definition as the tracking reward ------------------
        pos_error = end_effector_position_error(
            env,
            command_name=self._command_name,
            asset_cfg=self._asset_cfg,
            link0_name=self._link0_name,
            ground_relative_z=self._ground_relative_z,
            ground_body_name=self._ground_body_name,
        )
        out_of_tolerance = torch.norm(pos_error, dim=1) > tolerance

        if self._orientation_tolerance is not None:
            ori_error = orientation_command_error(
                env, command_name=self._command_name, asset_cfg=self._asset_cfg
            )
            out_of_tolerance |= ori_error > self._orientation_tolerance

        # -- a new target is a new attempt: the time limit restarts ---------------------------------
        command_term = env.command_manager.get_term(self._command_name)
        command_counter = command_term.command_counter
        if self._last_command_counter is None:
            # the first call is the first step, right after the reset that sampled the target
            self._last_command_counter = command_counter.clone()
            self._out_of_tolerance_time[:] = 0.0
        else:
            resampled = command_counter != self._last_command_counter
            self._out_of_tolerance_time[resampled] = 0.0
            self._last_command_counter = command_counter.clone()

        # -- advance or clear the timers -------------------------------------------------------------
        self._out_of_tolerance_time[out_of_tolerance] += env.step_dt
        self._out_of_tolerance_time[~out_of_tolerance] = 0.0

        self.metrics["out_of_tolerance_ratio"] = out_of_tolerance.float().mean()
        self.metrics["out_of_tolerance_time_max"] = self._out_of_tolerance_time.max()

        # -- the constraint itself --------------------------------------------------------------------
        # A timer in seconds (instead of a step count) keeps the rule independent of the decimation.
        # The tolerance on the comparison absorbs the float32 accumulation error of the running sum:
        # with step_dt = 0.02, `100 * 0.02` evaluates to 1.9999988 in float32, so an exact `>=` would
        # fire one step late on every episode. Half a step is well below any physically meaningful
        # timing difference and makes the timeout exact.
        timeout_s = float(getattr(env, "ee_pose_tolerance_timeout_s", self._timeout_s))
        expired = self._out_of_tolerance_time >= timeout_s - 0.5 * env.step_dt
        warmup_s = float(getattr(env, "ee_pose_tolerance_warmup_s", self._warmup_time_s))
        if warmup_s > 0.0 and (env.common_step_counter * env.step_dt) < warmup_s:
            # global warmup: let the robot learn to stand / walk before the constraint bites
            expired = torch.zeros_like(expired)
        return expired


class EndEffectorMovingAgainstIK(ManagerTermBase):
    """Terminate when the end effector keeps moving *against* the IK direction for too long.

    The companion reward (:func:`~.rewards.pose_command_ik_alignment`) pays the direction cosine
    between the realized end-effector motion and the direction differential IK would move it in. A
    positive value means "the last action moved the end effector towards the commanded pose"; a
    persistently negative value means the arm is being driven *away* from the target -- typically the
    policy discovered that retreating into a folded posture is a cheap way to keep the torso upright,
    which is exactly the failure this task must not allow.

    Like the tolerance termination this is *stateful*: it accumulates the time the alignment stays
    negative and fires only when that run exceeds ``timeout_s``. A stateless "alignment < 0" would
    fire on the noise around zero (any step where the arm is momentarily stationary has an undefined
    direction) and make the task unlearnable.

    The timer is cleared when:
      * the alignment is non-negative (the arm is going the right way, or is stationary), and
      * the pose command is resampled (a new target gets a fresh window), and
      * the environment is reset.

    Args:
        command_name: Name of the pose command term (``"ee_pose"``).
        asset_cfg: The robot articulation, with ``body_ids`` naming the end effector.
        timeout_s: How long the alignment may stay negative before the episode is terminated (s).
        position_scale: Reference position error (m); must match the reward term, otherwise this
            termination and the reward would measure different directions.
        rotation_scale: Reference rotation error (rad); must match the reward term.
        link0_name: Reference body for the position error (must match the reward term).
        ground_relative_z: Must match the pose command and position reward settings.
        ground_body_name: Bodies used to estimate the local ground when ``ground_relative_z``.
        warmup_time_s: Global simulated time during which this term never fires.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._command_name: str = params["command_name"]
        self._asset_cfg: SceneEntityCfg = params["asset_cfg"]
        self._timeout_s: float = params["timeout_s"]
        self._position_scale: float = params.get("position_scale", DEFAULT_POSITION_SCALE)
        self._rotation_scale: float = params.get("rotation_scale", DEFAULT_ROTATION_SCALE)
        self._link0_name: str = params.get("link0_name", "link0")
        self._ground_relative_z: bool = params.get("ground_relative_z", False)
        self._ground_body_name: str = params.get("ground_body_name", ".*_foot")
        self._warmup_time_s: float = params.get("warmup_time_s", 0.0)

        if not hasattr(env, "ee_ik_against_timeout_s"):
            env.ee_ik_against_timeout_s = self._timeout_s

        # per-environment timer of "continuously moving the wrong way", in seconds
        self._against_time = torch.zeros(self.num_envs, device=self.device)
        self._last_command_counter: torch.Tensor | None = None
        # previous end-effector pose, needed to measure the realized motion (same reasoning as the
        # alignment reward: an instantaneous velocity is not the displacement being credited)
        self._prev_pose: torch.Tensor | None = None
        self._prev_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.metrics: dict[str, torch.Tensor] = {}

    def reset(self, env_ids=None) -> None:
        """Clear the timers of the environments that are reset."""
        if env_ids is None:
            self._against_time[:] = 0.0
            self._prev_valid[:] = False
        else:
            self._against_time[env_ids] = 0.0
            self._prev_valid[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        timeout_s: float,
        position_scale: float = DEFAULT_POSITION_SCALE,
        rotation_scale: float = DEFAULT_ROTATION_SCALE,
        link0_name: str = "link0",
        ground_relative_z: bool = False,
        ground_body_name: str = ".*_foot",
        warmup_time_s: float = 0.0,
    ) -> torch.Tensor:
        del command_name, timeout_s, asset_cfg, position_scale, rotation_scale
        del link0_name, ground_relative_z, ground_body_name, warmup_time_s

        asset: RigidObject = env.scene[self._asset_cfg.name]
        ee_id = self._asset_cfg.body_ids[0]
        pos_error, rot_error = end_effector_pose_error(
            env,
            command_name=self._command_name,
            asset_cfg=self._asset_cfg,
            link0_name=self._link0_name,
            ground_relative_z=self._ground_relative_z,
            ground_body_name=self._ground_body_name,
        )
        direction = torch.cat(
            [pos_error / self._position_scale, rot_error / self._rotation_scale], dim=1
        )
        # realized motion since the last control step, in the same frames and units as the error
        curr_pos = asset.data.body_pos_w[:, ee_id]
        curr_quat = asset.data.body_quat_w[:, ee_id]
        curr_pose = torch.cat([curr_pos, curr_quat], dim=1)
        link0_quat_w = asset.data.body_quat_w[:, asset.find_bodies(self._link0_name)[0][0]]

        if self._prev_pose is None:
            self._prev_pose = curr_pose.clone()
            self._prev_valid[:] = True
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        d_pos = curr_pos - self._prev_pose[:, :3]
        d_rot_w = axis_angle_from_quat(quat_mul(curr_quat, quat_conjugate(self._prev_pose[:, 3:7])))
        d_rot = quat_apply_inverse(link0_quat_w, d_rot_w)
        delta = torch.cat([d_pos / self._position_scale, d_rot / self._rotation_scale], dim=1)

        norm_delta = torch.linalg.norm(delta, dim=1)
        norm_dir = torch.linalg.norm(direction, dim=1)
        # Only a *meaningful* backward motion counts: near the target, or while (nearly) stationary,
        # the direction cosine is undefined and must not start the timer.
        moving = (norm_delta > 1.0e-6) & (norm_dir > 1.0e-3) & self._prev_valid
        alignment = torch.sum(delta * direction, dim=1) / (norm_delta.clamp(min=1e-9) * norm_dir.clamp(min=1e-9))
        against = moving & (alignment < 0.0)

        # roll the pose cache forward
        self._prev_pose = curr_pose.clone()
        self._prev_valid[:] = True

        # a new target is a new attempt
        command_counter = env.command_manager.get_term(self._command_name).command_counter
        if self._last_command_counter is None:
            self._last_command_counter = command_counter.clone()
            self._against_time[:] = 0.0
        else:
            resampled = command_counter != self._last_command_counter
            self._against_time[resampled] = 0.0
            self._last_command_counter = command_counter.clone()

        self._against_time[against] += env.step_dt
        self._against_time[~against] = 0.0

        self.metrics["against_ratio"] = against.float().mean()
        self.metrics["against_time_max"] = self._against_time.max()

        timeout_s = float(getattr(env, "ee_ik_against_timeout_s", self._timeout_s))
        expired = self._against_time >= timeout_s - 0.5 * env.step_dt
        warmup_s = float(getattr(env, "ee_pose_tolerance_warmup_s", self._warmup_time_s))
        if warmup_s > 0.0 and (env.common_step_counter * env.step_dt) < warmup_s:
            expired = torch.zeros_like(expired)
        return expired