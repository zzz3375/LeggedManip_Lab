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

"""Reward functions for the legged manipulation environment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import isaaclab.utils.math as math_utils

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import (
    axis_angle_from_quat,
    combine_frame_transforms,
    quat_conjugate,
    quat_error_magnitude,
    quat_mul,
    quat_apply_inverse,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Task rewards — end-effector pose tracking
# ---------------------------------------------------------------------------


def _current_tolerance(env: ManagerBasedRLEnv, fallback: float) -> float:
    """Resolve the end-effector tolerance shared by the reward and termination terms.

    ``env.ee_pose_tolerance`` is the single source of truth: the tolerance-based termination
    initialises it and the ``ee_pose_tolerance_levels`` curriculum tightens it at runtime. Reading it
    through one helper (instead of an implicit ``getattr`` in every term) keeps the reward and the
    termination from drifting apart, which would make the policy optimise a different quantity than
    the one it is judged on.
    """
    return float(getattr(env, "ee_pose_tolerance", fallback))


def position_command_b_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward end-effector position tracking in the robot's body frame (link0 frame)
    using an exponential kernel.

    The position error is computed in the body frame so the policy is invariant to
    the robot's world-frame orientation.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_idx = asset.find_bodies("link0")[0][0]
    end_effector_curr_pos_b = (
        asset.data.body_pos_w[:, asset_cfg.body_ids[0]]
        - asset.data.body_pos_w[:, root_idx]
    )
    end_effector_curr_pos_b = quat_apply_inverse(
        asset.data.body_quat_w[:, root_idx], end_effector_curr_pos_b
    )
    ee_pos_err = torch.abs(end_effector_curr_pos_b[:, :3] - command[:, :3])
    return torch.exp(-torch.sum(torch.square(ee_pos_err) / (std**2), dim=1))


def end_effector_position_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    link0_name: str = "link0",
    ground_relative_z: bool = False,
    ground_body_name: str = ".*_foot",
) -> torch.Tensor:
    """End-effector position error relative to the pose command, in the mixed WBC frame.

    XY is expressed in the ``link0`` frame; Z is either an absolute world height (legacy) or a
    height **above the local ground** (mean world z of ``ground_body_name``, by default the feet),
    matching :class:`UniformPoseWBCCommand` with the same flag.

    This is the single definition of "how far is the end effector from its target" that both the
    tracking reward (:func:`position_command_error_exp`) and the tolerance-based termination
    (``mdp.EndEffectorPoseTrackingOutOfTolerance``) use. Sharing it is what makes those two
    consistent: a penalty/termination that measured the error differently from the reward would
    silently contradict the objective the policy is optimising.

    Returns:
        The signed error vector of shape ``(num_envs, 3)`` in metres.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    ee_id = asset_cfg.body_ids[0]
    link0_id, _ = asset.find_bodies(link0_name)
    link0_id = link0_id[0]
    command = env.command_manager.get_command(command_name)

    ee_pos_w = asset.data.body_pos_w[:, ee_id]
    link0_pos_w = asset.data.body_pos_w[:, link0_id]
    link0_quat_w = asset.data.body_quat_w[:, link0_id]

    # XY error in link0 frame
    end_effector_curr_pos_link0 = quat_apply_inverse(
        link0_quat_w, ee_pos_w - link0_pos_w
    )
    pos_error_xy = end_effector_curr_pos_link0[:, :2] - command[:, :2]
    # Z error: world height (legacy) or height above the local ground
    if ground_relative_z:
        ground_ids, _ = asset.find_bodies(ground_body_name)
        ground_z = asset.data.body_pos_w[:, ground_ids, 2].mean(dim=1)
        pos_error_z = (ee_pos_w[:, 2] - ground_z).unsqueeze(1) - command[:, 2:3]
    else:
        pos_error_z = (ee_pos_w[:, 2] - command[:, 2]).unsqueeze(1)
    return torch.cat([pos_error_xy, pos_error_z], dim=-1)


def position_command_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg,
    link0_name: str = "link0",
    ground_relative_z: bool = False,
    ground_body_name: str = ".*_foot",
) -> torch.Tensor:
    """Reward end-effector position tracking in a mixed coordinate frame.

    Uses :func:`end_effector_position_error` for the error, so the reward and the tolerance-based
    termination always agree on what "tracking" means. See that function for the frame conventions.
    """
    pos_error = end_effector_position_error(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        link0_name=link0_name,
        ground_relative_z=ground_relative_z,
        ground_body_name=ground_body_name,
    )
    error_sq = torch.sum(torch.square(pos_error), dim=1)
    return torch.exp(-error_sq / (std**2))


def position_command_error_excess(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float,
    asset_cfg: SceneEntityCfg,
    link0_name: str = "link0",
    ground_relative_z: bool = False,
    ground_body_name: str = ".*_foot",
    normalize_by_tolerance: bool = True,
) -> torch.Tensor:
    """Penalize the part of the end-effector position error that exceeds ``tolerance``.

    A *deadband* penalty: as long as the end effector is within ``tolerance`` of the commanded
    point the term is exactly zero, and beyond it the penalty grows linearly with the excess.
    This is the complement of the exponential tracking kernel, which is flat and gradient-free
    far from the target (``exp(-d^2/std^2)`` with ``std = 0.5 m`` is already ~0.13 at 0.5 m) and
    could therefore be outweighed by the other penalties while the arm sat folded.

    Args:
        tolerance: Radius of the accepted band, in metres, expressed with the same metric as
            :func:`end_effector_position_error` (mixed link0/world frame). When the environment
            carries an ``ee_pose_tolerance`` attribute (set by
            :class:`~.terminations.EndEffectorPoseTrackingOutOfTolerance` and updated by the
            ``ee_pose_tolerance_levels`` curriculum) that value wins, so the deadband and the
            termination can never disagree about where the accepted band is.
        normalize_by_tolerance: If True, the excess is divided by ``tolerance``, so the term is
            "how many tolerance radii away" the end effector is (dimensionless, 1.0 at
            ``2 * tolerance``). This makes the weight interpretable independently of the
            tolerance.
    """
    tolerance = _current_tolerance(env, tolerance)
    pos_error = end_effector_position_error(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        link0_name=link0_name,
        ground_relative_z=ground_relative_z,
        ground_body_name=ground_body_name,
    )
    excess = (torch.norm(pos_error, dim=1) - tolerance).clamp(min=0.0)
    if normalize_by_tolerance:
        # guard the normalisation: a tolerance of 0 (debugging / a degenerate curriculum) would
        # otherwise produce inf or nan rewards and poison the value estimate
        excess = excess / max(tolerance, 1.0e-6)
    return excess


def orientation_command_error(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize end-effector orientation error using the shortest-path quaternion distance."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_b = command[:, 3:7]
    des_quat_w = quat_mul(asset.data.root_quat_w, des_quat_b)
    curr_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    return quat_error_magnitude(curr_quat_w, des_quat_w)


# ---------------------------------------------------------------------------
# Task rewards — IK-direction alignment (end-effector pose, translation + rotation)
# ---------------------------------------------------------------------------

# The 6D pose error is split into a position part (metres) and a rotation part (radians). Adding the
# two directly would let the rotation dominate by an order of magnitude, since a 0.1 m error and a
# 0.1 rad error are not comparable. Each part is therefore divided by its own reference scale before
# being combined, which turns the alignment signal into a dimensionless direction cosine in [-1, 1].
DEFAULT_POSITION_SCALE = 0.10  # m
DEFAULT_ROTATION_SCALE = 0.50  # rad


def end_effector_pose_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    link0_name: str = "link0",
    ground_relative_z: bool = False,
    ground_body_name: str = ".*_foot",
) -> tuple[torch.Tensor, torch.Tensor]:
    """End-effector pose error relative to the command, as (position error, rotation error vector).

    The position part reuses :func:`end_effector_position_error`, so it is bit-identical to the
    tracking reward and the tolerance termination. The rotation part is the shortest-arc axis-angle
    vector that rotates the current end-effector orientation onto the commanded one, in the world
    frame; its norm is the angle in radians (the same quantity
    :func:`orientation_command_error` returns, only with the direction kept).

    Implements the first-order inverse kinematics target. For a differential IK step
    ``dq = J^+ e`` the resulting end-effector motion is ``J dq = e``, i.e. the pose error itself -- so
    the direction a correct IK solution would move the end effector in is exactly the (scaled) pose
    error. Using the error directly avoids having to invert the jacobian (and with it every
    floating-base row/column layout question), while giving the same target direction.

    Returns:
        ``(position_error, rotation_error)`` each of shape ``(num_envs, 3)``; position in metres,
        rotation as an axis-angle vector in radians (world frame).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    link0_id = asset.find_bodies(link0_name)[0][0]
    link0_quat_w = asset.data.body_quat_w[:, link0_id]
    ee_id = asset_cfg.body_ids[0]

    pos_error = end_effector_position_error(
        env,
        command_name=command_name,
        asset_cfg=asset_cfg,
        link0_name=link0_name,
        ground_relative_z=ground_relative_z,
        ground_body_name=ground_body_name,
    )

    # Rotation error, expressed in the link0 frame so it is directly comparable to the position error
    # (which is also link0-relative for its xy part) and to a link0-frame velocity.
    #
    # The error must rotate the *current* orientation onto the *desired* one, i.e. its rotation matrix
    # is R_des @ R_cur^T. Getting that order backwards produces the opposite direction (the reward then
    # pays for moving away from the target), which is exactly the bug a correlation test caught.
    des_quat_w = quat_mul(link0_quat_w, command[:, 3:7])
    curr_quat_w = asset.data.body_quat_w[:, ee_id]
    rot_error_w = axis_angle_from_quat(quat_mul(des_quat_w, quat_conjugate(curr_quat_w)))
    # world -> link0: rotate the axis into the link0 frame
    rot_error = quat_apply_inverse(link0_quat_w, rot_error_w)
    return pos_error, rot_error


class EndEffectorIKAlignment(ManagerTermBase):
    """Reward moving the end effector along the IK direction towards the commanded pose.

    The signal is the direction cosine between the pose error (the direction differential IK would move
    the end effector in) and the motion actually realized over the last control step::

        delta_p_gt = normalize([pos_error / position_scale, rot_error / rotation_scale])
        delta_p    = normalize([d_pos     / position_scale, d_rot     / rotation_scale])
        reward     = delta_p . delta_p_gt

    Both increments are 6D (3 position + 3 rotation) and each part is divided by its own reference
    scale. The scales do not cancel: they set the *relative* weight of translation and rotation, so a
    0.1 m position error and a 0.5 rad rotation error count as equally urgent. Being a cosine, the
    result is in ``[-1, 1]`` and independent of how far the end effector is from its target, which keeps
    the weight meaningful at every distance. The magnitude of the motion is already shaped by the
    position reward and the effort / action-rate penalties.

    Why this is a class: ``delta_p`` is the *realized* displacement, so the term has to remember the
    previous end-effector pose. Using the instantaneous velocity instead would be a different (and much
    weaker) signal -- at the instant the reward is evaluated the velocity has not yet produced the
    displacement it is being credited for -- and a correlation test against the next-step pose-error
    change confirmed it anticorrelates as expected only with the true displacement. The cache is
    cleared on episode reset, so an episode never compares poses across the reset boundary.

    Why the magnitude is kept by default: normalising *both* vectors to a pure direction cosine makes the
    term scale invariant, and a 30-iteration training run then showed a mean value of -0.0005 -- the
    mechanism was correct (it anticorrelates with the pose-error increase) but its contribution to the
    return was negligible, so the policy could not feel it. Paying ``delta_p . delta_p_gt`` in the
    scale-normalised units keeps translation and rotation comparable (a 0.1 m error and a 0.5 rad error
    weigh equally) while the value still grows with how far the arm actually moved towards the target,
    which is the quantity worth rewarding. ``normalize=True`` recovers the pure cosine if a bounded
    signal is wanted instead.

    Why the error is the IK target: for a differential IK step ``dq = J^+ e`` the resulting motion is
    ``J dq = e``, i.e. the pose error itself. So the direction a correct IK solution would move the end
    effector in is exactly the (scaled) pose error, and no jacobian -- nor any floating-base row/column
    layout assumption -- is needed.

    Args:
        position_scale: Reference position error (m), sets the translation weight.
        rotation_scale: Reference rotation error (rad), sets the rotation weight.
        normalize: If True, return the direction cosine in ``[-1, 1]`` (scale invariant). If False
            (default), return the scale-normalised dot product, which keeps the magnitude of the
            realised motion and therefore carries a usable reward signal.
        min_error: Normalized-error threshold below which the target direction is numerical noise. The
            error vector is dimensionless, so ``1e-3`` means "1 % of a reference scale from the target";
            below that the term returns 0 rather than amplifying noise into a meaningless sign.

    Returns:
        The alignment, shape ``(num_envs,)``.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._command_name: str = params["command_name"]
        self._asset_cfg: SceneEntityCfg = params["asset_cfg"]
        self._position_scale: float = params.get("position_scale", DEFAULT_POSITION_SCALE)
        self._rotation_scale: float = params.get("rotation_scale", DEFAULT_ROTATION_SCALE)
        self._link0_name: str = params.get("link0_name", "link0")
        self._ground_relative_z: bool = params.get("ground_relative_z", False)
        self._ground_body_name: str = params.get("ground_body_name", ".*_foot")
        self._min_error: float = params.get("min_error", 1.0e-3)
        self._normalize: bool = bool(params.get("normalize", False))

        self._prev_pose: torch.Tensor | None = None  # (num_envs, 7) position + quaternion
        # Whether the cached pose belongs to the current episode. Cleared on reset; an environment
        # whose cache is invalid reports 0 for one step (so the increment never spans a reset) and
        # becomes valid again on the next call.
        self._prev_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # publish for inspection / correlation scripts
        env.ee_ik_alignment_term = self

    def reset(self, env_ids=None) -> None:
        """Invalidate the cached pose for environments that were reset."""
        if env_ids is None:
            self._prev_valid[:] = False
        else:
            self._prev_valid[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        position_scale: float = DEFAULT_POSITION_SCALE,
        rotation_scale: float = DEFAULT_ROTATION_SCALE,
        link0_name: str = "link0",
        ground_relative_z: bool = False,
        ground_body_name: str = ".*_foot",
        min_error: float = 1.0e-3,
        normalize: bool = False,
    ) -> torch.Tensor:
        del command_name, asset_cfg, position_scale, rotation_scale
        del link0_name, ground_relative_z, ground_body_name, min_error, normalize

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

        # current pose (world frame) and the realized increment since the previous step
        curr_pos = asset.data.body_pos_w[:, ee_id]
        curr_quat = asset.data.body_quat_w[:, ee_id]
        curr_pose = torch.cat([curr_pos, curr_quat], dim=1)

        if self._prev_pose is None:
            self._prev_pose = curr_pose.clone()
            self._prev_valid[:] = True
            return torch.zeros(self.num_envs, device=self.device)

        d_pos = curr_pos - self._prev_pose[:, :3]
        # rotation increment: R_cur @ R_prev^T, in world, then into the link0 frame (same frame as the
        # rotation error and the xy position error)
        d_quat = quat_mul(curr_quat, quat_conjugate(self._prev_pose[:, 3:7]))
        d_rot_w = axis_angle_from_quat(d_quat)
        link0_quat_w = asset.data.body_quat_w[:, asset.find_bodies(self._link0_name)[0][0]]
        d_rot = quat_apply_inverse(link0_quat_w, d_rot_w)

        delta = torch.cat(
            [d_pos / self._position_scale, d_rot / self._rotation_scale], dim=1
        )

        norm_delta = torch.linalg.norm(delta, dim=1)
        norm_dir = torch.linalg.norm(direction, dim=1).clamp(min=1e-9)
        dot = torch.sum(delta * direction, dim=1)
        if self._normalize:
            alignment = dot / (norm_delta.clamp(min=1e-9) * norm_dir)
        else:
            # scale-normalised dot product: keeps how far the arm actually moved towards the target,
            # so the term carries a usable magnitude (see the class docstring)
            alignment = dot

        # undefined direction near the target; and an environment whose cache does not belong to the
        # current episode makes no claim (its increment would span a reset)
        alignment = torch.where(norm_delta < 1e-9, torch.zeros_like(alignment), alignment)
        alignment = torch.where(norm_dir < self._min_error, torch.zeros_like(alignment), alignment)
        alignment = torch.where(~self._prev_valid, torch.zeros_like(alignment), alignment)

        # roll the cache forward; the pose is now a valid reference for the next step
        self._prev_pose = curr_pose.clone()
        self._prev_valid[:] = True

        env.ee_ik_alignment = alignment
        return alignment


# ---------------------------------------------------------------------------
# Task rewards — base velocity / height tracking
# ---------------------------------------------------------------------------


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward base linear velocity tracking (xy axes) using an exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_error = torch.sum(
        torch.square(
            env.command_manager.get_command(command_name)[:, :2]
            - asset.data.root_lin_vel_b[:, :2]
        ),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward base yaw-rate tracking using an exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2]
        - asset.data.root_ang_vel_b[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def base_height_tracking(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward maintaining the base at a target height above the ground."""
    asset: RigidObject = env.scene[asset_cfg.name]
    curr_height = asset.data.root_pos_w[:, 2]
    height_error = torch.abs(target_height - curr_height)
    return torch.exp(-height_error / std)


def base_height_tracking_terrain(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward maintaining the base at a target height above the *local* terrain.

    The terrain height under the robot is estimated from a downward ray-caster (``height_scanner``).
    This is required on non-flat terrain, where the world-frame base height changes whenever the
    robot climbs or descends a step.

    Args:
        env: The environment instance.
        target_height: The desired base height above the terrain (in m).
        std: The exponential kernel scale (in m).
        sensor_cfg: The scene entity configuration of the terrain height scanner.
        asset_cfg: The scene entity configuration of the robot.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    # mean hit height of the scan under the robot; rays that missed the terrain return inf,
    # so fall back to the world-frame height for those environments
    terrain_height = torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
    terrain_height = torch.where(
        torch.isfinite(terrain_height),
        terrain_height,
        torch.zeros_like(terrain_height),
    )
    curr_height = asset.data.root_pos_w[:, 2] - terrain_height
    height_error = torch.abs(target_height - curr_height)
    return torch.exp(-height_error / std)


# ---------------------------------------------------------------------------
# Root penalties
# ---------------------------------------------------------------------------


def lin_vel_z_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize z-axis base linear velocity (undesired vertical motion)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize xy-axis base angular velocity (undesired roll/pitch rotation)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def flat_orientation_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize non-flat base orientation by penalizing the xy-components of projected gravity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


# ---------------------------------------------------------------------------
# Joint penalties
# ---------------------------------------------------------------------------


def joint_torques_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize summed joint torques using L2 squared kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1
    )


def joint_torques_max(
    env: ManagerBasedRLEnv,
    joint_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the maximum absolute torque within a joint group.

    Useful for applying different penalty strengths per joint group (hip, thigh, calf, arm).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_indices, _ = asset.find_joints(joint_names)
    torques = asset.data.applied_torque[:, joint_indices]
    max_abs_torque = torch.max(torch.abs(torques), dim=1).values
    return torch.square(max_abs_torque)


def joint_acc_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joint accelerations using L2 squared kernel for smooth motion."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def joint_power(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize mechanical power (|torque * velocity|) to encourage energy efficiency."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(
            asset.data.joint_vel[:, asset_cfg.joint_ids]
            * asset.data.applied_torque[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )


def joint_deviation_l1(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joints deviating from their default positions using L1 kernel.

    Active only when the robot is upright (projected_gravity_z < -0.7).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    reward = torch.sum(torch.abs(angle), dim=1)
    reward *= (-env.scene["robot"].data.projected_gravity_b[:, 2]) > 0.7
    return reward


def joint_mirror(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]
) -> torch.Tensor:
    """Penalize asymmetry between mirrored joint pairs (e.g. front-right vs rear-left).

    Uses cached joint indices for efficiency.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if (
        not hasattr(env, "joint_mirror_joints_cache")
        or env.joint_mirror_joints_cache is None
    ):
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair]
            for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        diff = torch.sum(
            torch.square(
                asset.data.joint_pos[:, joint_pair[0][0]]
                - asset.data.joint_pos[:, joint_pair[1][0]]
            ),
            dim=-1,
        )
        reward += diff
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    reward *= (
        torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    )
    return reward


def joint_pos_limits(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joints that exceed their soft position limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    out_of_limits = -(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    out_of_limits += (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


# ---------------------------------------------------------------------------
# Action penalties
# ---------------------------------------------------------------------------


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of actions for smooth control."""
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
    )


# ---------------------------------------------------------------------------
# Feet / gait rewards
# ---------------------------------------------------------------------------


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize lateral foot sliding when feet are in contact with the ground."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footvel_translated = asset.data.body_lin_vel_w[
        :, asset_cfg.body_ids, :
    ] - asset.data.root_lin_vel_w[:, :].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(
        env.num_envs, len(asset_cfg.body_ids), 3, device=env.device
    )
    for i in range(len(asset_cfg.body_ids)):
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_leteral_vel = torch.sqrt(
        torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)
    ).view(env.num_envs, -1)
    reward = torch.sum(foot_leteral_vel * contacts, dim=1)
    reward *= (
        torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    )
    return reward


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Reward feet spending time in the air above a threshold (encourages stepping).

    No reward when the velocity command is near zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[
        :, sensor_cfg.body_ids
    ]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    reward *= (
        torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    )
    return reward


def feet_long_air_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    max_air_time: float = 0.5,
) -> torch.Tensor:
    """Penalize feet that stay airborne longer than max_air_time."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.data.current_air_time is None:
        return torch.zeros(env.num_envs, device=env.device)
    current_air = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    excess = torch.clamp(current_air - max_air_time, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def air_time_variance_penalty(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize variance in foot air/contact times for symmetric gait."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )

def base_height_above_feet(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    foot_body_names: str = ".*_foot",
) -> torch.Tensor:
    """Reward the base height measured relative to the *feet*, not to the world frame.

    The rough-terrain WBC configuration drops the world-frame height reward (it would penalise
    climbing). Without any height term the policy is free to sink: measured on flat ground with a
    zero velocity command, the Go2 settles at a 0.13 m base height (nominal ~0.35 m), i.e. it
    squats instead of standing. Measuring the height above the feet works on any terrain and needs
    no height scan, so it keeps the deployment observation layout unchanged.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_ids, _ = asset.find_bodies(foot_body_names)
    feet_z = asset.data.body_pos_w[:, foot_ids, 2].mean(dim=1)
    curr_height = asset.data.root_pos_w[:, 2] - feet_z
    return torch.exp(-torch.abs(target_height - curr_height) / std)

def base_height_above_feet_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    foot_body_names: str = ".*_foot",
) -> torch.Tensor:
    """Squared base-height error measured above the feet (see :func:ase_height_above_feet).

    The exponential kernel with a 2 cm scale has a negligible gradient at the ~0.15 m height error
    that the policy actually reaches, so a policy that starts squatting never stands up. A squared
    penalty gives a gradient that is linear in the height error instead.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_ids, _ = asset.find_bodies(foot_body_names)
    feet_z = asset.data.body_pos_w[:, foot_ids, 2].mean(dim=1)
    curr_height = asset.data.root_pos_w[:, 2] - feet_z
    return torch.square(target_height - curr_height)
