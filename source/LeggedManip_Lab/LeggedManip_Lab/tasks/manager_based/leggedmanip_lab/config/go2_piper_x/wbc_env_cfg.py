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

"""Whole-body control for the Go2 + AgileX PiPER-X — rough terrain, deployable observation layout.

This is the single Go2 + PiPER-X task. It combines the base-velocity command with the end-effector
pose command and trains on the procedural rough terrain (stairs, boxes, bumps and slopes) with the
terrain curriculum.

The policy uses the *deployment* observation layout, i.e. exactly what ``mujoco/deploy/deploy_mujoco``
assembles on the real robot::

    policy observation = 210 = (3 + 3 + 18 + 18 + 18 + 3 + 7) x 3 history frames
    action             = 18  = 12 leg joints + 6 arm joints

There is no terrain height scan in the observation, so the policy is blind to the terrain. For that
reason the terrain helper is called with ``use_height_scan=False`` and the world-frame base-height
reward is removed: on stairs a world-frame height target would penalise climbing. If the robot crouches
or sags during rough-terrain training, add a terrain-relative height estimate (e.g. derived from the
foot positions) instead of re-enabling the world-frame term.

The end-effector pose command is the WBC one (``UniformPoseWBCCommandCfg``): the pose target is sampled
in the ``link0`` frame (z in the world frame) and the commanded orientation is derived from the target
direction, so position and orientation are consistent by construction. The matching reward is
``position_command_error_exp`` (xy in ``link0``, z in the world).
"""

from isaaclab.utils import configclass

from ...leggedmanip_lab_env_cfg import LeggedManipLabEnvCfg
from LeggedManip_Lab.assets.go2_piper_x.go2_piper_x_articulation_cfg import GO2_PIPER_X_CFG
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.terrain_env_cfgs import (
    configure_rough_terrain,
)

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.leggedmanip_lab_env_cfg import *


@configclass
class WBCCommandsCfg:
    """Command specifications for the MDP."""

    ee_pose = mdp.command_cfg.UniformPoseWBCCommandCfg(
        asset_name="robot",
        body_name="end_effector",
        resampling_time_range=(8.0, 10.0),
        debug_vis=True,
        ranges=mdp.command_cfg.UniformPoseWBCCommandCfg.Ranges(
            pos_x=(0.4, 0.45),
            pos_y=(-0.05, 0.05),
            pos_z=(0.5, 0.5),  # world frame
            roll=(-0.0, 0.0),
            pitch=(-0.0, -0.0),  # depends on end-effector axis
            yaw=(-0.0, -0.0),
        ),
        limit_ranges=mdp.command_cfg.UniformPoseWBCCommandCfg.Ranges(
            pos_x=(0.45, 0.7),
            pos_y=(-0.35, 0.35),
            pos_z=(0.2, 0.75),  # world frame, reachable band on 18 cm steps
            roll=(-3.14 / 3, 3.14 / 3),
            pitch=(-3.14 / 4, 3.14 / 4),  # depends on end-effector axis
            yaw=(-3.14 / 6, 3.14 / 6),
        ),
    )

    base_velocity = mdp.command_cfg.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        debug_vis=True,
        heading_command=False,
        ranges=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.2, 0.2),
            lin_vel_y=(-0.2, 0.2),
            ang_vel_z=(-0.2, 0.2),
            heading=(-0.0, 0.0),
        ),
        limit_ranges=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.6, 0.6),
            ang_vel_z=(-1.0, 1.0),
            heading=(-0.0, 0.0),
        ),
    )


@configclass
class Go2PiperXWBCEnvCfg(LeggedManipLabEnvCfg):
    """Go2 + PiPER-X whole-body control on rough terrain (blind, deployable 210-dim policy)."""

    commands: WBCCommandsCfg = WBCCommandsCfg()

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # scene
        self.scene.robot: ArticulationCfg = GO2_PIPER_X_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )

        # terrain: rough mix (stairs, boxes, bumps, slopes) + terrain curriculum.
        # use_height_scan=False keeps the 210-dim deployment observation layout.
        configure_rough_terrain(self, use_height_scan=False)

        # events
        self.events.push_robot = None

        # commands
        # (curricula stay disabled: the full command ranges are used from the first step)
        # Enabling the end-effector curriculum alone does not fix the arm tracking: the upstream
        # recipe rewarded "survive" over "reach" (measured 0.55 -> 0.86 m position error with the arm
        # held up as a counterweight). See `wbc_v2_env_cfg.py` for the tracking fixes and
        # `wbc_v3_env_cfg.py` for the hard constraint now used by `GO2-PIPER-X-WBC`.
        # self.commands.ee_pose.curriculum_enabled = True

        # actions
        self.actions.joint_pos.scale = 0.25
        self.actions.joint_pos.clip = {".*": (-10.0, 10.0)}

        # rewards
        # mixed-frame end-effector tracking that pairs with the WBC pose command
        # (xy in the link0 frame, z in the world frame).
        self.rewards.end_effector_position_tracking_exp.func = mdp.position_command_error_exp
        self.rewards.end_effector_position_tracking_exp.weight = 4.5
        self.rewards.end_effector_orientation_tracking.weight = -4.0
        self.rewards.track_lin_vel_xy_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.weight = 2.5
        # blind policy: a world-frame height target would penalise climbing on stairs, so drop it.
        self.rewards.track_base_height_exp = None
        self.rewards.feet_long_air.weight = -1.0
        self.rewards.air_time_variance.weight = -1.5

        # terminals
        self.disable_zero_weight_rewards()


class Go2PiperXWBCEnvCfg_PLAY(Go2PiperXWBCEnvCfg):
    """Evaluation variant of :class:`Go2PiperXWBCEnvCfg`."""

    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly on the whole terrain instead of the easy rows
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.curriculum = True
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # use the full command ranges
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.ee_pose.ranges = self.commands.ee_pose.limit_ranges
        # do not terminate on contact, so that a fallen robot can be inspected
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None
