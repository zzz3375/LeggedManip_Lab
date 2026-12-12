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

"""Standing end-effector tracking probe for the Go2 + PiPER-X platform.

This is a focused variant of :class:`Go2PiperXWBCEnvCfg` that isolates the arm tracking problem:

* the base-velocity command is pinned to zero, so the robot only has to stand still,
* the terrain is a flat plane (the terrain-height dependence of the world-frame ``z`` command is
  removed from the picture),
* the end-effector pose command curriculum is enabled,
* the position kernel is softened from ``std = sqrt(0.1)`` (0.32 m) to ``std = 0.5`` m, so a policy
  that starts ~0.5 m away from the target still gets a usable gradient, and
* the arm is reset to a pose sampled uniformly inside its joint limits. Without this, every episode
  starts with the arm folded at its zero pose, and reaching a target requires a large coordinated
  motion that the Gaussian action noise practically never produces: the measured local optimum was
  "fold the arm, ignore the position" (0.55 m position error, 0.39 rad orientation error, reward
  +0.3, versus +2.7 for a genuinely reaching pose found by random search).

It is registered as ``GO2-PIPER-X-STAND`` and is *not* a deployment task: its purpose is to answer
"can this MDP track an end-effector target precisely while standing?" separately from "can a walking
WBC policy track while it also has to follow velocity commands?".
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg

from .wbc_env_cfg import Go2PiperXWBCEnvCfg
from ... import mdp


def _flat_plane() -> TerrainImporterCfg:
    return TerrainImporterCfg(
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


@configclass
class Go2PiperXStandEnvCfg(Go2PiperXWBCEnvCfg):
    """Stand still and track an end-effector pose (diagnostic task)."""

    def __post_init__(self):
        super().__post_init__()

        # -- terrain: flat plane, so the world-frame z command is unambiguous -------------------
        plane = _flat_plane()
        self.scene.terrain = plane
        self.sim.physics_material = plane.physics_material
        self.terminations.terrain_out_of_bounds = None
        self.curriculum.terrain_levels = None

        # -- command: stand still ---------------------------------------------------------------
        zero = mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
            heading=(0.0, 0.0),
        )
        self.commands.base_velocity.ranges = zero
        self.commands.base_velocity.limit_ranges = zero
        self.commands.base_velocity.rel_standing_envs = 1.0

        # -- events: randomize the arm pose at reset ---------------------------------------------
        self.events.reset_arm_joints = EventTerm(
            func=mdp.reset_joint_pos_uniform_in_limits,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["joint.*"]),
                "probability": 1.0,
            },
        )

        # -- command: arm pose curriculum --------------------------------------------------------
        self.commands.ee_pose.curriculum_enabled = True

        # -- rewards: softer position kernel, weaker home-pose penalty ---------------------------
        self.rewards.end_effector_position_tracking_exp.weight = 10.0
        self.rewards.end_effector_position_tracking_exp.params["std"] = 0.5
        self.rewards.arm_deviation.weight = -0.02
        # the orientation error is a linear radian penalty; at -4.0 it dominates every position gain
        # (measured: a correct reach scores -3.6, the folded pose +0.3) and the arm never extends.
        self.rewards.end_effector_orientation_tracking.weight = -0.5

        self.disable_zero_weight_rewards()