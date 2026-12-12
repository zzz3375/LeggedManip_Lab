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

"""GO2-PIPER-X rough-terrain WBC with the arm-tracking fixes (task id ``GO2-PIPER-X-WBC-V2``).

``GO2-PIPER-X-WBC`` keeps the upstream recipe. This variant keeps the same terrain, observation
layout (210 = 70 x 3) and action layout (18) but changes the things that kept the arm from tracking
in the upstream configuration:

1. **Arm reset randomization** - every episode used to start with the arm folded at its zero pose.
   Reaching a commanded point from there needs a large coordinated motion that the Gaussian action
   noise rarely produces, and the exponential position kernel is ~0 at the resulting 0.5 m error.
   The arm is now reset to a pose sampled uniformly inside its joint limits (50% of the envs), so
   the policy observes near-target states and gets a usable position gradient.
2. **Position-dominant reward** - ``position`` weight 4.5 -> 10.0 with ``std`` 0.32 -> 0.5 m, and
   ``orientation`` weight -4.0 -> -0.5. Measured on a correctly reaching arm pose: the position
   term gains ~6 but the original orientation penalty costs -9.5, so the reward optimum was the
   folded pose (0.55 m position error) rather than reaching (4 cm).
3. **Weaker home-pose penalty** for the arm (``arm_deviation`` -0.1 -> -0.02), so holding the arm
   away from the zero pose is not penalised while it tracks.
4. **Standing height above the feet** - the upstream rough-terrain config removes the world-frame
   base-height reward (it would penalise climbing) and nothing replaces it, so when the robot has
   to stand still it sinks to a 0.13 m base height instead of standing. The height is measured above
   the mean foot height instead, which is terrain independent and needs no height scan.
5. **Terrain-relative z command** - the upstream command samples z as an absolute world height; on
   the rough terrain most of the z = 0.2-0.75 m box lies below the local surface, so it is
   unreachable. z now means the height above the local ground (mean foot height) and the reward
   uses the same reference. The observation layout is unchanged (210 = 70 x 3).

The pose-command curriculum (``ee_pose.curriculum_enabled``) is also enabled; it widens the command
box by 5 cm whenever the tracked position reward exceeds 80% of its weight.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .wbc_env_cfg import Go2PiperXWBCEnvCfg
from ... import mdp


@configclass
class Go2PiperXWBCV2EnvCfg(Go2PiperXWBCEnvCfg):
    """Rough-terrain WBC with the end-effector tracking fixes."""

    def __post_init__(self):
        super().__post_init__()

        # -- exploration: do not always start with the arm folded -------------------------------
        self.events.reset_arm_joints = EventTerm(
            func=mdp.reset_joint_pos_uniform_in_limits,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["joint.*"]),
                "probability": 0.5,
            },
        )

        # -- reward balance: position first, orientation as a soft regulariser -------------------
        self.rewards.end_effector_position_tracking_exp.weight = 10.0
        self.rewards.end_effector_position_tracking_exp.params["std"] = 0.5
        self.rewards.end_effector_orientation_tracking.weight = -0.5
        self.rewards.arm_deviation.weight = -0.02

        # -- standing height above the feet ------------------------------------------------------
        # (a squared penalty: the exponential kernel with a 2 cm scale had no gradient at the
        #  0.15 m height error the policy actually reaches, so the robot stayed squatting)
        self.rewards.track_base_height_exp = RewTerm(
            func=mdp.base_height_above_feet_l2,
            weight=-60.0,
            params={"target_height": 0.30},
        )

        # -- self-paced command box -------------------------------------------------------------
        self.commands.ee_pose.curriculum_enabled = True

        # -- terrain-relative z command ----------------------------------------------------------
        # The upstream command interprets z as an absolute *world* height. On the 8 m x 8 m rough
        # terrain the robot stands at 0-1.5 m, so most of the z = 0.2-0.75 m workspace is below the
        # local surface: those targets are physically unreachable and only inflate the error. The z
        # command now means "height above the local ground", estimated from the mean foot height,
        # and the reward uses the same reference. Nothing is added to the observation, so the
        # deployment layout stays at 210 = 70 x 3.
        self.commands.ee_pose.ground_relative_z = True
        self.commands.ee_pose.ground_body_name = ".*_foot"
        self.rewards.end_effector_position_tracking_exp.params["ground_relative_z"] = True
        self.rewards.end_effector_position_tracking_exp.params["ground_body_name"] = ".*_foot"


@configclass
class Go2PiperXWBCV2EnvCfg_PLAY(Go2PiperXWBCV2EnvCfg):
    """Evaluation variant (small scene, full command ranges, spawns anywhere)."""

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
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None