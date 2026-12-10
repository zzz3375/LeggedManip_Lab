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

"""Rough-terrain environments for the Go2 + AgileX PiPER-X platform.

The environments reuse the flat-terrain MDP (rewards, commands, observations) and only swap the
ground plane for a procedurally generated rough terrain:

* ``GO2-PIPER-X-Rough`` trains on the full mix (stairs, boxes, bumps and slopes).
* ``GO2-PIPER-X-Stairs`` trains on a stairs-dominated mix with low step heights, which is the
  recommended intermediate task between flat and rough terrain.
"""

from isaaclab.utils import configclass

from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.terrain_env_cfgs import (
    configure_rough_terrain,
    configure_stairs_terrain,
)

from .flat_env_cfg import Go2PiperXFlatEnvCfg


@configclass
class Go2PiperXRoughEnvCfg(Go2PiperXFlatEnvCfg):
    """Go2 + PiPER-X locomotion/manipulation on mixed rough terrain."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # terrain, height perception, rewards, curriculum and terminations
        configure_rough_terrain(self)


class Go2PiperXRoughEnvCfg_PLAY(Go2PiperXRoughEnvCfg):
    """Evaluation variant of :class:`Go2PiperXRoughEnvCfg`."""

    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly on the whole terrain instead of the easy rows
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrain rows to save memory. The columns are kept since each column
        # holds one sub-terrain type (in curriculum mode), so shrinking them would drop terrain types.
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            # keep the difficulty ordering so the terrains still span the full range
            self.scene.terrain.terrain_generator.curriculum = True
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # use the full command ranges
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.ee_pose.ranges = self.commands.ee_pose.limit_ranges
        # do not terminate on contact, so that a fallen robot can be inspected
        self.terminations.base_contact = None
        self.terminations.bad_orientation = None


@configclass
class Go2PiperXStairsEnvCfg(Go2PiperXFlatEnvCfg):
    """Go2 + PiPER-X locomotion/manipulation on simple staircases."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # terrain, height perception, rewards, curriculum and terminations
        configure_stairs_terrain(self)


class Go2PiperXStairsEnvCfg_PLAY(Go2PiperXStairsEnvCfg):
    """Evaluation variant of :class:`Go2PiperXStairsEnvCfg`."""

    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly on the whole terrain instead of the easy rows
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrain rows to save memory (columns hold the sub-terrain types)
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