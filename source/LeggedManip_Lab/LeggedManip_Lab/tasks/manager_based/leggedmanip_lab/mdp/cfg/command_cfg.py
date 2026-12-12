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

from isaaclab.utils import configclass

from isaaclab.envs.mdp.commands import (
    UniformPoseCommandCfg as UniformPoseCommandBaseCfg,
)
from isaaclab.envs.mdp.commands import (
    UniformVelocityCommandCfg as UniformVelocityCommandBaseCfg,
)
from ..pose_command_wbc import UniformPoseWBCCommand
from ..pose_command_b import UniformBodyPoseCommand

# -- pose
@configclass
class UniformPoseCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type  = UniformBodyPoseCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False
    root_name: str = "link0"

@configclass
class UniformPoseWBCCommandCfg(UniformPoseCommandBaseCfg):

    class_type: type  = UniformPoseWBCCommand

    ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""
    limit_ranges: UniformPoseCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    link_name: str = "link0"
    """The name of the root body, which serves as the reference frame for the command."""
    curriculum_enabled: bool = False
    ground_relative_z: bool = False
    """If True, ``pos_z`` is the height **above the local ground** instead of an absolute world height.

    The ground height under the robot is estimated from the mean world z of ``ground_body_name``
    (default: the four feet), so the command stays reachable when the robot stands on stairs, boxes
    or slopes. With ``False`` the legacy behaviour (absolute world z) is reproduced.
    """
    ground_body_name: str = ".*_foot"
    """Bodies whose mean world height approximates the local ground when ``ground_relative_z`` is set."""


# -- velocity
@configclass
class UniformVelocityCommandCfg(UniformVelocityCommandBaseCfg):
    """Configuration for the uniform velocity command generator."""

    ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The initial range"""

    limit_ranges: UniformVelocityCommandBaseCfg.Ranges = None  # type: ignore
    """The range limit """
    curriculum_enabled: bool = False
