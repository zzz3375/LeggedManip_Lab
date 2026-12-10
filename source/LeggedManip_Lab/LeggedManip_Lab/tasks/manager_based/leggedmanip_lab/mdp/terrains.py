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

"""Sub-module with terrain generation functions specific to this project.

The functions follow the sub-terrain interface of :mod:`isaaclab.terrains`: they take the
terrain difficulty (a value in ``[0, 1]``) and the sub-terrain configuration, and return the
list of meshes that make up the sub-terrain together with the origin (the spawn point) of the
sub-terrain.
"""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass


def straight_stairs_terrain(
    difficulty: float, cfg: MeshStraightStairsTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate a straight (single-flight) staircase with a landing at its top.

    The terrain is a staircase that descends symmetrically along the :math:`\\pm x` direction from a
    flat landing in the middle of the sub-terrain. The :math:`y` direction is flat, so the robot can
    also walk along the treads and around the stairs. The spawn origin is on top of the landing.

    The number of steps is fixed by :attr:`MeshStraightStairsTerrainCfg.num_steps` and the step height
    is interpolated by the terrain difficulty:

    .. math::

        h = h_{\\min} + d \\, (h_{\\max} - h_{\\min})

    Args:
        difficulty: The difficulty of the terrain. This is a value between 0 and 1.
        cfg: The configuration for the terrain.

    Returns:
        A tuple containing the list of tri-meshes of the terrain and the origin of the terrain (in m).
    """
    # resolve terrain configuration
    step_height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    total_height = cfg.num_steps * step_height

    center_x = 0.5 * cfg.size[0]
    center_y = 0.5 * cfg.size[1]
    # the staircase can be narrower than the sub-terrain so that flat gutters remain on both sides
    stairs_width = cfg.size[1] if cfg.stairs_width is None else min(cfg.stairs_width, cfg.size[1])

    # initialize list of meshes
    meshes_list = list()

    # solid base slab: closes the terrain from below and provides the flat floor (z = 0)
    # around the staircase
    slab = trimesh.creation.box(
        (cfg.size[0], cfg.size[1], cfg.slab_thickness),
        trimesh.transformations.translation_matrix((center_x, center_y, -0.5 * cfg.slab_thickness)),
    )
    meshes_list.append(slab)

    # central landing on top of the staircase
    if total_height > 1e-6:
        landing = trimesh.creation.box(
            (cfg.platform_width, stairs_width, total_height),
            trimesh.transformations.translation_matrix((center_x, center_y, 0.5 * total_height)),
        )
        meshes_list.append(landing)

    # staircase treads descending along +/- x
    for k in range(cfg.num_steps):
        tread_top = total_height - (k + 1) * step_height
        # the last rise lands on the floor (already part of the base slab)
        if tread_top <= 1e-6:
            continue
        x_inner = 0.5 * cfg.platform_width + k * cfg.step_width
        for sign in (1.0, -1.0):
            x_center = center_x + sign * (x_inner + 0.5 * cfg.step_width)
            tread = trimesh.creation.box(
                (cfg.step_width, stairs_width, tread_top),
                trimesh.transformations.translation_matrix((x_center, center_y, 0.5 * tread_top)),
            )
            meshes_list.append(tread)

    # origin of the terrain: center of the landing, at the landing height
    origin = np.array([center_x, center_y, total_height])

    return meshes_list, origin


@configclass
class MeshStraightStairsTerrainCfg(SubTerrainBaseCfg):
    """Configuration for a straight staircase mesh terrain with a top landing."""

    function = straight_stairs_terrain

    step_height_range: tuple[float, float] = (0.06, 0.14)
    """The minimum and maximum height of the steps (in m)."""

    step_width: float = 0.35
    """The width (depth) of the steps (in m)."""

    num_steps: int = 4
    """The number of steps of the staircase (per side)."""

    platform_width: float = 2.0
    """The width of the landing at the center of the terrain along x (in m)."""

    stairs_width: float | None = 4.0
    """The width of the staircase along y (in m).

    If the staircase is narrower than the sub-terrain, flat gutters remain on both sides of it so
    that the robot can also walk around the stairs. If None, the staircase spans the full sub-terrain.
    """

    slab_thickness: float = 0.2
    """The thickness of the slab below the staircase (in m)."""