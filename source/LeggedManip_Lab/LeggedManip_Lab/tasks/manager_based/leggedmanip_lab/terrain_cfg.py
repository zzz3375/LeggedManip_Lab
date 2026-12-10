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

"""Terrain generator configurations used by the rough-terrain and stairs tasks.

The terrains are generated procedurally with Isaac Lab's :class:`~isaaclab.terrains.TerrainGenerator`.
Every sub-terrain comes with a difficulty in ``[0, 1]`` that is interpolated per row when the terrain
curriculum is active, i.e. robots that walk far enough are respawned on a harder row.

All terrain metrics are scaled for a ~35 cm tall quadruped (Unitree Go2) rather than the larger
platforms that Isaac Lab's default :obj:`ROUGH_TERRAINS_CFG` targets.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from .mdp.terrains import MeshStraightStairsTerrainCfg

__all__ = [
    "rough_terrains_cfg",
    "stairs_terrains_cfg",
    "make_terrain_cfg",
]


def make_terrain_cfg(
    terrain_generator: TerrainGeneratorCfg,
    max_init_terrain_level: int | None = 2,
) -> TerrainImporterCfg:
    """Create the terrain importer configuration shared by the rough and stairs tasks.

    Args:
        terrain_generator: The procedural terrain generator configuration.
        max_init_terrain_level: The highest row on which environments are spawned at reset.
            ``None`` spawns environments on any row (used for evaluation).

    Returns:
        The terrain importer configuration.
    """
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=terrain_generator,
        max_init_terrain_level=max_init_terrain_level,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=(
                f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/"
                "TilesMarbleSpiderWhiteBrickBondHoned.mdl"
            ),
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )


def rough_terrains_cfg(
    num_rows: int = 10,
    num_cols: int = 20,
    difficulty_range: tuple[float, float] = (0.0, 1.0),
    curriculum: bool = True,
) -> TerrainGeneratorCfg:
    """Rough terrain mix: stairs, boxes, random bumps and slopes.

    Args:
        num_rows: Number of rows of sub-terrains. Rows also define the curriculum levels.
        num_cols: Number of columns of sub-terrains.
        difficulty_range: The range of the terrain difficulty.
        curriculum: Whether to lay out sub-terrains by increasing difficulty.

    Returns:
        A freshly created terrain generator configuration.
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        color_scheme="none",
        curriculum=curriculum,
        difficulty_range=difficulty_range,
        sub_terrains={
            # ascending / descending staircase pyramids
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.18,
                step_height_range=(0.04, 0.18),
                step_width=0.35,
                platform_width=2.0,
                border_width=1.0,
                holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.14,
                step_height_range=(0.04, 0.18),
                step_width=0.35,
                platform_width=2.0,
                border_width=1.0,
                holes=False,
            ),
            # single-flight stairs (the "simple stairs" from the flat floor to a landing)
            "straight_stairs": MeshStraightStairsTerrainCfg(
                proportion=0.18,
                step_height_range=(0.04, 0.16),
                step_width=0.35,
                num_steps=4,
                platform_width=2.0,
            ),
            # randomly placed boxes of different heights
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.20,
                grid_width=0.45,
                grid_height_range=(0.03, 0.12),
                platform_width=2.0,
            ),
            # non-flat ground with random height noise
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.15,
                noise_range=(0.005, 0.04),
                noise_step=0.005,
                border_width=0.25,
            ),
            # slopes
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.075,
                slope_range=(0.0, 0.3),
                platform_width=2.0,
                border_width=0.25,
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.075,
                slope_range=(0.0, 0.3),
                platform_width=2.0,
                border_width=0.25,
            ),
        },
    )


def stairs_terrains_cfg(
    num_rows: int = 8,
    num_cols: int = 10,
    difficulty_range: tuple[float, float] = (0.0, 0.7),
    curriculum: bool = True,
) -> TerrainGeneratorCfg:
    """Stairs-focused terrain mix: mostly clean staircases of increasing step height.

    Compared to :func:`rough_terrains_cfg`, the sub-terrain mix is dominated by staircases with
    small step heights and the maximum difficulty is lower, so a policy can first learn a stable
    climbing gait before being transferred to the full rough-terrain mix.

    Args:
        num_rows: Number of rows of sub-terrains. Rows also define the curriculum levels.
        num_cols: Number of columns of sub-terrains.
        difficulty_range: The range of the terrain difficulty.
        curriculum: Whether to lay out sub-terrains by increasing difficulty.

    Returns:
        A freshly created terrain generator configuration.
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=10.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        color_scheme="none",
        curriculum=curriculum,
        difficulty_range=difficulty_range,
        sub_terrains={
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.35,
                step_height_range=(0.03, 0.14),
                step_width=0.35,
                platform_width=2.0,
                border_width=1.0,
                holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.15,
                step_height_range=(0.03, 0.12),
                step_width=0.35,
                platform_width=2.0,
                border_width=1.0,
                holes=False,
            ),
            "straight_stairs": MeshStraightStairsTerrainCfg(
                proportion=0.30,
                step_height_range=(0.03, 0.12),
                step_width=0.35,
                num_steps=4,
                platform_width=2.0,
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.10,
                noise_range=(0.0, 0.02),
                noise_step=0.005,
                border_width=0.25,
            ),
            "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                proportion=0.10,
                grid_width=0.45,
                grid_height_range=(0.02, 0.06),
                platform_width=2.0,
            ),
        },
    )


# NOTE: environment configurations must call the factory functions above instead of sharing one
#       module-level object, since the terrain generator mutates its configuration in place
#       (curriculum flag, grid size, border).