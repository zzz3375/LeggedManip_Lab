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

"""Helpers that turn a flat-terrain environment configuration into a terrain environment.

The flat-terrain configurations of the different platforms inherit from
:class:`~LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.leggedmanip_lab_env_cfg.LeggedManipLabEnvCfg`,
which spawns an infinite plane as the ground and tracks the base height in the world frame. On
non-flat terrain both assumptions break, so these helpers:

* swap the ground plane for a procedurally generated terrain (and enable the terrain curriculum),
* attach a downward ray-caster (``height_scanner``) so the policy can perceive the terrain ahead,
* replace the world-frame base-height reward with a terrain-relative one,
* terminate environments that walk off the generated terrain, and
* relax the "keep the base flat" penalty so that the robot can pitch while climbing.

They are meant to be called from the ``__post_init__`` of a platform configuration, *after* the
parent configuration has been initialised.
"""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from . import mdp
from .leggedmanip_lab_env_cfg import LeggedManipLabEnvCfg
from .terrain_cfg import make_terrain_cfg, rough_terrains_cfg, stairs_terrains_cfg

__all__ = [
    "configure_rough_terrain",
    "configure_stairs_terrain",
]


def configure_rough_terrain(
    cfg: LeggedManipLabEnvCfg,
    num_rows: int = 10,
    num_cols: int = 10,
    max_init_terrain_level: int | None = 2,
    difficulty_range: tuple[float, float] = (0.0, 1.0),
    use_height_scan: bool = True,
    height_scan_size: tuple[float, float] = (1.2, 0.9),
    height_scan_resolution: float = 0.15,
    flat_orientation_weight: float = -0.4,
    out_of_bounds_buffer: float = 1.0,
) -> None:
    """Configure `cfg` to train on a mix of stairs, boxes, bumps and slopes (in place).

    Args:
        cfg: The environment configuration to modify. Must already be initialised.
        num_rows: Number of terrain rows. Rows are the curriculum levels.
        num_cols: Number of terrain columns. Every column holds one sub-terrain type.
        max_init_terrain_level: Highest row on which environments spawn at reset. ``None`` spawns
            on any row, which is what evaluation should use.
        difficulty_range: The range of the terrain difficulty.
        use_height_scan: Whether to feed the terrain height scan to the policy and the critic.
            Disable it to keep the observation layout identical to the flat-terrain tasks (the
            MuJoCo deployment scripts only build the flat observation layout).
        height_scan_size: Size (length along x, width along y) of the scan grid in the base frame (in m).
        height_scan_resolution: Grid resolution of the scan (in m).
        flat_orientation_weight: Weight of the flat-base-orientation penalty. Must be less strict
            than on flat terrain so that the robot may pitch on slopes.
        out_of_bounds_buffer: Distance to the terrain border at which the episode is terminated (in m).
    """
    _configure_terrain_common(
        cfg=cfg,
        terrain_generator=rough_terrains_cfg(
            num_rows=num_rows,
            num_cols=num_cols,
            difficulty_range=difficulty_range,
        ),
        max_init_terrain_level=max_init_terrain_level,
        use_height_scan=use_height_scan,
        height_scan_size=height_scan_size,
        height_scan_resolution=height_scan_resolution,
        flat_orientation_weight=flat_orientation_weight,
        out_of_bounds_buffer=out_of_bounds_buffer,
    )


def configure_stairs_terrain(
    cfg: LeggedManipLabEnvCfg,
    num_rows: int = 8,
    num_cols: int = 10,
    max_init_terrain_level: int | None = 2,
    difficulty_range: tuple[float, float] = (0.0, 0.7),
    use_height_scan: bool = True,
    height_scan_size: tuple[float, float] = (1.2, 0.9),
    height_scan_resolution: float = 0.15,
    flat_orientation_weight: float = -0.5,
    out_of_bounds_buffer: float = 1.0,
) -> None:
    """Configure `cfg` to train on simple staircases (in place).

    Compared to :func:`configure_rough_terrain`, the terrain mix is dominated by clean staircases
    with low step heights, which makes this the recommended intermediate task between the flat and
    the rough terrain task.

    Args:
        cfg: The environment configuration to modify. Must already be initialised.
        num_rows: Number of terrain rows. Rows are the curriculum levels.
        num_cols: Number of terrain columns. Every column holds one sub-terrain type.
        max_init_terrain_level: Highest row on which environments spawn at reset. ``None`` spawns
            on any row, which is what evaluation should use.
        difficulty_range: The range of the terrain difficulty.
        use_height_scan: Whether to feed the terrain height scan to the policy and the critic.
        height_scan_size: Size (length along x, width along y) of the scan grid in the base frame (in m).
        height_scan_resolution: Grid resolution of the scan (in m).
        flat_orientation_weight: Weight of the flat-base-orientation penalty.
        out_of_bounds_buffer: Distance to the terrain border at which the episode is terminated (in m).
    """
    _configure_terrain_common(
        cfg=cfg,
        terrain_generator=stairs_terrains_cfg(
            num_rows=num_rows,
            num_cols=num_cols,
            difficulty_range=difficulty_range,
        ),
        max_init_terrain_level=max_init_terrain_level,
        use_height_scan=use_height_scan,
        height_scan_size=height_scan_size,
        height_scan_resolution=height_scan_resolution,
        flat_orientation_weight=flat_orientation_weight,
        out_of_bounds_buffer=out_of_bounds_buffer,
    )


def _configure_terrain_common(
    cfg: LeggedManipLabEnvCfg,
    terrain_generator,
    max_init_terrain_level: int | None,
    use_height_scan: bool,
    height_scan_size: tuple[float, float],
    height_scan_resolution: float,
    flat_orientation_weight: float,
    out_of_bounds_buffer: float,
) -> None:
    """Apply the terrain setup shared by all terrain tasks (in place)."""
    # -- terrain ---------------------------------------------------------------------------------
    cfg.scene.terrain = make_terrain_cfg(terrain_generator, max_init_terrain_level)
    cfg.sim.physics_material = cfg.scene.terrain.physics_material

    # -- terrain height perception ----------------------------------------------------------------
    if use_height_scan:
        cfg.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(
                resolution=height_scan_resolution,
                size=height_scan_size,
            ),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            update_period=cfg.decimation * cfg.sim.dt,
        )
        # the policy perceives the terrain (as a normalized offset w.r.t. the nominal ground level),
        # the critic sees it without noise
        cfg.observations.policy.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 1.0),
        )
        cfg.observations.critic.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )
    else:
        cfg.scene.height_scanner = None
        cfg.observations.policy.height_scan = None
        cfg.observations.critic.height_scan = None

    # -- rewards ---------------------------------------------------------------------------------
    # the base height must be tracked relative to the local terrain, not the world frame.
    # without a height scan the world-frame version is the only available option, so it stays.
    if cfg.rewards.track_base_height_exp is not None and use_height_scan:
        cfg.rewards.track_base_height_exp.func = mdp.base_height_tracking_terrain
        cfg.rewards.track_base_height_exp.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
    # allow the torso to pitch while climbing
    if cfg.rewards.flat_orientation_l2 is not None:
        cfg.rewards.flat_orientation_l2.weight = flat_orientation_weight

    # -- curriculum ------------------------------------------------------------------------------
    cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

    # -- terminations ----------------------------------------------------------------------------
    cfg.terminations.terrain_out_of_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": out_of_bounds_buffer},
    )