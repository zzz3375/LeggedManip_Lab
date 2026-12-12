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

from __future__ import annotations
from typing import TYPE_CHECKING, Literal
import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp.events import _randomize_prop_by_op

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_rigid_body_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    inertia_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
    min_principal_moment: float = 1.0e-9,
):
    """Randomize the inertia tensors of the bodies by adding, scaling, or setting random values.

    The randomization is applied to the *principal moments* of inertia (the eigenvalues of the
    inertia tensor), not to the raw ``(xx, yy, zz)`` diagonal entries. The tensor is decomposed,
    each principal moment is randomized independently, and the tensor is reconstructed from the
    original principal axes.

    This is required for correctness: a body whose inertia tensor has off-diagonal components of
    the same order as its diagonal entries (``link4`` of the PiPER-X arm, for instance) is
    positive-definite but *not* diagonally dominant. Scaling only the ``xx``/``yy``/``zz`` entries
    of such a tensor breaks positive-definiteness, and PhysX then rejects the result with::

        PhysX error: PxRigidBody::setMassSpaceInertiaTensor(): components must be non-negative

    Scaling the principal moments instead keeps the tensor positive-definite by construction, since
    every principal moment of a valid inertia tensor is positive.

    .. tip::
        This function uses CPU tensors to assign the body inertias. It is recommended to use this function
        only during the initialization of the environment.

    Args:
        min_principal_moment: Lower bound applied to the principal moments after randomization, in
            kg*m^2. Only relevant for the ``add`` and ``abs`` operations, which can otherwise produce
            non-positive moments. Must be positive.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # get the current inertia tensors of the bodies (num_assets, num_bodies, 9 for articulations or 9 for rigid objects)
    inertias = asset.root_physx_view.get_inertias()

    # apply randomization on default values
    inertias[env_ids[:, None], body_ids, :] = asset.data.default_inertia[
        env_ids[:, None], body_ids, :
    ].clone()

    # the 9 components are column-major, i.e. ``flat[col * 3 + row]``, so transposing after the
    # reshape yields the usual ``[row, col]`` matrix layout. Both this and the tensors below are
    # kept flat over (environment, body) pairs so that they stay aligned with each other.
    tensors = inertias[env_ids[:, None], body_ids, :].reshape(-1, 3, 3).transpose(-1, -2)
    # symmetrize to remove the float32 round-trip asymmetry before the eigendecomposition
    tensors = 0.5 * (tensors + tensors.transpose(-1, -2))

    # decompose into principal axes (columns of the eigenvectors) and principal moments
    # (eigenvalues, returned in ascending order)
    principal_moments, principal_axes = torch.linalg.eigh(tensors.double())

    # randomize each principal moment independently. The helper needs a 2D input, hence the
    # column slice; ``dim_0_ids=None`` randomizes every environment/body pair.
    for idx in range(3):
        principal_moments[:, idx : idx + 1] = _randomize_prop_by_op(
            principal_moments[:, idx : idx + 1],
            inertia_distribution_params,
            None,
            slice(None),
            operation=operation,
            distribution=distribution,
        )

    # guard against non-positive moments (only reachable with the ``add``/``abs`` operations)
    principal_moments.clamp_(min=min_principal_moment)

    # reconstruct the tensor from the randomized moments in the original principal axes
    reconstructed = principal_axes @ torch.diag_embed(principal_moments) @ principal_axes.transpose(-1, -2)
    # back to column-major flat components, reshaped to the (env, body, 9) indexing result
    inertias[env_ids[:, None], body_ids, :] = (
        reconstructed.transpose(-1, -2).reshape(len(env_ids), len(body_ids), 9).to(inertias.dtype)
    )

    # set the inertia tensors into the physics simulation
    asset.root_physx_view.set_inertias(inertias, env_ids)

def reset_joint_pos_uniform_in_limits(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    probability: float = 1.0,
) -> None:
    """Reset the selected joints to a random pose sampled uniformly inside their soft limits.

    The default reset (`reset_joints_by_scale` around the nominal pose) leaves the arm folded at
    its zero configuration in every episode. For a 6-DOF arm reaching from a folded pose to a
    commanded point is a large coordinated motion that the Gaussian action noise rarely produces, so
    `exp(-|e|^2/std^2)` position tracking gets no gradient and the policy converges to the folded
    pose (a local optimum that the orientation term alone rewards). Sampling the arm pose at reset
    lets the policy *observe* the reward of near-target states and escape that optimum.

    Args:
        env: The environment instance.
        env_ids: The environment ids to reset, or None for all.
        asset_cfg: The articulation and joints to randomize.
        probability: Fraction of the selected environments that get a random pose.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)
    joint_ids = asset_cfg.joint_ids

    joint_pos = asset.data.joint_pos[env_ids].clone()
    joint_vel = asset.data.joint_vel[env_ids].clone()

    lo = asset.data.soft_joint_pos_limits[env_ids][:, joint_ids, 0]
    hi = asset.data.soft_joint_pos_limits[env_ids][:, joint_ids, 1]
    sample = lo + (hi - lo) * torch.rand_like(lo)

    apply = torch.rand(env_ids.shape[0], device=asset.device) < probability
    sample = torch.where(apply.unsqueeze(-1), sample, joint_pos[:, joint_ids])
    joint_pos[:, joint_ids] = sample
    joint_vel[:, joint_ids] = 0.0

    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
