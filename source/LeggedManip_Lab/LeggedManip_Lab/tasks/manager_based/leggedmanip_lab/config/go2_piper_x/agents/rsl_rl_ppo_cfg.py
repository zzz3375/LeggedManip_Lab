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

from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


# The default Go2 + PiPER-X recipe (the one `GO2-PIPER-X-WBC` runs, see config/go2_piper_x/__init__.py).
# A run under the tracking constraint ends episodes earlier than 20 s, so the useful data per iteration
# is smaller than in the old unconstrained recipe; more iterations are allowed accordingly.
@configclass
class Go2PiperXWBCPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    check_for_nan = True
    max_iterations = 12000
    save_interval = 1000

    experiment_name = "go2_piper_x_wbc_rough"
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            std_type="log",
        ),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,
            std_type="log",
        ),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

# Standing end-effector tracking probe (see config/go2_piper_x/stand_env_cfg.py)
@configclass
class Go2PiperXStandPPORunnerCfg(Go2PiperXWBCPPORunnerCfg):
    max_iterations = 2000
    experiment_name = "go2_piper_x_stand_probe"

# Rough-terrain WBC variant with the arm-tracking fixes (see wbc_v2_env_cfg.py)
@configclass
class Go2PiperXWBCV2PPORunnerCfg(Go2PiperXWBCPPORunnerCfg):
    experiment_name = "go2_piper_x_wbc_rough_v2"

# Rough-terrain WBC with the hard end-effector tracking constraint (see wbc_v3_env_cfg.py).
# A run under the constraint ends episodes much earlier than 20 s, so the per-iteration sample count
# is the same but the useful data per iteration is smaller; more iterations are allowed.
@configclass
class Go2PiperXWBCV3PPORunnerCfg(Go2PiperXWBCV2PPORunnerCfg):
    max_iterations = 12000
    experiment_name = "go2_piper_x_wbc_rough_v3"
