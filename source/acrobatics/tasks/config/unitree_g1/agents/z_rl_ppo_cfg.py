from isaaclab.utils import configclass

from z_rl.adaptor.isaaclab import (
    ZRlMLPModelCfg,
    ZRlOnPolicyRunnerCfg,
    ZRlPpoAlgorithmCfg,
)


@configclass
class G1FlipTrackingPPORunnerCfg(ZRlOnPolicyRunnerCfg):
    experiment_name = "g1_flip_tracking"
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 500
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    algorithm = ZRlPpoAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=1.0e-3,
        max_grad_norm=1.0,
        optimizer="muon_adamw",
        use_cuda_graph=True,
        use_mixed_precision=True,
        use_fused_ppo_loss=True,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        symmetry_augmentation=False,
    )
    actor = ZRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=ZRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        init_weights=0.01,  # Use orthogonal init
    )
    critic = ZRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        init_weights=0.01,  # Use orthogonal init
    )
