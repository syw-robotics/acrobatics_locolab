from isaaclab.utils import configclass

from z_rl.adaptor.isaaclab import (
    ZRlMLPModelCfg,
    ZRlOnPolicyRunnerCfg,
    ZRlPpoAlgorithmCfg,
    ZRlSymmetryCfg,
)


@configclass
class Go2WPPOBaseRunnerCfg(ZRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 500
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    algorithm = ZRlPpoAlgorithmCfg(
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        entropy_coef_decay={ "start_iter": 1000, "interval": 20,
                           "factor": 0.99, "end_coef": 0.005 },
        learning_rate=1.0e-3,
        max_grad_norm=1.0,
        optimizer="muon_adamw",
        use_cuda_graph=True,
        use_mixed_precision=True,
        use_fused_ppo_loss=True,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        symmetry_augmentation=True,
        symmetry_cfg=ZRlSymmetryCfg(
            use_mirror_loss=False,
            log_mirror_loss=True,
            mirror_loss_log_interval=100,
        ),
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


@configclass
class Go2WHandStandPPORunnerCfg(Go2WPPOBaseRunnerCfg):
    experiment_name = "go2w_hand_stand"


@configclass
class Go2WFootStandPPORunnerCfg(Go2WPPOBaseRunnerCfg):
    experiment_name = "go2w_foot_stand"


@configclass
class Go2WFlipTrackingPPORunnerCfg(Go2WPPOBaseRunnerCfg):
    experiment_name = "go2w_flip_tracking"

    def __post_init__(self):
        # The full-body tracking observations have no mirror transforms.
        self.algorithm.entropy_coef = 0.005
        self.algorithm.symmetry_augmentation = False
        self.algorithm.symmetry_cfg = None
