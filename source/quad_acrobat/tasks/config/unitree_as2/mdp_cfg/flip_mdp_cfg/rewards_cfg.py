from isaaclab.utils import configclass

from ....unitree_go2.mdp_cfg.flip_mdp_cfg import RewardsCfg as Go2RewardsCfg


@configclass
class RewardsCfg(Go2RewardsCfg):
    def __post_init__(self):
        self.joint_torques_l2_soft_limit.params.update(
            torque_limit_nominal=55.0,
            soft_joint_torque_limit_factor=0.85,
            torque_clip=55.0,
        )
