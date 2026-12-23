from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm

from quad_acrobat.tasks.mdp.stand_mdp import rewards as stand_mdp
from ....unitree_go2.mdp_cfg.stand_mdp_cfg import rewards_cfg as go2
from .. import BASE_LINK_NAME, JOINT_NAMES


@configclass
class HandStandRewardsCfg(go2.HandStandRewardsCfg):
    joint_torques_l2_soft_limit = RewTerm(
        func=stand_mdp.joint_torques_l2_soft_limit,
        weight=-1.0e-4,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
            "torque_limit_nominal": 55.0,
            "soft_joint_torque_limit_factor": 0.80,
            "hard_joint_torque_limit_factor": 0.95,
            "over_soft_limit_scale": 50.0,
            "over_hard_limit_scale": 25.0,
            "torque_clip": 55.0,
        },
    )
    def __post_init__(self):
        self.lin_vel_z_l2.params["asset_cfg"].body_names = [BASE_LINK_NAME]
        self.ang_vel_xy_l2.params["asset_cfg"].body_names = [BASE_LINK_NAME]
        self.base_height_l2.params.update(stand_height=0.35, biped_height=0.58)


@configclass
class FootStandRewardsCfg(go2.FootStandRewardsCfg):

    def __post_init__(self):
        super().__post_init__()
        self.lin_vel_z_l2.params["asset_cfg"].body_names = [BASE_LINK_NAME]
        self.ang_vel_xy_l2.params["asset_cfg"].body_names = [BASE_LINK_NAME]
        self.base_height_l2.params.update(stand_height=0.35, biped_height=0.53)
