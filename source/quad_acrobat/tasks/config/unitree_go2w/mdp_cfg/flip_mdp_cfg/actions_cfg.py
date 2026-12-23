from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.tracking import mdp

from quad_acrobat.tasks.mdp.flip_mdp.actions import Go2WLegPositionAction, Go2WWheelVelocityAction

from .. import JOINT_NAMES, PRESERVE_ORDER, WHEEL_JOINT_NAMES


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        class_type=Go2WLegPositionAction,
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale={".*_hip_joint": 0.125, ".*_(thigh|calf)_joint": 0.25},
        use_default_offset=False,
        preserve_order=PRESERVE_ORDER,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        class_type=Go2WWheelVelocityAction,
        asset_name="robot",
        joint_names=WHEEL_JOINT_NAMES,
        scale=8.0,
        use_default_offset=False,
        preserve_order=PRESERVE_ORDER,
    )
