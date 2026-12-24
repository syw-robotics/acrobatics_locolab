from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.tracking import mdp

from .. import JOINT_NAMES, PRESERVE_ORDER


@configclass
class ActionsCfg:
    joint_pos = mdp.TrackingJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale={".*_hip_joint": 0.125, ".*_(thigh|calf)_joint": 0.25},
        use_default_offset=False,
        use_reference_residual=True,
        preserve_order=PRESERVE_ORDER,
    )
