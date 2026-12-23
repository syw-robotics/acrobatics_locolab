from isaaclab.utils import configclass

from locolab.assets.robots.unitree.G1.g1_actuators import g1_action_scale
from locolab.tasks.manager_based.locomotion.tracking import mdp

from .. import JOINT_NAMES, PRESERVE_ORDER


@configclass
class ActionsCfg:
    joint_pos = mdp.TrackingJointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale=g1_action_scale,
        use_default_offset=False,
        use_reference_residual=True,
        preserve_order=PRESERVE_ORDER,
    )
