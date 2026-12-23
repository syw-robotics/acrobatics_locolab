from pathlib import Path

from isaaclab.utils import configclass

import quad_acrobat

from ....unitree_go2.mdp_cfg.flip_mdp_cfg import BODY_NAMES, CommandsCfg as Go2CommandsCfg
from .. import BASE_LINK_NAME, JOINT_NAMES


@configclass
class CommandsCfg(Go2CommandsCfg):
    def __post_init__(self):
        self.motion.motion_file = str(
            Path(quad_acrobat.__file__).resolve().parents[2] / "motions/flip/as2/policy_50hz_fix_stand"
        )
        self.motion.anchor_body_name = BASE_LINK_NAME
        self.motion.body_names = (BASE_LINK_NAME, *BODY_NAMES[1:])
        self.motion.joint_names = JOINT_NAMES
