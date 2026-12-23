from pathlib import Path

from isaaclab.utils import configclass

import quad_acrobat

from ....unitree_go2.mdp_cfg.flip_mdp_cfg import CommandsCfg as Go2CommandsCfg
from .. import JOINT_NAMES, WHEEL_JOINT_NAMES


@configclass
class CommandsCfg(Go2CommandsCfg):
    def __post_init__(self):
        self.motion.motion_file = str(
            Path(quad_acrobat.__file__).resolve().parents[2] / "motions/flip/go2w/policy_50hz_fix_stand"
        )
        self.motion.joint_names = JOINT_NAMES + WHEEL_JOINT_NAMES
