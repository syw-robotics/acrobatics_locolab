from isaaclab.utils import configclass

from ....unitree_go2.mdp_cfg.stand_mdp_cfg.terminations_cfg import TerminationsCfg as Go2TerminationsCfg
from .. import BASE_LINK_NAME


@configclass
class TerminationsCfg(Go2TerminationsCfg):
    def __post_init__(self):
        self.illegal_contact.params["sensor_cfg"].body_names = BASE_LINK_NAME
