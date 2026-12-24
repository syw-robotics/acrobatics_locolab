from isaaclab.utils import configclass

from ....unitree_go2.mdp_cfg.stand_mdp_cfg.events_cfg import EventCfg as Go2EventCfg
from .. import BASE_LINK_NAME


@configclass
class EventCfg(Go2EventCfg):
    def __post_init__(self):
        self.randomize_base_mass.params["asset_cfg"].body_names = BASE_LINK_NAME
        self.randomize_base_mass.params["mass_distribution_params"] = (-1.5, 3.0)
        self.randomize_base_com.params["asset_cfg"].body_names = BASE_LINK_NAME
        if self.assistive_force is not None:
            self.assistive_force.params["asset_cfg"].body_names = BASE_LINK_NAME
