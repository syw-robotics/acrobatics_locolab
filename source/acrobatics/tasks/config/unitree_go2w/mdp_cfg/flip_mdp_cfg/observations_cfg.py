from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from locolab.tasks.manager_based.locomotion.tracking import mdp

from ....unitree_go2.mdp_cfg.flip_mdp_cfg import PrivObsCfg as Go2PrivObsCfg, PropObsCfg as Go2PropObsCfg
from .. import PRESERVE_ORDER, WHEEL_JOINT_NAMES


@configclass
class PropObsCfg(Go2PropObsCfg):
    wheel_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        noise=Unoise(n_min=-1.0, n_max=1.0),
        history_length=5,
    )


@configclass
class PrivObsCfg(Go2PrivObsCfg):
    wheel_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
    )
