"""AS2 whole-body flip tracking."""

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from locolab.assets.robots.unitree.AS2.as2 import UNITREE_AS2_CFG

from ..unitree_go2.flip_env_cfg import Go2FlipTrackingEnvCfg, Go2TrackingSceneCfg
from .mdp_cfg.flip_mdp_cfg import CommandsCfg, EventCfg, RewardsCfg


@configclass
class AS2TrackingSceneCfg(Go2TrackingSceneCfg):
    robot: ArticulationCfg = UNITREE_AS2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class AS2FlipTrackingEnvCfg(Go2FlipTrackingEnvCfg):
    scene: AS2TrackingSceneCfg = AS2TrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventCfg = EventCfg()


@configclass
class AS2FlipTrackingEnvCfg_PLAY(AS2FlipTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()
