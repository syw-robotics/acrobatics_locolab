"""Go2W whole-body flip tracking."""

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from locolab.assets.robots.unitree.Go2W.go2w import UNITREE_GO2W_CFG

from ..unitree_go2.flip_env_cfg import Go2FlipTrackingEnvCfg, Go2TrackingSceneCfg
from .mdp_cfg.flip_mdp_cfg import ActionsCfg, CommandsCfg, PrivObsCfg, PropObsCfg


@configclass
class Go2WTrackingSceneCfg(Go2TrackingSceneCfg):
    robot: ArticulationCfg = UNITREE_GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class Go2WTrackingObservationsCfg:
    policy: PropObsCfg = PropObsCfg()
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class Go2WFlipTrackingEnvCfg(Go2FlipTrackingEnvCfg):
    scene: Go2WTrackingSceneCfg = Go2WTrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Go2WTrackingObservationsCfg = Go2WTrackingObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        # A level wheel rests on both ends of its cylinder.
        self.events.steel_ground.params["contacts_per_foot"] = 2


@configclass
class Go2WFlipTrackingEnvCfg_PLAY(Go2WFlipTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()
