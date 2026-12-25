# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""Go2 whole-body flip tracking."""

from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg
from isaaclab.utils import configclass

from locolab.assets.robots.unitree.Go2.go2 import UNITREE_GO2_IIT_INERTIA_CFG
from locolab.utils.physics import set_locomotion_physics, set_self_collisions
from locolab.utils.scene import blue_sky_light_cfg, flat_rough_terrain_visual_material_cfg
from locolab.utils.terrains import TerrainImporterCfg
from locolab.utils.terrains.terrains_cfg import FLAT_ROUGH_TERRAINS_CFG

from .mdp_cfg import CONTACT_SENSOR_LINK_NAMES
from .mdp_cfg.flip_mdp_cfg import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    PrivObsCfg,
    PropObsCfg,
    RewardsCfg,
    TerminationsCfg,
)


@configclass
class Go2TrackingSceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=FLAT_ROUGH_TERRAINS_CFG.replace(
            sub_terrains={
                "flat_rough": FLAT_ROUGH_TERRAINS_CFG.sub_terrains["flat_rough"].replace(
                    noise_range=(-0.05, 0.05),
                    roughness_strengths=(0.4, 0.7, 1.0),
                ),
            },
        ),
        physics_material=PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=flat_rough_terrain_visual_material_cfg(),
        debug_vis=False,
    )

    robot: ArticulationCfg = UNITREE_GO2_IIT_INERTIA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{CONTACT_SENSOR_LINK_NAMES}", history_length=3, track_air_time=True
    )

    sky_light: AssetBaseCfg = blue_sky_light_cfg()


@configclass
class Go2TrackingObservationsCfg:
    policy: PropObsCfg = PropObsCfg(history_length=5)
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class Go2FlipTrackingEnvCfg(ManagerBasedRLEnvCfg):
    seed: int = 42
    scene: Go2TrackingSceneCfg = Go2TrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Go2TrackingObservationsCfg = Go2TrackingObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        set_locomotion_physics(self.sim, mjwarp=dict(njmax=256, nconmax=32), physx=dict(rigid_patch_count=2**17))
        set_self_collisions(self.scene.robot.spawn, True)

    def _configure_play(self):
        self.scene.num_envs = 8
        self.episode_length_s = 1.0e9
        self.events.push_robot = None
        self.commands.motion.sampling_mode = "start"
        self.commands.motion.pose_range = {}
        self.commands.motion.velocity_range = {}
        self.commands.motion.joint_position_range = (0.0, 0.0)
        self.commands.motion.debug_vis = True
        self.observations.policy.enable_corruption = False


@configclass
class Go2FlipTrackingEnvCfg_PLAY(Go2FlipTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()
