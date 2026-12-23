# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg
from isaaclab.utils import configclass

from locolab.assets.robots.unitree.AS2.as2 import UNITREE_AS2_CFG
from locolab.utils.physics import set_locomotion_physics
from locolab.utils.scene import blue_sky_light_cfg, flat_rough_terrain_visual_material_cfg
from locolab.utils.terrains import TerrainImporterCfg
from locolab.utils.terrains.terrains_cfg import FLAT_ROUGH_TERRAINS_CFG

from .mdp_cfg import BASE_LINK_NAME, FLAT_CONTACT_SENSOR_LINK_NAMES
from .mdp_cfg.stand_mdp_cfg import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    FootStandRewardsCfg,
    HandStandRewardsCfg,
    TerminationsCfg,
    PrivObsCfg,
    PropObsCfg,
)


@configclass
class AS2ObservationsCfg:
    """Policy and critic observations for AS2 hand stand."""

    policy: PropObsCfg = PropObsCfg(history_length=5)
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class AS2FlatSceneCfg(InteractiveSceneCfg):
    """Scene configuration for AS2 on flat terrain."""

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

    robot: ArticulationCfg = UNITREE_AS2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{FLAT_CONTACT_SENSOR_LINK_NAMES}", history_length=3, track_air_time=True
    )

    sky_light: AssetBaseCfg = blue_sky_light_cfg()

@configclass
class AS2HandStandEnvCfg(ManagerBasedRLEnvCfg):
    """Scene configuration for AS2 on flat terrain."""

    seed: int = 42

    scene: AS2FlatSceneCfg = AS2FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: AS2ObservationsCfg = AS2ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: HandStandRewardsCfg = HandStandRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        set_locomotion_physics(
            self.sim,
            mjwarp=dict(cone="elliptic", impratio=5.0, njmax=128, nconmax=24),
            steel=dict(articulation_constraint_max=128),
            physx=dict(rigid_patch_count=2**16),
        )
        # A vertical torso is intentional. End the episode on torso contact.
        self.scene.robot.spawn.collision_props[f"/(?!.*({BASE_LINK_NAME}|foot|calf)).*"] = [
            UsdPhysicsCollisionCfg(collision_enabled=False)
        ]
        self.scene.contact_forces.prim_path = f"{{ENV_REGEX_NS}}/Robot/{FLAT_CONTACT_SENSOR_LINK_NAMES}"
        self.scene.contact_forces.update_period = self.sim.dt

    def _configure_play(self):
        self.scene.num_envs = 10
        self.commands.base_velocity.debug_vis = True
        self.events.push_robot_by_setting_velocity.params["debug_vis"] = True
        self.events.assistive_force = None


@configclass
class AS2HandStandEnvCfg_PLAY(AS2HandStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()


@configclass
class AS2FootStandEnvCfg(AS2HandStandEnvCfg):
    rewards: FootStandRewardsCfg = FootStandRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)


@configclass
class AS2FootStandEnvCfg_PLAY(AS2FootStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()
