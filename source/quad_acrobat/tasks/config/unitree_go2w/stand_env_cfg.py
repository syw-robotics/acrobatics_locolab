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

from locolab.assets.robots.unitree.Go2W.go2w import UNITREE_GO2W_CFG
from locolab.utils.physics import set_locomotion_physics
from locolab.utils.scene import blue_sky_light_cfg, flat_rough_terrain_visual_material_cfg
from locolab.utils.terrains import TerrainImporterCfg
from locolab.utils.terrains.terrains_cfg import FLAT_ROUGH_TERRAINS_CFG

from .mdp_cfg import FLAT_CONTACT_SENSOR_LINK_NAMES
from .mdp_cfg.stand_mdp_cfg import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    FootStandRewardsCfg,
    HandStandRewardsCfg,
    PrivObsCfg,
    PropObsCfg,
    TerminationsCfg,
)


@configclass
class Go2WObservationsCfg:
    """Policy and critic observations for Go2W hand stand and foot stand."""

    policy: PropObsCfg = PropObsCfg(history_length=5)
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class Go2WFlatSceneCfg(InteractiveSceneCfg):
    """Scene configuration for Go2W on flat rough terrain."""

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

    robot: ArticulationCfg = UNITREE_GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{FLAT_CONTACT_SENSOR_LINK_NAMES}", history_length=3, track_air_time=True
    )

    sky_light: AssetBaseCfg = blue_sky_light_cfg()


@configclass
class Go2WHandStandEnvCfg(ManagerBasedRLEnvCfg):
    """Four-wheel stand and front-wheel handstand on flat rough terrain."""

    seed: int = 42

    scene: Go2WFlatSceneCfg = Go2WFlatSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: Go2WObservationsCfg = Go2WObservationsCfg()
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
            mjwarp=dict(cone="elliptic", impratio=5.0, njmax=160, nconmax=32, speculative_contact_gap_max=0.015),
            steel=dict(articulation_constraint_max=160),
            physx=dict(rigid_patch_count=2**16),
        )
        self.scene.robot.spawn.collision_props["/(?!.*(?:_foot/|_calf/|/base/)).*"] = [
            UsdPhysicsCollisionCfg(collision_enabled=False)
        ]
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class Go2WHandStandEnvCfg_PLAY(Go2WHandStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 10
        self.commands.base_velocity.debug_vis = True
        self.events.push_robot_by_setting_velocity.params["debug_vis"] = True
        self.events.assistive_force = None


@configclass
class Go2WFootStandEnvCfg(Go2WHandStandEnvCfg):
    """Four-wheel stand and rear-wheel footstand on flat rough terrain."""

    rewards: FootStandRewardsCfg = FootStandRewardsCfg()


@configclass
class Go2WFootStandEnvCfg_PLAY(Go2WFootStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 10
        self.commands.base_velocity.debug_vis = True
        self.events.push_robot_by_setting_velocity.params["debug_vis"] = True
        self.events.assistive_force = None
