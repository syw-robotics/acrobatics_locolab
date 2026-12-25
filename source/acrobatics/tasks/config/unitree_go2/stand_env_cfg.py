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

from locolab.assets.robots.unitree.Go2.go2 import UNITREE_GO2_IIT_INERTIA_CFG
from locolab.utils.physics import set_locomotion_physics
from locolab.utils.scene import blue_sky_light_cfg, flat_rough_terrain_visual_material_cfg
from locolab.utils.terrains import TerrainImporterCfg
from locolab.utils.terrains.terrains_cfg import FLAT_ROUGH_TERRAINS_CFG

from .mdp_cfg import CONTACT_SENSOR_LINK_NAMES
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
class Go2ObservationsCfg:
    """Policy and critic observations for Go2 hand stand."""

    policy: PropObsCfg = PropObsCfg(history_length=5)
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class Go2FlatSceneCfg(InteractiveSceneCfg):
    """Scene configuration for Go2 on flat terrain."""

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
class Go2HandStandEnvCfg(ManagerBasedRLEnvCfg):
    """Four-foot stand and front-foot handstand on flat rough terrain."""

    seed: int = 42
    scene: Go2FlatSceneCfg = Go2FlatSceneCfg(num_envs=4096, env_spacing=2.5)
    episode_length_s = 20.0
    observations: Go2ObservationsCfg = Go2ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: HandStandRewardsCfg = HandStandRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        set_locomotion_physics(
            self.sim,
            mjwarp=dict(cone="elliptic", impratio=5.0, njmax=128, nconmax=24),
            steel=dict(articulation_constraint_max=128),
            physx=dict(rigid_patch_count=2**16),
        )
        self.scene.robot.spawn.collision_props["/(?!.*(base|foot|calf)).*"] = [
            UsdPhysicsCollisionCfg(collision_enabled=False)
        ]
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class Go2HandStandEnvCfg_PLAY(Go2HandStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 10
        self.commands.base_velocity.debug_vis = True
        self.events.push_robot_by_setting_velocity.params["debug_vis"] = True
        self.events.assistive_force = None


@configclass
class Go2FootStandEnvCfg(Go2HandStandEnvCfg):
    """Four-foot stand and rear-foot stand on flat rough terrain."""

    rewards: FootStandRewardsCfg = FootStandRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        
        # as we set the target base orientation to be 90 degree (vertical)
        # there is no actuation for linear velocity y movement 
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)


@configclass
class Go2FootStandEnvCfg_PLAY(Go2FootStandEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 10
        self.commands.base_velocity.debug_vis = True
        self.events.push_robot_by_setting_velocity.params["debug_vis"] = True
        self.events.assistive_force = None
