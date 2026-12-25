# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

"""G1 whole-body flip tracking."""

from isaaclab_ov.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from locolab.assets.robots.unitree.G1.g1 import UNITREE_G1_29DOF_PELVIS_BASE_CFG
from locolab.utils.physics import set_locomotion_physics, set_self_collisions
from locolab.utils.scene import blue_sky_light_cfg, flat_rough_terrain_visual_material_cfg, flat_terrain_visual_material_cfg
from locolab.utils.terrains import TerrainImporterCfg
from locolab.utils.terrains.terrains_cfg import FLAT_ROUGH_TERRAINS_CFG

from acrobatics.tasks.mdp.flip_mdp.steel import SoftContactSteelSolver, SoftContactSteelSolverCfg

from .mdp_cfg import SELF_COLLISION_LINK_NAMES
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
class G1TrackingSceneCfg(InteractiveSceneCfg):
    #  terrain: TerrainImporterCfg = TerrainImporterCfg(
    #      prim_path="/World/ground",
    #      terrain_type="generator",
    #      terrain_generator=FLAT_ROUGH_TERRAINS_CFG.replace(
    #          sub_terrains={
    #              "flat_rough": FLAT_ROUGH_TERRAINS_CFG.sub_terrains["flat_rough"].replace(
    #                  noise_range=(-0.05, 0.05),
    #                  roughness_strengths=(0.4, 0.7, 1.0),
    #              ),
    #          },
    #      ),
    #      physics_material=PhysxRigidBodyMaterialCfg(
    #          friction_combine_mode="multiply",
    #          restitution_combine_mode="multiply",
    #          static_friction=1.0,
    #          dynamic_friction=1.0,
    #      ),
    #      visual_material=flat_rough_terrain_visual_material_cfg(),
    #      debug_vis=False,
    #  )
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=flat_terrain_visual_material_cfg(),
        debug_vis=False,
    )

    robot: ArticulationCfg = UNITREE_G1_29DOF_PELVIS_BASE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    self_collision_contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/({'|'.join(SELF_COLLISION_LINK_NAMES)})",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{name}" for name in SELF_COLLISION_LINK_NAMES],
        history_length=4,
    )

    sky_light: AssetBaseCfg = blue_sky_light_cfg()


@configclass
class G1TrackingObservationsCfg:
    policy: PropObsCfg = PropObsCfg()
    critic: PrivObsCfg = PrivObsCfg()


@configclass
class G1FlipTrackingEnvCfg(ManagerBasedRLEnvCfg):
    seed: int = 42
    scene: G1TrackingSceneCfg = G1TrackingSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: G1TrackingObservationsCfg = G1TrackingObservationsCfg()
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
        set_locomotion_physics(
            self.sim,
            mjwarp=dict(njmax=256, nconmax=32),
            steel=dict(articulation_constraint_max=384),
            physx=dict(rigid_patch_count=2**17),
        )
        steel = self.sim.physics.newton_steel
        steel.solver_cfg = SoftContactSteelSolverCfg(**vars(steel.solver_cfg)).replace(class_type=SoftContactSteelSolver)
        set_self_collisions(self.scene.robot.spawn, True)
        self.scene.robot.spawn.collision_props["/.*ankle_roll_link/collisions.*"][0].solref = (0.01, 1.0)
        self.scene.self_collision_contact_forces.update_period = self.sim.dt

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
class G1FlipTrackingEnvCfg_PLAY(G1FlipTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._configure_play()
