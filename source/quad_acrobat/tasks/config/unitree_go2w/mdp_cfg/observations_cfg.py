# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import locolab.tasks.manager_based.locomotion.velocity.mdp as mdp
from locolab.tasks.manager_based.locomotion.velocity.mdp import symmetry
from locolab.utils.symmetry import SymmetricObservationTermCfg as SymmObsTerm

from quad_acrobat.tasks.mdp import stand_command as observe_stand_command
from quad_acrobat.tasks.mdp.observations import tracked_velocity as observe_tracked_velocity

from . import JOINT_NAMES, PRESERVE_ORDER, WHEEL_JOINT_NAMES


@configclass
class PropObsCfg(ObsGroup):
    """Proprioceptive observations group with symmetry."""

    base_ang_vel = SymmObsTerm(
        func=mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2),
        symmetry_transform=symmetry.axial_vector,
    )
    projected_gravity = SymmObsTerm(
        func=mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
        symmetry_transform=symmetry.polar_vector,
    )
    velocity_commands = SymmObsTerm(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.velocity_command,
    )
    stand_command = SymmObsTerm(
        func=observe_stand_command,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.identity,
    )
    joint_pos = SymmObsTerm(
        func=mdp.joint_pos_rel_biased,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        symmetry_transform=symmetry.joint_space,
    )
    joint_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        symmetry_transform=symmetry.joint_space,
    )
    wheel_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        noise=Unoise(n_min=-1.0, n_max=1.0),
        symmetry_transform=symmetry.joint_space,
    )
    actions = SymmObsTerm(
        func=mdp.last_action,
        params={"action_name": "joint_pos"},
        symmetry_transform=symmetry.last_joint_action,
    )
    wheel_actions = SymmObsTerm(
        func=mdp.last_action,
        params={"action_name": "wheel_vel"},
        symmetry_transform=symmetry.last_joint_action,
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class PrivObsCfg(ObsGroup):
    """Privileged observations group with symmetry."""

    tracked_velocity = SymmObsTerm(
        func=observe_tracked_velocity,
        symmetry_transform=symmetry.velocity_command,
    )
    base_height = SymmObsTerm(
        func=mdp.base_pos_z,
        symmetry_transform=symmetry.identity,
    )
    base_ang_vel = SymmObsTerm(
        func=mdp.base_ang_vel,
        symmetry_transform=symmetry.axial_vector,
    )
    projected_gravity = SymmObsTerm(
        func=mdp.projected_gravity,
        symmetry_transform=symmetry.polar_vector,
    )
    velocity_commands = SymmObsTerm(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.velocity_command,
    )
    stand_command = SymmObsTerm(
        func=observe_stand_command,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.identity,
    )
    joint_pos = SymmObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        symmetry_transform=symmetry.joint_space,
    )
    joint_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        symmetry_transform=symmetry.joint_space,
    )
    wheel_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        symmetry_transform=symmetry.joint_space,
    )
    joint_effort = SymmObsTerm(
        func=mdp.joint_effort,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        symmetry_transform=symmetry.joint_space,
    )
    joint_acc = SymmObsTerm(
        func=mdp.joint_acc,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=PRESERVE_ORDER)},
        symmetry_transform=symmetry.joint_space,
    )
    actions = SymmObsTerm(
        func=mdp.last_action,
        params={"action_name": "joint_pos"},
        symmetry_transform=symmetry.last_joint_action,
    )
    wheel_actions = SymmObsTerm(
        func=mdp.last_action,
        params={"action_name": "wheel_vel"},
        symmetry_transform=symmetry.last_joint_action,
    )
    feet_contact_flag = SymmObsTerm(
        func=mdp.feet_contact_flag,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        symmetry_transform=symmetry.body_scalar,
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
