# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp
from locolab.tasks.manager_based.locomotion.velocity.mdp import symmetry

from quad_acrobat.tasks.mdp.stand_mdp.actions import InterpolatedOffsetJointPositionAction

from .. import JOINT_NAMES, PRESERVE_ORDER, WHEEL_JOINT_NAMES


@configclass
class ActionsCfg:
    joint_pos = mdp.DelayedActionCfg(
        action=mdp.JointPositionActionCfg(
            class_type=InterpolatedOffsetJointPositionAction,
            asset_name="robot",
            joint_names=JOINT_NAMES,
            scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
            use_default_offset=True,
            preserve_order=PRESERVE_ORDER,
            symmetry_transform=symmetry.joint_action,
        ),
        delay_range=(0, 1),
    )
    wheel_vel = mdp.DelayedActionCfg(
        action=mdp.JointVelocityActionCfg(
            asset_name="robot",
            joint_names=WHEEL_JOINT_NAMES,
            preserve_order=PRESERVE_ORDER,
            scale=8.0,
            symmetry_transform=symmetry.joint_action,
        ),
        delay_range=(0, 1),
    )
