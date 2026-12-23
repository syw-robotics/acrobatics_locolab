# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Loco Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.

import math

from isaaclab.utils import configclass

from quad_acrobat.tasks.mdp.stand_mdp.commands import BipedalStandVelocityCommandCfg


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = BipedalStandVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 4.0),
        rel_heading_envs=0.5,
        rel_standing_envs=0.2,
        rel_zero_lin_vel_envs=0.1,
        zero_velocity_threshold=0.2,
        heading_command=True,
        heading_control_stiffness=0.8,
        debug_vis=False,
        biped_probability=0.85,
        transition_time_s=1.5,
        ranges=BipedalStandVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )

