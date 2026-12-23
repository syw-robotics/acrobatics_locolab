from pathlib import Path

from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.tracking import mdp

import quad_acrobat
from quad_acrobat.tasks.mdp.flip_mdp.commands import G1FlipMotionCommand

from .. import JOINT_NAMES, TORSO_LINK_NAME
from . import BODY_NAMES, VELOCITY_RANGE


@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(
        class_type=G1FlipMotionCommand,
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        motion_file=str(Path(quad_acrobat.__file__).resolve().parents[2] / "motions/flip/g1/policy_50hz_fix_stand"),
        anchor_body_name=TORSO_LINK_NAME,
        body_names=BODY_NAMES,
        joint_names=JOINT_NAMES,
        command_terms=("joint_pos", "joint_vel"),
        command_frame_offsets=(0,),
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
        sampling_mode="adaptive",
    )
