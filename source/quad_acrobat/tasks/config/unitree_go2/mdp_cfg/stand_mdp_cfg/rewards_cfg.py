import math
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from locolab.tasks.manager_based.locomotion.velocity import mdp

from quad_acrobat.tasks.mdp.stand_mdp import rewards as stand_mdp

from .. import (
    BASE_LINK_NAME,
    FOOT_LINK_NAMES,
    FRONT_HIP_JOINT_NAMES,
    FRONT_LEG_JOINT_NAMES,
    GAIT_PERIOD,
    JOINT_NAMES,
    REAR_HIP_JOINT_NAMES,
    REAR_LEG_JOINT_NAMES,
    UNDESIRED_CONTACT_LINK_NAMES,
)

FRONT_FEET = ["FL_foot", "FR_foot"]
REAR_FEET = ["RL_foot", "RR_foot"]

GO2_HANDSTAND_FREE_LEG_TARGET = {".*_hip_joint": 0.0, ".*_thigh_joint": 0.8, ".*_calf_joint": -2.0}
GO2_FOOTSTAND_FREE_LEG_TARGET = {".*_hip_joint": 0.0, ".*_thigh_joint": 2.1, ".*_calf_joint": -1.9}


@configclass
class HandStandRewardsCfg:
    """Reward terms for hand stand."""

    # ===== task-specific rewards =====
    track_lin_vel_xy_exp = RewTerm(
        func=stand_mdp.track_velocity, weight=1.0, params={"command_name": "base_velocity", "std": 0.35, "yaw": False}
    )
    track_ang_vel_z_exp = RewTerm(
        func=stand_mdp.track_velocity, weight=1.0, params={"command_name": "base_velocity", "std": 0.35, "yaw": True}
    )

    # ===== penalty & posture rewards =====
    # -- base --
    lin_vel_z_l2 = RewTerm(
        func=mdp.body_lin_vel_z_w_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME])},
    )
    ang_vel_xy_l2 = RewTerm(
        func=mdp.body_ang_vel_xy_w_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[BASE_LINK_NAME])},
    )
    stand_orientation = RewTerm(
        func=stand_mdp.stand_orientation,
        weight=1.0,
        params={"command_name": "base_velocity", "target_pitch": math.radians(75)},
    )
    base_height_l2 = RewTerm(
        func=stand_mdp.base_height_l2,
        weight=-10.0,
        params={"command_name": "base_velocity", "stand_height": 0.32, "biped_height": 0.55},
    )

    # -- action --
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_smoothness_l2 = RewTerm(func=mdp.action_smoothness_l2, weight=-0.01)

    # -- joint --
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)}
    )
    joint_torques_l2_soft_limit = RewTerm(
        func=stand_mdp.joint_torques_l2_soft_limit,
        weight=-1.0e-4,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
            "torque_limit_nominal": 30.0,
            "soft_joint_torque_limit_factor": 0.80,
            "hard_joint_torque_limit_factor": 0.95,
            "over_soft_limit_scale": 50.0,
            "over_hard_limit_scale": 25.0,
            "torque_clip": 50.0,
        },
    )
    joint_power_l1 = RewTerm(
        func=mdp.joint_power_l1, weight=-2.5e-5, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)}
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)}
    )

    # -- style --
    stand_still = RewTerm(
        func=stand_mdp.quadrupedal_stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)},
    )
    joint_support_hip_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=FRONT_HIP_JOINT_NAMES)},
    )
    joint_free_leg_deviation_l1 = RewTerm(
        func=stand_mdp.free_leg_target_pos_l1,
        weight=-0.2,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=REAR_LEG_JOINT_NAMES),
            "target_joint_pos": GO2_HANDSTAND_FREE_LEG_TARGET,
        },
    )
    feet_clearance_flat = RewTerm(
        func=stand_mdp.feet_clearance_flat,
        weight=0.5,
        params={
            "command_name": "base_velocity",
            "std": 0.25,
            "tanh_mult": 10.0,
            "target_height": 0.10,
            "asset_cfg": SceneEntityCfg("robot", body_names=FRONT_FEET),
        },
    )
    feet_gait = RewTerm(
        func=stand_mdp.feet_gait,
        weight=0.5,
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5],
            "threshold": 0.55,
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET, preserve_order=True),
        },
    )
    feet_air_time = RewTerm(
        func=stand_mdp.feet_air_time,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "threshold": 0.40,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAMES),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_LINK_NAMES),
            "threshold": 1.0,
        },
    )


@configclass
class FootStandRewardsCfg(HandStandRewardsCfg):
    """Reward terms for foot stand."""

    free_leg_contact = RewTerm(
        func=stand_mdp.free_leg_contact,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FRONT_FEET),
        },
    )

    def __post_init__(self):
        # reverse direction compared to handstand
        self.stand_orientation.params["target_pitch"] = math.radians(-90)
        self.track_lin_vel_xy_exp.params["pitch_sign"] = -1.0
        self.track_ang_vel_z_exp.params["pitch_sign"] = -1.0

        # adjust base height
        self.base_height_l2.params["biped_height"] = 0.5

        # select rear feet for foot stand
        self.feet_clearance_flat.params["asset_cfg"] = SceneEntityCfg("robot", body_names=REAR_FEET)
        self.feet_gait.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=REAR_FEET, preserve_order=True)
        self.feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=REAR_FEET)
        self.joint_support_hip_deviation_l1.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=REAR_HIP_JOINT_NAMES)
        self.joint_free_leg_deviation_l1.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=FRONT_LEG_JOINT_NAMES)
        self.joint_free_leg_deviation_l1.params["target_joint_pos"] = GO2_FOOTSTAND_FREE_LEG_TARGET
