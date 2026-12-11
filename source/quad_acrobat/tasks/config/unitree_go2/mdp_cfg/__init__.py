BASE_LINK_NAME = "base"
FOOT_LINK_NAMES = ".*_foot"
HIP_JOINT_NAMES = [".*_hip_joint"]
UNDESIRED_CONTACT_LINK_NAMES = ["(?!.*_foot).*"]
OTHER_BODY_LINK_NAMES = [".*_hip", ".*_thigh", ".*_calf"]
FLAT_CONTACT_SENSOR_LINK_NAMES = "(base|.*_(foot|calf))"
ROUGH_CONTACT_SENSOR_LINK_NAMES = "(base|.*_(foot|calf|thigh))"
PRESERVE_ORDER = True

GAIT_PERIOD = 0.8

# fmt: off
JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
FRONT_HIP_JOINT_NAMES = ["FR_hip_joint", "FL_hip_joint"]
REAR_HIP_JOINT_NAMES = ["RR_hip_joint", "RL_hip_joint"]
FRONT_LEG_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
]
REAR_LEG_JOINT_NAMES = [
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
FRONT_LEG_JOINT_NAMES_WITHOUT_HIP = [
    "FR_thigh_joint", "FR_calf_joint",
    "FL_thigh_joint", "FL_calf_joint",
]
REAR_LEG_JOINT_NAMES_WITHOUT_HIP = [
    "RR_thigh_joint", "RR_calf_joint",
    "RL_thigh_joint", "RL_calf_joint",
]
# fmt: on

from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .events_cfg import EventCfg
from .observations_cfg import PropObsCfg, PrivObsCfg
from .rewards_cfg import FootStandRewardsCfg, HandStandRewardsCfg
from .terminations_cfg import TerminationsCfg

__all__ = [
    "ActionsCfg", "CommandsCfg", "EventCfg", "PropObsCfg", "PrivObsCfg",
    "FootStandRewardsCfg", "HandStandRewardsCfg", "TerminationsCfg",
]
