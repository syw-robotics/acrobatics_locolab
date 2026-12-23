from .. import TORSO_LINK_NAME

BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    TORSO_LINK_NAME,
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
END_EFFECTOR_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)
VELOCITY_RANGE = {
    "x": (-0.1, 0.1),
    "y": (-0.1, 0.1),
    "z": (-0.1, 0.1),
    "roll": (-0.20, 0.20),
    "pitch": (-0.40, 0.40),
    "yaw": (-0.20, 0.20),
}

from .actions_cfg import ActionsCfg
from .commands_cfg import CommandsCfg
from .events_cfg import EventCfg
from .observations_cfg import PropObsCfg, PrivObsCfg
from .rewards_cfg import RewardsCfg
from .terminations_cfg import TerminationsCfg

__all__ = [
    "BODY_NAMES", "ActionsCfg", "CommandsCfg", "EventCfg", "PropObsCfg", "PrivObsCfg",
    "RewardsCfg", "TerminationsCfg",
]
