LEGS = ("FR", "FL", "RR", "RL")
BODY_NAMES = (
    "base",
    "FR_hip", "FR_thigh", "FR_calf", "FR_foot",
    "FL_hip", "FL_thigh", "FL_calf", "FL_foot",
    "RR_hip", "RR_thigh", "RR_calf", "RR_foot",
    "RL_hip", "RL_thigh", "RL_calf", "RL_foot",
)
UNDESIRED_CONTACT_LINK_NAMES = ["(?!.*_foot).*"]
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
