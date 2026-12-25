
BASE_LINK_NAME = "base_link"

CONTACT_SENSOR_LINK_NAMES = f"({BASE_LINK_NAME}|.*_(foot|calf|thigh))"

# fmt: off
JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
# fmt: on
