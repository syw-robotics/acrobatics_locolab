TORSO_LINK_NAME = "torso_link"
FOOT_LINK_NAMES = ".*_ankle_roll_link"
PRESERVE_ORDER = True

# Only include G1 links with collision geometry in the robot-to-robot contact filter.
SELF_COLLISION_LINK_NAMES = ["pelvis", TORSO_LINK_NAME] + [
    f"{side}_{joint}_link"
    for side in ("left", "right")
    for joint in ("hip_roll", "hip_yaw", "knee", "ankle_roll", "shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw")
]

# Joint order in the LocoTO 50 Hz qpos files, after the floating pelvis.
# fmt: off
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
# fmt: on
