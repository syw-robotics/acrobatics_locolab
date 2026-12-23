"""Velocity observations in a ground-plane frame that stays defined through a handstand."""

import torch
import torch.nn.functional as F


def forward_xy(quat_xyzw):
    # Rotate the body left axis into world coordinates, then turn its XY projection right.
    x, y, z, w = quat_xyzw.unbind(dim=-1)
    return F.normalize(torch.stack((1 - 2 * (x.square() + z.square()), 2 * (w * z - x * y)), dim=-1), dim=-1)


def planar_yaw_velocity(robot):
    data = robot.data
    c, s = forward_xy(data.root_quat_w.torch).unbind(dim=-1)
    vx, vy = data.root_lin_vel_w.torch[:, :2].unbind(dim=-1)
    return torch.stack((c * vx + s * vy, -s * vx + c * vy, data.root_ang_vel_w.torch[:, 2]), dim=-1)


def tracked_velocity(env) -> torch.Tensor:
    """Observe the current velocity in the frame used by the tracking reward."""
    return planar_yaw_velocity(env.scene["robot"])


def stand_command(env, command_name: str) -> torch.Tensor:
    """Binary observation (N, 1): 0 = stand on all fours, 1 = balance on two feet."""
    return env.command_manager.get_term(command_name).biped.float().unsqueeze(1)
