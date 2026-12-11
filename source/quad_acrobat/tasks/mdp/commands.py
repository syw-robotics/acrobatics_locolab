"""Sample posture and velocity together so all MDP terms see the same command."""

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, wrap_to_pi
from locolab.tasks.manager_based.locomotion.velocity.mdp.commands import UniformVelocityCommandCfg
from locolab.tasks.manager_based.locomotion.velocity.mdp.commands.velocity_command import UniformVelocityCommand

from .observations import forward_xy, planar_yaw_velocity


class BipedalStandVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0 <= cfg.biped_probability <= 1 or cfg.transition_time_s <= 0:
            raise ValueError("Expected biped_probability in [0, 1] and positive transition_time_s.")
        self.biped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Target pose: 0 = four-foot stand, 1 = two-foot stand.
        # The value ramps toward the commanded pose. A full transition takes transition_time_s.
        self.transition_progress = torch.zeros(self.num_envs, device=self.device)
        self._max_step = env.step_dt / cfg.transition_time_s

    def reset(self, env_ids=None):
        # The robot spawns on all fours, regardless of the command sampled at reset.
        self.transition_progress[slice(None) if env_ids is None else env_ids] = 0.0
        return super().reset(env_ids)

    def _apply_command_modes(self, env_ids, commands, r):
        super()._apply_command_modes(env_ids, commands, r)
        biped = r.uniform_(0, 1) < self.cfg.biped_probability
        self.biped[env_ids] = biped
        self.vel_command_b[env_ids] *= biped[:, None]
        # Heading control must not reintroduce a yaw command on subsequent steps.
        self.is_heading_env[env_ids] &= biped
        self.is_standing_env[env_ids] |= ~biped

    def _update_command(self):
        if self.cfg.heading_command:
            c, s = forward_xy(self.robot.data.root_quat_w.torch).unbind(dim=-1)
            error = wrap_to_pi(self.heading_target - torch.atan2(s, c))
            yaw = (self.cfg.heading_control_stiffness * error).clamp(*self.cfg.ranges.ang_vel_z)
            self.vel_command_b[:, 2] = torch.where(self.is_heading_env, yaw, self.vel_command_b[:, 2])
            self.is_standing_env.copy_(~self.vel_command_b.any(dim=1))
        delta = self.biped.float() - self.transition_progress
        self.transition_progress.add_(delta.clamp(-self._max_step, self._max_step))

    def _velocity_errors(self):
        diff = planar_yaw_velocity(self.robot) - self.command
        return {"error_vel_xy": diff[:, :2].norm(dim=1), "error_vel_yaw": diff[:, 2].abs()}

    def get_debug_vis_velocities_w(self):
        """Goal and measured XY vectors in the world plane used for velocity tracking."""
        c, s = forward_xy(self.robot.data.root_quat_w.torch).unbind(-1)
        x, y = self.command[:, :2].unbind(-1)
        return torch.stack((c*x - s*y, s*x + c*y), dim=-1), self.robot.data.root_lin_vel_w.torch[:, :2]

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        pos = self.robot.data.root_pos_w.torch.clone()
        pos[:, 2] += self.cfg.vel_visualizer_offset_z
        for marker, xy in zip(
            (self.goal_vel_visualizer, self.current_vel_visualizer), self.get_debug_vis_velocities_w()
        ):
            angle = torch.atan2(xy[:, 1], xy[:, 0])
            zero = torch.zeros_like(angle)
            scale = xy.new_tensor(marker.cfg.markers["arrow"].scale).repeat(len(xy), 1)
            scale[:, 0] *= 3.0 * xy.norm(dim=-1)
            marker.visualize(pos, quat_from_euler_xyz(zero, zero, angle), scale)

    def _update_metrics(self):
        if self.cfg.compute_command_metrics_every_step:
            for name, error in self._velocity_errors().items():
                self.metrics[name].add_(error, alpha=self._metrics_update_scale)

    def compute_command_metrics(self):
        return lambda: {key: error.mean() for key, error in self._velocity_errors().items()}


@configclass
class BipedalStandVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = BipedalStandVelocityCommand
    biped_probability: float = 0.85
    transition_time_s: float = 1.5


def stand_command(env, command_name: str) -> torch.Tensor:
    """Binary observation (N, 1): 0 = stand on all fours, 1 = balance on two feet."""
    return env.command_manager.get_term(command_name).biped.float().unsqueeze(1)
