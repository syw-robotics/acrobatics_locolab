import mujoco
import numpy as np
import torch

from locolab.tasks.manager_based.locomotion.tracking.mdp import MotionCommand
from locolab.utils.viewer.assets import robot_mjcf_path


class G1FlipMotionCommand(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._bin_clip = self.motion.frame_clip[self.bin_starts]
        self._uniform_in_clip = 1.0 / torch.bincount(self._bin_clip)[self._bin_clip]
        self._completed_clips = torch.zeros_like(self.time_steps)
        self._failed_clips = torch.zeros_like(self.time_steps)

    def _update_metrics(self):
        super()._update_metrics()
        # Reset environments already have a new reference, which may start on its last frame.
        at_end = self.time_steps + 1 >= self.motion.frame_end[self.time_steps]
        self._completed_clips += at_end & ~self._env.reset_buf
        self._failed_clips += self._env.termination_manager.terminated

    def compute_command_metrics(self):
        motion_metrics = super().compute_command_metrics()

        def compute():
            metrics = motion_metrics()
            completed = self._completed_clips.sum()
            total = completed + self._failed_clips.sum()
            metrics["clip_completion_rate"] = completed / total.clamp_min(1)
            self._completed_clips.zero_()
            self._failed_clips.zero_()
            return metrics

        return compute

    def _adaptive_probabilities(self):
        """Give each flip equal probability and adapt only within that clip."""
        weights = (self.bin_failed_count[self.bin_neighbors] * self.kernel).sum(-1)
        num_clips = len(self.motion.motion_files)
        totals = weights.new_zeros(num_clips).scatter_add_(0, self._bin_clip, weights)
        mass = totals[self._bin_clip]
        adaptive = torch.where(mass > 0, weights / mass.clamp_min(1e-12), self._uniform_in_clip)
        return torch.lerp(adaptive, self._uniform_in_clip, self.cfg.adaptive_uniform_ratio) / num_clips


class Go2FlipMotionCommand(MotionCommand):
    def _precompute_body_poses(self):
        """Upstream Torch FK requires a pelvis root. Use Go2's exported MJCF for these short clips."""
        model = mujoco.MjModel.from_xml_path(str(robot_mjcf_path(self.robot.cfg)))
        data = mujoco.MjData(model)
        # The clip uses SDK joint order, while the MJCF starts with the left legs.
        joint_cols = [model.joint(name).qposadr[0] for name in self.cfg.joint_names]
        body_ids = [model.body(name).id for name in self.cfg.body_names]
        m = self.motion
        qpos = np.empty((m.time_step_total, model.nq))
        qpos[:, :3] = m.root_pos.cpu().numpy()
        qpos[:, 3:7] = m.root_quat[:, [3, 0, 1, 2]].cpu().numpy()
        qpos[:, joint_cols] = m.joint_pos.cpu().numpy()

        positions = np.empty((len(qpos), len(body_ids), 3), dtype=np.float32)
        rotations = np.empty((len(qpos), len(body_ids), 4), dtype=np.float32)
        for i, pose in enumerate(qpos):
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            positions[i] = data.xpos[body_ids]
            rotations[i] = data.xquat[body_ids]
        m.set_body_poses(
            torch.from_numpy(positions).to(self.device),
            torch.from_numpy(rotations[..., [1, 2, 3, 0]]).to(self.device),
        )
