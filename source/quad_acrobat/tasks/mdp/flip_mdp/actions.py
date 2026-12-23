"""Go2W reference clips store the leg joints first and the wheels last."""

import torch
from isaaclab.envs.mdp.actions.joint_actions import JointVelocityAction
from locolab.tasks.manager_based.locomotion.velocity.mdp.actions.delayed_actions import EncoderBiasJointPositionAction


class Go2WLegPositionAction(EncoderBiasJointPositionAction):
    def process_actions(self, actions: torch.Tensor):
        motion = self._env.command_manager.get_term("motion")
        self._offset = motion.joint_pos[:, : self.action_dim]
        super().process_actions(actions)


class Go2WWheelVelocityAction(JointVelocityAction):
    def process_actions(self, actions: torch.Tensor):
        motion = self._env.command_manager.get_term("motion")
        self._offset = motion.joint_vel[:, -self.action_dim :]
        super().process_actions(actions)
