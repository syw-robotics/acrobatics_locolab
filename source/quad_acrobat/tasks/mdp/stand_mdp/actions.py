"""Joint position actions for switching between four-foot and two-foot stance."""

import torch
from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values
from locolab.tasks.manager_based.locomotion.velocity.mdp.actions.delayed_actions import EncoderBiasJointPositionAction


class InterpolatedOffsetJointPositionAction(EncoderBiasJointPositionAction):
    """Interpolate free-leg action offsets between the default pose and the two-foot stance target."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = env.cfg.rewards.joint_free_leg_deviation_l1.params
        self._command_name = params["command_name"]
        _, free_joint_names = resolve_matching_names(params["asset_cfg"].joint_names, self._joint_names)
        _, target_joint_names, values = resolve_matching_names_values(params["target_joint_pos"], free_joint_names)
        self._free_action_ids = torch.tensor(
            [self._joint_names.index(name) for name in target_joint_names], device=self.device, dtype=torch.long
        )
        self._free_joint_ids = torch.tensor(
            [self._asset.joint_names.index(name) for name in target_joint_names], device=self.device, dtype=torch.long
        )
        self._free_target = self._offset.new_tensor(values)

    def process_actions(self, actions: torch.Tensor):
        progress = self._env.command_manager.get_term(self._command_name).transition_progress.unsqueeze(1)
        default_pos = self._asset.data.default_joint_pos.torch[:, self._free_joint_ids]
        self._offset[:, self._free_action_ids] = torch.lerp(default_pos, self._free_target, progress)
        super().process_actions(actions)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        # The delay buffer is seeded from the processed targets after reset.
        targets = self._processed_actions[env_ids, :]
        targets[:, self._free_action_ids] = self._offset[env_ids, :][:, self._free_action_ids]
        self._processed_actions[env_ids, :] = targets
