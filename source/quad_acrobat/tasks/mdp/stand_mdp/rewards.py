"""Rewards for changing between four-foot and two-foot stance."""

import torch

from isaaclab.utils.string import resolve_matching_names_values
from locolab.tasks.manager_based.locomotion.velocity import mdp

from .observations import planar_yaw_velocity

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor

def stand_orientation(env, command_name: str, target_pitch: float) -> torch.Tensor:
    """Track a yaw-independent gravity reference, slewed from level to the target pitch."""
    pitch = env.command_manager.get_term(command_name).transition_progress * target_pitch
    gravity = env.scene["robot"].data.projected_gravity_b.torch
    # Unit gravity expressed in base axes at zero roll: (sin(pitch), 0, -cos(pitch)).
    alignment = (gravity[:, 0] * pitch.sin() - gravity[:, 2] * pitch.cos()).clamp(-1, 1)
    # Keep a gradient from level ground and distinguish a shallow wheelie from a full handstand.
    return 0.5 * (alignment + torch.exp((alignment - 1.0) / 0.10))


def track_velocity(env, command_name: str, std: float, yaw: bool, pitch_sign: float = 1.0) -> torch.Tensor:
    term = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    delta = planar_yaw_velocity(robot) - term.command
    error = delta[:, 2].square() if yaw else delta[:, :2].square().sum(dim=-1)
    # Reduce tracking reward until the robot leans toward the requested two-foot pose.
    pitch_alignment = pitch_sign * robot.data.projected_gravity_b.torch[:, 0]
    gate = torch.where(term.biped, 0.2 + 0.8 * pitch_alignment.clamp(0, 1), 1.0)
    return gate * torch.exp(-error / std**2)


def base_height_l2(env, command_name: str, stand_height: float, biped_height: float) -> torch.Tensor:
    """Penalize squared world base-height error against the slewed posture reference."""
    progress = env.command_manager.get_term(command_name).transition_progress
    target = stand_height + progress * (biped_height - stand_height)
    return torch.square(env.scene["robot"].data.root_pos_w.torch[:, 2] - target)


def quadrupedal_stand_still(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint displacement only when returning to / holding a four-foot stand."""
    term = env.command_manager.get_term(command_name)
    return mdp.joint_deviation_l1(env, asset_cfg) * (~term.biped) * (1.0 - term.transition_progress)


def free_leg_contact(env, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize any free foot in contact when two-foot stance is commanded."""
    command = env.command_manager.get_term(command_name)
    sensor = env.scene.sensors[sensor_cfg.name]
    is_contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0
    return is_contact.any(dim=1) * command.biped * command.transition_progress


class free_leg_target_pos_l1(ManagerTermBase):
    """Penalize free-leg joint deviation from a target pose that slews from default to biped."""

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, slice):
            selected_names = list(self._asset.joint_names[joint_ids])
        else:
            selected_names = [self._asset.joint_names[i] for i in joint_ids]
        target = self._asset.data.default_joint_pos.torch[0, joint_ids].clone()
        indices, _, values = resolve_matching_names_values(cfg.params["target_joint_pos"], selected_names)
        target[indices] = target.new_tensor(values)
        self._biped_target = target.unsqueeze(0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        asset_cfg: SceneEntityCfg,
        target_joint_pos: dict[str, float],
    ) -> torch.Tensor:
        del target_joint_pos
        progress = env.command_manager.get_term(command_name).transition_progress.unsqueeze(1)
        default_pos = self._asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        target = default_pos + progress * (self._biped_target - default_pos)
        return torch.sum(torch.abs(self._asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - target), dim=1)


def support_thigh_vel_l2(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize squared support-thigh joint velocities as the biped command ramps in."""
    command = env.command_manager.get_term(command_name)
    return mdp.joint_vel_l2(env, asset_cfg) * command.biped * command.transition_progress


def free_wheel_vel_l1(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize spinning of the lifted non-supporting wheels with L1 norm during two-wheel stance."""
    command = env.command_manager.get_term(command_name)
    vel = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(vel), dim=1) * command.biped * command.transition_progress


def _fully_biped(env, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    return command.biped & (command.transition_progress >= 1.0)


def feet_air_time(
    env, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float, 
) -> torch.Tensor:
    """Reward regular support-foot steps during two-foot stance, including at zero velocity."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    reward = ((last_air_time - threshold) * first_contact).sum(dim=1)
    return reward * _fully_biped(env, command_name)


def feet_clearance_flat(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward clearance of the stepping feet in biped mode, weighting shortfall by horizontal speed."""
    asset = env.scene[asset_cfg.name]
    height = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    speed = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    shortfall = (target_height - height).clamp_min(0.0).square()
    error = (shortfall * torch.tanh(tanh_mult * speed)).sum(dim=1)

    return torch.exp(-error / std) * _fully_biped(env, command_name)


class feet_gait(ManagerTermBase):
    """Reward joint contact tracking of the configured periodic gait.

    Each foot follows the same normalized gait cycle with an individual phase
    offset. A phase below ``threshold`` represents stance; otherwise it
    represents swing. The raw reward is 2 when all feet match their expected
    contact states and 0 otherwise.

    The phase offsets are static configuration, so they are transferred to the
    simulation device once when the reward term is initialized.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        period = cfg.params["period"]
        offset = cfg.params.get("offset", [0.0, 0.5])  # this is a bipedal setup
        sensor_cfg = cfg.params["sensor_cfg"]

        if period <= 0.0:
            raise ValueError(f"Expected period to be positive, got {period}.")
        if len(offset) != len(sensor_cfg.body_ids):
            raise ValueError(
                f"Expected one phase offset per selected foot, got {len(offset)} offsets "
                f"and {len(sensor_cfg.body_ids)} feet."
            )

        self._phase_offsets = torch.tensor(offset, device=env.device).unsqueeze(0)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        period: float,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        offset: list[float] = [0.0, 0.5],  # this is a bipedal setup
        threshold: float = 0.5,
    ) -> torch.Tensor:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        is_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0

        global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
        leg_phase = torch.remainder(global_phase + self._phase_offsets, 1.0)

        # A threshold above 0.5 introduces a double-stance portion of the cycle.
        is_stance = leg_phase < threshold
        reward = 2.0 * (is_stance == is_contact).all(dim=1).float()

        return reward * _fully_biped(env, command_name)


class joint_torques_l2_soft_limit(ManagerTermBase):
    """L2 torque penalty plus a steeper L2 once the actuator limit is reached.

    The cost is ``tau^2 + over_soft_limit_scale * relu(|tau| - tau_soft)^2
    + over_hard_limit_scale * tau^2 * (|tau| >= tau_hard)``, where
    ``tau_soft = soft_joint_torque_limit_factor * torque_limit_nominal`` and
    ``tau_hard = torque_limit_nominal``. Below the soft limit the extra terms
    are zero, so this matches ``joint_torques_l2``. The hard term is nonzero
    at the actuator limit itself, not only past it. Torque is the pre-clip
    computed torque, capped by ``torque_clip``.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        torque_limit_nominal = float(cfg.params["torque_limit_nominal"])
        soft_joint_torque_limit_factor = float(cfg.params["soft_joint_torque_limit_factor"])
        hard_joint_torque_limit_factor = float(cfg.params["hard_joint_torque_limit_factor"])
        self._asset: Articulation = env.scene[asset_cfg.name]
        self._joint_ids = asset_cfg.joint_ids
        self._over_soft_limit_scale = float(cfg.params["over_soft_limit_scale"])
        self._over_hard_limit_scale = float(cfg.params["over_hard_limit_scale"])
        self._torque_clip = float(cfg.params["torque_clip"])
        self._soft_limit = soft_joint_torque_limit_factor * torque_limit_nominal
        self._hard_limit = hard_joint_torque_limit_factor * torque_limit_nominal

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        torque_limit_nominal: float = 30.0,
        soft_joint_torque_limit_factor: float = 0.8,
        hard_joint_torque_limit_factor: float = 0.95,
        over_soft_limit_scale: float = 50.0,
        over_hard_limit_scale: float = 20.0,
        torque_clip: float = 50.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        del env, torque_limit_nominal, soft_joint_torque_limit_factor, hard_joint_torque_limit_factor,
        del over_soft_limit_scale, over_hard_limit_scale, torque_clip, asset_cfg
        # computed joint torque
        tau = self._asset.data.computed_torque[:, self._joint_ids].abs().clamp(max=self._torque_clip)
        tau_sq = torch.square(tau)
        # excess past the soft limit; hard penalty turns on at the actuator limit
        soft_excess = (tau - self._soft_limit).clamp(min=0.0)
        at_hard_limit = (tau >= self._hard_limit).to(dtype=tau.dtype)
        reward = (
            tau_sq
            + self._over_soft_limit_scale * torch.square(soft_excess)
            + self._over_hard_limit_scale * tau_sq * at_hard_limit
        )
        return torch.sum(reward, dim=1)
