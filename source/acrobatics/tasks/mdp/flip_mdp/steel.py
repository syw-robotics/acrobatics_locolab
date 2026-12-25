"""Steel foot-ground compliance for flips."""

import torch
import warp as wp

from isaaclab_newton.envs.mdp.events import rigid_body_material_bindings
from isaaclab_newton.physics import SteelSolverCfg
from isaaclab_newton.physics.steel_solver import SteelSolver

from isaaclab.utils import configclass


@wp.kernel(enable_backward=False)
def _set_contact_material(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    material: wp.array[wp.vec2],
    stiffness: wp.array[float],
    damping: wp.array[float],
    friction: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = shape_body[shape0[i]]
    b = shape_body[shape1[i]]
    # The plane is the only static collider. Unselected bodies have zero stiffness.
    pair = wp.vec2(0.0, 0.0)
    if a < 0 and b >= 0:
        pair = material[b]
    elif b < 0 and a >= 0:
        pair = material[a]
    stiffness[i] = pair[0]
    damping[i] = pair[1]
    friction[i] = 1.0  # multiplier on the existing pair friction


class SoftContactSteelSolver(SteelSolver):
    def build(self, model, mode, env_template=None):
        self.material = wp.zeros(model.body_count, dtype=wp.vec2, device=model.device)
        return super().build(model, mode, env_template)

    def prepare_contacts(self, contacts, pipeline):
        # Ordinary plane collisions don't allocate Steel's per-contact material arrays.
        contacts.rigid_contact_stiffness = wp.zeros(contacts.rigid_contact_max, device=contacts.device)
        contacts.rigid_contact_damping = wp.zeros_like(contacts.rigid_contact_stiffness)
        contacts.rigid_contact_friction = wp.zeros_like(contacts.rigid_contact_stiffness)
        super().prepare_contacts(contacts, pipeline)

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        wp.launch(
            _set_contact_material,
            dim=contacts.rigid_contact_max,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                self.native.model.shape_body,
                self.material,
                contacts.rigid_contact_stiffness,
                contacts.rigid_contact_damping,
                contacts.rigid_contact_friction,
            ],
            device=self.native.model.device,
        )
        super().step(state_in, state_out, control, contacts, dt, observables=observables)


@configclass
class SoftContactSteelSolverCfg(SteelSolverCfg):
    contact_compliance: bool = True


def randomize_steel_ground(
    env, env_ids, asset_cfg, compression_mm, probabilities, damping_ratio_range, contacts_per_foot=1
):
    """Share a ground material across the feet. Split each foot's static load between nominal contact points."""
    backend = getattr(env.sim.backend_manager, "backend", None)
    if not isinstance(getattr(backend, "solver_ops", None), SoftContactSteelSolver):
        return
    robot = env.scene[asset_cfg.name]
    model = backend.model
    _, _, shapes = rigid_body_material_bindings(robot, asset_cfg.body_ids, model)
    bodies = wp.to_torch(robot.root_view.get_attribute("shape_body", model))[:, 0, shapes]
    masses = wp.to_torch(robot.root_view.get_attribute("body_mass", model))[:, 0].sum(dim=1)
    if env_ids is not None:
        bodies, masses = bodies[env_ids], masses[env_ids]
    mass = masses / (len(asset_cfg.body_ids) * contacts_per_foot)
    levels = torch.multinomial(torch.tensor(probabilities, device=env.device), len(mass), replacement=True)
    low, high = mass.new_tensor(compression_mm)[levels].unbind(dim=1)
    depth = torch.lerp(low, high, torch.rand_like(mass)) * 0.001
    k = torch.where(depth > 0, mass * 9.81 / depth.clamp_min(1e-6), 0.0)
    c = 2 * torch.empty_like(mass).uniform_(*damping_ratio_range) * torch.sqrt(k * mass)
    wp.to_torch(backend.solver_ops.material)[bodies] = torch.stack((k, c), dim=1)[:, None]
