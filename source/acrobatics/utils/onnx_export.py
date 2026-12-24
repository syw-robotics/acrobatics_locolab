"""ONNX export for robot acrobatics policies."""

from pathlib import Path


def action_offset(action_manager):
    """Convert the free-leg target shift to policy action units."""
    import torch

    delta = torch.zeros(sum(action_manager.action_term_dim), dtype=torch.float32, device="cpu")
    # last_action without an action_name observes the entire action vector.
    slices = {None: slice(None)}
    start = 0
    for name, width in zip(action_manager.active_terms, action_manager.action_term_dim):
        slices[name] = slice(start, start + width)
        term = action_manager.get_term(name)
        if hasattr(term, "_free_target"):
            action_ids = term._free_action_ids.detach().cpu()
            joint_ids = term._free_joint_ids.detach().cpu()
            target = term._free_target.detach().to("cpu", torch.float32)
            default = term._asset.data.default_joint_pos.torch[0].detach().to("cpu", torch.float32)
            scale = term._scale
            if isinstance(scale, torch.Tensor):
                scale = (scale[0] if scale.ndim > 1 else scale).detach().to("cpu", torch.float32)[action_ids]
            # The joint target is action * scale + default, so divide the target shift by scale.
            delta[start + action_ids] = (target - default[joint_ids]) / scale
        start += width
    return delta, slices


def pack_actor(actor, env):
    """Add stance-dependent observation and action transforms to the ONNX actor."""
    import torch

    # The actor input concatenates each term's flattened history in observation-manager order.
    manager = env.observation_manager
    names = manager.active_terms["policy"]
    widths = [shape[0] for shape in manager.group_obs_term_dim["policy"]]
    cfgs = manager._group_obs_term_cfgs["policy"]
    histories = [max(1, int(getattr(cfg, "history_length", 1) or 1)) for cfg in cfgs]
    for name, width, history in zip(names, widths, histories):
        if width % history:
            raise ValueError(f"Observation term {name!r} dim {width} is not divisible by history_len {history}")

    delta, action_slices = action_offset(env.action_manager)
    
    if "stand_command" not in names or delta.abs().max() == 0:
        return actor

    stand_index = names.index("stand_command")
    stand_history = histories[stand_index]
    # Map each last_action term to its slice of delta. Go2W observes leg and wheel actions separately.
    previous_actions = {}
    for index, cfg in enumerate(cfgs):
        if getattr(cfg.func, "__name__", "") != "last_action":
            continue
        action_slice = action_slices[(cfg.params or {}).get("action_name")]
        term_delta = delta[action_slice]
        term_dim = widths[index] // histories[index]
        if term_dim != term_delta.numel():
            raise ValueError(
                f"Observation term {names[index]!r} dim {term_dim} does not match action delta dim {term_delta.numel()}"
            )
        if histories[index] == stand_history and term_delta.abs().max() > 0:
            previous_actions[index] = action_slice

    class PackedActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = actor
            self.register_buffer("delta", delta)

        def forward(self, obs):
            chunks = list(obs.split(widths, dim=1))
            stand = chunks[stand_index].unflatten(1, (stand_history, 1))
            # Shift stance history back one frame for last_action. Reuse the oldest
            # stance for the first action because its preceding command is unavailable.
            previous_stand = torch.cat((stand[:, :1], stand[:, :-1]), dim=1)
            for index, chunk in enumerate(chunks):
                if histories[index] != stand_history:
                    continue
                if names[index] == "velocity_commands":
                    # stand_command is 0 on all fours and 1 in two-foot stance.
                    velocity = chunk.unflatten(1, (stand_history, -1))
                    chunks[index] = (velocity * stand).flatten(1)
                elif index in previous_actions:
                    # Undo the exported offset so the actor sees the raw action used in training.
                    actions = chunk.unflatten(1, (stand_history, -1))
                    chunks[index] = (actions - previous_stand * self.delta[previous_actions[index]]).flatten(1)
            # Package the current free-leg offset into the exported action.
            return self.actor(torch.cat(chunks, dim=1)) + stand[:, -1] * self.delta

    return PackedActor().eval()


def export_onnx(runner, policy, export_model_dir):
    """Export the packed actor through LocoLab's ONNX callback."""
    import torch
    from z_rl.runners.on_policy_runner import export_to_onnx

    path = Path(export_model_dir) / "policy.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.device("cpu"):
        actor = runner.alg.get_policy().as_onnx(verbose=False).cpu().eval()
        model = pack_actor(actor, runner.env.unwrapped)
        export_to_onnx(
            model, actor.get_dummy_inputs(), str(path), export_params=True, opset_version=18,
            verbose=False, input_names=actor.input_names, output_names=actor.output_names,
        )
    print(f"[INFO] Exported ONNX model to: {path}")
