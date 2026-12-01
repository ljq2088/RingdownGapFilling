"""Optimizer and anchored objective for the reported full-population DGF fit."""

import torch


L2SP_STRENGTH = 0.4573917924760479


def _new_module(name):
    return "unified_entry" in name or "phase_adapter" in name


class AnchoredPenalty:
    """Bind the named, fixed reference tensors to a DGF model on its training device."""

    def __init__(self, named_parameters, reference):
        inherited = {
            name: value
            for name, value in named_parameters
            if value.requires_grad and not _new_module(name)
        }
        if inherited.keys() != reference.keys():
            raise ValueError("L2-SP reference keys do not match the trainable inherited tensors.")
        self.parameters = tuple(inherited.values())
        anchors, weights = [], []
        for name, parameter in inherited.items():
            anchor = reference[name].detach().to(parameter)
            if anchor.shape != parameter.shape:
                raise ValueError(f"Shape mismatch in L2-SP reference for {name}.")
            scale = anchor.square().mean().clamp_min(1e-4)
            anchors.append(anchor.flatten())
            weights.append(torch.full_like(anchor, 1 / (len(inherited) * anchor.numel())).flatten() / scale)
        self.anchor = torch.cat(anchors)
        self.weights = torch.cat(weights)

    def __call__(self):
        current = torch.cat([p.reshape(-1) for p in self.parameters])
        return ((current - self.anchor).square() * self.weights).sum()


def configure_final_fit(model, reference):
    """Use after strictly loading final_fit_start and placing the model on the chosen device.

    Returns an unscaled differentiable penalty, a fresh AdamW optimizer, and
    its validation-driven scheduler. The model uses its archived active
    parameter mask and inference-mode layers throughout optimization.
    """
    model.parameter_groups(False)
    model.eval()
    model._reg_dropout = False
    model._dropout_probability = 0.0
    penalty = AnchoredPenalty(model.named_parameters(), reference)
    groups = {}
    for name, value in model.named_parameters():
        if value.requires_grad:
            new = _new_module(name)
            decay = value.ndim > 1 and "norm" not in name.lower()
            groups.setdefault((new, decay), []).append(value)
    optimizer = torch.optim.AdamW([
        {"params": values, "lr": 1e-5 if new else 1e-6,
         "weight_decay": 1e-5 if decay else 0.0, "kind": "new" if new else "inherited"}
        for (new, decay), values in groups.items()
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=8, threshold=1e-6, threshold_mode="abs",
        min_lr=[1e-7 if group["kind"] == "new" else 1e-8 for group in optimizer.param_groups],
    )
    return penalty, optimizer, scheduler
