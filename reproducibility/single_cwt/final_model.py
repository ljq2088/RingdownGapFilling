"""Build the selected DGF architecture directly from its model source and weights."""

import hashlib
import json
import sys
from pathlib import Path
from types import MethodType

import torch
from torch import nn


def load_dgf(source_dir, weights_dir, role="published_estimator", device="cpu"):
    """Return the restored DGF model and its named L2-SP reference tensors."""
    if role not in ("published_estimator", "final_fit_start"):
        raise ValueError(f"Unknown full model state: {role}")
    sys.path.insert(0, str(Path(source_dir).resolve()))
    from single_cwt import Entrance, Model, UnifiedCWT, unified_frequency_forward
    from campaign import projected_forward
    from prd_conditioned.model import ConditionedDGF
    from prd_tail.model import TailModel

    class FinalDGF(Model):
        def __init__(self):
            nn.Module.__init__(self)
            self.kind = "mha"
            self.variant = "c2"
            self.base = ConditionedDGF("noise_phase", initialize=False)
            self.tail = TailModel("tail_unet", initialize=False)
            self.cwt = UnifiedCWT()
            self.freq.frequency = nn.Identity()
            self.freq.unified_entry = Entrance(self.variant)
            self.freq.single_kind = self.variant
            self.freq.time_frequency_features = MethodType(unified_frequency_forward, self.freq)
            self.freq.backbone.dgf.base.encoder.QtranTimeMixer = nn.Identity()
            for layer in self.layers:
                layer.register_buffer("blend", torch.tensor(1.0))
                layer.forward = MethodType(projected_forward, layer)
            self.phase_adapter = nn.Linear(192, 192)

    folder = Path(weights_dir)
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / manifest["artifact"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("DGF weight file does not match its manifest")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FinalDGF()
    model.load_state_dict(state[role], strict=True)
    model.parameter_groups(False)
    return model.to(device).eval(), state["l2sp_reference"]
