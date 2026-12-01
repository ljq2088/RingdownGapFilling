"""Run one final-stage DGF optimizer update on deterministic synthetic waveforms."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from waveform_loss import waveform_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Checkpoint and model-source bundle directory")
    parser.add_argument("--model-source", type=Path, help="Verified project source tree (default: bundle/model_source)")
    parser.add_argument("--optimizer-dir", type=Path, help="Directory containing final_fit.py (default: bundle)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    folder = args.bundle.resolve()
    sys.path.insert(0, str(folder))
    sys.path.insert(0, str((args.optimizer_dir or folder).resolve()))
    from final_model import load_dgf
    from final_fit import configure_final_fit, L2SP_STRENGTH

    manifest = json.loads((folder / "source_manifest.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = (args.model_source or folder / "model_source").resolve()
    for name, expected in manifest["source_sha256"].items():
        target_path = (root / name).resolve()
        if root not in target_path.parents or target_path.suffix != ".py":
            raise ValueError(f"Invalid model source path {name}")
        if hashlib.sha256(target_path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Model source checksum mismatch for {name}")
    model, reference = load_dgf(root, folder, role="final_fit_start", device=args.device)
    penalty, optimizer, _ = configure_final_fit(model, reference)
    t = torch.arange(1056, dtype=torch.float32)
    target = torch.stack((torch.cos(.026*t), torch.sin(.031*t+.4))) * torch.exp(-t/220)
    target = torch.stack((target, .8*target.flip(0))).to(args.device)
    mask = torch.zeros((2, 1056), device=args.device)
    mask[0, 80:162] = 1
    mask[1, 214:287] = 1
    rng = torch.Generator(device="cpu").manual_seed(65473)
    noise = torch.randn(target.shape, generator=rng).to(args.device)
    x = target*(1-mask[:, None])+.05*noise
    v = dict(input=x, mask=mask, bands=model.base.input_bands(x),
             q=x.new_zeros((len(x), 2, 2, 16, 264)))
    reference_weight = model.phase_adapter.weight.detach().clone()
    pred, _ = model(v)
    data_term = waveform_loss(pred, target, mask, model.tail.transfer)
    anchor_term = penalty()
    loss = data_term + L2SP_STRENGTH*anchor_term
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    update = (model.phase_adapter.weight.detach()-reference_weight).abs().max().item()
    if not torch.isfinite(loss).item() or not (grad.item() > 0 and update > 0):
        raise RuntimeError("Smoke-test update did not produce a finite loss and a parameter change")
    print(json.dumps(dict(device=args.device, synthetic_records=len(target), waveform_loss=data_term.detach().item(),
                          l2sp_unscaled=anchor_term.detach().item(), total_loss=loss.detach().item(),
                          grad_norm_before_clip=grad.item(), max_phase_adapter_weight_change=update), indent=2))


if __name__ == "__main__":
    main()
