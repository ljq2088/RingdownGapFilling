"""Reconstruct the DGF graph from the archived project sources and check test waveforms."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from final_model import load_dgf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--forbid-directory", type=Path,
                        help="Reject all file opens under this path, e.g. a legacy checkout.")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    forbidden = args.forbid_directory.resolve() if args.forbid_directory else None
    allowed_weights = folder / "dgf_checkpoint_states.pt"

    def audit(event, arguments):
        if event != "open" or not isinstance(arguments[0], str):
            return
        path = Path(arguments[0]).resolve()
        if forbidden is not None and forbidden in path.parents:
            raise RuntimeError(f"Unexpected access to {path}")
        if path.suffix in (".pt", ".pth", ".ckpt", ".safetensors") and path != allowed_weights:
            raise RuntimeError(f"Unexpected weights {path}")

    sys.addaudithook(audit)
    manifest = json.loads((folder / "source_manifest.json").read_text())
    root = folder / "model_source"
    for name, expected in manifest["source_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch for {name}")
    for name, key in (("whitened_example.npz", "example_sha256"),
                      ("calibration_psd.npz", "calibration_sha256")):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Data checksum mismatch for {name}")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_dgf(root, folder, device=args.device)
    with np.load(folder / 'whitened_example.npz') as data, torch.inference_mode():
        x = torch.from_numpy(data["whitened_input"]).to(args.device)
        mask = torch.from_numpy(data["gap_mask"]).to(args.device)
        v = dict(input=x, mask=mask, bands=model.base.input_bands(x),
                 q=x.new_zeros((len(x), 2, 2, 16, 264)))
        y = model(v)[0].cpu().numpy()
        reference = data["archived_whitened_output"]
        err = (np.linalg.norm((y-reference).reshape(len(y), -1), axis=1)
               / np.linalg.norm(reference.reshape(len(y), -1), axis=1))
        assert err.max() < 2e-5, err
        print(json.dumps({"sources": len(x), "device": args.device,
                          "max_relative_whitened_output_error": float(err.max())}, indent=2))


if __name__ == "__main__":
    main()
