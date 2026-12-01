"""Check a direct construction against the frozen test predictions."""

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
    parser.add_argument("--test-data", type=Path, required=True, help="Test signals, noise, masks and seeds")
    parser.add_argument("--reference", type=Path, required=True, help="Archived predictions and per-source metrics")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "model_source"
    folder = Path(__file__).resolve().parent
    expected_path = (folder / "dgf_checkpoint_states.pt").resolve()
    construction = True
    checkpoint_files = set()

    def audit(event, arguments):
        if event == "open" and isinstance(arguments[0], str):
            p = Path(arguments[0])
            if p.suffix.lower() in (".pt", ".pth", ".ckpt", ".safetensors"):
                checkpoint_files.add(p.resolve())
                if p.resolve() != expected_path:
                    raise RuntimeError(f"Unexpected checkpoint access: {p}")
            if construction and p.suffix.lower() in (".npy", ".npz"):
                raise RuntimeError(f"Unexpected construction-time data access: {p}")

    sys.addaudithook(audit)
    initial, refs = load_dgf(source, folder, "final_fit_start")
    assert len(refs) == 349
    assert len(initial.state_dict()) == 399
    del initial, refs
    model, _ = load_dgf(source, folder, device="cuda")
    assert len(model.state_dict()) == 399
    construction = False
    from single_cwt import configure
    from prd_physical.common import Preprocess, metric
    from prd_variable.data import variable_mask

    configure()
    pre = Preprocess(np.load(folder / "calibration_psd.npz")["psd"], "white")
    test = args.test_data
    signal = np.load(test / "truth.npy", mmap_mode="r")
    noise = np.load(test / "noise.npy", mmap_mode="r")
    seeds = np.load(test / "seeds.npy")
    mask = variable_mask(np.load(test / "mask.npy"), seeds, 410000000)
    archived = np.load(args.reference / "test_prediction.npy", mmap_mode="r")
    metrics = np.load(args.reference / "test_per_source.npz")
    assert np.array_equal(seeds, metrics["seeds"])
    values, errors = [], []
    with torch.inference_mode():
        for lo in range(0, len(signal), 64):
            hi = min(len(signal), lo + 64)
            m = mask[lo:hi]
            obs = pre.encode(signal[lo:hi] * (1 - m[:, None]) + noise[lo:hi])
            x = torch.from_numpy(obs).cuda()
            v = dict(input=x, mask=torch.from_numpy(m).cuda(), bands=model.base.input_bands(x),
                     q=x.new_zeros((hi-lo, 2, 2, 16, 264)))
            y = model(v)[0].cpu().numpy()
            original = archived[lo:hi]
            errors.append(np.linalg.norm((y-original).reshape(len(y), -1), axis=1)
                          / np.linalg.norm(original.reshape(len(y), -1), axis=1))
            values.append(metric(signal[lo:hi], pre.decode(y), pre.psd))
    assert checkpoint_files == {expected_path}
    mismatches = np.concatenate(values)
    error = np.max(np.concatenate(errors)).item()
    diff = np.max(np.abs(mismatches-metrics["new_mismatch"])).item()
    assert error < 2e-5 and diff < 1e-6
    sources = ("single_cwt.py", "inherited/campaign.py", "inherited/snapshot/prd_conditioned/model.py",
               "inherited/snapshot/prd_variable/model.py", "inherited/snapshot/prd_tail/model.py")
    report = dict(
        test_sources=len(seeds), state_entries=len(model.state_dict()),
        test_mismatch=mismatches.mean().item(), max_abs_per_source_mismatch_difference=diff,
        max_per_source_relative_waveform_difference=error,
        checkpoint_files_opened=[p.name for p in checkpoint_files],
        strict_loads=["final_fit_start", "published_estimator"],
        model_source_sha256={p: hashlib.sha256((source / p).read_bytes()).hexdigest() for p in sources},
        loader_sha256=hashlib.sha256((folder / "final_model.py").read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(expected_path.read_bytes()).hexdigest(),
        torch_version=str(torch.__version__), device=torch.cuda.get_device_name(),
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
