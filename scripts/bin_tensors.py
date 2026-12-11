"""Coarsen light-curve tensors by averaging neighboring real points.

Padding (mask is False) is left out of the average. A short leftover group at
the end becomes its own bin. Rows are not shuffled, so row 5 is still the same
star after binning.

Example:
  python scripts/bin_tensors.py \\
    --train-pt data/native/train.safetensors \\
    --test-pt data/native/test.safetensors \\
    --factors 2,4 \\
    --output-dir data/binned
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def load_tensor_file(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = dict(load_file(str(path)))
        meta_path = path.with_suffix(".json")
        if meta_path.is_file():
            with meta_path.open(encoding="utf-8") as handle:
                data.update(json.load(handle))
        return data
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_factors(text: str) -> list[int]:
    factors: list[int] = []
    for piece in text.split(","):
        token = piece.strip().lower().rstrip("x")
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Could not read binning factor {piece!r}. Use something like 2,4.")
        factor = int(token)
        if factor < 2:
            raise ValueError(f"Binning factor must be >= 2, got {factor}.")
        factors.append(factor)
    if not factors:
        raise ValueError("Pass at least one factor, for example 2,4.")
    if len(set(factors)) != len(factors):
        raise ValueError(f"Duplicate factors in {text!r}.")
    return factors


def normalize_label_map(raw: object) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise TypeError(f"label_map should be a dict, got {type(raw).__name__}.")
    return {str(name): int(index) for name, index in raw.items()}


def class_indices(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim == 2:
        return labels.argmax(dim=1).to(torch.int64)
    if labels.ndim == 1:
        return labels.to(torch.int64)
    raise ValueError(f"labels must have shape (N,) or (N, classes), got {tuple(labels.shape)}.")


def require_curves(data: dict, path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    missing = [key for key in ("flux", "time", "labels", "mask") if key not in data]
    if missing:
        raise KeyError(f"{path} is missing {missing}. Expected flux, time, labels, and mask.")
    if "label_map" not in data:
        raise KeyError(
            f"{path} has no label_map. For .safetensors files, keep the matching .json in the same folder."
        )
    flux = data["flux"].detach().cpu().to(torch.float32)
    time = data["time"].detach().cpu().to(torch.float32)
    labels = data["labels"].detach().cpu()
    mask = data["mask"].detach().cpu().bool()
    if flux.ndim != 2 or time.shape != flux.shape or mask.shape != flux.shape:
        raise ValueError(
            f"{path} shapes do not match: flux {tuple(flux.shape)}, time {tuple(time.shape)}, mask {tuple(mask.shape)}."
        )
    if labels.shape[0] != flux.shape[0]:
        raise ValueError(f"{path} has {labels.shape[0]} labels but {flux.shape[0]} curves.")
    if mask.any() and not torch.isfinite(flux[mask]).all():
        raise ValueError(f"{path} has NaN or Inf flux on real (unmasked) points.")
    if mask.any() and not torch.isfinite(time[mask]).all():
        raise ValueError(f"{path} has NaN or Inf time on real (unmasked) points.")
    return flux, time, labels, mask, normalize_label_map(data["label_map"])


def bin_1d(values: np.ndarray, factor: int) -> np.ndarray:
    """Average `values` in groups of `factor`. A short tail is its own last bin."""
    if values.size == 0:
        return np.empty(0, dtype=np.float32)
    n_full = values.size // factor
    parts: list[np.ndarray] = []
    if n_full:
        folded = values[: n_full * factor].reshape(n_full, factor)
        parts.append(folded.mean(axis=1).astype(np.float32, copy=False))
    remainder = values.size % factor
    if remainder:
        tail = np.float32(values[n_full * factor :].mean())
        parts.append(np.array([tail], dtype=np.float32))
    return np.concatenate(parts)


def bin_matrix(
    flux: torch.Tensor, time: torch.Tensor, mask: torch.Tensor, factor: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flux_np = flux.numpy()
    time_np = time.numpy()
    mask_np = mask.numpy()
    n_curves, seq_len = flux_np.shape
    out_len = math.ceil(seq_len / factor)
    out_flux = np.zeros((n_curves, out_len), dtype=np.float32)
    out_time = np.zeros((n_curves, out_len), dtype=np.float32)
    out_mask = np.zeros((n_curves, out_len), dtype=bool)

    for i in tqdm(range(n_curves), desc=f"bin {factor}x", leave=False):
        valid = mask_np[i]
        binned_flux = bin_1d(flux_np[i, valid], factor)
        binned_time = bin_1d(time_np[i, valid], factor)
        n_bins = int(binned_flux.shape[0])
        if n_bins > out_len:
            raise RuntimeError(
                f"Curve {i} needs {n_bins} bins but the padded length is {out_len}. "
                "That means it has more real points than the sequence length."
            )
        out_flux[i, :n_bins] = binned_flux
        out_time[i, :n_bins] = binned_time
        out_mask[i, :n_bins] = True

    binned_flux_t = torch.from_numpy(out_flux)
    binned_time_t = torch.from_numpy(out_time)
    binned_mask_t = torch.from_numpy(out_mask)
    if not torch.isfinite(binned_flux_t[binned_mask_t]).all() or not torch.isfinite(binned_time_t[binned_mask_t]).all():
        raise ValueError(f"{factor}x binning produced NaN or Inf. Padding zeros may have been averaged in.")
    return binned_flux_t, binned_time_t, binned_mask_t


def median_time_step(time: torch.Tensor, mask: torch.Tensor) -> float:
    time_np = time.numpy()
    mask_np = mask.numpy()
    steps: list[float] = []
    for i in range(time_np.shape[0]):
        valid_time = time_np[i, mask_np[i]]
        if valid_time.size >= 2:
            steps.append(float(np.median(np.diff(valid_time))))
    if not steps:
        return float("nan")
    return float(np.median(steps))


def format_class_counts(labels: torch.Tensor, label_map: dict[str, int]) -> str:
    names = [name for name, _ in sorted(label_map.items(), key=lambda item: item[1])]
    counts = torch.bincount(class_indices(labels), minlength=len(names))
    return ", ".join(f"{name}={int(counts[index])}" for index, name in enumerate(names))


def save_binned(
    split: str,
    factor: int,
    flux: torch.Tensor,
    time: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    label_map: dict[str, int],
    output_dir: Path,
    native_step: float,
) -> Path:
    out_len = int(flux.shape[1])
    if out_len <= 111:
        print(
            f"WARNING: {factor}x curves are length {out_len}. The model convolution window is 111, "
            "so the curve must stay longer than that. Do not coarsen this far."
        )
    destination = output_dir / f"{split}_{factor}x.pt"
    torch.save(
        {
            "flux": flux,
            "time": time,
            "labels": labels,
            "mask": mask,
            "label_map": label_map,
            "seq_len": out_len,
            "factor": factor,
        },
        destination,
    )
    step = median_time_step(time, mask)
    ratio = step / native_step if native_step and math.isfinite(native_step) and native_step != 0 else float("nan")
    print(
        f"Wrote {destination}  shape={tuple(flux.shape)}  "
        f"median time step={step:.5f} days ({ratio:.2f}x native)"
    )
    if math.isfinite(ratio) and not (0.7 * factor <= ratio <= 1.3 * factor):
        print(
            f"WARNING: expected the {factor}x time step to be about {factor} times the native step, "
            f"but it was {ratio:.2f} times. Check that padding zeros were not included in the average."
        )
    print(f"  class counts: {format_class_counts(labels, label_map)}")
    return destination


def bin_one_file(path: Path, factors: list[int], output_dir: Path, split: str) -> None:
    print(f"Loading {path}")
    flux, time, labels, mask, label_map = require_curves(load_tensor_file(path), path)
    native_step = median_time_step(time, mask)
    print(
        f"  {split}: {flux.shape[0]} curves, length {flux.shape[1]}, "
        f"median time step {native_step:.5f} days"
    )
    print(f"  class counts: {format_class_counts(labels, label_map)}")
    labels = labels.clone()
    original_index = class_indices(labels).clone()
    for factor in factors:
        binned_flux, binned_time, binned_mask = bin_matrix(flux, time, mask, factor)
        if binned_flux.shape[0] != original_index.shape[0]:
            raise RuntimeError(f"{split} {factor}x changed the number of curves.")
        if not torch.equal(class_indices(labels), original_index):
            raise RuntimeError(f"{split} labels changed while writing {factor}x. Row order must stay the same.")
        save_binned(
            split,
            factor,
            binned_flux,
            binned_time,
            labels,
            binned_mask,
            label_map,
            output_dir,
            native_step,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Average real light-curve points into coarser cadences.")
    parser.add_argument("--train-pt", type=Path, required=True, help="Native train .pt or .safetensors file")
    parser.add_argument("--test-pt", type=Path, required=True, help="Native test .pt or .safetensors file")
    parser.add_argument("--factors", default="2,4", help="Comma-separated factors, for example 2,4")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for train_{k}x.pt and test_{k}x.pt")
    args = parser.parse_args(argv)

    factors = parse_factors(args.factors)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    bin_one_file(args.train_pt, factors, output_dir, "train")
    bin_one_file(args.test_pt, factors, output_dir, "test")
    print("Binning finished. Labels were copied in the original row order.")


if __name__ == "__main__":
    main()
