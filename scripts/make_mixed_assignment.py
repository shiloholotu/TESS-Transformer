"""Assign each test curve to a cadence, once, with a fixed random seed.

Each true class is split as evenly as possible across the cadences, so a rare
class is not all sent to one model. The same file is reused for both confusion
matrices.

Example:
  python scripts/make_mixed_assignment.py \\
    --test-pt data/native/test.safetensors \\
    --output data/mixed_test_assignment.pt \\
    --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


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


def parse_cadences(text: str) -> list[int]:
    cadences: list[int] = []
    for piece in text.split(","):
        token = piece.strip().lower().rstrip("x")
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Could not read cadence {piece!r}. Use something like 1,2,4.")
        cadence = int(token)
        if cadence < 1:
            raise ValueError(f"Cadence must be >= 1, got {cadence}.")
        cadences.append(cadence)
    if len(cadences) < 2:
        raise ValueError("Pass at least two cadences, for example 1,2,4.")
    if len(set(cadences)) != len(cadences):
        raise ValueError(f"Duplicate cadences in {text!r}.")
    return cadences


def class_indices(labels: torch.Tensor) -> np.ndarray:
    if labels.ndim == 2:
        return labels.argmax(dim=1).cpu().numpy().astype(np.int64, copy=False)
    if labels.ndim == 1:
        return labels.cpu().numpy().astype(np.int64, copy=False)
    raise ValueError(f"labels must have shape (N,) or (N, classes), got {tuple(labels.shape)}.")


def normalize_label_map(raw: object) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise TypeError(f"label_map should be a dict, got {type(raw).__name__}.")
    return {str(name): int(index) for name, index in raw.items()}


def assign_cadences(label_indices: np.ndarray, cadences: list[int], seed: int) -> np.ndarray:
    """Split every class across cadences. Counts within a class differ by at most 1."""
    rng = np.random.default_rng(seed)
    assignment = np.full(label_indices.shape[0], -1, dtype=np.int64)
    for class_id in sorted(np.unique(label_indices).tolist()):
        rows = np.flatnonzero(label_indices == class_id)
        rng.shuffle(rows)
        order = np.array(cadences, dtype=np.int64)
        rng.shuffle(order)
        for offset, row in enumerate(rows):
            assignment[row] = order[offset % len(order)]
        counts = [int(np.sum(assignment[rows] == cadence)) for cadence in cadences]
        if max(counts) - min(counts) > 1:
            raise RuntimeError(f"Class {class_id} was not split evenly: {counts}.")
    if np.any(assignment < 1):
        raise RuntimeError("Some test curves were not assigned a cadence.")
    return assignment


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a repeatable mixed-cadence assignment for the test set."
    )
    parser.add_argument("--test-pt", type=Path, required=True, help="Native test .pt or .safetensors file")
    parser.add_argument("--output", type=Path, required=True, help="Where to write mixed_test_assignment.pt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--cadences",
        default="1,2,4",
        help="Cadences to assign, comma-separated (default: 1,2,4). Use 1,4 if you are skipping 2x.",
    )
    args = parser.parse_args(argv)

    cadences = parse_cadences(args.cadences)
    path = args.test_pt
    data = load_tensor_file(path)
    if "labels" not in data:
        raise KeyError(f"{path} has no labels.")
    if "label_map" not in data:
        raise KeyError(
            f"{path} has no label_map. For .safetensors files, keep the matching .json in the same folder."
        )
    label_map = normalize_label_map(data["label_map"])
    labels = data["labels"]
    indices = class_indices(labels)
    assignment = assign_cadences(indices, cadences, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "assignment": torch.from_numpy(assignment),
            "seed": args.seed,
            "cadences": cadences,
            "n": int(assignment.shape[0]),
        },
        args.output,
    )

    print(f"Wrote {args.output}")
    print(f"Seed: {args.seed}")
    print(f"Test curves: {assignment.shape[0]}")
    print("Each true class is split as evenly as possible across cadences.")
    totals = ", ".join(f"{cadence}x={int(np.sum(assignment == cadence))}" for cadence in cadences)
    print(f"Cadence counts: {totals}")
    print("Per class:")
    for name, class_id in sorted(label_map.items(), key=lambda item: item[1]):
        chosen = assignment[indices == class_id]
        parts = ", ".join(f"{cadence}x={int(np.sum(chosen == cadence))}" for cadence in cadences)
        print(f"  {name}: {parts} (n={int(chosen.size)})")


if __name__ == "__main__":
    main()
