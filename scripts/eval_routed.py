"""Compare downsample-all against specialist models on one mixed test set.

Downsample-all scores every star with the 4x curve and the 4x model.
Routed specialists send each star to the model that matches its saved cadence.
Both confusion matrices use the same assignment.

Example:
  python scripts/eval_routed.py \\
    --assignment data/mixed_test_assignment.pt \\
    --test-1x data/native/test.safetensors \\
    --test-2x data/binned/test_2x.pt \\
    --test-4x data/binned/test_4x.pt \\
    --ckpt-1x runs/specialist_1x/cl_model_0.8800.ckpt \\
    --ckpt-2x runs/specialist_2x/cl_model_0.8700.ckpt \\
    --ckpt-4x runs/downsample_all_4x/cl_model_0.8500.ckpt \\
    --output-dir runs/eval_mixed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchmetrics.classification import MulticlassConfusionMatrix


def _ensure_src_on_path() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    src_str = str(src)
    if src.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)


_ensure_src_on_path()

from astrafier.models import AstrafierModule  # noqa: E402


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


def class_indices(labels: torch.Tensor) -> torch.Tensor:
    if labels.ndim == 2:
        return labels.argmax(dim=1).to(torch.int64)
    if labels.ndim == 1:
        return labels.to(torch.int64)
    raise ValueError(f"labels must have shape (N,) or (N, classes), got {tuple(labels.shape)}.")


def normalize_label_map(raw: object) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise TypeError(f"label_map should be a dict, got {type(raw).__name__}.")
    return {str(name): int(index) for name, index in raw.items()}


def class_names_from_map(label_map: dict[str, int]) -> list[str]:
    return [name for name, _ in sorted(label_map.items(), key=lambda item: item[1])]


def load_curves(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    data = load_tensor_file(path)
    missing = [key for key in ("flux", "time", "labels", "mask") if key not in data]
    if missing:
        raise KeyError(f"{path} is missing {missing}.")
    if "label_map" not in data:
        raise KeyError(f"{path} has no label_map.")
    flux = data["flux"].detach().cpu().to(torch.float32)
    time = data["time"].detach().cpu().to(torch.float32)
    labels = data["labels"].detach().cpu()
    mask = data["mask"].detach().cpu().bool()
    if flux.ndim != 2 or time.shape != flux.shape or mask.shape != flux.shape:
        raise ValueError(f"{path} flux/time/mask shapes do not match.")
    if labels.shape[0] != flux.shape[0]:
        raise ValueError(f"{path} has {labels.shape[0]} labels for {flux.shape[0]} curves.")
    return flux, time, labels, mask, normalize_label_map(data["label_map"])


def same_labels(left: torch.Tensor, right: torch.Tensor, left_name: str, right_name: str) -> None:
    if left.shape != right.shape or not torch.equal(left.float(), right.float()):
        raise ValueError(
            f"Labels in {left_name} and {right_name} do not match row by row. "
            "Binning must keep the original row order."
        )


def load_assignment(path: Path, n_curves: int) -> tuple[torch.Tensor, int | None]:
    blob = load_tensor_file(path) if path.suffix == ".safetensors" else None
    if blob is None:
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location="cpu")
    if isinstance(blob, torch.Tensor):
        assignment = blob
        seed = None
    else:
        if "assignment" not in blob:
            raise KeyError(f"{path} has no 'assignment' tensor.")
        assignment = blob["assignment"]
        seed = blob.get("seed")
    assignment = assignment.detach().cpu().to(torch.int64).view(-1)
    if assignment.shape[0] != n_curves:
        raise ValueError(
            f"Assignment has {assignment.shape[0]} rows but the test set has {n_curves}."
        )
    unknown = sorted({int(value) for value in assignment.unique().tolist()} - {1, 2, 4})
    if unknown:
        raise ValueError(f"Assignment contains cadences {unknown}. This script expects 1, 2, and/or 4.")
    return assignment, seed if isinstance(seed, int) else None


def load_model(path: Path, device: torch.device) -> AstrafierModule:
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Point --ckpt-* at the cl_model_....ckpt file, not the run folder."
        )
    model = AstrafierModule.load_from_checkpoint(
        str(path),
        map_location=device,
        strict=False,
        mc_dropout=False,
        mc_samples=1,
    )
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_rows(
    model: AstrafierModule,
    flux: torch.Tensor,
    time: torch.Tensor,
    mask: torch.Tensor,
    rows: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    preds = torch.empty(rows.shape[0], dtype=torch.long)
    for start in range(0, int(rows.shape[0]), batch_size):
        batch_rows = rows[start : start + batch_size]
        logits = model(
            flux.index_select(0, batch_rows).to(device),
            time.index_select(0, batch_rows).to(device),
            mask.index_select(0, batch_rows).to(device),
        )
        preds[start : start + int(batch_rows.shape[0])] = logits.argmax(dim=1).cpu()
    return preds


def save_confusion(
    preds: torch.Tensor,
    target: torch.Tensor,
    class_names: list[str],
    path: Path,
    title: str,
) -> list[str]:
    metric = MulticlassConfusionMatrix(num_classes=len(class_names))
    metric.update(preds, target)
    matrix = metric.compute().cpu().to(torch.int64)
    plotted = metric.plot(labels=class_names)
    if isinstance(plotted, tuple):
        fig, ax = plotted[0], plotted[1]
    else:
        ax = plotted
        fig = ax.figure
    ax.set_title(title)
    fig.set_size_inches(10, 8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    correct = int(matrix.diag().sum())
    total = int(matrix.sum())
    accuracy = correct / total if total else float("nan")
    lines = [f"{title}: accuracy {accuracy:.4f} ({correct}/{total})"]
    lines.append("  per class correct:")
    for index, name in enumerate(class_names):
        support = int(matrix[index].sum())
        hit = int(matrix[index, index])
        lines.append(f"    {name}: {hit}/{support}")
    lines.append("  largest confusions (true -> predicted):")
    pairs: list[tuple[int, str, str]] = []
    for true_index in range(matrix.shape[0]):
        for pred_index in range(matrix.shape[1]):
            count = int(matrix[true_index, pred_index])
            if true_index != pred_index and count > 0:
                pairs.append((count, class_names[true_index], class_names[pred_index]))
    pairs.sort(reverse=True)
    if not pairs:
        lines.append("    (none)")
    else:
        for count, true_name, pred_name in pairs[:5]:
            lines.append(f"    {true_name} -> {pred_name}: {count}")
    return lines


def slice_accuracy(preds: torch.Tensor, target: torch.Tensor, rows: torch.Tensor) -> str:
    if rows.numel() == 0:
        return "n=0"
    chosen_pred = preds.index_select(0, rows)
    chosen_true = target.index_select(0, rows)
    correct = int((chosen_pred == chosen_true).sum())
    total = int(rows.numel())
    return f"{correct / total:.4f} ({correct}/{total})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot mixed-test confusion matrices for both approaches.")
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--test-1x", type=Path, required=True)
    parser.add_argument("--test-2x", type=Path, required=True)
    parser.add_argument("--test-4x", type=Path, required=True)
    parser.add_argument("--ckpt-1x", type=Path, required=True)
    parser.add_argument("--ckpt-2x", type=Path, required=True)
    parser.add_argument("--ckpt-4x", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32, help="Lower this if the session runs out of memory")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer.")

    flux_1x, time_1x, labels_1x, mask_1x, label_map = load_curves(args.test_1x)
    flux_2x, time_2x, labels_2x, mask_2x, _ = load_curves(args.test_2x)
    flux_4x, time_4x, labels_4x, mask_4x, _ = load_curves(args.test_4x)
    same_labels(labels_1x, labels_2x, args.test_1x, args.test_2x)
    same_labels(labels_1x, labels_4x, args.test_1x, args.test_4x)
    n_curves = int(flux_1x.shape[0])
    if flux_2x.shape[0] != n_curves or flux_4x.shape[0] != n_curves:
        raise ValueError("The 1x, 2x, and 4x test files do not have the same number of curves.")

    assignment, seed = load_assignment(args.assignment, n_curves)
    target = class_indices(labels_1x)
    class_names = class_names_from_map(label_map)
    if target.max().item() >= len(class_names):
        raise ValueError("A label index is outside label_map.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scoring on {device} with batch size {args.batch_size}.")

    present = {int(value) for value in assignment.unique().tolist()}
    routed = torch.full((n_curves,), -1, dtype=torch.long)
    curves = {
        1: (flux_1x, time_1x, mask_1x, args.ckpt_1x),
        2: (flux_2x, time_2x, mask_2x, args.ckpt_2x),
        4: (flux_4x, time_4x, mask_4x, args.ckpt_4x),
    }

    # The 4x model is used for every downsample-all star and for the 4x slice of routing.
    model = load_model(args.ckpt_4x, device)
    all_rows = torch.arange(n_curves)
    downsample_preds = predict_rows(model, flux_4x, time_4x, mask_4x, all_rows, args.batch_size, device)
    rows_4x = torch.nonzero(assignment == 4, as_tuple=False).view(-1)
    if rows_4x.numel():
        routed.index_copy_(0, rows_4x, downsample_preds.index_select(0, rows_4x))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for cadence in (1, 2):
        if cadence not in present:
            continue
        flux, time, mask, ckpt = curves[cadence]
        model = load_model(ckpt, device)
        rows = torch.nonzero(assignment == cadence, as_tuple=False).view(-1)
        routed.index_copy_(
            0,
            rows,
            predict_rows(model, flux, time, mask, rows, args.batch_size, device),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if int((routed < 0).sum()):
        missing = sorted({int(value) for value in assignment[routed < 0].unique().tolist()})
        raise RuntimeError(f"No predictions for cadences {missing}. Check that those checkpoints were passed.")
    if rows_4x.numel() and not torch.equal(routed.index_select(0, rows_4x), downsample_preds.index_select(0, rows_4x)):
        raise RuntimeError("The 4x slice should be identical in both approaches, because both use the 4x model.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    downsample_path = args.output_dir / "confusion_downsample_all_mixed.png"
    routed_path = args.output_dir / "confusion_routed_specialists.png"
    lines: list[str] = [
        f"Mixed test curves: {n_curves}",
        "Assignment: " + ", ".join(f"{cadence}x={int((assignment == cadence).sum())}" for cadence in (1, 2, 4)),
    ]
    if seed is not None:
        lines.append(f"Seed: {seed}")
    lines.append(f"Device: {device}")
    lines.append("")
    lines.extend(
        save_confusion(
            downsample_preds,
            target,
            class_names,
            downsample_path,
            "Downsample-all (every star forced to 4x)",
        )
    )
    lines.append("")
    lines.extend(
        save_confusion(
            routed,
            target,
            class_names,
            routed_path,
            "Routed specialists",
        )
    )
    lines.append("")
    lines.append("Accuracy on each cadence slice (routed | downsample-all):")
    for cadence in (1, 2, 4):
        rows = torch.nonzero(assignment == cadence, as_tuple=False).view(-1)
        lines.append(
            f"  {cadence}x: routed {slice_accuracy(routed, target, rows)} | "
            f"downsample-all {slice_accuracy(downsample_preds, target, rows)}"
        )
    lines.append("")
    lines.append(f"Saved {downsample_path}")
    lines.append(f"Saved {routed_path}")

    report = "\n".join(lines) + "\n"
    print(report, end="")
    (args.output_dir / "metrics.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
