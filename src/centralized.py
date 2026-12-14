"""Centralized baseline: all hospitals' data pooled in one place.

This is the *upper bound* for the project. It is what you could achieve if
privacy rules allowed every hospital to ship its X-rays to one server. Federated
learning tries to get close to this number without moving any patient data.

Run:
    python -m src.centralized
    python -m src.centralized --set training.epochs=3 data.image_size=64
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from torch import nn

from src.data import describe_split, get_labels, load_split, make_loader, class_weights
from src.model import build_model, count_parameters
from src.train_utils import evaluate, fit
from src.utils import base_arg_parser, get_device, load_config, resolve_path, save_json, set_seed, timestamp


def run_centralized(cfg: dict[str, Any], show_progress: bool = True, save: bool = True) -> dict[str, Any]:
    """Train on the full pooled training set and evaluate on the official test set.

    Args:
        cfg: Full config dict.
        show_progress: Print per-epoch logs and progress bars.
        save: Write the results JSON to ``results/centralized.json``.

    Returns:
        A results dict with config, per-epoch history, and final test metrics.
    """
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    start = time.time()

    # Official MedMNIST splits: train for fitting, val for picking the best epoch, test for reporting.
    train_ds, val_ds, test_ds = (load_split(cfg, s) for s in ("train", "val", "test"))
    train_labels = get_labels(train_ds)
    if show_progress:
        print(f"Device: {device} | image size: {cfg['data']['image_size']}")
        for name, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            print("  " + describe_split(name, get_labels(ds)))

    train_loader = make_loader(train_ds, cfg, shuffle=True)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    test_loader = make_loader(test_ds, cfg, shuffle=False)

    model = build_model(cfg)
    if show_progress:
        print(f"Model: {cfg['model']['name']} with {count_parameters(model):,} trainable parameters")

    weight = class_weights(train_labels, cfg["model"]["num_classes"]).to(device) if cfg["training"]["class_weighting"] else None
    criterion = nn.CrossEntropyLoss(weight=weight)

    model, history = fit(
        model, train_loader, val_loader, cfg, device,
        epochs=cfg["training"]["epochs"], criterion=criterion,
        label="[centralized]", show_progress=show_progress,
    )

    # Final, one-time evaluation on the held-out test set.
    test_metrics = evaluate(model, test_loader, device, threshold=cfg["evaluation"]["decision_threshold"])
    elapsed = time.time() - start

    results: dict[str, Any] = {
        "mode": "centralized",
        "timestamp": timestamp(),
        "runtime_sec": round(elapsed, 1),
        "num_parameters": count_parameters(model),
        "best_epoch": max((h for h in history if h.get("best")), key=lambda h: h["epoch"], default={"epoch": None})["epoch"],
        "test_metrics": test_metrics,
        "history": history,
        "config": cfg,
    }

    if show_progress:
        print("\nTest-set results (centralized):")
        for k, v in test_metrics.items():
            print(f"  {k:<10} {v:.4f}")
        print(f"Finished in {elapsed:.1f}s")

    if save:
        out = resolve_path(cfg["paths"]["results_dir"]) / "centralized.json"
        save_json(results, out)
        if show_progress:
            print(f"Saved metrics to {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    return results


def main() -> None:
    """CLI entry point."""
    args = base_arg_parser("Centralized (pooled-data) baseline.").parse_args()
    run_centralized(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
