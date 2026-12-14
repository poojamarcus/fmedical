"""Local-only baseline: every hospital trains its own model on its own data, alone.

This is the *lower bound*: it shows what each hospital can do without
collaborating. All hospital models are tested on the SAME global test set, so
we can see how well a model trained on one hospital's (possibly skewed) data
generalises to the wider patient population.

Run:
    python -m src.local_only                                   # config default (non-IID, alpha 0.5)
    python -m src.local_only --set partition.mode=iid
    python -m src.local_only --set partition.alpha=0.1 partition.num_clients=5
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from torch import nn

from src.data import (build_client_datasets, class_weights, format_partition_table, make_loader,
                      partition_counts, partition_tag)
from src.model import build_model
from src.train_utils import evaluate, fit
from src.utils import base_arg_parser, get_device, load_config, resolve_path, save_json, set_seed, timestamp

METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "auc")


def run_local_only(cfg: dict[str, Any], show_progress: bool = True, save: bool = True) -> dict[str, Any]:
    """Train one independent model per hospital and test each on the global test set.

    Args:
        cfg: Full config dict.
        show_progress: Print logs and progress bars.
        save: Write ``results/local_only_<partition>.json``.

    Returns:
        Results dict with per-hospital metrics, the mean/std across hospitals, and
        the size-weighted mean (each hospital weighted by its number of training images).
    """
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    start = time.time()
    num_classes = cfg["model"]["num_classes"]
    threshold = cfg["evaluation"]["decision_threshold"]

    data = build_client_datasets(cfg)
    train_counts = partition_counts(data["train_labels"], data["train_parts"], num_classes)
    val_counts = partition_counts(data["val_labels"], data["val_parts"], num_classes)
    if show_progress:
        print(format_partition_table(train_counts, title=f"Partition: {partition_tag(cfg)} (training images)"))
    test_loader = make_loader(data["test"], cfg, shuffle=False)

    clients: list[dict[str, Any]] = []
    for k, (train_ds, val_ds) in enumerate(zip(data["train"], data["val"])):
        # Each hospital starts from its own seeded initialisation, as an isolated site would.
        set_seed(cfg["seed"] + k)
        model = build_model(cfg)
        local_labels = data["train_labels"][data["train_parts"][k]]
        weight = class_weights(local_labels, num_classes).to(device) if cfg["training"]["class_weighting"] else None
        train_loader = make_loader(train_ds, cfg, shuffle=True, seed_offset=k)
        val_loader = make_loader(val_ds, cfg, shuffle=False) if len(val_ds) > 0 else None

        if show_progress:
            print(f"\n=== Hospital H{k + 1}: {len(train_ds)} train / {len(val_ds)} val images ===")
        model, history = fit(model, train_loader, val_loader, cfg, device, epochs=cfg["local_only"]["epochs"],
                             criterion=nn.CrossEntropyLoss(weight=weight), label=f"[H{k + 1}]",
                             show_progress=show_progress)
        test_metrics = evaluate(model, test_loader, device, threshold=threshold)
        if show_progress:
            print(f"[H{k + 1}] global test: " + " | ".join(f"{m} {test_metrics[m]:.4f}" for m in METRICS))
        clients.append({
            "client": f"H{k + 1}",
            "num_train": len(train_ds),
            "num_val": len(val_ds),
            "train_class_counts": train_counts[k].tolist(),
            "val_class_counts": val_counts[k].tolist(),
            "test_metrics": test_metrics,
            "history": history,
        })

    sizes = np.array([c["num_train"] for c in clients], dtype=float)
    table = {m: np.array([c["test_metrics"][m] for c in clients]) for m in METRICS}
    summary = {
        "mean": {m: float(np.nanmean(v)) for m, v in table.items()},
        "std": {m: float(np.nanstd(v)) for m, v in table.items()},
        "weighted_mean": {m: float(np.nansum(v * sizes) / sizes[~np.isnan(v)].sum()) for m, v in table.items()},
        "best": {m: float(np.nanmax(v)) for m, v in table.items()},
        "worst": {m: float(np.nanmin(v)) for m, v in table.items()},
    }
    elapsed = time.time() - start

    results = {
        "mode": "local_only",
        "partition": partition_tag(cfg),
        "timestamp": timestamp(),
        "runtime_sec": round(elapsed, 1),
        "clients": clients,
        "summary": summary,
        "config": cfg,
    }

    if show_progress:
        print("\nLocal-only results on the global test set")
        print(f"{'hospital':<9}{'n_train':>8}" + "".join(f"{m:>11}" for m in METRICS))
        for c in clients:
            print(f"{c['client']:<9}{c['num_train']:>8}" + "".join(f"{c['test_metrics'][m]:>11.4f}" for m in METRICS))
        for name in ("mean", "std", "weighted_mean"):
            print(f"{name:<17}" + "".join(f"{summary[name][m]:>11.4f}" for m in METRICS))
        print(f"Finished in {elapsed:.1f}s")

    if save:
        out = resolve_path(cfg["paths"]["results_dir"]) / f"local_only_{partition_tag(cfg)}.json"
        save_json(results, out)
        if show_progress:
            print(f"Saved metrics to {out}")
    return results


def main() -> None:
    """CLI entry point."""
    args = base_arg_parser("Local-only baseline: each hospital trains alone.").parse_args()
    run_local_only(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
