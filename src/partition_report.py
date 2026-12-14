"""Print and plot how the training data is split across hospitals.

Produces the "client data distribution" figures for the report:
* results/plots/partition_<tag>.png – the configured partition
* results/plots/partition_comparison.png – IID vs several Dirichlet alphas side by side

Run:
    python -m src.partition_report
    python -m src.partition_report --set partition.num_clients=5 partition.alpha=0.1
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data import format_partition_table, get_labels, load_split, partition_counts, partition_data, partition_tag
from src.plots import plot_client_distribution, plot_partition_comparison
from src.utils import base_arg_parser, load_config, resolve_path, save_json


def partition_report(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute, print, plot and save the partition statistics.

    Returns:
        Dict with the configured partition's counts and the comparison counts.
    """
    labels = get_labels(load_split(cfg, "train"))
    k = cfg["model"]["num_classes"]
    plots_dir = resolve_path(cfg["paths"]["results_dir"]) / "plots"
    tag = partition_tag(cfg)

    # 1) The partition actually used by the experiments.
    counts = partition_counts(labels, partition_data(labels, cfg), k)
    pcfg = cfg["partition"]
    nice = "IID" if pcfg["mode"] == "iid" else f"Non-IID (Dirichlet α={pcfg['alpha']:g})"
    print(format_partition_table(counts, title=f"\nConfigured partition: {nice}"))
    out1 = plot_client_distribution(counts, plots_dir / f"partition_{tag}", cfg, title=f"Hospital data: {nice}")

    # 2) Comparison across settings (same seed, same number of hospitals).
    panels: list[tuple[str, np.ndarray]] = [("IID", partition_counts(labels, partition_data(labels, cfg, mode="iid"), k))]
    for a in pcfg["report_alphas"]:
        panels.append((f"α = {a:g}", partition_counts(labels, partition_data(labels, cfg, mode="dirichlet", alpha=a), k)))
    for label, c in panels:
        print(format_partition_table(c, title=f"\n{label}"))
    out2 = plot_partition_comparison(panels, plots_dir / "partition_comparison", cfg)

    result = {
        "tag": tag,
        "counts": counts.tolist(),
        "comparison": {label: c.tolist() for label, c in panels},
        "class_names": ["normal", "pneumonia"],
    }
    save_json(result, resolve_path(cfg["paths"]["results_dir"]) / f"partition_{tag}.json")
    print(f"\nSaved figures:\n  {out1}\n  {out2}")
    return result


def main() -> None:
    """CLI entry point."""
    args = base_arg_parser("Show how the training data is split across hospitals.").parse_args()
    partition_report(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
