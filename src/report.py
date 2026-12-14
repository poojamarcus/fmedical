"""Build the report figures and the summary table from saved results (no training).

    python -m src.report            # from results/
    python -m src.report --quick    # from results/quick/ (after run_all.py --quick)

Outputs (in the results folder):
    plots/fig1_accuracy_vs_rounds.png     plots/fig4_attack_vs_defense.png
    plots/fig2_method_comparison.png      plots/fig5_client_distribution_heatmap.png
    plots/fig3_privacy_vs_accuracy.png
    summary.csv, summary.md

Missing experiments are skipped (with a note), so the report also works after a
partial run. A result only counts if it was produced with the current config.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import CLASS_NAMES, get_labels, load_split, partition_counts, partition_data
from src.experiment_plan import (ATTACKS, DP_SIGMAS, ROBUST, Experiment, experiment_plan, load_result,
                                 result_path)
from src.plots import (plot_attack_defense, plot_distribution_heatmap, plot_method_comparison,
                       plot_privacy_tradeoff, plot_rounds)
from src.utils import DEFAULT_CONFIG, PROJECT_ROOT, apply_overrides, load_config, resolve_path

DOCS_DIR = PROJECT_ROOT / "docs"  # tracked copy of the final figures + table (results/ is git-ignored)

METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "auc")


def collect(config_path: str | Path, quick: bool) -> tuple[dict[str, tuple[Experiment, dict[str, Any]]], dict[str, Any]]:
    """Load every planned experiment's results that exist for the current config.

    Returns:
        ``(found, base_cfg)``: ``found[key] = (experiment, results)``; ``base_cfg``
        is the config with the quick overrides (if any) applied.
    """
    found: dict[str, tuple[Experiment, dict[str, Any]]] = {}
    for exp in experiment_plan(quick):
        cfg = load_config(config_path, exp.overrides)
        res = load_result(result_path(exp, cfg), cfg)
        if res is None:
            print(f"  (missing or out of date: {exp.label})")
        else:
            found[exp.key] = (exp, res)
    base = load_config(config_path, experiment_plan(quick)[0].overrides)
    return found, base


def test_metrics(res: dict[str, Any]) -> dict[str, float]:
    """The headline test metrics of any result. Federated runs report the FINAL round
    (no test-set or validation-based round picking; see README for why)."""
    if res["mode"] == "federated":
        return res["final_round_test_metrics"]
    if res["mode"] == "local_only":
        return res["summary"]["mean"]
    return res["test_metrics"]


def _nan(v: Any) -> float:
    """JSON stores NaN as null; turn it back into NaN for maths and plotting."""
    return float("nan") if v is None else float(v)


# ----------------------------------------------------------------------------- table
def summary_table(found: dict[str, tuple[Experiment, dict[str, Any]]]) -> pd.DataFrame:
    """One row per experiment with the headline metrics, privacy budget and communication cost."""
    rows = []
    for key, (exp, res) in found.items():
        t = test_metrics(res)
        cfg = res["config"]
        row: dict[str, Any] = {
            "experiment": exp.label,
            "group": exp.group,
            "hospitals": cfg["partition"]["num_clients"] if exp.kind != "centralized" else None,
            **{m: _nan(t[m]) for m in METRICS},
            "epsilon": (_nan(res["privacy"]["epsilon"]) if res.get("privacy") else None),
            "rounds": cfg["federated"]["num_rounds"] if exp.kind == "federated" else None,
            "communication_MB": round(res["total_bytes"] / 1e6, 1) if exp.kind == "federated" else None,
            "runtime_s": res.get("runtime_sec"),
            "notes": "",
        }
        if exp.kind == "local_only":
            s = res["summary"]
            row["notes"] = (f"mean of {len(res['clients'])} hospitals; accuracy std {s['std']['accuracy']:.3f}, "
                            f"worst hospital {s['worst']['accuracy']:.3f}")
        if row["epsilon"] is not None and np.isnan(row["epsilon"]):
            row["notes"] = "clipping only, no noise (ε = ∞)"
        rows.append(row)
    return pd.DataFrame(rows)


def write_tables(df: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """Save the summary as CSV (full precision) and Markdown (rounded, report-ready)."""
    csv_path, md_path = out_dir / "summary.csv", out_dir / "summary.md"
    df.to_csv(csv_path, index=False)
    md = df.copy()
    for col in METRICS:
        md[col] = md[col].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    md["epsilon"] = md["epsilon"].map(lambda v: "–" if v is None or pd.isna(v) else ("∞" if v == float("inf") else (f"{v:.0f}" if v >= 100 else f"{v:.3g}")))
    for col in ("hospitals", "rounds", "communication_MB", "runtime_s"):
        md[col] = md[col].map(lambda v: "–" if v is None or pd.isna(v) else f"{v:g}")
    lines = ["# Summary of results", "",
             "Test-set metrics on the official PneumoniaMNIST test split (624 images, 62.5% pneumonia).",
             "Federated rows: final round. Local-only rows: mean over hospitals.", "",
             md.drop(columns=["group"]).to_markdown(index=False)]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


# --------------------------------------------------------------------------- figures
def _curve(res: dict[str, Any], label: str, method: str, linestyle: str) -> dict[str, Any]:
    hist = res["history"]
    return {"label": label, "method": method, "linestyle": linestyle, "rounds": [h["round"] for h in hist],
            **{m: [_nan(h["test"][m]) for h in hist] for m in ("accuracy", "auc")}}


def build_figures(found: dict[str, tuple[Experiment, dict[str, Any]]], cfg: dict[str, Any], plots_dir: Path) -> list[Path]:
    """Create all five report figures from whatever results are available."""
    out: list[Path] = []
    get = lambda key: found[key][1] if key in found else None  # noqa: E731
    mu = cfg["report"]["fedprox_mu"]
    central = test_metrics(get("central")) if get("central") else None
    test_labels = get_labels(load_split(cfg, "test"))
    chance = float(np.mean(test_labels == 1))  # accuracy of "always predict pneumonia"

    # 1) accuracy vs rounds
    curves = [_curve(get(k), lbl, m, ls) for k, lbl, m, ls in (
        ("fedavg_iid", "FedAvg, IID", "FedAvg", "-"),
        ("fedavg_noniid", "FedAvg, non-IID", "FedAvg", "--"),
        (f"fedprox_noniid_{mu:g}", f"FedProx (μ={mu:g}), non-IID", "FedProx", "--"),
    ) if get(k)]
    if curves:
        out.append(plot_rounds(curves, central, plots_dir / "fig1_accuracy_vs_rounds", cfg))

    # 2) local-only vs federated vs centralized
    groups = []
    for label, local_key, fed in (("IID", "local_iid", [("FedAvg", "fedavg_iid")]),
                                  ("non-IID (α=0.5)", "local_noniid",
                                   [("FedAvg", "fedavg_noniid"), ("FedProx", f"fedprox_noniid_{mu:g}")])):
        bars = []
        if get(local_key):
            s = get(local_key)["summary"]
            bars.append({"method": "Local-only", "values": {m: _nan(s["mean"][m]) for m in ("accuracy", "auc")},
                         "range": {m: (_nan(s["worst"][m]), _nan(s["best"][m])) for m in ("accuracy", "auc")}})
        bars += [{"method": meth, "values": test_metrics(get(k))} for meth, k in fed if get(k)]
        if bars:
            groups.append({"label": label, "bars": bars})
    if groups:
        out.append(plot_method_comparison(groups, central, plots_dir / "fig2_method_comparison", cfg))

    # 3) privacy vs accuracy
    points = []
    for s in DP_SIGMAS:
        r = get(f"dp_{s:g}")
        if r:
            t = test_metrics(r)
            points.append({"sigma": s, "epsilon": _nan(r["privacy"]["epsilon"]) if r["privacy"]["epsilon"] is not None
                           else float("inf"), "accuracy": _nan(t["accuracy"]), "auc": _nan(t["auc"])})
    if points:
        ref = test_metrics(get("fedavg_noniid")) if get("fedavg_noniid") else None
        out.append(plot_privacy_tradeoff(points, ref, plots_dir / "fig3_privacy_vs_accuracy", cfg, chance=chance))

    # 4) attack vs defence
    table: dict[str, dict[str, dict[str, float]]] = {}
    for st, method in ROBUST.items():
        for atk, scenario in ATTACKS.items():
            r = get(f"attack_{st}_{atk}")
            if r:
                table.setdefault(method, {})[scenario] = test_metrics(r)
    if table:
        scenarios = [sc for sc in ATTACKS.values() if any(sc in v for v in table.values())]
        out.append(plot_attack_defense(scenarios, table, plots_dir / "fig4_attack_vs_defense", cfg, chance=chance))

    # 5) client distribution heatmap (computed directly from the partitioning code)
    train_labels = get_labels(load_split(cfg, "train"))
    k = len(CLASS_NAMES)
    rows = [("IID", partition_counts(train_labels, partition_data(train_labels, cfg, mode="iid"), k))]
    for a in cfg["partition"]["report_alphas"]:
        rows.append((f"Dirichlet α={a:g}",
                     partition_counts(train_labels, partition_data(train_labels, cfg, mode="dirichlet", alpha=a), k)))
    out.append(plot_distribution_heatmap(rows, plots_dir / "fig5_client_distribution_heatmap", cfg,
                                         global_rate=float(np.mean(train_labels == 1))))
    return out


def build_report(config_path: str | Path = DEFAULT_CONFIG, quick: bool = False) -> dict[str, Any]:
    """Collect results, write tables and figures. Returns paths and the summary DataFrame."""
    print("Collecting results...")
    found, cfg = collect(config_path, quick)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    df = summary_table(found)
    paths = list(write_tables(df, results_dir)) if len(df) else []
    figures = build_figures(found, apply_overrides(cfg, []), results_dir / "plots")
    print(f"\nFound {len(found)} of {len(experiment_plan(quick))} experiments.")
    if len(df):
        cols = ["experiment", "accuracy", "recall", "auc", "epsilon", "communication_MB"]
        print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not quick and figures:
        runs = sorted(p for p in results_dir.glob("*.json")
                      if p.name.startswith(("federated_", "local_only_", "centralized")))
        paths += publish_to_docs(figures, paths, runs)
    print("\nWrote:")
    for p in paths + figures:
        print(f"  {p}")
    return {"tables": paths, "figures": figures, "summary": df}


def publish_to_docs(figures: list[Path], tables: list[Path], runs: list[Path],
                    docs_dir: Path = DOCS_DIR) -> list[Path]:
    """Copy figures, summary tables and per-run result files to ``docs/``.

    ``docs/`` is tracked by git (``results/`` is not), so the README can show the
    figures and a hosted dashboard can browse the saved results. Only the full
    study is published; ``--quick`` smoke-test results never are.
    """
    targets = {"figures": figures, "": tables, "runs": runs}
    copied = []
    for sub, files in targets.items():
        (docs_dir / sub).mkdir(parents=True, exist_ok=True)
        for src in files:
            copied.append(Path(shutil.copy2(src, docs_dir / sub / Path(src).name)))
    return copied


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Build report figures and tables from saved results.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--quick", action="store_true", help="Use results/quick (from run_all.py --quick).")
    args = parser.parse_args()
    build_report(args.config, args.quick)


if __name__ == "__main__":
    main()
