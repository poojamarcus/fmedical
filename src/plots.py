"""Report-quality matplotlib figures (PNG, 300 dpi by default).

Style choices, kept consistent across every figure in the report:
* Normal = blue, pneumonia = orange, the first two slots of a palette checked
  for colour-blind safety. Class colours stay the same in every figure.
* Light, recessive grid and axes so the data stands out.
* Thin white gaps between stacked segments so they read as separate pieces.
Later phases add their plots (accuracy vs rounds, privacy trade-off, ...) here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # file output only; works on servers / Colab with no display
import matplotlib.pyplot as plt
import numpy as np

from src.partition import CLASS_NAMES

# --- shared style ----------------------------------------------------------------
CLASS_COLORS: list[str] = ["#257de0", "#f47230"]   # normal, pneumonia
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"


def apply_style() -> None:
    """Global matplotlib style used by every figure in the project."""
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "legend.frameon": False,
        "figure.dpi": 100,
    })


def save_figure(fig: plt.Figure, path: str | Path, cfg: dict[str, Any]) -> Path:
    """Save a figure at the configured dpi, creating folders as needed, then close it."""
    # Append the extension rather than using Path.with_suffix: a name like
    # "partition_dirichlet_a0.5" would otherwise lose its ".5".
    path = Path(path)
    ext = "." + cfg["plots"]["format"]
    if not path.name.endswith(ext):
        path = path.with_name(path.name + ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=cfg["plots"]["dpi"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _stacked_client_bars(ax: plt.Axes, counts: np.ndarray, annotate: bool = True) -> None:
    """Draw one stacked bar per hospital (normal at the bottom, pneumonia on top)."""
    n_clients = counts.shape[0]
    x = np.arange(n_clients)
    bottom = np.zeros(n_clients)
    for c, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        ax.bar(x, counts[:, c], bottom=bottom, width=0.62, color=color, label=name,
               edgecolor="white", linewidth=1.0)  # white edge = gap between segments
        if annotate:
            for xi, (b, v) in enumerate(zip(bottom, counts[:, c])):
                # Label only segments tall enough to hold the text.
                if v >= 0.06 * counts.sum(axis=1).max():
                    ax.text(xi, b + v / 2, f"{v}", ha="center", va="center", fontsize=7.5, color="white")
        bottom += counts[:, c]
    if annotate:
        for xi, total in enumerate(bottom):
            ax.text(xi, total, f"n={int(total)}", ha="center", va="bottom", fontsize=7.5, color=TEXT_SECONDARY,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})  # keeps the label off gridlines
    ax.set_xticks(x, [f"H{k + 1}" for k in range(n_clients)])
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.08)


def plot_client_distribution(counts: np.ndarray, path: str | Path, cfg: dict[str, Any], title: str) -> Path:
    """Stacked bar chart of each hospital's class counts (one partition).

    Args:
        counts: Array (n_clients, num_classes) from :func:`src.data.partition_counts`.
        path: Output file path (extension set from config).
        cfg: Full config dict.
        title: Figure title.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(max(3.6, 0.9 * counts.shape[0] + 1.5), 3.2))
    _stacked_client_bars(ax, counts)
    ax.set_ylabel("training images")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return save_figure(fig, path, cfg)


def plot_partition_comparison(panels: Sequence[tuple[str, np.ndarray]], path: str | Path, cfg: dict[str, Any]) -> Path:
    """Small multiples: one panel per partition setting, sharing one y-axis.

    Reading left to right shows how lowering alpha concentrates each class into
    fewer hospitals.
    """
    apply_style()
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.3 * n + 0.6, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, counts) in zip(axes, panels):
        _stacked_client_bars(ax, counts, annotate=False)
        ax.set_title(label, loc="left")
    axes[0].set_ylabel("training images")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(CLASS_NAMES), bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Class distribution per hospital under different partitions", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, path, cfg)


# =============================================================================
# Phase 5 — report figures
# =============================================================================
# Colour = method, used identically in every figure. Palette checked for
# colour-blind separation; colours with low contrast on white always carry a
# printed value label, so no number depends on colour alone.
METHOD_COLORS: dict[str, str] = {
    "Local-only": "#f2a600",
    "FedAvg": "#257de0",
    "FedProx": "#00b894",
    "Median": "#ee7fac",
    "Krum": "#6a4ce2",
}
REFERENCE_INK = TEXT_PRIMARY   # centralized / reference lines
CHANCE_INK = "#999999"         # "predict pneumonia for everyone" level


def _bar_labels(ax: plt.Axes, bars: Any, color: str, fmt: str = "{:.3f}", x_shift: float = 0.0) -> None:
    """Print each bar's value inside the bar, near its base.

    Inside the base keeps labels clear of whiskers and reference lines at the top.
    Ink follows the palette rule for labels on fills: white, except dark on yellow.
    """
    ink = "#0b0b0b" if color == METHOD_COLORS["Local-only"] else "white"
    y0 = ax.get_ylim()[0]
    for b in bars:
        h = b.get_height()
        if np.isfinite(h) and h > y0:
            ax.text(b.get_x() + b.get_width() / 2 + x_shift, y0 + 0.012, fmt.format(h), ha="center", va="bottom",
                    fontsize=6.5, color=ink, rotation=90)


def plot_rounds(curves: Sequence[dict[str, Any]], centralized: dict[str, float] | None, path: str | Path,
                cfg: dict[str, Any], metrics: Sequence[str] = ("accuracy", "auc")) -> Path:
    """Figure 1: test metric vs communication round, one panel per metric.

    Args:
        curves: dicts with ``label``, ``method`` (colour key), ``linestyle``, ``rounds``, and one list per metric.
        centralized: centralized test metrics, drawn as a dashed reference line.
    """
    apply_style()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.3), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for c in curves:
            ax.plot(c["rounds"], c[metric], color=METHOD_COLORS[c["method"]], linestyle=c["linestyle"],
                    linewidth=2, label=c["label"])
        if centralized is not None:
            ax.axhline(centralized[metric], color=REFERENCE_INK, linestyle=(0, (4, 3)), linewidth=1.2,
                       label="Centralized (upper bound)")
            ax.text(max(max(c["rounds"]) for c in curves), centralized[metric], "centralized",
                    va="bottom", ha="right", fontsize=7.5, color=TEXT_SECONDARY)
        ax.set_xlabel("communication round")
        ax.set_ylabel(f"test {metric.upper() if metric == 'auc' else metric}")
        ax.set_title(f"Global model: test {metric.upper() if metric == 'auc' else metric}", loc="left")
        lo = min(min(np.nanmin(c[metric][1:]) for c in curves if len(c[metric]) > 1), 0.6)
        ax.set_ylim(lo - 0.02, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    return save_figure(fig, path, cfg)


def plot_method_comparison(groups: Sequence[dict[str, Any]], centralized: dict[str, float] | None,
                           path: str | Path, cfg: dict[str, Any], metrics: Sequence[str] = ("accuracy", "auc")) -> Path:
    """Figure 2: local-only vs federated vs centralized, grouped by partition.

    Args:
        groups: dicts with ``label`` (partition) and ``bars``: list of
            ``{"method", "values": {metric: v}, "range": {metric: (lo, hi)} | None}``.
        centralized: centralized metrics, drawn as a dashed line across each panel.
    """
    apply_style()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    methods = list(dict.fromkeys(b["method"] for g in groups for b in g["bars"]))
    width = 0.8 / len(methods)
    for ax, metric in zip(axes, metrics):
        ax.set_ylim(0.5, 1.02)
        labelled: set[str] = set()  # each method appears in the legend once, wherever it first occurs
        for gi, g in enumerate(groups):
            for b in g["bars"]:
                x = gi + (methods.index(b["method"]) - (len(methods) - 1) / 2) * width
                color = METHOD_COLORS[b["method"]]
                bar = ax.bar(x, b["values"][metric], width=width * 0.92, color=color, edgecolor="white",
                             linewidth=1.0, label=None if b["method"] in labelled else b["method"])
                labelled.add(b["method"])
                if b.get("range"):
                    lo, hi = b["range"][metric]
                    lo = max(lo, ax.get_ylim()[0])  # worst hospital may fall below the axis
                    ax.vlines(x, lo, hi, color=TEXT_PRIMARY, linewidth=1)
                    ax.hlines([lo, hi], x - width * 0.15, x + width * 0.15, color=TEXT_PRIMARY, linewidth=1)
                # shift the label left of the whisker when there is one
                _bar_labels(ax, bar, color, x_shift=-width * 0.22 if b.get("range") else 0.0)
        if centralized is not None:
            ax.axhline(centralized[metric], color=REFERENCE_INK, linestyle=(0, (4, 3)), linewidth=1.2,
                       label="Centralized")
        ax.set_xticks(range(len(groups)), [g["label"] for g in groups])
        ax.grid(axis="x", visible=False)
        name = metric.upper() if metric == "auc" else metric
        ax.set_ylabel(f"test {name}")
        ax.set_title(f"Test {name}", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.text(0.01, -0.13, "Local-only bar = mean over hospitals; whisker = worst to best hospital (cut at the axis). "
             "Federated = final round.", fontsize=7, color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, path, cfg)


def plot_privacy_tradeoff(points: Sequence[dict[str, Any]], reference: dict[str, float] | None, path: str | Path,
                          cfg: dict[str, Any], chance: float | None = None) -> Path:
    """Figure 3: test accuracy and AUC vs DP noise level (labelled with the resulting epsilon).

    Args:
        points: dicts with ``sigma``, ``epsilon``, ``accuracy``, ``auc`` (sorted by sigma).
        reference: metrics of the same setup without DP (dashed reference line).
        chance: accuracy of always predicting the majority class (dotted line).
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = np.arange(len(points))
    styles = {"accuracy": ("-", "o"), "auc": ("--", "s")}
    for metric, (ls, marker) in styles.items():
        y = [p[metric] for p in points]
        ax.plot(x, y, color=METHOD_COLORS["FedAvg"], linestyle=ls, marker=marker, markersize=6, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.5, label=f"DP: test {metric.upper() if metric == 'auc' else metric}")
    if reference is not None:
        ax.axhline(reference["accuracy"], color=REFERENCE_INK, linestyle=(0, (4, 3)), linewidth=1.2,
                   label="No DP: test accuracy")
    if chance is not None:
        ax.axhline(chance, color=CHANCE_INK, linestyle=":", linewidth=1.2, label="Always predict pneumonia")
    def eps_text(e: float) -> str:
        return "∞" if not np.isfinite(e) else (f"{e:.0f}" if e >= 100 else f"{e:.1f}")

    labels = [f"σ={p['sigma']:g}\nε={eps_text(p['epsilon'])}" for p in points]
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("noise multiplier σ  (ε = privacy loss, smaller is more private; δ = 1e-5)")
    ax.set_ylabel("test score")
    ax.set_ylim(0.4, 1.0)
    ax.set_xlim(-0.3, len(points) - 0.7)
    ax.set_title("Privacy vs accuracy (FedAvg, non-IID, differential privacy)", loc="left")
    ax.legend(loc="lower left", fontsize=7.5)
    return save_figure(fig, path, cfg)


def plot_attack_defense(scenarios: Sequence[str], results: dict[str, dict[str, dict[str, float]]], path: str | Path,
                        cfg: dict[str, Any], chance: float | None = None, metric: str = "accuracy") -> Path:
    """Figure 4: grouped bars, x = attack scenario, bars = aggregation method.

    Args:
        scenarios: x-axis groups in order (e.g. "No attack", "Label flip", "Scaled update").
        results: ``results[method][scenario] = test metrics``.
        chance: accuracy of always predicting the majority class (dotted line).
    """
    apply_style()
    methods = [m for m in METHOD_COLORS if m in results]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.set_ylim(0.4, 1.02)
    width = 0.8 / len(methods)
    for mi, method in enumerate(methods):
        xs, ys = [], []
        for si, sc in enumerate(scenarios):
            if sc in results[method]:
                xs.append(si + (mi - (len(methods) - 1) / 2) * width)
                ys.append(results[method][sc][metric])
        bars = ax.bar(xs, ys, width=width * 0.92, color=METHOD_COLORS[method], edgecolor="white", linewidth=1.0,
                      label=method)
        _bar_labels(ax, bars, METHOD_COLORS[method])
    if chance is not None:
        ax.axhline(chance, color=CHANCE_INK, linestyle=":", linewidth=1.2, label="Always predict pneumonia")
    ax.set_xticks(range(len(scenarios)), scenarios)
    ax.grid(axis="x", visible=False)
    name = metric.upper() if metric == "auc" else metric
    ax.set_ylabel(f"test {name}")
    ax.set_title(f"One malicious hospital (of 5): test {name} by aggregation rule", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return save_figure(fig, path, cfg)


def plot_distribution_heatmap(rows: Sequence[tuple[str, np.ndarray]], path: str | Path, cfg: dict[str, Any],
                              global_rate: float) -> Path:
    """Figure 5: % pneumonia per hospital (columns) for each partition setting (rows).

    Diverging colours centred on the dataset-wide pneumonia rate: grey = same mix
    as the whole dataset, blue = more normal X-rays, orange = more pneumonia.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    apply_style()
    n_clients = rows[0][1].shape[0]
    frac = np.stack([c[:, 1] / np.maximum(c.sum(axis=1), 1) for _, c in rows])
    cmap = LinearSegmentedColormap.from_list("normal_pneumonia", [CLASS_COLORS[0], "#efefef", CLASS_COLORS[1]])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=global_rate, vmax=1.0)
    fig, ax = plt.subplots(figsize=(1.1 * n_clients + 2.2, 0.55 * len(rows) + 1.2))
    im = ax.imshow(frac, cmap=cmap, norm=norm, aspect="auto")
    for i, (_, counts) in enumerate(rows):
        for j in range(n_clients):
            v = frac[i, j]
            ink = "white" if abs(v - global_rate) > 0.35 else TEXT_PRIMARY
            ax.text(j, i, f"{v:.0%}\n(n={counts[j].sum()})", ha="center", va="center", fontsize=7, color=ink)
    ax.set_xticks(range(n_clients), [f"H{k + 1}" for k in range(n_clients)])
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n_clients, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("% pneumonia in hospital's training data", color=TEXT_SECONDARY)
    cbar.outline.set_visible(False)
    cbar.ax.axhline(global_rate, color=TEXT_PRIMARY, linewidth=1)
    ax.set_title(f"Hospital data under each partition (dataset-wide: {global_rate:.0%} pneumonia)", loc="left")
    return save_figure(fig, path, cfg)
