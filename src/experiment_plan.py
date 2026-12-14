"""The list of experiments behind the report, shared by ``experiments/run_all.py`` and ``src/report.py``.

Each experiment has a stable ``key`` so the report can find, e.g., "FedAvg on
non-IID data" without guessing from file names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.naming import run_name
from src.partition import partition_tag
from src.utils import resolve_path

NON_IID = ["partition.mode=dirichlet", "partition.alpha=0.5"]
VERY_NON_IID = ["partition.mode=dirichlet", "partition.alpha=0.1"]
IID = ["partition.mode=iid"]
# Attack study: IID data (so only the attacker differs from the others) and 5
# hospitals, because Krum's guarantee needs n >= 2f + 3 = 5 for one attacker.
ATTACK_BASE = IID + ["partition.num_clients=5"]

DP_SIGMAS: tuple[float, ...] = (0.0, 0.1, 0.3, 1.0, 3.0)
FEDPROX_MUS: tuple[float, ...] = (0.01, 0.1, 1.0)
ATTACKS: dict[str, str] = {"none": "No attack", "label_flip": "Label flip", "scale": "Scaled update"}
ROBUST: dict[str, str] = {"fedavg": "FedAvg", "median": "Median", "krum": "Krum"}

# --quick: a few representative runs with tiny settings, written to results/quick/.
QUICK_KEYS: tuple[str, ...] = ("central", "local_noniid", "fedavg_noniid", "fedprox_noniid_0.1", "dp_1",
                               "attack_fedavg_scale", "attack_krum_scale")
QUICK_OVERRIDES: list[str] = ["federated.num_rounds=2", "federated.local_epochs=1", "training.epochs=1",
                              "local_only.epochs=1", "paths.results_dir=results/quick"]


@dataclass
class Experiment:
    """One run: what to run (``kind``) and which config overrides to apply."""

    key: str
    group: str
    kind: str                      # centralized | local_only | federated
    overrides: list[str] = field(default_factory=list)
    label: str = ""


def experiment_plan(quick: bool = False) -> list[Experiment]:
    """All experiments in run order. ``quick=True`` gives the smoke-test subset with tiny settings."""
    plan = [
        Experiment("central", "baselines", "centralized", [], "Centralized"),
        Experiment("local_iid", "baselines", "local_only", IID, "Local-only (IID)"),
        Experiment("local_noniid", "baselines", "local_only", NON_IID, "Local-only (non-IID α=0.5)"),
        Experiment("fedavg_iid", "fedavg", "federated", IID, "FedAvg (IID)"),
        Experiment("fedavg_noniid", "fedavg", "federated", NON_IID, "FedAvg (non-IID α=0.5)"),
        *[Experiment(f"fedprox_noniid_{mu:g}", "fedprox", "federated",
                     NON_IID + ["federated.strategy=fedprox", f"fedprox.proximal_mu={mu}"],
                     f"FedProx μ={mu:g} (non-IID α=0.5)") for mu in FEDPROX_MUS],
        Experiment("fedavg_very_noniid", "fedprox", "federated", VERY_NON_IID, "FedAvg (non-IID α=0.1)"),
        Experiment("fedprox_very_noniid_0.1", "fedprox", "federated",
                   VERY_NON_IID + ["federated.strategy=fedprox", "fedprox.proximal_mu=0.1"],
                   "FedProx μ=0.1 (non-IID α=0.1)"),
        *[Experiment(f"dp_{s:g}", "dp", "federated", NON_IID + ["privacy.enabled=true", f"privacy.noise_multiplier={s}"],
                     f"FedAvg + DP σ={s:g} (non-IID α=0.5)") for s in DP_SIGMAS],
        *[Experiment(f"attack_{st}_{atk}", "attack", "federated",
                     ATTACK_BASE + [f"federated.strategy={st}"]
                     + ([] if atk == "none" else ["attack.enabled=true", f"attack.type={atk}"]),
                     f"{ROBUST[st]}, {ATTACKS[atk].lower()} (IID, 5 hospitals)")
          for atk in ATTACKS for st in ROBUST],
    ]
    if quick:
        plan = [Experiment(e.key, e.group, e.kind, e.overrides + QUICK_OVERRIDES, e.label + " [quick]")
                for e in plan if e.key in QUICK_KEYS]
    return plan


def result_path(exp: Experiment, cfg: dict[str, Any]) -> Path:
    """Where an experiment's results JSON lives (``cfg`` must include the experiment's overrides)."""
    results = resolve_path(cfg["paths"]["results_dir"])
    if exp.kind == "centralized":
        return results / "centralized.json"
    if exp.kind == "local_only":
        return results / f"local_only_{partition_tag(cfg)}.json"
    return results / f"federated_{run_name(cfg)}.json"


def load_result(path: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Load a results JSON; return None if missing, unreadable, or (when ``cfg`` is given) made with a different config."""
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if cfg is not None and _training_part(res.get("config", {})) != _training_part(json.loads(json.dumps(cfg))):
        return None
    return res


# Config sections that only affect figures, not training: changing them must not
# force experiments to be recomputed.
# Sections that never change training results (ignored when deciding whether to re-run).
PRESENTATION_SECTIONS: frozenset[str] = frozenset({"report", "plots", "runtime"})


def _training_part(cfg: dict[str, Any]) -> dict[str, Any]:
    """The part of a config that influences training results."""
    return {k: v for k, v in cfg.items() if k not in PRESENTATION_SECTIONS}
