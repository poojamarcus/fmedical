"""Shared helpers: configuration loading, seeding, device selection, JSON I/O.

Keeping these in one place means every experiment (centralized, local-only,
federated) is configured and seeded in exactly the same way, which is what
makes the comparisons fair and the results reproducible.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

if TYPE_CHECKING:  # torch is imported lazily so config tools stay lightweight
    import torch

# Project root = parent of src/. All relative paths in the config resolve from here,
# so scripts work no matter which directory you launch them from.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG: Path = PROJECT_ROOT / "config" / "default.yaml"


# --------------------------------------------------------------------------- config
def _parse_override_value(raw: str) -> Any:
    """Turn a CLI string such as '64', '0.01', 'true' into the matching Python type.

    YAML parsing gives us int/float/bool/null/list handling for free.
    """
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted-key overrides like ``training.lr=0.01`` to a config dict.

    Args:
        cfg: Config dictionary (not modified; a copy is returned).
        overrides: List of ``key.subkey=value`` strings.

    Returns:
        A new config dict with the overrides applied.
    """
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        dotted_key, raw_value = item.split("=", 1)
        node = cfg
        *parents, leaf = dotted_key.split(".")
        for key in parents:
            if key not in node or not isinstance(node[key], dict):
                raise KeyError(f"Unknown config section '{key}' in override {item!r}")
            node = node[key]
        if leaf not in node:
            raise KeyError(f"Unknown config key '{dotted_key}' in override {item!r}")
        node[leaf] = _parse_override_value(raw_value)
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load the YAML config and apply optional CLI overrides.

    Args:
        path: Path to a YAML file. Defaults to ``config/default.yaml``.
        overrides: Optional ``key=value`` override strings.

    Returns:
        The configuration as a nested dictionary.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return apply_overrides(cfg, overrides)


# Where relative config paths (data/, results/) resolve. Normally the folder this
# file lives in. Flower runs the apps from a *copy* of the project (a FAB bundle
# under ~/.flwr), so the FL apps call set_project_root() with the real folder,
# making results and the dataset cache land in your project, not in the copy.
_ROOT_FOR_PATHS: Path = PROJECT_ROOT


def set_project_root(path: str | Path) -> None:
    """Point relative config paths at ``path`` (used by the Flower apps)."""
    global _ROOT_FOR_PATHS
    _ROOT_FOR_PATHS = Path(path).resolve()


def resolve_path(relative: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    p = Path(relative)
    return p if p.is_absolute() else _ROOT_FOR_PATHS / p


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the ``--config`` and ``--set`` options every script shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML config.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values, e.g. --set training.epochs=5 data.image_size=64",
    )
    return parser


# --------------------------------------------------------------------- reproducibility
def set_seed(seed: int) -> None:
    """Seed every random number generator we use so runs are repeatable.

    Same seed + same config + same hardware -> same numbers. (GPU kernels can
    still differ slightly between GPU models; on CPU results are exact.)
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Ask cuDNN for deterministic algorithms (slightly slower, but repeatable).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    """A dedicated torch RNG, e.g. for DataLoader shuffling, independent of global state."""
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_device(name: str = "auto") -> torch.device:
    """Pick the compute device. ``auto`` uses a GPU when one is available."""
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ------------------------------------------------------------------------------ I/O
def _nan_to_none(obj: Any) -> Any:
    """Recursively replace NaN/inf floats with None, since standard JSON has no NaN."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    return obj


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write a dict to standard JSON (NaN -> null), creating parent folders. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_nan_to_none(data), f, indent=2, allow_nan=False)
    return path


def timestamp() -> str:
    """Current time as an ISO-8601 string (for result metadata)."""
    return datetime.now().isoformat(timespec="seconds")
