"""Helpers shared by the Flower ClientApp and ServerApp.

Contains:
* turning Flower's run config back into our YAML config dict,
* converting between a PyTorch model and Flower's ``ArrayRecord``,
* the PRIVACY GUARD that checks every message a hospital sends to the server,
* message-size accounting for the communication-cost measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from flwr.app import ArrayRecord, Context, MetricRecord, RecordDict
from torch import nn

from src.data import partition_tag
from src.utils import PROJECT_ROOT, load_config, set_project_root

# Keys used inside Flower messages. One place, so client and server always agree.
ARRAYS_KEY = "arrays"        # model weights
METRICS_KEY = "metrics"      # scalar metrics
CONFIG_KEY = "config"        # server -> client instructions
NUM_EXAMPLES_KEY = "num-examples"   # FedAvg weights each client by this
CLIENT_ID_KEY = "client-id"         # which hospital replied (for per-client logs)

# The ONLY scalar values a hospital is allowed to report back. These are
# aggregate numbers (a count, a mean loss, a score); none of them can be
# turned back into an individual patient's X-ray or label.
ALLOWED_METRIC_KEYS: frozenset[str] = frozenset({
    NUM_EXAMPLES_KEY, CLIENT_ID_KEY,
    "train_loss", "update_norm",
    "accuracy", "precision", "recall", "f1", "auc", "loss",
})


def cfg_from_context(context: Context) -> dict[str, Any]:
    """Rebuild the experiment config inside a Flower app from ``context.run_config``.

    ``run_federated.py`` passes the YAML path and the ``--set`` overrides through
    Flower's run config, so the client and server use exactly the same settings.
    It also points relative paths (data/, results/) at the real project folder.
    """
    rc = context.run_config
    root = str(rc.get("project-root", "")) or str(PROJECT_ROOT)
    set_project_root(root)
    config_path = str(rc.get("config-path", "config/default.yaml"))
    overrides = json.loads(str(rc.get("overrides", "[]")))
    path = Path(config_path) if Path(config_path).is_absolute() else Path(root) / config_path
    return load_config(path, overrides)


def run_name(cfg: dict[str, Any]) -> str:
    """Name used for result files, e.g. ``fedavg_dirichlet_a0.5_n4`` or ``krum_iid_n5_attack-scale``.

    Encodes every setting that changes the experiment, so runs never overwrite each other.
    """
    strategy = cfg["federated"]["strategy"]
    if strategy == "fedprox":
        strategy += f"-mu{cfg['fedprox']['proximal_mu']:g}"
    name = f"{strategy}_{partition_tag(cfg)}"
    if cfg["privacy"]["enabled"]:
        name += f"_dp-s{cfg['privacy']['noise_multiplier']:g}-c{cfg['privacy']['clipping_norm']:g}"
    if cfg["attack"]["enabled"]:
        a = cfg["attack"]
        name += f"_attack-{a['type']}" + (f"{a['scale_factor']:g}" if a["type"] == "scale" else "")
        name += f"-m{len(a['malicious_clients'])}"
    return name


def model_to_arrays(model: nn.Module) -> ArrayRecord:
    """Pack a model's weights (its ``state_dict``) into a Flower ArrayRecord."""
    return ArrayRecord(model.state_dict())


def arrays_to_model(arrays: ArrayRecord, model: nn.Module) -> nn.Module:
    """Load weights from an ArrayRecord into ``model`` (in place) and return it."""
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
    return model


def arrays_nbytes(arrays: ArrayRecord) -> int:
    """Size of the weight payload in bytes: what actually travels over the network."""
    return int(sum(len(arr.data) for arr in arrays.values()))


# ============================================================================
# PRIVACY BOUNDARY — this is where "no patient data leaves the hospital" is
# enforced in code. Every reply a ClientApp sends goes through this check first.
# A reply may contain ONLY:
#   1. one ArrayRecord whose keys and shapes exactly match the model's
#      parameters (i.e. it is a set of model weights, nothing more), and
#   2. one MetricRecord with whitelisted scalar keys (counts / mean scores).
# Images, labels, indices, file paths or any other record type are rejected,
# and the hospital refuses to send the message.
# ============================================================================
def assert_parameters_only(reply: RecordDict, model: nn.Module, expect_arrays: bool) -> None:
    """Raise ``PermissionError`` if a client reply contains anything besides model weights and allowed metrics.

    Args:
        reply: The RecordDict the client is about to send.
        model: The client's model; its ``state_dict`` defines what weights look like.
        expect_arrays: True for training replies (weights expected), False for
            evaluation replies (metrics only, no weights).
    """
    if len(reply.config_records) > 0:
        raise PermissionError("Client reply may not contain ConfigRecords.")

    if expect_arrays:
        if set(reply.array_records.keys()) != {ARRAYS_KEY}:
            raise PermissionError(f"Client reply must contain exactly one ArrayRecord named '{ARRAYS_KEY}'.")
        expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        got = {k: tuple(a.shape) for k, a in reply.array_records[ARRAYS_KEY].items()}
        if got != expected:
            raise PermissionError("ArrayRecord does not match the model's parameter names/shapes.")
    elif len(reply.array_records) > 0:
        raise PermissionError("Evaluation replies must not contain arrays.")

    if set(reply.metric_records.keys()) != {METRICS_KEY}:
        raise PermissionError(f"Client reply must contain exactly one MetricRecord named '{METRICS_KEY}'.")
    for key, value in reply.metric_records[METRICS_KEY].items():
        if key not in ALLOWED_METRIC_KEYS:
            raise PermissionError(f"Metric '{key}' is not on the allowed list.")
        if not isinstance(value, (int, float)):
            raise PermissionError(f"Metric '{key}' must be a single number, got {type(value).__name__}.")


def nan_safe_weighted_mean(records: list[RecordDict], weighting_key: str) -> MetricRecord:
    """Aggregate client MetricRecords by an example-weighted mean, skipping NaNs.

    A small hospital's validation set can contain one class only, which makes its
    AUC undefined (NaN). Flower's default average would turn the whole result
    into NaN, so we leave such values out of that metric's average instead.
    """
    metric_dicts = [dict(r[METRICS_KEY]) for r in records]
    out: dict[str, float] = {}
    keys = set().union(*metric_dicts) - {weighting_key, CLIENT_ID_KEY}
    for key in sorted(keys):
        vals = np.array([float(m.get(key, np.nan)) for m in metric_dicts])
        weights = np.array([float(m.get(weighting_key, 0)) for m in metric_dicts])
        ok = ~np.isnan(vals) & (weights > 0)
        out[key] = float(np.sum(vals[ok] * weights[ok]) / np.sum(weights[ok])) if ok.any() else float("nan")
    out[weighting_key] = float(sum(float(m.get(weighting_key, 0)) for m in metric_dicts))
    return MetricRecord(out)
