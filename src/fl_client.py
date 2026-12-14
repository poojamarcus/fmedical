"""Flower ClientApp: one simulated hospital.

Each hospital:
1. receives the current global model weights from the server,
2. trains them on its OWN local images for ``federated.local_epochs`` epochs,
3. sends back ONLY the updated weights plus a few summary numbers.

Its images and labels stay inside this process the whole time. See
``assert_parameters_only`` in ``fl_common.py`` for the check that enforces it.

In simulation, every "hospital" is a virtual SuperNode; Flower tells each one
which data partition it owns through ``context.node_config['partition-id']``.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import torch
from flwr.app import Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch import nn
from torch.utils.data import Dataset

from src.data import build_client_datasets, class_weights, make_loader
from src.fl_common import (ARRAYS_KEY, CLIENT_ID_KEY, CONFIG_KEY, METRICS_KEY, NUM_EXAMPLES_KEY,
                           arrays_to_model, assert_parameters_only, cfg_from_context, model_to_arrays)
from src.model import build_model
from src.privacy import CLIPPING_NORM_KEY, optional_fixedclipping_mod
from src.train_utils import build_optimizer, evaluate, train_one_epoch
from src.utils import get_device, set_seed

# The mod runs AFTER our train() returns: when DP is on, it clips the update
# (new weights - global weights) to the norm the server asked for, using
# Flower's built-in fixedclipping_mod. Without DP it does nothing.
app = ClientApp(mods=[optional_fixedclipping_mod])


@lru_cache(maxsize=8)
def _local_data(cfg_json: str, partition_id: int) -> tuple[Dataset, Dataset, torch.Tensor]:
    """Load this hospital's private train/val data (cached across rounds).

    In a real deployment each hospital would read its own files from disk. In
    this simulation all hospitals share one dataset file, so every client
    recomputes the same seeded partition and keeps ONLY its own slice; the
    other slices are dropped and never used.

    Returns:
        ``(train_subset, val_subset, class_weight_tensor)`` for this hospital.
    """
    cfg = json.loads(cfg_json)
    data = build_client_datasets(cfg)
    local_labels = data["train_labels"][data["train_parts"][partition_id]]
    weights = class_weights(local_labels, cfg["model"]["num_classes"])
    return data["train"][partition_id], data["val"][partition_id], weights


def _setup(msg: Message, context: Context) -> tuple[dict[str, Any], int, int, nn.Module, torch.device]:
    """Common start of train/evaluate: read the config, find our partition, load the global model."""
    cfg = cfg_from_context(context)
    torch.set_num_threads(cfg["federated"]["torch_threads_per_client"])
    partition_id = int(context.node_config["partition-id"])
    server_round = int(msg.content[CONFIG_KEY]["server-round"])
    device = get_device(cfg["device"])
    model = arrays_to_model(msg.content[ARRAYS_KEY], build_model(cfg)).to(device)
    return cfg, partition_id, server_round, model, device


def _is_attacker(cfg: dict[str, Any], pid: int) -> bool:
    """True if this hospital plays the malicious role in an attack experiment."""
    return bool(cfg["attack"]["enabled"]) and pid in cfg["attack"]["malicious_clients"]


def _update_norm(model: nn.Module, global_state: dict[str, torch.Tensor]) -> float:
    """L2 norm of this round's update (local - global weights), useful for picking the DP clipping norm."""
    sq = sum(float(((p.detach().cpu() - global_state[k]) ** 2).sum()) for k, p in model.state_dict().items())
    return sq ** 0.5


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Local training on this hospital's data, starting from the global model."""
    cfg, pid, server_round, model, device = _setup(msg, context)
    # Different but reproducible randomness for every (hospital, round) pair.
    set_seed(cfg["seed"] + 1000 * server_round + pid)
    config = msg.content[CONFIG_KEY]
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_ds, _, weights = _local_data(json.dumps(cfg, sort_keys=True), pid)
    loader = make_loader(train_ds, cfg, shuffle=True, seed_offset=1000 * server_round + pid)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if cfg["training"]["class_weighting"] else None)
    optimizer = build_optimizer(model, cfg)  # fresh optimizer each round (standard FedAvg)

    # FedProx: the server sends mu; we add (mu / 2) * ||w - w_global||^2 to the loss,
    # which stops a hospital's model drifting far from the global one on skewed data.
    mu = float(config.get("proximal-mu", 0.0))
    regularizer = None
    if mu > 0:
        global_params = [p.detach().clone() for p in model.parameters()]

        def regularizer() -> torch.Tensor:
            return (mu / 2) * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))

    # Attack simulation (label flipping): the malicious hospital trains on wrong labels.
    attacker = _is_attacker(cfg, pid)
    flip = (lambda y: 1 - y) if attacker and cfg["attack"]["type"] == "label_flip" else None

    loss = float("nan")
    for _ in range(cfg["federated"]["local_epochs"]):
        loss = train_one_epoch(model, loader, optimizer, criterion, device, show_progress=False,
                               regularizer=regularizer, target_transform=flip)
    model = model.cpu()

    # Attack simulation (scaled update): send global + factor * (local - global).
    # A negative factor pushes the global model the WRONG way, amplified.
    if attacker and cfg["attack"]["type"] == "scale":
        factor = float(cfg["attack"]["scale_factor"])
        model.load_state_dict({k: global_state[k] + factor * (v - global_state[k])
                               for k, v in model.state_dict().items()})

    metrics: dict[str, float | int] = {NUM_EXAMPLES_KEY: len(train_ds), CLIENT_ID_KEY: pid}
    if CLIPPING_NORM_KEY not in config:
        # Without DP we also report the loss and update size (handy diagnostics).
        # WITH DP these are left out: they are not noised, so they would leak
        # information outside the (epsilon, delta) guarantee.
        metrics.update({"train_loss": loss, "update_norm": _update_norm(model, global_state)})

    # Build the reply: updated weights + a few numbers. Nothing else.
    reply = RecordDict({ARRAYS_KEY: model_to_arrays(model), METRICS_KEY: MetricRecord(metrics)})
    # PRIVACY BOUNDARY: refuse to send anything that is not model weights / allowed metrics.
    assert_parameters_only(reply, model, expect_arrays=True)
    return Message(content=reply, reply_to=msg)


@app.evaluate()
def evaluate_local(msg: Message, context: Context) -> Message:
    """Evaluate the global model on this hospital's local validation set."""
    cfg, pid, _, model, device = _setup(msg, context)
    _, val_ds, _ = _local_data(json.dumps(cfg, sort_keys=True), pid)

    metrics: dict[str, float | int] = {NUM_EXAMPLES_KEY: len(val_ds), CLIENT_ID_KEY: pid}
    if len(val_ds) > 0:
        loader = make_loader(val_ds, cfg, shuffle=False)
        metrics.update(evaluate(model, loader, device, threshold=cfg["evaluation"]["decision_threshold"]))

    reply = RecordDict({METRICS_KEY: MetricRecord(metrics)})
    # PRIVACY BOUNDARY: evaluation replies carry summary scores only, no weights or data.
    assert_parameters_only(reply, model, expect_arrays=False)
    return Message(content=reply, reply_to=msg)
