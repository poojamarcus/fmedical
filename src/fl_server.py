"""Flower ServerApp: the coordinator that combines hospital updates.

Each round:
1. send the current global weights to the sampled hospitals (configure_train),
2. each hospital trains locally and returns new weights,
3. combine them with FedAvg: a weighted average where each hospital's weight
   is its number of training images (aggregate_train),
4. ask hospitals to score the new global model on their local val sets,
5. evaluate the global model on the shared test set (for the report's curves).

The server never sees an image or a label from any hospital, only weights and
summary numbers.

About the global test set: in this simulation the server holds the official
MedMNIST test split, standing in for a public benchmark used only to *report*
how good the global model is. It is never used for training or model selection.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import (DifferentialPrivacyClientSideFixedClipping, FedAvg, FedMedian, FedProx,
                                     Krum, Strategy)
from logging import INFO

from src.data import get_labels, load_split, make_loader, partition_counts, partition_data, partition_tag
from src.fl_common import (ARRAYS_KEY, CLIENT_ID_KEY, METRICS_KEY, NUM_EXAMPLES_KEY, arrays_nbytes,
                           arrays_to_model, cfg_from_context, model_to_arrays, nan_safe_weighted_mean, run_name)
from src.model import build_model, count_parameters
from src.privacy import privacy_summary
from src.train_utils import evaluate
from src.utils import get_device, resolve_path, save_json, set_seed, timestamp

app = ServerApp()


class TrackingMixin:
    """Adds per-round bookkeeping to any Flower strategy.

    Records, for every round:
    * bytes sent server -> clients (downlink) and clients -> server (uplink),
    * each hospital's training loss and local-validation metrics.

    Written as a mixin so the Phase 4 strategies (FedProx, Krum, median) can reuse it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.round_log: dict[int, dict[str, Any]] = {}

    def _entry(self, server_round: int) -> dict[str, Any]:
        return self.round_log.setdefault(server_round, {
            "bytes_down_train": 0, "bytes_up_train": 0, "bytes_down_eval": 0,
            "clients": {},
        })

    @staticmethod
    def _in_fixed_order(replies: Iterable[Message]) -> list[Message]:
        """Sort replies by hospital ID.

        Replies arrive in whatever order hospitals finish. Floating-point sums
        depend on order, so averaging in arrival order gives tiny differences
        that grow over many rounds. A fixed order makes runs exactly repeatable.
        """
        def key(msg: Message) -> int:
            return -1 if msg.has_error() else int(msg.content[METRICS_KEY][CLIENT_ID_KEY])
        return sorted(replies, key=key)

    @staticmethod
    def _client_name(msg: Message) -> str:
        return f"H{int(msg.content[METRICS_KEY][CLIENT_ID_KEY]) + 1}"

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                        grid: Grid) -> Iterable[Message]:
        """Same as the parent, plus counting the bytes broadcast to clients."""
        messages = list(super().configure_train(server_round, arrays, config, grid))
        self._entry(server_round)["bytes_down_train"] += len(messages) * arrays_nbytes(arrays)
        return messages

    def aggregate_train(self, server_round: int,
                        replies: Iterable[Message]) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Log each client's reply (size + train loss), then aggregate as the parent does."""
        replies = self._in_fixed_order(replies)
        entry = self._entry(server_round)
        for msg in replies:
            if msg.has_error():
                continue
            entry["bytes_up_train"] += arrays_nbytes(msg.content[ARRAYS_KEY])
            m = msg.content[METRICS_KEY]
            info = {"num_train": int(m[NUM_EXAMPLES_KEY])}
            # train_loss / update_norm are absent when DP is on (they would leak outside the guarantee).
            info.update({k: float(m[k]) for k in ("train_loss", "update_norm") if k in m})
            entry["clients"].setdefault(self._client_name(msg), {}).update(info)
        return super().aggregate_train(server_round, replies)

    def configure_evaluate(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord,
                           grid: Grid) -> Iterable[Message]:
        """Same as the parent, plus counting the bytes sent for evaluation."""
        messages = list(super().configure_evaluate(server_round, arrays, config, grid))
        self._entry(server_round)["bytes_down_eval"] += len(messages) * arrays_nbytes(arrays)
        return messages

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]) -> MetricRecord | None:
        """Log each client's local-validation metrics, then aggregate as the parent does."""
        replies = self._in_fixed_order(replies)
        entry = self._entry(server_round)
        for msg in replies:
            if msg.has_error():
                continue
            m = msg.content[METRICS_KEY]
            entry["clients"].setdefault(self._client_name(msg), {}).update(
                {f"val_{k}": float(v) for k, v in m.items() if k not in (CLIENT_ID_KEY, NUM_EXAMPLES_KEY)})
        return super().aggregate_evaluate(server_round, replies)


class TrackedFedAvg(TrackingMixin, FedAvg):
    """FedAvg (McMahan et al., 2017): weighted average of client weights."""


class TrackedFedProx(TrackingMixin, FedProx):
    """FedProx (Li et al., 2020): FedAvg on the server; sends ``proximal-mu`` so clients
    add (mu/2)*||w - w_global||^2 to their loss and drift less on non-IID data."""


class TrackedFedMedian(TrackingMixin, FedMedian):
    """Coordinate-wise median (Yin et al., 2018): each weight is the median over
    hospitals, so a single extreme (malicious) value cannot drag it far."""


class TrackedKrum(TrackingMixin, Krum):
    """Krum (Blanchard et al., 2017): picks the ONE client update closest to its
    n - f - 2 nearest neighbours, i.e. the most "typical" update. Tolerates f
    attackers when n >= 2f + 3."""


def build_strategy(cfg: dict[str, Any]) -> tuple[Strategy, TrackingMixin]:
    """Create the aggregation strategy from the config.

    Returns:
        ``(strategy, tracker)``: ``strategy`` is what runs (possibly wrapped by
        the DP wrapper); ``tracker`` is the inner strategy holding the per-round log.
    """
    fcfg = cfg["federated"]
    n = cfg["partition"]["num_clients"]
    dp = bool(cfg["privacy"]["enabled"])
    # Under DP the hospitals' local validation scores are not released (they are
    # not noised), so federated evaluation is switched off; we keep the server-side
    # test-set curve, which uses public benchmark data only.
    fraction_evaluate = 0.0 if dp else fcfg["fraction_evaluate"]
    common = dict(
        fraction_train=fcfg["fraction_train"],
        fraction_evaluate=fraction_evaluate,
        min_train_nodes=max(1, int(round(fcfg["fraction_train"] * n))),
        min_evaluate_nodes=max(1, int(round(fraction_evaluate * n))),
        min_available_nodes=n,
        weighted_by_key=NUM_EXAMPLES_KEY,
        arrayrecord_key=ARRAYS_KEY,
        train_metrics_aggr_fn=nan_safe_weighted_mean,
        evaluate_metrics_aggr_fn=nan_safe_weighted_mean,
    )
    name = fcfg["strategy"].lower()
    if name == "fedavg":
        tracker: TrackingMixin = TrackedFedAvg(**common)
    elif name == "fedprox":
        tracker = TrackedFedProx(**common, proximal_mu=cfg["fedprox"]["proximal_mu"])
    elif name == "median":
        tracker = TrackedFedMedian(**common)
    elif name == "krum":
        tracker = TrackedKrum(**common, num_malicious_nodes=cfg["robust"]["num_malicious"])
    else:
        raise ValueError(f"Unknown strategy: {name}")

    if not dp:
        return tracker, tracker
    # Flower's central-DP wrapper: tells clients to clip their update to C
    # (they do it with fixedclipping_mod) and adds Gaussian noise with
    # std = noise_multiplier * C / n to the aggregated weights.
    sampled = max(1, int(round(fcfg["fraction_train"] * n)))
    wrapped = DifferentialPrivacyClientSideFixedClipping(
        tracker,
        noise_multiplier=cfg["privacy"]["noise_multiplier"],
        clipping_norm=cfg["privacy"]["clipping_norm"],
        num_sampled_clients=sampled,
    )
    return wrapped, tracker


def make_global_evaluate_fn(cfg: dict[str, Any], history: list[dict[str, Any]], tracker: TrackingMixin,
                            t_start: float) -> Any:
    """Return the ``evaluate_fn`` Flower calls after every round (and before round 1).

    It scores the global model on the global test set, merges in the strategy's
    per-round log (bytes, per-client metrics), prints a one-line summary and
    appends everything to ``history``.
    """
    device = get_device(cfg["device"])
    test_loader = make_loader(load_split(cfg, "test"), cfg, shuffle=False)
    threshold = cfg["evaluation"]["decision_threshold"]
    num_rounds = cfg["federated"]["num_rounds"]
    model = build_model(cfg)
    cumulative = {"bytes": 0}

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        arrays_to_model(arrays, model).to(device)
        test = evaluate(model, test_loader, device, threshold=threshold)
        info = tracker.round_log.get(server_round, {})
        round_bytes = info.get("bytes_down_train", 0) + info.get("bytes_up_train", 0) + info.get("bytes_down_eval", 0)
        cumulative["bytes"] += round_bytes
        record = {
            "round": server_round,
            "elapsed_sec": round(time.time() - t_start, 1),
            "test": test,
            "bytes_down_train": info.get("bytes_down_train", 0),
            "bytes_up_train": info.get("bytes_up_train", 0),
            "bytes_down_eval": info.get("bytes_down_eval", 0),
            "bytes_round_total": round_bytes,
            "bytes_cumulative": cumulative["bytes"],
            "clients": info.get("clients", {}),
        }
        history.append(record)
        log(INFO, "[round %2d/%d] test acc %.4f | auc %.4f | f1 %.4f | comm this round %.2f MB | total %.2f MB",
            server_round, num_rounds, test["accuracy"], test["auc"], test["f1"],
            round_bytes / 1e6, cumulative["bytes"] / 1e6)
        return MetricRecord({k: float(v) for k, v in test.items()})

    return evaluate_fn


def _select_round(history: list[dict[str, Any]], select_on: str) -> int:
    """Pick the round whose global model scored best on the hospitals' *validation* sets.

    Uses the example-weighted mean of the clients' local val metric (NaN-safe),
    falling back to lowest val loss. The test set plays no part in this choice.
    """
    best_round, best_score = history[-1]["round"], -np.inf
    for rec in history:
        clients = rec["clients"]
        if not clients or not any(f"val_{select_on}" in c for c in clients.values()):
            continue
        key = f"val_{select_on}"
        # `or nan` also handles None (how NaN is stored once results go through JSON).
        vals = np.array([c.get(key) or np.nan for c in clients.values()], dtype=float)
        if np.isnan(vals).all():
            key, sign = "val_loss", -1.0
            vals = np.array([c.get(key) or np.nan for c in clients.values()], dtype=float)
        else:
            sign = -1.0 if select_on == "loss" else 1.0
        w = np.array([c.get("num_train", 1) for c in clients.values()], dtype=float)
        ok = ~np.isnan(vals)
        score = sign * float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))
        if score > best_score:
            best_round, best_score = rec["round"], score
    return best_round


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Entry point of the ServerApp: run all rounds and save the results JSON."""
    cfg = cfg_from_context(context)
    set_seed(cfg["seed"])
    t_start = time.time()
    name = run_name(cfg)

    # The initial global model: random weights from the shared seed.
    model = build_model(cfg)
    initial_arrays = model_to_arrays(model)
    log(INFO, "Run %s | %d hospitals | %d rounds x %d local epochs | model %d params (%.1f KB per message)",
        name, cfg["partition"]["num_clients"], cfg["federated"]["num_rounds"], cfg["federated"]["local_epochs"],
        count_parameters(model), arrays_nbytes(initial_arrays) / 1e3)

    strategy, tracker = build_strategy(cfg)
    history: list[dict[str, Any]] = []
    strategy.start(  # returns a Result object; everything we need is already in `history`
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=cfg["federated"]["num_rounds"],
        timeout=cfg["federated"]["round_timeout_sec"],
        evaluate_fn=make_global_evaluate_fn(cfg, history, tracker, t_start),
    )

    # Summaries for the report.
    best_round = _select_round(history, cfg["evaluation"]["select_best_on"])
    by_round = {rec["round"]: rec for rec in history}
    labels = get_labels(load_split(cfg, "train"))
    counts = partition_counts(labels, partition_data(labels, cfg), cfg["model"]["num_classes"])
    results = {
        "mode": "federated",
        "strategy": cfg["federated"]["strategy"],
        "run_name": name,
        "partition": partition_tag(cfg),
        "privacy": privacy_summary(cfg) if cfg["privacy"]["enabled"] else None,
        "attack": cfg["attack"] if cfg["attack"]["enabled"] else None,
        "timestamp": timestamp(),
        "runtime_sec": round(time.time() - t_start, 1),
        "num_parameters": count_parameters(model),
        "message_bytes": arrays_nbytes(initial_arrays),
        "client_train_counts": counts.tolist(),
        "best_round": best_round,
        # Main number: the round chosen on federated validation (fair vs. centralized,
        # which also picked its best epoch on validation data).
        "test_metrics": by_round[best_round]["test"],
        "final_round_test_metrics": history[-1]["test"],
        "total_bytes": history[-1]["bytes_cumulative"],
        "history": history,
        "config": cfg,
    }
    out = context.run_config.get("results-file", "") or str(
        resolve_path(cfg["paths"]["results_dir"]) / f"federated_{name}.json")
    save_json(results, out)
    log(INFO, "Best round (by federated validation): %d | test acc %.4f | auc %.4f",
        best_round, results["test_metrics"]["accuracy"], results["test_metrics"]["auc"])
    log(INFO, "Saved results to %s", out)
