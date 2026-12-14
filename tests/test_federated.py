"""Tests for the federated-learning code: privacy guard, aggregation, and one real FL round."""

from __future__ import annotations

import math

import numpy as np
import pytest
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord, RecordDict

from src.fl_common import (ARRAYS_KEY, METRICS_KEY, arrays_nbytes, assert_parameters_only,
                           model_to_arrays, nan_safe_weighted_mean)
from src.model import build_model
from src.utils import load_config


@pytest.fixture(scope="module")
def model():
    return build_model(load_config())


def _good_reply(model) -> RecordDict:
    return RecordDict({ARRAYS_KEY: model_to_arrays(model),
                       METRICS_KEY: MetricRecord({"train_loss": 0.3, "num-examples": 100, "client-id": 0})})


def test_privacy_guard_accepts_weights_and_allowed_metrics(model) -> None:
    assert_parameters_only(_good_reply(model), model, expect_arrays=True)


def test_privacy_guard_rejects_raw_images(model) -> None:
    """A client trying to send image data alongside the weights is blocked."""
    reply = _good_reply(model)
    reply["leaked_images"] = ArrayRecord([np.zeros((10, 1, 28, 28), dtype=np.float32)])
    with pytest.raises(PermissionError):
        assert_parameters_only(reply, model, expect_arrays=True)


def test_privacy_guard_rejects_arrays_with_wrong_shapes(model) -> None:
    """Data disguised under the weights key (wrong names/shapes) is blocked."""
    reply = RecordDict({ARRAYS_KEY: ArrayRecord([np.zeros((5, 28, 28), dtype=np.float32)]),
                        METRICS_KEY: MetricRecord({"num-examples": 5})})
    with pytest.raises(PermissionError):
        assert_parameters_only(reply, model, expect_arrays=True)


def test_privacy_guard_rejects_unknown_metrics_and_configs(model) -> None:
    bad_metric = RecordDict({METRICS_KEY: MetricRecord({"num-examples": 5, "patient_age": 42.0})})
    with pytest.raises(PermissionError):
        assert_parameters_only(bad_metric, model, expect_arrays=False)
    bad_config = RecordDict({METRICS_KEY: MetricRecord({"num-examples": 5}),
                             "info": ConfigRecord({"file": "patient_0001.png"})})
    with pytest.raises(PermissionError):
        assert_parameters_only(bad_config, model, expect_arrays=False)


def test_eval_reply_must_not_carry_weights(model) -> None:
    with pytest.raises(PermissionError):
        assert_parameters_only(_good_reply(model), model, expect_arrays=False)


def test_message_size_matches_model(model) -> None:
    # float32 weights = 4 bytes each; BatchNorm buffers add a little on top
    n_params = sum(p.numel() for p in model.parameters())
    assert arrays_nbytes(model_to_arrays(model)) >= 4 * n_params


def test_nan_safe_weighted_mean() -> None:
    """A client with undefined AUC (NaN) is skipped for AUC but still counted for accuracy."""
    recs = [RecordDict({METRICS_KEY: MetricRecord({"auc": 0.8, "accuracy": 0.5, "num-examples": 100})}),
            RecordDict({METRICS_KEY: MetricRecord({"auc": float("nan"), "accuracy": 1.0, "num-examples": 300})})]
    agg = nan_safe_weighted_mean(recs, "num-examples")
    assert math.isclose(agg["auc"], 0.8)
    assert math.isclose(agg["accuracy"], (0.5 * 100 + 1.0 * 300) / 400)
    assert agg["num-examples"] == 400


@pytest.mark.slow
def test_one_fl_round_runs(tmp_path) -> None:
    """Launch a real Flower simulation: 1 round, 2 hospitals, 1 local epoch."""
    from src.run_federated import run_federated

    res = run_federated(
        ["federated.num_rounds=1", "federated.local_epochs=1", "partition.num_clients=2", "partition.mode=iid"],
        show_progress=False, results_file=tmp_path / "fl.json",
    )
    assert [h["round"] for h in res["history"]] == [0, 1]
    last = res["history"][-1]
    assert set(last["clients"]) == {"H1", "H2"}
    assert 0.0 <= res["test_metrics"]["accuracy"] <= 1.0
    # per round: 2 clients x (train download + train upload + eval download) = 6 messages
    assert last["bytes_round_total"] == 6 * res["message_bytes"]
