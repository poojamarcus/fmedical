"""Basic tests for the model and reproducibility helpers (no dataset download needed)."""

from __future__ import annotations

import pytest
import torch

from src.model import build_model, count_parameters
from src.train_utils import compute_metrics
from src.utils import apply_overrides, load_config, set_seed

import numpy as np


@pytest.mark.parametrize("size", [28, 64, 128])
def test_forward_pass_any_image_size(size: int) -> None:
    """The CNN should accept every supported image size and output (batch, num_classes) logits."""
    cfg = load_config()
    model = build_model(cfg).eval()
    x = torch.randn(4, cfg["model"]["in_channels"], size, size)
    out = model(x)
    assert out.shape == (4, cfg["model"]["num_classes"])
    assert torch.isfinite(out).all()


def test_model_is_small() -> None:
    """Keep the model laptop-friendly (and FL messages small)."""
    assert count_parameters(build_model(load_config())) < 500_000


def test_same_seed_same_weights() -> None:
    """Same seed -> identical initial weights (reproducibility)."""
    cfg = load_config()
    set_seed(cfg["seed"]); a = build_model(cfg).state_dict()
    set_seed(cfg["seed"]); b = build_model(cfg).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_config_override() -> None:
    """CLI overrides are parsed into the right type; unknown keys are rejected."""
    cfg = apply_overrides(load_config(), ["training.lr=0.01", "data.image_size=64"])
    assert cfg["training"]["lr"] == 0.01 and cfg["data"]["image_size"] == 64
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["training.not_a_key=1"])


def test_metrics_perfect_prediction() -> None:
    y = np.array([0, 1, 1, 0]); p = np.array([0.1, 0.9, 0.8, 0.2])
    m = compute_metrics(y, p)
    assert m["accuracy"] == m["f1"] == m["auc"] == 1.0
