"""Tests for Phase 4: differential privacy maths, run naming, and the norm option."""

from __future__ import annotations

import math

import pytest
import torch

from src.fl_common import run_name
from src.model import build_model
from src.privacy import gaussian_epsilon, privacy_summary
from src.utils import apply_overrides, load_config


def test_epsilon_decreases_with_more_noise_and_grows_with_rounds() -> None:
    assert math.isinf(gaussian_epsilon(0.0, 30, 1e-5))
    eps = [gaussian_epsilon(s, 30, 1e-5) for s in (0.5, 1, 2, 4, 8)]
    assert all(a > b for a, b in zip(eps, eps[1:]))
    assert gaussian_epsilon(1.0, 60, 1e-5) > gaussian_epsilon(1.0, 30, 1e-5)


def test_epsilon_is_a_valid_upper_bound_vs_google_dp_accounting() -> None:
    """Our textbook RDP conversion should be close to, and never below, Google's tighter accountant."""
    dpa = pytest.importorskip("dp_accounting")
    from dp_accounting import rdp

    for sigma in (0.8, 1.0, 2.0, 4.0):
        acc = rdp.RdpAccountant()
        acc.compose(dpa.GaussianDpEvent(sigma), 30)
        reference = acc.get_epsilon(1e-5)
        ours = gaussian_epsilon(sigma, 30, 1e-5)
        assert reference <= ours <= 1.15 * reference + 0.5


def test_privacy_summary_noise_std() -> None:
    cfg = apply_overrides(load_config(), ["privacy.noise_multiplier=2.0", "privacy.clipping_norm=0.5",
                                          "partition.num_clients=4"])
    assert privacy_summary(cfg)["noise_std_on_average"] == pytest.approx(2.0 * 0.5 / 4)


def test_run_names_are_unique_per_setting() -> None:
    base = load_config()
    variants = [
        [],
        ["federated.strategy=fedprox"],
        ["federated.strategy=fedprox", "fedprox.proximal_mu=1.0"],
        ["privacy.enabled=true"],
        ["privacy.enabled=true", "privacy.noise_multiplier=2.0"],
        ["attack.enabled=true"],
        ["attack.enabled=true", "attack.type=label_flip"],
        ["federated.strategy=krum", "attack.enabled=true"],
        ["partition.mode=iid"],
    ]
    names = [run_name(apply_overrides(base, v)) for v in variants]
    assert len(set(names)) == len(names), names


def test_groupnorm_model_has_no_buffers() -> None:
    """With GroupNorm the model's state is just its weights (safe to add DP noise to)."""
    model = build_model(load_config())
    assert len(list(model.buffers())) == 0
    assert set(model.state_dict()) == {k for k, _ in model.named_parameters()}


def test_batchnorm_option_still_works() -> None:
    model = build_model(apply_overrides(load_config(), ["model.norm=batch"])).eval()
    assert model(torch.randn(2, 1, 28, 28)).shape == (2, 2)
