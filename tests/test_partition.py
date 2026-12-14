"""Tests for splitting data across hospitals (synthetic labels, so no download needed)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import partition_counts, partition_data, split_like
from src.utils import apply_overrides, load_config

# Same size and class balance as the PneumoniaMNIST training set.
LABELS = np.array([0] * 1214 + [1] * 3494)
SETTINGS = [
    ["partition.mode=iid"],
    ["partition.mode=iid", "partition.unequal_sizes=true"],
    ["partition.mode=dirichlet", "partition.alpha=100"],
    ["partition.mode=dirichlet", "partition.alpha=0.5"],
    ["partition.mode=dirichlet", "partition.alpha=0.1"],
    ["partition.mode=dirichlet", "partition.alpha=0.1", "partition.unequal_sizes=true"],
    ["partition.mode=dirichlet", "partition.alpha=0.5", "partition.num_clients=5"],
    ["partition.mode=iid", "partition.num_clients=3"],
]


def _cfg(overrides: list[str]) -> dict:
    return apply_overrides(load_config(), overrides)


@pytest.mark.parametrize("overrides", SETTINGS)
def test_no_overlap_and_all_samples_used(overrides: list[str]) -> None:
    """Every training index goes to exactly one hospital: no sharing, nothing dropped."""
    cfg = _cfg(overrides)
    parts = partition_data(LABELS, cfg)
    assert len(parts) == cfg["partition"]["num_clients"]
    joined = np.concatenate(parts)
    assert len(joined) == len(LABELS), "some samples were dropped or duplicated"
    assert len(np.unique(joined)) == len(LABELS), "a sample was given to two hospitals"
    assert set(joined.tolist()) == set(range(len(LABELS)))


@pytest.mark.parametrize("overrides", SETTINGS)
def test_minimum_size(overrides: list[str]) -> None:
    cfg = _cfg(overrides)
    assert min(len(p) for p in partition_data(LABELS, cfg)) >= cfg["partition"]["min_samples_per_client"]


@pytest.mark.parametrize("overrides", SETTINGS)
def test_reproducible(overrides: list[str]) -> None:
    """Same seed gives the identical split; a different seed gives a different one."""
    cfg = _cfg(overrides)
    a, b = partition_data(LABELS, cfg), partition_data(LABELS, cfg)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    c = partition_data(LABELS, apply_overrides(cfg, ["seed=7"]))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))


def test_iid_equal_sizes_and_balanced_classes() -> None:
    parts = partition_data(LABELS, _cfg(["partition.mode=iid"]))
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1
    frac = partition_counts(LABELS, parts, 2)[:, 1] / np.array(sizes)
    assert np.all(np.abs(frac - LABELS.mean()) < 0.05)


def test_small_alpha_is_more_skewed_than_large_alpha() -> None:
    """Lower alpha -> hospitals' pneumonia fractions spread further from the global mix."""
    def spread(alpha: float) -> float:
        parts = partition_data(LABELS, _cfg(["partition.mode=dirichlet", f"partition.alpha={alpha}"]))
        c = partition_counts(LABELS, parts, 2)
        return float(np.std(c[:, 1] / c.sum(axis=1)))
    assert spread(0.1) > spread(100)


def test_val_split_follows_train_mix() -> None:
    """The validation split is a disjoint, complete split that mirrors each hospital's class mix."""
    parts = partition_data(LABELS, _cfg(["partition.alpha=0.5"]))
    val_labels = np.array([0] * 135 + [1] * 389)
    vparts = split_like(val_labels, parts, LABELS, np.random.default_rng(0))
    joined = np.concatenate(vparts)
    assert len(joined) == len(val_labels) == len(np.unique(joined))
    tr = partition_counts(LABELS, parts, 2); va = partition_counts(val_labels, vparts, 2)
    big = tr.sum(axis=1) > 300
    assert np.all(np.abs(tr[big, 1] / tr[big].sum(1) - va[big, 1] / np.maximum(va[big].sum(1), 1)) < 0.15)
