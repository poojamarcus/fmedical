"""Tests for the experiment plan and result caching used by run_all.py and the report."""

from __future__ import annotations

import json

from src.experiment_plan import QUICK_KEYS, experiment_plan, load_result
from src.utils import apply_overrides, load_config


def test_plan_keys_unique_and_quick_subset_valid() -> None:
    keys = [e.key for e in experiment_plan()]
    assert len(keys) == len(set(keys))
    assert set(QUICK_KEYS) <= set(keys), set(QUICK_KEYS) - set(keys)
    assert [e.key for e in experiment_plan(quick=True)] == [k for k in keys if k in QUICK_KEYS]


def test_quick_runs_write_to_separate_folder() -> None:
    for exp in experiment_plan(quick=True):
        assert load_config(overrides=exp.overrides)["paths"]["results_dir"] == "results/quick"


def test_cached_result_reused_only_for_same_training_config(tmp_path) -> None:
    cfg = load_config()
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"config": cfg}))
    assert load_result(path, cfg) is not None
    # presentation-only change (plot dpi): still valid
    assert load_result(path, apply_overrides(cfg, ["plots.dpi=150"])) is not None
    # runtime-only change (how many CPUs Ray uses): still valid
    assert load_result(path, apply_overrides(cfg, ["runtime.ray_num_cpus=1"])) is not None
    # results saved before the runtime section existed stay valid too
    old_cfg = {k: v for k, v in cfg.items() if k != "runtime"}
    path.write_text(json.dumps({"config": old_cfg}))
    assert load_result(path, cfg) is not None
    path.write_text(json.dumps({"config": cfg}))
    # training change: stale
    assert load_result(path, apply_overrides(cfg, ["training.lr=0.01"])) is None
    assert load_result(tmp_path / "missing.json", cfg) is None
