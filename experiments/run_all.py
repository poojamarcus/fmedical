"""Run every experiment of the project with one command, then build the report.

    python experiments/run_all.py                      # everything (skips runs that are already done)
    python experiments/run_all.py --quick              # fast smoke test (~3 min): 7 runs, 2 rounds, results/quick/
    python experiments/run_all.py --groups fedprox dp  # only some groups
    python experiments/run_all.py --report-only        # just rebuild plots + tables from saved results
    python experiments/run_all.py --force              # recompute even if results exist
    python experiments/run_all.py --list               # show the plan without running

A run is skipped when its results file exists AND was produced with exactly the
same configuration, so re-running after an interruption continues where it
stopped, while changing any setting recomputes the affected runs.

The experiment list itself lives in src/experiment_plan.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python experiments/run_all.py`

from src.centralized import run_centralized  # noqa: E402
from src.experiment_plan import Experiment, experiment_plan, load_result, result_path  # noqa: E402
from src.local_only import run_local_only  # noqa: E402
from src.report import build_report  # noqa: E402
from src.run_federated import run_federated  # noqa: E402
from src.utils import DEFAULT_CONFIG, load_config  # noqa: E402

GROUPS = ("baselines", "fedavg", "fedprox", "dp", "attack")


def run_experiment(exp: Experiment, cfg: dict[str, Any], config_path: Path) -> None:
    """Dispatch one experiment to the right runner."""
    if exp.kind == "centralized":
        run_centralized(cfg, show_progress=False)
    elif exp.kind == "local_only":
        run_local_only(cfg, show_progress=False)
    elif exp.kind == "federated":
        run_federated(exp.overrides, config_path, show_progress=False)
    else:
        raise ValueError(f"Unknown experiment kind: {exp.kind}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run all experiments and build the report.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--quick", action="store_true", help="Fast smoke test with tiny settings (results/quick/).")
    parser.add_argument("--groups", nargs="*", default=None, choices=GROUPS, help="Only these groups.")
    parser.add_argument("--force", action="store_true", help="Recompute even if results exist.")
    parser.add_argument("--list", action="store_true", help="Print the plan and exit.")
    parser.add_argument("--report-only", action="store_true", help="Skip training; rebuild plots and tables.")
    args = parser.parse_args()

    if not args.report_only:
        plan = [e for e in experiment_plan(args.quick) if args.groups is None or e.group in args.groups]
        start = time.time()
        for i, exp in enumerate(plan, 1):
            cfg = load_config(args.config, exp.overrides)
            path = result_path(exp, cfg)
            done = load_result(path, cfg) is not None
            print(f"[{i:2d}/{len(plan)}] {exp.group:<9} {exp.label:<48} {'done' if done else 'todo':<4} -> {path.name}",
                  flush=True)
            if args.list or (done and not args.force):
                continue
            t0 = time.time()
            run_experiment(exp, cfg, Path(args.config))
            print(f"           finished in {time.time() - t0:.0f}s (total {(time.time() - start) / 60:.1f} min)",
                  flush=True)
        if args.list:
            return
        print(f"\nAll experiments done in {(time.time() - start) / 60:.1f} min.\n")

    build_report(args.config, quick=args.quick)


if __name__ == "__main__":
    main()
