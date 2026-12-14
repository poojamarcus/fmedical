"""Run one complete federated-learning simulation and return its results.

This is a thin wrapper around Flower's recommended launcher, ``flwr run``. It:
1. loads and checks your config (+ ``--set`` overrides),
2. writes a small TOML file with the run settings Flower passes to the apps,
3. calls ``flwr run`` (local simulation; one virtual SuperNode per hospital),
4. streams Flower's logs to your terminal, then loads the results JSON.

Run:
    python -m src.run_federated                                    # non-IID default
    python -m src.run_federated --set partition.mode=iid
    python -m src.run_federated --set federated.num_rounds=5 partition.num_clients=3

Equivalent manual call (what this script runs for you):
    flwr run . local --stream --federation-config "num_supernodes=4" \
        --run-config "project-root='$(pwd)'"
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from src.naming import run_name
from src.utils import DEFAULT_CONFIG, PROJECT_ROOT, base_arg_parser, load_config, resolve_path


def _toml_str(value: str) -> str:
    """Quote a string for TOML (JSON string escaping is valid TOML basic-string escaping)."""
    return json.dumps(value)


def _flwr_executable() -> str:
    """Find the ``flwr`` CLI that belongs to this Python environment."""
    candidate = Path(sys.executable).with_name("flwr")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("flwr")
    if not found:
        raise FileNotFoundError("The `flwr` command was not found. Install with: pip install 'flwr[simulation]'")
    return found


def run_federated(
    overrides: list[str] | None = None,
    config_path: str | Path = DEFAULT_CONFIG,
    show_progress: bool = True,
    results_file: str | Path | None = None,
    on_output: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Launch a Flower simulation with the given config and return the parsed results.

    Args:
        overrides: ``key=value`` config overrides (same as ``--set``).
        config_path: YAML config file.
        show_progress: Echo Flower's log lines to stdout.
        results_file: Where the server should write its JSON (default ``results/federated_<name>.json``).
        on_output: Optional callback receiving each log line (used by the dashboard for live updates).

    Returns:
        The results dict written by the ServerApp.
    """
    overrides = list(overrides or [])
    cfg = load_config(config_path, overrides)  # fails early on typos in overrides
    name = run_name(cfg)
    results_dir = resolve_path(cfg["paths"]["results_dir"])
    out = Path(results_file) if results_file else results_dir / f"federated_{name}.json"
    out = out.resolve()
    out.unlink(missing_ok=True)  # so we can tell when the new run has finished

    # Run settings handed to the ServerApp/ClientApp through Flower's run config.
    run_cfg_file = results_dir / ".runs" / f"{name}.toml"
    run_cfg_file.parent.mkdir(parents=True, exist_ok=True)
    run_cfg_file.write_text(
        f"project-root = {_toml_str(str(PROJECT_ROOT))}\n"
        f"config-path = {_toml_str(str(Path(config_path).resolve()))}\n"
        f"overrides = {_toml_str(json.dumps(overrides))}\n"
        f"results-file = {_toml_str(str(out))}\n",
        encoding="utf-8",
    )

    fcfg = cfg["federated"]
    cmd = [
        _flwr_executable(), "run", str(PROJECT_ROOT), "local", "--stream",
        "--run-config", str(run_cfg_file),
        "--federation-config",
        f"num_supernodes={cfg['partition']['num_clients']} client_resources_num_cpus={fcfg['client_num_cpus']}"
        + (f" init_args_num_cpus={cfg['runtime']['ray_num_cpus']}" if cfg["runtime"]["ray_num_cpus"] else ""),
    ]
    # No usage statistics or update checks sent to Flower's servers (also lets it run offline).
    env = {**os.environ, "FLWR_TELEMETRY_ENABLED": "0", "FLWR_DISABLE_UPDATE_CHECK": "1"}

    if show_progress:
        print(f"Launching Flower simulation '{name}' ({cfg['partition']['num_clients']} hospitals, "
              f"{fcfg['num_rounds']} rounds)...", flush=True)
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        if show_progress:
            print(line, end="", flush=True)
        if on_output:
            on_output(line.rstrip("\n"))
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"`flwr run` exited with code {proc.returncode}")

    # `--stream` normally returns when the run ends; wait briefly in case the file is still being written.
    deadline = start + fcfg["run_timeout_sec"]
    while not out.exists() and time.time() < deadline:
        time.sleep(1.0)
    if not out.exists():
        log_file = Path.home() / ".flwr" / "local-superlink" / "superlink.log"
        raise TimeoutError(f"No results at {out}. Check the Flower SuperLink log: {log_file}")
    with open(out, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    """CLI entry point."""
    args = base_arg_parser("Run a federated-learning simulation with Flower.").parse_args()
    res = run_federated(args.set, args.config)
    t, ft = res["test_metrics"], res["final_round_test_metrics"]
    print(f"\n=== {res['run_name']} ===")
    print(f"Best round (federated validation): {res['best_round']}")
    print("Test metrics at best round:  " + " | ".join(f"{k} {v:.4f}" for k, v in t.items()))
    print("Test metrics at final round: " + " | ".join(f"{k} {v:.4f}" for k, v in ft.items()))
    print(f"Communication: {res['total_bytes'] / 1e6:.1f} MB total "
          f"({res['message_bytes'] / 1e3:.0f} KB per model message) | runtime {res['runtime_sec']:.0f}s")


if __name__ == "__main__":
    main()
