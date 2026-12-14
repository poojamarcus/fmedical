"""Streamlit dashboard for the federated-learning project.

    streamlit run dashboard/app.py

Tabs:
1. Live simulation - pick hospitals, partition, strategy, rounds, DP and an
   optional attacker; watch the global model improve round by round.
2. Saved results - the report figures, the summary table and any saved run.
3. How it works - a short explanation (handy for the viva).

The live simulation uses exactly the same code as the experiments
(``src.run_federated.run_federated`` -> ``flwr run``). Dashboard runs are saved
to ``results/dashboard/`` so they never mix with the report's results.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.partition import CLASS_NAMES, cached_labels, partition_counts, partition_data  # noqa: E402
from src.plots import CLASS_COLORS, METHOD_COLORS  # noqa: E402
from src.privacy import gaussian_epsilon  # noqa: E402
from src.run_federated import run_federated  # noqa: E402
from src.utils import apply_overrides, load_config, resolve_path  # noqa: E402

RESULTS_DIR = resolve_path(load_config()["paths"]["results_dir"])
DASHBOARD_RESULTS = "results/dashboard"
# Small shared hosts (e.g. Streamlit Community Cloud, ~1 CPU and ~2.7 GB RAM) cannot
# run the full-size simulation, so live runs are capped there. Set FLM_HOSTED=1 to
# force these limits, FLM_HOSTED=0 to lift them. Streamlit Cloud runs apps from /mount/src.
HOSTED = os.environ.get("FLM_HOSTED", "1" if str(Path(__file__).resolve()).startswith("/mount/src/") else "0") == "1"
LIMITS = ({"hospitals": (2, 3, 3), "rounds": (1, 5, 5), "epochs": (1, 1, 1)} if HOSTED else
          {"hospitals": (2, 8, 4), "rounds": (1, 30, 10), "epochs": (1, 3, 1)})  # (min, max, default)
# Published copy of the full study (tracked by git). Used when results/ has no
# summary yet, e.g. on a fresh clone or a hosted deployment.
DOCS_DIR = resolve_path("docs")
# Fixed order, never cycled: hospital k always gets the same colour.
HOSPITAL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STRATEGIES = {"FedAvg": "fedavg", "FedProx": "fedprox", "Median": "median", "Krum": "krum"}
ROUND_LINE = re.compile(r"\[round\s+(\d+)/(\d+)\] test acc ([\d.]+) \| auc ([\w.]+) \| f1 ([\d.]+) \| "
                        r"comm this round ([\d.]+) MB \| total ([\d.]+) MB")

st.set_page_config(page_title="Federated Learning for Chest X-rays", page_icon="🩻", layout="wide")


# =============================================================================
# helpers
# =============================================================================
@st.cache_data(show_spinner=False)
def train_labels() -> np.ndarray:
    """Training labels (loaded once; used for the partition preview).

    Read from the dataset file with NumPy, so the dashboard process never loads
    PyTorch (which saves several hundred MB on small hosts). Only if the dataset
    has not been downloaded yet does it fall back to the PyTorch loader.
    """
    cfg = load_config()
    labels = cached_labels(resolve_path(cfg["paths"]["data_dir"]), cfg["data"]["dataset"],
                           cfg["data"]["image_size"], "train")
    if labels is None:
        # First run on a fresh host: download the dataset in a short-lived child process,
        # so the memory PyTorch needs for that is released as soon as it finishes.
        code = ("from src.utils import load_config; from src.data import load_split; cfg = load_config(); "
                "[load_split(cfg, s) for s in ('train', 'val', 'test')]")
        subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, check=True)
        labels = cached_labels(resolve_path(cfg["paths"]["data_dir"]), cfg["data"]["dataset"],
                               cfg["data"]["image_size"], "train")
    return labels


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def saved_study() -> tuple[Path, Path, Path]:
    """(summary.csv, figure folder, run-file folder): local results if present, else docs/."""
    if (RESULTS_DIR / "summary.csv").exists():
        return RESULTS_DIR / "summary.csv", RESULTS_DIR / "plots", RESULTS_DIR
    return DOCS_DIR / "summary.csv", DOCS_DIR / "figures", DOCS_DIR / "runs"


def centralized_reference() -> dict[str, float] | None:
    """Centralized test metrics, if that baseline exists (drawn as an upper-bound line)."""
    res = load_json(RESULTS_DIR / "centralized.json") or load_json(DOCS_DIR / "runs" / "centralized.json")
    return res["test_metrics"] if res else None


@st.cache_resource
def simulation_lock() -> threading.Lock:
    """One lock shared by all browser sessions: a hosted app runs one simulation at a time."""
    return threading.Lock()


def base_layout(fig: go.Figure, title: str, y_title: str, height: int = 320) -> go.Figure:
    """Shared, quiet chart style (matches the report figures)."""
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 15}},
        template="plotly_white", height=height, margin={"l": 10, "r": 10, "t": 50, "b": 10},
        legend={"orientation": "h", "y": -0.2}, hovermode="x unified", yaxis_title=y_title,
    )
    fig.update_xaxes(showgrid=False)
    # Round axes: whole-number ticks only (no "round 1.5" on short runs).
    xs = [x for trace in fig.data if trace.x is not None for x in trace.x]
    if xs and all(isinstance(x, (int, np.integer)) for x in xs):
        fig.update_xaxes(tick0=0, dtick=1 if max(xs) <= 15 else 5)
    return fig


def partition_figure(counts: np.ndarray, title: str) -> go.Figure:
    """Stacked bars: each hospital's normal / pneumonia images."""
    fig = go.Figure()
    names = [f"H{k + 1}" for k in range(counts.shape[0])]
    for c, (cls, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        fig.add_bar(x=names, y=counts[:, c], name=cls, marker={"color": color, "line": {"color": "white", "width": 1}},
                    hovertemplate="%{x}: %{y} " + cls + "<extra></extra>")
    fig.update_layout(barmode="stack")
    return base_layout(fig, title, "training images", height=300)


def rounds_figure(rounds: list[int], acc: list[float], auc: list[float], ref: dict[str, float] | None,
                  total_rounds: int | None = None) -> go.Figure:
    """Global test accuracy and AUC per round, with the centralized upper bound."""
    fig = go.Figure()
    fig.add_scatter(x=rounds, y=acc, mode="lines+markers", name="test accuracy",
                    line={"color": METHOD_COLORS["FedAvg"], "width": 2}, marker={"size": 7})
    fig.add_scatter(x=rounds, y=auc, mode="lines+markers", name="test AUC",
                    line={"color": METHOD_COLORS["FedAvg"], "width": 2, "dash": "dash"}, marker={"size": 7, "symbol": "square"})
    if ref:
        fig.add_hline(y=ref["accuracy"], line={"color": "#191919", "dash": "dot", "width": 1},
                      annotation_text="centralized accuracy", annotation_position="bottom right")
    fig.update_yaxes(range=[0.3, 1.0])
    if total_rounds:
        fig.update_xaxes(range=[-0.5, total_rounds + 0.5])
    return base_layout(fig, "Global model on the shared test set", "score")


def per_hospital_figure(history: list[dict[str, Any]], key: str, title: str, y_title: str) -> go.Figure | None:
    """One line per hospital for a per-client metric logged by the server (e.g. train_loss, val_accuracy)."""
    hospitals = sorted({h for rec in history for h in rec["clients"]}, key=lambda s: int(s[1:]))
    fig = go.Figure()
    any_data = False
    for h in hospitals:
        xs, ys = [], []
        for rec in history:
            v = rec["clients"].get(h, {}).get(key)
            if v is not None:
                xs.append(rec["round"])
                ys.append(v)
        if ys:
            any_data = True
            fig.add_scatter(x=xs, y=ys, mode="lines", name=h,
                            line={"color": HOSPITAL_COLORS[(int(h[1:]) - 1) % len(HOSPITAL_COLORS)], "width": 2})
    return base_layout(fig, title, y_title) if any_data else None


def render_federated_result(res: dict[str, Any], key_prefix: str) -> None:
    """Everything worth showing about one finished federated run."""
    cfg = res["config"]
    hist = res["history"]
    final = res["final_round_test_metrics"]

    cols = st.columns(5)
    cols[0].metric("Test accuracy", f"{final['accuracy']:.3f}")
    cols[1].metric("Test AUC", "–" if final["auc"] is None else f"{final['auc']:.3f}")
    cols[2].metric("Recall (sensitivity)", f"{final['recall']:.3f}")
    cols[3].metric("Communication", f"{res['total_bytes'] / 1e6:.1f} MB")
    if res.get("privacy"):
        eps = res["privacy"]["epsilon"]
        cols[4].metric("Privacy ε (δ=1e-5)", "∞" if eps is None else f"{eps:.1f}")
    else:
        cols[4].metric("Runtime", f"{res['runtime_sec']:.0f} s")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(rounds_figure([h["round"] for h in hist], [h["test"]["accuracy"] for h in hist],
                                      [h["test"]["auc"] for h in hist], centralized_reference()),
                        key=f"{key_prefix}_rounds", theme=None)
    with right:
        counts = np.array(res["client_train_counts"])
        st.plotly_chart(partition_figure(counts, "Each hospital's private training data"),
                        key=f"{key_prefix}_part", theme=None)

    left, right = st.columns(2)
    loss_fig = per_hospital_figure(hist, "train_loss", "Training loss per hospital", "train loss")
    val_fig = per_hospital_figure(hist, "val_accuracy", "Global model on each hospital's validation set",
                                  "local val accuracy")
    with left:
        if loss_fig:
            st.plotly_chart(loss_fig, key=f"{key_prefix}_loss", theme=None)
        else:
            st.info("Per-hospital training loss is not released when differential privacy is on.")
    with right:
        if val_fig:
            st.plotly_chart(val_fig, key=f"{key_prefix}_val", theme=None)
        else:
            st.info("Per-hospital validation scores are not released when differential privacy is on.")

    comm = go.Figure()
    comm.add_bar(x=[h["round"] for h in hist], y=[h["bytes_cumulative"] / 1e6 for h in hist],
                 marker={"color": METHOD_COLORS["FedAvg"]}, name="cumulative MB",
                 hovertemplate="round %{x}: %{y:.1f} MB<extra></extra>")
    st.plotly_chart(base_layout(comm, f"Communication: {res['message_bytes'] / 1e3:.0f} KB per model message "
                                      "(only model weights travel, never images)", "cumulative MB", height=260),
                    key=f"{key_prefix}_comm", theme=None)

    with st.expander("Run settings"):
        st.json({"run": res["run_name"], "hospitals": cfg["partition"]["num_clients"],
                 "partition": res["partition"], "strategy": res["strategy"],
                 "rounds": cfg["federated"]["num_rounds"], "local_epochs": cfg["federated"]["local_epochs"],
                 "privacy": res.get("privacy"), "attack": res.get("attack")})


# =============================================================================
# background run management (survives Streamlit reruns)
# =============================================================================
def start_run(overrides: list[str]) -> bool:
    """Launch run_federated in a background thread; log lines go into a queue.

    Returns False (and starts nothing) if another session's simulation is running.
    """
    lock = simulation_lock()
    if not lock.acquire(blocking=False):
        return False
    q: queue.Queue[str] = queue.Queue()
    state: dict[str, Any] = {"queue": q, "result": None, "error": None, "rounds": [], "log": [],
                             "overrides": overrides, "started": time.time(), "finished": None}

    def worker() -> None:
        try:
            state["result"] = run_federated(overrides, show_progress=False, on_output=q.put)
        except Exception as exc:  # shown in the UI
            state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            state["finished"] = time.time()
            lock.release()

    thread = threading.Thread(target=worker, daemon=True)
    state["thread"] = thread
    st.session_state["run"] = state
    thread.start()
    return True


def drain(state: dict[str, Any]) -> None:
    """Move new log lines from the queue into the run state, parsing per-round results."""
    q: queue.Queue[str] = state["queue"]
    while True:
        try:
            line = q.get_nowait()
        except queue.Empty:
            return
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)  # strip terminal colours
        state["log"].append(clean)
        m = ROUND_LINE.search(clean)
        if m:
            r, total, acc, auc, _f1, _mb, total_mb = m.groups()
            state["rounds"].append({"round": int(r), "total": int(total), "acc": float(acc),
                                    "auc": float(auc) if auc != "nan" else None, "total_mb": float(total_mb)})


# =============================================================================
# page
# =============================================================================
st.title("Privacy-preserving federated learning for chest X-rays")
st.caption("Simulated hospitals jointly train a pneumonia classifier (PneumoniaMNIST) "
           "without sharing patient images. Only model weights leave a hospital.")

tab_live, tab_saved, tab_about = st.tabs(["Live simulation", "Saved results", "How it works"], key="tabs")

# ----------------------------------------------------------------- live simulation
with tab_live:
    running = "run" in st.session_state and st.session_state["run"]["thread"].is_alive()
    controls, preview = st.columns([1, 2])
    with controls:
        st.subheader("Setup")
        if HOSTED:
            st.caption("Online demo: runs are capped at 3 hospitals, 5 rounds and 1 local epoch to fit the "
                       "free hosting. The *Saved results* tab has the full study (4–5 hospitals, 30 rounds).")
        n = st.slider("Number of hospitals", *LIMITS["hospitals"], disabled=running)
        partition = st.radio("How patients are spread across hospitals", ["IID (similar mix)", "Non-IID (skewed)"],
                             index=1, horizontal=True, disabled=running)
        alpha = st.select_slider("Skew α (smaller = more uneven)", [0.1, 0.3, 0.5, 1.0, 10.0, 100.0], value=0.5,
                                 disabled=running or partition.startswith("IID"))
        strategy = st.selectbox("Aggregation strategy", list(STRATEGIES), disabled=running,
                                help="FedProx helps with skewed data; Median and Krum resist malicious hospitals.")
        mu = st.select_slider("FedProx μ", [0.01, 0.1, 1.0], value=0.1, disabled=running or strategy != "FedProx")
        rounds = st.slider("Rounds", *LIMITS["rounds"], disabled=running)
        lo, hi, default = LIMITS["epochs"]
        if lo == hi:  # a slider needs min < max
            epochs = lo
            st.markdown(f"Local epochs per round: **{lo}**")
        else:
            epochs = st.slider("Local epochs per round", lo, hi, default, disabled=running)

        dp = st.toggle("Differential privacy", value=False, disabled=running)
        sigma = st.select_slider("Noise multiplier σ", [0.1, 0.3, 0.5, 1.0, 2.0, 3.0], value=0.3,
                                 disabled=running or not dp)
        clip = st.select_slider("Clipping norm C", [0.1, 0.25, 0.5, 1.0], value=0.5, disabled=running or not dp)
        if dp:
            st.caption(f"Privacy budget after {rounds} rounds: **ε = {gaussian_epsilon(sigma, rounds, 1e-5):.1f}** "
                       f"(δ = 1e-5; smaller ε = stronger privacy).")

        attack = st.toggle("Malicious hospital (H1)", value=False, disabled=running)
        attack_type = st.radio("Attack", ["Scaled update", "Label flip"], horizontal=True,
                               disabled=running or not attack)

        overrides = [
            f"partition.num_clients={n}",
            "partition.mode=iid" if partition.startswith("IID") else "partition.mode=dirichlet",
            f"partition.alpha={alpha}",
            f"federated.strategy={STRATEGIES[strategy]}", f"fedprox.proximal_mu={mu}",
            f"federated.num_rounds={rounds}", f"federated.local_epochs={epochs}",
            f"privacy.enabled={str(dp).lower()}", f"privacy.noise_multiplier={sigma}", f"privacy.clipping_norm={clip}",
            f"attack.enabled={str(attack).lower()}",
            f"attack.type={'scale' if attack_type == 'Scaled update' else 'label_flip'}",
            f"paths.results_dir={DASHBOARD_RESULTS}",
        ] + (["runtime.ray_num_cpus=1"] if HOSTED else [])  # one hospital at a time: fits small hosts
        if st.button("Run simulation", type="primary", disabled=running, width="stretch"):
            if start_run(overrides):
                st.rerun()
            st.warning("Another visitor's simulation is running. Please try again in a minute or two.")
        if strategy == "Krum" and attack and n < 5:
            st.warning("Krum's guarantee needs at least 5 hospitals for one attacker (n ≥ 2f + 3).")

    with preview:
        cfg = apply_overrides(load_config(), overrides)
        try:
            labels = train_labels()
        except subprocess.CalledProcessError:
            st.error("Could not download the PneumoniaMNIST dataset (needed on first start). "
                     "Check the internet connection, then reload the page.")
            st.stop()
        counts = partition_counts(labels, partition_data(labels, cfg), 2)
        st.plotly_chart(partition_figure(counts, "Preview: each hospital's private training data"),
                        key="preview_part", theme=None)
        st.caption("Each hospital keeps its own images. In every round it trains locally and sends back only its "
                   "updated model weights; the server averages them into the next global model.")

    # Filled in at the very end of the script, so the other tabs render first
    # while a simulation is running.
    live_area = st.container()

# ------------------------------------------------------------------ saved results
with tab_saved:
    summary, figure_dir, runs_dir = saved_study()
    if summary.exists():
        st.subheader("Summary of all experiments")
        df = pd.read_csv(summary)
        df = df.drop(columns=["group"], errors="ignore")
        if "notes" in df:
            df["notes"] = df["notes"].fillna("")
        # Format as text so missing values (e.g. no epsilon without DP) show as a dash, not "None".
        fmt = {c: "{:.3f}" for c in ("accuracy", "precision", "recall", "f1", "auc")}
        fmt.update({c: "{:.1f}" for c in ("epsilon", "communication_MB", "runtime_s")})
        fmt.update({c: "{:.0f}" for c in ("hospitals", "rounds")})
        for col, pattern in fmt.items():
            if col in df:
                df[col] = df[col].map(lambda v, p=pattern: "–" if pd.isna(v) else
                                      ("∞" if v == float("inf") else p.format(v)))
        st.dataframe(df, hide_index=True)
    else:
        st.info("No summary yet. Run `python experiments/run_all.py` (or `--quick`) to create it.")

    figs = sorted(figure_dir.glob("fig*.png"))
    if figs:
        st.subheader("Report figures")
        choice = st.selectbox("Figure", figs, format_func=lambda p: p.stem.replace("_", " "))
        st.image(str(choice), width="stretch")

    st.subheader("Explore a saved run")
    # The saved study plus any runs started from this dashboard.
    roots = {runs_dir, RESULTS_DIR}
    files = sorted({p for root in roots if root.exists() for p in root.rglob("*.json")
                    if ".runs" not in p.parts and p.name.startswith(("federated_", "local_only_", "centralized"))})
    if files:
        pick = st.selectbox("Results file", files,
                            format_func=lambda p: str(p.relative_to(resolve_path("."))))
        res = load_json(pick)
        if res is None:
            st.error("Could not read this file.")
        elif res.get("mode") == "federated":
            render_federated_result(res, "saved")
        elif res.get("mode") == "local_only":
            st.markdown("**Local-only baseline:** each hospital trains alone; every model is tested on the shared test set.")
            rows = [{"hospital": c["client"], "train images": c["num_train"],
                     **{k: c["test_metrics"][k] for k in ("accuracy", "recall", "auc")}} for c in res["clients"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.plotly_chart(partition_figure(np.array([c["train_class_counts"] for c in res["clients"]]),
                                             "Hospital training data"), key="saved_local_part", theme=None)
        elif res.get("mode") == "centralized":
            st.markdown("**Centralized baseline:** all data pooled (the upper bound).")
            st.json(res["test_metrics"])
    else:
        st.info("No saved runs found in results/.")

# -------------------------------------------------------------------- how it works
with tab_about:
    st.markdown("""
### Federated learning in one paragraph
Hospitals cannot share chest X-rays (patient privacy, GDPR/HIPAA). In **federated
learning** the *model* travels instead of the data: the server sends the current
model to every hospital, each hospital trains it on its own images for a few
epochs, and sends back only the **updated weights**. The server combines them
(FedAvg = weighted average) into a better global model, and the loop repeats.

### Where "no patient data leaves the hospital" is enforced
`src/fl_common.py → assert_parameters_only()` checks every message a hospital sends.
It accepts only (1) weights whose names and shapes exactly match the model and
(2) a short whitelist of summary numbers. Anything else raises `PermissionError`
before the message is sent. It is called at the two `PRIVACY BOUNDARY` comments in
`src/fl_client.py`.

### Extra protection and robustness
* **Differential privacy:** each hospital clips its update, the server adds
  Gaussian noise, and ε measures how much any one hospital (or patient) can
  influence the model. With few hospitals, strong privacy costs a lot of accuracy.
* **FedProx:** keeps each hospital's model close to the global one, which helps
  when hospitals see very different patients (non-IID data).
* **Median / Krum:** robust aggregation that ignores a malicious hospital's
  poisoned update.
""")


# ----------------------------------------------- progress of the current / last run
# (at the end of the script so the "Saved results" and "How it works" tabs are
#  already drawn while we wait for training rounds)
with live_area:
    if "run" in st.session_state:
        state = st.session_state["run"]
        st.divider()
        status = st.empty()
        chart = st.empty()
        log_box = st.expander("Flower log", expanded=False)
        drawn = 0  # rounds already on the chart; redraw only when a new round arrives
        while True:
            drain(state)
            rs = state["rounds"]
            total = rs[0]["total"] if rs else None
            if len(rs) > drawn:
                drawn = len(rs)
                # Each element key must be unique within one script run, so the key
                # carries the number of rounds drawn (strictly increasing here).
                chart.plotly_chart(rounds_figure([r["round"] for r in rs], [r["acc"] for r in rs],
                                                 [r["auc"] for r in rs], centralized_reference(), total),
                                   key=f"live_rounds_{drawn}", theme=None)
            alive = state["thread"].is_alive()
            elapsed = (state["finished"] or time.time()) - state["started"]
            if alive:
                done = max((r["round"] for r in rs), default=0)
                status.info(f"Running... round {done}/{total or '?'} - {elapsed:.0f} s elapsed "
                            "(the first run starts Flower in the background and can take a minute)")
                time.sleep(1.0)
                continue
            break
        if not state.get("redrawn"):
            # The controls above were drawn disabled while the run was going;
            # one more script run redraws them enabled (and lands here again).
            state["redrawn"] = True
            st.rerun()
        log_box.code("\n".join(state["log"][-200:]) or "(no output)")
        if state["error"]:
            status.error(f"Run failed: {state['error']}")
        elif state["result"]:
            status.success(f"Finished {state['result']['run_name']} in {elapsed:.0f} s.")
            chart.empty()
            render_federated_result(state["result"], "live")

