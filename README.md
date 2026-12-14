# Privacy-Preserving Federated Learning for Medical Image Classification

Final-year project. Several simulated hospitals train a pneumonia classifier on
chest X-rays (PneumoniaMNIST) **together, without any hospital sharing its
patients' images**. The project compares three settings:

* **local-only**: each hospital trains alone;
* **federated learning**: FedAvg and FedProx, built with [Flower](https://flower.ai);
* **centralized**: all data pooled in one place, which is the upper bound.

It then adds differential privacy and a malicious hospital, defended with
robust aggregation. A Streamlit dashboard lets you run small simulations live.

---

## 1. What is federated learning?

In ordinary (centralized) deep learning, all training data is copied to one
server. Hospitals often cannot do that: patient images are sensitive and
protected by regulation (HIPAA, GDPR), and pooling them creates a single point
of failure.

**Federated learning (FL)** turns this around: *the model travels, the data
stays*. Each round works like this:

1. The server sends the current **global model** (its weights) to every hospital.
2. Each hospital trains that model for a few epochs **on its own images**.
3. Each hospital sends back **only the updated weights**, never images or labels.
4. The server combines the updates into a new global model. **FedAvg** uses an
   average weighted by each hospital's number of images.

After enough rounds the global model has learned from everyone's data, although
nobody ever saw anybody else's data.

Two problems make this harder in practice. This project measures both.

* **Non-IID data.** Hospitals see different patient mixes; for example, one is a
  pneumonia referral centre and another a general clinic. Their local updates
  pull the model in different directions. **FedProx** adds a penalty
  `(μ/2)·‖w − w_global‖²` that keeps each hospital close to the global model.
* **Weights can still leak information.** Model updates can reveal facts about
  the training images (membership-inference and reconstruction attacks).
  **Differential privacy (DP)** clips each update and adds calibrated Gaussian
  noise, which gives a formal bound (ε, δ) on what can be learned about any one
  hospital, and therefore about any one patient.

A third problem is **trust**: a compromised hospital can send poisoned updates.
**Robust aggregation** (coordinate-wise median, Krum) limits the damage it can do.

## 2. Architecture

```mermaid
flowchart LR
    subgraph H1["Hospital 1 (ClientApp)"]
        D1[("Private X-rays<br/>train / val split")] --> T1["Local training<br/>(+ FedProx term)"]
        T1 --> G1{{"Privacy guard<br/>assert_parameters_only"}}
    end
    subgraph H2["Hospital 2 … N (ClientApp)"]
        D2[("Private X-rays")] --> T2["Local training"]
        T2 --> G2{{"Privacy guard"}}
    end
    subgraph S["Server (ServerApp)"]
        A["Strategy<br/>FedAvg · FedProx · Median · Krum"]
        DP["DP wrapper<br/>clip check + Gaussian noise"]
        E["Global evaluation<br/>on the shared test set"]
        L[("results/*.json<br/>per-round metrics,<br/>bytes sent")]
        A --> E --> L
    end
    S -- "global weights" --> T1
    S -- "global weights" --> T2
    G1 -- "weights + counts only" --> DP
    G2 -- "weights + counts only" --> DP
    DP --> A
    L --> R["experiments/run_all.py<br/>figures + summary table"]
    L --> UI["dashboard/app.py<br/>(Streamlit)"]
```

Simulation uses Flower 1.46's Message API (`ClientApp` / `ServerApp`, launched
with `flwr run`). Each hospital is a virtual SuperNode. It rebuilds **only its
own** slice of the data from the shared seeded partition, so images never pass
between Python objects belonging to different hospitals or the server.

### Where "no patient data leaves a hospital" is enforced

| Location | What it does |
|---|---|
| `src/fl_common.py` `assert_parameters_only` (the comment block above it, around line 91) | Before any reply is sent, checks that it contains **exactly** (a) one ArrayRecord whose tensor names and shapes match the model, and (b) one MetricRecord with whitelisted scalar keys (`ALLOWED_METRIC_KEYS`). Anything else, such as images, labels or extra records, raises `PermissionError` and the reply is never sent. |
| `src/fl_client.py`, the two `# PRIVACY BOUNDARY` comments | The training and evaluation replies pass through that guard. |
| `src/fl_client.py` `_local_data` | Each hospital loads only its own indices; the server never loads hospital data. |
| `src/fl_server.py` | The server evaluates the global model only on the **public test split**. |
| Under DP (`src/privacy.py`) | Hospitals also withhold train loss, update norm and validation scores, because these are not noised. |
| `tests/test_federated.py` | Tests that the guard rejects smuggled data, wrong shapes and extra keys. |

## 3. Setup

Requirements: Python 3.10+ and about 2 GB of disk for PyTorch. A CPU is enough.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset (about 4 MB at 28×28) downloads automatically to `data/` on first use.
**All settings live in `config/default.yaml`.** Any value can be overridden from
the command line with `--set key=value` (dotted keys). Put all overrides after a
single `--set`, e.g. `--set a=1 b=2`.

**Colab:** clone or upload the folder, run `pip install -r requirements.txt`,
then run the same commands with a leading `!`. The dashboard needs a tunnel and
is easiest to run locally.

## 4. How to run each part

### Centralized baseline (upper bound)

```bash
python -m src.centralized                                   # ~30 s on CPU
python -m src.centralized --set data.image_size=64          # 28 | 64 | 128 (bigger = slower)
```

### Hospital partitions and the local-only baseline

```bash
python -m src.partition_report                              # tables + figures of the splits
python -m src.local_only                                    # non-IID (Dirichlet α=0.5, 4 hospitals)
python -m src.local_only --set partition.mode=iid
python -m src.local_only --set partition.alpha=0.1 partition.num_clients=5 partition.unequal_sizes=true
```

| Setting (`partition:`) | Meaning |
|---|---|
| `mode: iid` | random split; every hospital has the global class mix |
| `mode: dirichlet`, `alpha` | label skew: per-class proportions ~ Dirichlet(α). 0.1 = extreme, 100 ≈ IID |
| `unequal_sizes: true` | hospitals also differ in size |

With equal sizes (the default), sizes are equalised by iterative proportional
fitting, so the experiments isolate label skew from size skew. Each hospital's
validation set has the same class mix as its training data.

### Federated learning (FedAvg, FedProx, DP, attacks)

```bash
python -m src.run_federated                                                   # FedAvg, non-IID, 30 rounds × 2 local epochs (~2.5 min)
python -m src.run_federated --set partition.mode=iid
python -m src.run_federated --set federated.strategy=fedprox fedprox.proximal_mu=0.1
python -m src.run_federated --set privacy.enabled=true privacy.noise_multiplier=1.0 privacy.clipping_norm=0.5
python -m src.run_federated --set partition.mode=iid partition.num_clients=5 attack.enabled=true attack.type=scale federated.strategy=krum
```

Strategies: `fedavg`, `fedprox`, `median`, `krum`. Attacks (hospital H1): `label_flip`
(trains on flipped labels) or `scale` (sends `global + (−5)·update`). Krum needs
n ≥ 2f + 3 hospitals, so use 5 hospitals for one attacker.

The first run starts a background Flower SuperLink on port 39091; later runs
reuse it. Its log is in `~/.flwr/local-superlink/superlink.log`. Each run writes
`results/federated_<name>.json` with per-round global test metrics, each
hospital's train loss and local validation metrics, and the bytes sent per round.

| Feature | Code | Built on |
|---|---|---|
| FedAvg / FedProx | `fl_server.py` (`TrackedFedAvg`, `TrackedFedProx`), proximal term in `fl_client.train` | Flower `FedAvg`, `FedProx` |
| Median / Krum | `TrackedFedMedian`, `TrackedKrum` | Flower `FedMedian`, `Krum` |
| Differential privacy | `src/privacy.py`, DP wrapper in `fl_server.build_strategy` | Flower `DifferentialPrivacyClientSideFixedClipping` + `fixedclipping_mod` |
| Attacks | `fl_client.train` | none |

### All experiments, figures and the summary table

```bash
python experiments/run_all.py --quick        # smoke test: 7 runs × 2 rounds, ~4 min -> results/quick/
python experiments/run_all.py                # full study: 24 runs, ~70 min on a 4-core CPU
python experiments/run_all.py --report-only  # rebuild figures + tables from saved results (seconds)
python experiments/run_all.py --groups dp    # one group: baselines | fedavg | fedprox | dp | attack
python experiments/run_all.py --list         # show the plan and what is already done
```

Finished runs are skipped when they were produced with the same training config.
The full study writes `results/summary.{csv,md}` and `results/plots/fig1…fig5.png`,
and copies the figures and table to `docs/` (tracked; `results/` is git-ignored).

### Dashboard

```bash
streamlit run dashboard/app.py
```

* **Live simulation**: choose the number of hospitals (2–8), IID or non-IID (α),
  the strategy, rounds, local epochs, DP (σ, C, with ε shown live) and an
  optional malicious hospital. Then press *Run simulation*. Test accuracy and AUC
  update every round. Afterwards it shows per-hospital training loss and
  validation accuracy, the data split, and the cumulative communication.
  With the defaults (4 hospitals, 10 rounds, 1 epoch) a run takes about 1 minute.
  Live runs are saved under `results/dashboard/`.
* **Saved results**: the summary table, the five report figures, and any saved
  run file (federated, local-only or centralized).
* **How it works**: a short explanation for a non-technical audience.

Only one live simulation runs at a time, even with several visitors. When the
local `results/` folder has no summary (a fresh clone or a hosted copy), the
*Saved results* tab reads the published copy in `docs/`.

### Put the dashboard online (Streamlit Community Cloud, free)

The repository is ready for [Streamlit Community Cloud](https://share.streamlit.io):

1. Sign in at https://share.streamlit.io with your GitHub account and allow it to
   read your repositories.
2. Click **Create app**, then **Deploy a public app from GitHub**, and fill in:
   repository `poojamarcus/fmedical`, branch `main`, main file path
   `dashboard/app.py`, and an app URL of your choice.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Click **Deploy**. The first build installs PyTorch and Flower, which takes
   about 5–10 minutes. The first page load then downloads the dataset (4 MB).

Streamlit Cloud installs `dashboard/requirements.txt` (the file next to the app):
CPU-only PyTorch and the exact tested versions. The free hosts are small (about 1
CPU and 2.7 GB of memory), so the app detects them and **caps live runs at 3
hospitals, 5 rounds and 1 local epoch**, with one hospital training at a time.
In a test under those limits, a run needed about 2.3 GB of memory and took about
a minute. Set the environment variable `FLM_HOSTED=1` to get the same limits
anywhere, or `FLM_HOSTED=0` to lift them. The *Saved results* tab always shows
the full study.

Other options: the `Dockerfile` in the project root runs the full, uncapped app
anywhere Docker runs (`docker build -t fl-medical .`, then
`docker run -p 7860:7860 fl-medical`). `deploy/huggingface/` holds a Hugging
Face Space set-up, but Docker Spaces now need a Hugging Face PRO subscription.

### Tests

```bash
pytest -q                 # 53 tests, including one real Flower round (~30 s)
pytest -q -m "not slow"   # skip the Flower simulation test
```

They cover partitioning (no overlap, every sample used, sizes, determinism),
the model forward pass, the privacy guard, the ε accounting, one real FL round,
the experiment plan and caching, and a dashboard render (local and hosted mode).

## 5. Results

PneumoniaMNIST 28×28, a small CNN (93k parameters, GroupNorm), seed 42,
4 hospitals unless stated, and 30 rounds × 2 local epochs. Metrics are on the
official test set (624 images, 62.5 % pneumonia, so always predicting
"pneumonia" scores 0.625). Federated rows report the **final** round.

| Experiment | Accuracy | AUC | ε | Communication |
|---|---:|---:|---:|---:|
| Centralized (upper bound) | **0.899** | **0.961** | – | – |
| Local-only, IID (mean of 4) | 0.886 | 0.956 | – | – |
| Local-only, non-IID α=0.5 (mean; worst hospital 0.625) | 0.817 | 0.799 | – | – |
| FedAvg, IID | 0.881 | 0.959 | – | 134.6 MB |
| FedAvg, non-IID α=0.5 | 0.837 | 0.954 | – | 134.6 MB |
| FedProx μ=0.1, non-IID α=0.5 | 0.891 | 0.959 | – | 134.6 MB |
| FedProx μ=1, non-IID α=0.5 | **0.899** | **0.962** | – | 134.6 MB |
| FedAvg, extreme non-IID α=0.1 | 0.655 | 0.919 | – | 134.6 MB |
| FedProx μ=0.1, extreme non-IID α=0.1 | 0.817 | 0.943 | – | 134.6 MB |
| FedAvg + DP σ=0.3, C=0.5 | 0.848 | 0.916 | 255 | 89.8 MB |
| FedAvg + DP σ=1 | 0.601 | 0.611 | 41.3 | 89.8 MB |
| FedAvg + DP σ=3 | 0.625 | 0.500 | 10.4 | 89.8 MB |

Attack on one of 5 IID hospitals (test accuracy):

| Aggregation | No attack | Label flip | Scaled update (×−5) |
|---|---:|---:|---:|
| FedAvg | 0.885 | 0.755 | 0.625 (AUC 0.47) |
| Median | 0.888 | 0.891 | 0.880 |
| Krum | 0.878 | 0.878 | 0.878 |

The full table, with precision, recall, F1 and runtimes, is in [`docs/summary.md`](docs/summary.md).

| | |
|---|---|
| ![Accuracy vs rounds](docs/figures/fig1_accuracy_vs_rounds.png) | ![Method comparison](docs/figures/fig2_method_comparison.png) |
| ![Privacy vs accuracy](docs/figures/fig3_privacy_vs_accuracy.png) | ![Attack vs defence](docs/figures/fig4_attack_vs_defense.png) |

![Client distributions](docs/figures/fig5_client_distribution_heatmap.png)

**Takeaways**

1. **Federation helps most where hospitals are skewed.** On non-IID data,
   local-only models average AUC 0.80, and the worst hospital only predicts
   "pneumonia". FedAvg reaches AUC 0.95 without moving any images.
2. **FedProx closes the non-IID gap.** With μ=1 it matches the centralized model
   (0.899 / 0.962). At α=0.1, FedAvg's accuracy collapses to 0.655, while
   FedProx μ=0.1 keeps 0.817.
3. **Differential privacy has a steep cost at this scale.** With only 4
   hospitals the noise is averaged over very few updates. Useful accuracy
   survives only at ε in the hundreds, which is a weak formal guarantee. At
   ε ≈ 10–40 the model degrades to near chance. Real deployments use many more
   clients, client subsampling and larger models.
4. **A single attacker breaks FedAvg; robust aggregation fixes it.** A scaled
   update drives FedAvg to chance level. Median and Krum stay within 0.01 of the
   clean model. Krum ignored the attacker in every round, so its two attack
   results are identical.
5. **Communication** is 374 KB per model message, so a 30-round run with 4
   hospitals moves 135 MB in total. DP runs move less because local evaluation
   is switched off.

## 6. Privacy design and its limits

* **What is protected:** raw images and labels never leave a hospital. This is
  enforced in code (section 2) and tested.
* **What is still exposed without DP:** model updates. A curious server could
  attempt gradient-inversion or membership-inference attacks on them. This is
  the motivation for DP.
* **The DP guarantee here:** *central* DP with client-side clipping. Each
  hospital clips its update to norm C (Flower `fixedclipping_mod`), and the
  server adds Gaussian noise with std σ·C/n to the average. ε is computed with
  Rényi DP over T rounds without subsampling (`src/privacy.py`; a test checks it
  against Google's `dp-accounting` when that is installed). The guarantee is
  **hospital-level** (ε, δ)-DP, which also covers each individual patient. The
  server is trusted to add the noise; it still sees the individual clipped
  updates. Local DP or secure aggregation would remove that trust.

## 7. Limitations

* Simulated hospitals: one public dataset split artificially; skew is label-only
  (no scanner or demographic shift).
* Small images (28×28) and a small CNN, chosen to fit a laptop CPU. 64 and 128 px
  work but are slower.
* One seed per experiment. Differences of about 0.01 are within run-to-run noise
  and should not be over-interpreted.
* Final-round metrics are reported because choosing a round on the hospitals'
  skewed validation sets is unreliable and is impossible under DP.

## 8. Project structure

```
config/default.yaml      all settings (no magic numbers in code)
src/
  data.py                dataset loading and each hospital's datasets
  partition.py           IID / Dirichlet partitioning (NumPy only)
  model.py               SmallCNN
  train_utils.py         training loop, metrics
  centralized.py         centralized baseline
  local_only.py          local-only baseline
  partition_report.py    partition tables + plots
  fl_common.py           shared FL helpers + PRIVACY GUARD
  fl_client.py           Flower ClientApp (one hospital)
  fl_server.py           Flower ServerApp, strategies, tracking
  privacy.py             DP client mod + epsilon accounting
  run_federated.py       launches `flwr run`
  naming.py              result-file names for runs
  experiment_plan.py     the 24 experiments
  report.py, plots.py    figures + summary tables
experiments/run_all.py   run everything + build the report
dashboard/app.py         Streamlit dashboard
dashboard/requirements.txt  pinned dependencies for Streamlit Community Cloud
docs/                    final figures, summary table and run files (copied by the report)
Dockerfile               container for the dashboard
deploy/huggingface/      Hugging Face Space set-up (needs PRO)
tests/                   pytest suite
results/                 all outputs (git-ignored)
```

## References

* McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
* Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020.
* Hsu et al., *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification*, 2019.
* McMahan et al., *Learning Differentially Private Recurrent Language Models*, ICLR 2018.
* Mironov, *Rényi Differential Privacy*, CSF 2017.
* Blanchard et al., *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent* (Krum), NeurIPS 2017.
* Yin et al., *Byzantine-Robust Distributed Learning* (coordinate-wise median), ICML 2018.
* Yang et al., *MedMNIST v2*, Scientific Data 2023.
* Beutel et al., *Flower: A Friendly Federated Learning Framework*, 2020.
