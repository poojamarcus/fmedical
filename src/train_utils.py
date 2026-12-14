"""Training and evaluation routines shared by ALL modes (centralized, local-only, federated).

Using exactly the same train/evaluate code everywhere guarantees the comparison
between approaches is fair: the only thing that changes is *where the data is*
and *how models are combined*.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Create the optimizer named in ``cfg['training']['optimizer']``."""
    tcfg = cfg["training"]
    name = tcfg["optimizer"].lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=tcfg["lr"], momentum=tcfg["momentum"], weight_decay=tcfg["weight_decay"]
        )
    raise ValueError(f"Unknown optimizer: {name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    desc: str = "train",
    show_progress: bool = True,
    regularizer: Callable[[], torch.Tensor] | None = None,
    target_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> float:
    """Train for one pass over ``loader``.

    Args:
        model: Model to train (updated in place).
        loader: Training data.
        optimizer: Optimizer bound to ``model``'s parameters.
        criterion: Loss function.
        device: Device to run on.
        desc: Label for the progress bar.
        show_progress: Display a tqdm progress bar.
        regularizer: Optional extra loss term added every step (FedProx's proximal term).
        target_transform: Optional change to the labels before the loss
            (used only to simulate a label-flipping attacker).

    Returns:
        Mean training loss over all samples (without the regularizer).
    """
    model.train()
    total_loss, total_n = 0.0, 0
    for images, labels in tqdm(loader, desc=desc, leave=False, disable=not show_progress):
        images, labels = images.to(device), labels.to(device)
        if target_transform is not None:
            labels = target_transform(labels)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        total = loss + regularizer() if regularizer is not None else loss
        total.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total_n += labels.size(0)
    return total_loss / max(total_n, 1)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Run the model on ``loader``.

    Returns:
        ``(y_true, p_pos)``: true labels and predicted probability of the positive
        class (pneumonia) for every sample.
    """
    model.eval()
    ys, ps = [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1)[:, 1]
        ys.append(labels.numpy())
        ps.append(probs.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def compute_metrics(y_true: np.ndarray, p_pos: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Binary classification metrics.

    * accuracy  – fraction correct
    * precision – of the X-rays flagged as pneumonia, how many really are
    * recall    – of the real pneumonia cases, how many we caught (sensitivity;
                  the most important number clinically – a missed case is costly)
    * f1        – harmonic mean of precision and recall
    * auc       – ROC-AUC, threshold-independent ranking quality

    Args:
        y_true: True labels (0/1).
        p_pos: Predicted probability of class 1.
        threshold: Probability above which we predict class 1.
    """
    y_pred = (p_pos >= threshold).astype(int)
    # AUC is undefined if only one class is present (can happen on tiny client sets).
    auc = roc_auc_score(y_true, p_pos) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(auc),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Evaluate a model: all metrics from :func:`compute_metrics` plus mean cross-entropy loss.

    The reported loss is *unweighted* cross-entropy, so it is comparable across
    modes and clients regardless of the class weights used during training.
    """
    y_true, p_pos = predict(model, loader, device)
    metrics = compute_metrics(y_true, p_pos, threshold)
    # Loss from the stored probabilities (avoids a second forward pass).
    probs = np.clip(np.stack([1 - p_pos, p_pos], axis=1), 1e-7, 1.0)
    metrics["loss"] = float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))
    return metrics


def _selection_score(val_metrics: dict[str, float], select_on: str) -> float:
    """Higher-is-better score used to pick the best epoch.

    Falls back to (negative) loss when the chosen metric is undefined. This
    happens with AUC on a small hospital validation set that contains only one
    class, which is common with strongly non-IID partitions.
    """
    score = val_metrics[select_on]
    if select_on == "loss" or np.isnan(score):
        return -val_metrics["loss"]
    return score


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    cfg: dict[str, Any],
    device: torch.device,
    epochs: int,
    criterion: nn.Module,
    label: str = "",
    show_progress: bool = True,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train for ``epochs`` epochs, keeping the weights that score best on validation.

    Selecting the checkpoint on the *validation* set (never the test set) is what
    keeps the final test numbers honest.

    Args:
        model: Model to train.
        train_loader: Training data.
        val_loader: Validation data used for model selection (``None`` = keep last epoch).
        cfg: Full config dict.
        device: Device to run on.
        epochs: Number of epochs.
        criterion: Training loss.
        label: Prefix for log lines.
        show_progress: Show tqdm bars / per-epoch log lines.

    Returns:
        ``(best_model, history)`` where history holds one dict per epoch.
    """
    model.to(device)
    optimizer = build_optimizer(model, cfg)
    threshold = cfg["evaluation"]["decision_threshold"]
    select_on = cfg["evaluation"]["select_best_on"]

    history: list[dict[str, float]] = []
    best_score, best_state = -float("inf"), copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            desc=f"{label} epoch {epoch}/{epochs}", show_progress=show_progress,
        )
        record: dict[str, float] = {"epoch": epoch, "train_loss": train_loss}
        if val_loader is not None:
            val = evaluate(model, val_loader, device, threshold=threshold)
            record.update({f"val_{k}": v for k, v in val.items()})
            score = _selection_score(val, select_on)
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(model.state_dict())
                record["best"] = True
        history.append(record)
        if show_progress:
            msg = f"{label} epoch {epoch:>2}/{epochs} | train_loss {train_loss:.4f}"
            if val_loader is not None:
                msg += (
                    f" | val_loss {record['val_loss']:.4f} | val_acc {record['val_accuracy']:.4f}"
                    f" | val_auc {record['val_auc']:.4f}{'  *best*' if record.get('best') else ''}"
                )
            print(msg)

    if val_loader is not None:
        model.load_state_dict(best_state)
    return model, history
