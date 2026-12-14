"""Dataset loading for PneumoniaMNIST.

Loads the official train / val / test splits and builds each hospital's
datasets. The partitioning itself lives in ``src.partition`` (NumPy only) and is
re-exported here.

PneumoniaMNIST (from the MedMNIST v2 benchmark) contains pediatric chest X-rays
labelled 0 = normal, 1 = pneumonia. Official split sizes: 4708 train,
524 val, 624 test. Images are available at 28, 64, 128 and 224 pixels.
"""

from __future__ import annotations

from typing import Any

import medmnist
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.partition import (CLASS_NAMES, partition_counts, partition_data, partition_dirichlet,  # noqa: F401
                           partition_iid, partition_tag, split_like)
from src.utils import make_generator, resolve_path
SUPPORTED_SIZES: tuple[int, ...] = (28, 64, 128, 224)


def build_transforms(cfg: dict[str, Any], train: bool) -> transforms.Compose:
    """Image transforms. Augmentation is applied to training data only.

    Args:
        cfg: Full config dict.
        train: Whether these transforms are for the training split.
    """
    dcfg = cfg["data"]
    steps: list[Any] = []
    if train and dcfg["augment"]:
        # Mild rotation only: X-rays have a fixed orientation, so flips would be unrealistic
        # (the heart is on the left).
        steps.append(transforms.RandomRotation(dcfg["aug_rotation_deg"]))
    steps += [
        transforms.ToTensor(),  # PIL [0,255] -> float tensor [0,1], shape (1, H, W)
        transforms.Normalize(mean=[dcfg["normalize_mean"]], std=[dcfg["normalize_std"]]),
    ]
    return transforms.Compose(steps)


class _LabelSqueeze(Dataset):
    """Wraps a MedMNIST dataset so labels are plain ints (MedMNIST returns shape-(1,) arrays)."""

    def __init__(self, base: Dataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img, label = self.base[idx]
        return img, int(np.asarray(label).reshape(-1)[0])


def load_split(cfg: dict[str, Any], split: str, train_transforms: bool | None = None) -> Dataset:
    """Load one official split ('train', 'val' or 'test'), downloading it on first use.

    Args:
        cfg: Full config dict.
        split: Which official split to load.
        train_transforms: Use training-time augmentation. Defaults to ``split == 'train'``.

    Returns:
        A Dataset yielding ``(image_tensor, int_label)`` pairs.
    """
    dcfg = cfg["data"]
    size = int(dcfg["image_size"])
    if size not in SUPPORTED_SIZES:
        raise ValueError(f"data.image_size must be one of {SUPPORTED_SIZES}, got {size}")

    info = medmnist.INFO[dcfg["dataset"]]
    dataset_cls = getattr(medmnist, info["python_class"])
    root = resolve_path(cfg["paths"]["data_dir"])
    root.mkdir(parents=True, exist_ok=True)

    use_train_tf = (split == "train") if train_transforms is None else train_transforms
    base = dataset_cls(
        split=split,
        transform=build_transforms(cfg, train=use_train_tf),
        download=True,
        root=str(root),
        size=size,
    )
    return _LabelSqueeze(base)


def get_labels(dataset: Dataset) -> np.ndarray:
    """Return all labels of a (wrapped) MedMNIST dataset as a 1-D int array, without loading images."""
    base = dataset.base if isinstance(dataset, _LabelSqueeze) else dataset
    return np.asarray(base.labels).reshape(-1).astype(int)


def make_loader(dataset: Dataset, cfg: dict[str, Any], shuffle: bool, seed_offset: int = 0) -> DataLoader:
    """Create a DataLoader with a seeded shuffle so batch order is reproducible.

    Args:
        dataset: The dataset to wrap.
        cfg: Full config dict.
        shuffle: Shuffle each epoch (True for training).
        seed_offset: Added to the global seed, so different clients get different
            (but still reproducible) shuffles.
    """
    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["data"]["num_workers"],
        generator=make_generator(cfg["seed"] + seed_offset),
    )


def class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights: w_c = N / (K * n_c).

    The training set is ~74% pneumonia. Without weighting, a model can score
    high accuracy just by favouring the majority class; weighting balances the loss.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0  # avoid division by zero for a client missing a class
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def describe_split(name: str, labels: np.ndarray) -> str:
    """One-line human-readable summary of a split's class balance."""
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    parts = ", ".join(f"{c}={n} ({n / len(labels):.0%})" for c, n in zip(CLASS_NAMES, counts))
    return f"{name:<5} n={len(labels):>5} | {parts}"


def build_client_datasets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Create every hospital's local train and val datasets, plus the shared global test set.

    Returns a dict with:
        ``train``  – list of per-hospital training Subsets
        ``val``    – list of per-hospital validation Subsets
        ``test``   – the global test set (same for everyone, used only for reporting)
        ``train_parts`` / ``val_parts`` – the index arrays
        ``train_labels`` / ``val_labels`` – the full label arrays
    """
    from torch.utils.data import Subset  # local import keeps the top of the file focused on Phase 1

    train_full, val_full, test = (load_split(cfg, s) for s in ("train", "val", "test"))
    train_labels, val_labels = get_labels(train_full), get_labels(val_full)
    train_parts = partition_data(train_labels, cfg)
    # Separate RNG stream (seed + 1) so changing the val split never changes the train split.
    val_parts = split_like(val_labels, train_parts, train_labels, np.random.default_rng(cfg["seed"] + 1))
    return {
        "train": [Subset(train_full, p.tolist()) for p in train_parts],
        "val": [Subset(val_full, p.tolist()) for p in val_parts],
        "test": test,
        "train_parts": train_parts,
        "val_parts": val_parts,
        "train_labels": train_labels,
        "val_labels": val_labels,
    }


def format_partition_table(counts: np.ndarray, title: str = "") -> str:
    """Pretty text table of per-hospital class counts (for the terminal / logs)."""
    lines = [title] if title else []
    header = f"{'hospital':<10}" + "".join(f"{c:>11}" for c in CLASS_NAMES) + f"{'total':>8}{'% pneu':>8}"
    lines += [header, "-" * len(header)]
    for k, row in enumerate(counts):
        total = row.sum()
        lines.append(f"{'H' + str(k + 1):<10}" + "".join(f"{v:>11}" for v in row)
                     + f"{total:>8}{row[1] / max(total, 1):>8.0%}")
    return "\n".join(lines)
