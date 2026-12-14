"""Dataset loading for PneumoniaMNIST.

Phase 1: load the official train / val / test splits.
Phase 2 will add hospital partitioning (IID and Dirichlet non-IID) to this file.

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

from src.utils import make_generator, resolve_path

CLASS_NAMES: list[str] = ["normal", "pneumonia"]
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


# =============================================================================
# Phase 2 — splitting the data across simulated hospitals
# =============================================================================
# A partition is a list with one integer index array per hospital. Indices
# point into the official training set. Hospitals never share an index, and
# together they cover every training sample exactly once.


def _sizes_with_minimum(n_total: int, n_clients: int, min_size: int, rng: np.random.Generator,
                        size_alpha: float | None) -> np.ndarray:
    """Split ``n_total`` into ``n_clients`` sizes, each at least ``min_size``.

    ``size_alpha=None`` gives (near-)equal sizes. Otherwise the part above the
    minimum is shared out by a Dirichlet(size_alpha) draw, so some hospitals are
    much bigger than others (like a city hospital vs a rural clinic).
    """
    if n_clients * min_size > n_total:
        raise ValueError(f"Cannot give {n_clients} clients at least {min_size} samples from {n_total}.")
    if size_alpha is None:
        sizes = np.full(n_clients, n_total // n_clients)
        sizes[: n_total % n_clients] += 1  # spread the remainder
        return sizes
    spare = n_total - n_clients * min_size
    shares = rng.dirichlet(np.full(n_clients, size_alpha))
    sizes = min_size + np.floor(shares * spare).astype(int)
    sizes[np.argmax(shares)] += n_total - sizes.sum()  # rounding leftovers to the largest
    return sizes


def partition_iid(labels: np.ndarray, n_clients: int, rng: np.random.Generator, unequal_sizes: bool = False,
                  size_alpha: float = 2.0, min_size: int = 1) -> list[np.ndarray]:
    """IID split: shuffle all indices, then cut into consecutive chunks.

    Every hospital then has (in expectation) the same class mix as the full dataset.

    Args:
        labels: Labels of the whole training set (only the length is used).
        n_clients: Number of hospitals.
        rng: Seeded NumPy generator.
        unequal_sizes: Draw hospital sizes from a Dirichlet instead of equal sizes.
        size_alpha: Dirichlet concentration for sizes (smaller = more uneven).
        min_size: Minimum samples per hospital.
    """
    perm = rng.permutation(len(labels))
    sizes = _sizes_with_minimum(len(labels), n_clients, min_size, rng, size_alpha if unequal_sizes else None)
    cuts = np.cumsum(sizes)[:-1]
    return [np.sort(part) for part in np.split(perm, cuts)]


def _round_preserving_row_sums(m: np.ndarray, row_totals: np.ndarray) -> np.ndarray:
    """Round a non-negative float matrix to integers so each row sums exactly to ``row_totals``.

    Uses the largest-remainder method: floor everything, then give the leftover
    units to the cells with the biggest fractional parts.
    """
    out = np.floor(m).astype(int)
    for r in range(m.shape[0]):
        missing = int(row_totals[r] - out[r].sum())
        if missing > 0:
            out[r, np.argsort(-(m[r] - out[r]))[:missing]] += 1
    return out


def _fit_to_equal_sizes(m: np.ndarray, class_totals: np.ndarray, n_clients: int,
                        iters: int = 1000, tol: float = 0.5) -> np.ndarray:
    """Iterative proportional fitting (IPF, also called Sinkhorn scaling).

    ``m`` is a (classes x hospitals) table of expected counts. We alternately
    rescale its columns so every hospital has N / n_clients images, and its rows
    so every class keeps its true total. The result has the form
    ``diag(r) @ m @ diag(s)``: each class is scaled by the same factor at every
    hospital, so a hospital that was skewed towards pneumonia stays the most
    skewed. Only the sizes are equalised.
    """
    target = np.full(n_clients, class_totals.sum() / n_clients)
    m = np.maximum(m, 1e-12)  # Dirichlet draws can underflow to exactly 0
    for _ in range(iters):
        m = m * (target / m.sum(axis=0))[None, :]
        m = m * (class_totals / m.sum(axis=1))[:, None]
        if np.abs(m.sum(axis=0) - target).max() < tol:
            break
    return m


def partition_dirichlet(labels: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator,
                        balance_sizes: bool = True, min_size: int = 1, max_tries: int = 1000) -> list[np.ndarray]:
    """Non-IID label-skew split using a Dirichlet distribution (Hsu et al., 2019).

    For each class c we draw proportions p_c ~ Dirichlet(alpha, ..., alpha) over
    hospitals and hand out that class's images in those proportions. A small
    alpha puts most of a class into one or two hospitals, which models real
    hospitals that see very different patient populations (a children's
    pneumonia ward vs a general screening clinic).

    Args:
        labels: Labels of the whole training set.
        n_clients: Number of hospitals.
        alpha: Dirichlet concentration (0.1 = very skewed, 100 = ~IID).
        rng: Seeded NumPy generator.
        balance_sizes: If True, rescale the drawn proportions with iterative
            proportional fitting so every hospital holds ~N / n_clients images.
            This isolates *label* skew from *size* skew. If False, sizes vary
            freely (both kinds of skew at once).
        min_size: Redraw until every hospital has at least this many samples.
        max_tries: Give up after this many redraws.
    """
    classes = np.unique(labels)
    class_totals = np.array([(labels == c).sum() for c in classes])
    for _ in range(max_tries):
        # expected[c, k] = how many class-c images hospital k should get
        props = rng.dirichlet(np.full(n_clients, alpha), size=len(classes))
        expected = class_totals[:, None] * props
        if balance_sizes:
            expected = _fit_to_equal_sizes(expected, class_totals, n_clients)
        alloc = _round_preserving_row_sums(expected, class_totals)
        if alloc.sum(axis=0).min() < min_size:
            continue
        parts: list[list[int]] = [[] for _ in range(n_clients)]
        for ci, c in enumerate(classes):
            idx_c = rng.permutation(np.where(labels == c)[0])
            for k, chunk in enumerate(np.split(idx_c, np.cumsum(alloc[ci])[:-1])):
                parts[k].extend(chunk.tolist())
        return [np.sort(np.array(part, dtype=int)) for part in parts]
    raise RuntimeError(
        f"Could not satisfy min_samples_per_client={min_size} with alpha={alpha} after {max_tries} tries; "
        "lower the minimum or raise alpha."
    )


def partition_data(labels: np.ndarray, cfg: dict[str, Any], mode: str | None = None,
                   alpha: float | None = None) -> list[np.ndarray]:
    """Partition training indices across hospitals as described in ``cfg['partition']``.

    ``mode`` and ``alpha`` can override the config (used to draw comparison figures).
    The RNG is seeded from the global seed, so the same config always gives the same split.
    """
    pcfg = cfg["partition"]
    mode = mode or pcfg["mode"]
    alpha = pcfg["alpha"] if alpha is None else alpha
    rng = np.random.default_rng(cfg["seed"])
    if mode == "iid":
        return partition_iid(labels, pcfg["num_clients"], rng, pcfg["unequal_sizes"],
                             pcfg["size_alpha"], pcfg["min_samples_per_client"])
    if mode == "dirichlet":
        return partition_dirichlet(labels, pcfg["num_clients"], float(alpha), rng,
                                   balance_sizes=not pcfg["unequal_sizes"],
                                   min_size=pcfg["min_samples_per_client"],
                                   max_tries=pcfg["max_resample_tries"])
    raise ValueError(f"Unknown partition mode: {mode!r} (expected 'iid' or 'dirichlet')")


def split_like(target_labels: np.ndarray, source_parts: list[np.ndarray], source_labels: np.ndarray,
               rng: np.random.Generator) -> list[np.ndarray]:
    """Split another set (e.g. the official val set) so each hospital gets the same class mix it has in training.

    For every class c, the target set's class-c images are shared out in proportion
    to how many class-c *training* images each hospital holds. So a hospital that is
    90% pneumonia in training also gets a ~90% pneumonia validation set, which is
    what its local doctors would actually have available for checking the model.
    """
    n_clients = len(source_parts)
    out: list[list[int]] = [[] for _ in range(n_clients)]
    for c in np.unique(target_labels):
        idx_c = rng.permutation(np.where(target_labels == c)[0])
        counts = np.array([(source_labels[part] == c).sum() for part in source_parts], dtype=float)
        if counts.sum() == 0:
            continue
        cuts = np.round(np.cumsum(counts / counts.sum()) * len(idx_c)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx_c, cuts)):
            out[k].extend(chunk.tolist())
    return [np.sort(np.array(part, dtype=int)) for part in out]


def partition_counts(labels: np.ndarray, parts: list[np.ndarray], num_classes: int) -> np.ndarray:
    """Class counts per hospital: array of shape (n_clients, num_classes)."""
    return np.stack([np.bincount(labels[p], minlength=num_classes) for p in parts])


def partition_tag(cfg: dict[str, Any]) -> str:
    """Short name for the current partition, used in result file names (e.g. 'dirichlet_a0.5')."""
    pcfg = cfg["partition"]
    tag = "iid" if pcfg["mode"] == "iid" else f"dirichlet_a{pcfg['alpha']:g}"
    if pcfg["unequal_sizes"]:
        tag += "_unequal"
    return f"{tag}_n{pcfg['num_clients']}"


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
