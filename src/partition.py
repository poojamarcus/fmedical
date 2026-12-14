"""Splitting the training set across simulated hospitals (IID and Dirichlet non-IID).

Pure NumPy, no PyTorch, so lightweight tools such as the dashboard can use it
without loading the deep-learning stack. ``src.data`` re-exports everything here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAMES: list[str] = ["normal", "pneumonia"]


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


def cached_labels(data_dir: Path, dataset: str, image_size: int, split: str) -> np.ndarray | None:
    """Labels of one split read straight from MedMNIST's downloaded ``.npz`` file.

    Returns None when the file has not been downloaded yet (use ``src.data.load_split`` then).
    """
    name = f"{dataset}.npz" if image_size == 28 else f"{dataset}_{image_size}.npz"
    path = Path(data_dir) / name
    if not path.exists():
        return None
    with np.load(path) as f:
        return f[f"{split}_labels"].reshape(-1).astype(np.int64)
