"""Result-file names for federated runs (no PyTorch or Flower imports)."""

from __future__ import annotations

from typing import Any

from src.partition import partition_tag


def run_name(cfg: dict[str, Any]) -> str:
    """Name used for result files, e.g. ``fedavg_dirichlet_a0.5_n4`` or ``krum_iid_n5_attack-scale``.

    Encodes every setting that changes the experiment, so runs never overwrite each other.
    """
    strategy = cfg["federated"]["strategy"]
    if strategy == "fedprox":
        strategy += f"-mu{cfg['fedprox']['proximal_mu']:g}"
    name = f"{strategy}_{partition_tag(cfg)}"
    if cfg["privacy"]["enabled"]:
        name += f"_dp-s{cfg['privacy']['noise_multiplier']:g}-c{cfg['privacy']['clipping_norm']:g}"
    if cfg["attack"]["enabled"]:
        a = cfg["attack"]
        name += f"_attack-{a['type']}" + (f"{a['scale_factor']:g}" if a["type"] == "scale" else "")
        name += f"-m{len(a['malicious_clients'])}"
    return name
