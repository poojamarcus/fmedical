"""Differential privacy (DP) for federated learning.

What we do (central DP with client-side clipping, McMahan et al., 2018):
1. CLIP: each hospital limits the L2 norm of its model update (new - global
   weights) to at most C. No single hospital can then move the model by more
   than C, however unusual its patients are.
2. NOISE: the server adds Gaussian noise with standard deviation
   sigma * C / n to the average of the n clipped updates.

Together this is the Gaussian mechanism applied once per round. It gives
*hospital-level* (epsilon, delta)-DP: the trained model is nearly the same
whether or not any one hospital's entire dataset took part. Because one patient
is part of one hospital's dataset, the same guarantee also covers every
individual patient (record-level DP is implied by hospital-level DP).

Trust assumption: the server adds the noise, so it is trusted to do so; it does
see each clipped update. Secure aggregation would remove that trust; it is out of
scope here and is mentioned in the report as future work.

The clipping and noise themselves use Flower's built-in implementation
(``fixedclipping_mod`` on the client and the
``DifferentialPrivacyClientSideFixedClipping`` strategy wrapper on the server).
This file adds the epsilon calculation and the client-side switch.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from flwr.app import Context, Message
from flwr.clientapp.mod import fixedclipping_mod

# Same config key Flower's DP wrapper uses to send the clipping norm to clients.
CLIPPING_NORM_KEY = "clipping_norm"


def optional_fixedclipping_mod(msg: Message, context: Context, call_next: Callable[[Message, Context], Message]) -> Message:
    """Apply Flower's ``fixedclipping_mod`` only when the server asked for DP.

    Flower's mod raises an error if the clipping norm is missing, which would
    break normal (non-DP) runs. The DP server wrapper puts ``clipping_norm`` in
    every training message, so its presence switches clipping on.
    """
    configs = list(msg.content.config_records.values()) if msg.has_content() else []
    if configs and CLIPPING_NORM_KEY in configs[0]:
        return fixedclipping_mod(msg, context, call_next)
    return call_next(msg, context)


def gaussian_epsilon(noise_multiplier: float, rounds: int, delta: float,
                     orders: tuple[float, ...] = tuple([1 + x / 10.0 for x in range(1, 100)] + list(range(12, 257))),
                     ) -> float:
    """Epsilon spent after ``rounds`` releases of the Gaussian mechanism (no subsampling).

    Uses Renyi DP (Mironov, 2017):
    * one Gaussian release with noise multiplier sigma is (alpha, alpha / (2 sigma^2))-RDP,
    * RDP adds up over rounds: T * alpha / (2 sigma^2),
    * convert to (epsilon, delta): epsilon = RDP + log(1/delta) / (alpha - 1),
      minimised over alpha.

    Every hospital takes part in every round here, so there is no "privacy
    amplification by sampling": with only a handful of hospitals, epsilon gets
    large unless sigma is large. That trade-off is the point of the experiment.

    Args:
        noise_multiplier: sigma (noise std relative to the clipping norm). 0 means no privacy.
        rounds: Number of training rounds (releases).
        delta: Target delta (e.g. 1e-5).

    Returns:
        Epsilon (``math.inf`` when sigma is 0).
    """
    if noise_multiplier <= 0:
        return math.inf
    rdp_per_order = [rounds * a / (2 * noise_multiplier ** 2) for a in orders]
    return min(r + math.log(1 / delta) / (a - 1) for r, a in zip(rdp_per_order, orders))


def privacy_summary(cfg: dict[str, Any]) -> dict[str, float]:
    """The DP settings of a run plus the resulting epsilon, for the results JSON."""
    p, n = cfg["privacy"], cfg["partition"]["num_clients"]
    rounds = cfg["federated"]["num_rounds"]
    return {
        "noise_multiplier": p["noise_multiplier"],
        "clipping_norm": p["clipping_norm"],
        "noise_std_on_average": p["noise_multiplier"] * p["clipping_norm"] / n,
        "delta": p["delta"],
        "rounds": rounds,
        "epsilon": gaussian_epsilon(p["noise_multiplier"], rounds, p["delta"]),
    }
