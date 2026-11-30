"""Evaluation metrics."""
from __future__ import annotations

import numpy as np


def itr_bits_per_min(acc: float, n_classes: int, t_seconds: float) -> float:
    """Wolpaw information transfer rate in bits per minute.

    Parameters
    ----------
    acc : float
        Classification accuracy in [0, 1].
    n_classes : int
        Number of selectable targets.
    t_seconds : float
        Time per selection (analysis window + gaze-shift time).

    Returns 0 when accuracy is at or below chance, since no information is
    transferred in that case.
    """
    # Chance-level or below performance carries no useful target information.
    if n_classes < 2 or acc <= 1.0 / n_classes:
        return 0.0
    # Handle perfect accuracy separately because the general formula contains log2(0).
    if acc >= 1.0:
        bits = np.log2(n_classes)
    else:
        # Wolpaw's formula accounts for both correct and incorrect selections.
        bits = (
            np.log2(n_classes)
            + acc * np.log2(acc)
            + (1 - acc) * np.log2((1 - acc) / (n_classes - 1))
        )
    # Convert bits per selection into bits per minute using the decision-cycle duration.
    return float(bits * 60.0 / t_seconds)
