"""Compact research-only posterior diagnostics at mission checkpoints."""
from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np

CheckpointReason = Literal['initial', 'sweep', 'final']


@dataclass(frozen=True)
class BeliefCheckpoint:
    """Scalar posterior measurements; never provide these to a search policy."""

    reason: CheckpointReason
    observation_count: int
    completed_sweeps: int
    total_distance: float
    bayesian_update_count: int
    target_cell_probability: float
    target_region_probability: float
    target_region_rank: int
    entropy_bits: float | None


def regional_rank(probabilities: Mapping[int, float], region_id: int) -> int:
    """Minimum competition rank by mass alone, over the supplied full partition."""
    mass = probabilities[region_id]
    return 1 + sum(other > mass for other in probabilities.values())


def posterior_entropy_bits(posterior: np.ndarray) -> float:
    """Shannon entropy of a normalized posterior; zero terms contribute nothing."""
    positive = posterior[posterior > 0]
    return float(-np.sum(positive * np.log2(positive)))
