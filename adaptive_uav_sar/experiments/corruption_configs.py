"""Approved Phase 6 corruption configurations and reusable map preparation."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from ..simulation.config import SimulationConfig

CorruptionFamily = Literal[
    'spatial_displacement', 'incorrect_confidence', 'incorrect_relative_weighting'
]


@dataclass(frozen=True)
class CorruptionConfig:
    """Requested corruption parameters, separate from achieved diagnostics.

    C0 uses zero-displacement wrap as the identity control. Confidence
    corruption uses no mode or random draw; its seed is retained as part of
    the common experiment configuration, not as an active RNG input.
    """

    corruption_id: str
    family: CorruptionFamily
    alpha: float
    mode: str | None = None
    seed: int = 43
    weighting_m: int | None = None
    weighting_k: int | None = None
    confidence_include_zero_cells: bool = False


# Fixed protocol, not a severity scale shared across corruption families.
PHASE6_CORRUPTIONS: tuple[CorruptionConfig, ...] = (
    CorruptionConfig('C0', 'spatial_displacement', 0.0, 'wrap'),
    CorruptionConfig('C1', 'spatial_displacement', 0.10, 'wrap'),
    CorruptionConfig('C2', 'spatial_displacement', 0.50, 'wrap'),
    CorruptionConfig('C3', 'incorrect_confidence', 0.25),
    CorruptionConfig('C4', 'incorrect_confidence', 0.75),
    CorruptionConfig('C5', 'incorrect_relative_weighting', 0.50, 'max_tv',
                     weighting_m=5, weighting_k=2),
    CorruptionConfig('C6', 'incorrect_relative_weighting', 1.00, 'max_tv',
                     weighting_m=5, weighting_k=2),
)


def phase6_simulation_config() -> 'SimulationConfig':
    """Return the common simulator settings for the approved synthetic study.

    The seed is the first pilot sensor seed, not a corruption or target seed.
    Later execution may replace it and the logging settings per episode.
    """
    from ..simulation.config import SimulationConfig

    return SimulationConfig(
        search_budget=20_000.0,
        start_position=(50, 50),
        regions_per_axis=5,
        sweep_pattern='lawnmower',
        detect_during_transit=True,
        update_belief_during_transit=True,
        invalid_cells_as_obstacles=False,
        probability_floor=0.0,
        random_seed=1000,
    )


def prepare_corruption_scenarios() -> dict[str, 'PreparedScenario']:
    """Generate C0-C6 once each from the same approved 100x100 reference map.

    Return a fresh dictionary keyed by corruption ID, in protocol order.
    Its values are existing immutable PreparedScenario objects, including
    actual corruption metadata. No target selection, flooring, simulator
    execution or disk output occurs here. Reuse the returned objects for
    subsequent target and sensor comparisons instead of preparing them again.
    """
    # Import the preparation stack only when maps are requested; configuration
    # inspection alone does not need the simulator or plotting dependencies.
    from ..heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap
    from ..scenario_preparation import prepare_scenario

    reference = gaussian_mixture_heatmap(size=100)
    config = phase6_simulation_config()
    scenarios: dict[str, PreparedScenario] = {}

    for corruption in PHASE6_CORRUPTIONS:
        # Only pass weighting parameters for the family that uses them.
        # The existing preparation API handles normalization, masks and metadata.
        options = {}
        if corruption.family == 'incorrect_relative_weighting':
            options = dict(weighting_m=corruption.weighting_m,
                           weighting_k=corruption.weighting_k)
        scenario = prepare_scenario(
            reference, config,
            corruption=corruption.family,
            alpha=corruption.alpha,
            mode=corruption.mode,
            corruption_seed=corruption.seed,
            confidence_include_zero_cells=corruption.confidence_include_zero_cells,
            **options,
        )
        if corruption.corruption_id == 'C0':
            # An exact identity is required for the correct-prior control.
            if not np.array_equal(scenario.ground_truth, scenario.corrupted_prior):
                raise RuntimeError('C0 must be exactly equal to its reference map.')
        elif not np.array_equal(scenario.ground_truth, scenarios['C0'].ground_truth):
            raise RuntimeError('All Phase 6 scenarios must share the same reference map.')
        scenarios[corruption.corruption_id] = scenario

    return scenarios
