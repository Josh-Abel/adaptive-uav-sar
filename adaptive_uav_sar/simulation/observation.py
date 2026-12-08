"""Connect the single-cell detection model to the SAR simulation state."""

from dataclasses import dataclass

import numpy as np

from .detection_model import DetectionModel
from .state import Cell, Phase, SimulationState


@dataclass(frozen=True)
class ObservationResult:
    """Sensor outcome and single-cell likelihood information for belief updating."""

    cell: Cell
    phase: Phase # Transit or sweep
    detected: bool
    P_D: float  # Detection probability IF the target occupies the observed cell.


def observe(state: SimulationState, sensor: DetectionModel,
            rng: np.random.Generator, phase: Phase) -> ObservationResult | None:
    """Attempt and log one observation; return None if transit sensing is disabled.

    The caller controls observation timing and must reuse the episode RNG.
    Belief updates and snapshots are the caller's responsibility.
    """
    # Reject invalid calls before consuming any random numbers.
    if phase not in ('transit', 'sweep'):
        raise ValueError('Unknown observation phase.')
    if state.detected:
        raise ValueError('Cannot observe after successful detection.')
    if phase == 'transit' and not state.config.detect_during_transit:
        return None

    cell = state.position
    # Single-cell footprint: the true-target hit probability is P_D only
    # when the UAV and target share a cell; otherwise it is zero.
    true_pd = sensor.P_D if cell == state.target_position else 0.0

    # Reuse the existing Bernoulli sampler. It consumes one random draw
    # at the target cell (even for P_D=0 or 1), and none elsewhere.
    detected = sensor.detect(cell, state.target_position, rng)

    # State owns the event index, cumulative distance and detection flag.
    # Sensing is allowed even at the last cell after exhausting travel budget.
    state.record_observation(true_pd, detected, phase)

    # For a miss, the Bayesian likelihood is 1-P_D at the observed cell
    # and 1 elsewhere. Return sensor.P_D, NOT true_pd: using true_pd for
    # updating would incorrectly reveal the hidden target location.
    return ObservationResult(cell, phase, detected, sensor.P_D)


if __name__ == '__main__':
    from .config import SimulationConfig
    from .movement import execute_step, iter_transit_steps

    config = SimulationConfig(regions_per_axis=2, start_position=(2, 2))
    state = SimulationState(config, np.full((4, 4), 1 / 16), (0, 0))
    sensor = DetectionModel(P_D=1.0)
    rng = np.random.default_rng(config.random_seed)

    # Demonstrate a transit miss and a hit at the sweep entry.
    state.start_region(0)
    entry = (0, 0)
    for step in iter_transit_steps(state, entry):
        if not execute_step(state, step, 'transit'):
            break
        phase = 'sweep' if state.position == entry else 'transit'
        result = observe(state, sensor, rng, phase)
        print(result)
        if state.detected:
            break
    print('Detected:', state.detected)
    print('Observation count:', state.observation_count)
    print('Distance traveled:', state.distance_traveled)
    # No belief updates or snapshots in this demonstration.
