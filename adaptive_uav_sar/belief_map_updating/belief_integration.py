"""Connect individual sensor observations to the existing lazy Bayesian belief."""

import numpy as np

from ..simulation.detection_model import DetectionModel
from ..simulation.observation import ObservationResult, observe
from ..simulation.state import Phase, SimulationState


def observe_and_update(state: SimulationState, sensor: DetectionModel,
                       rng: np.random.Generator, phase: Phase, *,
                       updates_belief: bool) -> ObservationResult | None:
    """Observe once, update on an eligible miss, and record an interval snapshot.

    Use this instead of observe() in the future simulator, not in addition to it.
    The caller controls observation cadence and chooses updates_belief according
    to the strategy. None means transit sensing was disabled.
    ImpossibleObservationError propagates; the physical event remains logged.
    """
    result = observe(state, sensor, rng, phase)
    if result is None:
        return None

    # Fixed-prior strategies still sense, but never change their operational map.
    # Transit sensing and transit belief updating are independently configurable.
    permitted = updates_belief and (
        phase == 'sweep' or state.config.update_belief_during_transit
    )
    if not result.detected and permitted and state.target_valid_mask[result.cell]:
        # A negative observation multiplies the observed cell weight by 1-P_D.
        # All other weights are unchanged. BeliefMap updates its cached total
        # and regional mass, so no normalized grid is needed here.
        # Use the SENSOR probability, not the hidden true-target probability.
        state.belief_map.update_failure(result.cell, result.P_D)

    # Target-invalid cells are traversable in some scenarios, but a miss there
    # has likelihood 1 under every valid target hypothesis. Skip the update.
    # A successful detection also needs no negative update.
    # Snapshots must be captured AFTER any update, even for fixed-prior strategies.
    state.record_belief_after_observation()
    return result


if __name__ == '__main__':
    from ..simulation.config import SimulationConfig
    from ..simulation.movement import MovementStep, execute_step

    config = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                              belief_snapshot_interval=1)
    state = SimulationState(config, np.full((2, 2), .25), (1, 1))
    sensor = DetectionModel(.8)
    rng = np.random.default_rng(config.random_seed)
    print('Initial belief:\n', state.current_belief)
    # Two distinct observations, each followed immediately by its own update.
    for cell in [(0, 0), (0, 1)]:
        if cell != state.position:
            execute_step(state, MovementStep(state.position, cell, 1), 'sweep')
        result = observe_and_update(state, sensor, rng, 'sweep', updates_belief=True)
        print(result)
        print('Posterior:\n', state.current_belief)
        print('Cached regional probabilities:', state.current_region_probabilities())
