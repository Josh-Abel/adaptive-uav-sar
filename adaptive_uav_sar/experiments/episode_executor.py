"""Execute one validated canonical episode and return compact, portable records.

No persistence, retry, scheduling or analysis-label reconstruction happens here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .manifest_loader import ValidatedManifest
    from .episode_identity import PhysicalEpisode
    from ..simulation.belief_diagnostics import BeliefCheckpoint
    from ..simulation.region_history import RegionVisit

Scalar = str | int | float | bool | None


@dataclass(frozen=True)
class EpisodePayload:
    """Canonical execution data only; timings are not scientific outcomes.

    Immutable tuples keep the payload pickleable for future process workers.
    Summary fields use the existing runner's schema, including canonical labels.
    Histories have implicit episode identity through this enclosing record.
    """
    experiment_id: str
    manifest_digest: str
    episode: PhysicalEpisode
    summary: tuple[tuple[str, Scalar], ...]
    belief_checkpoints: tuple[BeliefCheckpoint, ...]
    region_history: tuple[RegionVisit, ...]
    simulation_seconds: float
    extraction_seconds: float

    def summary_dict(self) -> dict[str, Scalar]:
        """Return an independent dictionary for persistence or inspection."""
        return dict(self.summary)


def _scalar(value: object) -> Scalar:
    """Reject unexpected arrays/containers or nonfinite scientific metrics."""
    import numpy as np
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or type(value) in (str, int, bool):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError(f'Unsupported scalar result value: {type(value).__name__}')


class EpisodeExecutor:
    """Index an already validated plan once; execute only its canonical IDs.

    The coordinator must construct this from load_manifest() in the intended
    numerical environment. The index avoids a linear search for each episode.
    A new executor is required for a different validated manifest.
    """

    def __init__(self, validated: ValidatedManifest) -> None:
        from .manifest_loader import ValidatedManifest
        from .episode_identity import simulator_compatibility_id

        if not isinstance(validated, ValidatedManifest):
            raise TypeError('Expected a ValidatedManifest from load_manifest().')
        if validated.plan.experiment_id != validated.matrix.experiment_id:
            raise ValueError('Plan and matrix experiment IDs differ.')
        if validated.plan.compatibility_id != simulator_compatibility_id():
            raise ValueError('Simulator compatibility mismatch.')
        self._validated = validated
        self._episodes = {e.episode_id: e for e in validated.plan.episodes}
        if len(self._episodes) != len(validated.plan.episodes):
            raise ValueError('Duplicate physical episode IDs.')

    def execute(self, episode_id: str) -> EpisodePayload:
        """Run exactly one canonical episode; unexpected exceptions propagate.

        A handled simulator termination, including abnormal termination, still
        returns a payload. No result is marked durable or completed here.
        """
        from .experiment_config import StrategyConfig
        from ..run_simulation import run_prepared_trial, summary_rows

        if episode_id not in self._episodes:
            raise ValueError(f'Unknown canonical episode ID: {episode_id!r}')
        episode = self._episodes[episode_id]
        v = self._validated
        corruption, target, strategy, epsilon_id, seed = episode.condition_key
        settings = v.matrix.config
        config = settings.simulation_config(seed)
        sensor = settings.sensor()
        epsilon = StrategyConfig(strategy, epsilon_id).epsilon
        start = perf_counter()
        trial = run_prepared_trial(v.scenarios[corruption], config, sensor,
                                   strategies=(strategy,), target_position=target,
                                   floor_epsilon=epsilon)
        finished = perf_counter()
        if len(trial.results) != 1:
            raise RuntimeError('Expected exactly one simulation result.')
        result = trial.results[0]
        if (result.strategy_name != strategy or result.target_position != target
                or result.config.random_seed != seed or result.sensor != sensor
                or result.config.probability_floor != epsilon):
            raise RuntimeError('Returned simulation does not match canonical inputs.')
        if result.belief_history:
            raise RuntimeError('Unexpected full belief snapshots in batch mode.')
        checkpoints = result.belief_checkpoints
        if not checkpoints or checkpoints[0].reason != 'initial' or checkpoints[-1].reason != 'final':
            raise RuntimeError('Missing required compact belief checkpoints.')
        rows = summary_rows(trial)
        if len(rows) != 1:
            raise RuntimeError('Expected exactly one scalar summary.')
        summary = tuple((key, _scalar(value)) for key, value in rows[0].items())
        visits = result.region_history
        # Keep only existing immutable scalar records, never trajectories or maps.
        return EpisodePayload(v.matrix.experiment_id, v.manifest_digest, episode,
                              summary, tuple(checkpoints), tuple(visits),
                              finished - start, perf_counter() - finished)
