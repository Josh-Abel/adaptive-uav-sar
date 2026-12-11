"""Spawn independent episode workers; never open SQLite from a worker."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
import signal
import traceback
from typing import Callable, Iterator

from .episode_executor import EpisodeExecutor, EpisodePayload
from .manifest_loader import ValidatedManifest, load_manifest


@dataclass(frozen=True)
class WorkerOutcome:
    """Portable result or an ordinary episode exception, not a pool failure."""
    payload: EpisodePayload | None
    error: str | None = None
    traceback: str | None = None


_executor: EpisodeExecutor | None = None


def validate_workers(workers: int) -> None:
    """Require a positive integer, excluding Boolean values."""
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer.')


def initialize_worker(inputs: Path, experiment_id: str, manifest_digest: str,
                      compatibility_id: str) -> None:
    """Validate archived inputs once per spawned process, not once per episode.

    The coordinator owns Ctrl-C and shutdown. A worker never receives a live
    database connection, lock descriptor, mapping proxy or RNG state.
    """
    global _executor
    _executor = None
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    validated = load_manifest(inputs)
    if (validated.matrix.experiment_id != experiment_id
            or validated.manifest_digest != manifest_digest
            or validated.plan.compatibility_id != compatibility_id):
        raise RuntimeError('Worker manifest identity differs from coordinator.')
    _executor = EpisodeExecutor(validated)


def execute_worker(episode_id: str) -> WorkerOutcome:
    """Run one episode using a process-local executor and compact return data."""
    if _executor is None:
        raise RuntimeError('Worker is not initialized.')
    try:
        return WorkerOutcome(_executor.execute(episode_id))
    except Exception as exc:
        return WorkerOutcome(None, f'{type(exc).__name__}: {exc}', traceback.format_exc())


def parallel_results(inputs: Path, validated: ValidatedManifest,
                     episode_ids: tuple[str, ...], workers: int,
                     begin: Callable[[str], int]) -> Iterator[tuple[str, int, WorkerOutcome]]:
    """Yield completed work with at most one outstanding task per worker.

    The caller commits each yielded result before requesting the next. Closing
    this iterator cancels queued work and waits for already running tasks;
    uncommitted claims remain recoverable on the next explicit resume. Pool
    failures propagate rather than being mislabeled ordinary episode errors.
    """
    validate_workers(workers)
    if not episode_ids:
        return
    count = min(workers, len(episode_ids))
    pool = ProcessPoolExecutor(max_workers=count, mp_context=get_context('spawn'),
                               initializer=initialize_worker,
                               initargs=(inputs, validated.matrix.experiment_id,
                                         validated.manifest_digest, validated.plan.compatibility_id))
    pending: dict[Future[WorkerOutcome], tuple[str, int]] = {}
    remaining = iter(episode_ids)

    def submit_next() -> bool:
        """Claim an episode in the coordinator immediately before submission."""
        eid = next(remaining, None)
        if eid is None:
            return False
        attempt = begin(eid)
        pending[pool.submit(execute_worker, eid)] = (eid, attempt)
        return True

    try:
        for _ in range(count):
            submit_next()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Stable handling of a simultaneous group; overall completion order
            # is intentionally not part of scientific identity.
            for future in sorted(done, key=lambda f: pending[f][0]):
                eid, attempt = pending.pop(future)
                outcome = future.result()
                if not isinstance(outcome, WorkerOutcome) or (outcome.payload is None) == (outcome.error is None):
                    raise RuntimeError('Invalid worker outcome.')
                yield eid, attempt, outcome
            # Refill only after the coordinator handles the whole ready group.
            for _ in done:
                submit_next()
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
