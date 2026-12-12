"""Run or resume explicit validation, pilot or controlled scopes using one coordinator."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import traceback
from typing import Callable

import numpy as np

from .episode_executor import EpisodeExecutor
from .manifest_loader import ARTIFACT_NAMES, ValidatedManifest, load_manifest, _strict_json
from .coordinator_lock import coordinator_lock
from .result_store import ResultStore
from .parallel_execution import parallel_results, validate_workers

SCHEMA_VERSION = 'phase6-execution-v1'
MAP_FIELDS = ('ground_truth', 'corrupted_prior', 'uniform_prior',
              'target_valid_mask', 'uav_traversable_mask', 'reachable_mask')


def _now() -> str:
    """Return a UTC execution timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: object) -> None:
    """Replace a derived JSON summary atomically within its directory."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def select_scope(validated: ValidatedManifest, *, limit: int | None = None,
                 episode_ids: tuple[str, ...] | None = None,
                 all_episodes: bool = False) -> tuple[str, ...]:
    """Require one explicit scope; only pilot and controlled permit all episodes."""
    if type(all_episodes) is not bool or sum((limit is not None, episode_ids is not None, all_episodes)) != 1:
        raise ValueError('Specify exactly one of limit, episode_ids or all_episodes.')
    available = sorted(e.episode_id for e in validated.plan.episodes)
    if all_episodes:
        if validated.matrix.config.seed_schedule not in ('pilot', 'controlled') or not available:
            raise ValueError('Full execution requires a nonempty pilot or controlled manifest.')
        return tuple(available)
    if limit is not None:
        if type(limit) is not int or not 0 < limit < len(available):
            raise ValueError('Limit must select a nonempty proper validation subset.')
        return tuple(available[:limit])
    assert episode_ids is not None
    if (not episode_ids or len(episode_ids) >= len(available)
            or len(set(episode_ids)) != len(episode_ids)
            or not set(episode_ids) <= set(available)):
        raise ValueError('Select distinct canonical IDs in a proper validation subset.')
    # Explicit order is preserved; limits use lexicographic episode ID order.
    return tuple(episode_ids)


def execution_purpose(validated: ValidatedManifest, scope: tuple[str, ...]) -> str:
    """Classify an already validated scope without trusting derived summaries."""
    if len(scope) != len(validated.plan.episodes):
        return 'validation_only'
    schedule = validated.matrix.config.seed_schedule
    if schedule not in ('pilot', 'controlled'):
        raise ValueError('Unsupported full execution seed schedule.')
    return f'full_{schedule}'


def _provenance() -> dict:
    """Record runtime and Git information, or explicit nulls if Git is unavailable."""
    root = Path(__file__).resolve().parents[2]
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(('git', '-C', str(root), *args),
                stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git('status', '--porcelain')
    return dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
                machine=platform.machine(), git_commit=git('rev-parse','HEAD'),
                git_dirty=None if status is None else bool(status))


def _map_inventory(validated: ValidatedManifest) -> tuple[dict[str, np.ndarray], dict]:
    """Build the canonical fingerprint-to-array and scenario-field indices."""
    from .experiment_matrix import array_fingerprint
    arrays: dict[str, np.ndarray] = {}
    index = {}
    for corruption, scenario in sorted(validated.scenarios.items()):
        refs = {}
        for field in MAP_FIELDS:
            array = getattr(scenario, field)
            digest = array_fingerprint(array)
            arrays.setdefault(digest, array)
            refs[field] = digest
        index[corruption] = refs
    return arrays, index


def _save_maps(validated: ValidatedManifest, directory: Path) -> dict:
    """Store each distinct prepared array once, indexed by exact fingerprint."""
    arrays, index = _map_inventory(validated)
    directory.mkdir()
    path = directory / 'shared_maps.npz'
    np.savez_compressed(path, **arrays)
    return dict(file='scenarios/shared_maps.npz', sha256=sha256(path.read_bytes()).hexdigest(),
                unique_arrays=len(arrays), maps=index)


def _open_execution(directory: Path) -> tuple[ValidatedManifest, tuple[str, ...]]:
    """Validate saved inputs, configuration and exact map contents under the lock."""
    from .experiment_matrix import array_fingerprint
    config = _strict_json((directory / 'execution_config.json').read_bytes())
    if (config.get('schema_version') != SCHEMA_VERSION
            or config.get('purpose') not in ('validation_only', 'full_pilot', 'full_controlled')):
        raise ValueError('Unsupported execution directory or purpose.')
    validate_workers(config.get('workers'))
    validated = load_manifest(directory / 'inputs')
    expected = dict(experiment_id=validated.matrix.experiment_id,
                    manifest_digest=validated.manifest_digest,
                    compatibility_id=validated.plan.compatibility_id)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('Execution configuration contradicts archived manifest.')
    ids = config.get('episode_ids')
    if not isinstance(ids, list) or any(type(x) is not str for x in ids):
        raise ValueError('Invalid archived execution scope.')
    if config['purpose'] in ('full_pilot', 'full_controlled'):
        scope = select_scope(validated, all_episodes=True)
        if tuple(ids) != scope:
            raise ValueError('Archived full scope differs from the canonical plan.')
    else:
        scope = select_scope(validated, episode_ids=tuple(ids))
    # A full pilot cannot be relabeled as a controlled run, or vice versa.
    if config['purpose'] != execution_purpose(validated, scope):
        raise ValueError('Archived purpose differs from the validated scope and schedule.')
    arrays, index = _map_inventory(validated)
    path = directory / 'scenarios' / 'shared_maps.npz'
    expected_maps = dict(file='scenarios/shared_maps.npz',
                         sha256=sha256(path.read_bytes()).hexdigest(),
                         unique_arrays=len(arrays), maps=index)
    if config.get('maps') != expected_maps:
        raise ValueError('Archived shared map index or checksum mismatch.')
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(arrays) or set(archive.files) != set(arrays):
            raise ValueError('Archived shared map inventory mismatch.')
        for key in arrays:
            if array_fingerprint(archive[key]) != key:
                raise ValueError('Archived shared map content mismatch.')
    return validated, scope


def _counts(store: ResultStore, validated: ValidatedManifest, scope: tuple[str, ...]) -> dict:
    """Derive durable progress and cumulative committed timings from SQLite."""
    counts = Counter(store.statuses().values())
    simulation, extraction = store.committed_timings()
    return dict(experiment_id=validated.matrix.experiment_id, purpose=execution_purpose(validated, scope),
                selected=len(scope), **{s:counts[s] for s in ('pending','running','completed','error','interrupted')},
                simulation_seconds=simulation, extraction_seconds=extraction)


def _execute(store: ResultStore, executor: EpisodeExecutor, validated: ValidatedManifest,
             scope: tuple[str, ...], directory: Path, *, start: float,
             resume: bool, retry_errors: bool, continue_on_error: bool,
             progress: Callable[[str], None] | None, workers: int = 1) -> dict:
    """Shared serial and parallel scheduling loop, always called with the coordinator lock.

    Each episode eligible at invocation start is attempted at most once in that
    invocation. A failure during commit stops without reclassifying the search.
    The existing attempt is recovered by the next explicit resume command.
    """
    persistence = 0.0
    finished_count = 0
    full_run = execution_purpose(validated, scope) != 'validation_only'
    # Keep pilot cadence, but limit expensive full-store progress scans at scale.
    progress_interval = max(100, len(scope) // 100)
    initial = store.statuses()
    previously_completed = sum(s == 'completed' for s in initial.values())
    # Append a newline if a hard crash left a partial last log record. The log
    # is derived and may contain an incomplete line; it is never recovery input.
    log_path = directory / 'execution.log'
    if resume and log_path.exists() and log_path.stat().st_size:
        with log_path.open('rb') as previous:
            previous.seek(-1, 2)
            needs_newline = previous.read(1) != b'\n'
    else:
        needs_newline = False
    with log_path.open('a' if resume else 'x', encoding='utf-8') as log:
        if needs_newline:
            log.write('\n')
        def event(kind: str, **data: object) -> None:
            """Write an immediately flushed derived execution event."""
            log.write(json.dumps(dict(timestamp=_now(), event=kind, **data), allow_nan=False)+'\n')
            log.flush()

        def snapshot() -> dict:
            """Counts and scientific timings are cumulative; other timings are per invocation."""
            state = _counts(store, validated, scope)
            elapsed = perf_counter() - start
            newly_completed = state['completed'] - previously_completed
            return dict(**state, previously_completed=previously_completed,
                        newly_completed=newly_completed, elapsed_seconds=elapsed,
                        persistence_seconds=persistence,
                        completed_per_second=newly_completed/elapsed if elapsed else 0.0,
                        timing_scope='current_invocation_except_committed_simulation_and_extraction',
                        resumed=resume, workers=workers)

        event('batch_resumed' if resume else 'batch_started', selected=len(scope),
              retry_errors=retry_errors, continue_on_error=continue_on_error, workers=workers,
              provenance=_provenance() if resume else None)
        try:
            if resume:
                recovered = store.recover_running()
                event('attempts_recovered', episode_ids=recovered)
            statuses = store.statuses()
            allowed = ('pending','interrupted','error') if retry_errors else ('pending','interrupted')
            eligible = tuple(eid for eid in scope if statuses[eid] in allowed)

            def begin(eid: str) -> int:
                attempt = store.begin_episode(eid, retry_errors=retry_errors)
                event('episode_started', episode_id=eid, attempt=attempt)
                return attempt

            def finish(eid: str, attempt: int, payload, error: str | None,
                       trace: str | None) -> None:
                nonlocal persistence, finished_count
                if error is not None:
                    store.record_error(eid, attempt, error)
                    event('episode_error', episode_id=eid, attempt=attempt, traceback=trace)
                else:
                    if payload.episode.episode_id != eid:
                        raise RuntimeError('Worker returned an unexpected episode ID.')
                    duration = store.commit_episode(payload, attempt)
                    persistence += duration
                    event('episode_completed', episode_id=eid, attempt=attempt,
                          simulation_seconds=payload.simulation_seconds,
                          extraction_seconds=payload.extraction_seconds,
                          persistence_seconds=duration)
                finished_count += 1
                # Each episode still commits and logs independently; only the
                # expensive derived progress snapshots are less frequent.
                if progress is not None and (not full_run or finished_count % progress_interval == 0
                                             or finished_count == len(eligible) or error is not None):
                    state = snapshot()
                    progress(f"Completed {state['completed']}/{len(scope)} | errors {state['error']} | pending {state['pending']} | elapsed {state['elapsed_seconds']:.2f}s")

            if workers == 1:
                for eid in eligible:
                    attempt = begin(eid)
                    try:
                        payload = executor.execute(eid)
                    except Exception as exc:
                        finish(eid, attempt, None, f'{type(exc).__name__}: {exc}', traceback.format_exc())
                        if not continue_on_error:
                            raise
                    else:
                        finish(eid, attempt, payload, None, None)
            elif eligible:
                # The generator owns the pool; closing it on every exit waits
                # for workers before releasing the coordinator's directory lock.
                from contextlib import closing
                with closing(parallel_results(directory / 'inputs', validated, eligible,
                                              workers, begin)) as results:
                    for eid, attempt, outcome in results:
                        finish(eid, attempt, outcome.payload, outcome.error, outcome.traceback)
                        if outcome.error is not None and not continue_on_error:
                            raise RuntimeError(f'Worker episode failed: {outcome.error}')
        except BaseException:
            event('batch_stopped', traceback=traceback.format_exc())
            raise
        finally:
            state = snapshot()
            _write_json(directory / 'execution_summary.json', state)
        event('batch_finished', completed=state['completed'], errors=state['error'])
    return state


def run_serial(validated: ValidatedManifest, output_dir: Path, *,
               limit: int | None = None, episode_ids: tuple[str, ...] | None = None,
               all_episodes: bool = False, continue_on_error: bool = False,
               progress: Callable[[str], None] | None = None, workers: int = 1) -> dict:
    """Create a fresh explicit validation, pilot or controlled run; never import results."""
    if not isinstance(validated, ValidatedManifest):
        raise TypeError('Expected a ValidatedManifest.')
    validate_workers(workers)
    scope = select_scope(validated, limit=limit, episode_ids=episode_ids, all_episodes=all_episodes)
    executor = EpisodeExecutor(validated)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with coordinator_lock(directory):
        provenance = _provenance()
        inputs = directory / 'inputs'
        inputs.mkdir()
        for name in ARTIFACT_NAMES:
            (inputs / name).write_bytes(validated.artifacts[name])
        maps = _save_maps(validated, directory / 'scenarios')
        _write_json(directory / 'execution_config.json', dict(
            schema_version=SCHEMA_VERSION, experiment_id=validated.matrix.experiment_id,
            manifest_digest=validated.manifest_digest, compatibility_id=validated.plan.compatibility_id,
            purpose=execution_purpose(validated, scope), episode_ids=scope, workers=workers,
            continue_on_error=continue_on_error, provenance=provenance, maps=maps,
            created_at=_now()))
        with ResultStore(directory / 'execution.sqlite3', validated, scope, create=True) as store:
            return _execute(store, executor, validated, scope, directory, start=start,
                            resume=False, retry_errors=False, continue_on_error=continue_on_error,
                            progress=progress, workers=workers)


def resume_serial(output_dir: Path, *, retry_errors: bool = False,
                  continue_on_error: bool = False,
                  progress: Callable[[str], None] | None = None, workers: int = 1) -> dict:
    """Reopen the original scope, audit committed results, and recover unfinished work.

    No new scope, configuration overrides or imports from other runs are allowed.
    Failed attempts require explicit retry; completed episodes are never replayed.
    """
    validate_workers(workers)
    directory = Path(output_dir)
    with coordinator_lock(directory):
        validated, scope = _open_execution(directory)
        executor = EpisodeExecutor(validated)
        start = perf_counter()
        with ResultStore(directory / 'execution.sqlite3', validated, scope) as store:
            store.audit_completed()
            return _execute(store, executor, validated, scope, directory, start=start,
                            resume=True, retry_errors=retry_errors,
                            continue_on_error=continue_on_error, progress=progress, workers=workers)


def execution_status(output_dir: Path) -> dict:
    """Audit an idle execution directory and report durable status without recovery.

    An active coordinator is rejected rather than risk reading inconsistent
    metadata or changing SQLite recovery state. No simulations are executed.
    """
    directory = Path(output_dir)
    with coordinator_lock(directory):
        validated, scope = _open_execution(directory)
        with ResultStore(directory / 'execution.sqlite3', validated, scope) as store:
            store.audit_completed()
            return _counts(store, validated, scope)
