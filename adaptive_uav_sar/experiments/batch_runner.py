"""Run an explicitly selected validation subset in a fresh execution directory."""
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
from .manifest_loader import ARTIFACT_NAMES, ValidatedManifest
from .result_store import ResultStore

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
                 episode_ids: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Return a deterministic proper subset; never implicitly launch the pilot."""
    if (limit is None) == (episode_ids is None):
        raise ValueError('Specify exactly one of limit or episode_ids.')
    available = sorted(e.episode_id for e in validated.plan.episodes)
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


def _save_maps(validated: ValidatedManifest, directory: Path) -> dict:
    """Store each distinct prepared array once, indexed by exact fingerprint."""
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
    directory.mkdir()
    path = directory / 'shared_maps.npz'
    np.savez_compressed(path, **arrays)
    return dict(file='scenarios/shared_maps.npz', sha256=sha256(path.read_bytes()).hexdigest(),
                unique_arrays=len(arrays), maps=index)


def run_serial(validated: ValidatedManifest, output_dir: Path, *,
               limit: int | None = None, episode_ids: tuple[str, ...] | None = None,
               continue_on_error: bool = False,
               progress: Callable[[str], None] | None = None) -> dict:
    """Execute one fresh validation subset, committing each episode before advancing.

    SQLite is authoritative. Log and summary are derived bookkeeping, not a
    recovery mechanism. Unexpected simulator errors stop by default; database
    or reporting errors always stop. KeyboardInterrupt propagates, leaving any
    in-flight attempt for the recovery step. Never reopen an existing directory.
    """
    if not isinstance(validated, ValidatedManifest):
        raise TypeError('Expected a ValidatedManifest.')
    scope = select_scope(validated, limit=limit, episode_ids=episode_ids)
    executor = EpisodeExecutor(validated)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    provenance = _provenance()
    inputs = directory / 'inputs'
    inputs.mkdir()
    # Copy captured bytes, never reread the source directory after validation.
    for name in ARTIFACT_NAMES:
        (inputs / name).write_bytes(validated.artifacts[name])
    maps = _save_maps(validated, directory / 'scenarios')
    _write_json(directory / 'execution_config.json', dict(
        schema_version=SCHEMA_VERSION, experiment_id=validated.matrix.experiment_id,
        manifest_digest=validated.manifest_digest, compatibility_id=validated.plan.compatibility_id,
        purpose='validation_only', episode_ids=scope, workers=1,
        continue_on_error=continue_on_error, provenance=provenance, maps=maps,
        created_at=_now()))
    simulation = extraction = persistence = 0.0
    with ResultStore(directory / 'execution.sqlite3', validated, scope, create=True) as store, \
            (directory / 'execution.log').open('x', encoding='utf-8') as log:
        def event(kind: str, **data: object) -> None:
            """Write an immediately flushed execution event."""
            log.write(json.dumps(dict(timestamp=_now(), event=kind, **data), allow_nan=False)+'\n')
            log.flush()

        def snapshot() -> dict:
            """Derive counts from durable state, never from attempted simulations."""
            counts = Counter(store.statuses().values())
            elapsed = perf_counter()-start
            return dict(experiment_id=validated.matrix.experiment_id, purpose='validation_only',
                        selected=len(scope), **{s:counts[s] for s in ('pending','running','completed','error','interrupted')},
                        elapsed_seconds=elapsed, simulation_seconds=simulation,
                        extraction_seconds=extraction, persistence_seconds=persistence,
                        completed_per_second=counts['completed']/elapsed if elapsed else 0.0)

        event('batch_started', selected=len(scope))
        try:
            for eid in scope:
                attempt = store.begin_episode(eid)
                event('episode_started', episode_id=eid, attempt=attempt)
                try:
                    payload = executor.execute(eid)
                except Exception as exc:
                    store.record_error(eid, attempt, f'{type(exc).__name__}: {exc}')
                    event('episode_error', episode_id=eid, attempt=attempt, traceback=traceback.format_exc())
                    if not continue_on_error:
                        raise
                else:
                    # A persistence failure is not a scientific failure. Stop and
                    # leave the running attempt for later recovery if commit failed.
                    duration = store.commit_episode(payload, attempt)
                    simulation += payload.simulation_seconds
                    extraction += payload.extraction_seconds
                    persistence += duration
                    event('episode_completed', episode_id=eid, attempt=attempt,
                          simulation_seconds=payload.simulation_seconds,
                          extraction_seconds=payload.extraction_seconds,
                          persistence_seconds=duration)
                state = snapshot()
                if progress is not None:
                    progress(f"Completed {state['completed']}/{len(scope)} | errors {state['error']} | pending {state['pending']} | elapsed {state['elapsed_seconds']:.2f}s")
        except BaseException:
            event('batch_stopped', traceback=traceback.format_exc())
            raise
        finally:
            state = snapshot()
            _write_json(directory / 'execution_summary.json', state)
        event('batch_finished', completed=state['completed'], errors=state['error'])
    return state
