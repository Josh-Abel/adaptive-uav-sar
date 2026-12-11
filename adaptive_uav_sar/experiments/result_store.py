"""Transactional SQLite storage for canonical results, with no simulation execution."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from time import perf_counter
from typing import Iterator

from .episode_executor import EpisodePayload
from .manifest_loader import ValidatedManifest

SCHEMA_VERSION = 'phase6-store-v1'
SCHEMA = """
CREATE TABLE run_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE episode_status (
 episode_id TEXT PRIMARY KEY, identity_json TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('pending','running','completed','error','interrupted')),
 attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0));
CREATE TABLE execution_attempts (
 episode_id TEXT NOT NULL REFERENCES episode_status(episode_id),
 attempt INTEGER NOT NULL, started_at TEXT NOT NULL, ended_at TEXT,
 outcome TEXT NOT NULL CHECK(outcome IN ('running','completed','error','interrupted')),
 PRIMARY KEY(episode_id,attempt));
CREATE TABLE execution_errors (
 episode_id TEXT NOT NULL, attempt INTEGER NOT NULL, message TEXT NOT NULL,
 PRIMARY KEY(episode_id,attempt),
 FOREIGN KEY(episode_id,attempt) REFERENCES execution_attempts(episode_id,attempt));
CREATE TABLE episode_results (
 episode_id TEXT PRIMARY KEY REFERENCES episode_status(episode_id),
 attempt INTEGER NOT NULL, summary_json TEXT NOT NULL,
 simulation_seconds REAL NOT NULL CHECK(simulation_seconds >= 0),
 extraction_seconds REAL NOT NULL CHECK(extraction_seconds >= 0),
 checkpoint_count INTEGER NOT NULL, visit_count INTEGER NOT NULL,
 FOREIGN KEY(episode_id,attempt) REFERENCES execution_attempts(episode_id,attempt));
CREATE TABLE belief_diagnostics (
 episode_id TEXT NOT NULL REFERENCES episode_results(episode_id),
 ordinal INTEGER NOT NULL CHECK(ordinal >= 0), record_json TEXT NOT NULL,
 PRIMARY KEY(episode_id,ordinal));
CREATE TABLE region_history (
 episode_id TEXT NOT NULL REFERENCES episode_results(episode_id),
 ordinal INTEGER NOT NULL CHECK(ordinal >= 0), record_json TEXT NOT NULL,
 PRIMARY KEY(episode_id,ordinal));
"""


class ResultStoreError(ValueError):
    """Invalid store identity, scope, state transition or result payload."""


def _json(value: object) -> str:
    """Strict, deterministic JSON preserves nulls and Boolean values."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _now() -> str:
    """UTC timestamp for execution bookkeeping, not scientific metrics."""
    return datetime.now(timezone.utc).isoformat()


class ResultStore:
    """One coordinator-owned connection, bound to a manifest and explicit scope.

    Creation never overwrites a database. Opening verifies the stored identity
    and scope against the validated plan. The batch coordinator must hold its exclusive OS lock during recovery
    and execution. The store enforces transactional attempt transitions.
    """

    def __init__(self, path: Path, validated: ValidatedManifest,
                 episode_ids: tuple[str, ...], *, create: bool = False) -> None:
        if not isinstance(validated, ValidatedManifest):
            raise TypeError('Expected a ValidatedManifest.')
        self.path = Path(path)
        self._validated = validated
        all_episodes = {e.episode_id: e for e in validated.plan.episodes}
        if (not episode_ids or len(set(episode_ids)) != len(episode_ids)
                or not set(episode_ids) <= all_episodes.keys()):
            raise ResultStoreError('Scope must contain distinct canonical episode IDs.')
        self._episodes = {eid: all_episodes[eid] for eid in episode_ids}
        self._metadata = dict(schema_version=SCHEMA_VERSION,
                              experiment_id=validated.matrix.experiment_id,
                              manifest_digest=validated.manifest_digest,
                              compatibility_id=validated.plan.compatibility_id,
                              scope=_json(sorted(episode_ids)))
        # Exclusive creation prevents replacing any existing file. Opening in
        # read/write URI mode prevents accidentally creating a missing store.
        if create:
            with self.path.open('xb'):
                pass
        self._db = None
        try:
            self._db = sqlite3.connect(self.path.resolve().as_uri() + '?mode=rw',
                                       uri=True, isolation_level=None)
            self._db.execute('PRAGMA foreign_keys=ON')
            self._db.execute('PRAGMA synchronous=FULL')
            if create:
                self._db.executescript(SCHEMA)
                with self._transaction():
                    self._db.executemany('INSERT INTO run_metadata VALUES (?,?)', self._metadata.items())
                    self._db.executemany('INSERT INTO episode_status(episode_id,identity_json,status) VALUES (?,?,?)',
                        ((eid, _json(asdict(e)), 'pending') for eid,e in self._episodes.items()))
            self._verify()
        except BaseException:
            self.close()
            if create:
                self.path.unlink(missing_ok=True)
            raise

    def __enter__(self) -> ResultStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the coordinator connection."""
        if self._db is not None:
            self._db.close()
            self._db = None

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Reserve the writer before checking state; roll back on any failure."""
        self._db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self._db.execute('COMMIT')
        except BaseException:
            if self._db.in_transaction:
                self._db.execute('ROLLBACK')
            raise

    def _verify(self) -> None:
        """Check database binding and basic completion/history consistency."""
        if dict(self._db.execute('SELECT key,value FROM run_metadata')) != self._metadata:
            raise ResultStoreError('Store metadata or scope mismatch.')
        actual = dict(self._db.execute('SELECT episode_id,identity_json FROM episode_status'))
        if actual != {eid: _json(asdict(e)) for eid,e in self._episodes.items()}:
            raise ResultStoreError('Stored episode identities differ from manifest.')
        if self._db.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise ResultStoreError('Invalid foreign key references.')
        bad = self._db.execute('''SELECT s.episode_id FROM episode_status s
          LEFT JOIN episode_results r USING(episode_id)
          WHERE (s.status='completed') != (r.episode_id IS NOT NULL)
          OR (r.episode_id IS NOT NULL AND (r.attempt != s.attempt_count
          OR r.checkpoint_count != (SELECT COUNT(*) FROM belief_diagnostics b WHERE b.episode_id=s.episode_id)
          OR r.visit_count != (SELECT COUNT(*) FROM region_history h WHERE h.episode_id=s.episode_id)))''').fetchone()
        if bad:
            raise ResultStoreError('Inconsistent completed result or history counts.')
        bad = self._db.execute('''SELECT s.episode_id FROM episode_status s
          LEFT JOIN execution_attempts a ON a.episode_id=s.episode_id AND a.attempt=s.attempt_count
          WHERE s.attempt_count != (SELECT COUNT(*) FROM execution_attempts x WHERE x.episode_id=s.episode_id)
          OR (s.status='pending' AND s.attempt_count != 0)
          OR (s.status!='pending' AND (a.outcome IS NULL OR a.outcome != s.status))''').fetchone()
        if bad:
            raise ResultStoreError('Inconsistent execution attempt state.')
        bad = self._db.execute("""SELECT a.episode_id FROM execution_attempts a
          JOIN episode_status s USING(episode_id)
          LEFT JOIN execution_errors e ON e.episode_id=a.episode_id AND e.attempt=a.attempt
          WHERE a.attempt < 1 OR a.attempt > s.attempt_count
          OR (a.attempt < s.attempt_count AND a.outcome NOT IN ('error','interrupted'))
          OR (a.outcome='running') != (a.ended_at IS NULL)
          OR (a.outcome='error') != (e.episode_id IS NOT NULL)""").fetchone()
        if bad:
            raise ResultStoreError('Inconsistent previous attempt or error records.')

    def statuses(self) -> dict[str, str]:
        """Return execution statuses, independent of search outcomes."""
        return dict(self._db.execute('SELECT episode_id,status FROM episode_status ORDER BY episode_id'))

    def begin_episode(self, episode_id: str, *, retry_errors: bool = False) -> int:
        """Claim pending/interrupted work, or explicitly retry an error.

        Preserve previous attempts and increment the attempt number. Never
        reset a completed episode or claim a still-running attempt.
        """
        with self._transaction():
            row = self._db.execute('SELECT status,attempt_count FROM episode_status WHERE episode_id=?', (episode_id,)).fetchone()
            allowed = ('pending', 'interrupted', 'error') if retry_errors else ('pending', 'interrupted')
            if row is None or row[0] not in allowed:
                raise ResultStoreError('Episode is not eligible to start.')
            attempt = row[1] + 1
            self._db.execute('UPDATE episode_status SET status=?,attempt_count=? WHERE episode_id=?', ('running',attempt,episode_id))
            self._db.execute('INSERT INTO execution_attempts VALUES (?,?,?,?,?)', (episode_id,attempt,_now(),None,'running'))
        return attempt

    def recover_running(self) -> tuple[str, ...]:
        """Close orphaned attempts after the coordinator obtains the OS lock.

        This is one transaction. Completed results are untouched, and the
        original attempt number and timestamps remain available for auditing.
        Never call while another coordinator is executing this directory.
        """
        with self._transaction():
            rows = list(self._db.execute(
                "SELECT episode_id,attempt_count FROM episode_status WHERE status='running' ORDER BY episode_id"))
            for eid, attempt in rows:
                self._require_running(eid, attempt)
                self._finish(eid, attempt, 'interrupted')
        return tuple(eid for eid, _ in rows)

    def committed_timings(self) -> tuple[float, float]:
        """Cumulative simulation/extraction seconds from committed rows only."""
        row = self._db.execute(
            'SELECT COALESCE(SUM(simulation_seconds),0),COALESCE(SUM(extraction_seconds),0) FROM episode_results').fetchone()
        return float(row[0]), float(row[1])

    def audit_completed(self) -> None:
        """Check readable, ordered histories and key controls of every result.

        This validates storage consistency, not the correctness of past
        simulations. No scientific results are replayed or overwritten.
        """
        from ..simulation.belief_diagnostics import BeliefCheckpoint
        from ..simulation.region_history import RegionVisit
        self._verify()
        for eid, status in self.statuses().items():
            if status != 'completed':
                continue
            row = self.read_result(eid)
            try:
                payload = EpisodePayload(
                    self._metadata['experiment_id'], self._metadata['manifest_digest'],
                    self._episodes[eid], tuple(row['summary'].items()),
                    tuple(BeliefCheckpoint(**x) for x in row['belief_checkpoints']),
                    tuple(RegionVisit(**x) for x in row['region_history']),
                    row['simulation_seconds'], row['extraction_seconds'])
                self._validate_payload(payload)
                _json(row)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ResultStoreError(f'Invalid stored result: {eid}') from exc

    def _require_running(self, episode_id: str, attempt: int) -> None:
        """Reject stale worker results and duplicate completion attempts."""
        row = self._db.execute('SELECT status,attempt_count FROM episode_status WHERE episode_id=?', (episode_id,)).fetchone()
        if type(attempt) is not int or row != ('running',attempt):
            raise ResultStoreError('Episode is not running under this attempt.')

    def _finish(self, episode_id: str, attempt: int, status: str) -> None:
        """Update attempt and episode inside the caller's transaction."""
        self._db.execute('UPDATE execution_attempts SET outcome=?,ended_at=? WHERE episode_id=? AND attempt=?', (status,_now(),episode_id,attempt))
        self._db.execute('UPDATE episode_status SET status=? WHERE episode_id=?', (status,episode_id))

    def _validate_payload(self, payload: EpisodePayload) -> None:
        """Check canonical identity, scalar types, controls and history boundaries."""
        if not isinstance(payload, EpisodePayload):
            raise TypeError('Expected an EpisodePayload.')
        eid = payload.episode.episode_id
        if (payload.experiment_id != self._metadata['experiment_id']
                or payload.manifest_digest != self._metadata['manifest_digest']
                or self._episodes.get(eid) != payload.episode):
            raise ResultStoreError('Payload identity or scope mismatch.')
        summary = payload.summary_dict()
        if len(summary) != len(payload.summary) or any(type(k) is not str or type(v) not in (str,int,float,bool,type(None)) for k,v in payload.summary):
            raise ResultStoreError('Invalid scalar summary.')
        m,target,strategy,epsilon,seed = payload.episode.condition_key
        from .experiment_config import StrategyConfig
        settings = self._validated.matrix.config
        expected = dict(strategy_name=strategy, random_seed=seed, target_row=target[0], target_col=target[1],
                        probability_floor=StrategyConfig(strategy,epsilon).epsilon,
                        search_budget=settings.simulation_config(seed).search_budget,
                        P_D=settings.sensor().P_D, belief_is_operational=strategy!='S6',
                        target_selection_mode='explicit')
        if any(k not in summary or summary[k] != v for k,v in expected.items()):
            raise ResultStoreError('Summary contradicts canonical controls.')
        reason = summary.get('termination_reason')
        if reason not in ('detected','budget_exhausted','route_failure','no_progress','impossible_observation') or summary.get('success') is not (reason == 'detected'):
            raise ResultStoreError('Invalid simulation outcome.')
        b = payload.belief_checkpoints
        if len(b)<2 or b[0].reason!='initial' or b[-1].reason!='final' or any(x.reason!='sweep' for x in b[1:-1]):
            raise ResultStoreError('Missing or invalid checkpoint boundaries.')
        if b[-1].observation_count != summary.get('observation_count') or b[-1].completed_sweeps != summary.get('completed_sweeps') or sum(v.completed for v in payload.region_history) != summary.get('completed_sweeps'):
            raise ResultStoreError('History counts contradict summary.')
        for value in (payload.simulation_seconds,payload.extraction_seconds):
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ResultStoreError('Invalid runtime.')

    def commit_episode(self, payload: EpisodePayload, attempt: int) -> float:
        """Commit all scientific records and completion together; return wall time."""
        start = perf_counter()
        self._validate_payload(payload)
        eid = payload.episode.episode_id
        summary = _json(payload.summary_dict())
        checkpoints = [(eid,i,_json(asdict(r))) for i,r in enumerate(payload.belief_checkpoints)]
        visits = [(eid,i,_json(asdict(r))) for i,r in enumerate(payload.region_history)]
        with self._transaction():
            self._require_running(eid,attempt)
            self._db.execute('INSERT INTO episode_results VALUES (?,?,?,?,?,?,?)', (eid,attempt,summary,payload.simulation_seconds,payload.extraction_seconds,len(checkpoints),len(visits)))
            self._db.executemany('INSERT INTO belief_diagnostics VALUES (?,?,?)', checkpoints)
            self._db.executemany('INSERT INTO region_history VALUES (?,?,?)', visits)
            self._finish(eid,attempt,'completed')
        return perf_counter()-start

    def record_error(self, episode_id: str, attempt: int, message: str) -> None:
        """Persist infrastructure failure separately; never create a search result."""
        if not isinstance(message,str) or not message:
            raise ResultStoreError('Expected a nonempty error message.')
        with self._transaction():
            self._require_running(episode_id,attempt)
            self._db.execute('INSERT INTO execution_errors VALUES (?,?,?)', (episode_id,attempt,message))
            self._finish(episode_id,attempt,'error')

    def read_result(self, episode_id: str) -> dict:
        """Read a completed result with ordered compact histories, without replay."""
        row = self._db.execute('SELECT summary_json,simulation_seconds,extraction_seconds,checkpoint_count,visit_count FROM episode_results WHERE episode_id=?', (episode_id,)).fetchone()
        if row is None or self._db.execute('SELECT status FROM episode_status WHERE episode_id=?', (episode_id,)).fetchone() != ('completed',):
            raise ResultStoreError('No completed result for episode.')
        histories = []
        for table,count in zip(('belief_diagnostics','region_history'),row[3:]):
            records = list(self._db.execute(f'SELECT ordinal,record_json FROM {table} WHERE episode_id=? ORDER BY ordinal', (episode_id,)))
            if [i for i,_ in records] != list(range(count)):
                raise ResultStoreError('Missing or unordered history records.')
            histories.append([json.loads(value) for _,value in records])
        return dict(episode_id=episode_id,summary=json.loads(row[0]),simulation_seconds=row[1],extraction_seconds=row[2],belief_checkpoints=histories[0],region_history=histories[1])
