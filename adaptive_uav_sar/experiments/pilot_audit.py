"""Audit the completed synthetic pilot without replaying or replacing results."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from typing import Mapping

from .analysis_reconstruction import ANALYSIS_FIELDS, archive_rows, reconstruct
from .batch_exports import _csv, _write_physical
from .batch_runner import _open_execution, execution_purpose
from .coordinator_lock import coordinator_lock
from .manifest_loader import _strict_json
from .result_store import ResultStore

EXPORTS = ('analysis_results.csv', 'episode_results.csv', 'execution_status.csv',
           'histories/belief_diagnostics.csv', 'histories/region_history.csv')


def require(condition: bool, message: str) -> None:
    """Fail explicitly even when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def digest_file(path: Path) -> str:
    """Hash a file incrementally without loading the entire artifact."""
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_metrics(row: Mapping) -> None:
    """Check conservative physical invariants and ordered checkpoint counters."""
    s = row['summary']
    distance = s['distance_traveled']
    require(0 <= distance <= s['search_budget'] + 1e-7, 'Distance outside budget')
    require(math.isclose(distance, s['transit_distance'] + s['sweep_distance'], abs_tol=1e-7), 'Distance components disagree')
    require(math.isclose(s['search_budget'], distance + s['remaining_budget'], abs_tol=1e-7), 'Budget accounting disagrees')
    require(0 <= s['coverage_fraction'] <= 1, 'Invalid coverage')
    detection = s['distance_to_detection']
    require((detection is not None) == s['success'], 'Detection distance disagrees with success')
    if detection is not None:
        require(math.isclose(detection, distance, abs_tol=1e-7), 'Detection distance differs from termination distance')
    for key in ('initial_target_probability','final_target_probability','initial_target_region_probability','final_target_region_probability'):
        require(0 <= s[key] <= 1 + 1e-12, f'Invalid probability: {key}')
    for key in ('observation_count','bayesian_update_count','completed_sweeps','target_cell_observation_count','target_region_selection_count'):
        require(type(s[key]) is int and s[key] >= 0, f'Invalid counter: {key}')
    require(s['bayesian_update_count'] <= s['observation_count'] and s['target_cell_observation_count'] <= s['observation_count'], 'Observation counters disagree')
    history = row['belief_checkpoints']
    for key in ('observation_count','completed_sweeps','total_distance','bayesian_update_count'):
        values = [b[key] for b in history]
        require(all(a <= b + 1e-9 for a,b in zip(values,values[1:])), f'Nonmonotonic checkpoint: {key}')
    require(math.isclose(history[-1]['total_distance'], distance, abs_tol=1e-7), 'Final checkpoint distance disagrees')
    require(history[-1]['bayesian_update_count'] == s['bayesian_update_count'], 'Final update counter disagrees')


def subset_digest(db: sqlite3.Connection, ids: set[str] | None = None) -> str:
    """Match the benchmark digest format, optionally selecting a known scope."""
    digest = sha256()
    for query in ('SELECT episode_id,summary_json FROM episode_results ORDER BY episode_id',
                  'SELECT * FROM belief_diagnostics ORDER BY episode_id,ordinal',
                  'SELECT * FROM region_history ORDER BY episode_id,ordinal'):
        digest.update(query.encode())
        for row in db.execute(query):
            if ids is None or row[0] in ids:
                digest.update(json.dumps(row,separators=(',',':')).encode()+b'\n')
    return digest.hexdigest()


def check_benchmark(db: sqlite3.Connection, report: dict, experiment_id: str,
                    manifest_digest: str, scope: set[str]) -> dict:
    """Verify exact scientific equality with the earlier independent runs."""
    require(report['experiment_id'] == experiment_id and report['manifest_digest'] == manifest_digest, 'Benchmark identity mismatch')
    checked = {}
    for size, ids in report['scopes'].items():
        selected = set(ids)
        require(len(ids) == len(selected) == int(size) and selected <= scope, 'Invalid benchmark scope')
        actual = subset_digest(db, selected)
        records = [r for r in report['records'] if r['size'] == int(size)]
        require(bool(records) and all(r['scientific_sha256'] == actual for r in records), f'Benchmark scientific mismatch: {size}')
        checked[size] = dict(episodes=len(selected), configurations=len(records), scientific_sha256=actual)
    require(bool(checked), 'Missing benchmark scopes')
    return checked


def audit_pilot(directory: Path, benchmark_report: Path | None = None) -> dict:
    """Check immutable inputs, durable results and every exported CSV under lock.

    Regenerate expected CSVs in a temporary directory, not the pilot directory.
    The existing store is opened for verification and put in query-only mode.
    No execution or recovery methods are called.
    """
    directory = Path(directory).resolve()
    with coordinator_lock(directory):
        validated, scope = _open_execution(directory)
        require(execution_purpose(validated, scope) == 'full_pilot', 'Expected full pilot execution')
        config = _strict_json((directory/'execution_config.json').read_bytes())
        state = _strict_json((directory/'execution_summary.json').read_bytes())
        export = _strict_json((directory/'exports/export_summary.json').read_bytes())
        experiment_id = validated.matrix.experiment_id
        req_fields, requests = archive_rows(validated.artifacts['manifest.csv'])
        ep_fields, episodes = archive_rows(validated.artifacts['episode_plan.csv'])
        require(set(scope) == {e['episode_id'] for e in episodes} and len(scope) == len(episodes), 'Incomplete physical scope')
        counts = dict(completed=len(scope),pending=0,running=0,error=0,interrupted=0)
        expected_export = dict(schema_version='phase6-export-v1',experiment_id=experiment_id,
            manifest_digest=validated.manifest_digest,purpose='full_pilot',selected_physical_episodes=len(scope),
            completed_physical_episodes=len(scope),selected_analysis_requests=len(requests),completed_analysis_requests=len(requests),
            total_planned_episodes=len(episodes),total_planned_requests=len(requests),status_counts=counts)
        require(all(export.get(k) == v for k,v in expected_export.items()), 'Export summary mismatch')
        require(state.get('experiment_id') == experiment_id and state.get('purpose') == 'full_pilot' and state.get('selected') == len(scope) and all(state.get(k)==v for k,v in counts.items()), 'Execution summary mismatch')
        db_path = directory/'execution.sqlite3'
        with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True) as db:
            require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'SQLite integrity check failed')
            require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'SQLite foreign key check failed')
            attempts = dict(db.execute('SELECT outcome,COUNT(*) FROM execution_attempts GROUP BY outcome'))
            require(attempts.get('completed') == len(scope), 'Completed attempt count mismatch')
            scientific = subset_digest(db)
            matched = check_benchmark(db,_strict_json(Path(benchmark_report).read_bytes()),experiment_id,validated.manifest_digest,set(scope)) if benchmark_report else None
        hashes = export['file_sha256']
        require(set(hashes) == set(EXPORTS), 'Unexpected export inventory')
        for name in EXPORTS:
            require(digest_file(directory/'exports'/name) == hashes[name], f'Export checksum mismatch: {name}')
        with ResultStore(db_path,validated,scope) as store:
            store._db.execute('PRAGMA query_only=ON')
            store.audit_completed()
            statuses = store.statuses()
            require(statuses == dict.fromkeys(scope,'completed'), 'Incomplete durable results')
            for key, actual in zip(('simulation_seconds','extraction_seconds'),store.committed_timings()):
                require(math.isclose(state[key],actual,rel_tol=1e-9,abs_tol=1e-8), f'Timing mismatch: {key}')
            termination_counts: Counter = Counter()
            history_counts = dict(belief_checkpoints=0,region_history=0)
            for eid in scope:
                row = store.read_result(eid)
                try:
                    check_metrics(row)
                except ValueError as exc:
                    raise ValueError(f'{eid}: {exc}') from exc
                termination_counts[row['summary']['termination_reason']] += 1
                for key in history_counts:
                    history_counts[key] += len(row[key])
            with tempfile.TemporaryDirectory(prefix='sar-audit-') as tmp:
                staging = Path(tmp)
                _csv(staging/'execution_status.csv',(*ep_fields,'execution_status'),(dict(e,execution_status=statuses[e['episode_id']]) for e in episodes))
                summaries = _write_physical(staging,store,episodes,ep_fields,statuses)
                maps = json.loads(validated.artifacts['experiment_config.json'])['prepared_maps']
                analysis = reconstruct(requests,episodes,statuses,summaries,maps)
                require(len(analysis)==len(requests) and all(r['result_available'] for r in analysis), 'Incomplete reconstructed requests')
                _csv(staging/'analysis_results.csv',(*req_fields,*ANALYSIS_FIELDS),analysis)
                for name in EXPORTS:
                    require(digest_file(staging/name)==hashes[name],f'Export differs from database/manifest: {name}')
        return dict(schema_version='phase6-pilot-audit-v1',status='passed',experiment_id=experiment_id,
            manifest_digest=validated.manifest_digest,compatibility_id=validated.plan.compatibility_id,
            physical_episodes=len(scope),analysis_requests=len(requests),attempt_outcomes=attempts,
            termination_counts=dict(termination_counts),history_counts=history_counts,scientific_sha256=scientific,
            file_sha256=hashes,benchmark_matches=matched,provenance=config.get('provenance'),
            execution_summary=state,artifact_bytes=sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),
            simulations_executed=0,limitations=['Consistency audit, not independent replay of all simulations.',
            'Export regeneration shares the validated production reconstruction code.'])


def main() -> int:
    """Write a new report outside the execution directory after a passing audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--benchmark-report',type=Path)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    require(not args.report.resolve().is_relative_to(args.output_dir.resolve()), 'Write audit report outside execution directory')
    require(not args.report.exists(), 'Audit report already exists')
    report = audit_pilot(args.output_dir,args.benchmark_report)
    with args.report.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')
    print(f"Pilot audit PASSED: {report['physical_episodes']} episodes, {report['analysis_requests']} requests; zero simulations executed.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
