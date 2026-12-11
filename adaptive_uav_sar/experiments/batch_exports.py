"""Export an idle audited execution directory as deterministic analysis CSVs."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
import csv
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from typing import Iterable, Iterator

from .analysis_reconstruction import ANALYSIS_FIELDS, SUMMARY_FIELDS, archive_rows, reconstruct
from .batch_runner import _open_execution, execution_purpose
from .coordinator_lock import coordinator_lock
from .result_store import ResultStore


@contextmanager
def _writer(path: Path, columns: tuple[str, ...]) -> Iterator[csv.DictWriter]:
    """Write explicit headers even for empty datasets; None becomes blank."""
    if len(set(columns)) != len(columns):
        raise ValueError('Duplicate export column.')
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        yield writer


def _csv(path: Path, columns: tuple[str, ...], rows: Iterable[dict]) -> None:
    """Write a deterministic flat table."""
    with _writer(path, columns) as writer:
        writer.writerows(rows)


def _write_physical(staging: Path, store: ResultStore, selected: list[dict],
                    ep_fields: tuple[str, ...], statuses: dict[str,str]) -> dict[str,dict]:
    """Stream histories once per physical episode; retain only scalar summaries."""
    from ..simulation.belief_diagnostics import BeliefCheckpoint
    from ..simulation.region_history import RegionVisit

    summaries: dict[str,dict] = {}
    histories = staging/'histories'
    histories.mkdir()
    with ExitStack() as stack:
        episode_writer = stack.enter_context(_writer(staging/'episode_results.csv',
            (*ep_fields,*SUMMARY_FIELDS,'simulation_seconds','extraction_seconds')))
        belief_writer = stack.enter_context(_writer(histories/'belief_diagnostics.csv',
            ('episode_id','ordinal','belief_is_operational',*(f.name for f in fields(BeliefCheckpoint)))))
        region_writer = stack.enter_context(_writer(histories/'region_history.csv',
            ('episode_id','ordinal','belief_is_operational',*(f.name for f in fields(RegionVisit)))))
        for episode in selected:
            eid = episode['episode_id']
            if statuses[eid] != 'completed':
                continue
            result = store.read_result(eid)
            summary = result['summary']
            if set(summary) != set(SUMMARY_FIELDS):
                raise ValueError('Unexpected scientific summary schema.')
            summaries[eid] = summary
            episode_writer.writerow(dict(episode, **summary,
                simulation_seconds=result['simulation_seconds'], extraction_seconds=result['extraction_seconds']))
            for writer, key in ((belief_writer,'belief_checkpoints'),(region_writer,'region_history')):
                writer.writerows(dict(episode_id=eid,ordinal=i,
                    belief_is_operational=summary['belief_is_operational'],**item)
                    for i,item in enumerate(result[key]))
    return summaries


def export_batch(output_dir: Path, *, export_dir: Path | None = None) -> dict:
    """Export selected scope without executing, recovering or changing results.

    Lock excludes cooperating writers. Stage all files together; refuse an
    existing destination. Histories remain keyed by physical episode ID only.
    The export summary is published last as a completion marker.
    """
    directory = Path(output_dir).resolve()
    destination = directory / 'exports' if export_dir is None else Path(export_dir).resolve()
    if any(destination.is_relative_to(directory / name) for name in ('inputs','scenarios')):
        raise ValueError('Cannot export inside immutable input or scenario directories.')
    with coordinator_lock(directory):
        if destination.exists():
            raise FileExistsError(destination)
        validated, scope = _open_execution(directory)
        req_fields, requests = archive_rows(validated.artifacts['manifest.csv'])
        ep_fields, episodes = archive_rows(validated.artifacts['episode_plan.csv'])
        config = json.loads(validated.artifacts['experiment_config.json'])
        with ResultStore(directory / 'execution.sqlite3', validated, scope) as store:
            store.audit_completed()
            statuses = store.statuses()
            selected = [e for e in episodes if e['episode_id'] in statuses]
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix='.sar-export-', dir=destination.parent))
            try:
                _csv(staging/'execution_status.csv', (*ep_fields,'execution_status'),
                     (dict(e,execution_status=statuses[e['episode_id']]) for e in selected))
                summaries = _write_physical(staging,store,selected,ep_fields,statuses)
                analysis = reconstruct(requests, episodes, statuses, summaries, config['prepared_maps'])
                _csv(staging/'analysis_results.csv', (*req_fields,*ANALYSIS_FIELDS), analysis)
                counts = Counter(statuses.values())
                summary = dict(schema_version='phase6-export-v1', experiment_id=validated.matrix.experiment_id,
                               manifest_digest=validated.manifest_digest, purpose=execution_purpose(validated, scope),
                               selected_physical_episodes=len(scope), completed_physical_episodes=len(summaries),
                               selected_analysis_requests=len(analysis), completed_analysis_requests=sum(r['result_available'] for r in analysis),
                               total_planned_requests=len(requests), total_planned_episodes=len(episodes),
                               status_counts={s:counts[s] for s in ('pending','running','completed','error','interrupted')},
                               file_sha256={str(p.relative_to(staging)):sha256(p.read_bytes()).hexdigest() for p in sorted(staging.rglob('*.csv'))})
                (staging/'export_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
                # Reserve the destination exclusively before publishing staged files.
                destination.mkdir(exist_ok=False)
                try:
                    for child in sorted(staging.iterdir()):
                        if child.name != 'export_summary.json':
                            child.rename(destination/child.name)
                    (staging/'export_summary.json').rename(destination/'export_summary.json')
                except BaseException:
                    shutil.rmtree(destination)
                    raise
            finally:
                shutil.rmtree(staging)
    return summary
