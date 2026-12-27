"""Prepare a matched Phase 1 plan or explicitly execute selected cases."""
import argparse
import csv
import json
import platform
import subprocess
from contextlib import ExitStack
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path

import numpy as np

from ..simulation.simulator import Simulator
from .decision_diagnostics import DecisionRecorder, PAIRS, first_divergence, summarize_flight
from .phase1_inputs import POLICIES, digest, load_study, require

DEADLINES = (5000, 10000, 15000, 20000)


def _environment():
    package = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=package,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    files = {str(p.relative_to(package)): digest(p) for folder in
             ('game_plan_3', 'simulation', 'search_strategies', 'belief_map_updating')
             for p in sorted((package / folder).rglob('*.py'))}
    return dict(git_head=head, source_sha256=files, python=platform.python_version(),
                numpy=np.__version__, platform=platform.platform())


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _csv(stack, path):
    stream = stack.enter_context(path.open('x', newline='', encoding='utf-8'))
    writer = None

    def write(row):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    return write


def _finish(out, **stats):
    # The summary is the completion marker. Partial output never receives one.
    stats['sha256'] = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    _json(out / 'summary.tmp', stats)
    (out / 'summary.tmp').rename(out / 'summary.json')
    return stats


def _settings(study):
    return dict(archive=study.provenance, environment=_environment(),
                simulation=asdict(study.config), sensor=asdict(study.sensor),
                policies=list(POLICIES), pairs=[list(p) for p in PAIRS], deadlines=list(DEADLINES))


def prepare(study, out):
    out.mkdir(parents=True, exist_ok=False)
    _json(out / 'settings.json', _settings(study))
    with ExitStack() as stack:
        write = _csv(stack, out / 'cases.csv')
        for c in study.cases:
            write(dict(case_id=c.case_id, **asdict(c),
                       **{s + '_source': study.baselines[c.case_id, s]['source_episode_id']
                          for s in ('S2', 'S3')}))
    n = len(study.cases)
    return _finish(out, status='prepared', cases=n, corrupted_cases=sum(
        c.map_id != 'C0' for c in study.cases), historical_outcomes=len(study.baselines),
        planned_outcomes=n * len(POLICIES), planned_comparisons=n * len(PAIRS),
        simulations_executed=0)


def outcome(r):
    require(r.termination_reason.value in ('detected', 'budget_exhausted'),
            f'Unexpected termination: {r.termination_reason.value}')
    n = r.target_cell_observation_count
    require(not r.success or n > 0, 'Hit without a target observation')
    return dict(**r.summary(), ever_observed=n > 0, first_hit=r.success and n == 1,
                later_hit=r.success and n > 1, first_miss=n > 0 and not (r.success and n == 1),
                repeat_opportunity=n >= 2, observed_without_detection=n > 0 and not r.success,
                penalized_distance=r.distance_traveled if r.success else r.config.search_budget)


def checkpoints(r, deadlines=DEADLINES):
    """Cumulative through each distance, including hits exactly at the boundary."""
    seen, regions = set(), set()
    oi = vi = 0
    for d in deadlines:
        while oi < len(r.observations) and r.observations[oi].total_distance <= d:
            seen.add(r.observations[oi].position)
            oi += 1
        while vi < len(r.region_history) and r.region_history[vi].selection_distance <= d:
            regions.add(r.region_history[vi].region_id)
            vi += 1
        yield dict(deadline=d, detected_by=r.success and r.distance_traveled <= d,
                   still_searching=r.distance_traveled > d, unique_cells=len(seen),
                   observations=oi, selections=vi, region_revisits=vi - len(regions))


def differences(row, reference):
    bad = []
    for key, expected in reference.items():
        if key == 'source_episode_id':
            continue
        value = row[key]
        if key.endswith('distance') or key == 'distance_traveled':
            same = value is None if expected == '' else (
                value is not None and isclose(value, float(expected), abs_tol=1e-8, rel_tol=0))
        else:
            same = str(value) == expected
        if not same:
            bad.append(key)
    return bad


def _run_case(study, case, save_result, save_checkpoint, diagnostics):
    prior, valid, traversable = study.maps[case.map_id]
    config = replace(study.config, random_seed=case.seed)
    traces = {}
    for name in POLICIES:
        recorder = DecisionRecorder(name)
        result = Simulator(config, study.sensor, recorder, name).run(
            prior, (case.row, case.col), target_valid_mask=valid, uav_traversable_mask=traversable)
        traces[name] = summarize_flight(case.map_id, recorder, result)
        row = outcome(result)
        ref = study.baselines[case.case_id, name] if name in ('S2', 'S3') else None
        bad = differences(row, ref) if ref else []
        save_result(dict(case_id=case.case_id, **asdict(case), **row,
                         historical_source=ref['source_episode_id'] if ref else '',
                         mismatched_fields='|'.join(bad)))
        require(not bad, f'{case.case_id} {name} historical mismatch: {bad}')
        for record in checkpoints(result):
            save_checkpoint(dict(case_id=case.case_id, strategy_name=name, **record))
        del result
    for left, right in PAIRS:
        record = first_divergence(traces[left], traces[right])
        diagnostics.write(json.dumps(dict(case_id=case.case_id, **record), allow_nan=False) + '\n')
        require(record['status'] != 'physical_mismatch',
                f'Physical mismatch in {case.case_id} {left}/{right}')


def execute(study, plan, out, ids):
    """Only execute the explicitly selected scope. Never append to an old run."""
    summary = json.loads((plan / 'summary.json').read_text())
    require(summary['status'] == 'prepared' and summary['cases'] == len(study.cases),
            'Expected a completed preparation')
    for file in ('settings.json', 'cases.csv'):
        require(digest(plan / file) == summary['sha256'][file], f'Plan changed: {file}')
    saved = json.loads((plan / 'settings.json').read_text())
    current = json.loads(json.dumps(_settings(study)))
    # An unchanged executable tree may be committed after preparation.
    # Keep both Git revisions in provenance and compare the actual Python hashes.
    for settings in (saved, current):
        settings['environment'].pop('git_head', None)
    require(saved == current, 'Inputs, code or runtime changed. Prepare a new plan.')
    index = {c.case_id: c for c in study.cases}
    require(ids and len(set(ids)) == len(ids) and set(ids) <= index.keys(), 'Invalid case selection')
    out.mkdir(parents=True, exist_ok=False)
    _json(out / 'run.json', dict(plan_sha256=digest(plan / 'summary.json'),
                                 case_ids=ids, settings=_settings(study)))
    with ExitStack() as stack:
        results = _csv(stack, out / 'outcomes.csv')
        points = _csv(stack, out / 'checkpoints.csv')
        diagnostics = stack.enter_context((out / 'divergences.jsonl').open('x', encoding='utf-8'))
        for case_id in ids:
            _run_case(study, index[case_id], results, points, diagnostics)
    return _finish(out, status='completed', cases=len(ids), simulations_executed=len(ids)*len(POLICIES),
                   historical_checks=len(ids)*2, comparisons=len(ids)*len(PAIRS))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'run'):
        sub = commands.add_parser(command)
        sub.add_argument('--results', type=Path, default=Path('results'))
        sub.add_argument('--out', type=Path, required=True)
        if command == 'run':
            sub.add_argument('--plan', type=Path, required=True)
            scope = sub.add_mutually_exclusive_group(required=True)
            scope.add_argument('--case', action='append', help='Exact case ID, repeatable')
            scope.add_argument('--all', action='store_true')
    args = parser.parse_args(argv)
    root, out = args.results.resolve(), args.out.resolve()
    require(not out.exists(), 'Choose a new output directory.')
    archived = (root / 'phase6_controlled_execution').resolve()
    require(not out.is_relative_to(archived) and not any(
        parent.parent == root and parent.name.startswith('phase6_')
        for parent in (out, *out.parents)), 'Keep output outside historical directories.')
    if args.command == 'run':
        require(not out.is_relative_to(args.plan.resolve()), 'Keep runs outside the plan.')
    study = load_study(root)
    if args.command == 'prepare':
        report = prepare(study, out)
    else:
        ids = [c.case_id for c in study.cases] if args.all else args.case
        report = execute(study, args.plan, out, ids)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
