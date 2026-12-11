"""Export a verified Phase 6 experiment plan without executing pilot episodes."""
from collections import Counter
from dataclasses import asdict
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .corruption_configs import PHASE6_CORRUPTIONS
from .experiment_config import (
    EPSILON_VALUES, SCENARIO_EPSILON_IDS, SENSOR_REPETITIONS,
    PHASE6_PROBABILITY_CUTOFF, ExperimentConfig, StrategyConfig,
    EXPERIMENT_GROUPS, strategy_configurations,
)
from .experiment_matrix import ExperimentMatrix, array_fingerprint, build_experiment_matrix
from .episode_identity import EpisodePlan, RULES, build_episode_plan

if TYPE_CHECKING:
    from .preparation_diagnostics import PreparationReport
    from .target_selection import TargetCandidate

SCHEMA_VERSION = 'phase6-manifest-v1'
CSV_NAMES = ('target_registry.csv', 'target_provenance.csv', 'matched_targets.csv',
             'manifest.csv', 'episode_plan.csv', 'skipped_scenarios.csv')


def _json_safe(value: object) -> object:
    """Preserve nonfinite diagnostics as explicit strings, not invalid JSON."""
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    return value


def _write_json(path: Path, payload: object) -> None:
    """Write stable strict JSON with a final newline."""
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True,
                               allow_nan=False) + '\n', encoding='utf-8')


def _write_csv(path: Path, fields: tuple[str, ...], rows: Iterable[dict]) -> None:
    """Stream rows with explicit headers, even if no records are available."""
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


CANDIDATE_FIELDS = ('region_id', 'distance', 'reference_probability', 'corrupted_probability',
                    'reference_region_mass', 'corrupted_region_mass', 'reference_class',
                    'corrupted_class', 'reference_rank', 'corrupted_rank', 'eligibility_labels')


def _candidate(c: 'TargetCandidate') -> dict:
    """Flatten the pre-floor diagnostics without confusing them with episode results."""
    r = c.regional
    return dict(region_id=c.region_id, distance=c.distance,
                reference_probability=c.reference_probability,
                corrupted_probability=c.corrupted_probability,
                reference_region_mass=r.reference_mass, corrupted_region_mass=r.corrupted_mass,
                reference_class=r.reference_class, corrupted_class=r.corrupted_class,
                reference_rank=r.reference_rank, corrupted_rank=r.corrupted_rank,
                eligibility_labels=';'.join(c.eligibility_labels))


def _validate(matrix: ExperimentMatrix, plan: EpisodePlan) -> None:
    """Reject inconsistent plans, dangling links and missing verification evidence."""
    if plan.experiment_id != matrix.experiment_id:
        raise ValueError('Plan belongs to a different experiment.')
    requests = {r.request_id: r for r in matrix.requests}
    episodes = {e.episode_id: e for e in plan.episodes}
    links = {a.request_id: a for a in plan.assignments}
    if (len(requests) != len(matrix.requests) or len(episodes) != len(plan.episodes)
            or len(links) != len(plan.assignments) or requests.keys() != links.keys()):
        raise ValueError('Missing or duplicate request/episode identities.')
    counts = Counter(a.source_episode_id for a in plan.assignments)
    if counts.keys() != episodes.keys():
        raise ValueError('Dangling or unused physical episode.')
    if (tuple(r.rule for r in plan.rules) != RULES
            or plan.unique_named_conditions != matrix.unique_named_conditions
            or sum(r.eliminated for r in plan.rules) != len(requests) - len(episodes)
            or plan.rules[0].eliminated != len(requests) - matrix.unique_named_conditions):
        raise ValueError('Rule accounting mismatch.')
    verified = {r.rule for r in plan.rules if r.witnesses}
    for rule in plan.rules:
        if (rule.eliminated < 0 or rule.skipped_exact_mismatch < 0
                or bool(rule.eliminated) != bool(rule.witnesses)
                or any(w.rule != rule.rule or w.runs != 4 for w in rule.witnesses)):
            raise ValueError('Missing or invalid equivalence evidence.')
    for e in plan.episodes:
        source = requests.get(e.source_request_id)
        if (source is None or source.condition_key != e.condition_key
                or links[e.source_request_id].source_episode_id != e.episode_id
                or links[e.source_request_id].reuse_rules or counts[e.episode_id] != e.request_count
                or e.effective_inputs.compatibility_id != plan.compatibility_id
                or e.effective_inputs.position != source.position):
            raise ValueError('Invalid canonical source or physical episode accounting.')
    for a in plan.assignments:
        r = requests[a.request_id]
        e = episodes[a.source_episode_id]
        if (r.position != e.condition_key[1] or r.sensor_seed != e.condition_key[-1]
                or not set(a.reuse_rules) <= verified
                or (not a.reuse_rules and a.request_id != e.source_request_id)):
            raise ValueError('Invalid reuse assignment.')


def workload_summary(matrix: ExperimentMatrix, plan: EpisodePlan) -> dict:
    """Report actual planned counts and clearly marked nested-scope projections."""
    n, physical, seeds = len(matrix.requests), len(plan.episodes), len(matrix.config.sensor_seeds)
    groups = dict(sorted(Counter(r.group for r in matrix.requests).items()))
    counts = Counter(e.condition_key[-1] for e in plan.episodes)
    # Projection is justified only if all selected seeds have identical episode counts.
    uniform = set(counts) == set(matrix.config.sensor_seeds) and len(set(counts.values())) == 1
    projections = {scope: dict(sensor_seeds=k, analysis_requests=n*k//seeds,
                               unique_named_conditions=plan.unique_named_conditions*k//seeds,
                               physical_episodes=physical*k//seeds,
                               status='projected_not_verified')
                   for scope, k in SENSOR_REPETITIONS.items()
                   if uniform and n % seeds == 0 and plan.unique_named_conditions % seeds == 0
                   and scope != matrix.config.seed_schedule}
    return dict(seed_schedule=matrix.config.seed_schedule, sensor_seeds=seeds,
                group_requests=groups, analysis_requests=n,
                unique_named_conditions=plan.unique_named_conditions,
                physical_episodes=physical, eliminated_requests=n-physical,
                reduction_fraction=(n-physical)/n if n else 0.0,
                per_rule_savings={r.rule:r.eliminated for r in plan.rules},
                verification_runs=plan.verification_runs, completed_pilot_episodes=0,
                physical_episodes_by_seed=dict(counts), projected_scopes=projections,
                runtime_estimate_seconds=None, storage_estimate_bytes=None)


def export_manifest(matrix: ExperimentMatrix, plan: EpisodePlan,
                    reports: Iterable['PreparationReport'], output_dir: Path) -> Path:
    """Export nine reproducible files; require a new output directory.

    Validate links and report identity before writing. The caller must supply
    a plan produced by build_episode_plan; no verification or pilot execution
    is performed here. Delete only our newly created directory on failure.
    """
    reports = tuple(sorted(reports, key=lambda r:r.corruption_id))
    _validate(matrix, plan)
    rebuilt = build_experiment_matrix(reports, matrix.config)
    if rebuilt != matrix:
        raise ValueError('Preparation reports do not match the experiment matrix.')
    del rebuilt
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        _export_files(matrix, plan, reports, directory)
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory


def _export_files(matrix: ExperimentMatrix, plan: EpisodePlan,
                  reports: tuple['PreparationReport', ...], directory: Path) -> None:
    """Serialize validated relations in deterministic order."""
    registry = matrix.registry
    assignments = {a.request_id:a for a in plan.assignments}
    episodes = {e.episode_id:e for e in plan.episodes}
    maps = {c.corruption_id:c for c in PHASE6_CORRUPTIONS}
    matched = {(m.corruption_id,m.target_id):m for m in registry.matched}
    _write_csv(directory/'target_registry.csv', ('target_id','row','col'),
               (dict(target_id=t.target_id,row=t.position[0],col=t.position[1]) for t in registry.targets))
    _write_csv(directory/'target_provenance.csv',
               ('target_id','corruption_id','scenario_label','percentile','row','col',
                'requested_distance','distance_deviation',*CANDIDATE_FIELDS),
               (dict(target_id=p.target_id,corruption_id=p.corruption_id,
                     scenario_label=p.selection.scenario_label,percentile=p.selection.percentile,
                     row=p.selection.candidate.position[0],col=p.selection.candidate.position[1],
                     requested_distance=p.selection.requested_distance,
                     distance_deviation=p.selection.distance_deviation,**_candidate(p.selection.candidate))
                for p in registry.provenance))
    _write_csv(directory/'matched_targets.csv', ('target_id','corruption_id','row','col',
               *CANDIDATE_FIELDS,'epsilon_ids','requested_labels'),
               (dict(target_id=m.target_id,corruption_id=m.corruption_id,row=m.target.position[0],
                     col=m.target.position[1],**_candidate(m.candidate),epsilon_ids=';'.join(m.epsilon_ids),
                     requested_labels=';'.join(x or 'unlabeled' for x in m.requested_labels))
                for m in registry.matched))

    def request_rows() -> Iterable[dict]:
        """Preserve requested metadata independently of the canonical execution."""
        for r in sorted(matrix.requests, key=lambda r:r.request_id):
            a = assignments[r.request_id]; e = episodes[a.source_episode_id]
            m = matched[r.corruption_id,r.target_id]; corruption = maps[r.corruption_id]
            yield dict(request_id=r.request_id, group=r.group, corruption_id=r.corruption_id,
                       corruption_family=corruption.family, alpha=corruption.alpha,
                       target_id=r.target_id,row=r.position[0],col=r.position[1],
                       requested_label=r.requested_label or 'unlabeled',
                       selection_percentile=r.selection_percentile,
                       strategy=r.strategy_config.strategy,epsilon_id=r.strategy_config.epsilon_id,
                       epsilon=r.strategy_config.epsilon,sensor_seed=r.sensor_seed,
                       **_candidate(m.candidate), source_episode_id=e.episode_id,
                       source_request_id=e.source_request_id,reuse_rules=';'.join(a.reuse_rules),
                       planned_reuse=r.request_id != e.source_request_id,status='planned')
    _write_csv(directory/'manifest.csv', ('request_id','group','corruption_id','corruption_family',
               'alpha','target_id','row','col','requested_label','selection_percentile','strategy',
               'epsilon_id','epsilon','sensor_seed',*CANDIDATE_FIELDS,'source_episode_id',
               'source_request_id','reuse_rules','planned_reuse','status'),request_rows())

    def episode_rows() -> Iterable[dict]:
        """Write only canonical execution inputs, not analysis labels."""
        for e in sorted(plan.episodes,key=lambda e:e.episode_id):
            m,t,s,eps,seed = e.condition_key
            effective = asdict(e.effective_inputs); del effective['position']
            yield dict(episode_id=e.episode_id,source_request_id=e.source_request_id,
                       corruption_id=m,row=t[0],col=t[1],strategy=s,epsilon_id=eps,
                       epsilon=StrategyConfig(s,eps).epsilon,sensor_seed=seed,
                       request_count=e.request_count,effective_inputs_id=e.effective_inputs.fingerprint,
                       **effective,status='planned')
    _write_csv(directory/'episode_plan.csv', ('episode_id','source_request_id','corruption_id',
               'row','col','strategy','epsilon_id','epsilon','sensor_seed','request_count',
               'effective_inputs_id','compatibility_id','policy','controls_id','sensor_id',
               'initial_belief','initial_weights','target_valid_mask','uav_traversable_mask',
               'reachable_mask','status'),episode_rows())
    _write_csv(directory/'skipped_scenarios.csv', ('corruption_id','scenario_label','candidate_count',
               'selected_count','shortfall','reason'),
               (dict(corruption_id=r.corruption_id,scenario_label=s.scenario_label,
                     candidate_count=s.candidate_count,selected_count=len(s.selections),
                     shortfall=s.shortfall,reason=s.unavailable_reason or 'Insufficient distinct eligible cells.')
                for r in reports for s in r.selections if s.shortfall))
    _write_json(directory/'equivalence_report.json',dict(experiment_id=matrix.experiment_id,
                compatibility_id=plan.compatibility_id,verification_runs=plan.verification_runs,
                rules=[dict(**asdict(r),status=r.status) for r in plan.rules]))
    _write_json(directory/'workload_summary.json',workload_summary(matrix,plan))
    # File digests allow the future runner to detect modified plan inputs.
    checksums = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(directory.iterdir())}
    _write_json(directory/'experiment_config.json',dict(schema_version=SCHEMA_VERSION,
                experiment_id=matrix.experiment_id,protocol_id=matrix.protocol_id,
                compatibility_id=plan.compatibility_id,experiment=asdict(matrix.config),
                sensor_seeds=matrix.config.sensor_seeds,simulation_config=asdict(matrix.config.simulation_config()),
                sensor=asdict(matrix.config.sensor()),probability_cutoff=PHASE6_PROBABILITY_CUTOFF,
                epsilon_values=dict(EPSILON_VALUES),scenario_epsilon_ids={k or 'unlabeled':v for k,v in SCENARIO_EPSILON_IDS.items()},
                seed_schedule_sizes=dict(SENSOR_REPETITIONS),
                strategy_rules={g:{label or 'unlabeled':[asdict(s) for s in strategy_configurations(g,levels)]
                                   for label,levels in SCENARIO_EPSILON_IDS.items()} for g in EXPERIMENT_GROUPS},
                reference_generator=dict(name='gaussian_mixture_heatmap',size=100),
                corruptions=[asdict(c) for c in PHASE6_CORRUPTIONS],
                prepared_maps={r.corruption_id:dict(metadata=r.scenario.metadata,
                    metrics=asdict(r.metrics),arrays={name:array_fingerprint(getattr(r.scenario,name))
                        for name in ('ground_truth','corrupted_prior','uniform_prior','target_valid_mask',
                                     'uav_traversable_mask','reachable_mask')}) for r in reports},
                output_policy=dict(export_region_history=True,export_belief_checkpoints=True,
                                   plots=False,animations=False),file_sha256=checksums,
                execution_status='not_started'))


def main() -> None:
    """Prepare maps, verify representative pairs and export the planned workload."""
    from .preparation_diagnostics import prepare_diagnostics
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-schedule', choices=tuple(SENSOR_REPETITIONS), default='pilot')
    parser.add_argument('--log-belief-entropy', action='store_true')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output directory already exists.')
    reports = prepare_diagnostics()
    matrix = build_experiment_matrix(reports,ExperimentConfig(args.seed_schedule,args.log_belief_entropy))
    plan = build_episode_plan(matrix,reports)
    export_manifest(matrix,plan,reports,args.output_dir)
    print(f'Experiment ID: {matrix.experiment_id}')
    print(f'Analysis requests: {len(matrix.requests)}')
    print(f'Unique physical episodes: {len(plan.episodes)}')
    print(f'Validation-only simulations: {plan.verification_runs}')
    print(f'Exported 9 files to {args.output_dir}')
    print('Pilot execution: not started')


if __name__ == '__main__':
    main()
