"""Reconstruct requested conditions from audited canonical results without replay."""
from __future__ import annotations

from collections import Counter
import csv
from io import StringIO
from typing import Mapping

# Only fields demonstrated equivalent by the approved physical identity rules.
PHYSICAL_FIELDS = tuple('''termination_reason success search_budget P_D distance_traveled
 distance_to_detection remaining_budget transit_distance sweep_distance observation_count
 bayesian_update_count completed_sweeps interrupted_region region_revisits immediate_revisits
 unique_regions_completed unique_valid_cells_observed coverage_fraction initial_target_probability
 final_target_probability initial_zero_support_count target_region_id first_target_region_selection_distance
 first_target_region_entry_distance first_target_cell_observation_distance target_cell_observation_count
 target_region_selection_count initial_target_region_probability final_target_region_probability
 initial_target_region_rank final_target_region_rank failure_class'''.split())
POLICY_FIELDS = ('prior_type', 'uses_probability_for_selection', 'updates_belief',
                 'belief_is_operational', 'uses_corrupted_prior')
SUMMARY_FIELDS = ('strategy_name', 'random_seed', 'probability_floor', *PHYSICAL_FIELDS,
                  *POLICY_FIELDS, 'scenario_corruption', 'scenario_alpha', 'target_seed',
                  'target_selection_mode', 'corruption_seed', 'target_row', 'target_col',
                  'scenario_whole_map_tv', 'pre_floor_zero_support_count', 'pre_floor_target_probability')
MAP_METRICS = ('corrupted_entropy_bits', 'corrupted_zero_count', 'entropy_change_bits',
               'jensen_shannon_divergence_bits', 'lost_reference_mass', 'reference_entropy_bits',
               'reference_zero_count', 'regional_spearman', 'total_variation')
ANALYSIS_FIELDS = ('execution_status', 'result_available', 'canonical_strategy',
                   'canonical_corruption_id', 'canonical_epsilon_id', 'canonical_epsilon',
                   'canonical_request_count', *POLICY_FIELDS, 'scenario_whole_map_tv',
                   'corruption_seed', 'pre_floor_zero_support_count', 'pre_floor_target_probability',
                   'cell_probability_ratio', 'region_probability_ratio',
                   *('map_'+key for key in MAP_METRICS), *PHYSICAL_FIELDS)


def archive_rows(data: bytes) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Read the already validated canonical CSV without losing label strings."""
    reader = csv.DictReader(StringIO(data.decode('utf-8'), newline=''))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError('Invalid archive header.')
    rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Invalid archive row.')
    return tuple(reader.fieldnames), rows


def reconstruct(requests: list[dict[str, str]], episodes: list[dict[str, str]],
                statuses: Mapping[str, str], summaries: Mapping[str, dict],
                prepared_maps: Mapping[str, dict]) -> list[dict]:
    """Restore only selected requests, including explicit missing-result states.

    Manifest labels own requested conditions. Canonical summaries own physical
    metrics. Map diagnostics and pre-floor values refer to the requested map.
    S6 belief metrics remain placeholder values and are flagged nonoperational.
    """
    from ..run_simulation import strategy_metadata
    from .map_metrics import probability_ratio
    by_id = {row['episode_id']: row for row in episodes}
    if len(by_id) != len(episodes) or len({r['request_id'] for r in requests}) != len(requests):
        raise ValueError('Duplicate archive identity.')
    if not set(statuses) <= by_id.keys() or set(summaries) != {k for k,v in statuses.items() if v == 'completed'}:
        raise ValueError('Result availability contradicts execution scope.')
    if not set(statuses.values()) <= {'pending','running','completed','error','interrupted'}:
        raise ValueError('Unknown execution status.')
    counts = Counter(r['source_episode_id'] for r in requests)
    if set(counts) != set(by_id) or any(counts[k] != int(e['request_count']) for k,e in by_id.items()):
        raise ValueError('Manifest fanout mismatch.')
    output = []
    for request in requests:
        eid = request['source_episode_id']
        if eid not in statuses:
            continue
        episode = by_id[eid]
        if any(request[k] != episode[k] for k in ('row','col','sensor_seed','source_request_id')):
            raise ValueError('Canonical request link mismatch.')
        available = eid in summaries
        summary = summaries.get(eid, {})
        policy = strategy_metadata(request['strategy'])
        metadata = prepared_maps[request['corruption_id']]['metadata']
        metrics = prepared_maps[request['corruption_id']]['metrics']
        if available and set(summary) != set(SUMMARY_FIELDS):
            raise ValueError('Unexpected scientific summary schema.')
        if available and summary['belief_is_operational'] != policy['belief_is_operational']:
            raise ValueError('Incompatible operational belief semantics.')
        # For policies ignoring corruption, the original initialized prior is
        # already the pre-floor prior (these strategies have epsilon zero).
        pre_count = metadata['pre_floor_zero_support_count'] if policy['uses_corrupted_prior'] else summary.get('initial_zero_support_count')
        pre_prob = float(request['corrupted_probability']) if policy['uses_corrupted_prior'] else summary.get('initial_target_probability')
        row = dict(request, execution_status=statuses[eid], result_available=available,
                   canonical_strategy=episode['strategy'], canonical_corruption_id=episode['corruption_id'],
                   canonical_epsilon_id=episode['epsilon_id'], canonical_epsilon=episode['epsilon'],
                   canonical_request_count=int(episode['request_count']), **policy,
                   scenario_whole_map_tv=metadata['whole_map_tv'], corruption_seed=metadata['corruption_seed'],
                   pre_floor_zero_support_count=pre_count, pre_floor_target_probability=pre_prob,
                   cell_probability_ratio=probability_ratio(float(request['reference_probability']), float(request['corrupted_probability'])),
                   region_probability_ratio=probability_ratio(float(request['reference_region_mass']), float(request['corrupted_region_mass'])),
                   **{'map_'+k: metrics[k] for k in MAP_METRICS},
                   **{k: summary.get(k) for k in PHYSICAL_FIELDS})
        output.append(row)
    return output
