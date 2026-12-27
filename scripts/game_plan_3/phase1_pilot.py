"""Game Plan 3 Step 1.5. Run from the repository root. No changes to the plan."""
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from adaptive_uav_sar.game_plan_3.phase1 import DEADLINES, PAIRS, execute
from adaptive_uav_sar.game_plan_3.phase1_inputs import (
    MAPS, POLICIES, digest, load_study, require, rows)

# Fixed before running. Stress cases are excluded from timing projections.
STRESS = ['C0_R017_C019_1000', 'C1_R034_C054_1017',
          'C2_R060_C077_1017', 'C6_R020_C029_1017']
CASE_SHA = '99b3bbcd9e5a15442616279c83436f7eb74398923110dff3286c1049faad5a12'


def select(plan):
    from hashlib import sha256
    path = plan / 'cases.csv'
    require(digest(path) == CASE_SHA, 'Expected the verified Step 1.4 cases.csv')
    groups = {m: [] for m in MAPS}
    for r in rows(path):
        if r['case_id'] not in STRESS:
            groups[r['map_id']].append(r['case_id'])
    # Order by a fixed hash rather than the archive's coordinate/seed sort order.
    def order(key):
        return sha256(('gp3-step15-v1/' + key).encode()).digest()
    sample = [k for m in MAPS for k in sorted(groups[m], key=order)[:6]]
    return {'stress': list(STRESS), 'timing': sample}


def run_batches(study, plan, root, groups):
    elapsed = {}
    for name, ids in groups.items():
        print(f'Running {name}: {len(ids)} cases, {5*len(ids)} flights', flush=True)
        start = time.perf_counter()
        execute(study, plan, root / name, ids)
        elapsed[name] = time.perf_counter() - start
        print(f'{name} complete in {elapsed[name]:.2f} seconds', flush=True)
    (root / 'timing.json').write_text(json.dumps(elapsed, indent=2))


def flag(row, key):
    require(row[key] in ('True', 'False'), f'Invalid flag {key}')
    return row[key] == 'True'


def check_outcome(row):
    n = int(row['target_cell_observation_count'])
    hit = flag(row, 'success')
    d = float(row['distance_traveled'])
    require(n >= int(hit) and (row['termination_reason'] == ('detected' if hit else 'budget_exhausted')),
            'Invalid terminal event')
    require(0 <= d <= 20000 and float(row['penalized_distance']) == (d if hit else 20000),
            'Invalid distance or penalty')
    require((row['first_target_cell_observation_distance'] != '') == (n > 0),
            'Missing or unexpected first observation')
    expected = dict(ever_observed=n > 0, first_hit=hit and n == 1, later_hit=hit and n > 1,
                    first_miss=n > 0 and not (hit and n == 1), repeat_opportunity=n >= 2,
                    observed_without_detection=n > 0 and not hit)
    require(all(flag(row, k) == v for k, v in expected.items()), 'Observation split mismatch')
    require(not row['mismatched_fields'] and bool(row['historical_source']) ==
            (row['strategy_name'] in ('S2', 'S3')), 'Historical comparison error')


def check_point(row, result):
    d = float(result['distance_traveled'])
    limit = int(row['deadline'])
    require(flag(row, 'detected_by') == (flag(result, 'success') and d <= limit)
            and flag(row, 'still_searching') == (d > limit), 'Checkpoint status mismatch')
    fields = [('unique_cells', 'unique_valid_cells_observed'), ('observations', 'observation_count'),
              ('region_revisits', 'region_revisits')]
    for key, total in fields:
        count, final = int(row[key]), int(result[total])
        require(0 <= count <= final and (limit < d or count == final), 'Checkpoint count mismatch')


def audit(folder, ids):
    summary = json.loads((folder / 'summary.json').read_text())
    require(summary['status'] == 'completed', 'Incomplete run')
    for name in ('run.json', 'outcomes.csv', 'checkpoints.csv', 'divergences.jsonl'):
        require(digest(folder / name) == summary['sha256'][name], f'Changed export: {name}')
    require(json.loads((folder / 'run.json').read_text())['case_ids'] == ids, 'Wrong scope')
    outcomes = {}
    for r in rows(folder / 'outcomes.csv'):
        key = (r['case_id'], r['strategy_name'])
        require(key not in outcomes, 'Duplicate outcome')
        check_outcome(r)
        outcomes[key] = r
    require(set(outcomes) == {(c, p) for c in ids for p in POLICIES}, 'Incomplete outcomes')
    points = set()
    for r in rows(folder / 'checkpoints.csv'):
        key = (r['case_id'], r['strategy_name'])
        item = (*key, int(r['deadline']))
        require(item not in points, 'Duplicate checkpoint')
        points.add(item)
        check_point(r, outcomes[key])
    require(points == {(*key, d) for key in outcomes for d in DEADLINES}, 'Missing checkpoint')
    pairs, statuses = set(), Counter()
    with (folder / 'divergences.jsonl').open() as f:
        for line in f:
            rec = json.loads(line)
            key = (rec['case_id'], rec['left'], rec['right'])
            require(key not in pairs, 'Duplicate comparison')
            pairs.add(key)
            status = rec['status']
            require(status in ('different_choice', 'identical_through_termination'), 'Invalid prefix')
            if status == 'different_choice':
                a, b = rec['left_choice'], rec['right_choice']
                require(a['selected'] != b['selected'] and all(
                    side['selected'] in side['eligible'] for side in (a, b)), 'Invalid choice')
                require(sum(rec['completed_by_region']) == rec['decision'] - 1, 'Wrong decision index')
            statuses[status] += 1
    require(pairs == {(c, a, b) for c in ids for a, b in PAIRS}, 'Missing comparison')
    return dict(cases=len(ids), flights=len(outcomes), checkpoints=len(points),
                historical_checks=sum(bool(r['historical_source']) for r in outcomes.values()),
                comparisons=len(pairs), statuses=dict(statuses))


def finish(root, groups):
    elapsed = json.loads((root / 'timing.json').read_text())
    checks = {name: audit(root / name, ids) for name, ids in groups.items()}
    scale = 9450 / len(groups['timing'])
    size = sum((root / 'timing' / file).stat().st_size for file in
               ('outcomes.csv', 'checkpoints.csv', 'divergences.jsonl'))
    report = dict(status='passed', checks=checks, seconds=elapsed,
                  estimated_serial_hours=round(elapsed['timing'] * scale / 3600, 2),
                  estimated_raw_exports_MiB=round(size * scale / 2**20, 1),
                  helper_sha256=digest(Path(__file__)))
    (root / 'pilot_report.json').write_text(json.dumps(report, indent=2))
    bundle = root / 'pilot_review.zip'
    with ZipFile(bundle, 'x', compression=ZIP_DEFLATED) as archive:
        for f in sorted(root.rglob('*')):
            if f.is_file() and f != bundle:
                archive.write(f, f.relative_to(root))
    print(json.dumps(report, indent=2))
    print('Review file:', bundle)


def main():
    results = Path('results')
    plan = results / 'game_plan_3/phase1_plan'
    groups = select(plan)
    root = plan.parent / ('pilot_' + time.strftime('%Y%m%d_%H%M%S'))
    root.mkdir(exist_ok=False)
    print('Output:', root, flush=True)
    study = load_study(results)
    run_batches(study, plan, root, groups)
    finish(root, groups)


if __name__ == '__main__':
    main()
