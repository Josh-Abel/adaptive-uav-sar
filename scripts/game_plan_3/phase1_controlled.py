"""Step 1.6. One serial execution, followed by audit and export."""
import argparse
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from adaptive_uav_sar.game_plan_3.phase1 import execute
from adaptive_uav_sar.game_plan_3.phase1_inputs import digest, load_study, require, rows
from .phase1_pilot import CASE_SHA, audit

ROOT = Path('results')
PLAN = ROOT / 'game_plan_3/phase1_plan'
EXPECTED = dict(cases=9450, flights=47250, historical_checks=18900,
                comparisons=47250, checkpoints=189000)


def verified_ids(plan):
    require(digest(plan / 'cases.csv') == CASE_SHA, 'Wrong Step 1.4 case list')
    ids = [r['case_id'] for r in rows(plan / 'cases.csv')]
    require(len(ids) == len(set(ids)) == EXPECTED['cases'], 'Incomplete or duplicate plan')
    return ids


def check_counts(stats):
    for key, expected in EXPECTED.items():
        require(stats[key] == expected, f'Unexpected {key}: {stats[key]}')


def review(plan, out, ids):
    require((out / 'summary.json').is_file(), 'No completed run summary. Keep partial files.')
    run = json.loads((out / 'run.json').read_text())
    require(run['plan_sha256'] == digest(plan / 'summary.json'), 'Different plan')
    stats = audit(out, ids)
    check_counts(stats)
    refs = {r['case_id']: r for r in rows(plan / 'cases.csv')}
    for r in rows(out / 'outcomes.csv'):
        case = refs[r['case_id']]
        require(all(r[k] == case[k] for k in ('map_id', 'target_id', 'row', 'col', 'seed')),
                'Case metadata mismatch')
        require(r['historical_source'] == case.get(r['strategy_name'] + '_source', ''),
                'Historical episode link mismatch')
    report = dict(status='passed', **stats, script_sha256=digest(Path(__file__)))
    timing = out / 'execution_seconds.txt'
    if timing.exists():
        report['execution_seconds'] = float(timing.read_text())
    bundle = out / 'controlled_review.zip'
    require(not bundle.exists(), 'Review ZIP already exists')
    tmp = bundle.with_suffix('.tmp')
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as z:
        for name in ('outcomes.csv', 'checkpoints.csv', 'divergences.jsonl', 'run.json', 'summary.json'):
            z.write(out / name, name)
        z.writestr('audit.json', json.dumps(report, indent=2))
    with ZipFile(tmp) as z:
        require(z.testzip() is None, 'ZIP verification failed')
    tmp.rename(bundle)
    print(json.dumps(report, indent=2))
    print('Review file:', bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-only', type=Path, metavar='COMPLETED_DIRECTORY',
                        help='Audit an existing completed run without executing flights')
    args = parser.parse_args(argv)
    ids = verified_ids(PLAN)
    out = args.review_only
    if out is None:
        out = PLAN.parent / time.strftime('controlled_%Y%m%d_%H%M%S')
        print('Output:', out, flush=True)
        study = load_study(ROOT)
        require([c.case_id for c in study.cases] == ids, 'Archive and plan differ')
        print('Running 47,250 flights serially. The next message appears after execution.', flush=True)
        start = time.perf_counter()
        execute(study, PLAN, out, ids)
        (out / 'execution_seconds.txt').write_text(str(time.perf_counter() - start))
    print('Checking exports and creating review ZIP...', flush=True)
    review(PLAN, out, ids)


if __name__ == '__main__':
    main()
