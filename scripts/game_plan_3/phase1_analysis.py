"""Step 1.7, paired analysis of the verified 2026-12-27 controlled run."""
import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from adaptive_uav_sar.game_plan_3.phase1_inputs import digest, require, rows
from .phase1_pilot import PAIRS, DEADLINES, audit
from .phase1_controlled import check_counts

ROOT = Path('results/game_plan_3')
SOURCE = ROOT / 'controlled_20261227_174417'
SUMMARY_SHA = '3eac2953a977bb1c296d83d25d8b6e048253c03c0b7347791576204b6cb5f273'
POL = ('S2', 'C-A', 'C-B', 'S3', 'C-C')
FIELDS = ('success', 'ever_observed', 'first_hit', 'later_hit', 'repeat_opportunity',
          'penalized_distance')
SEED, REPS = 613, 10000


def write(path, records):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def scopes(m):
    return (m,) if m == 'C0' else ('C1-C6', m)


def weights(n):
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=REPS)


def contrasts(x):
    # Each array is aligned on the same cases, or on the same whole seed blocks.
    delta = {a+' minus '+b: x[a]-x[b] for a, b in PAIRS}
    gap = x['S3'] - x['S2']
    parts = delta['S3 minus C-B'] + delta['C-B minus C-A'] + delta['C-A minus S2']
    require(np.allclose(parts, gap, rtol=0, atol=1e-8), 'Gap accounting failed')
    delta['S3 minus S2'] = gap
    delta['interaction'] = delta['S3 minus C-C'] - delta['C-B minus C-A']
    return delta


def estimate(values, w):
    # First dimension = complete seed streams. Use identical draws for every metric.
    samples = w @ values / len(values)
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return values.mean(axis=0), lo, hi


def mean(numbers):
    return float(np.mean(numbers)) if len(numbers) else None


def ratio(n, d):
    return n/d if d else None


def summarize(group, policy, data):
    flags = Counter(k for r in data for k,v in r.items() if v == 'True')
    fail = Counter(r['failure_class'] for r in data)
    n = len(data)
    require(flags['success'] == flags['first_hit'] + flags['later_hit'], 'Invalid detection split')
    observed = [float(r['first_target_cell_observation_distance']) for r in data
                if r['first_target_cell_observation_distance']]
    return dict(scope=group, policy=policy, n=n, hits=flags['success'],
                **{k:flags[k]/n for k in FIELDS[:-1]},
                penalized_distance=mean([float(r['penalized_distance']) for r in data]),
                unobserved=n-len(observed), mean_first_distance_if_observed=mean(observed),
                mean_attempts=mean([int(r['target_cell_observation_count']) for r in data]),
                first_misses=flags['first_miss'], repeat_after_miss=ratio(
                    flags['repeat_opportunity'], flags['first_miss']),
                target_region_selected=sum(bool(r['first_target_region_selection_distance']) for r in data)/n,
                target_region_entered=sum(bool(r['first_target_region_entry_distance']) for r in data)/n,
                no_entry=fail['region_coverage_failure'], entry_no_look=fail['cell_coverage_failure'],
                missed_all=fail['sensor_failure'])


def paired(group, keys, records, w):
    # Cases sorted by seed, then map and coordinate. All seeds must share the same grid.
    keys = sorted(keys, key=lambda k: (int(k[-4:]), k[:-5]))
    blocks = defaultdict(list)
    for k in keys:
        blocks[int(k[-4:])].append(k[:-5])
    require(list(blocks) == list(range(1000,1030)) and len(set(map(tuple, blocks.values()))) == 1,
            'Unbalanced sensor blocks')
    x = {}
    for policy in POL:
        data = [records[k,policy] for k in keys]
        x[policy] = np.array([[int(r[f]=='True') for f in FIELDS[:-1]]
                              + [float(r['penalized_distance'])] for r in data])
    result = []
    for name, diff in contrasts(x).items():
        avg, low, high = estimate(diff.reshape(30,-1,len(FIELDS)).mean(axis=1), w)
        for i, field in enumerate(FIELDS):
            scale = 1 if field == 'penalized_distance' else 100
            result.append(dict(scope=group, contrast=name, metric=field, n=len(keys),
                               unit='distance' if scale == 1 else 'pp', estimate=avg[i]*scale,
                               low95=low[i]*scale, high95=high[i]*scale,
                               positive=int((diff[:,i]>1e-8).sum()), negative=int((diff[:,i]<-1e-8).sum())))
    return result


def checkpoints(src, out):
    counts = defaultdict(Counter)
    for r in rows(src/'checkpoints.csv'):
        for g in scopes(r['case_id'][:2]):
            c = counts[g,r['strategy_name'],int(r['deadline'])]
            c['n'] += 1
            c['hits'] += r['detected_by']=='True'
            if r['still_searching']=='True':
                c['active'] += 1
                c['cells'] += int(r['unique_cells'])
                c['revisits'] += int(r['region_revisits'])
    result = [dict(scope=g,policy=p,distance=d,n=c['n'],detection=c['hits']/c['n'],
                   active=c['active'],mean_cells_active=ratio(c['cells'],c['active']),
                   mean_revisits_active=ratio(c['revisits'],c['active']))
              for (g,p,d),c in sorted(counts.items())]
    write(out/'checkpoints.csv', result)
    return result


def divergence(src, out, records):
    counts, examples, types = defaultdict(Counter), {}, Counter()
    with (src/'divergences.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            a,b,k = r['left'],r['right'],r['case_id']
            left,right = records[k,a],records[k,b]
            changed = r['status']=='different_choice'
            if not changed:
                require(all(left[t]==right[t] for t in ('success','distance_traveled',
                        'target_cell_observation_count','observation_count')), 'Equal route mismatch')
            for g in scopes(k[:2]):
                c = counts[g,a,b]
                c['n'] += 1
                if changed:
                    c['changed'] += 1
                    u,v = r['left_choice'],r['right_choice']
                    types[g,a,b,u['deciding_field'],v['deciding_field']] += 1
                    c['near'] += u['near_tie'] or v['near_tie']
                    c['decision'] += r['decision']
                    c['distance'] += r['distance_used']
                    if g == 'C1-C6':
                        # First in plan order per pair and joint detection outcome.
                        key = (a,b,left['success'],right['success'])
                        if key not in examples:
                            examples[key] = dict(r,left_hit=left['success']=='True',
                                                right_hit=right['success']=='True')
    result = [dict(scope=g,left=a,right=b,n=c['n'],different=c['changed'],
                   identical=c['n']-c['changed'],near_ties=c['near'],
                   mean_first_decision_if_different=ratio(c['decision'],c['changed']),
                   mean_distance_if_different=ratio(c['distance'],c['changed']))
              for (g,a,b),c in counts.items()]
    write(out/'divergences.csv', result)
    write(out/'decision_fields.csv', [dict(scope=g,left=a,right=b,left_field=l,right_field=r,n=n)
          for (g,a,b,l,r),n in types.items()])
    (out/'examples.json').write_text(json.dumps(list(examples.values()),indent=2))
    return result, examples


def plot(out, stats, lines):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax,bx) = plt.subplots(1,2,figsize=(12,5),layout='constrained')
    colors = ['#334155','#967014','#007763','#bb4632','#6750a4']
    for j,(p,color) in enumerate(zip(POL,colors)):
        r = stats[p]
        ax.barh(j,r['first_hit']*100,color='#18537a')
        ax.barh(j,r['later_hit']*100,left=r['first_hit']*100,color='#48b79e')
        ax.text(r['success']*100+1,j,f"{r['success']:.2%}",va='center',fontsize=9)
        points = [r for r in lines if r['scope']=='C1-C6' and r['policy']==p]
        bx.plot(DEADLINES,[100*r['detection'] for r in points],marker='o',label=p,color=color)
    ax.set(yticks=range(5),yticklabels=POL,xlim=(0,113),xticks=range(0,101,20),
           xlabel='Share of all cases (%)',title='Detection by attempt')
    ax.invert_yaxis()
    ax.legend(ax.containers[:2],['First attempt','Later attempt'],loc='lower center',
              bbox_to_anchor=(.5,-.28),ncol=2,frameon=False)
    bx.set(ylim=(0,101),xticks=DEADLINES,xlabel='Distance budget',ylabel='Detected (%)',
           title='Cumulative detection at checkpoints')
    bx.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.33))
    for a in (ax,bx):
        a.spines[['right','top']].set_visible(False)
    fig.suptitle('C1-C6   |   8,100 matched cases per policy',fontsize=15)
    fig.savefig(out/'detection.png',dpi=160)
    plt.close(fig)


def validate(src):
    require(digest(src/'summary.json') == SUMMARY_SHA, 'Expected the verified Step 1.6 summary')
    ids = json.loads((src/'run.json').read_text())['case_ids']
    check_counts(audit(src,ids))
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=ROOT/'phase1_analysis')
    args = parser.parse_args(argv)
    src, out = args.input.resolve(), args.out.resolve()
    require(not out.exists() and not out.is_relative_to(src), 'Choose a fresh separate output folder')
    print('Verifying Step 1.6 exports...',flush=True)
    ids = validate(src)
    out.mkdir(parents=True)
    records = {(r['case_id'],r['strategy_name']):r for r in rows(src/'outcomes.csv')}
    groups = defaultdict(list)
    for k in ids:
        for g in scopes(k[:2]):
            groups[g].append(k)
    stats, effects, w = [], [], weights(30)
    for group, keys in groups.items():
        for p in POL:
            stats.append(summarize(group,p,[records[k,p] for k in keys]))
        effects.extend(paired(group,keys,records,w))
    write(out/'policies.csv',stats)
    write(out/'contrasts.csv',effects)
    points = checkpoints(src,out)
    div, examples = divergence(src,out,records)
    primary = {r['policy']:r for r in stats if r['scope']=='C1-C6'}
    plot(out,primary,points)
    lines = ['# Phase 1 | Matched results','',
             'C1-C6 includes 8,100 cases per policy. C0 is reported separately in the tables.',
             '', '![Detection results](detection.png)', '',
             '| Policy | Ever observed | First hit | Later hit | Detection | Penalized distance |',
             '|---|---:|---:|---:|---:|---:|']
    for p,r in primary.items():
        lines.append(f"| {p} | {r['ever_observed']:.2%} | {r['first_hit']:.2%} | {r['later_hit']:.2%} | {r['success']:.2%} | {r['penalized_distance']:.1f} |")
    lines += ['', 'All percentages above use all cases. Failures cost 20,000 distance units.',
              '', '## Paired effects', '',
              '| Contrast | Detection, pp (95% interval) | Distance (95% interval) |',
              '|---|---:|---:|']
    pairs = {(r['contrast'],r['metric']):r for r in effects if r['scope']=='C1-C6'}
    def fmt(name,metric):
        r = pairs[name,metric]
        return f"{r['estimate']:+.2f} [{r['low95']:+.2f}, {r['high95']:+.2f}]"
    # This report is deliberately tied to the verified run. Check all narrative counts.
    require([primary[p]['hits'] for p in POL] == [7659,7636,7641,6852,1406],
            'Unexpected primary detection totals')
    example = examples['S3','C-B','False','True']
    require(example['case_id']=='C1_R035_C060_1000' and example['decision']==8
            and example['left_choice']['selected']==6 and example['right_choice']['selected']==7,
            'Unexpected worked example')
    lines[4:4] = [
        '## What explains the gap?', '',
        'S3 detected 807 fewer targets than S2. Along the planned sequence of changes, recalculating the frozen ranking cost 23 detections, reading updated probabilities under the cycle rule added 5, and allowing early revisits with updating cost 789. This attribution depends on the order of changes.', '',
        'C-B reached the target cell in every case. S3 left it unobserved in 1,140 cases. S3 recorded 988 fewer first-attempt hits and 199 more later hits than C-B, leaving 789 fewer detections overall. The later-hit counts include all cases and do not estimate a conditional sensor effect.', '',
        'Updating under the cycle rule changed which policy detected the target in only seven pairs. C-B alone succeeded in six and C-A alone in one. Under unrestricted eligibility, updating helped substantially compared with C-C, which can keep selecting the same frozen maximum. This interaction is specific to these policies and this landscape.', '']
    for name,metric in pairs:
        if metric=='success':
            lines.append(f"| {name} | {fmt(name,metric)} | {fmt(name,'penalized_distance')} |")
    lines += ['', 'Positive detection and negative distance favor the first policy. Interaction equals (S3 minus C-C) minus (C-B minus C-A). The very low frozen unrestricted baseline matters when interpreting this difference.',
              '', 'The 95% percentile intervals use 10,000 paired bootstrap draws of 30 whole sensor streams with seed 613. The landscape and chosen targets stay fixed. Intervals quantify sensor uncertainty only. They are pointwise and unadjusted for multiple comparisons.',
              '', '## Where choices split', '']
    for r in div:
        if r['scope']=='C1-C6':
            lines.append(f"- {r['left']} vs {r['right']} differed in {r['different']:,} of {r['n']:,} cases.")
    lines += ['', 'A hit can stop a flight before a later difference becomes observable. The examples below are the first divergent cases in plan order for each pair and combination of detection outcomes. They illustrate decisions without proving that one decision alone caused the final outcome.', '']
    lines += ['### Worked example', '',
              'On C1 with target (35, 60) and seed 1000, both policies reached (59, 0) after seven sweeps. Region 6 held 21.43% of the updated belief and region 7 held 13.60%. S3 returned to region 6. C-B had already swept it, so it chose region 7. C-B eventually detected the target and S3 did not. The record identifies the first split, not the entire trajectory.', '',
              '### Selected cases', '']
    for (a,b,h1,h2),r in examples.items():
        u,v = r['left_choice'], r['right_choice']
        lines.append(f"- {r['case_id']} at decision {r['decision']}, distance {r['distance_used']:.1f}. {a} chose {u['selected']} ({u['deciding_field'].replace('_',' ')}), {b} chose {v['selected']} ({v['deciding_field'].replace('_',' ')}). Final detections in that order were {h1} and {h2}.")
    lines += ['', '## Reading the tables', '',
              'Policy and checkpoint rates are fractions. Contrasts use percentage points or distance units. Positive and negative counts describe paired signs. The remaining cases are ties within 1e-8. The three terms S3 minus C-B, C-B minus C-A and C-A minus S2 sum to S3 minus S2 before rounding. This is one order of changes.',
              '', 'First observation distances exclude unobserved cases. Repeat after miss uses initial misses as its denominator. Checkpoint detection uses all cases. Coverage and revisit means use only flights still active at the checkpoint. Blank means no eligible flights. Decision fields compare each selected region with the other policy’s choice. Full scores for the examples are in examples.json.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    meta = dict(input_summary=SUMMARY_SHA, cases=len(ids), draws=REPS, seed=SEED,
                python=platform.python_version(),numpy=np.__version__,script=digest(Path(__file__)),
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'analysis_summary.json').write_text(json.dumps(meta,indent=2))
    files = sorted(out.iterdir())
    bundle = out/'analysis_review.zip'
    with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)
    print('Completed 9,450 matched cases. Review file:',bundle)


if __name__ == '__main__':
    main()
