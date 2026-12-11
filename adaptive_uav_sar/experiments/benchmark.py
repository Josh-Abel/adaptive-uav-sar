"""Benchmark proper validation subsets without changing the scientific protocol."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import os
import signal
from pathlib import Path
import random
import sqlite3
import statistics
import subprocess
import sys
import time
from typing import Iterable


def stratum(row: dict[str, str]) -> tuple[str, str, str]:
    """Group physical episodes by canonical policy, map and floor."""
    return row['strategy'], row['corruption_id'], row['epsilon_id']


def select_benchmark_scope(episodes: list[dict[str, str]], size: int,
                           seed: int = 6209) -> tuple[str, ...]:
    """Select deterministic nested subsets, covering marginal factors first.

    Every populated stratum receives one sample before proportional filling.
    Randomization within strata uses a private RNG, independent of sensor seeds.
    """
    if type(size) is not int or not 0 < size < len(episodes):
        raise ValueError('Benchmark requires a nonempty proper subset.')
    if len({r['episode_id'] for r in episodes}) != len(episodes):
        raise ValueError('Duplicate episode ID.')
    groups = defaultdict(list)
    for row in sorted(episodes, key=lambda r:r['episode_id']):
        groups[stratum(row)].append(row)
    rng = random.Random(seed)
    for key in sorted(groups):
        rng.shuffle(groups[key])
    population = {k:len(v) for k,v in groups.items()}
    used = Counter()
    selected = []
    seen = set()
    # Cover strategy, corruption and epsilon marginal values in the smoke set.
    while len(selected) < size:
        available = [k for k in sorted(groups) if groups[k]]
        def priority(k: tuple[str,str,str]) -> tuple:
            gain = sum((i,v) not in seen for i,v in enumerate(k))
            return (gain, int(not used[k]), len(selected)*population[k]/len(episodes)-used[k], k)
        key = max(available,key=priority)
        row = groups[key].pop()
        selected.append(row['episode_id'])
        used[key] += 1
        seen.update(enumerate(key))
    return tuple(selected)


def read_csv_bytes(data: bytes) -> list[dict[str,str]]:
    """Read a validated manifest table without coercing identifiers."""
    return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))


def tree_rss_bytes(pid: int) -> int | None:
    """Sample summed RSS of a process and descendants using POSIX ps.

    Shared pages can be counted more than once; this is not unique RAM usage.
    """
    try:
        output = subprocess.check_output(['ps','-axo','pid=,ppid=,rss='], text=True,
                                         stderr=subprocess.DEVNULL, timeout=5)
        records = [tuple(map(int,line.split())) for line in output.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    descendants = {pid}
    while True:
        new = descendants | {p for p,parent,_ in records if parent in descendants}
        if new == descendants:
            break
        descendants = new
    values = [rss for p,_,rss in records if p in descendants]
    return sum(values)*1024 if values else None


def timed_command(args: list[str], log: Path) -> dict:
    """Run one CLI invocation, capture its output and sample process-tree RSS."""
    start = time.perf_counter()
    peak = None
    samples = 0
    with log.open('x', encoding='utf-8') as stream:
        proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                rss = tree_rss_bytes(proc.pid)
                if rss is not None:
                    peak = max(peak or 0,rss)
                    samples += 1
                try:
                    proc.wait(timeout=.1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            # Terminate the whole isolated process group, including spawn workers.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f'Command failed ({proc.returncode}); see {log}')
    return dict(wall_seconds=time.perf_counter()-start, sampled_peak_tree_rss_bytes=peak,
                rss_samples=samples)


def scientific_digest(path: Path) -> str:
    """Hash deterministic scientific records, excluding timings and attempts."""
    digest = sha256()
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        for query in ('SELECT episode_id,summary_json FROM episode_results ORDER BY episode_id',
                      'SELECT * FROM belief_diagnostics ORDER BY episode_id,ordinal',
                      'SELECT * FROM region_history ORDER BY episode_id,ordinal'):
            digest.update(query.encode())
            for row in db.execute(query):
                digest.update(json.dumps(row,separators=(',',':')).encode()+b'\n')
    return digest.hexdigest()


def file_bytes(directory: Path) -> int:
    """Count logical file sizes, not allocated filesystem blocks."""
    return sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())


def quantile95(values: Iterable[float]) -> float:
    """Return nearest-rank empirical 95th percentile."""
    import math
    ordered = sorted(values)
    if not ordered:
        raise ValueError('No observations.')
    return ordered[math.ceil(.95*len(ordered))-1]


def inspect_run(directory: Path, scope: tuple[str,...], episodes: list[dict[str,str]]) -> dict:
    """Check completion, collect timings and estimate population-weighted work."""
    state = json.loads((directory/'execution_summary.json').read_text())
    if state['completed'] != len(scope) or state['error'] or state['selected'] != len(scope):
        raise ValueError('Incomplete benchmark.')
    by_id = {r['episode_id']:r for r in episodes}
    with sqlite3.connect((directory/'execution.sqlite3').resolve().as_uri()+'?mode=ro',uri=True) as db:
        timings = list(db.execute('SELECT episode_id,simulation_seconds,extraction_seconds FROM episode_results'))
        statuses = dict(db.execute('SELECT episode_id,status FROM episode_status'))
        attempts = db.execute('SELECT COUNT(*) FROM execution_attempts').fetchone()[0]
    if set(statuses) != set(scope) or set(statuses.values()) != {'completed'} or {r[0] for r in timings} != set(scope) or attempts != len(scope):
        raise ValueError('Unexpected scope, results or attempts.')
    pop = Counter(stratum(r) for r in episodes)
    sampled = defaultdict(list)
    for eid,sim,extract in timings:
        sampled[stratum(by_id[eid])].append(sim+extract)
    estimated = sum(pop[k]*statistics.mean(v) for k,v in sampled.items()) if set(sampled)==set(pop) else None
    total = sum(sim+extract for _,sim,extract in timings)
    # Extrapolate from observed end-to-end batch throughput, with a composition
    # adjustment only when every stratum is represented. Startup is included,
    # so short runs can overestimate the full workload wall time.
    projected = state['elapsed_seconds']*estimated/total if estimated is not None and total>0 else None
    return dict(state=state, attempt_count=attempts, scientific_sha256=scientific_digest(directory/'execution.sqlite3'),
                simulation_median_seconds=statistics.median(r[1] for r in timings),
                simulation_p95_seconds=quantile95(r[1] for r in timings),
                simulation_max_seconds=max(r[1] for r in timings),
                represented_strata=len(sampled), total_strata=len(pop),
                population_weighted_simulation_extraction_seconds=estimated,
                rough_projected_batch_seconds=projected,
                database_bytes=(directory/'execution.sqlite3').stat().st_size,
                fixed_input_map_bytes=file_bytes(directory/'inputs')+file_bytes(directory/'scenarios'))


def benchmark(manifest: Path, output: Path, sizes: tuple[int,...], workers: tuple[int,...]) -> dict:
    """Run fresh matched subsets and export/audit them without pilot execution."""
    if (not sizes or len(set(sizes))!=len(sizes) or any(type(n)is not int or not 1<=n<=200 for n in sizes)
            or not workers or workers[0]!=1 or len(set(workers))!=len(workers)
            or any(type(w)is not int or not 1<=w<=8 for w in workers)):
        raise ValueError('Require unique sizes 1..200 and worker counts 1..8, starting with one worker.')
    from .manifest_loader import load_manifest
    start = time.perf_counter()
    validated = load_manifest(manifest)
    validation_seconds = time.perf_counter()-start
    episodes = read_csv_bytes(validated.artifacts['episode_plan.csv'])
    requests = read_csv_bytes(validated.artifacts['manifest.csv'])
    scopes = {n:select_benchmark_scope(episodes,n) for n in sizes}
    output.mkdir(parents=True,exist_ok=False)
    coverage = {}
    for n, scope in scopes.items():
        selected = set(scope)
        physical = [r for r in episodes if r['episode_id'] in selected]
        logical = [r for r in requests if r['source_episode_id'] in selected]
        coverage[str(n)] = dict(physical={key:dict(Counter(r[key] for r in physical)) for key in ('strategy','corruption_id','epsilon_id','sensor_seed')},
                               analysis={key:dict(Counter(r[key] for r in logical)) for key in ('group','requested_label','strategy')},
                               strata=len(set(map(stratum,physical))), analysis_requests=len(logical))
    plan = dict(coverage=coverage, experiment_id=validated.matrix.experiment_id,manifest_digest=validated.manifest_digest,
                seed=6209, scopes={str(n):list(s) for n,s in scopes.items()}, workers=workers)
    (output/'benchmark_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    base = [sys.executable,'-m','adaptive_uav_sar.run_experiments']
    records = []
    for n,scope in scopes.items():
        selected_ids = set(scope)
        expected_requests = sum(r['source_episode_id'] in selected_ids for r in requests)
        reference = None
        for w in workers:
            name = f'n{n}_w{w}'
            directory = output/name
            print(f'Benchmark {name}',flush=True)
            args = base+['run','--manifest-dir',str(manifest),'--output-dir',str(directory),'--workers',str(w)]
            for eid in scope:
                args.extend(['--episode-id',eid])
            measured = timed_command(args,output/(name+'_run.log'))
            result = inspect_run(directory,scope,episodes)
            if result['state']['workers']!=w:
                raise ValueError('Unexpected worker count.')
            if result['state']['experiment_id']!=plan['experiment_id']:
                raise ValueError('Experiment identity mismatch.')
            exported = timed_command(base+['export','--output-dir',str(directory)],output/(name+'_export.log'))
            export = json.loads((directory/'exports/export_summary.json').read_text())
            if export['completed_analysis_requests']!=expected_requests or export['completed_physical_episodes']!=n or export['selected_analysis_requests']!=expected_requests or export['selected_physical_episodes']!=n:
                raise ValueError('Export count mismatch.')
            for path,checksum in export['file_sha256'].items():
                if sha256((directory/'exports'/path).read_bytes()).hexdigest()!=checksum:
                    raise ValueError('Export checksum mismatch.')
            identity = (result['scientific_sha256'], *(export['file_sha256'][p] for p in ('analysis_results.csv','histories/belief_diagnostics.csv','histories/region_history.csv')))
            if reference is None:
                reference = identity
            elif identity!=reference:
                raise ValueError('Serial/parallel scientific mismatch.')
            record = dict(size=n,workers=w,expected_requests=expected_requests,run=measured,export=exported,**result,
                          export_bytes=file_bytes(directory/'exports'), directory_bytes=file_bytes(directory),
                          rough_projected_database_bytes=result['database_bytes']*len(episodes)/n,
                          rough_projected_export_bytes=file_bytes(directory/'exports')*len(episodes)/n,
                          export_sha256=export['file_sha256'])
            # Verify a completed no-op resume without contaminating measured run timings.
            record['resume']=timed_command(base+['resume','--output-dir',str(directory),'--workers',str(w)],output/(name+'_resume.log'))
            resumed=inspect_run(directory,scope,episodes)
            if resumed['state']['newly_completed']!=0 or resumed['scientific_sha256']!=result['scientific_sha256']:
                raise ValueError('Completed resume changed results.')
            records.append(record)
            report=dict(**plan,validation_seconds=validation_seconds,total_physical_episodes=len(episodes),total_analysis_requests=len(requests),records=records)
            temporary=output/'benchmark_report.tmp'
            temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            temporary.replace(output/'benchmark_report.json')
    return report


def main(argv: list[str] | None=None) -> int:
    """Run only explicitly bounded benchmark sizes, never the full pilot."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--sizes',nargs='+',type=int,default=[21,60,200])
    parser.add_argument('--workers',nargs='+',type=int,default=[1,2,4])
    args=parser.parse_args(argv)
    if any(n<1 or n>200 for n in args.sizes) or any(w<1 or w>8 for w in args.workers):
        parser.error('Validation sizes must be 1..200 and workers 1..8.')
    report=benchmark(args.manifest_dir.resolve(),args.output_dir.resolve(),tuple(args.sizes),tuple(args.workers))
    print(f"Validated {len(report['records'])} benchmark runs. Report: {args.output_dir/'benchmark_report.json'}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
