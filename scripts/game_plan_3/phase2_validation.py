"""Game Plan 3 Step 2.4. Run from the repository root with python -m."""
import argparse
import csv
import json
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from math import fsum, isclose
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from adaptive_uav_sar.exact_evaluation.trajectory import (
    _AllMissSensor, build_all_miss_trajectory)
from adaptive_uav_sar.game_plan_3.phase1 import _environment, differences, outcome
from adaptive_uav_sar.game_plan_3.phase1_inputs import (
    MAPS, SEEDS, digest, load_study, require, rows)
from adaptive_uav_sar.game_plan_3.controls import make_control
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.conventional_coverage import ConventionalCoverageStrategy
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.simulation.simulator import Simulator
from . import phase2_sampling as mc

INITIAL = ("S2", "S6", "S3", "C-B")
EXTEND = ("C-A", "C-C")
SUMMARY = "3eac2953a977bb1c296d83d25d8b6e048253c03c0b7347791576204b6cb5f273"
DIST = 1e-8
MASS = 1e-12
FOCUS = {"C0": ((17, 19), 1000), "C1": ((18, 18), 1017),
         "C2": ((60, 77), 1017), "C6": ((20, 29), 1017)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for row in records:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def archive(root, phase1):
    require(digest(phase1 / "summary.json") == SUMMARY, "Wrong Phase 1 summary")
    summary = json.loads((phase1 / "summary.json").read_bytes())
    for file, expected in summary["sha256"].items():
        require(digest(phase1 / file) == expected, f"Phase 1 file differs: {file}")
    saved = json.loads((phase1 / "run.json").read_bytes())["settings"]
    env = _environment()
    require(env["source_sha256"] == saved["environment"]["source_sha256"],
            "Phase 1 source files changed")
    study = load_study(root)
    require(study.provenance == saved["archive"], "Historical provenance differs")
    refs = {}
    for r in rows(phase1 / "outcomes.csv"):
        key = r["case_id"], r["strategy_name"]
        if key in study.baselines:
            base = study.baselines[key]
            typed = dict(r)
            for field in ("distance_traveled", "first_target_cell_observation_distance"):
                typed[field] = float(r[field]) if r[field] else None
            require(r["historical_source"] == base["source_episode_id"] and
                    not differences(typed, base), f"Phase 1 and Phase 6 disagree: {key}")
        refs[key] = {k: r[k] for k in FIELDS}
    checks = defaultdict(dict)
    for r in rows(phase1 / "checkpoints.csv"):
        checks[r["case_id"], r["strategy_name"]][int(r["deadline"])] = r["detected_by"]
    require(len(refs) == len(checks) == 47250, "Incomplete Phase 1")
    aliases = 0
    for r in rows(root / "phase6_controlled_execution/exports/analysis_results.csv"):
        if (r["group"], r["epsilon_id"], r["strategy"]) == ("B", "E0", "S6"):
            key = (f"{r['corruption_id']}_{r['target_id']}_{r['sensor_seed']}", "S6")
            aliases += add_s6(refs, key, r)
    require(len(refs) == 56700, "Incomplete Group B E0 S6")
    return study, refs, checks, env, aliases


FIELDS = ("termination_reason", "success", "distance_traveled", "distance_to_detection",
          "target_cell_observation_count", "first_target_cell_observation_distance",
          "observation_count", "penalized_distance")


def add_s6(refs, key, row):
    require(row["source_episode_id"] and row["execution_status"] == "completed"
            and row["result_available"] == "True", f"Missing outcome {key}")
    record = {k: row[k] for k in FIELDS if k != "penalized_distance"}
    record["source_episode_id"] = row["source_episode_id"]
    record["penalized_distance"] = row["distance_traveled"] if row["success"] == "True" else mc.B
    repeated = key in refs
    require(refs.setdefault(key, record) == record, f"Inconsistent S6 alias {key}")
    return int(repeated)


class Trace:
    """Capture every public decision without giving the policy evaluation data."""

    def __init__(self, name):
        factories = {"S2": FixedRankedStrategy, "S6": ConventionalCoverageStrategy,
                     "S3": AdaptiveGreedyStrategy}
        self.policy = factories[name]() if name in factories else make_control(name)
        self.updates_belief = self.policy.updates_belief
        self.views = []

    def reset(self, view):
        self.views.clear()
        self.policy.reset(view)

    def select_region(self, view):
        self.views.append(view)
        return self.policy.select_region(view)


def fly(config, arrays, name, target, sensor, seed):
    prior, valid, traversable = arrays
    strategy = Trace(name)
    result = Simulator(replace(config, random_seed=seed), sensor, strategy, name).run(
        prior, target, target_valid_mask=valid, uav_traversable_mask=traversable)
    return result, strategy.views


def close(a, b, tol=DIST):
    return isclose(a, b, abs_tol=tol, rel_tol=0)


def prefix(full, flight, views, other, label):
    """Compare through the hit, excluding its negative update and later decisions."""
    def check(ok, field):
        require(ok, f"{label}: {field}")

    n = len(flight.observations)
    m = len(flight.movements)
    v = len(flight.regions_started)
    check(flight.termination_reason.value in ("budget_exhausted", "detected"), "termination")
    check(n <= len(full.observations) and m <= len(full.movements), "prefix length")
    if not flight.success:
        check((n, m, v) == (len(full.observations), len(full.movements),
                             len(full.regions_started)), "all-miss length")
        check(close(full.distance_traveled, flight.distance_traveled), "end distance")
    else:
        check(n and flight.observations[-1].detected and
              close(flight.distance_traveled, full.observations[n-1].total_distance),
              "hit location")
    check(flight.regions_started == full.regions_started[:v], "selections")
    completed = sum(r.completed and r.end_distance <= flight.distance_traveled
                    for r in full.region_history[:v])
    check(flight.regions_completed == full.regions_completed[:completed], "sweeps")
    for i, (a, b) in enumerate(zip(full.movements, flight.movements)):
        if not (a.start == b.start and a.end == b.end and a.phase == b.phase and
                close(a.distance, b.distance) and close(a.total_distance, b.total_distance)):
            check(False, f"movement {i}")
    updates = 0
    for i, (a, b) in enumerate(zip(full.observations, flight.observations)):
        if not (a.index == b.index and a.position == b.position and a.phase == b.phase
                and close(a.total_distance, b.total_distance) and not a.detected
                and b.detected == (flight.success and i == n - 1)):
            check(False, f"observation {i}")
        if (not b.detected and flight.strategy_name in ("S3", "C-B")
                and flight.target_valid_mask[b.position]
                and (b.phase == "sweep" or flight.config.update_belief_during_transit)):
            updates += 1
    check(updates == flight.bayesian_update_count, "update count")
    if not flight.success:
        check(updates == full.bayesian_update_count, "full update count")
    if other is not None:
        check(len(other) == v and len(views) >= v, "view count")
        for i, (a, b) in enumerate(zip(views, other)):
            check(a.position == b.position and a.completed_sweeps == b.completed_sweeps
                  and a.accessible_region_ids == b.accessible_region_ids and
                  close(a.remaining_budget, b.remaining_budget), f"view {i}")
            check(a.region_probabilities.keys() == b.region_probabilities.keys()
                  and all(close(x, b.region_probabilities[k], MASS)
                          for k, x in a.region_probabilities.items()), f"belief {i}")

def placeholders(prior, cells):
    positive = sorted((x for x in cells if prior[x] > 0), key=lambda x: (prior[x], x))
    zero = sorted(x for x in cells if prior[x] == 0)
    chosen = [positive[-1], positive[0], zero[0] if zero else positive[len(positive)//2]]
    require(len(set(chosen)) == 3, "Need three distinct placeholder cells")
    return chosen


def route_job(args):
    config, arrays, m, name, cells = args
    prior, valid, traversable = arrays
    high, low, third = placeholders(prior, cells)
    label = f"{m} {name}"
    t = build_all_miss_trajectory(name, config, prior, p_assumed=mc.P,
                                  placeholder_target=high, target_valid_mask=valid,
                                  uav_traversable_mask=traversable)
    r = t.result
    seed = config.random_seed
    forced = _AllMissSensor(mc.P)
    reference, views = fly(config, arrays, name, high, forced, seed)
    prefix(r, reference, views, None, label)
    for x, s in [(low, seed), (third, seed), (high, seed + 1)]:
        other, public = fly(config, arrays, name, x, forced, s)
        prefix(r, other, views, public, f"{label} placeholder {x} seed {s}")
    events = defaultdict(list)
    for e in r.observations:
        if e.position in cells:
            events[e.position].append(e)
    schedules = {}
    for cell in cells:
        records = events[cell]
        times = t.distances(cell)
        require(times == tuple(o.total_distance for o in records), f"{label} schedule {cell}")
        schedules[m, name, cell] = dict(times=times, phase=records[0].phase if times else None,
            zero=bool(prior[cell] == 0), indices=[o.index + 1 for o in records],
            end=r.distance_traveled, observations=len(r.observations))
    # Early, middle and late opportunities, and a failure if possible.
    seen = sorted((v["times"][0], k[2]) for k, v in schedules.items() if v["times"])
    unseen = sorted(x for x in cells if not events[x])
    cases = [(seen[0][1], 1000), (seen[len(seen)//2][1], 1025),
             (seen[-1][1], 1029), (third, 1028), (high, 1017)]
    if unseen:
        cases.append((unseen[0], 1017))
    transit = sorted(x for x in cells if events[x] and events[x][0].phase == "transit")
    if transit:
        cases.append((transit[0], 1000))
    if m in FOCUS:
        cases.append(FOCUS[m])
    if m == "C1":
        cases.append(((34, 54), 1017))
    prefixes = []
    from adaptive_uav_sar.simulation.detection_model import DetectionModel
    for x, s in dict.fromkeys(cases):
        require(x in cells, f"Missing historical cell {x}")
        ordinary, public = fly(config, arrays, name, x, DetectionModel(mc.P), s)
        prefix(r, ordinary, views, public, f"{label} target {x} seed {s}")
        prefixes.append(dict(map=m, policy=name, cell=x, seed=s, hit=ordinary.success,
                             phase=ordinary.observations[-1].phase, distance=ordinary.distance_traveled,
                             observations=len(ordinary.observations), decisions=len(public)))
    return schedules, prefixes, dict(map=m, policy=name, high=high, low=low, third=third,
                                      seed=seed, alternate=seed+1, observations=len(r.observations))


def replay(schedule, j, row, checkpoints, key):
    times = schedule["times"]
    hit, attempts, penalty = mc.predict(times, j)
    result = dict(success=hit, target_cell_observation_count=attempts,
                  termination_reason="detected" if hit else "budget_exhausted",
                  observation_count=schedule["indices"][j-1] if hit else schedule["observations"])
    for field, value in result.items():
        require(str(value) == str(row[field]), f"{key} {field}: {value} vs {row[field]}")
    distances = dict(distance_traveled=penalty if hit else schedule["end"],
                     distance_to_detection=penalty if hit else None,
                     first_target_cell_observation_distance=times[0] if times else None,
                     penalized_distance=penalty)
    worst = 0.
    for field, value in distances.items():
        actual = row[field]
        if value is None:
            require(actual in ("", None), f"{key} unexpected {field}")
        else:
            require(actual not in ("", None) and close(value, float(actual)),
                    f"{key} {field}: {value} vs {actual}")
            worst = max(worst, abs(value - float(actual)))
    if checkpoints is not None:
        for d in mc.DEADLINES:
            require(checkpoints.get(d) == str(hit and penalty <= d), f"{key} checkpoint {d}")
    return worst


def historic(study, schedules, policies, refs, checks):
    attempts = {s: mc.first_hit(s) for s in SEEDS}
    report = []
    for m in MAPS:
        for name in policies:
            errors = []
            for case in study.cases:
                if case.map_id != m:
                    continue
                key = case.case_id, name
                data = schedules[m, name, (case.row, case.col)]
                errors.append(replay(data, attempts[case.seed], refs[key],
                                     None if name == "S6" else checks[key], key))
            require(len(errors) == 1350, "Incomplete replay")
            report.append(dict(map=m, policy=name, outcomes=len(errors),
                               checkpoints=0 if name == "S6" else 4*len(errors),
                               max_distance_error=max(errors)))
    return report


def production_job(args):
    config, arrays, sensor, case, schedule, start, stop = args
    m, name, x = case["key"]
    records = []
    for seed in range(start, stop):
        r, _ = fly(config, arrays, name, x, sensor, seed)
        row = outcome(r)
        j = mc.first_hit(seed)
        err = replay(schedule, j, row, None, (m, name, x, seed))
        records.append(dict(role=case["role"], seed=seed, first_success=j, hit=r.success,
                            attempts=row["target_cell_observation_count"],
                            distance=row["penalized_distance"], max_distance_error=err))
    return records


def statistics(out, cases, schedules, flights):
    frequencies = mc.sample_histogram()
    write_json(out / "first_hits.json", frequencies)
    epsilon = mc.bound(mc.STREAMS)
    delta = mc.cdf_error(frequencies)
    details = []
    for (m, name, x), schedule in sorted(schedules.items()):
        times = schedule["times"]
        for item in mc.compare(times, mc.empirical(times, frequencies), epsilon):
            details.append(dict(map=m, policy=name, cell=x, k=len(times), **item))
    table(out / "V4A.csv", details)
    grouped = []
    for case in cases:
        m, name, x = case["key"]
        sample = [r for r in flights if r["role"] == case["role"]]
        require(len(sample) == case["n"] and {r["seed"] for r in sample} ==
                set(range(case["start"], case["start"] + case["n"])), "Missing seeds")
        observed = {metric: fsum(r[field] for r in sample) / len(sample)
                    for metric, field in [("detection", "hit"), ("distance", "distance")]}
        times = schedules[m, name, x]["times"]
        for item in mc.compare(times, observed, mc.bound(case["n"], len(cases))):
            grouped.append(dict(role=case["role"], map=m, policy=name, cell=x, **item))
    table(out / "V4B.csv", grouped)
    report = dict(cdf_error=delta, cdf_limit=epsilon, streams=sum(frequencies.values()),
                  schedule_checks=len(details), production_checks=len(grouped),
                  max_error={metric:max(v["error"] for v in details if v["metric"] == metric)
                             for metric in sorted({v["metric"] for v in details})})
    write_json(out / "statistics.json", report)
    require(delta <= epsilon and all(v["passed"] for v in details+grouped),
            "Statistical limit exceeded. Inspect V4A.csv, V4B.csv and statistics.json")
    return report

def execute(root, phase1, out, workers):
    print("Checking Phase 6 and Phase 1 archives", flush=True)
    study, refs, checks, env, aliases = archive(root, phase1)
    package = Path(__file__).resolve().parents[2]
    sources = [Path(__file__).resolve(), Path(mc.__file__).resolve(),
               *sorted((package / "adaptive_uav_sar/exact_evaluation").glob("*.py"))]
    write_json(out / "protocol.json", dict(environment=env, archive=study.provenance,
        phase1_summary=SUMMARY, simulation=asdict(study.config), sensor=asdict(study.sensor),
        phase2_sha256={str(p.relative_to(package)): digest(p) for p in sources},
        workers=workers, s6_aliases=aliases, distance_tolerance=DIST, mass_tolerance=MASS,
        streams=mc.STREAMS, generator="Philox", seed=mc.SAMPLE_SEED, production="default_rng",
        alpha_per_family=mc.ALPHA, production_bound=mc.bound(mc.PER_CASE, 8),
        sensor_bound=mc.bound(mc.STREAMS), deadlines=mc.DEADLINES,
        historical_first_hits={s:mc.first_hit(s) for s in SEEDS}))
    cells = {(c.row, c.col) for c in study.cases}
    schedules, prefixes, routes, history = {}, [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def validate(names):
            print("Running V1/V2:", names, flush=True)
            jobs = [(study.config, study.maps[m], m, name, cells) for m in MAPS for name in names]
            for data, samples, metadata in pool.map(route_job, jobs):
                schedules.update(data)
                prefixes.extend(samples)
                routes.append(metadata)
                table(out / "V1.csv", prefixes)
                table(out / "V2.csv", routes)
            print("Reconstructing V3:", names, flush=True)
            history.extend(historic(study, schedules, names, refs, checks))
            table(out / "V3.csv", history)
        validate(INITIAL)
        require(len(schedules) == 1260, "Incomplete initial schedules")
        cases = mc.select_cases(schedules)
        write_json(out / "frozen_cases.json", [dict(**c, schedule=schedules[c["key"]])
                                               for c in cases])
        print("Cases frozen. Running 1,600 ordinary flights", flush=True)
        jobs = [(study.config, study.maps[c["key"][0]], study.sensor, c, schedules[c["key"]],
                 start, min(start + 20, c["start"] + c["n"]))
                for c in cases for start in range(c["start"], c["start"] + c["n"], 20)]
        flights = []
        for batch in pool.map(production_job, jobs):
            flights.extend(batch)
            if len(flights) % 200 == 0:
                print(len(flights), "ordinary flights verified", flush=True)
                table(out / "production.csv", flights)
        print("Checking V4A and V4B", flush=True)
        stats = statistics(out, cases, schedules, flights)
        validate(EXTEND)
    summary = dict(status="passed", prefixes=len(prefixes), map_policies=len(routes),
                   initial_outcomes=37800, total_outcomes=sum(r["outcomes"] for r in history),
                   checkpoint_checks=sum(r["checkpoints"] for r in history),
                   physical_flights_v4b=len(flights), v4a_schedules=1260,
                   max_replay_distance_error=max(r["max_distance_error"] for r in history),
                   **stats)
    summary["files"] = {p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--phase1", type=Path,
                        default=Path("results/game_plan_3/controlled_20261227_174417"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    for protected in (args.phase1, args.results / "phase6_controlled_execution",
                      args.results / "game_plan_3/phase1_plan"):
        require(not out.is_relative_to(protected.resolve()), "Keep outputs outside archives")
    review = out.with_name(out.name + "_review.zip")
    require(args.workers > 0 and not review.exists(), "Use positive workers and a new output")
    out.mkdir(parents=True, exist_ok=False)
    try:
        execute(args.results, args.phase1, out, args.workers)
    except Exception:
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        with ZipFile(review, "x", ZIP_DEFLATED) as z:
            for file in sorted(out.iterdir()):
                if file.is_file():
                    z.write(file, file.name)
        print("Review archive:", review)


if __name__ == "__main__":
    main()
