"""Step 2.5. Regenerate routes, verify historical links and score two populations."""
import argparse
import json
import traceback
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from math import fsum
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from adaptive_uav_sar.exact_evaluation.trajectory import build_all_miss_trajectory
from adaptive_uav_sar.game_plan_3.phase1_inputs import MAPS, SEEDS, digest, require, rows
from adaptive_uav_sar.simulation.region_sweep import partition_regions
from . import phase2_sampling as mc
from . import phase2_validation as v

POLICIES = ("S2", "C-A", "C-B", "S3", "C-C", "S6")
# Original verified Mac tables. Runtime metadata can vary independently.
V4A = "f10d1c526254183fece3f063639638a986a58de9e83d8f735262b909ebe1763a"
V3 = "53bce15af7eee0312c0ac04128436fd8c42834b5ce996046dc131043f52a7436"


def near(x, y, label, tol=1e-12):
    require(abs(x-y) <= tol, f"{label}: {x} vs {y}")


def evidence(folder):
    s = json.loads((folder/"summary.json").read_bytes())
    require(s["status"] == "passed" and s["total_outcomes"] == 56700
            and s["files"]["V4A.csv"] == V4A and s["files"]["V3.csv"] == V3
            and len(s["files"]) == 10, "Expected verified Step 2.4 evidence")
    for name, h in s["files"].items():
        require(Path(name).name == name and digest(folder/name) == h, f"Changed evidence {name}")
    protocol = json.loads((folder/"protocol.json").read_bytes())
    base = Path(__file__).resolve().parents[2]
    for name, h in protocol["phase2_sha256"].items():
        require(digest(base/name) == h, f"Changed Step 2.4 source {name}")
    return protocol


def verify_metrics(a):
    near(a["detection"] + a["failure"], 1, "probability")
    near(a["first"] + a["later"], a["detection"], "first + later")
    near(a["auc"], 1-a["distance"]/mc.B, "AUC")
    near(a["by_20000"], a["detection"], "final checkpoint")


def support(prior, regions, x):
    if prior[x] > 0:
        return "positive"
    return "zero_region" if regions[x] == 0 else "zero_cell"


def reference_weights(study):
    q = study.maps["C0"][0]
    ids = study.provenance["arrays"]
    require(all(ids[m]["ground_truth"] == ids["C0"]["corrupted_prior"] for m in MAPS),
            "C0 does not match every archived ground truth")
    require(np.isfinite(q).all() and (q >= 0).all(), "Invalid weights")
    near(fsum(q.flat), 1., "Reference mass")
    for m, (_, valid, _) in study.maps.items():
        require(not q[~valid].any(), f"Reference mass outside valid cells {m}")
    return q


def full_grid(t, q):
    """Score every valid cell. Independently integrate the marginal gain per event."""
    valid = t.result.target_valid_mask
    require(valid.shape == q.shape and not q[~valid].any(), "Invalid reference mask")
    near(fsum(q.flat), 1, "Reference sum")
    counts = np.zeros(q.shape, dtype=np.int32)
    weighted = defaultdict(list)
    for x in np.ndindex(q.shape):
        if not valid[x]:
            continue
        times = t.distances(x)
        counts[x] = len(times)
        metrics = mc.analytical(times)
        verify_metrics(metrics)
        for key, value in dict(metrics, observed=int(bool(times))).items():
            weighted[key].append(float(q[x])*value)
    result = {k:fsum(values) for k, values in weighted.items()}
    result["unobserved"] = fsum(q[counts == 0])
    near(result["observed"]+result["unobserved"], 1, "Mass partition")
    verify_metrics(result)
    seen = defaultdict(int)
    gains, savings = [], []
    for event in t.result.observations:
        x = event.position
        if valid[x]:
            gain = float(q[x])*mc.P*(1-mc.P)**seen[x]
            seen[x] += 1
            gains.append(gain)
            savings.append(gain*(mc.B-event.total_distance))
    near(fsum(gains), result["detection"], "Weighted event check")
    near(mc.B-fsum(savings), result["distance"], "Weighted distance check", 1e-8)
    require(sum(seen.values()) == int(counts.sum()), "Observation count mismatch")
    return result, counts


def route_hash(r):
    h = sha256()
    h.update(repr((r.regions_started, r.regions_completed)).encode())
    for move in r.movements:
        h.update(repr(move).encode())
    for e in r.observations:
        h.update(repr((e.index, e.position, e.phase, e.total_distance)).encode())
    return h.hexdigest()


def score_selected(t, m, name, cells, prior, regions, refs, checks, attempts, schedules):
    lookup = defaultdict(list)
    for o in t.result.observations:
        if o.position in cells:
            lookup[o.position].append(o)
    for x, cases in sorted(cells.items()):
        times = t.distances(x)
        events = lookup[x]
        require(times == tuple(e.total_distance for e in events), "Index mismatch")
        identity = dict(map=m, policy=name, target=cases[0].target_id, row=x[0], col=x[1])
        schedule = dict(times=times, indices=[e.index+1 for e in events],
                        end=t.result.distance_traveled, observations=len(t.result.observations))
        schedules.write(json.dumps(dict(identity, **schedule, phases=[e.phase for e in events]))+"\n")
        history = []
        for c in cases:
            key = c.case_id, name
            row = refs[key]
            v.replay(schedule, attempts[c.seed], row, None if name == "S6" else checks[key], key)
            history.append(row)
        a = mc.analytical(times)
        verify_metrics(a)
        yield dict(identity, **a, k=len(times), observed=int(bool(times)),
                   first_distance=times[0] if times else None,
                   support=support(prior, regions, x), prior=float(prior[x]),
                   historical_hits=sum(r["success"] == "True" for r in history),
                   historical_distance=fsum(float(r["penalized_distance"]) for r in history)/len(history),
                   times=times)


def overlap(folder, records):
    data = {(r["map"], r["policy"], str((r["row"], r["col"]))): r for r in records}
    seen = set()
    for a in rows(folder/"V4A.csv"):
        key = a["map"], a["policy"], a["cell"]
        field = a["metric"]
        require((key, field) not in seen and int(a["k"]) == data[key]["k"], "V4A keys")
        seen.add((key, field))
        near(float(a["analytical"]), data[key][field], str(key), 1e-8 if field=="distance" else 1e-12)
    require(len(seen)==13860, "Missing V4A checks")
    return len(seen)


def collect(root, phase1, validation, out):
    print("Verifying Step 2.4 and historical archives", flush=True)
    saved = evidence(validation)
    study, refs, checks, env, aliases = v.archive(root, phase1)
    require(study.provenance == saved["archive"] and
            env["source_sha256"] == saved["environment"]["source_sha256"], "Provenance mismatch")
    require(study.sensor.P_D == mc.P and study.config.search_budget == mc.B, "Wrong model")
    q = reference_weights(study)
    attempts = {s:mc.first_hit(s) for s in SEEDS}
    v.write_json(out/"protocol.json", dict(environment=env, configuration=asdict(study.config),
        archive=study.provenance, phase1_summary=v.SUMMARY, validation=digest(validation/"summary.json"),
        phase2=saved["phase2_sha256"], p_true=mc.P, p_assumed=mc.P,
        primary="Equal weights on 45 registered coordinates and C1-C6. C0 separate.",
        exploratory="Fixed C0 ground truth on every valid cell. Equal map weights.",
        sources={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("phase2_*.py"))}))
    records, routes, grid, rasters = [], [], {}, {}
    groups = defaultdict(lambda: defaultdict(list))
    for c in study.cases:
        groups[c.map_id][c.row, c.col].append(c)
    with (out/"observation_schedules.jsonl").open("x", encoding="utf8") as schedules:
        for m in MAPS:
            print("Regenerating six routes for", m, flush=True)
            prior, valid, traversable = study.maps[m]
            rasters[m] = prior
            cells = groups[m]
            require(len(cells)==45 and all(sorted(c.seed for c in g)==list(SEEDS)
                                            for g in cells.values()), "Wrong case grid")
            regions = np.zeros_like(prior)
            for region in partition_regions(prior.shape, study.config.regions_per_axis):
                regions[region.slices] = prior[region.slices].sum()
            for name in POLICIES:
                t = build_all_miss_trajectory(name, study.config, prior, p_assumed=mc.P,
                    placeholder_target=min(cells), target_valid_mask=valid,
                    uav_traversable_mask=traversable)
                r = t.result
                routes.append(dict(map=m, policy=name, observations=len(r.observations),
                    distance=r.distance_traveled, sweeps=len(r.regions_completed),
                    valid_cells=int(valid.sum()), updates=r.bayesian_update_count,
                    termination=r.termination_reason.value, physical_sha256=route_hash(r)))
                records.extend(score_selected(t,m,name,cells,prior,regions,refs,checks,attempts,schedules))
                grid[m,name], rasters[m+"_"+name] = full_grid(t,q)
    require(len({r["physical_sha256"] for r in routes if r["policy"]=="S6"})==1,"S6 drift")
    require(len(routes)==42 and len(records)==1890 and
            len({(r["map"],r["policy"],r["target"]) for r in records})==1890, "Incomplete matrix")
    shared = overlap(validation, records)
    v.table(out/"trajectory_summary.csv", routes)
    v.table(out/"exact_conditions.csv", ({k:x for k,x in r.items() if k!="times"} for r in records))
    np.savez_compressed(out/"spatial_arrays.npz", **rasters)
    v.write_json(out/"grid_by_map.json", [dict(map=m,policy=p,**a) for (m,p),a in grid.items()])
    return records, grid, rasters, dict(routes=len(routes), conditions=len(records),
        corrupted=sum(r["map"]!="C0" for r in records), historical=len(records)*len(SEEDS),
        checkpoint_checks=len(checks)*4, s6_aliases=aliases, step24_metrics=shared,
        valid_cell_scores=sum(r["valid_cells"] for r in routes))

def report(out, perf, hist, weighted, outputs, comparison):
    scope = "C1-C6"
    a,w = perf[scope],weighted[scope]
    lines = ["# Exact sensor evaluation", "",
        "The primary table gives equal weight to each of 45 selected coordinates on each of six corrupted maps. "
        "The exploratory columns use all valid cells weighted by the same C0 reference distribution on every map. "
        "Failures cost 20,000 units. Historical rates use 30 shared streams per map and target.", "",
        "| Policy | Sampled | Exact | Observed | Mean penalty | Weighted detection | Weighted penalty |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for p in POLICIES:
        lines.append(f"| {p} | {hist[scope][p]['detection']:.2%} | {a[p]['detection']:.2%} | "
                     f"{a[p]['observed']:.2%} | {a[p]['distance']:,.2f} | "
                     f"{w[p]['detection']:.2%} | {w[p]['distance']:,.2f} |")
    lines.extend(["", "## Scheduling under map error", "",
        "Both policies update their beliefs. C-B requires a full cycle before repeat sweeps. S3 allows immediate repeats. "
        "Negative differences favor C-B for detection. C0 uses the reference prior.", "",
        "| Population | S3 minus C-B on C0 (pp) | On C1-C6 (pp) | Change (pp) |","|---|---:|---:|---:|"])
    for label,values in [("Selected",perf),("Reference weighted",weighted)]:
        base,corrupt = [100*(values[s]["S3"]["detection"]-values[s]["C-B"]["detection"])
                        for s in ("C0",scope)]
        lines.append(f"| {label} | {base:+.3f} | {corrupt:+.3f} | {corrupt-base:+.3f} |")
    lines.extend(["","## Contributions on the selected targets","",
        "Each row contributes to the overall gap across 270 matched cases. An opportunity can arise during transit.","",
        "| S3 relative to C-B | Cases | Detection (pp) | Distance |","|---|---:|---:|"])
    for item in outputs["paired_opportunity_analysis"]:
        if item["scope"]==scope:
            lines.append(f"| {item['category']} | {item['count']} | "
                         f"{item['contribution_detection_pp']:+.4f} | {item['contribution_distance']:+.2f} |")
    lines.extend(["","## Supplementary review","",
                  "| Metric | Independent | Review | Matches rounding |","|---|---:|---:|---|"])
    for r in comparison:
        lines.append(f"| {r['metric']} | {r['exact']:.6f} | {r['review']:.2f} | {r['agrees_at_two_decimals']} |")
    lines.extend(["","## Reading the exports","",
        "Rates are fractions unless labeled as percentages or percentage points. K counts opportunities on an all-miss route. "
        "Expected attempts account for early stopping. Empty conditional means are blank. "
        "The coverage curve counts actual first observations. Checkpoints use the original 20,000-unit plan.",
        "", "Figures 2 and 6 compare both populations. Figures 1 and 3 through 5 use the selected targets. "
        "The spatial example uses the largest S3 disadvantage against C-B among C1-C6, with map ID breaking ties.",
        "", "Exact expectations remove independent sensor sampling error under the fixed model. "
        "The selected cases are purposive and the weighted analysis assumes one synthetic landscape. "
        "Neither estimates performance on unseen landscapes. Historical bootstrap intervals remain in the Phase 1 archive."])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def execute(args):
    from .phase2_tables import tables
    from .phase2_figures import draw
    out = args.out
    records, grid, rasters, audit = collect(args.results,args.phase1,args.validation,out)
    perf,hist,weighted,curves,outputs,comparison = tables(out,records,grid)
    report(out,perf,hist,weighted,outputs,comparison)
    draw(out,rasters,perf,hist,weighted,curves,outputs)
    audit.update(status="passed",advisor_rounding_matches=sum(r["agrees_at_two_decimals"]
                 for r in comparison),figures=len(list((out/"figures").glob("*.png"))))
    require(audit["figures"]==7,"Incomplete figures")
    v.write_json(out/"audit.json",audit)
    print(json.dumps(audit,indent=2))
    files = {str(f.relative_to(out)):digest(f) for f in sorted(out.rglob("*")) if f.is_file()}
    v.write_json(out/"summary.json",dict(audit,files=files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--phase1",type=Path,default=Path("results/game_plan_3/controlled_20261227_174417"))
    p.add_argument("--validation",type=Path,default=Path("results/game_plan_3/phase2_validation_01"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    out = args.out.resolve()
    for old in (args.phase1,args.validation,args.results/"phase6_controlled_execution",
                args.results/"game_plan_3/phase1_plan"):
        require(not out.is_relative_to(old.resolve()), "Keep outputs outside historical folders")
    review = out.with_name(out.name+"_review.zip")
    require(not review.exists(),"Use a fresh output name")
    out.mkdir(parents=True,exist_ok=False)
    try:
        execute(args)
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        with ZipFile(review,"x",ZIP_DEFLATED) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    z.write(f,str(f.relative_to(out)))
        print("Review archive",review)


if __name__ == "__main__":
    main()
