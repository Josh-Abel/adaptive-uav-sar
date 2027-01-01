"""Step 2.6 exploratory diagnostics on verified Step 2.5 exports. No flights."""
import argparse
import csv
import hashlib
import json
import platform
import traceback
from collections import defaultdict
from math import fsum
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

MAPS = tuple(f"C{i}" for i in range(7))
POLICIES = ("S2", "C-A", "C-B", "S3", "C-C", "S6")
POOLED = "C1-C6"
BUDGET = 20000
EPS = 1e-12
# Pin only the numerical inputs used here. Platform metadata and plots can vary.
EXPECTED = {
    "spatial_arrays.npz": "18ba65973d4fc129935271287d6a6a0ef2ba0fcb9b37d4d685f5ece23d47f6bc",
    "reference_weighted_performance.csv": "626aa8cc33e24c8763d68bdfc763455c376fae49da024b4b6db552748bf234db",
    "exact_conditions.csv": "85571e4d97b1df222a3f8cb338368f13fb509dc047a15fcd64bb9ac012f85e0d",
    "exact_cumulative_detection.csv": "e2ad0b09dbefb491343a0be952fc6673cfb14312371885b631af1486b6f69598",
    "exact_policy_performance.csv": "bc7708de23e9d44fd8ca97e63e8f9e2e5c3618d5c8ab96be7b93d45b40b34643",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b, tol=EPS):
    check(abs(a - b) <= tol, f"Mismatch: {a} versus {b}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    check(summary["status"] == "passed" and summary["conditions"] == 1890
          and summary["routes"] == 42, "Need a passed Step 2.5 run")
    files = summary["files"]
    check(all(files.get(k) == h for k, h in EXPECTED.items()), "Unexpected numerical inputs")
    check(len(files) == 28 and "protocol.json" in files and "audit.json" in files, "Incomplete manifest")
    for name, h in files.items():
        path = (folder / name).resolve()
        check(path.is_relative_to(folder.resolve()) and digest(path) == h,
              f"Changed Step 2.5 file: {name}")
    p = json.loads((folder / "protocol.json").read_bytes())
    check(p["p_true"] == p["p_assumed"] == .8 and
          p["configuration"]["search_budget"] == BUDGET and
          p["configuration"]["regions_per_axis"] == 5, "Unexpected protocol")


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def save(path, records):
    check(len(records) > 0, f"Empty table: {path}")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def distribution(q):
    check(np.isfinite(q).all() and (q >= 0).all(), "Invalid probability")
    near(fsum(q.flat), 1.)


def normalized(q, coordinates):
    check(len(coordinates) == len(set(coordinates)), "Duplicate coordinate")
    weights = np.array([q[x] for x in coordinates], dtype=float)
    total = fsum(weights)
    check(total > 0, "No reference mass on selected cells")
    return weights / total, total


def gain(k):
    check(np.issubdtype(k.dtype, np.integer) and (k >= 0).all(), "Invalid counts")
    return 1. - (1. - .8)**k


def region_totals(a, side=5):
    h, w = a.shape
    check(h % side == w % side == 0, "Incomplete regions")
    return a.reshape(side, h//side, side, w//side).sum(axis=(1, 3))


def coverage(q, prior, counts, side=5):
    """Exact zeros are structural. Do not threshold low positive probabilities."""
    check(q.shape == prior.shape == counts.shape, "Grid mismatch")
    unseen = counts == 0
    regions = region_totals(prior, side)
    zero = np.repeat(np.repeat(regions == 0, q.shape[0]//side, axis=0),
                     q.shape[1]//side, axis=1)
    mass = lambda mask: float(q[mask].sum())
    missing = mass(unseen)
    parts = dict(unseen_zero_region=mass(unseen & zero),
                 unseen_zero_cell_in_positive_region=mass(unseen & ~zero & (prior == 0)),
                 unseen_positive_cell=mass(unseen & (prior > 0)))
    near(fsum(parts.values()), missing)
    return dict(unseen_cells=int(unseen.sum()), unseen_fraction=float(unseen.mean()),
                unseen_reference_mass=missing, unseen_prior_mass=float(prior[unseen].sum()),
                zero_region_reference_mass=mass(zero), zero_cell_reference_mass=mass(prior == 0),
                total_variation=float(np.abs(q-prior).sum()/2), **parts,
                fixed_route_ceiling=1-missing,
                residual_sensor_failure=float((q * (1-gain(counts)))[~unseen].sum()))


def contributions(q, s3, cb):
    """Partition the signed S3 minus C-B effect on the full reference grid."""
    delta = 100*q*(gain(s3)-gain(cb))
    missed = s3 == 0
    loss = float(delta[missed].sum())
    other = float(delta[~missed].sum())
    total = float(delta.sum())
    near(loss+other, total)
    return dict(s3_unobserved_pp=loss, s3_observed_net_pp=other, gap_pp=total)


def compare_curves(a, b, budget=BUDGET):
    """Right-continuous CDFs with simultaneous events evaluated together."""
    for series in (a, b):
        check(0 in series and budget in series, "Missing curve endpoint")
        prev = 0.
        for d,y in sorted(series.items()):
            check(0 <= d <= budget and prev-EPS <= y <= 1+EPS, "Invalid CDF")
            prev = y
    left = right = 0.
    points, changes = [], []
    leader = None
    for d in sorted(a.keys() | b.keys()):
        left, right = a.get(d, left), b.get(d, right)
        gap = left-right
        current = "tie" if abs(gap) <= EPS else ("S3" if gap > 0 else "C-B")
        points.append(dict(distance=d, s3=left, cb=right, gap_pp=100*gap, leader=current))
        if current != "tie" and current != leader:
            changes.append(dict(distance=d, previous=leader or "tie", leader=current))
            leader = current
    low = min(points, key=lambda r:r["gap_pp"])
    high = max(points, key=lambda r:r["gap_pp"])
    last = next((i for i in reversed(range(len(points))) if points[i]["leader"]=="S3"), None)
    # A lead at an event continues until the next event, excluding its endpoint.
    end = points[last+1]["distance"] if last is not None and last+1 < len(points) else None
    stats = dict(lead_reversals=max(0,len(changes)-1),
                 last_s3_leading_event=points[last]["distance"] if last is not None else None,
                 last_s3_lead_ends_at=end, final_leader=points[-1]["leader"],
                 minimum_gap_pp=low["gap_pp"], minimum_at=low["distance"],
                 maximum_gap_pp=high["gap_pp"], maximum_at=high["distance"])
    return points, changes, stats


def selected_average(group, weights):
    result = {}
    for k in ("detection","distance","observed"):
        values = [float(r[k]) for r in group]
        result["equal_"+k] = fmean(values)
        result["conditional_"+k] = fsum(float(w)*value for w,value in zip(weights,values,strict=True))
    return result


def pool(records, fields):
    check(len(records) == 6, "Pool C1 through C6 only")
    return {k:fmean(r[k] for r in records) for k in fields}


def analyze(folder, out):
    verify(folder)
    with np.load(folder/"spatial_arrays.npz", allow_pickle=False) as archive:
        arrays = {name:archive[name] for name in archive.files}
    q = arrays["C0"]
    check(q.shape == (100,100), "Unexpected reference shape")
    distribution(q)
    indexed = defaultdict(dict)
    for r in rows(folder/"exact_conditions.csv"):
        x = int(r["row"]), int(r["col"])
        g = indexed[r["map"],r["policy"]]
        check(x not in g, "Duplicate map-policy coordinate")
        g[x] = r
    coords = sorted(indexed["C0","S2"])
    check(len(coords)==45 and len(indexed)==42, "Incomplete matched targets")
    weights, mass = normalized(q, coords)
    selected = {(r["scope"],r["policy"]):r for r in rows(folder/"exact_policy_performance.csv")}
    full = {(r["scope"],r["policy"]):r for r in rows(folder/"reference_weighted_performance.csv")}
    tables = defaultdict(list)
    tables["selected_weights"] = [dict(row=x[0],col=x[1],reference=float(q[x]),weight=float(w))
                                  for x,w in zip(coords,weights)]
    results = {}
    for m in MAPS:
        prior = arrays[m]
        distribution(prior)
        for p in POLICIES:
            key = m,p
            counts = arrays[m+"_"+p]
            diag = coverage(q,prior,counts)
            prob = gain(counts)
            near(float((q*prob).sum()),float(full[key]["detection"]))
            near(diag["unseen_reference_mass"],float(full[key]["unobserved"]))
            near(diag["fixed_route_ceiling"]-diag["residual_sensor_failure"],
                 float(full[key]["detection"]))
            tables["unobserved_mass"].append(dict(map=m,policy=p,**diag))
            check(sorted(indexed[key])==coords, "Unmatched cells")
            group = [indexed[key][x] for x in coords]
            for x,r in zip(coords,group):
                check(counts[x]==int(r["k"]), "Wrong observation count")
                near(prob[x],float(r["detection"]))
            values = selected_average(group,weights)
            for k in ("detection","distance","observed"):
                near(values["equal_"+k],float(selected[key][k]),1e-8 if k=="distance" else EPS)
                values["full_"+k] = float(full[key][k])
            results[key] = values
            if p == "S3":
                matrices = [region_totals(a) for a in (q, prior, q*(counts==0), counts==0)]
                for i,j in np.ndindex((5,5)):
                    ref, supplied, lost, cells = [float(a[i,j]) for a in matrices]
                    tables["s3_regions"].append(dict(map=m,region_id=5*i+j,region_row=i,region_col=j,
                        reference=ref,prior=supplied,unseen_reference=lost,unseen_cells=int(cells)))
        part = contributions(q,arrays[m+"_S3"],arrays[m+"_C-B"])
        near(part["gap_pp"],100*(results[m,"S3"]["full_detection"]-results[m,"C-B"]["full_detection"]))
        tables["weighted_decomposition"].append(dict(scope=m,**part))
    parts = tables["weighted_decomposition"]
    parts.append(dict(scope=POOLED,**pool(parts[1:],["s3_unobserved_pp","s3_observed_net_pp","gap_pp"])))
    for p in POLICIES:
        results[POOLED,p] = pool([results[m,p] for m in MAPS[1:]],results["C0",p].keys())
    tables["weighting_comparison"] = [dict(scope=m,policy=p,**r) for (m,p),r in results.items()]
    curves = defaultdict(dict)
    for r in rows(folder/"exact_cumulative_detection.csv"):
        if r["policy"] in ("S3","C-B"):
            c = curves[r["scope"],r["policy"]]
            d = float(r["distance"])
            check(d not in c, "Duplicate distance in exported curve")
            c[d] = float(r["detection"])
    for m in (*MAPS,POOLED):
        gaps = {k+"_pp":100*(results[m,"S3"][k+"_detection"]-results[m,"C-B"][k+"_detection"])
                for k in ("equal","conditional","full")}
        tables["weighting_gaps"].append(dict(scope=m,**gaps))
        points,changes,summary = compare_curves(curves[m,"S3"],curves[m,"C-B"])
        near(points[-1]["gap_pp"],gaps["equal_pp"],1e-9)
        tables["crossover_summary"].append(dict(scope=m,**summary))
        tables["curve_gaps"].extend(dict(scope=m,**r) for r in points)
        tables["lead_changes"].extend(dict(scope=m,**r) for r in changes)
    for name,records in tables.items():
        save(out/(name+".csv"),records)
    meta = dict(step25_summary=digest(folder/"summary.json"),inputs=EXPECTED,
                script=digest(Path(__file__)),python=platform.python_version(),numpy=np.__version__,
                curve_population="equal selected targets",tie_tolerance=EPS,
                conditional_weight="C0 mass divided by total C0 mass on the same 45 coordinates",
                decomposition="S3 minus C-B. Net contributions split by S3 observation status.",
                units="Fractions unless _pp. Distances in mission travel units. Region indices start at 0.")
    dump(out/"protocol.json",meta)
    audit = dict(status="passed",selected_reference_mass=mass,flights_run=0,
                 rows={k:len(v) for k,v in tables.items()},
                 files={f.name:digest(f) for f in sorted(out.iterdir()) if f.is_file()})
    dump(out/"summary.json",audit)
    return audit


def run(folder,out):
    folder,out = folder.resolve(),out.resolve()
    review = out.with_name(out.name+"_review.zip")
    check(not out.is_relative_to(folder), "Keep output outside Step 2.5")
    check(not out.exists() and not review.exists(), "Choose a new output name")
    out.mkdir(parents=True)
    try:
        result = analyze(folder,out)
    except Exception:
        (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        with ZipFile(review,"x",ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file():
                    z.write(f,f.name)
    print(result["status"],result["rows"])
    print("Review archive",review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("results/game_plan_3/phase2_exact_01"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    run(args.input,args.out)
