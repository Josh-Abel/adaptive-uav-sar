"""Matched summaries. Rates are fractions unless a column ends in _pp."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from .phase2_experiment import MAPS, POLICIES, near, require, mc, v

PRIMARY = "C1-C6"
SCOPES = (PRIMARY, *MAPS)
METRICS = ("observed","detection","failure","first","later","distance","auc","attempts",
           "by_5000","by_10000","by_15000","by_20000")
PAIRS = (("C-A","S2"),("C-B","C-A"),("S3","C-B"),("S3","S2"),
         ("C-C","C-A"),("S3","C-C"),("S2","S6"),("C-B","S6"),("S3","S6"))
CATEGORIES = ("lost coverage","gained coverage","fewer","equal positive","more","neither")


def selected(records):
    first = [r["first_distance"] for r in records if r["observed"]]
    return dict(n=len(records), unobserved_count=len(records)-len(first),
                mean_k=fmean(r["k"] for r in records),
                two_plus=fmean(r["k"]>=2 for r in records),
                three_plus=fmean(r["k"]>=3 for r in records),
                mean_first_if_observed=fmean(first) if first else None,
                **{k:fmean(r[k] for r in records) for k in METRICS})


def sampled(records):
    return dict(detection=sum(r["historical_hits"] for r in records)/(30*len(records)),
                distance=fmean(r["historical_distance"] for r in records))


def category(a, b):
    if not a:
        return "lost coverage" if b else "neither"
    if not b:
        return "gained coverage"
    return "more" if a>b else "fewer" if a<b else "equal positive"


def paired(left, right):
    def keyed(group):
        result = {(r["map"], r["target"]):r for r in group}
        require(len(result)==len(group), "Duplicate target")
        return result
    a,b = keyed(left),keyed(right)
    require(a.keys()==b.keys() and a, "Unmatched coordinates")
    groups = defaultdict(list)
    for key in sorted(a):
        groups[category(a[key]["k"],b[key]["k"])].append((a[key],b[key]))
    for label in CATEGORIES:
        pairs = groups[label]
        row = dict(category=label, count=len(pairs), denominator=len(a))
        for metric,scale in (("detection_pp",100),("distance",1)):
            k = metric.removesuffix("_pp")
            total = scale*fsum(x[k]-y[k] for x,y in pairs)
            row["mean_"+metric] = total/len(pairs) if pairs else None
            row["contribution_"+metric] = total/len(a)
        yield row


def cumulative(records):
    """Right-continuous step function on full 20,000-unit routes."""
    events = defaultdict(lambda:[0.,0])
    for t in (0, *mc.DEADLINES):
        events[t]
    for r in records:
        for j,d in enumerate(r["times"]):
            events[d][0] += mc.P*(1-mc.P)**j
            events[d][1] += int(j==0)
    detection = covered = previous = area = 0.
    for d,(gain,new) in sorted(events.items()):
        area += detection*(d-previous)
        previous = d
        detection += gain/len(records)
        covered += new/len(records)
        require(0 <= detection <= covered+1e-12 and covered<=1+1e-12, "Curve bounds")
        if d in mc.DEADLINES:
            near(detection, fmean(r[f"by_{int(d)}"] for r in records), "Checkpoint")
        yield dict(distance=d,detection=min(1.,detection),coverage=min(1.,covered))
    near(area/mc.B, fmean(r["auc"] for r in records), "Integrated curve")


def interaction(scores):
    effect = (scores["S3"]-scores["C-C"])-(scores["C-B"]-scores["C-A"])
    alternate = (scores["S3"]-scores["C-B"])-(scores["C-C"]-scores["C-A"])
    near(effect, alternate, "Interaction",1e-8)
    path = fsum(scores[a]-scores[b] for a,b in PAIRS[:3])
    near(path, scores["S3"]-scores["S2"], "Path",1e-8)
    return effect


def contrasts(scope, exact, historical):
    for metric in ("detection","first","later","distance"):
        scale = 1 if metric=="distance" else 100
        scores = {p:exact[p][metric] for p in POLICIES}
        old = {p:historical[p][metric] for p in POLICIES} if metric in ("detection","distance") else None
        for a,b in (*PAIRS,("interaction",None)):
            def delta(values):
                return scale*(values[a]-values[b] if b else interaction(values))
            yield dict(scope=scope, comparison=f"{a} minus {b}" if b else a,
                       metric=metric, unit="distance" if scale==1 else "pp",
                       exact=delta(scores), historical=delta(old) if old else None)


def advisor(current, old):
    # Called only after saving the independent comparison tables.
    targets = [("S2 detection (%)", "detection", "S2", 96.75),
               ("S3 detection (%)", "detection", "S3", 84.41),
               ("S3 minus S2 detection (pp)", "detection", None, -12.34),
               ("S3 minus S2 distance", "distance", None, 1431.86)]
    for label,metric,name,target in targets:
        def value(data):
            x = data[name][metric] if name else data["S3"][metric]-data["S2"][metric]
            return x*(100 if metric=="detection" else 1)
        x = value(current)
        yield dict(metric=label,historical=value(old),exact=x,review=target,
                   difference=x-target,agrees_at_two_decimals=f"{x:.2f}"==f"{target:.2f}")


def tables(out, records, grid):
    data = defaultdict(list)
    for r in records:
        data[r["map"],r["policy"]].append(r)
        if r["map"] != "C0":
            data[PRIMARY,r["policy"]].append(r)
    outputs = defaultdict(list)
    perf, hist, weighted, curves = {}, {}, {}, {}
    for s in SCOPES:
        perf[s], hist[s], weighted[s] = {}, {}, {}
        for p in POLICIES:
            g = data[s,p]
            require(len(g)==(270 if s==PRIMARY else 45),"Invalid denominator")
            identity = dict(scope=s,policy=p)
            a = perf[s][p] = selected(g)
            h = hist[s][p] = sampled(g)
            outputs["exact_policy_performance"].append(dict(identity, **a))
            outputs["historical_reconciliation"].append(dict(identity, sampled_n=30*len(g),
                sampled_detection=h["detection"], exact_detection=a["detection"],
                change_pp=100*(a["detection"]-h["detection"]), sampled_distance=h["distance"],
                exact_distance=a["distance"], change_distance=a["distance"]-h["distance"]))
            outputs["detection_decomposition"].append(dict(identity, **{k:a[k] for k in
                ("observed","first","later","detection")}))
            near(a["first"], mc.P*a["observed"], "First hits")
            maps = MAPS[1:] if s==PRIMARY else [s]
            w = weighted[s][p] = {k:fmean(grid[m,p][k] for m in maps) for k in grid["C0",p]}
            outputs["reference_weighted_performance"].append(dict(identity, **w,
                selected_detection=a["detection"], selected_distance=a["distance"]))
            freq = Counter(r["k"] for r in g)
            for k,n in sorted(freq.items()):
                outputs["opportunities_by_k"].append(dict(identity,k=k,count=n,share=n/len(g)))
            for label,low,high in [("0",0,0),("1",1,1),("2",2,2),("3",3,3),
                                    ("4",4,4),("5-9",5,9),("10+",10,float("inf"))]:
                n = sum(v for k,v in freq.items() if low<=k<=high)
                outputs["observation_opportunities"].append(dict(identity,band=label,count=n,share=n/len(g)))
            for label in ("positive","zero_cell","zero_region"):
                part = [r for r in g if r["support"]==label]
                summary = selected(part) if part else {k:None for k in a}
                summary["n"] = len(part)
                outputs["support_analysis"].append(dict(identity,support=label,**summary))
            curve = curves[s,p] = list(cumulative(g))
            outputs["exact_cumulative_detection"].extend(dict(identity,**r) for r in curve)
        outputs["exact_policy_contrasts"].extend(contrasts(s,perf[s],hist[s]))
        paired_rows = list(paired(data[s,"S3"],data[s,"C-B"]))
        for k,field,scale in [("detection","detection_pp",100),("distance","distance",1)]:
            near(fsum(r["contribution_"+field] for r in paired_rows),
                 scale*(perf[s]["S3"][k]-perf[s]["C-B"][k]), "Paired total",1e-8)
        outputs["paired_opportunity_analysis"].extend(dict(scope=s,**r) for r in paired_rows)
    for population, values in (("selected",perf),("reference_weighted",weighted)):
        for s in SCOPES:
            for p in POLICIES:
                a,b = values[s][p],values["C0"][p]
                outputs["corruption_sensitivity"].append(dict(population=population,scope=s,policy=p,
                    detection=a["detection"], change_from_C0_pp=100*(a["detection"]-b["detection"]),
                    distance=a["distance"], change_distance=a["distance"]-b["distance"]))
            def gap(scope):
                return 100*(values[scope]["S3"]["detection"]-values[scope]["C-B"]["detection"])
            outputs["scheduling_gap"].append(dict(population=population,scope=s,
                s3_minus_cb_pp=gap(s),change_from_C0_pp=gap(s)-gap("C0")))
    for name,items in outputs.items():
        v.table(out/(name+".csv"),items)
    comparison = list(advisor(perf[PRIMARY],hist[PRIMARY]))
    v.table(out/"advisor_reconciliation.csv", comparison)
    return perf,hist,weighted,curves,outputs,comparison
