"""Independent Bernoulli sampling and simultaneous checks for Step 2.4."""

from collections import Counter
from math import fsum, log, sqrt

import numpy as np

from adaptive_uav_sar.exact_evaluation import evaluate_schedule

P = .8
B = 20_000
DEADLINES = (5000, 10000, 15000, B)
STREAMS = 1_000_000
SAMPLE_SEED = 24002401
SEED_START = 24010000
PER_CASE = 200
ALPHA = .01  # separate family for each experiment
ROUNDING = 1e-12


def bound(n, families=1):
    return sqrt(log(2 * families / ALPHA) / (2 * n))


def first_hit(seed):
    """Replay the sampled sensor's target-only draw order, independent of route."""
    rng = np.random.default_rng(seed)
    j = 1
    while rng.random() >= P:
        j += 1
    return j


def sample_histogram(n=STREAMS, seed=SAMPLE_SEED):
    """Each surviving stream takes one fresh uniform draw per round."""
    if n < 1:
        raise ValueError("Expected positive stream count")
    rng = np.random.Generator(np.random.Philox(seed))
    counts = Counter()
    remaining = n
    j = 0
    while remaining:
        j += 1
        hits = int(np.count_nonzero(rng.random(remaining) < P))
        counts[j] = hits
        remaining -= hits
    return counts


def cdf_error(counts):
    # At and beyond the last sampled hit the empirical CDF is 1, so the
    # remaining error is nonincreasing. Include gaps in the sampled support.
    n = sum(counts.values())
    cumulative = 0
    errors = []
    for j in range(1, max(counts) + 1):
        cumulative += counts.get(j, 0)
        errors.append(abs(cumulative / n - (1 - (1 - P)**j)))
    return max(errors)


def predict(times, j):
    if j <= len(times):
        return True, j, times[j - 1]
    return False, len(times), B


def empirical(times, counts):
    """Weight realized outcomes by observed counts only, never by theoretical p."""
    records = [(count, *predict(times, j)) for j, count in counts.items()]
    n = sum(counts.values())
    def mean(fn):
        return fsum(m * fn(hit, attempts, cost)
                    for m, hit, attempts, cost in records) / n
    observed = dict(
        detection=mean(lambda h, a, d: h),
        failure=mean(lambda h, a, d: not h),
        first=mean(lambda h, a, d: h and a == 1),
        later=mean(lambda h, a, d: h and a > 1),
        attempts=mean(lambda h, a, d: a),
        distance=mean(lambda h, a, d: d),
        auc=mean(lambda h, a, d: (B - d) / B))
    for t in DEADLINES:
        observed[f"by_{t}"] = mean(lambda h, a, d: h and d <= t)
    return observed


def analytical(times):
    a = evaluate_schedule(times, p_true=P, budget=B, checkpoints=DEADLINES)
    metrics = dict(detection=a.detection_probability, failure=a.failure_probability,
                   first=a.first_hit_probability, later=a.later_hit_probability,
                   attempts=a.expected_attempts, distance=a.expected_penalized_distance,
                   auc=a.normalized_auc)
    metrics.update({f"by_{int(t)}": v for t, v in a.detection_by})
    return metrics


def compare(times, observed, epsilon):
    expected = analytical(times)
    factors = dict(later=2, distance=B, attempts=max(0, len(times) - 1))
    for metric, value in observed.items():
        error = abs(value - expected[metric])
        limit = epsilon * factors.get(metric, 1)
        yield dict(metric=metric, analytical=expected[metric], sampled=value,
                   error=error, limit=limit, passed=error <= limit + ROUNDING)


def select_cases(schedules):
    """Fixed ordering and lexicographic tie breaks, before new outcomes."""
    rules = [
        ("S2", "two", lambda a: len(a["times"]) == 2),
        ("S2", "three_plus", lambda a: len(a["times"]) >= 3),
        ("S6", "transit", lambda a: a["phase"] == "transit"),
        ("S6", "early", lambda a: a["times"] and a["times"][0] <= 2000),
        ("S3", "unseen", lambda a: not a["times"]),
        ("S3", "late", lambda a: a["times"] and a["times"][0] >= 15000),
        ("C-B", "zero_support", lambda a: a["zero"] and a["times"]),
        ("C-B", "one", lambda a: len(a["times"]) == 1)]
    chosen = []
    for i, (name, role, rule) in enumerate(rules):
        candidates = [key for key in sorted(schedules)
                      if key[1] == name and rule(schedules[key])
                      and key not in [item["key"] for item in chosen]]
        if not candidates:
            raise ValueError(f"No qualifying {name} schedule for {role}")
        chosen.append(dict(key=candidates[0], role=role,
                           start=SEED_START + PER_CASE * i, n=PER_CASE))
    return chosen
