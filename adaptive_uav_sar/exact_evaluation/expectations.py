"""Integrate independent sensor trials for a single stationary target cell."""

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from math import exp, expm1, fsum, isfinite, log1p
from numbers import Real


@dataclass(frozen=True)
class SensorExpectations:
    """All probabilities are unconditional given the candidate cell and route."""

    available_attempts: int
    detection_probability: float
    failure_probability: float
    first_hit_probability: float
    later_hit_probability: float
    expected_attempts: float
    expected_penalized_distance: float
    normalized_auc: float
    detection_by: tuple[tuple[float, float], ...]


def _number(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def evaluate_schedule(
    distances: Iterable[float], *, p_true: float, budget: float,
    checkpoints: Iterable[float] = (),
) -> SensorExpectations:
    """Score one complete all-miss observation schedule, in cumulative distance.

    Include only actual opportunities at this cell, in nondecreasing order.
    Equal distances count as distinct trials. The caller must remove duplicate
    logging of the same event. Checkpoints are inclusive and retain input order.
    Failure costs the full positive budget, even with unused travel remaining.

    p_true is the physical probability per independent trial. This function
    neither constructs a route nor changes the planner's assumed likelihood.
    A perfect sensor can be scored given a valid schedule. That does not
    establish that a Bayesian planner can condition on impossible misses.
    """
    p = _number(p_true, "p_true")
    b = _number(budget, "budget")
    if not 0 <= p <= 1 or b <= 0:
        raise ValueError("Require 0 <= p_true <= 1 and budget > 0")

    def distance(value: float) -> float:
        d = _number(value, "distance")
        if not 0 <= d <= b:
            raise ValueError("Distance outside [0, budget]")
        return d

    times = tuple(distance(d) for d in distances)
    if any(y < x for x, y in zip(times, times[1:])):
        raise ValueError("Observation distances must be nondecreasing")
    k = len(times)
    # Avoid cancellation in 1 - (1-p)**n when p is very small.
    log_miss = log1p(-p) if p < 1 else None

    def hit(n: int) -> float:
        if not n:
            return 0.0
        return 1.0 if log_miss is None else -expm1(n * log_miss)

    def survive(n: int) -> float:
        if not n:
            return 1.0
        return 0.0 if log_miss is None else exp(n * log_miss)

    # Attempt j+1 is reached only after j misses. Sum its probability
    # directly, including p=0 where dividing detection by p is undefined.
    reach = tuple(survive(j) for j in range(k))
    failure = survive(k)
    success_cost = fsum(r * p * d for r, d in zip(reach, times))
    # Integrate the full detection step function independently of the cost.
    # An observation at b adds probability but contributes no area.
    ends = times[1:] + (b,)
    auc = fsum(hit(j) * ((end - start) / b)
               for j, (start, end) in enumerate(zip(times, ends), 1))

    return SensorExpectations(
        available_attempts=k,
        detection_probability=hit(k),
        failure_probability=failure,
        first_hit_probability=p if k else 0.0,
        later_hit_probability=(1 - p) * hit(k - 1) if k else 0.0,
        expected_attempts=fsum(reach),
        expected_penalized_distance=success_cost + failure * b,
        normalized_auc=auc,
        detection_by=tuple((d, hit(bisect_right(times, d)))
                           for d in map(distance, checkpoints)),
    )
