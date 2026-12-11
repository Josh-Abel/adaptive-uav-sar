"""Research-only information metrics and pre/post-floor target diagnostics."""
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from ..simulation.config import SimulationConfig


@dataclass(frozen=True)
class MapInformationMetrics:
    """Information measurements on the original normalized, pre-floor maps."""
    total_variation: float
    jensen_shannon_divergence_bits: float
    reference_entropy_bits: float
    corrupted_entropy_bits: float
    entropy_change_bits: float
    reference_zero_count: int
    corrupted_zero_count: int
    lost_reference_mass: float
    regional_spearman: float | None


@dataclass(frozen=True)
class TargetProbabilityMetrics:
    """Cell and region probabilities, ratios and full-partition ranks."""
    position: tuple[int, int]
    region_id: int
    reference_probability: float
    corrupted_probability: float
    cell_probability_ratio: float | None
    reference_region_mass: float
    corrupted_region_mass: float
    region_probability_ratio: float | None
    reference_region_rank: int
    corrupted_region_rank: int


@dataclass(frozen=True)
class FloorDiagnostics:
    """Effect of a hypothetical one-time floor, not an operational state."""
    epsilon: float
    allocated_mass: float
    zero_count_before: int
    zero_count_after: int
    before: TargetProbabilityMetrics
    after: TargetProbabilityMetrics


def probability_ratio(reference: float, corrupted: float) -> float | None:
    """Return corrupted/reference; a zero reference denominator is undefined."""
    if any(not isfinite(v) or v < 0 for v in (reference, corrupted)):
        raise ValueError('Probabilities must be finite and nonnegative.')
    return None if reference == 0 else corrupted / reference


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Assign average one-based ranks to exact ties, in original input order."""
    order = np.argsort(values, kind='stable')
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman_correlation(reference: np.ndarray, corrupted: np.ndarray) -> float | None:
    """Pearson correlation of average tied ranks; constant vectors are undefined."""
    p, q = np.asarray(reference, dtype=float), np.asarray(corrupted, dtype=float)
    if (p.ndim != 1 or p.shape != q.shape or not p.size
            or not np.isfinite(p).all() or not np.isfinite(q).all()):
        raise ValueError('Expected matching nonempty finite rank vectors.')
    a, b = _average_ranks(p), _average_ranks(q)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return None
    if np.array_equal(a, b):
        return 1.0
    a -= a.mean()
    b -= b.mean()
    return float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


def _validate_maps(reference: np.ndarray, corrupted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Require normalized, matching finite nonnegative probability maps."""
    p, q = np.asarray(reference, dtype=float), np.asarray(corrupted, dtype=float)
    if p.ndim != 2 or not p.size or p.shape != q.shape:
        raise ValueError('Expected matching nonempty 2D maps.')
    for a in (p, q):
        if not np.isfinite(a).all() or np.any(a < 0) or not np.isclose(a.sum(), 1, rtol=0, atol=1e-12):
            raise ValueError('Maps must be finite, nonnegative and normalized.')
    return p, q


def jensen_shannon_divergence(reference: np.ndarray, corrupted: np.ndarray) -> float:
    """Return base-2 JSD (not its square root), with zero terms omitted."""
    p, q = _validate_maps(reference, corrupted)
    if np.array_equal(p, q):
        return 0.0
    # Use logaddexp in log space: even the smallest positive subnormal
    # probability must not turn into zero when forming the mixture.
    support = (p > 0) | (q > 0)
    pp, qq = p[support], q[support]
    with np.errstate(divide='ignore'):
        lp, lq = np.log2(pp), np.log2(qq)
    lm = np.logaddexp2(lp, lq) - 1.0
    a, b = pp > 0, qq > 0
    divergence = 0.5 * (np.sum(pp[a] * (lp[a] - lm[a]))
                        + np.sum(qq[b] * (lq[b] - lm[b])))
    # Bound tiny floating-point errors at the mathematical endpoints.
    return float(np.clip(divergence, 0.0, 1.0))


def analyze_map_information(scenario: 'PreparedScenario', config: 'SimulationConfig') -> MapInformationMetrics:
    """Measure pre-floor map differences using the canonical full partition."""
    from .regional_analysis import analyze_regions
    from ..simulation.belief_diagnostics import posterior_entropy_bits

    regions = analyze_regions(scenario, config)
    p, q = _validate_maps(scenario.ground_truth, scenario.corrupted_prior)
    valid = scenario.target_valid_mask
    hp, hq = posterior_entropy_bits(p), posterior_entropy_bits(q)
    return MapInformationMetrics(
        float(0.5 * np.abs(p - q).sum()), jensen_shannon_divergence(p, q),
        hp, hq, hq - hp,
        int(np.count_nonzero(valid & (p == 0))), int(np.count_nonzero(valid & (q == 0))),
        float(p[q == 0].sum()),
        spearman_correlation(np.array([r.reference_mass for r in regions]),
                             np.array([r.corrupted_mass for r in regions])),
    )


def _target_metrics(position: tuple[int, int], region_id: int, reference: np.ndarray,
                    corrupted: np.ndarray, reference_masses: dict[int, float],
                    corrupted_masses: dict[int, float]) -> TargetProbabilityMetrics:
    """Build target metrics using one consistent full-partition mass mapping."""
    from ..simulation.belief_diagnostics import regional_rank

    p, q = float(reference[position]), float(corrupted[position])
    P, Q = reference_masses[region_id], corrupted_masses[region_id]
    return TargetProbabilityMetrics(position, region_id, p, q, probability_ratio(p, q),
                                    P, Q, probability_ratio(P, Q),
                                    regional_rank(reference_masses, region_id),
                                    regional_rank(corrupted_masses, region_id))


def analyze_target_probabilities(scenario: 'PreparedScenario', config: 'SimulationConfig',
                                 position: tuple[int, int]) -> TargetProbabilityMetrics:
    """Measure pre-floor probabilities of any controlled-protocol eligible cell."""
    from .target_selection import describe_target
    from .regional_analysis import analyze_regions

    candidate = describe_target(scenario, config, position)
    regions = analyze_regions(scenario, config)
    return _target_metrics(position, candidate.region_id, scenario.ground_truth,
                           scenario.corrupted_prior,
                           {r.region_id: r.reference_mass for r in regions},
                           {r.region_id: r.corrupted_mass for r in regions})


def analyze_probability_floor(scenario: 'PreparedScenario', config: 'SimulationConfig',
                              position: tuple[int, int], epsilon: float) -> FloorDiagnostics:
    """Measure a hypothetical floor on a separate array for an eligible target.

    The caller chooses epsilon; strategy-specific floor scheduling belongs to
    the experiment manifest. No state is constructed or prepared map altered.
    """
    from .target_selection import describe_target
    from .regional_analysis import analyze_regions
    from ..simulation.probability_support import apply_probability_floor
    from ..simulation.region_sweep import region_probability_masses

    candidate = describe_target(scenario, config, position)
    regions = analyze_regions(scenario, config)
    p, q, valid = scenario.ground_truth, scenario.corrupted_prior, scenario.target_valid_mask
    reference = {r.region_id: r.reference_mass for r in regions}
    corrupted = {r.region_id: r.corrupted_mass for r in regions}
    adjusted = apply_probability_floor(q, epsilon=epsilon, valid_mask=valid)
    adjusted_masses = dict(zip((r.region_id for r in regions), map(float,
        region_probability_masses(adjusted, [r.region for r in regions]))))
    zero = valid & (q == 0)
    return FloorDiagnostics(
        float(epsilon), float(adjusted[zero].sum()), int(np.count_nonzero(zero)),
        int(np.count_nonzero(valid & (adjusted == 0))),
        _target_metrics(position, candidate.region_id, p, q, reference, corrupted),
        _target_metrics(position, candidate.region_id, p, adjusted, reference, adjusted_masses),
    )
