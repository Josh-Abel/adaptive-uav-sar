"""One-time probability support preprocessing for SAR belief maps.

All maps are 2D float64 arrays. True mask entries denote valid cells.
The ground-truth distribution is not modified by these functions.
"""
import numpy as np


def _validate_parameter(value, name, include_one=True):
    """Validate a scalar probability parameter."""
    value = float(value)
    if not np.isfinite(value) or value < 0 or value > 1 or (not include_one and value == 1):
        interval = '[0, 1]' if include_one else '[0, 1)'
        raise ValueError(f'{name} must be in {interval}')
    return value


def _prepare(prior, valid_mask=None):
    # Copy the input so preprocessing never changes the caller's original map.
    belief = np.array(prior, dtype=np.float64, copy=True)
    if belief.ndim != 2 or not belief.size or not np.all(np.isfinite(belief)) or np.any(belief < 0):
        raise ValueError('prior must be a nonempty finite nonnegative 2D array')

    # If no mask is supplied, every cell is considered valid (even zero cells).
    mask = np.ones(belief.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask)
    if mask.shape != belief.shape or mask.dtype != np.dtype(bool):
        raise ValueError('valid_mask must be a boolean array matching the prior shape')

    # Discard mass outside the valid search area before normalizing.
    belief[~mask] = 0.0
    mass = float(belief.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('prior must have positive finite mass on valid cells')
    # Avoid changing an already normalized map merely due to rounding noise.
    if abs(mass - 1.0) > 4 * np.finfo(np.float64).eps:
        belief /= mass
    return belief, mask


def normalize_prior(prior, valid_mask=None):
    """Return a masked, normalized copy of a prior."""
    belief, _ = _prepare(prior, valid_mask)
    return belief


def _cutoff(belief, mask, tau):
    # Identify all removed and surviving cells BEFORE changing any weights.
    # Cells exactly at tau survive; existing zero cells do not receive mass.
    removed = mask & (belief > 0) & (belief < tau)
    if not np.any(removed):
        return belief
    surviving = mask & (belief > 0) & (belief >= tau)
    count = int(np.count_nonzero(surviving))
    if count == 0:
        raise ValueError('cutoff would remove all positive probability cells')

    # Redistribute the removed mass uniformly, not proportionally.
    # If m is removed and H cells survive, each survivor gains m / H.
    mass = float(belief[removed].sum())
    belief[removed] = 0.0
    belief[surviving] += mass / count
    return belief


def apply_probability_cutoff(prior, tau=0.0, valid_mask=None):
    """Zero positive probabilities below tau and redistribute their mass evenly."""
    tau = _validate_parameter(tau, 'tau')
    belief, mask = _prepare(prior, valid_mask)
    return _cutoff(belief, mask, tau)


def _floor(belief, mask, epsilon):
    # Only valid cells with exactly zero probability receive new support.
    # Invalid cells remain zero, and tiny positive probabilities stay positive.
    zero = mask & (belief == 0)
    count = int(np.count_nonzero(zero))
    if epsilon == 0 or count == 0:
        return belief
    positive = mask & (belief > 0)

    # Existing positive cells collectively retain 1 - epsilon of the mass.
    # Their relative probabilities are preserved by proportional scaling.
    belief[positive] *= 1.0 - epsilon
    # Divide the TOTAL allocated mass equally among valid zero cells.
    belief[zero] = epsilon / count
    return belief


def apply_probability_floor(prior, epsilon=0.0, valid_mask=None):
    """Allocate total mass epsilon uniformly to valid zero-probability cells."""
    epsilon = _validate_parameter(epsilon, 'epsilon', include_one=False)
    belief, mask = _prepare(prior, valid_mask)
    return _floor(belief, mask, epsilon)


def preprocess_prior(prior, valid_mask=None, *, tau=0.0, epsilon=0.0,
                     order=('cutoff', 'floor')):
    """Prepare a prior once before initializing BeliefMap.

    Default order: normalize/mask, cutoff, then floor. Reverse order is
    available for controlled experiments. Both operations default to off.
    """
    tau = _validate_parameter(tau, 'tau')
    epsilon = _validate_parameter(epsilon, 'epsilon', include_one=False)
    order = tuple(order)
    if order not in (('cutoff', 'floor'), ('floor', 'cutoff')):
        raise ValueError('order must contain cutoff and floor exactly once')

    # Normalize only once, then run the selected operations on our private copy.
    belief, mask = _prepare(prior, valid_mask)
    for operation in order:
        if operation == 'cutoff':
            _cutoff(belief, mask, tau)
        else:
            _floor(belief, mask, epsilon)
    return belief


def main():
    # Reproduce the numerical examples in the Phase 3 specification.
    prior = np.array([[0.01, 0.09], [0.30, 0.60]])
    cutoff = apply_probability_cutoff(prior, tau=0.10)
    final = preprocess_prior(prior, tau=0.10, epsilon=0.01)
    print('Initial prior:\n', prior)
    print('After cutoff:\n', cutoff)
    print('After cutoff and floor:\n', final)
    print('Final probability mass:', final.sum())


if __name__ == '__main__':
    main()
