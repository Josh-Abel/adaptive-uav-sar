"""Single-cell SAR sensor and sequential Bayesian belief updates.

Coordinates are (row, column). Supply a preprocessed prior and optional
valid mask / region labels. Probability support preprocessing is separate.
Run this file directly for a small demonstration.
"""
from dataclasses import dataclass
import argparse
import numpy as np


class ImpossibleObservationError(ValueError):
    """A negative observation has zero likelihood under the current belief."""


# Validate the detection probability before using it in a likelihood.
def _pd(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('P_D must be in [0, 1]')
    return value


# Validate NumPy coordinates (row, column) and prevent negative indexing.
def _cell(cell, shape):
    if len(cell) != 2 or any(not isinstance(i, (int, np.integer)) for i in cell):
        raise ValueError('cell must be (row, column) with integer coordinates')
    r, c = map(int, cell)
    if not (0 <= r < shape[0] and 0 <= c < shape[1]):
        raise ValueError('cell is outside the grid')
    return r, c


@dataclass(frozen=True)
class DetectionModel:
    """No false positives; independent Bernoulli trials at the target cell."""
    P_D: float = 0.8  # illustrative default, not a finalized experiment setting

    # The dataclass is frozen, so use object.__setattr__ to store the validated value.
    def __post_init__(self):
        object.__setattr__(self, 'P_D', _pd(self.P_D))

    def detect(self, observed_cell, target_cell, rng):
        """Sample a detection; caller supplies a seeded numpy Generator."""
        # Detection is possible only at the true target cell. A uniform random
        # draw below P_D represents a successful detection.
        return bool(tuple(observed_cell) == tuple(target_cell) and rng.random() < self.P_D)

    def negative_likelihood(self, observed_cell, candidate_cell):
        # If the target is elsewhere, a failed detection is certain (likelihood 1).
        return 1.0 - self.P_D if tuple(observed_cell) == tuple(candidate_cell) else 1.0


def _prepare(prior, valid_mask):
    # Copy the prior so the caller's original array cannot be modified.
    w = np.array(prior, dtype=np.float64, copy=True)
    if w.ndim != 2 or not w.size or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('prior must be a nonempty finite nonnegative 2D array')
    # Valid cells may have zero probability; invalid cells must have zero weight.
    mask = np.ones(w.shape, dtype=bool) if valid_mask is None else np.array(valid_mask, dtype=bool, copy=True)
    if mask.shape != w.shape or np.any(w[~mask] != 0):
        raise ValueError('mask must match prior; invalid cells must have zero weight')
    mass = float(w.sum())
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('prior must have positive finite mass')
    # Start with normalized weights, so S_0 = 1 (up to rounding).
    w /= mass
    return w, mask


def explicit_update(belief, cell, P_D, valid_mask=None):
    """Full-map NumPy reference implementation, O(number of cells)."""
    b, mask = _prepare(belief, valid_mask)
    cell = _cell(cell, b.shape)
    if not mask[cell]:
        raise ValueError('cannot observe an invalid cell')
    # Multiply the observed cell by its negative-observation likelihood.
    # All other cells have likelihood 1 and remain unchanged before normalization.
    b[cell] *= 1 - _pd(P_D)
    # Standard Bayes denominator: sum all likelihood-weighted probabilities.
    z = b.sum()
    if z <= 0:
        raise ImpossibleObservationError('negative observation has zero model likelihood')
    # Normalize every cell to obtain the posterior. This is the slow reference.
    return b / z


class BeliefMap:
    """Lazy posterior with O(1) ordinary updates and optional region caches.

    region_ids: integer grid, nonnegative labels on valid cells; labels may
    be noncontiguous. Invalid cell labels are ignored. Public probabilities
    and maps are normalized; internal weights may be rescaled for stability.
    """
    def __init__(self, prior, valid_mask=None, region_ids=None, *, reconcile_every=4096, rescale_threshold=1e-100):
        # Internal weights represent the posterior implicitly: b(x) = w(x) / S.
        self._weights, self._mask = _prepare(prior, valid_mask)
        if not isinstance(reconcile_every, (int, np.integer)) or reconcile_every < 0:
            raise ValueError('reconcile_every must be a nonnegative integer')
        if not 0 < rescale_threshold < 1:
            raise ValueError('rescale_threshold must be in (0, 1)')
        self.reconcile_every = reconcile_every
        self.rescale_threshold = rescale_threshold
        self.observations = 0
        # Region caching is optional. Without region IDs, only the global sum is cached.
        self._labels = None
        self._region_index = None
        self._region_mass = None
        if region_ids is not None:
            ids = np.asarray(region_ids)
            if ids.shape != self._weights.shape or not np.issubdtype(ids.dtype, np.integer) or np.any(ids[self._mask] < 0):
                raise ValueError('region_ids must be an integer grid with nonnegative valid labels')
            # Convert arbitrary region labels (e.g. 10, 20) into dense indices
            # (0, 1, ...) so each region has an entry in a small NumPy array.
            self._labels, inverse = np.unique(ids[self._mask], return_inverse=True)
            # Invalid cells get index -1 and are excluded from all region sums.
            self._region_index = np.full(ids.shape, -1, dtype=np.intp)
            self._region_index[self._mask] = inverse
        # Compute the initial global and regional sums once.
        self.reconcile()

    @property
    def total_mass(self):
        # S = sum of the stored, unnormalized weights.
        return self._total_mass

    @property
    def weights(self):
        # Return a copy so external edits cannot invalidate the cached sums.
        return self._weights.copy()

    def reconcile(self):
        """Recompute caches from stored weights, O(number of cells)."""
        # A full-map pass corrects accumulated floating-point error in the caches.
        self._total_mass = float(self._weights.sum())
        if self._region_index is not None:
            # bincount adds each valid cell weight to its corresponding region.
            self._region_mass = np.bincount(self._region_index[self._mask], weights=self._weights[self._mask], minlength=len(self._labels))

    def _checked_cell(self, cell):
        cell = _cell(cell, self._weights.shape)
        if not self._mask[cell]:
            raise ValueError('cannot observe an invalid cell')
        return cell

    def probability(self, cell):
        # Normalize only the requested cell (constant time).
        return float(self._weights[_cell(cell, self._weights.shape)] / self._total_mass)

    def normalized_map(self):
        # Materialize the full posterior only when needed (e.g. visualization).
        return self._weights / self._total_mass

    def region_probabilities(self):
        if self._region_mass is None:
            raise ValueError('no region partition supplied')
        # P(R) = W(R) / S. The same denominator applies to every region,
        # so normalizing does not change their ranking.
        return dict(zip(map(int, self._labels), self._region_mass / self._total_mass))

    def update_failure(self, cell, P_D):
        """Apply one negative observation; return its conditional likelihood Z.

        An impossible observation raises without changing the posterior.
        Ordinary updates touch only one cell, one region and the global sum.
        """
        cell = self._checked_cell(cell)
        pd = _pd(P_D)
        # 1. Read the current weight of the single observed cell.
        old = float(self._weights[cell])
        # 2. Apply the negative detection likelihood: w_new = w_old * (1 - P_D).
        new = old * (1 - pd)
        # 3. Compute lost weight. Algebraically:
        #    w_old - w_new = w_old - w_old * (1 - P_D) = w_old * P_D.
        removed = old - new
        # 4. Since no other weight changes, S_new = S_old - lost weight.
        #    This avoids summing the entire grid after every observation.
        previous = self._total_mass
        candidate = previous - removed
        # Cancellation can hide tiny surviving weights. Recompute from the
        # actual array when subtraction is poorly conditioned.
        # 5. Subtract the same lost weight from the observed cell's region.
        region = None if self._region_index is None else self._region_index[cell]
        region_candidate = None if region is None else self._region_mass[region] - removed
        # If nearly all cached mass disappears, subtraction may round a tiny
        # positive remainder to zero. Check both global and regional caches.
        fragile = candidate <= previous * 1e-8 or (region is not None and removed > 0 and region_candidate <= self._region_mass[region] * 1e-8)
        if fragile:
            # Rare fallback: compute the sum directly instead of trusting subtraction.
            self._weights[cell] = new
            actual = float(self._weights.sum())
            if actual <= 0:
                # The observation is impossible under the model. Restore the old
                # weight before raising so the posterior and caches stay intact.
                self._weights[cell] = old
                raise ImpossibleObservationError('negative observation has zero model likelihood')
            self.reconcile()
        else:
            # Normal O(1) path: update just the cell and its cached sums.
            self._weights[cell] = new
            self._total_mass = candidate
            if region is not None:
                self._region_mass[region] = region_candidate
        # 6. Occasionally rebuild caches to limit cumulative rounding errors.
        self.observations += 1
        if self.reconcile_every and self.observations % self.reconcile_every == 0:
            self.reconcile()
        # 7. Recover the ordinary Bayesian denominator Z = S_new / S_old.
        #    Calculate it before rescaling, while both sums share the same scale.
        z = self._total_mass / previous
        # 8. If weights become tiny, divide by S to reduce underflow risk.
        #    This changes the scale of all weights, but not their probabilities.
        if self._total_mass < self.rescale_threshold:
            self._weights /= self._total_mass
            self.reconcile()
        return float(z)


def main():
    # Standalone demonstration; not the full UAV search simulation.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pd', type=float, default=0.8)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.attempts < 0:
        parser.error('--attempts must be nonnegative')
    sensor = DetectionModel(args.pd)
    prior = np.array([[.1, .2, .1], [.15, .3, .15]])
    # Two regions: one for each row of the toy map.
    regions = np.array([[0, 0, 0], [1, 1, 1]])
    belief = BeliefMap(prior, region_ids=regions)
    rng = np.random.default_rng(args.seed)
    target, cell = (0, 0), (1, 1)  # fixed distinct cells for the failure demo
    print('Initial belief:\n', belief.normalized_map())
    # The target and observed cell differ, so every observation fails.
    # This makes the Bayesian update demonstration deterministic.
    for t in range(args.attempts):
        if sensor.detect(cell, target, rng):
            print('Target detected; search terminated')
            break
        z = belief.update_failure(cell, sensor.P_D)
        print(f'\nFailure {t+1}: Z={z:.8g}, S={belief.total_mass:.8g}')
        print('Weights:\n', belief.weights)
        print('Posterior:\n', belief.normalized_map())
        print('Regional probabilities:', belief.region_probabilities())


# Run the demo only when executed directly, not when imported by other modules.
if __name__ == '__main__':
    main()
