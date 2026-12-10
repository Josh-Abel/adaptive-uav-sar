"""Prepare reusable, target-independent SAR scenario inputs."""
from copy import deepcopy
from dataclasses import dataclass, field
import numpy as np

from .heatmap_corruption.spatial_displacement import spatial_displacement
from .heatmap_corruption.incorrect_confidence import incorrect_confidence
from .heatmap_corruption.incorrect_relative_weighting import incorrect_relative_weighting
from .simulation.config import SimulationConfig
from .simulation.probability_support import normalize_prior
from .simulation.pathfinding import reachable_cells


def _readonly(array: np.ndarray) -> np.ndarray:
    """Copy into immutable bytes, preventing writes even via setflags."""
    # Preserve contiguous input order so layout-dependent floating-point
    # reductions retain the same order as the original runner.
    order = 'F' if array.flags.f_contiguous and not array.flags.c_contiguous else 'C'
    return np.frombuffer(array.tobytes(order=order), dtype=array.dtype).reshape(
        array.shape, order=order)


@dataclass(frozen=True, eq=False)
class PreparedScenario:
    """Target-independent inputs. Construct using prepare_scenario()."""
    ground_truth: np.ndarray
    corrupted_prior: np.ndarray
    uniform_prior: np.ndarray
    target_valid_mask: np.ndarray
    uav_traversable_mask: np.ndarray
    reachable_mask: np.ndarray
    start_position: tuple[int, int]
    invalid_cells_as_obstacles: bool
    _metadata: dict = field(repr=False)

    def __post_init__(self) -> None:
        """Own immutable arrays and a private copy of nested diagnostics."""
        for name in ('ground_truth', 'corrupted_prior', 'uniform_prior',
                     'target_valid_mask', 'uav_traversable_mask', 'reachable_mask'):
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        object.__setattr__(self, '_metadata', deepcopy(self._metadata))

    @property
    def metadata(self) -> dict:
        """Return an independent copy; callers cannot mutate shared diagnostics."""
        return deepcopy(self._metadata)

    def validate_config(self, config: SimulationConfig) -> None:
        """Reject changes to environment assumptions; allow episode settings."""
        config.validate_for_map(self.ground_truth.shape)
        if config.resolve_start_position(self.ground_truth.shape) != self.start_position:
            raise ValueError('Prepared scenario requires the same resolved starting position.')
        if config.invalid_cells_as_obstacles != self.invalid_cells_as_obstacles:
            raise ValueError('Prepared scenario requires the same obstacle policy.')


def prepare_scenario(ground_truth: np.ndarray, config: SimulationConfig, *,
                     corruption='spatial_displacement', alpha=.5, mode=None,
                     corruption_seed=43, weighting_m=4, weighting_k=2,
                     confidence_include_zero_cells=False,
                     target_valid_mask: np.ndarray | None = None,
                     uav_traversable_mask: np.ndarray | None = None) -> PreparedScenario:
    """Prepare maps, masks and diagnostics without sampling a target or running a mission."""
    if type(corruption_seed) is not int or corruption_seed < 0:
        raise ValueError('Corruption seed must be a nonnegative integer.')
    # Mask truth by physical target validity only, never by flight access.
    truth = normalize_prior(ground_truth, target_valid_mask)
    config.validate_for_map(truth.shape)
    valid = (np.ones(truth.shape, dtype=bool) if target_valid_mask is None
             else np.asarray(target_valid_mask).copy())
    traversable = (np.ones(truth.shape, dtype=bool) if uav_traversable_mask is None
                   else np.asarray(uav_traversable_mask).copy())
    if traversable.shape != truth.shape or traversable.dtype != np.bool_:
        raise ValueError('uav_traversable_mask must be a Boolean array matching the truth shape.')
    if config.invalid_cells_as_obstacles:
        traversable &= valid
    start = config.resolve_start_position(truth.shape)
    if not traversable[start]:
        raise ValueError('UAV starting cell is blocked.')
    # Reachability is analysis-only here; Simulator computes its own routing data.
    reachable = (traversable if np.all(traversable)
                 else reachable_cells(start, traversable))

    # Each corruption function already returns its achieved severity and other
    # diagnostics. Keep these rather than reimplementing its mathematics.
    if corruption == 'spatial_displacement':
        corrupted, info = spatial_displacement(truth, alpha, mode or 'wrap',
                                               corruption_seed, renormalize=True)
    elif corruption == 'incorrect_confidence':
        if mode is not None:
            raise ValueError('Confidence corruption has no selectable mode.')
        mask = valid if confidence_include_zero_cells else None
        corrupted, info = incorrect_confidence(truth, alpha, valid_mask=mask)
    elif corruption == 'incorrect_relative_weighting':
        corrupted, info = incorrect_relative_weighting(
            truth, alpha, m=weighting_m, k=weighting_k,
            mode=mode or 'max_tv', seed=corruption_seed)
    else:
        raise ValueError(f'Unknown corruption family: {corruption}')
    # Even crop outputs must have unit mass before entering SimulationState.
    # Do not floor here: SimulationState applies the configured epsilon once.
    pre_mask = normalize_prior(corrupted)
    pre_mask_tv = float(.5 * np.abs(truth - pre_mask).sum())
    masked_mass = float(pre_mask[~valid].sum())
    if not np.any(pre_mask[valid] > 0):
        raise ValueError('Corruption leaves no positive probability mass on target-valid cells.')
    corrupted = normalize_prior(pre_mask, valid)
    metadata = dict(corruption=corruption, corruption_info=info, alpha=float(alpha),
                    corruption_seed=corruption_seed, map_shape=truth.shape,
                    target_valid_cell_count=int(np.count_nonzero(valid)),
                    target_invalid_cell_count=int(np.count_nonzero(~valid)),
                    uav_traversable_cell_count=int(np.count_nonzero(traversable)),
                    uav_blocked_cell_count=int(np.count_nonzero(~traversable)),
                    reachable_cell_count=int(np.count_nonzero(reachable)),
                    ground_truth_unreachable_mass=float(truth[~reachable].sum()),
                    corrupted_prior_unreachable_mass=float(corrupted[~reachable].sum()),
                    corruption_masked_mass=masked_mass,
                    pre_mask_tv=pre_mask_tv,
                    pre_floor_zero_support_count=int(np.count_nonzero(valid & (corrupted == 0))),
                    whole_map_tv=float(.5 * np.abs(truth - corrupted).sum()))
    uniform = valid.astype(float) / np.count_nonzero(valid)
    return PreparedScenario(truth, corrupted, uniform, valid, traversable,
                            reachable, start, config.invalid_cells_as_obstacles,
                            metadata)
