"""Configuration parameters for the closed-loop SAR simulator."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class SimulationConfig:
    """Settings shared by the components of a single simulation."""

    # Search environment and movement
    search_budget: float = 20_000.0  # Maximum distance in cell units.
    start_position: tuple[int, int] | None = None  # (row, col); None means map center.
    regions_per_axis: int = 10  # Divide the map into m x m regions.
    sweep_pattern: Literal["lawnmower"] = "lawnmower"

    # Sensor behavior (one observation per visited sweep cell).
    detect_during_transit: bool = True
    update_belief_during_transit: bool = True  # Applies only to updating strategies.

    # Environment constraints
    invalid_cells_as_obstacles: bool = False

    # Belief map initialization
    # Total mass assigned to initially zero-probability valid cells, not per cell.
    probability_floor: float = 0.0  # Zero disables probability support correction.

    # Reproducibility
    random_seed: int = 42

    # Belief history: either trigger can be enabled independently.
    belief_snapshot_interval: int | None = None  # Every k sensor observations.
    snapshot_after_sweep: bool = True  # Save after each completed region sweep.

    # Compact research diagnostics are independent of full-map snapshots.
    log_belief_checkpoints: bool = True
    log_belief_entropy: bool = False

    def __post_init__(self) -> None:
        """Validate settings automatically when the configuration is created."""
        if not isfinite(self.search_budget) or self.search_budget <= 0:
            raise ValueError("search_budget must be finite and positive.")

        if type(self.regions_per_axis) is not int or self.regions_per_axis < 1:
            raise ValueError("regions_per_axis must be a positive integer.")

        if self.start_position is not None:
            if (
                not isinstance(self.start_position, tuple)
                or len(self.start_position) != 2
                or any(type(coord) is not int or coord < 0 for coord in self.start_position)
            ):
                raise ValueError("start_position must be a tuple of two nonnegative integers.")

        if self.sweep_pattern != "lawnmower":
            raise ValueError("Only the lawnmower sweep pattern is currently supported.")

        # Transit updates require actual transit observations.
        if self.update_belief_during_transit and not self.detect_during_transit:
            raise ValueError("Transit belief updates require transit detection.")

        if not 0.0 <= self.probability_floor < 1.0:
            raise ValueError("probability_floor must be in [0, 1).")

        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("random_seed must be a nonnegative integer.")

        if self.belief_snapshot_interval is not None and (
            type(self.belief_snapshot_interval) is not int or self.belief_snapshot_interval < 1
        ):
            raise ValueError("belief_snapshot_interval must be a positive integer or None.")
        if type(self.snapshot_after_sweep) is not bool:
            raise ValueError("snapshot_after_sweep must be a Boolean.")

        for name in ("log_belief_checkpoints", "log_belief_entropy"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a Boolean.")

    def validate_for_map(self, map_shape: tuple[int, int]) -> None:
        """Validate settings that depend on the heatmap dimensions."""
        rows, cols = map_shape
        if rows <= 0 or cols <= 0:
            raise ValueError("Map dimensions must be positive.")

        # Each region must contain at least one cell along each axis.
        if self.regions_per_axis > min(rows, cols):
            raise ValueError("regions_per_axis exceeds the smaller map dimension.")

        if self.start_position is not None:
            row, col = self.start_position
            if not (0 <= row < rows and 0 <= col < cols):
                raise ValueError("start_position is outside the map.")

    def resolve_start_position(self, map_shape: tuple[int, int]) -> tuple[int, int]:
        """Return the configured starting cell or the center cell of the map."""
        self.validate_for_map(map_shape)
        if self.start_position is not None:
            return self.start_position

        rows, cols = map_shape
        return rows // 2, cols // 2
