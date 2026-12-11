"""Export compact histories from completed matched trials without replaying them."""
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator
import csv

from .simulation.belief_diagnostics import BeliefCheckpoint
from .simulation.region_history import RegionVisit

if TYPE_CHECKING:
    from .run_simulation import TrialResult

# Derive stable schemas from the existing dataclass declarations, even for
# empty histories. No duplicate copies of their field definitions are needed.
IDENTIFIER_FIELDS = ('strategy_name', 'belief_is_operational')
BELIEF_FIELDS = IDENTIFIER_FIELDS + tuple(f.name for f in fields(BeliefCheckpoint))
REGION_FIELDS = IDENTIFIER_FIELDS + tuple(f.name for f in fields(RegionVisit))


def belief_diagnostic_rows(trial: 'TrialResult') -> Iterator[dict]:
    """Yield one row per recorded checkpoint, preserving episode order."""
    for result in trial.results:
        operational = trial.metadata['strategy_metadata'][result.strategy_name]['belief_is_operational']
        for checkpoint in result.belief_checkpoints:
            yield dict(strategy_name=result.strategy_name,
                       belief_is_operational=operational, **asdict(checkpoint))


def region_history_rows(trial: 'TrialResult') -> Iterator[dict]:
    """Yield one row per accepted region visit, including interruptions."""
    for result in trial.results:
        operational = trial.metadata['strategy_metadata'][result.strategy_name]['belief_is_operational']
        for visit in result.region_history:
            yield dict(strategy_name=result.strategy_name,
                       belief_is_operational=operational, **asdict(visit))


def write_history_csv(path: Path, fieldnames: tuple[str, ...], rows: Iterable[dict]) -> None:
    """Stream records to a new CSV; None becomes empty, while zero stays zero."""
    with Path(path).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_trial_histories(trial: 'TrialResult', output_dir: Path) -> None:
    """Write both compact histories into an existing trial directory."""
    output_dir = Path(output_dir)
    write_history_csv(output_dir / 'belief_diagnostics.csv', BELIEF_FIELDS,
                      belief_diagnostic_rows(trial))
    write_history_csv(output_dir / 'region_history.csv', REGION_FIELDS,
                      region_history_rows(trial))
