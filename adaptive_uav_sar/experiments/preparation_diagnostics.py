"""Prepare and inspect Phase 6 maps without running any search episodes."""
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import csv
import json
from typing import TYPE_CHECKING, Iterable


from .corruption_configs import PHASE6_CORRUPTIONS, phase6_simulation_config, prepare_corruption_scenarios
from .experiment_config import EPSILON_VALUES, epsilon_ids_for_label
from .regional_analysis import RegionalAnalysis, analyze_regions
from .target_selection import ScenarioSelection, select_targets
from .map_metrics import FloorDiagnostics, MapInformationMetrics, analyze_map_information, analyze_probability_floor

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class SelectedFloorDiagnostics:
    """Hypothetical floor measurements for one selection occurrence."""
    scenario_label: str
    percentile: int
    diagnostics: FloorDiagnostics


@dataclass(frozen=True, eq=False)
class PreparationReport:
    """One corruption's immutable prepared maps and pre-floor diagnostics."""
    corruption_id: str
    scenario: 'PreparedScenario'
    regions: tuple[RegionalAnalysis, ...]
    selections: tuple[ScenarioSelection, ...]
    metrics: MapInformationMetrics
    floors: tuple[SelectedFloorDiagnostics, ...] = ()


def prepare_diagnostics() -> tuple[PreparationReport, ...]:
    """Prepare the seven maps once; preserve every scenario and selection occurrence."""
    config = phase6_simulation_config()
    scenarios = prepare_corruption_scenarios()
    reports = []
    for name, scenario in scenarios.items():
        selections = select_targets(scenario, config)
        # Analyze the approved floor levels only. These are hypothetical map
        # diagnostics, not strategy assignments or physical episode records.
        floors = []
        for result in selections:
            # Keep preparation diagnostics aligned with the shared label-specific grid.
            levels = tuple(EPSILON_VALUES[level]
                           for level in epsilon_ids_for_label(result.scenario_label))
            for selection in result.selections:
                for epsilon in levels:
                    floors.append(SelectedFloorDiagnostics(result.scenario_label, selection.percentile,
                        analyze_probability_floor(scenario, config, selection.candidate.position, epsilon)))
        reports.append(PreparationReport(name, scenario, analyze_regions(scenario, config),
                       selections, analyze_map_information(scenario, config), tuple(floors)))
    return tuple(reports)


def availability_rows(reports: Iterable[PreparationReport]) -> list[dict]:
    """Return one row per map/scenario, including unavailable combinations."""
    return [dict(corruption_id=r.corruption_id, scenario_label=s.scenario_label,
                 candidate_count=s.candidate_count, selected_count=len(s.selections),
                 shortfall=s.shortfall, unavailable_reason=s.unavailable_reason)
            for r in reports for s in r.selections]


def selection_rows(reports: Iterable[PreparationReport]) -> list[dict]:
    """Flatten selection occurrences, retaining eligibility labels and ratios."""
    from .map_metrics import probability_ratio

    rows = []
    for report in reports:
        for result in report.selections:
            for selection in result.selections:
                c = selection.candidate
                r = c.regional
                rows.append(dict(corruption_id=report.corruption_id,
                    scenario_label=selection.scenario_label, percentile=selection.percentile,
                    row=c.position[0], col=c.position[1], region_id=c.region_id,
                    distance=c.distance, requested_distance=selection.requested_distance,
                    distance_deviation=selection.distance_deviation,
                    eligibility_labels=';'.join(c.eligibility_labels),
                    reference_probability=c.reference_probability,
                    corrupted_probability=c.corrupted_probability,
                    cell_probability_ratio=probability_ratio(c.reference_probability, c.corrupted_probability),
                    reference_region_mass=r.reference_mass, corrupted_region_mass=r.corrupted_mass,
                    region_probability_ratio=probability_ratio(r.reference_mass, r.corrupted_mass),
                    reference_class=r.reference_class, corrupted_class=r.corrupted_class,
                    reference_rank=r.reference_rank, corrupted_rank=r.corrupted_rank))
    return rows


_FLOOR_FIELDS = ('corruption_id scenario_label percentile row col region_id epsilon allocated_mass '
                 'zero_count_before zero_count_after cell_before cell_after region_before region_after '
                 'rank_before rank_after').split()


def floor_rows(reports: Iterable[PreparationReport]) -> list[dict]:
    """Flatten hypothetical floor measurements without creating episode IDs."""
    rows = []
    for report in reports:
        for record in report.floors:
            d = record.diagnostics
            rows.append(dict(corruption_id=report.corruption_id, scenario_label=record.scenario_label,
                percentile=record.percentile, row=d.before.position[0], col=d.before.position[1],
                region_id=d.before.region_id, epsilon=d.epsilon, allocated_mass=d.allocated_mass,
                zero_count_before=d.zero_count_before, zero_count_after=d.zero_count_after,
                cell_before=d.before.corrupted_probability, cell_after=d.after.corrupted_probability,
                region_before=d.before.corrupted_region_mass, region_after=d.after.corrupted_region_mass,
                rank_before=d.before.corrupted_region_rank, rank_after=d.after.corrupted_region_rank))
    return rows


def plot_preparation(report: PreparationReport) -> 'Figure':
    """Draw reference/corrupted classifications and six target panels.

    All eight panels share one linear probability scale for this corruption.
    Coordinates use row/column conventions; x is column and y is row.
    The caller owns the figure and is responsible for closing it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects

    p, q = report.scenario.ground_truth, report.scenario.corrupted_prior
    vmax = max(float(p.max()), float(q.max()))
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout='constrained')
    panels = [(p, 'Reference classes', 'reference_class', None),
              (q, 'Corrupted classes', 'corrupted_class', None)]
    panels.extend((q, f'{s.scenario_label}: {s.candidate_count} candidates', None, s)
                  for s in report.selections)
    letters = {'high': 'H', 'medium': 'M', 'low': 'L', 'zero': 'Z', None: '-'}
    for ax, (belief, title, class_field, result) in zip(axes.flat, panels):
        im = ax.imshow(belief, origin='upper', cmap='viridis', vmin=0, vmax=vmax,
                       interpolation='nearest')
        for r in report.regions:
            g = r.region
            ax.add_patch(Rectangle((g.c0-.5, g.r0-.5), g.c1-g.c0, g.r1-g.r0,
                                   fill=False, edgecolor='white', linewidth=.5, alpha=.45))
            if class_field:
                ax.text((g.c0+g.c1-1)/2, (g.r0+g.r1-1)/2,
                        f'{g.id}:{letters[getattr(r, class_field)]}', ha='center', va='center',
                        color='white', fontsize=8,
                        path_effects=[patheffects.withStroke(linewidth=2, foreground='black')])
        sr, sc = report.scenario.start_position
        ax.scatter(sc, sr, marker='+', color='white', s=60, linewidths=1.5)
        if result is not None:
            for selection in result.selections:
                row, col = selection.candidate.position
                ax.scatter(col, row, marker='o', facecolors='none', edgecolors='#ffb347',
                           linewidths=1.8, s=80)
                ax.annotate(f'P{selection.percentile}', (col, row), xytext=(4, 5),
                            textcoords='offset points', color='white', fontsize=8,
                            path_effects=[patheffects.withStroke(linewidth=2, foreground='black')])
            if not result.selections:
                ax.text(.5, .05, 'No eligible targets', transform=ax.transAxes, ha='center',
                        color='white', bbox=dict(facecolor='black', alpha=.8))
        ax.set(title=title, xlabel='Column', ylabel='Row')
    fig.colorbar(im, ax=axes, label='Probability mass per cell (shared within figure)', shrink=.8)
    fig.suptitle(f'{report.corruption_id} | Pre-floor diagnostics | TV={report.metrics.total_variation:.4f}\n'
                 'H high, M medium, L low, Z zero, - inaccessible | + UAV start | circles selected targets',
                 fontsize=13)
    return fig


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write a stable header even when no rows exist; never overwrite a file."""
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


_SELECTION_FIELDS = ('corruption_id scenario_label percentile row col region_id distance requested_distance '
                     'distance_deviation eligibility_labels reference_probability corrupted_probability '
                     'cell_probability_ratio reference_region_mass corrupted_region_mass '
                     'region_probability_ratio reference_class corrupted_class reference_rank corrupted_rank').split()


def export_diagnostics(reports: tuple[PreparationReport, ...], output_dir: Path,
                       *, plots: bool = True) -> None:
    """Export preparation-only tables, actual metadata and optional PNGs.

    Require a new directory to avoid silently overwriting previous diagnostics.
    A failed export may leave partial files; choose a fresh directory on retry.
    This is not an episode manifest and contains no strategy/seed expansion.
    """
    if not reports:
        raise ValueError('At least one preparation report is required.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    maps = [dict(corruption_id=r.corruption_id, **asdict(r.metrics)) for r in reports]
    regions = [dict(corruption_id=report.corruption_id, region_id=r.region_id,
                    r0=r.region.r0, r1=r.region.r1, c0=r.region.c0, c1=r.region.c1,
                    accessible=r.accessible, reference_mass=r.reference_mass,
                    corrupted_mass=r.corrupted_mass, reference_class=r.reference_class,
                    corrupted_class=r.corrupted_class, reference_rank=r.reference_rank,
                    corrupted_rank=r.corrupted_rank)
               for report in reports for r in report.regions]
    availability = availability_rows(reports)
    _write_csv(output_dir / 'map_metrics.csv', maps, list(maps[0]))
    _write_csv(output_dir / 'regional_analysis.csv', regions,
               'corruption_id region_id r0 r1 c0 c1 accessible reference_mass corrupted_mass reference_class corrupted_class reference_rank corrupted_rank'.split())
    _write_csv(output_dir / 'candidate_counts.csv', availability,
               'corruption_id scenario_label candidate_count selected_count shortfall unavailable_reason'.split())
    _write_csv(output_dir / 'selected_targets.csv', selection_rows(reports), _SELECTION_FIELDS)
    _write_csv(output_dir / 'floor_diagnostics.csv', floor_rows(reports), _FLOOR_FIELDS)
    requested = {c.corruption_id: asdict(c) for c in PHASE6_CORRUPTIONS}
    with (output_dir / 'corruption_metadata.json').open('x', encoding='utf-8') as stream:
        json.dump({r.corruption_id: {'requested': requested.get(r.corruption_id),
                                    'actual': r.scenario.metadata} for r in reports},
                  stream, indent=2, allow_nan=False)
    if plots:
        import matplotlib.pyplot as plt
        for report in reports:
            fig = plot_preparation(report)
            try:
                fig.savefig(output_dir / f'{report.corruption_id}_preparation.png', dpi=150)
            finally:
                plt.close(fig)


def main() -> None:
    """Run the preparation-only diagnostic command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    reports = prepare_diagnostics()
    export_diagnostics(reports, args.output_dir, plots=not args.no_plots)
    rows = availability_rows(reports)
    print(f'{len(reports)} maps | {len(rows)} scenario combinations | '
          f'{sum(r["selected_count"] for r in rows)} selection occurrences')
    print(f'Saved preparation diagnostics to {args.output_dir}')


if __name__ == '__main__':
    main()
