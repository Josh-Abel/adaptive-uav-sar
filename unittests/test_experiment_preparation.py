"""Test preparation reports, visual diagnostics and the full synthetic protocol."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from adaptive_uav_sar.experiments.preparation_diagnostics import (
    PreparationReport, SelectedFloorDiagnostics, availability_rows, selection_rows,
    floor_rows, export_diagnostics, plot_preparation, prepare_diagnostics,
)
from adaptive_uav_sar.experiments.map_metrics import (
    MapInformationMetrics, TargetProbabilityMetrics, FloorDiagnostics,
)
from adaptive_uav_sar.experiments.regional_analysis import RegionalAnalysis
from adaptive_uav_sar.experiments.target_selection import (
    SCENARIO_LABELS, ScenarioSelection, TargetCandidate, TargetSelection,
)


def fixture_report() -> PreparationReport:
    """Small explicit report for testing export and plot code, not map generation."""
    geometry = SimpleNamespace(id=0, r0=0, r1=2, c0=0, c1=2)
    region = RegionalAnalysis(geometry, True, 1., 1., 'high', 'high', 1, 1)
    candidate = TargetCandidate((0, 1), 1., .5, 0., region, ('T3b',))
    selection = TargetSelection(candidate, 'T3b', 50, 1.)
    selections = tuple(ScenarioSelection(label, 1 if label == 'T3b' else 0,
                       (selection,) if label == 'T3b' else ()) for label in SCENARIO_LABELS)
    scenario = SimpleNamespace(ground_truth=np.array([[.5, .5], [0., 0.]]),
        corrupted_prior=np.array([[1., 0.], [0., 0.]]), start_position=(0, 0),
        metadata={'corruption': 'fixture'})
    before = TargetProbabilityMetrics((0, 1), 0, .5, 0., 0., 1., 1., 1., 1, 1)
    after = TargetProbabilityMetrics((0, 1), 0, .5, .01, .02, 1., 1., 1., 1, 1)
    floor = SelectedFloorDiagnostics('T3b', 50, FloorDiagnostics(.03, .03, 3, 0, before, after))
    return PreparationReport('C0', scenario, (region,), selections,
                             MapInformationMetrics(.5, .311278, 1., 0., -1., 2, 3, .5, None), (floor,))


class TestDiagnosticOutputs(unittest.TestCase):
    def test_availability(self) -> None:
        # Keep empty combinations and record the shortfall for a singleton.
        rows = availability_rows((fixture_report(),))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[3]['shortfall'], 2)
        self.assertEqual(rows[0]['shortfall'], 3)
        self.assertIsNotNone(rows[0]['unavailable_reason'])

    def test_selection_rows(self) -> None:
        # Export zeros, labels, coordinates and ratios without reinterpretation.
        row, = selection_rows((fixture_report(),))
        self.assertEqual((row['row'], row['col']), (0, 1))
        self.assertEqual(row['eligibility_labels'], 'T3b')
        self.assertEqual(row['cell_probability_ratio'], 0.)
        self.assertEqual(row['distance_deviation'], 0.)

    def test_floor_rows(self) -> None:
        # Floor records preserve the initial zero and restored probability.
        row, = floor_rows((fixture_report(),))
        self.assertEqual(row['cell_before'], 0.)
        self.assertEqual(row['cell_after'], .01)
        self.assertEqual(row['zero_count_after'], 0)

    def test_export_tables(self) -> None:
        # The tables are readable and missing values remain distinct from zeros.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'diagnostics'
            export_diagnostics((fixture_report(),), path, plots=False)
            self.assertEqual(len(list(path.iterdir())), 6)
            with (path / 'map_metrics.csv').open() as stream:
                row, = list(csv.DictReader(stream))
            self.assertEqual(row['regional_spearman'], '')
            with (path / 'selected_targets.csv').open() as stream:
                row, = list(csv.DictReader(stream))
            self.assertEqual(float(row['corrupted_probability']), 0.)
            self.assertEqual(json.loads((path / 'corruption_metadata.json').read_text())['C0']['actual']['corruption'], 'fixture')

    def test_no_overwrite(self) -> None:
        # Reject an existing directory even if it is empty.
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                export_diagnostics((fixture_report(),), Path(tmp), plots=False)

    def test_plot(self) -> None:
        # All eight panels use a common scale and the true row/column ordering.
        import matplotlib.pyplot as plt
        report = fixture_report()
        fig = plot_preparation(report)
        try:
            self.assertEqual(len(fig.axes), 9)
            self.assertTrue(all(ax.images[0].get_clim() == (0., 1.) for ax in fig.axes[:8]))
            target_panel = fig.axes[5]
            np.testing.assert_array_equal(target_panel.collections[-1].get_offsets(), [[1, 0]])
            self.assertTrue(any('No eligible' in t.get_text() for t in fig.axes[2].texts))
            fig.canvas.draw()
        finally:
            plt.close(fig)

    def test_plot_export(self) -> None:
        # Saving a PNG closes its figure and preserves the input arrays.
        import matplotlib.pyplot as plt
        report = fixture_report()
        before = report.scenario.corrupted_prior.copy()
        figures = plt.get_fignums()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'diagnostics'
            export_diagnostics((report,), path)
            self.assertGreater((path / 'C0_preparation.png').stat().st_size, 0)
        self.assertEqual(plt.get_fignums(), figures)
        np.testing.assert_array_equal(before, report.scenario.corrupted_prior)


class TestPreparationIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reports = prepare_diagnostics()

    def test_protocol_shape(self) -> None:
        # All seven maps, 175 regions and 42 scenario combinations are present.
        self.assertEqual([r.corruption_id for r in self.reports], [f'C{i}' for i in range(7)])
        self.assertEqual(sum(len(r.regions) for r in self.reports), 175)
        self.assertEqual(len(availability_rows(self.reports)), 42)
        self.assertTrue(all(tuple(s.scenario_label for s in r.selections) == SCENARIO_LABELS for r in self.reports))

    def test_selection_counts(self) -> None:
        # Check the observed deterministic candidate counts from the local 6.8.3 run.
        expected = ((1550,0,0,0,85,0),(800,246,0,220,0,0),(390,449,371,340,0,8),
                    (1550,0,0,0,85,0),(1179,750,0,0,46,0),(1550,400,0,0,85,0),(1150,0,400,0,46,0))
        self.assertEqual(tuple(tuple(s.candidate_count for s in r.selections) for r in self.reports), expected)
        self.assertEqual(len(selection_rows(self.reports)), 63)

    def test_map_metrics(self) -> None:
        # Compare against six-decimal user-reported metrics with rounding tolerance.
        for r, tv, lost in zip(self.reports, (0,.330803,.719391,.184927,.668222,.140724,.281448),
                               (0,.028870,.339608,0,0,0,.281448)):
            self.assertAlmostEqual(r.metrics.total_variation, tv, places=6)
            self.assertAlmostEqual(r.metrics.lost_reference_mass, lost, places=6)
            self.assertAlmostEqual(sum(x.reference_mass for x in r.regions), 1.)
            self.assertAlmostEqual(sum(x.corrupted_mass for x in r.regions), 1.)

    def test_target_consistency(self) -> None:
        # Verify each selected position, label, probability and region against its map.
        from adaptive_uav_sar.experiments.target_selection import eligibility_labels
        for r in self.reports:
            for s in r.selections:
                self.assertEqual(len({x.candidate.position for x in s.selections}), len(s.selections))
                for x in s.selections:
                    c = x.candidate
                    self.assertTrue(r.scenario.target_valid_mask[c.position])
                    self.assertTrue(r.scenario.reachable_mask[c.position])
                    self.assertNotEqual(c.position, r.scenario.start_position)
                    self.assertGreater(r.scenario.ground_truth[c.position], 0.)
                    self.assertEqual(c.reference_probability, r.scenario.ground_truth[c.position])
                    self.assertEqual(c.corrupted_probability, r.scenario.corrupted_prior[c.position])
                    self.assertEqual(c.regional, r.regions[c.region_id])
                    self.assertIn(s.scenario_label, eligibility_labels(c.regional, c.corrupted_probability))

    def test_floor_consistency(self) -> None:
        # Verify allowed diagnostic levels and the C6 support restoration example.
        for report in self.reports:
            for s in report.selections:
                for x in s.selections:
                    matches = [f.diagnostics for f in report.floors if f.scenario_label == s.scenario_label
                               and f.percentile == x.percentile]
                    levels = (0., .01, .05, .10) if s.scenario_label in ('T1','T3a','T3b') else (0., .01)
                    self.assertEqual(tuple(d.epsilon for d in matches), levels)
                    for d in matches:
                        self.assertEqual(d.before.corrupted_probability, x.candidate.corrupted_probability)
                        self.assertEqual(d.zero_count_before, report.metrics.corrupted_zero_count)
        matches = [f.diagnostics for f in self.reports[6].floors if f.scenario_label == 'T3a' and f.percentile == 10]
        self.assertEqual(matches[-1].before.position, (33,37))
        self.assertAlmostEqual(matches[-1].after.corrupted_region_mass, .10 * 400 / 7219)
        self.assertEqual(matches[-1].after.corrupted_region_rank, 16)
        self.assertEqual(matches[-1].zero_count_after, 0)

    def test_immutable_inputs(self) -> None:
        # Floor diagnostics must not replace or mutate pre-floor maps.
        for r in self.reports:
            self.assertFalse(r.scenario.corrupted_prior.flags.writeable)
            self.assertEqual(np.count_nonzero(r.scenario.corrupted_prior == 0), r.metrics.corrupted_zero_count)
        np.testing.assert_array_equal(self.reports[0].scenario.ground_truth, self.reports[0].scenario.corrupted_prior)

    def test_real_export(self) -> None:
        # Export all seven real map figures and complete diagnostic tables.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'diagnostics'
            export_diagnostics(self.reports, path)
            self.assertEqual(len(list(path.glob('*.png'))), 7)
            for name, count in [('map_metrics.csv',7),('regional_analysis.csv',175),
                                ('candidate_counts.csv',42),('selected_targets.csv',63)]:
                with (path / name).open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)


if __name__ == '__main__':
    unittest.main()
