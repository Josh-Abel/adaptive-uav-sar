"""Unit tests for the restricted SAR search strategy interface."""

import unittest
from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.region_sweep import partition_regions, Region
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.belief_map_updating.belief_integration import observe_and_update
from adaptive_uav_sar.search_strategies.base_strategy import (
    BaseStrategy, StrategyView, build_strategy_view,
)


class DummyStrategy(BaseStrategy):
    # Test double only: no actual ranking or adaptive policy is implemented.
    updates_belief = True

    def select_region(self, view: StrategyView) -> int:
        return view.regions[0].id


class TestBaseStrategy(unittest.TestCase):
    def make_state(self, target=(3, 3), prior=None, mask=None, **settings):
        config = SimulationConfig(regions_per_axis=2, snapshot_after_sweep=False,
                                  **settings)
        if prior is None:
            prior = np.full((4, 4), 1 / 16)
        return SimulationState(config, prior, target, target_valid_mask=mask)

    def view(self, state):
        return build_strategy_view(state, partition_regions(
            state.initial_belief.shape, state.config.regions_per_axis))

    def test_abstract_contract(self):
        # Reject strategies that omit either required member.
        class MissingFlag(BaseStrategy):
            def select_region(self, view):
                return 0

        class MissingSelector(BaseStrategy):
            updates_belief = False

        for cls in (BaseStrategy, MissingFlag, MissingSelector):
            with self.subTest(cls=cls), self.assertRaises(TypeError):
                cls()

    def test_public_contract(self):
        # Check that a concrete policy can use the interface and update flag.
        view = self.view(self.make_state())
        policy = DummyStrategy()
        policy.reset(view)
        self.assertTrue(policy.updates_belief)
        self.assertEqual(policy.select_region(view), 0)

    def test_initial_view(self):
        # Check the initial public position, geometry, probabilities and budget.
        view = self.view(self.make_state())
        self.assertEqual(view.position, (2, 2))
        self.assertEqual(view.remaining_budget, 20_000)
        self.assertEqual(view.completed_sweeps, 0)
        self.assertEqual(dict(view.region_probabilities), dict.fromkeys(range(4), .25))
        self.assertEqual(view.regions, tuple(partition_regions((4, 4), 2)))

    def test_no_private_fields(self):
        # Only explicitly permitted fields are present, with no state reference.
        view = self.view(self.make_state())
        self.assertEqual(set(vars(view)), {'position', 'regions', 'region_probabilities',
                                          'remaining_budget', 'completed_sweeps',
                                          'accessible_region_ids'})
        self.assertTrue(all(type(r) is Region for r in view.regions))
        self.assertEqual(set(vars(view)), {f.name for f in fields(StrategyView)})

    def test_hidden_target_independence(self):
        # Identical public observations produce equal views despite different hidden probabilities.
        a, b = self.make_state(target=(2, 2)), self.make_state(target=(3, 3))
        for state in (a, b):
            observe_and_update(state, DetectionModel(.1), np.random.default_rng(42),
                               'sweep', updates_belief=True)
        self.assertNotEqual(a.observations[0].detection_probability,
                            b.observations[0].detection_probability)
        self.assertFalse(a.detected or b.detected)
        self.assertEqual(self.view(a), self.view(b))

    def test_read_only(self):
        # Reject modifications to snapshot fields, geometry and regional masses.
        view = self.view(self.make_state())
        with self.assertRaises(FrozenInstanceError):
            view.position = (0, 0)
        with self.assertRaises(TypeError):
            view.region_probabilities[0] = 1
        with self.assertRaises(FrozenInstanceError):
            view.regions[0].r0 = 1

    def test_mapping_independence(self):
        # Changes to a supplied mapping cannot alter an existing view.
        masses = {0: 1.0}
        view = StrategyView((0, 0), (Region(0, 0, 1, 0, 1),), masses, 10, 0)
        masses[0] = 0
        self.assertEqual(view.region_probabilities[0], 1)

    def test_real_update_without_materialization(self):
        # Use actual sensing and Bayes updates with full-map normalization forbidden.
        state = self.make_state()
        with patch.object(state.belief_map, 'normalized_map', side_effect=AssertionError):
            before = self.view(state)
            observe_and_update(state, DetectionModel(.8), np.random.default_rng(42),
                               'sweep', updates_belief=True)
            after = self.view(state)
        self.assertAlmostEqual(before.region_probabilities[3], .25)
        self.assertAlmostEqual(after.region_probabilities[3], .20 / .95)
        self.assertAlmostEqual(sum(after.region_probabilities.values()), 1)

    def test_fixed_flag_integration(self):
        # A false policy update flag must leave regional probabilities unchanged.
        class FixedDummy(DummyStrategy):
            updates_belief = False
        state = self.make_state()
        before = self.view(state)
        observe_and_update(state, DetectionModel(.8), np.random.default_rng(42),
                           'sweep', updates_belief=FixedDummy().updates_belief)
        self.assertEqual(before, self.view(state))
        self.assertEqual(state.belief_map.observations, 0)

    def test_zero_mass_region(self):
        # Keep a region with no valid target cells in the public partition.
        mask = np.ones((4, 4), dtype=bool)
        mask[:2, :2] = False
        state = self.make_state(prior=mask / mask.sum(), mask=mask)
        self.assertEqual(self.view(state).region_probabilities[0], 0)
        self.assertEqual(len(self.view(state).regions), 4)

    def test_floor_adjusted_initial_mass(self):
        # The initial view must use the already floor-adjusted cached probabilities.
        prior = np.zeros((4, 4)); prior[3, 3] = 1
        view = self.view(self.make_state(prior=prior, probability_floor=.15))
        self.assertAlmostEqual(view.region_probabilities[0], .04)
        self.assertAlmostEqual(view.region_probabilities[3], .88)

    def test_sweep_progress(self):
        # Read completed sweep count and current position without duplicating history.
        state = self.make_state()
        for region_id in (0, 0, 1):
            state.start_region(region_id)
            state.complete_region()
        state.record_movement((2, 1), 1, 'transit')
        view = self.view(state)
        self.assertEqual(view.completed_sweeps, 3)
        self.assertEqual(view.position, (2, 1))
        self.assertEqual(view.remaining_budget, 19_999)

    def test_active_region(self):
        # Disallow a new decision while committed to a region.
        state = self.make_state()
        state.start_region(0)
        with self.assertRaises(ValueError):
            self.view(state)

    def test_terminal_state(self):
        # Disallow selection after detection or exhausted movement budget.
        detected = self.make_state(target=(2, 2))
        detected.record_observation(1, True, 'sweep')
        exhausted = self.make_state(search_budget=1)
        exhausted.record_movement((2, 1), 1, 'transit')
        for state in (detected, exhausted):
            with self.assertRaises(ValueError):
                self.view(state)

    def test_wrong_partition(self):
        # Reject region geometry that does not match cached region labels.
        state = self.make_state()
        regions = partition_regions((4, 4), 2)
        regions[0] = Region(0, 0, 1, 0, 2)
        with self.assertRaises(ValueError):
            build_strategy_view(state, regions)


if __name__ == '__main__':
    unittest.main()
