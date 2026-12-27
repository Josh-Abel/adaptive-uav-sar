"""Pilot helper checks using fixtures only. No historical flights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.game_plan_3 import phase1_pilot as pilot


class PilotTests(unittest.TestCase):
    def test_selection(self):
        data = [dict(map_id=m, case_id=m + '_' + str(i))
                for m in pilot.MAPS for i in range(20)]
        data.extend(dict(map_id=k[:2], case_id=k) for k in pilot.STRESS)
        with patch.object(pilot, 'digest', return_value=pilot.CASE_SHA), patch.object(
                pilot, 'rows', return_value=data):
            groups = pilot.select(Path('.'))
            data.reverse()
            self.assertEqual(groups, pilot.select(Path('.')))
        self.assertEqual(len(set(groups['timing'])), 42)
        self.assertEqual(len(set(groups['stress'])), 4)
        self.assertFalse(set(groups['stress']) & set(groups['timing']))
        for m in pilot.MAPS:
            self.assertEqual(sum(k.startswith(m) for k in groups['timing']), 6)

    def test_changed_plan(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / 'cases.csv').write_text('wrong')
            with self.assertRaisesRegex(ValueError, 'Step 1.4'):
                pilot.select(Path(folder))

    def test_observation_accounting(self):
        r = dict(target_cell_observation_count='2', success='True', distance_traveled='12',
                 termination_reason='detected', penalized_distance='12',
                 first_target_cell_observation_distance='4', ever_observed='True',
                 first_hit='False', later_hit='True', first_miss='True', repeat_opportunity='True',
                 observed_without_detection='False', mismatched_fields='', historical_source='ep',
                 strategy_name='S2')
        pilot.check_outcome(r)
        for changes in (dict(first_hit='True'), dict(historical_source=''), dict(penalized_distance='1')):
            with self.assertRaises(ValueError):
                pilot.check_outcome(dict(r, **changes))

    def test_checkpoint_boundary(self):
        r = dict(success='True', distance_traveled='5000', unique_valid_cells_observed='2',
                 observation_count='3', region_revisits='0')
        point = dict(deadline='5000', detected_by='True', still_searching='False',
                     unique_cells='2', observations='3', region_revisits='0')
        pilot.check_point(point, r)
        for changes in (dict(still_searching='True'), dict(observations='2')):
            with self.assertRaises(ValueError):
                pilot.check_point(dict(point, **changes), r)

    def test_incomplete_run(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / 'summary.json').write_text('{"status":"partial"}')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                pilot.audit(Path(folder), [])

    def test_changed_export(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'summary.json').write_text('{"status":"completed","sha256":{"run.json":"x"}}')
            (path / 'run.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Changed export'):
                pilot.audit(path, [])
