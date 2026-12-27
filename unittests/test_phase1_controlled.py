"""Step 1.6 orchestration tests. No long-running flights or local archives."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.game_plan_3 import phase1_controlled as ctl


class ControlledTests(unittest.TestCase):
    def test_counts(self):
        ctl.check_counts(dict(ctl.EXPECTED))
        for field in ctl.EXPECTED:
            with self.assertRaises(ValueError):
                ctl.check_counts({**ctl.EXPECTED, field: 0})

    def test_plan_changed(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'cases.csv').write_text('changed')
            with self.assertRaises(ValueError):
                ctl.verified_ids(Path(d))

    def test_incomplete_run(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'No completed'):
                ctl.review(Path(d), Path(d), [])

    def test_one_serial_call(self):
        ids = ['a', 'b']
        study = SimpleNamespace(cases=[SimpleNamespace(case_id=i) for i in ids])
        with tempfile.TemporaryDirectory() as d, patch.object(ctl, 'PLAN', Path(d)/'plan'), \
                patch.object(ctl, 'verified_ids', return_value=ids), \
                patch.object(ctl, 'load_study', return_value=study), \
                patch.object(ctl, 'execute', side_effect=lambda s,p,o,i: o.mkdir()) as execute, \
                patch.object(ctl, 'review') as review, patch('builtins.print'):
            ctl.main([])
            execute.assert_called_once()
            self.assertEqual(execute.call_args.args[-1], ids)
            review.assert_called_once_with(ctl.PLAN, execute.call_args.args[2], ids)

    def test_review_without_rerun(self):
        with patch.object(ctl, 'verified_ids', return_value=['a']), \
                patch.object(ctl, 'execute') as execute, patch.object(ctl, 'review') as review, \
                patch('builtins.print'):
            ctl.main(['--review-only', 'done'])
            execute.assert_not_called()
            review.assert_called_once_with(ctl.PLAN, Path('done'), ['a'])
