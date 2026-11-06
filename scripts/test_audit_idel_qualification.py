"""Reject incomplete or relaxed permanent IDEL evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audit_idel_qualification import trace, validate_metrics

PROOF = (Path(__file__).resolve().parents[1] /
         'crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/native_qualification.json')


class QualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = json.loads(PROOF.read_text())
        cls.result = cls.proof['qa_result']
        cls.names = [key.removeprefix('original_controls_parity:')
                     for key in cls.result['metrics'] if key.startswith('original_controls_parity:')]

    def test_complete_record_retains_all499_checks_and_raw_physical_residual(self):
        self.assertEqual(len(self.result['thresholds']), 499)
        self.assertEqual(len(self.names), 70)
        self.assertTrue(all(value <= 1. for value in validate_metrics(self.result, self.names).values()))
        self.assertFalse(self.proof['physical_work_certified'])
        self.assertGreater(self.proof['raw_physical_residual'], 0.)

    def test_missing_single_cross_history_is_rejected(self):
        result = copy.deepcopy(self.result)
        key = next(key for key in result['metrics'] if key.startswith('parity:1:1:'))
        del result['metrics'][key]
        with self.assertRaises(ValueError):
            validate_metrics(result, self.names)

    def test_relaxed_budget_or_reversed_direction_is_rejected(self):
        for field, value in [('thresholds', 1.01), ('threshold_directions', 'minimum')]:
            result = copy.deepcopy(self.result)
            key = next(key for key in result[field] if key.startswith('native_convergence:'))
            result[field][key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_metrics(result, self.names)

    def test_nonfinite_or_failed_work_metric_is_rejected(self):
        for value in [float('nan'), float('inf'), 1e-3, True, -1.]:
            result = copy.deepcopy(self.result)
            result['metrics']['original_controls_kinetic_local'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_metrics(result, self.names)

    def test_raw_physical_defect_cannot_be_dropped_or_hidden(self):
        result = copy.deepcopy(self.result)
        del result['metrics']['original_controls_raw_physical_work_residual']
        with self.assertRaises(ValueError):
            validate_metrics(result, self.names)
        result = copy.deepcopy(self.result)
        result['evidence']['physical_residual'] = 0.
        with self.assertRaises(ValueError):
            validate_metrics(result, self.names)

    def test_missing_force_epoch_cannot_be_hidden_by_correct_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.jsonl'
            channels = {name: 0. for name in self.names}
            path.write_text('\n'.join(json.dumps(dict(cycle=cycle, time=time,
                original_histories=channels, work={})) for cycle, time in [(0, 0.), (2, .05)])+'\n')
            with self.assertRaises(ValueError):
                trace(path, dict(samples=3, steps=2), self.names)


if __name__ == '__main__':
    unittest.main()
