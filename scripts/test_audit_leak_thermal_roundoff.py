"""Reject corrupted operation certificates using captured native gas updates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audit_leak_thermal_roundoff import audit, control


class ThermalRoundoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/thermal_roundoff_validation.json'
        cls.experiment = json.loads(path.read_text())['experiment']

    def test_captured_updates_pass_exact_rational_oracle(self):
        for row in self.experiment['controls']:
            control(row)

    def test_erased_operation_errors_are_rejected(self):
        for key in ['left', 'right', 'projection']:
            row = copy.deepcopy(self.experiment['controls'][-1])
            with self.subTest(key=key):
                if key in ['left', 'right']:
                    self.assertNotEqual(row['certificate'][key]['error'], 0.)
                    row['certificate'][key]['error'] = 0.
                else:
                    self.assertNotEqual(row['certificate'][key], 0.)
                    row['certificate'][key] = 0.
                with self.assertRaises(ValueError):
                    control(row)

    def test_changed_temperature_is_rejected(self):
        row = copy.deepcopy(self.experiment['controls'][-1])
        row['new']['temperature'] += 1e-9
        with self.assertRaises(ValueError):
            control(row)

    def test_incomplete_work_is_rejected(self):
        row = copy.deepcopy(self.experiment['controls'][-1])
        row['certificate']['work'] += 1e-12
        with self.assertRaises(ValueError):
            control(row)

    def test_nonfinite_work_and_ledger_are_rejected(self):
        row = copy.deepcopy(self.experiment['controls'][-1])
        row['certificate']['work'] = float('nan')
        with self.assertRaises(ValueError):
            control(row)
        value = copy.deepcopy(self.experiment)
        value['ledger']['component_closure'] = float('nan')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'experiment.json'
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                audit(path)


if __name__ == '__main__':
    unittest.main()
