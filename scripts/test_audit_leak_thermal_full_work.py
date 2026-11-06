"""Preserve full-duration accounting and unchanged trajectories at both gas refinements."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_multirate_coupled_work import validate


class ThermalFullWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/thermal_accounting_full_validation.json'
        cls.proof = json.loads(path.read_text())

    def test_all_four_full_runs_close_without_changing_histories(self):
        self.assertEqual(len(self.proof['results']), 4)
        for key, run in self.proof['results'].items():
            law, level = key.split('-')
            cap, gas = (.001, 1.25e-7) if level == 'coarse' else (.0005, 6.25e-8)
            result = validate(run['native_summary'], law, cap, gas, end=40.)
            self.assertLessEqual(result['absolute_accounted_residual'], 1e-8)
            self.assertIs(run['trajectory_byte_identical'], True)
        self.assertIs(self.proof['full_case_qualified'], False)
        self.assertIs(self.proof['physical_work_certified'], False)

    def test_nonzero_thermal_operation_work_cannot_be_omitted(self):
        for key, run in self.proof['results'].items():
            summary = copy.deepcopy(run['native_summary'])
            law, level = key.split('-')
            cap, gas = (.001, 1.25e-7) if level == 'coarse' else (.0005, 6.25e-8)
            self.assertNotEqual(summary['gas_work']['thermal_arithmetic_work'], 0.)
            for work in [summary['gas_work'], summary['coupled_work']['gas']]:
                work['thermal_arithmetic_work'] = 0.
            with self.subTest(run=key), self.assertRaises(ValueError):
                validate(summary, law, cap, gas, end=40.)

    def test_reported_inlet_counter_cannot_replace_physical_inlet(self):
        for key, run in self.proof['results'].items():
            summary = copy.deepcopy(run['native_summary'])
            law, level = key.split('-')
            cap, gas = (.001, 1.25e-7) if level == 'coarse' else (.0005, 6.25e-8)
            for work in [summary['gas_work'], summary['coupled_work']['gas']]:
                work['injection_enthalpy'] = work['reported_injection_enthalpy']
            with self.subTest(run=key), self.assertRaises(ValueError):
                validate(summary, law, cap, gas, end=40.)


if __name__ == '__main__':
    unittest.main()
