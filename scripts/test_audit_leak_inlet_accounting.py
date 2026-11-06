"""Protect independent inlet input accounting and physical species-rounding terms."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_multirate_coupled_work import validate


class InletAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/inlet_accounting_prefix_validation.json'
        cls.proof = json.loads(path.read_text())

    def summary(self):
        return copy.deepcopy(self.proof['native_summary'])

    def test_measured_inlet_matches_response_free_prescribed_input_replay(self):
        summary = self.summary()
        oracle = self.proof['independent_prescribed_inlet_replay']
        gas = summary['gas_work']
        self.assertEqual(gas['reported_injection_enthalpy'], oracle['reported_inlet'])
        self.assertLess(abs(gas['injection_enthalpy'] - oracle['actual_increment_sum']), 1e-12)
        self.assertLess(abs(gas['inlet_history_roundoff'] - oracle['independent_addition_roundoff']), 1e-15)
        self.assertLessEqual(validate(summary, 'law19', .001, 1.25e-7)['absolute_accounted_residual'], 1e-8)
        self.assertIs(self.proof['trajectory_byte_identical'], True)
        self.assertIs(self.proof['full_case_qualified'], False)

    def test_reported_counter_cannot_replace_actual_prescribed_energy(self):
        summary = self.summary()
        for gas in [summary['gas_work'], summary['coupled_work']['gas']]:
            gas['injection_enthalpy'] = gas['reported_injection_enthalpy']
        with self.assertRaises(ValueError):
            validate(summary, 'law19', .001, 1.25e-7)

    def test_species_operator_work_cannot_be_omitted_from_caloric_closure(self):
        summary = self.summary()
        for gas in [summary['gas_work'], summary['coupled_work']['gas']]:
            del gas['species_mass_roundoff_work']
        with self.assertRaises(ValueError):
            validate(summary, 'law19', .001, 1.25e-7)


if __name__ == '__main__':
    unittest.main()
