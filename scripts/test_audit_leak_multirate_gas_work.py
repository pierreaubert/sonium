"""Protect caloric prefix admission and retain numerical mass defects explicitly."""
import copy
import json
import math
from pathlib import Path
import unittest

from audit_leak_multirate_gas_work import validate_summary, validate_interval


class AdmissionTests(unittest.TestCase):
    def test_completed_end40_epoch_subtraction_rounding_is_not_a_changed_cap(self):
        # Recorded maxima from the completed1.28M/2.56M-step LAW19 runs.
        for cap,observed in [(3.125e-5,3.125000000636646e-5),
                             (1.5625e-5,1.562500000318323e-5)]:
            validate_interval(observed,cap,40.)
            with self.assertRaises(ValueError):
                validate_interval(cap+16.*math.ulp(40.),cap,40.)

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/multirate_gas_work_validation.json'
        cls.runs = json.loads(path.read_text())['runs']

    def summary(self):
        return copy.deepcopy(self.runs['law19-fine']['summary'])

    def validate(self, summary):
        validate_summary(summary, 'law19', 1.5625e-5, 6.25e-8)

    def test_actual_both_laws_and_refinement_levels_are_admitted(self):
        for name, run in self.runs.items():
            law, level = name.split('-')
            cap, gas_cap = (3.125e-5, 1.25e-7) if level == 'coarse' else (1.5625e-5, 6.25e-8)
            validate_summary(run['summary'], law, cap, gas_cap)

    def test_omitted_substep_is_rejected(self):
        s = self.summary()
        s['gas_work']['steps'] -= 1
        with self.assertRaises(ValueError):
            self.validate(s)

    def test_unaccounted_mass_defect_is_rejected_at_original_tolerance(self):
        s = self.summary()
        s['gas_work']['worst_accounted_species_mass_error'] = 1.01e-14
        with self.assertRaises(ValueError):
            self.validate(s)

    def test_hiding_raw_mass_or_energy_defects_is_rejected(self):
        for key in ['worst_species_mass_error', 'raw_first_law_residual']:
            s = self.summary()
            s['gas_work'][key] = 0.
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(s)

    def test_nonfinite_work_and_premature_qualification_are_rejected(self):
        for field in self.summary()['gas_work']:
            s = self.summary()
            s['gas_work'][field] = float('nan')
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(s)
        for field in ['full_case_qualified', 'physical_work_certified']:
            s = self.summary()
            s[field] = True
            with self.assertRaises(ValueError):
                self.validate(s)


if __name__ == '__main__':
    unittest.main()
