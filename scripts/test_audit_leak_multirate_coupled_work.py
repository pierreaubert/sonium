"""Reject incomplete subcycled pressure and whole-system work evidence."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_multirate_coupled_work import validate, full_controls
from audit_leak_coupled_work import validate_components


class CoupledAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/multirate_coupled_work_validation.json'
        cls.proof = json.loads(path.read_text())

    def summary(self):
        return copy.deepcopy(self.proof['results']['law19-fine']['native_summary'])

    def test_only_recorded_full_refinement_pairs_are_admitted(self):
        self.assertEqual(full_controls({}), [('coarse', .001, 1.25e-7), ('fine', .0005, 6.25e-8)])
        manifest = dict(structural_dt={'coarse': 3.125e-5, 'fine': 1.5625e-5},
                        gas_dt={'coarse': 1.25e-7, 'fine': 6.25e-8})
        self.assertEqual(full_controls(manifest), [('coarse', 3.125e-5, 1.25e-7), ('fine', 1.5625e-5, 6.25e-8)])
        for bad in [dict(structural_dt={'coarse': .001, 'fine': 1.5625e-5}),
                    dict(gas_dt={'coarse': 1.25e-7, 'fine': 1.25e-7})]:
            with self.assertRaises(ValueError):
                full_controls(bad)

    def validate(self, summary):
        return validate(summary, 'law19', 1.5625e-5, 6.25e-8)

    def test_all_four_actual_runs_close_and_remain_unqualified(self):
        self.assertIs(self.proof['full_case_qualified'], False)
        self.assertIs(self.proof['physical_work_certified'], False)
        for name, run in self.proof['results'].items():
            law, level = name.split('-')
            cap, gas = (3.125e-5, 1.25e-7) if level == 'coarse' else (1.5625e-5, 6.25e-8)
            result = validate(run['native_summary'], law, cap, gas)
            self.assertLessEqual(result['absolute_accounted_residual'], 1e-8)

    def test_omitted_face_shell_or_contact_epoch_is_rejected(self):
        for component, field in [('pressure', 'faces'), ('shell', 'steps'), ('contact', 'steps')]:
            summary = self.summary()
            summary['coupled_work'][component][field] -= 1
            with self.subTest(component=component), self.assertRaises(ValueError):
                self.validate(summary)

    def test_missing_pressure_bridge_component_is_rejected(self):
        summary = self.summary()
        del summary['coupled_work']['pressure']['subcycle_volume_grid_defect']
        with self.assertRaises((KeyError, ValueError)):
            self.validate(summary)

    def test_pressure_bridge_cannot_be_fitted_to_global_residual(self):
        summary = self.summary()
        summary['coupled_work']['pressure']['pressure_time_lag_defect'] += 1e-7
        with self.assertRaises(ValueError):
            self.validate(summary)

    def test_changed_endpoint_energy_and_unbalanced_impulse_are_rejected(self):
        summary = self.summary()
        summary['final_work_state']['kinetic_translation'] += 1e-5
        with self.assertRaises(ValueError):
            self.validate(summary)
        summary = self.summary()
        summary['coupled_work']['nodal']['impulse'][0][2] += 1e-7
        with self.assertRaises(ValueError):
            self.validate(summary)

    def test_nonfinite_operator_defects_are_rejected(self):
        for field in ['subcycle_load_averaging_defect', 'subcycle_endpoint_volume_defect',
                      'subcycle_volume_grid_defect', 'subcycle_reported_work_rounding']:
            summary = self.summary()
            summary['coupled_work']['pressure'][field] = float('nan')
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate(summary)

    def test_ambient_volume_offset_requires_its_explicit_component(self):
        balance = copy.deepcopy(self.proof['results']['law19-fine']['coupled_work'])
        physical, numerical = balance['physical_terms'], balance['numerical_components']
        physical['ambient_pressure_volume_work'] += 1e-5
        numerical['subcycle_ambient_volume_offset'] += 1e-5
        self.assertLessEqual(validate_components(physical, numerical, subcycled=True)
                             ['absolute_accounted_residual'], 1e-8)
        del numerical['subcycle_ambient_volume_offset']
        with self.assertRaises(ValueError):
            validate_components(physical, numerical, subcycled=True)


if __name__ == '__main__':
    unittest.main()
