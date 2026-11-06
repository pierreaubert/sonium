"""Reject missing element work and hidden shell/coupled numerical defects."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_shell_work import validate
from audit_leak_coupled_work import validate_components


class ShellWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original'
        cls.shell=json.loads((root/'shell_work_validation.json').read_text())
        cls.coupled=json.loads((root/'coupled_work_validation.json').read_text())

    def record(self):
        r=next(iter(self.shell['results'].values()));w=copy.deepcopy(r['shell_work']['ledger'])
        summary=dict(steps=r['steps'],shell_work=w,nodal_work=dict(drift_work=[0.,w['force_times_velocity_work'],0.,0.,0.,0.]))
        first=dict(material_caller_work=0.,hourglass_work=0.)
        last=dict(material_caller_work=w['reported_energy_change'],hourglass_work=0.)
        return summary,first,last

    def test_complete_original_shell_audits_retain_raw_defects(self):
        self.assertTrue(self.shell['verified']);self.assertFalse(self.shell['physical_work_certified'])
        for r in self.shell['results'].values():
            self.assertTrue(r['trajectory_byte_identical'])
            self.assertEqual(r['shell_work']['ledger']['terms']['elements'],612*r['steps'])
            self.assertGreater(abs(r['shell_work']['raw_physical_shell_balance']),.01)
        self.assertIsInstance(validate(*self.record()),dict)

    def test_missing_element_and_hidden_work_terms_are_rejected(self):
        for key in ['elements','material_quadrature','geometry_defect','material_reported','hourglass_reported']:
            s,a,b=self.record();s['shell_work']['terms'][key]=0
            with self.subTest(key=key),self.assertRaises(ValueError):validate(s,a,b)
        s,a,b=self.record();s['nodal_work']['drift_work'][1]+=1.
        with self.assertRaises(ValueError):validate(s,a,b)

    def test_nonfinite_or_failed_shell_closure_is_rejected(self):
        for value in [float('nan'),float('inf'),True,-1.,1e-9]:
            s,a,b=self.record();s['shell_work']['worst_scaled_component_closure']=value
            with self.subTest(value=value),self.assertRaises(ValueError):validate(s,a,b)

    def test_whole_coupled_balance_closes_without_hiding_physical_residual(self):
        self.assertFalse(self.coupled['full_case_qualified'])
        self.assertFalse(self.coupled['physical_work_certified'])
        for r in self.coupled['results'].values():
            c=r['coupled_work'];checked=validate_components(c['physical_terms'],c['numerical_components'])
            self.assertLess(checked['absolute_accounted_residual'],1e-8)
            self.assertGreater(checked['raw_reported_physical_balance'],.01)

    def test_missing_or_hidden_coupled_terms_fail(self):
        c=next(iter(self.coupled['results'].values()))['coupled_work']
        for key in ['shell_geometry','shell_force_lag','contact_damping_sampling','gas_caloric_linearization']:
            numerical=copy.deepcopy(c['numerical_components']);numerical[key]=0.
            with self.subTest(key=key),self.assertRaises(ValueError):validate_components(c['physical_terms'],numerical)
        numerical=copy.deepcopy(c['numerical_components']);del numerical['shell_coordinate_work']
        with self.assertRaises(ValueError):validate_components(c['physical_terms'],numerical)
        physical=copy.deepcopy(c['physical_terms']);physical['gas_internal_change']=float('nan')
        with self.assertRaises(ValueError):validate_components(physical,c['numerical_components'])


if __name__=='__main__':unittest.main()
