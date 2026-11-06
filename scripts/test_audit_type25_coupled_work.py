"""Full real coupled-work controls must retain all operator and component checks."""
import copy
import json
from pathlib import Path
import unittest

from audit_type25_coupled_work import model_counts,validate


class CoupledWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=json.loads((Path(__file__).resolve().parents[1]/
            'crates/sonium-qa/decks/type25_original/hexa8/coupled_work_control_reference.json').read_text())

    def check(self,run,summary):
        expected=run['independent_python_audit']
        return validate(summary,run['final_row'],run['motion'],expected['force_epochs'],
                        expected['contact_pairs'],*model_counts())

    def test_both_real_full_trajectories_reproduce_independent_accounting(self):
        for run in self.reference['runs']:
            actual=self.check(run,run['final_row']['independent_coupled_work'])
            expected=run['independent_python_audit']
            for key in ['raw_reported_physical_balance','independently_accounted_numerical_work','absolute_accounted_residual']:
                self.assertEqual(actual[key],expected[key])
            self.assertLess(actual['absolute_accounted_residual'],1e-8)
            self.assertTrue(actual['full_coupled_work_audit_complete'])
            self.assertFalse(actual['full_case_qualified'])
            self.assertFalse(actual['physical_work_certified'])

    def test_missing_point_node_pair_or_signed_term_cannot_pass(self):
        run=self.reference['runs'][0]
        for key in ['point_visits','nodal_kicks','contact_pairs','active_points']:
            broken=copy.deepcopy(run['final_row']['independent_coupled_work'])
            broken[key]-=1
            with self.assertRaises(ValueError):self.check(run,broken)
        broken=copy.deepcopy(run['final_row']['independent_coupled_work'])
        del broken['numerical_components']['stress_strain_time_pairing']
        with self.assertRaises(ValueError):self.check(run,broken)

    def test_changed_work_limits_or_inherited_case_qualification_cannot_pass(self):
        run=self.reference['runs'][0]
        changes=[('absolute_tolerance',1e-6),('full_case_qualified',True),
                 ('physical_work_certified',True),('maximum_force_identity_error',1e-5)]
        for key,value in changes:
            broken=copy.deepcopy(run['final_row']['independent_coupled_work'])
            broken[key]=value
            with self.assertRaises(ValueError):self.check(run,broken)
        for group,key in [('physical_terms','reported_internal'),('numerical_components','released_contact_energy')]:
            broken=copy.deepcopy(run['final_row']['independent_coupled_work'])
            broken[group][key]+=1e-4
            with self.assertRaises(ValueError):self.check(run,broken)


if __name__=='__main__':
    unittest.main()
