"""Preserve initial kinetic energy and explicit defects in dtmin work audits."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from audit_dtmin_work import audit,work,OPERATORS

REPORT=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/energy_validation.json'


class DtminWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.proof=json.loads(REPORT.read_text())

    def test_positive_initial_energy_is_subtracted_from_discrete_work_identity(self):
        row=dict(internal=[2.,0.],hourglass_physical_work=[0.,0.],contact_elastic=0.,contact_damping=0.,
            constraint_reaction_work=0.,imposed_work=0.,centered_kinetic=[9.,0.],cross_kinetic=[8.,0.],
            kinetic_staggering_energy=[1.,0.],contact_geometric_work=0.,contact_interpolation_work=0.,
            **{name:0. for name in OPERATORS})
        result=work(row,10.)
        self.assertEqual(result['independently_accounted_residual'],0.)
        self.assertEqual(result['raw_centered_residual'],1.)
        self.assertEqual(result['kinetic_identity_error'],0.)
        self.assertEqual(work(row,9.)['independently_accounted_residual'],1.)

    def test_complete_archive_retains_failed_history_convergence_and_raw_energy(self):
        p=self.proof
        self.assertEqual(p['samples'],20001);self.assertEqual(p['nodes_per_sample'],109)
        self.assertEqual(p['shells'],72);self.assertEqual(p['end'],.0025)
        self.assertTrue(p['absolute_accounted_work_passed']);self.assertTrue(p['kinetic_identity_passed'])
        self.assertLess(p['maximum_residuals']['independently_accounted_residual']['absolute'],1e-8)
        self.assertGreater(p['maximum_residuals']['raw_centered_residual']['absolute'],.6)
        self.assertEqual(p['original_history_comparison_counts']['native_convergence'],57)
        self.assertEqual(p['original_history_comparison_counts']['source_convergence'],57)
        self.assertFalse(p['full_case_qualified']);self.assertFalse(p['physical_work_certified'])
        self.assertTrue(all(p['current_source_hash_equivalence'].values()))

    def test_fresh_coarse_and_retained_fine_work_are_both_complete(self):
        coarse=json.loads(REPORT.with_name('coarse_energy_validation.json').read_text())
        self.assertEqual(coarse['samples'],10001);self.assertEqual(coarse['dt'],2.5e-7)
        self.assertEqual(self.proof['dt'],1.25e-7)
        self.assertTrue(coarse['absolute_accounted_work_passed'])
        self.assertLess(coarse['maximum_residuals']['independently_accounted_residual']['absolute'],1e-8)
        self.assertIsInstance(coarse['execution_job_sha256'],str)
        self.assertFalse(coarse['full_case_qualified'])
        self.assertEqual(coarse['original_history_comparison_counts']['native_convergence'],57)

    def test_retained_actual_force_epochs_close_and_cannot_hide_modified_kinetic_or_operator_work(self):
        initial=self.proof['initial_kinetic_energy']
        for row in self.proof['retained_observations']:
            self.assertLess(abs(work(row,initial)['independently_accounted_residual']),1e-8)
        row=copy.deepcopy(self.proof['retained_observations'][-1]);row['cross_kinetic'][0]+=1.
        self.assertGreater(work(row,initial)['relative_accounted_residual'],1e-6)
        row=copy.deepcopy(self.proof['retained_observations'][-1]);row[OPERATORS[0]]+=1.
        self.assertGreater(work(row,initial)['relative_accounted_residual'],1e-6)

    def test_nonfinite_terms_negative_staggering_and_missing_initial_energy_are_rejected(self):
        initial=self.proof['initial_kinetic_energy']
        row=copy.deepcopy(self.proof['retained_observations'][-1]);row['kinetic_staggering_energy'][0]=-1.
        with self.assertRaises(ValueError):work(row,initial)
        row=copy.deepcopy(self.proof['retained_observations'][-1]);row[OPERATORS[0]]=float('nan')
        with self.assertRaises(ValueError):work(row,initial)
        with self.assertRaises(ValueError):work(self.proof['retained_observations'][0],0.)

    def test_changed_or_truncated_archive_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'changed.jsonl.gz';path.write_bytes(gzip.compress(b'{}\n'))
            with self.assertRaises(ValueError):audit(path)


if __name__=='__main__':unittest.main()
