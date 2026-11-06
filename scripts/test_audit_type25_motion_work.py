"""Reject incomplete or corrupted nodal work using actual completed HA8 records."""
import copy
import json
from pathlib import Path
import unittest

from audit_type25_motion_work import audit


class MotionWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture=json.loads((Path(__file__).resolve().parents[1]/
            'crates/sonium-qa/decks/type25_original/hexa8/motion_work_startup_reference.json').read_text())

    def run_rows(self,rows):
        return audit(iter(rows),self.fixture['end'],self.fixture['dt'])

    def test_actual_completed_kicks_and_terminal_force_observation(self):
        result=self.run_rows(self.fixture['rows'])
        self.assertEqual(result['kicks'],2)
        self.assertEqual(result['force_epochs'],3)
        self.assertLess(result['endpoint_residual'],1e-8)
        self.assertTrue(result['mechanical_motion_identity_only'])
        self.assertFalse(result['full_coupled_work_audit_complete'])
        self.assertFalse(result['full_case_qualified'])

    def test_local_work_corruption_and_hidden_kinetic_discontinuity_are_rejected(self):
        for field in ['kinetic_after','force_work','constraint_work']:
            rows=copy.deepcopy(self.fixture['rows'])
            rows[0]['motion'][field]+=1e-4
            with self.assertRaises(ValueError):self.run_rows(rows)
        rows=copy.deepcopy(self.fixture['rows'])
        rows[1]['motion']['kinetic_before']+=1e-4
        rows[1]['motion']['kinetic_after']+=1e-4
        with self.assertRaises(ValueError):self.run_rows(rows)

    def test_missing_epochs_terminal_kicks_and_nonfinite_impulses_are_rejected(self):
        variants=[self.fixture['rows'][:-1],self.fixture['rows'][::2]]
        rows=copy.deepcopy(self.fixture['rows'])
        rows[-1]['motion']['kinetic_after']=1e-4
        variants.append(rows)
        rows=copy.deepcopy(self.fixture['rows'])
        rows[0]['motion']['constraint_impulses']['13']=[0.,float('nan'),0.]
        variants.append(rows)
        for rows in variants:
            with self.assertRaises(ValueError):self.run_rows(rows)


if __name__=='__main__':
    unittest.main()
