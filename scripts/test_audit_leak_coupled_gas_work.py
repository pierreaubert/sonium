"""Reject incomplete, hidden or nonfinite coupled caloric evidence."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_coupled_gas_work import validate


class CoupledGasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/coupled_gas_work_validation.json'
        cls.proof=json.loads(path.read_text())

    def summary(self):
        r=next(iter(self.proof['results'].values()))
        return dict(end=40.,nodes=602,shells=612,full_case_qualified=False,
                    physical_work_certified=False,steps=r['steps'],gas_work=copy.deepcopy(r['gas_work']),
                    nodal_work=dict(steps=r['steps']))

    def test_both_complete_runs_retain_nonzero_raw_caloric_defect(self):
        self.assertTrue(self.proof['verified'])
        self.assertFalse(self.proof['full_case_qualified'])
        self.assertFalse(self.proof['physical_work_certified'])
        for r in self.proof['results'].values():
            s=self.summary();s.update(steps=r['steps'],gas_work=r['gas_work'],nodal_work=dict(steps=r['steps']))
            self.assertEqual(validate(s)['steps'],r['steps'])
            self.assertGreater(r['gas_work']['raw_first_law_residual'],.01)
            self.assertTrue(r['trajectory_byte_identical'])

    def test_missing_updates_or_incomplete_model_are_rejected(self):
        for key,value in [('end',39.),('nodes',601),('shells',611),('steps',True),('steps',-1)]:
            s=self.summary();s[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(s)
        s=self.summary();s['gas_work']['steps']-=1
        with self.assertRaises(ValueError):validate(s)

    def test_corrupt_hidden_or_nonfinite_energy_is_rejected(self):
        for key,value in [('raw_first_law_residual',0.),('exact_internal_energy_change',0.),
                          ('caloric_linearization_defect',0.),('component_closure',1.),
                          ('worst_scaled_component_closure',float('nan')),
                          ('worst_scaled_component_closure',1e-9),
                          ('worst_species_mass_error',float('inf')),('outlet_enthalpy',True)]:
            s=self.summary();s['gas_work'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(s)


if __name__=='__main__':unittest.main()
