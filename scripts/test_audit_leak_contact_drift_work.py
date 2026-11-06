"""Reject missing pair drifts and hidden finite-contact energy terms."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_contact_drift_work import validate


class ContactDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/contact_drift_work_validation.json'
        cls.proof=json.loads(p.read_text())

    def record(self,result=None):
        r=result or next(iter(self.proof['results'].values()))
        families=[copy.deepcopy(r['contact_work'][name]['ledger']) for name in ['TYPE7','TYPE11']]
        summary=dict(steps=r['steps'],contact_work=dict(steps=r['steps'],families=families),
                     nodal_work=dict(drift_work=[0.,0.,*[f['force_times_velocity_work'] for f in families],0.,0.]))
        first,last={},{}
        for index,tag in enumerate(['type7','type11']):
            f=families[index];final=f['activated_pairs']-f['exited_pairs']
            first[tag+'_pairs']=0;first[tag+'_energy']=0.
            last[tag+'_pairs']=final;last[tag+'_energy']=f['source_energy_change']
            summary['face_pair_updates' if index==0 else 'edge_pair_updates']=f['pair_drifts']+final
        return summary,first,last

    def test_full_runs_retain_numerical_contact_energy_without_physical_certification(self):
        self.assertTrue(self.proof['verified'])
        self.assertFalse(self.proof['full_case_qualified'])
        self.assertFalse(self.proof['physical_work_certified'])
        for result in self.proof['results'].values():
            reports=validate(*self.record(result))
            self.assertTrue(result['trajectory_byte_identical'])
            for r in reports.values():
                self.assertGreater(r['ledger']['pair_drifts'],300000)
                self.assertGreater(r['raw_physical_contact_balance'],.01)
                self.assertLess(r['ledger']['worst_local_scaled_closure'],1e-10)

    def test_missing_drift_pair_or_search_exit_is_rejected(self):
        for key in ['pair_drifts','activated_pairs','exited_pairs']:
            s,a,b=self.record();s['contact_work']['families'][0][key]-=1
            with self.subTest(key=key),self.assertRaises(ValueError):validate(s,a,b)
        s,a,b=self.record();s['contact_work']['steps']-=1
        with self.assertRaises(ValueError):validate(s,a,b)

    def test_hidden_radial_geometry_and_damping_terms_are_rejected(self):
        for key in ['radial_time_quadrature_defect','geometry_search_energy_change',
                    'damping_work','sampled_physical_damping','damping_sampling_defect']:
            s,a,b=self.record();s['contact_work']['families'][0][key]=0.
            with self.subTest(key=key),self.assertRaises(ValueError):validate(s,a,b)

    def test_nonfinite_and_unphysical_counts_or_closures_are_rejected(self):
        for key,value in [('applied_work',float('nan')),('damping_work',float('inf')),
                          ('pair_drifts',True),('activated_pairs',-1),
                          ('worst_local_scaled_closure',1e-9),('worst_local_scaled_closure',-1.)]:
            s,a,b=self.record();s['contact_work']['families'][0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate(s,a,b)

    def test_corrupt_independent_nodal_work_and_endpoint_energy_are_rejected(self):
        s,a,b=self.record();s['nodal_work']['drift_work'][2]+=1.
        with self.assertRaises(ValueError):validate(s,a,b)
        s,a,b=self.record();b['type7_energy']+=1.
        with self.assertRaises(ValueError):validate(s,a,b)


if __name__=='__main__':unittest.main()
