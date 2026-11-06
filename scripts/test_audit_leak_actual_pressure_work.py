"""Keep actual pressure work complete and its measured defects visible."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_actual_pressure_work import validate


class ActualPressureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/actual_pressure_work_validation.json'
        cls.proof=json.loads(p.read_text())

    def summary(self, result=None):
        r=result or next(iter(self.proof['results'].values()))
        ledger=copy.deepcopy(r['pressure_work']['ledger'])
        return dict(steps=r['steps'],pressure_work=ledger,
                    nodal_work=dict(drift_work=[ledger['force_times_velocity_work'],0.,0.,0.,0.,0.]))

    def test_both_full_original_runs_retain_spatial_and_temporal_defects(self):
        self.assertTrue(self.proof['verified'])
        self.assertFalse(self.proof['full_case_qualified'])
        self.assertFalse(self.proof['physical_work_certified'])
        for result in self.proof['results'].values():
            evidence=validate(self.summary(result))
            ledger=evidence['ledger']
            self.assertEqual(ledger['faces'],612*result['steps'])
            self.assertTrue(result['trajectory_byte_identical'])
            self.assertGreater(abs(ledger['components']['spatial_lumping_defect']),1e-4)
            self.assertGreater(abs(ledger['components']['explicit_time_quadrature_defect']),1e-4)
            self.assertLess(ledger['worst_gas_to_shell_scaled_closure'],1e-10)

    def test_missing_actual_face_or_drift_is_rejected(self):
        for key in ['faces','steps']:
            s=self.summary();s['pressure_work'][key]-=1
            with self.subTest(key=key),self.assertRaises(ValueError):validate(s)

    def test_hiding_any_independent_work_component_is_rejected(self):
        for key in ['spatial_lumping_defect','explicit_time_quadrature_defect','geometric_volume_work']:
            s=self.summary();s['pressure_work']['components'][key]=0.
            with self.subTest(key=key),self.assertRaises(ValueError):validate(s)
        s=self.summary();s['pressure_work']['pressure_time_lag_defect']=0.
        with self.assertRaises(ValueError):validate(s)

    def test_corrupt_nodal_work_or_nonfinite_closure_is_rejected(self):
        s=self.summary();s['nodal_work']['drift_work'][0]+=1.
        with self.assertRaises(ValueError):validate(s)
        for value in [float('nan'),float('inf'),True,-1.,1e-9]:
            s=self.summary();s['pressure_work']['worst_gas_to_shell_scaled_closure']=value
            with self.subTest(value=value),self.assertRaises(ValueError):validate(s)


if __name__=='__main__':unittest.main()
