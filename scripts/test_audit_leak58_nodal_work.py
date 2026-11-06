"""Nodal accounting must reject missing work, changed trajectories and false closure."""
import json
import unittest
from pathlib import Path

from audit_leak58_nodal_work import COMPONENTS, audit
from diagnose_leak58_histories import sha
import test_diagnose_leak58_histories as fixtures


class NodalWorkTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.FullLaw58HistoryTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.baseline, self.job = fixture.jobs['runs']
        self.job.update(maximum_dt=.0005, work_enabled=True)
        self.root = Path(self.job['root'])
        for run in [self.baseline, self.job]:
            path = Path(run['root'])/'history.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row.update(kinetic_translation=0., kinetic_rotation=0., momentum=[0., 0., 0.])
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            run['history_sha256'] = sha(path)
        self.work = dict(steps=80000, kinetic_change=0., kick_work=[0.]*6,
            drift_work=[0.]*6, kick_drift_difference=[0.]*6,
            momentum_change=[0.]*3, impulse=[[0.]*3 for _ in range(6)],
            worst_local_kinetic_defect=0., worst_local_impulse_defect=0.)

    def run_audit(self):
        summary = dict(end=40, nodes=602, shells=612, maximum_dt=.0005,
            steps=80000, nodal_work=self.work, nodal_work_components=COMPONENTS)
        (self.root/'output.log').write_text(json.dumps(summary)+'\nSUCCESS: test completion\n')
        return audit(self.job, self.baseline)

    def test_closed_accounting_never_qualifies_physical_conservation(self):
        result = self.run_audit()
        self.assertTrue(result['nodal_accounting_passed'])
        self.assertFalse(result['physical_work_certified'])
        self.assertFalse(result['full_case_qualified'])

    def test_unbalanced_energy_or_impulse_is_rejected(self):
        self.work['kinetic_change'] = 1e-5
        with self.assertRaises(ValueError): self.run_audit()
        self.work['kinetic_change'] = 0.
        self.work['impulse'][3][1] = 1e-5
        with self.assertRaises(ValueError): self.run_audit()

    def test_dropped_component_or_step_is_rejected(self):
        self.work['steps'] = 79999
        with self.assertRaises(ValueError): self.run_audit()
        self.work['steps'] = 80000
        self.work['drift_work'].pop()
        with self.assertRaises(ValueError): self.run_audit()

    def test_nonfinite_work_is_rejected(self):
        self.work['kick_work'][0] = float('nan')
        with self.assertRaises(ValueError): self.run_audit()

    def test_matching_total_balance_cannot_hide_changed_endpoints(self):
        self.work['kinetic_change'] = self.work['kick_work'][0] = 1e-5
        self.work['kick_drift_difference'][0] = 1e-5
        with self.assertRaises(ValueError): self.run_audit()


if __name__ == '__main__':
    unittest.main()
