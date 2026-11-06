"""Negative controls for original first-contact trace and history admission."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from audit_leak_contact_controls import audit


class ContactAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        fixture=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/contact_startup'
        self.rel=Path('miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json')
        # Small history controls exercise admission, not numerical parity tolerances.
        self.history=dict(time=[0.,39.999],channels={str(i):[0.,1.] for i in range(37)},meta=dict(engine_commit='33e685176cccf0c539a3ce07aa2096985a284e2a',normal_termination=True))
        for kind in ['baseline','instrumented']:
            p=self.root/f'{kind}-output'/self.rel;p.parent.mkdir(parents=True);p.write_text(json.dumps(self.history))
        self.traces={}
        for kind in [7,11]:
            c=json.load(gzip.open(fixture/f'type{kind}_runtime.json.gz'))['controls'][0]
            self.traces[kind]=[c['input'],c['output']]
        self.write_traces()

    def write_traces(self):
        p=self.root/'instrumented-scratch';p.mkdir(exist_ok=True)
        for kind,rows in self.traces.items():
            (p/f'miniqa_i{kind}_controls.txt').write_text('\n'.join(' '.join(map(str,row)) for row in rows)+'\n')

    def run_audit(self):
        audit(self.root,self.root/'out')

    def test_valid_paired_source_controls_are_accepted(self):
        self.run_audit()
        d=json.loads((self.root/'out/validation.json').read_text())
        self.assertEqual(d['interfaces']['11']['paired_controls'],1)

    def test_changed_history_is_rejected(self):
        self.history['channels']['0'][1]=2.
        (self.root/'instrumented-output'/self.rel).write_text(json.dumps(self.history))
        with self.assertRaises(ValueError):self.run_audit()

    def test_abnormal_termination_is_rejected(self):
        self.history['meta']['normal_termination']=False
        for kind in ['baseline','instrumented']:(self.root/f'{kind}-output'/self.rel).write_text(json.dumps(self.history))
        with self.assertRaises(ValueError):self.run_audit()

    def test_unpaired_output_is_rejected(self):
        self.traces[11].pop(0);self.write_traces()
        with self.assertRaises(ValueError):self.run_audit()

    def test_wrong_type7_runtime_flag_is_rejected(self):
        self.traces[7][0][12]=5.;self.write_traces()
        with self.assertRaises(ValueError):self.run_audit()

    def test_nonzero_type7_offset_is_rejected(self):
        self.traces[7][0][19]=.1;self.write_traces()
        with self.assertRaises(ValueError):self.run_audit()

    def test_wrong_type11_damping_is_rejected(self):
        self.traces[11][0][40]=.1;self.write_traces()
        with self.assertRaises(ValueError):self.run_audit()


if __name__=='__main__':unittest.main()
