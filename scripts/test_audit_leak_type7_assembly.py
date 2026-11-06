"""Negative controls for original TYPE7 complete force-epoch admission."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from audit_leak_type7_assembly import audit


class Type7AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.existing=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT';f=self.existing/'contact_startup'
        self.scratch=self.root/'source';self.baseline=self.root/'baseline';self.output=self.root/'out.json.gz';self.rel=Path('miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json')
        doc=gzip.open(f/'original.json.gz','rt').read()
        for p in [self.scratch/'output'/self.rel,self.baseline/self.rel]:p.parent.mkdir(parents=True);p.write_text(doc)
        p=self.scratch/'scratch';p.mkdir()
        for name in ['miniqa_i7_topology.txt','miniqa_i7_forces.txt','miniqa_i11_mesh.txt']:(p/name).write_bytes(gzip.open(f/(name+'.gz'),'rb').read())

    def lines(self,name):return (self.scratch/'scratch'/name).read_text().splitlines()
    def write(self,name,rows):(self.scratch/'scratch'/name).write_text('\n'.join(rows)+'\n')
    def run_audit(self):
        with contextlib.redirect_stdout(io.StringIO()):audit(self.scratch,self.baseline,self.existing,self.output)

    def test_complete_original_evidence_is_accepted(self):
        self.run_audit();doc=json.load(gzip.open(self.output));self.assertEqual([len(e['pairs']) for e in doc['epochs']],[10,240,744])

    def test_changed_history_is_rejected(self):
        p=self.scratch/'output'/self.rel;d=json.loads(p.read_text());d['channels']['ADDED MASS']['values'][0]=1.;p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.run_audit()

    def test_wrong_contact_flag_is_rejected(self):
        name='miniqa_i7_topology.txt';r=self.lines(name);row=r[0].split();row[6]='5.';r[0]=' '.join(row);self.write(name,r)
        with self.assertRaises(ValueError):self.run_audit()

    def test_missing_force_pair_is_rejected(self):
        name='miniqa_i7_forces.txt';r=self.lines(name);r.pop();self.write(name,r)
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_secondary_mass_is_rejected(self):
        name='miniqa_i7_forces.txt';r=self.lines(name);row=r[0].split();row[34]='1.';r[0]=' '.join(row);self.write(name,r)
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_force_epoch_is_rejected(self):
        name='miniqa_i7_forces.txt';r=self.lines(name);row=r[0].split();row[1]='9.';r[0]=' '.join(row);self.write(name,r)
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_complete_mesh_state_is_rejected(self):
        name='miniqa_i11_mesh.txt';r=self.lines(name);r.pop();self.write(name,r)
        with self.assertRaises(ValueError):self.run_audit()


if __name__=='__main__':unittest.main()
