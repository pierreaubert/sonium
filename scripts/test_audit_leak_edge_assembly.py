"""Negative controls for original TYPE11 whole-mesh assembly evidence."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from audit_leak_edge_assembly import audit


class EdgeAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.scratch=self.root/'source';self.baseline=self.root/'baseline';self.output=self.root/'out.json.gz'
        self.fixture=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/contact_startup'
        self.rel=Path('miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json')
        doc=gzip.open(self.fixture/'original.json.gz','rt').read()
        for path in [self.scratch/'output'/self.rel,self.baseline/self.rel]:path.parent.mkdir(parents=True);path.write_text(doc)
        p=self.scratch/'scratch';p.mkdir()
        for name in ['miniqa_i11_edges.txt','miniqa_i11_mesh.txt']:(p/name).write_bytes(gzip.open(self.fixture/(name+'.gz'),'rb').read())
        (p/'miniqa_i11_controls.txt').write_bytes(gzip.open(self.fixture/'type11_trace.txt.gz','rb').read())

    def rows(self,name):return (self.scratch/'scratch'/name).read_text().splitlines()
    def write(self,name,rows):(self.scratch/'scratch'/name).write_text('\n'.join(rows)+'\n')
    def run_audit(self):
        with contextlib.redirect_stdout(io.StringIO()):audit(self.scratch,self.baseline,self.output)

    def test_complete_original_evidence_is_accepted(self):
        self.run_audit();doc=json.load(gzip.open(self.output));self.assertEqual([len(e['pairs']) for e in doc['epochs']],[20,455,1330])

    def test_changed_original_history_is_rejected(self):
        p=self.scratch/'output'/self.rel;doc=json.loads(p.read_text());doc['channels']['ADDED MASS']['values'][0]=1.;p.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):self.run_audit()

    def test_reversed_original_edge_is_rejected(self):
        name='miniqa_i11_edges.txt';rows=self.rows(name);row=rows[0].split();row[10],row[11]=row[11],row[10];rows[0]=' '.join(row);self.write(name,rows)
        with self.assertRaises(ValueError):self.run_audit()

    def test_incomplete_mesh_epoch_is_rejected(self):
        name='miniqa_i11_mesh.txt';rows=self.rows(name);rows.pop();self.write(name,rows)
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_nodal_mass_is_rejected(self):
        name='miniqa_i11_mesh.txt';rows=self.rows(name);row=rows[0].split();row[11]='1.0';rows[0]=' '.join(row);self.write(name,rows)
        with self.assertRaises(ValueError):self.run_audit()

    def test_missing_pair_output_is_rejected(self):
        name='miniqa_i11_controls.txt';rows=self.rows(name);rows.pop();self.write(name,rows)
        with self.assertRaises(ValueError):self.run_audit()

    def test_unadmitted_damping_is_rejected(self):
        name='miniqa_i11_controls.txt';rows=self.rows(name);row=rows[0].split();row[40]='0.1';rows[0]=' '.join(row);self.write(name,rows)
        with self.assertRaises(ValueError):self.run_audit()


if __name__=='__main__':unittest.main()
