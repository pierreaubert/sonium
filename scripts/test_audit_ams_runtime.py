"""Keep the original AMS matrix and complete source-history audit strict."""
from collections import Counter
import gzip
import json
from pathlib import Path
import unittest

from audit_ams_runtime import audit

ROOT=Path(__file__).resolve().parents[1]/"crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


class AmsRuntimeAuditTests(unittest.TestCase):
    def setUp(self):
        self.fresh=json.load(gzip.open(ROOT/"ams_runtime/source_reference.json.gz","rt"))
        self.baseline=json.load(gzip.open(ROOT/"original_reference.json.gz","rt"))
        with gzip.open(ROOT/"ams_runtime/miniqa_ams_matrix.txt.gz","rt") as f:
            self.raw=[list(map(float,l.split())) for l in f]
        self.engine=json.loads((ROOT/"ams_runtime/executables.json").read_text())["engine_linux64_gf"]
        self.ids=set();faces=[];section=""
        for line in (ROOT/"original_starter.rad").read_text().splitlines():
            if line.startswith("/"):section=line
            elif line.strip() and not line.startswith(("#","$")):
                if section=="/NODE":self.ids.add(int(line.split()[0]))
                elif section.startswith("/SHELL/"):faces.append(tuple(sorted(int(line[10*k:10*(k+1)]) for k in range(1,5))))
        self.faces=Counter(faces)

    def run_audit(self):
        return audit(self.fresh,self.baseline,self.raw,self.ids,self.faces,self.engine)

    def test_all_matrices_and_every_original_source_value_are_present(self):
        result=self.run_audit()
        self.assertEqual(result["source_history_values_unchanged"],30438)
        self.assertEqual(len(result["epochs"]),3)
        self.assertFalse(result["full_case_qualified"])

    def test_changed_original_history_is_rejected(self):
        self.fresh["channels"]["NO NAME"]["values"][10]+=1e-6
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_executable_or_termination_is_rejected(self):
        self.fresh["meta"]["normal_termination"]=False
        with self.assertRaises(ValueError):self.run_audit()
        self.fresh["meta"]["normal_termination"]=True;self.engine="changed"
        with self.assertRaises(ValueError):self.run_audit()

    def test_missing_node_is_rejected(self):
        self.raw.remove(next(r for r in self.raw if r[0]==0))
        with self.assertRaises(ValueError):self.run_audit()

    def test_missing_original_quad_is_rejected(self):
        self.raw.remove(next(r for r in self.raw if r[0]==2))
        with self.assertRaises(ValueError):self.run_audit()

    def test_omitted_contact_inertia_is_rejected(self):
        self.raw=[r for r in self.raw if r[0]!=3]
        with self.assertRaises(ValueError):self.run_audit()

    def test_changed_mass_or_mode_is_rejected(self):
        node=next(r for r in self.raw if r[0]==0);node[4]*=1.01
        with self.assertRaises(ValueError):self.run_audit()
        node[4]/=1.01;self.raw[0][6]=0.
        with self.assertRaises(ValueError):self.run_audit()

    def test_mixed_epoch_or_nonfinite_data_is_rejected(self):
        self.raw[1][2]=99.
        with self.assertRaises(ValueError):self.run_audit()
        self.raw[1][2]=0.;self.raw[1][4]=float("nan")
        with self.assertRaises(ValueError):self.run_audit()


if __name__=="__main__":unittest.main()
