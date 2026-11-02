"""Reject incomplete, altered-identity and corrupted HA8 diagnostic histories."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_type25_hexa import (source, native, compare, STARTER, ENGINE, NODES, BRICKS,
                                  NODE_FIELDS, BRICK_FIELDS)


class DiagnosticValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"source.json"
        self.rows = [dict(time=t, nodes={n: {f: 1. for f in NODE_FIELDS} for n in NODES},
                          elements={n: {f: 1. for f in BRICK_FIELDS} for n in BRICKS},
                          global_values=[1., 1.]) for t in [0., 2.5, 5.]]
        self.data = dict(meta=dict(normal_termination=True, original_sha256=STARTER,
                                  executables=dict(engine=ENGINE), end_time=5., dt=2.5), samples=self.rows)

    def write_source(self, data):
        self.path.write_text(json.dumps(data))
        return source(self.path)

    def test_finite_original_coverage_and_single_history_perturbation(self):
        a = self.write_source(self.data)
        changed = copy.deepcopy(self.data)
        changed["samples"][1]["nodes"]["13"]["DZ"] += 1.
        b = self.write_source(changed)
        result = compare(a,b,.01)
        self.assertEqual(result["physical_histories"],56)
        self.assertEqual(result["passed_histories"],55)
        self.assertGreater(result["budgets"]["nodes/13/DZ"],1.)

    def test_full_original_default_histories_required_and_strict(self):
        data = copy.deepcopy(self.data)
        data["meta"]["default_history_variables"] = {"interface_1": list(range(1,7)), "rigid_body_2": list(range(1,10))}
        for row in data["samples"]:
            row["interface_history"] = [1.]*6
            row["rigid_history"] = [1.]*9
            row["global_values"] = [1.]*9
        self.path.write_text(json.dumps(data)); a=source(self.path, True)
        self.assertEqual(len(a),72)
        data["samples"][1]["interface_history"][2] += 1.
        self.path.write_text(json.dumps(data)); b=source(self.path, True)
        self.assertEqual(compare(a,b,.01)["passed_histories"],71)
        data["samples"][1]["rigid_history"].pop()
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):source(self.path, True)
        self.path.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):source(self.path, True)

    def test_source_identity_and_termination_required(self):
        for field, value in [("normal_termination",False),("original_sha256","changed"),("end_time",1.)]:
            bad = copy.deepcopy(self.data);bad["meta"][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError): self.write_source(bad)
        bad = copy.deepcopy(self.data);bad["meta"]["executables"]["engine"]="changed"
        with self.assertRaises(ValueError): self.write_source(bad)

    def test_incomplete_grid_coverage_and_nonfinite_rejected(self):
        bad_cases=[]
        bad=copy.deepcopy(self.data);bad["samples"].pop();bad_cases.append(bad)
        bad=copy.deepcopy(self.data);bad["samples"][1]["time"]=0.;bad_cases.append(bad)
        bad=copy.deepcopy(self.data);bad["samples"][1]["nodes"].pop("13");bad_cases.append(bad)
        bad=copy.deepcopy(self.data);bad["samples"][1]["elements"]["81"]["DENS"]=float("nan");bad_cases.append(bad)
        for bad in bad_cases:
            with self.assertRaises(ValueError): self.write_source(bad)

    def test_native_requires_complete_records_case_cycles_and_endpoint(self):
        rows=copy.deepcopy(self.rows)
        for i,row in enumerate(rows):
            row.update(case="INTERF/INT_25/hexa8",end=5.,dt=2.5,cycle=i,internal_energy=1.,kinetic=1.)
        raw="".join(json.dumps(row)+"\n" for row in rows)
        self.path.write_text(raw);self.assertEqual(len(native(self.path)),56)
        self.path.write_text(raw.rstrip())
        with self.assertRaises(ValueError):native(self.path)
        for field,value in [("case","changed"),("end",1.),("cycle",8),("dt",1.)]:
            bad=copy.deepcopy(rows);bad[1][field]=value
            self.path.write_text("".join(json.dumps(row)+"\n" for row in bad))
            with self.subTest(field=field), self.assertRaises(ValueError):native(self.path)


if __name__ == "__main__":
    unittest.main()
