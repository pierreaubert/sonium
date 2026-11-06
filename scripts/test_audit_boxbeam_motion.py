"""Require all physical motion phases and original rotational AMS controls."""
import gzip
import json
from pathlib import Path
import unittest

from audit_boxbeam_motion import controls

GOLD = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=json.load(gzip.open(GOLD / "ams_runtime_source.json.gz"))
        for epoch in cls.runtime["epochs"]:epoch["physical"]={int(k):v for k,v in epoch["physical"].items()}
        cls.rows=[list(map(float,line.split())) for line in gzip.decompress((GOLD / "motion_runtime/motion.txt.gz").read_bytes()).decode().splitlines()]

    def test_all_original_nodes_and_scaled_states_are_retained(self):
        epochs=controls(self.runtime,self.rows)
        self.assertEqual(sum(len(e["nodes"]) for e in epochs),6853)
        self.assertEqual(sum(n["inertia"]!=n["new_inertia"] for e in epochs for n in e["nodes"].values()),1989)
        expected=json.load(gzip.open(GOLD / "motion_runtime_source.json.gz"))["epochs"]
        self.assertEqual(json.loads(json.dumps(epochs)),expected)

    def test_missing_duplicate_and_misaligned_epochs_are_rejected(self):
        with self.assertRaises(ValueError):controls(self.runtime,self.rows[:-1])
        for kind in ["duplicate","epoch"]:
            rows=self.rows.copy();i=next(i for i,r in enumerate(rows) if r[0]==2)
            rows[i]=rows[i].copy()
            if kind=="duplicate":rows[i+1]=rows[i]
            else:rows[i][1]+=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):controls(self.runtime,rows)

    def test_changed_ams_controls_or_mass_are_rejected(self):
        for tag,index,value in [(6,6,.00075),(6,7,.91),(-1,6,1e-6),(0,3,1.)]:
            rows=self.rows.copy();i=next(i for i,r in enumerate(rows) if r[0]==tag);rows[i]=rows[i].copy();rows[i][index]=value
            with self.subTest(tag=tag,index=index),self.assertRaises(ValueError):controls(self.runtime,rows)

    def test_nonfinite_state_and_corrupted_velocity_kick_are_rejected(self):
        for tag,index,value in [(0,10,float("nan")),(4,4,-1.),(5,7,-1.),(3,9,1.)]:
            rows=self.rows.copy();i=next(i for i,r in enumerate(rows) if r[0]==tag);rows[i]=rows[i].copy();rows[i][index]=value
            with self.subTest(tag=tag,index=index),self.assertRaises(ValueError):controls(self.runtime,rows)

    def test_full_source_history_proof_is_required(self):
        with self.assertRaises(ValueError):controls(dict(self.runtime,source_history_values_unchanged=30437),self.rows)


if __name__ == "__main__":unittest.main()
