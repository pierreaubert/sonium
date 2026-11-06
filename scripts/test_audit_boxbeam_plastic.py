"""Reject incomplete or physically altered original plastic-work controls."""
import copy
import gzip
import json
import unittest

from audit_boxbeam_plastic import GOLD, controls


class PlasticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=json.load(gzip.open(GOLD/"ams_runtime_source.json.gz"))
        cls.material=json.load(gzip.open(GOLD/"material_runtime_source.json.gz"))
        cls.rows=[list(map(float,line.split())) for line in gzip.decompress((GOLD/"plastic_runtime/plastic.txt.gz").read_bytes()).decode().splitlines()]

    def test_all_original_plastic_updates_are_retained(self):
        result=controls(self.runtime,self.material,self.rows)
        expected=json.load(gzip.open(GOLD/"plastic_runtime_source.json.gz"))["controls"]
        self.assertEqual(result,expected)
        self.assertEqual(len(result),5382)
        self.assertEqual(sum(r["new_work"]>r["old_work"] for r in result),1317)

    def test_missing_duplicate_and_changed_epoch_are_rejected(self):
        with self.assertRaises(ValueError):controls(self.runtime,self.material,self.rows[:-1])
        for kind in ["duplicate","epoch"]:
            rows=self.rows.copy();rows[0]=rows[0].copy()
            if kind=="duplicate":rows[0]=rows[1]
            else:rows[0][1]=999
            with self.subTest(kind=kind),self.assertRaises(ValueError):controls(self.runtime,self.material,rows)

    def test_nonfinite_negative_and_disabled_work_are_rejected(self):
        for index,value in [(4,float("nan")),(4,-1.),(3,0.)]:
            rows=self.rows.copy();rows[0]=rows[0].copy();rows[0][index]=value
            with self.subTest(index=index),self.assertRaises(ValueError):controls(self.runtime,self.material,rows)

    def test_changed_geometry_and_decreasing_work_are_rejected(self):
        for kind in ["area","thickness","work"]:
            rows=self.rows.copy()
            old={(r[1],r[2]):r[4] for r in rows if r[0]==0}
            i=next(i for i,r in enumerate(rows) if r[0]==1 and old[r[1],r[2]]>0)
            rows[i]=rows[i].copy()
            if kind=="work":rows[i][4]=0.
            else:rows[i][5 if kind=="area" else 6]*=1.01
            with self.subTest(kind=kind),self.assertRaises(ValueError):controls(self.runtime,self.material,rows)

    def test_full_original_history_and_material_identity_are_required(self):
        with self.assertRaises(ValueError):controls(dict(self.runtime,source_history_values_unchanged=30437),self.material,self.rows)
        material=copy.deepcopy(self.material);material["controls"][0]["element"]=999
        with self.assertRaises(ValueError):controls(self.runtime,material,self.rows)


if __name__=="__main__":unittest.main()
