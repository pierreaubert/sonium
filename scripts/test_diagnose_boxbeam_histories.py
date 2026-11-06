"""Require every physical channel, original input identity and full duration."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_boxbeam_histories import ENGINE, INCLUDE, STARTER, baseline, native, temporal


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=baseline()
        times=next(iter(cls.reference.values()))[0]
        cls.rows=[dict(time=t,original_histories={n:v[1][i] for n,v in cls.reference.items()}) for i,t in enumerate(times)]
        cls.job=dict(case="AMS/boxbeam",end=8.01,factor=.67,physical_histories=37,complete=True,normal_exit=0,
            full_case_qualified=False,target=.0015,maximum_dt=.0015,native_tolerance=1e-11,
            executed_input_sha256={"BOXBEAM_0000.rad":STARTER,"BOXBEAM_0001.rad":ENGINE,"qadiags.inc":INCLUDE},
            summary=dict(samples=801,physical_histories=37,time=8.01))

    def load_rows(self,rows,job=None):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.jsonl";raw="".join(json.dumps(r)+"\n" for r in rows).encode();path.write_bytes(raw)
            job=copy.deepcopy(self.job if job is None else job);job["history_sha256"]=hashlib.sha256(raw).hexdigest()
            return native(path,job,self.reference)

    def test_complete_original_channel_set_is_retained(self):
        self.assertEqual(self.load_rows(self.rows),self.reference)

    def test_incomplete_or_failed_runs_are_rejected(self):
        for key,value in [("complete",False),("normal_exit",1),("end",8.),("factor",.9),("target",0.),("native_tolerance",float("nan"))]:
            job=copy.deepcopy(self.job);job[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.load_rows(self.rows,job)

    def test_changed_physical_inputs_are_rejected(self):
        for name in self.job["executed_input_sha256"]:
            job=copy.deepcopy(self.job);job["executed_input_sha256"][name]="changed"
            with self.subTest(name=name),self.assertRaises(ValueError):self.load_rows(self.rows,job)

    def test_missing_nonfinite_or_truncated_histories_are_rejected(self):
        name=next(iter(self.reference))
        for kind in ["missing","nan","short","time"]:
            rows=copy.deepcopy(self.rows)
            if kind=="missing":del rows[0]["original_histories"][name]
            elif kind=="nan":rows[0]["original_histories"][name]=float("nan")
            elif kind=="short":rows.pop()
            else:rows[-1]["time"]=7.99
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.load_rows(rows)

    def test_changed_artifact_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.jsonl";path.write_text("{}\n")
            job=dict(self.job,history_sha256="changed")
            with self.assertRaises(ValueError):native(path,job,self.reference)

    def test_temporal_comparison_requires_fixed_ams_controls(self):
        coarse=dict(self.job,level="coarse");fine=dict(self.job,level="fine",maximum_dt=.00075)
        for key,value in [("target",.00075),("factor",.9),("native_tolerance",1e-8),("maximum_dt",.0007)]:
            changed=dict(fine,**{key:value})
            with self.subTest(key=key),self.assertRaises(ValueError):temporal([Path("unused")]*2,[coarse,changed])

    def test_identical_full_histories_pass_temporal_without_qualifying_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.jsonl";raw="".join(json.dumps(r)+"\n" for r in self.rows).encode();path.write_bytes(raw)
            job=dict(self.job,history_sha256=hashlib.sha256(raw).hexdigest())
            result=temporal([path,path],[dict(job,level="coarse"),dict(job,level="fine",maximum_dt=.00075)])
            self.assertEqual(result["passed_histories"],37)
            self.assertEqual(set(result["budgets"].values()),{0.})
            self.assertFalse(result["full_case_qualified"])


if __name__=="__main__":unittest.main()
