"""Preserve full-case scope,independent identities and raw signed work balances."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit_boxbeam_full_work import audit
from diagnose_boxbeam_source import GOLD


class WorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=gzip.decompress((GOLD/"full_work_native_histories.jsonl.gz").read_bytes())
        cls.rows=[json.loads(line) for line in cls.raw.decode().splitlines()]
        cls.job=json.loads((GOLD/"full_work_native_job.json").read_text())

    def evaluate(self,rows=None,job=None):
        raw=self.raw if rows is None else "".join(json.dumps(r)+"\n" for r in rows).encode()
        job=copy.deepcopy(self.job if job is None else job);job["history_sha256"]=hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.jsonl";path.write_bytes(raw)
            return audit(path,job)

    def test_complete_original_scope_and_raw_defects_are_retained(self):
        result=self.evaluate()
        self.assertTrue(result["accounted_work_verified"])
        self.assertEqual((result["physical_histories"],result["work_samples"],result["completed_drifts"]),(37,802,5340))
        self.assertLess(result["recorded_every_step_worst"],1e-11)
        self.assertGreater(result["raw_centered_balance_peak"],1000.)
        self.assertFalse(result["physical_conservation_certified"])
        self.assertFalse(result["full_case_qualified"])

    def test_claimed_zero_balances_cannot_hide_raw_work(self):
        rows=copy.deepcopy(self.rows)
        for field in ["raw_total_balance","centered_total_balance","accounted_total_balance"]:rows[100]["work"][field]=0.
        with self.assertRaises(ValueError):self.evaluate(rows)

    def test_energy_corruption_fails_even_with_consistent_claimed_identities(self):
        rows=copy.deepcopy(self.rows);row=rows[1]
        row["original_histories"]["INTERNAL ENERGY"]+=1.
        for name in ["internal_energy","raw_total_balance","centered_total_balance","accounted_total_balance"]:row["work"][name]+=1.
        with self.assertRaises(ValueError):self.evaluate(rows)

    def test_missing_or_nonfinite_signed_terms_are_rejected(self):
        for group,name in [("shell_work","material_frame"),("shell_work","hourglass_time"),("contact_work","arithmetic")]:
            for kind in ["missing","nan"]:
                rows=copy.deepcopy(self.rows)
                if kind=="missing":del rows[20]["work"][group][name]
                else:rows[20]["work"][group][name]=float("nan")
                with self.subTest(group=group,name=name,kind=kind),self.assertRaises(ValueError):self.evaluate(rows)

    def test_final_physical_drift_must_be_observed(self):
        for name,value in [("time",8.),("cycle",5339)]:
            job=copy.deepcopy(self.job);job["summary"]["work_audit"]["last"][name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):self.evaluate(job=job)

    def test_missing_original_history_cannot_be_replaced_by_work_closure(self):
        rows=copy.deepcopy(self.rows);del rows[0]["original_histories"]["PLASTIC WORK"]
        with self.assertRaises(ValueError):self.evaluate(rows)

    def test_bad_run_controls_and_unverified_termination_are_rejected(self):
        for name,value in [("work_observation",False),("complete",False),("normal_exit",False)]:
            job=copy.deepcopy(self.job);job[name]=value
            with self.subTest(name=name),self.assertRaises(ValueError):self.evaluate(job=job)
        job=copy.deepcopy(self.job);job["summary"]["work_audit"]["worst_relative_accounted_total_balance"]=1e-3
        with self.assertRaises(ValueError):self.evaluate(job=job)

    def test_nonzero_initial_ledger_and_kinetic_corruption_are_rejected(self):
        for kind in ["origin","staggering"]:
            rows=copy.deepcopy(self.rows)
            if kind=="origin":rows[0]["work"]["shell_work"]["physical_hourglass"]=1.
            else:rows[20]["work"]["staggering_energy"]=-1.
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.evaluate(rows)

    def test_accounted_closure_cannot_claim_physical_or_case_certification(self):
        for name in ["physical_work_certified","full_case_qualified"]:
            job=copy.deepcopy(self.job);job["summary"]["work_audit"][name]=True
            with self.subTest(name=name),self.assertRaises(ValueError):self.evaluate(job=job)


if __name__=="__main__":unittest.main()
