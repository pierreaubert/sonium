"""Keep all original BOXBEAM channels, source identities and strict budgets."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_boxbeam_source import GOLD, audit, load


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((GOLD / "source_convergence_0p00009375_0p000046875.json").read_text())
        cls.paths = [GOLD / "scale_0p00009375_reference.json.gz", GOLD / "scale_0p000046875_reference.json.gz"]

    def test_all_37_histories_and_ten_failures_are_preserved(self):
        result = audit(self.paths, self.report["source_jobs"])
        self.assertEqual(result["budgets"], self.report["budgets"])
        self.assertEqual(result["passed_histories"], 27)
        self.assertEqual(result["physical_histories"], 37)
        self.assertFalse(result["full_case_qualified"])

    def test_changed_include_and_unpinned_target_are_rejected(self):
        job = copy.deepcopy(self.report["source_jobs"][0]);job["executed_input_sha256"]["qadiags.inc"] = "bad"
        with self.assertRaises(ValueError): load(self.paths[0], job)
        job = copy.deepcopy(self.report["source_jobs"][0]);job["target_timestep"] = .0001
        with self.assertRaises(ValueError): load(self.paths[0], job)

    def test_nonfinite_missing_or_incomplete_histories_are_rejected(self):
        original = json.load(gzip.open(self.paths[0]));name = next(k for k in original["channels"] if k != "TIME STEP")
        for mutation in ["nan", "missing", "short"]:
            doc = copy.deepcopy(original)
            if mutation == "nan": doc["channels"][name]["values"][0] = float("nan")
            elif mutation == "missing": del doc["channels"][name]
            else: doc["time"] = doc["time"][:-1]
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "changed.json";p.write_text(json.dumps(doc))
                with self.assertRaises(ValueError): load(p, self.report["source_jobs"][0])

    def test_changed_original_executable_is_rejected(self):
        doc = json.load(gzip.open(self.paths[0]));doc["meta"]["exe_sha256"]["engine"] = "instrumented"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "changed.json";p.write_text(json.dumps(doc))
            with self.assertRaises(ValueError): load(p, self.report["source_jobs"][0])

    def test_finer_adjacent_pairs_retain_all_three_failures(self):
        for a, b in [("0p000046875", "0p0000234375"), ("0p0000234375", "0p00001171875"),
                ("0p00001171875", "0p000005859375")]:
            report = json.loads((GOLD / f"source_convergence_{a}_{b}.json").read_text())
            paths = [GOLD / f"scale_{n}_reference.json.gz" for n in [a, b]]
            result = audit(paths, report["source_jobs"])
            self.assertEqual(result["budgets"], report["budgets"])
            self.assertEqual(result["passed_histories"], 34)
            self.assertEqual(sum(v > 1. for v in result["budgets"].values()), 3)
            self.assertFalse(result["full_case_qualified"])

    def test_nonadjacent_and_reversed_pairs_are_rejected(self):
        latest = json.loads((GOLD / "source_convergence_0p0000234375_0p00001171875.json").read_text())
        jobs = copy.deepcopy([self.report["source_jobs"][0], latest["source_jobs"][1]])
        with self.assertRaises(ValueError): audit(self.paths, jobs)
        jobs = copy.deepcopy(self.report["source_jobs"])
        jobs[0]["target_timestep"], jobs[1]["target_timestep"] = jobs[1]["target_timestep"], jobs[0]["target_timestep"]
        with self.assertRaises(ValueError): audit(self.paths, jobs)

    def test_latest_source_pair_retains_the_one_remaining_failure(self):
        report = json.loads((GOLD / "source_convergence_0p000005859375_0p0000029296875.json").read_text())
        paths = [GOLD / f"scale_{n}_reference.json.gz" for n in ["0p000005859375", "0p0000029296875"]]
        result = audit(paths, report["source_jobs"])
        self.assertEqual(result["budgets"], report["budgets"])
        self.assertEqual(result["passed_histories"], 36)
        self.assertEqual({n for n,v in result["budgets"].items() if v>1.}, {"NO NAME"})
        self.assertFalse(result["full_case_qualified"])

    def test_completed_finer_source_pair_converges_all_37_without_qualifying_native_case(self):
        report = json.loads((GOLD / "source_convergence_0p0000029296875_0p00000146484375.json").read_text())
        paths = [GOLD / f"scale_{n}_reference.json.gz" for n in ["0p0000029296875", "0p00000146484375"]]
        result = audit(paths, report["source_jobs"])
        self.assertEqual(result["budgets"], report["budgets"])
        self.assertEqual(result["passed_histories"], 37)
        self.assertLess(max(result["budgets"].values()),1.)
        self.assertFalse(result["full_case_qualified"])

    def test_additional_completed_source_level_keeps_all_37_strict_gates(self):
        report=json.loads((GOLD/'source_convergence_0p00000146484375_0p000000732421875.json').read_text())
        paths=[GOLD/f'scale_{n}_reference.json.gz' for n in ['0p00000146484375','0p000000732421875']]
        result=audit(paths,report['source_jobs'])
        self.assertEqual(result['budgets'],report['budgets'])
        self.assertEqual(result['passed_histories'],37)
        self.assertLess(max(result['budgets'].values()),1.)
        self.assertFalse(result['full_case_qualified'])


if __name__ == "__main__": unittest.main()
