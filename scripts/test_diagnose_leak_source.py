"""Reject incomplete or physically changed original folded-bag reference evidence."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_leak_source import STARTERS, load


class OriginalBagEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name) / "reference.json"
        root = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined"
        self.fixtures = []
        for case in STARTERS:
            directory = root / case
            doc = json.loads(gzip.decompress((directory / "coarse_reference.json.gz").read_bytes()))
            job = json.loads((directory / "reference_provenance.json").read_text())["runs"][0]
            self.fixtures.append((doc, job))

    def read(self, doc, job):
        self.path.write_text(json.dumps(doc))
        return load(self.path, job)

    def test_complete_original_refinements_cover_every_physical_history(self):
        for doc, job in self.fixtures:
            self.assertEqual(len(self.read(doc, job)), 36)

    def test_abnormal_termination_and_changed_original_executable_are_rejected(self):
        for doc, job in self.fixtures:
            for field in ("normal_termination", "engine"):
                changed = copy.deepcopy(doc)
                if field == "engine":
                    changed["meta"]["exe_sha256"]["engine"] = "0" * 64
                else:
                    changed["meta"]["normal_termination"] = False
                with self.assertRaises(ValueError):
                    self.read(changed, job)

    def test_changed_starter_reference_state_or_include_file_are_rejected(self):
        for doc, job in self.fixtures:
            changed = copy.deepcopy(doc)
            changed["meta"]["deck_sha256"]["starter"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "physical starter"):
                self.read(changed, job)
            for name in ("REFSTA_file", "qadiags.inc"):
                changed_job = copy.deepcopy(job)
                changed_job["executed_input_sha256"][name] = "0" * 64
                with self.assertRaisesRegex(ValueError, "input identities"):
                    self.read(doc, changed_job)

    def test_missing_renamed_nonfinite_or_truncated_histories_are_rejected(self):
        for doc, job in self.fixtures:
            for mutation in ("missing", "renamed", "nonfinite", "short"):
                changed = copy.deepcopy(doc)
                if mutation == "missing":
                    del changed["channels"]["PLASTIC WORK"]
                elif mutation == "renamed":
                    changed["channels"]["different"] = changed["channels"].pop("PLASTIC WORK")
                elif mutation == "nonfinite":
                    changed["channels"]["PLASTIC WORK"]["values"][1] = float("nan")
                else:
                    changed["time"][-1] = 39.
                with self.assertRaises(ValueError):
                    self.read(changed, job)


if __name__ == "__main__":
    unittest.main()
