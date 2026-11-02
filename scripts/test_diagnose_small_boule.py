"""Reject invalid reference evidence even when its history reaches the end."""
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_small_boule import CASES, load


class ReferenceEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name) / "reference.json"
        root = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined"
        self.references = {}
        for case, (identity, _) in CASES.items():
            name = "deep_fine_reference.json.gz" if case == "original" else "fine_reference.json.gz"
            self.references[case] = json.loads(gzip.decompress((root / identity / name).read_bytes()))

    def read(self, data, case):
        self.path.write_text(json.dumps(data))
        return load(self.path, True, case)

    def test_full_retained_references_are_admitted(self):
        for case, data in self.references.items():
            with self.subTest(case=case):
                self.assertEqual(len(self.read(data, case)), CASES[case][1])

    def test_failed_or_unknown_termination_is_rejected(self):
        for case, reference in self.references.items():
            for status in (False, None, "true"):
                with self.subTest(case=case, status=status):
                    data = copy.deepcopy(reference)
                    data["meta"]["normal_termination"] = status
                    with self.assertRaisesRegex(ValueError, "normal termination"):
                        self.read(data, case)

    def test_changed_physical_starter_is_rejected(self):
        for case, reference in self.references.items():
            with self.subTest(case=case):
                data = copy.deepcopy(reference)
                data["meta"]["deck_sha256"]["starter"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "physical starter changed"):
                    self.read(data, case)

    def test_other_small_boule_variant_is_rejected(self):
        for case, data in self.references.items():
            with self.subTest(case=case):
                other = "igsti" if case == "original" else "original"
                with self.assertRaisesRegex(ValueError, "Unrelated reference case"):
                    self.read(data, other)

    def test_nested_case_requires_its_own_topology_duration_and_complete_histories(self):
        reference = self.references["dtmin"]
        native = dict(case=reference["case"],nodes=109,shells=72,end=.0025,
                      time=reference["time"],channels={k:v["values"] for k,v in reference["channels"].items()})
        self.path.write_text(json.dumps(native))
        self.assertEqual(len(load(self.path,False,"dtmin")),70)
        for field,value in [("nodes",149),("shells",113),("end",.13)]:
            changed=copy.deepcopy(native);changed[field]=value
            self.path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,"spatial/time"):
                load(self.path,False,"dtmin")
        changed=copy.deepcopy(native);changed["channels"].pop("PLASTIC WORK")
        self.path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,"coverage changed"):
            load(self.path,False,"dtmin")
        changed=copy.deepcopy(reference);changed["time"][-1]-=1e-6
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            self.read(changed,"dtmin")


if __name__ == "__main__":
    unittest.main()
