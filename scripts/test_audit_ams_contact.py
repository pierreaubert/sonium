"""Reject changed or incomplete original contact-inertia/matrix evidence."""
import copy
import gzip
import json
from pathlib import Path
import unittest

from audit_ams_contact import controls

GOLD = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


class ContactAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = json.load(gzip.open(GOLD / "ams_runtime_source.json.gz"))
        for e in cls.runtime["epochs"]:
            e["positions"] = {int(n): v for n, v in e["positions"].items()}
        cls.rows = [list(map(float, line.split())) for line in gzip.decompress(
            (GOLD / "contact_mass_runtime/contact.txt.gz").read_bytes()).decode().splitlines()]

    def test_all_original_mass_couplings_are_joined(self):
        actual = controls(self.runtime, self.rows)
        self.assertEqual(len(actual), 35)
        self.assertEqual(sum(c["count"] for c in actual), 140)
        self.assertEqual({c["selected"] for c in actual}, {5, 6})
        self.assertEqual(actual, json.load(gzip.open(GOLD / "contact_mass_runtime_source.json.gz"))["controls"])

    def test_missing_or_nonfinite_entries_are_rejected(self):
        with self.assertRaises(ValueError): controls(self.runtime, self.rows[:-1])
        for replacement in [[], [float("nan")]*22]:
            rows = self.rows.copy();rows[0] = replacement
            with self.assertRaises(ValueError): controls(self.runtime, rows)

    def test_changed_branch_target_or_connectivity_is_rejected(self):
        for index, value in [(8, 0.), (17, .00075), (4, 451.), (3, 10000.)]:
            rows = self.rows.copy();rows[0] = rows[0].copy();rows[0][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError): controls(self.runtime, rows)

    def test_emitted_mass_must_match_complete_original_matrix(self):
        rows = self.rows.copy();i = next(i for i, r in enumerate(rows) if r[0] == 1)
        rows[i] = rows[i].copy();rows[i][5] *= 2.
        with self.assertRaises(ValueError): controls(self.runtime, rows)
        runtime = copy.deepcopy(self.runtime);runtime["epochs"][0]["couplings"].pop()
        with self.assertRaises(ValueError): controls(runtime, self.rows)

    def test_unchanged_full_source_history_proof_is_required(self):
        runtime = dict(self.runtime, source_history_values_unchanged=30437)
        with self.assertRaises(ValueError): controls(runtime, self.rows)


if __name__ == "__main__": unittest.main()
