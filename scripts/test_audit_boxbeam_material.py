"""Reject incomplete, altered, or nonphysical original BOXBEAM material controls."""
import gzip
from pathlib import Path
import unittest

from audit_boxbeam_material import controls


class MaterialAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/material_runtime/material.txt.gz"
        cls.rows = [list(map(float, line.split())) for line in gzip.decompress(p.read_bytes()).decode().splitlines()]
        cls.proof = dict(source_history_values_unchanged=30438)

    def test_all_original_points_and_epochs_are_retained(self):
        result = controls(self.proof, self.rows)
        self.assertEqual(len(result), 5382)
        self.assertEqual({c["element"] for c in result}, set(range(1, 898)))
        self.assertEqual(sum(p["plastic"] > 0. for c in result for p in c["new"]["points"]), 13625)

    def test_duplicate_and_missing_records_are_rejected(self):
        with self.assertRaises(ValueError): controls(self.proof, self.rows[:-1])
        rows = self.rows.copy();rows[1] = rows[0]
        with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_changed_flags_or_material_cap_are_rejected(self):
        rows = self.rows.copy();rows[0] = rows[0].copy();rows[0][4] = 1.
        with self.assertRaises(ValueError): controls(self.proof, rows)
        rows = self.rows.copy();i = next(i for i, r in enumerate(rows) if r[0] == 4)
        rows[i] = rows[i].copy();rows[i][12] = 1e30
        with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_negative_plastic_strain_and_nonfinite_state_are_rejected(self):
        for value in [-1., float("nan"), float("inf")]:
            rows = self.rows.copy();i = next(i for i, r in enumerate(rows) if r[0] == 2)
            rows[i] = rows[i].copy();rows[i][10] = value
            with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_missing_full_original_history_proof_is_rejected(self):
        with self.assertRaises(ValueError): controls({}, self.rows)


if __name__ == "__main__": unittest.main()
