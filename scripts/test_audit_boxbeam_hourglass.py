"""Negative checks for complete original BOXBEAM hourglass observations."""
import copy
import gzip
from pathlib import Path
import unittest

from audit_boxbeam_hourglass import controls


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam/hourglass_runtime/chvis.txt.gz"
        cls.rows = [list(map(float, line.split())) for line in gzip.decompress(p.read_bytes()).decode().splitlines()]
        cls.proof = dict(source_history_values_unchanged=30438, epochs=[{}, {}, {}])

    def test_every_original_shell_and_epoch_is_retained(self):
        result = controls(self.proof, self.rows)
        self.assertEqual(len(result), 2691)
        self.assertEqual({c["element"] for c in result}, set(range(1, 898)))
        self.assertTrue(any(v != 0. for c in result for row in c["forces"] for v in row))

    def test_missing_and_duplicate_rows_are_rejected(self):
        with self.assertRaises(ValueError): controls(self.proof, self.rows[:-1])
        rows = copy.deepcopy(self.rows); rows[1] = rows[0]
        with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_nonfinite_and_truncated_records_are_rejected(self):
        for value in [float("nan"), float("inf")]:
            rows = copy.deepcopy(self.rows);rows[0][12] = value
            with self.assertRaises(ValueError): controls(self.proof, rows)
        rows = copy.deepcopy(self.rows);rows[0] = rows[0][:-1]
        with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_changed_branch_and_onefile_rotational_default_are_rejected(self):
        rows = copy.deepcopy(self.rows);rows[0][5] = 2.
        with self.assertRaises(ValueError): controls(self.proof, rows)
        rows = copy.deepcopy(self.rows);rows[0][23] = 1e-5
        with self.assertRaises(ValueError): controls(self.proof, rows)

    def test_missing_full_source_history_proof_is_rejected(self):
        with self.assertRaises(ValueError): controls(dict(source_history_values_unchanged=30437, epochs=[{}, {}, {}]), self.rows)


if __name__ == "__main__": unittest.main()
