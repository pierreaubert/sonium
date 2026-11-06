"""Reject incomplete or substituted LEAK native histories before comparison."""
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_leak_histories import native
from diagnose_qbat_transient import budget


class NativeHistoryTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json"
        self.names = set(json.loads(path.read_text())["channels"]) - {"TIME STEP"}
        self.rows = [dict(time=t, original_histories={name: 0. for name in self.names},
                          full_case_qualified=False, physical_work_certified=False) for t in [0., 20., 40.]]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "native.jsonl"

    def load(self):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        return native(self.path, self.names)

    def test_all_original_channels_are_required(self):
        self.assertEqual(len(self.load()), 36)
        self.rows[1]["original_histories"].pop("NO NAME")
        with self.assertRaises(ValueError): self.load()

    def test_extra_or_renamed_channels_are_rejected(self):
        self.rows[1]["original_histories"]["replacement"] = 0.
        with self.assertRaises(ValueError): self.load()

    def test_incomplete_end_is_rejected(self):
        self.rows[-1]["time"] = 39.99
        with self.assertRaises(ValueError): self.load()

    def test_nonfinite_values_and_repeated_times_are_rejected(self):
        self.rows[1]["original_histories"]["INTERNAL ENERGY"] = float("nan")
        with self.assertRaises(ValueError): self.load()
        self.rows[1]["original_histories"]["INTERNAL ENERGY"] = 0.
        self.rows[1]["time"] = 0.
        with self.assertRaises(ValueError): self.load()

    def test_prior_qualification_claims_are_rejected(self):
        self.rows[1]["physical_work_certified"] = True
        with self.assertRaises(ValueError): self.load()

    def test_exact_union_grid_catches_an_interior_peak(self):
        self.assertGreater(budget(([0., 40.], [0., 0.]),
                                  ([0., 20., 40.], [0., 1., 0.]), .01), 99.999)


if __name__ == "__main__": unittest.main()
