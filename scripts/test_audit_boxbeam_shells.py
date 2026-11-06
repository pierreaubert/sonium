"""Keep complete original shell inputs, identities and source-history proof."""
import copy
import gzip
import json
from pathlib import Path
import unittest

from audit_boxbeam_shells import controls

GOLD = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


class ShellAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.material = json.load(gzip.open(GOLD / "material_runtime_source.json.gz"))
        cls.rows = [list(map(float, line.split())) for line in gzip.decompress(
            (GOLD / "shell_runtime/shell.txt.gz").read_bytes()).decode().splitlines()]
        # The identity set is the full original physical model, not source offsets.
        fixture = json.load(gzip.open(GOLD / "shell_runtime_source.json.gz"))
        cls.runtime = dict(source_history_values_unchanged=30438, epochs=[dict(
            positions={node: [] for c in fixture["controls"] for node in c["nodes"]})])

    def test_every_original_shell_and_epoch_is_retained(self):
        result = controls(self.runtime, self.material, self.rows)
        self.assertEqual(len(result), 5382)
        self.assertEqual(len({(c["cycle"], c["element"]) for c in result}), 5382)
        self.assertEqual(result, json.load(gzip.open(GOLD / "shell_runtime_source.json.gz"))["controls"])

    def test_missing_duplicate_or_nonfinite_observations_are_rejected(self):
        with self.assertRaises(ValueError): controls(self.runtime, self.material, self.rows[:-1])
        for mutation in ["duplicate", "nan", "flag", "node", "negative_mass", "area"]:
            rows = self.rows.copy();rows[0] = rows[0].copy()
            if mutation == "duplicate": rows[1] = rows[0]
            elif mutation == "nan": rows[0][18] = float("nan")
            elif mutation == "flag": rows[0][4] = 4.
            elif mutation == "node": rows[0][14] = rows[0][15]
            elif mutation == "negative_mass": rows[0][13] = -1.
            else:
                i = next(i for i, r in enumerate(rows) if r[0] == 1)
                rows[i] = rows[i].copy();rows[i][17] *= 2.
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                controls(self.runtime, self.material, rows)

    def test_material_identity_and_full_history_proof_are_required(self):
        material = copy.deepcopy(self.material);material["controls"][1] = material["controls"][0]
        with self.assertRaises(ValueError): controls(self.runtime, material, self.rows)
        runtime = dict(self.runtime, source_history_values_unchanged=30437)
        with self.assertRaises(ValueError): controls(runtime, self.material, self.rows)


if __name__ == "__main__": unittest.main()
