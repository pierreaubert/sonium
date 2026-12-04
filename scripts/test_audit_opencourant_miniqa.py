"""Coverage inventory must not promote harvested data to solver evidence."""
import os
import json

from qa_targets import targets
from pathlib import Path
import tempfile
import tomllib
import unittest

from audit_opencourant_miniqa import audit, scope


class MiniqaAuditTests(unittest.TestCase):
    def test_disabled_and_unharvested_cases_are_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            miniqa = root / "miniqa"
            qa = root / "qa"
            (qa / "bin").mkdir(parents=True)
            for case in ("NEW/unknown", "SOLIDES/inibri_stress"):
                data = miniqa / case / "data"
                data.mkdir(parents=True)
                (data / "input_0000.rad").write_text("/BEGIN\n/MAT/LAW36/1\n/END\n")
                (data / "test_files.json").write_text(json.dumps({"enabled": 0}))
            golden = qa / "goldens/miniqa/NEW/unknown.json"
            golden.parent.mkdir(parents=True)
            golden.write_text(json.dumps({"case": "NEW/unknown", "meta": {"normal_termination": True}}))
            (qa / "bin/mention.rs").write_text('// NEW/unknown is a harvested reference only.\n')
            rows = {r["case"]: r for r in audit(miniqa, qa)}
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows["NEW/unknown"]["native_coverage"], "native-parity-not-established")
            self.assertTrue(rows["NEW/unknown"]["golden_present"])
            self.assertEqual(rows["NEW/unknown"]["source_mentions"], ["bin/mention.rs"])
            self.assertEqual(rows["SOLIDES/inibri_stress"]["enabled"], 0)
            self.assertFalse(rows["SOLIDES/inibri_stress"]["golden_present"])
            self.assertEqual(rows["SOLIDES/inibri_stress"]["native_coverage"], "integrity-only")

    def test_fixed_native_scope_is_retained(self):
        qa = Path(__file__).resolve().parents[1] / "crates/sonium-qa"
        scope = json.loads((qa / "miniqa-native-scope.json").read_text())["cases"]
        self.assertEqual(len(scope), 49)
        self.assertEqual(len(set(scope)), 49)
        self.assertIn("RESSORT/couple", scope)
        inventory = json.loads((qa / "miniqa-coverage.json").read_text())
        self.assertTrue(set(scope) <= {row["case"] for row in inventory["cases"]})

    def test_empty_root_is_not_reported_as_complete_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audit(Path(tmp), Path(tmp))

    def test_every_implemented_original_case_is_runnable_from_the_manifest(self):
        qa = Path(__file__).resolve().parents[1] / 'crates/sonium-qa'
        original = set(json.loads((qa/'miniqa-native-scope.json').read_text())['cases'])
        inventory = json.loads((qa/'miniqa-coverage.json').read_text())['cases']
        binaries = {os.path.relpath(t['directory'] / t['path'], qa): t
                    for t in targets().values()}
        manifest = tomllib.loads((qa/'validation-manifest.toml').read_text())['case']
        for row in inventory:
            if (row['case'] not in original or row['native_coverage'] not in {
                    'spatial-parity-implemented', 'original-constrained-parity-implemented'}):
                continue
            with self.subTest(case=row['case']):
                self.assertIn(row['reviewed_entry'], binaries)
                target = binaries[row['reviewed_entry']]
                binary = target['name']
                entries = [case for case in manifest
                           if case.get('crate') == target['package'] and case.get('bin') == binary]
                self.assertEqual(len(entries), 1, f'{binary} needs one runnable manifest entry')
                self.assertIn('qa-binaries', entries[0]['features'])
                self.assertTrue(entries[0]['reference_checksum'])

    def test_corrected_source_baselines_are_explicit_full_case_entries(self):
        for case in ['SMOKE_TEST', 'LOIS/LOI38/DMAFNLIN/input_44/isolid_1']:
            with self.subTest(case=case):
                status, entry, note = scope(case)
                self.assertEqual(status, 'spatial-parity-implemented')
                self.assertTrue(entry.startswith('bin/fem_opencourant_'))
                self.assertIn('corrected source baseline', note.lower())
                self.assertIn('original', note.lower())
                self.assertIn('reference_adoption.json', note)


if __name__ == "__main__":
    unittest.main()
