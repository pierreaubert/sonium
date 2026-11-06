"""Protect full LAW58 history coverage, completed execution and frozen provenance."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_leak58_histories import CASE, audit, sha
from diagnose_leak_source import DECKS_BY_SCALE, QADIAGS, REFERENCE_STATE, STARTERS

ROOT = Path(__file__).resolve().parents[1]


class FullLaw58HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        physical = ROOT / 'crates/sonium-qa/decks/leak_mat_original/law58'
        original = json.loads((ROOT / 'crates/sonium-qa/goldens/miniqa' / (CASE + '.json')).read_text())
        names = set(original['channels']) - {'TIME STEP'}
        self.jobs = {'runs': []}
        for level, dt in [('coarse', .0005), ('fine', .00025)]:
            root = self.root / level
            (root / 'snapshot').mkdir(parents=True)
            (root / 'native').write_bytes(b'test executable identity')
            (root / 'snapshot/kernel.rs').write_bytes(b'test source identity')
            inputs = {}
            for name in ['RBPLI_0000.rad', 'RBPLI_0001.rad', 'REFSTA_file', 'qadiags.inc']:
                relative = (physical / name).relative_to(ROOT)
                target = root / 'snapshot' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((physical / name).read_bytes())
                inputs[str(relative)] = sha(target)
            history = root / 'history.jsonl'
            history.write_text(''.join(json.dumps(dict(time=t,
                original_histories={n: 0. for n in names}, full_case_qualified=False,
                physical_work_certified=False)) + '\n' for t in [0., 20., 40.]))
            (root / 'output.log').write_text(json.dumps(dict(end=40, nodes=602,
                shells=612, maximum_dt=dt)) + '\nSUCCESS: test completion\n')
            self.jobs['runs'].append(dict(case=CASE, root=str(root), level=level,
                end=40, maximum_dt=dt, physical_histories=36, nodes=602, quads=588,
                triangles=24, complete=True, normal_exit=0, input_sha256=inputs,
                files={'kernel.rs': sha(root/'snapshot/kernel.rs')},
                executable_sha256=sha(root/'native'), history_sha256=sha(history)))
        self.sources = {'runs': []}
        for level, scale in [('coarse', .0140625), ('fine', .00703125)]:
            path = ROOT/'crates/sonium-qa/goldens/miniqa-refined'/CASE/(
                f"scale_{str(scale).replace('.', 'p')}_reference.json.gz")
            h = DECKS_BY_SCALE[scale]
            self.sources['runs'].append(dict(case=CASE, level=level, scale=scale,
                end=40, output_interval=.01, reference_state_sha256=REFERENCE_STATE,
                engine_deck_sha256=h, reference_artifact=str(path), reference_artifact_sha256=sha(path),
                executed_input_sha256={'RBPLI_0000.rad': STARTERS[CASE],
                    'RBPLI_0001.rad': h, 'REFSTA_file': REFERENCE_STATE, 'qadiags.inc': QADIAGS}))

    def test_all_channels_and_failed_comparisons_survive_without_qualification(self):
        result = audit(self.jobs, self.sources)
        self.assertEqual(len(result['comparisons']), 6)
        self.assertTrue(all(len(c['budgets']) == 36 for c in result['comparisons'].values()))
        self.assertFalse(result['all_history_comparisons_pass'])
        self.assertFalse(result['full_case_qualified'])
        self.assertFalse(result['physical_work_certified'])

    def test_failed_execution_or_reduced_mesh_cannot_reuse_complete_history(self):
        for changes in [{'complete': False}, {'normal_exit': 1}, {'end': 1}, {'quads': 587}]:
            with self.subTest(changes=changes):
                jobs = copy.deepcopy(self.jobs)
                jobs['runs'][1].update(changes)
                with self.assertRaises(ValueError): audit(jobs, self.sources)

    def test_changed_native_history_is_rejected(self):
        p = self.root/'fine/history.jsonl'
        p.write_text(p.read_text().replace('20.0', '21.0'))
        with self.assertRaises(ValueError): audit(self.jobs, self.sources)

    def test_changed_frozen_kernel_is_rejected(self):
        (self.root/'fine/snapshot/kernel.rs').write_text('changed')
        with self.assertRaises(ValueError): audit(self.jobs, self.sources)

    def test_original_engine_card_is_required(self):
        job = self.jobs['runs'][1]
        key = next(k for k in job['input_sha256'] if k.endswith('RBPLI_0001.rad'))
        del job['input_sha256'][key]
        with self.assertRaises(ValueError): audit(self.jobs, self.sources)

    def test_source_reference_hash_is_checked(self):
        self.sources['runs'][0]['reference_artifact_sha256'] = 'changed'
        with self.assertRaises(ValueError): audit(self.jobs, self.sources)


if __name__ == '__main__':
    unittest.main()
