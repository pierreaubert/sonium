"""Reject incomplete or weakened source evidence before any native launch."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from watch_type25_full_matrix import (
    CONTROLS, ENGINE, NAMES, PHYSICAL, run, validate_source_report, verify_cache_metadata,
)


class SourcePrerequisiteTests(unittest.TestCase):
    def setUp(self):
        self.directories = [Path('coarse'), Path('fine')]
        self.report = dict(complete=True, normal_exit=0, source_variant_has_converged=True,
                           end=5., source_response_drives_native_motion=False,
                           full_case_qualified=False, physical_work_certified=False,
                           coarse='coarse', fine='fine', comparison=dict(
                               physical_histories=72, passed_histories=72,
                               relative_tolerance=.01, absolute_rms_tolerance=1e-8,
                               budgets=dict.fromkeys(NAMES, .5)), source_jobs=[])
        for cap, damage in CONTROLS:
            self.report['source_jobs'].append(dict(complete=True, normal_exit=0, end=5.,
                maximum_dt=cap, damage_increment_limit=damage, executable_sha256=ENGINE,
                physical_original_sha256=PHYSICAL, source_engine_code_is_unmodified=False))

    def check(self, report):
        validate_source_report(report, self.directories)

    def test_complete_pinned_source_pair_is_admitted(self):
        self.check(self.report)

    def test_prefix_failed_or_inherited_qualification_is_rejected(self):
        for key, value in [('complete', False), ('normal_exit', False), ('normal_exit', 1),
                           ('end', 1.1), ('source_variant_has_converged', False),
                           ('source_response_drives_native_motion', True),
                           ('full_case_qualified', True), ('physical_work_certified', True),
                           ('fine', 'old-damaged-fine')]:
            broken = copy.deepcopy(self.report)
            broken[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.check(broken)

    def test_missing_failed_nonfinite_or_boolean_history_is_rejected(self):
        for value in [1.001, -1., float('nan'), float('inf'), True]:
            broken = copy.deepcopy(self.report)
            broken['comparison']['budgets'][NAMES[0]] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check(broken)
        broken = copy.deepcopy(self.report)
        del broken['comparison']['budgets'][NAMES[0]]
        with self.assertRaises(ValueError):
            self.check(broken)

    def test_changed_comparison_limits_are_rejected(self):
        for key, value in [('relative_tolerance', .1), ('absolute_rms_tolerance', 1e-6),
                           ('passed_histories', 71), ('physical_histories', 71)]:
            broken = copy.deepcopy(self.report)
            broken['comparison'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(broken)

    def test_failed_source_report_never_starts_native_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'scripts').mkdir()
            (root/'native').write_bytes(b'not executed')
            report = copy.deepcopy(self.report)
            report['normal_exit'] = 1
            (root/'report.json').write_text(json.dumps(report))
            args = SimpleNamespace(output=root/'output', sources=root,
                executable=root/'native', source_report=root/'report.json',
                coarse=Path('coarse'), fine=Path('fine'))
            with patch('watch_type25_full_matrix.subprocess.Popen') as launch:
                with self.assertRaises(ValueError):
                    run(args)
                launch.assert_not_called()
            status = json.loads((root/'output/watch.json').read_text())
            self.assertTrue(status['complete'])
            self.assertFalse(status['native_runs_started'])
            self.assertFalse(status['full_case_qualified'])

    def test_missing_executed_epoch_or_changed_cache_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'reference.meta.json').write_text(json.dumps(dict(rows=10, cache_sha256='pin')))
            job = dict(retained_epochs=10, epochs=10, engine_cycles=10, cache_sha256='pin')
            verify_cache_metadata(root, job, source=True)
            verify_cache_metadata(root, job, source=False)
            for key, value in [('retained_epochs', 9), ('engine_cycles', 9), ('cache_sha256', 'other')]:
                broken = dict(job, **{key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify_cache_metadata(root, broken, source=True)

    def test_changed_controller_input_or_engine_is_rejected(self):
        for key, value in [('maximum_dt', 1e-5), ('damage_increment_limit', None),
                           ('executable_sha256', 'changed'), ('physical_original_sha256', 'changed'),
                           ('source_engine_code_is_unmodified', True), ('normal_exit', True)]:
            broken = copy.deepcopy(self.report)
            broken['source_jobs'][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(broken)


if __name__ == '__main__':
    unittest.main()
