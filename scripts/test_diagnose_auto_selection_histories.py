"""Reject invalid evidence before comparing all175 native physical histories."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import diagnose_auto_selection_histories as audit


class Histories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = audit.source(audit.REFERENCE)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        executable = self.root/'native'
        executable.write_bytes(b'test fixture only; never executed')
        names = ['Cargo.lock', 'Cargo.toml', 'crates/sonium-qa/Cargo.toml',
                 'crates/sonium-qa/examples/miniqa_auto_selection_dynamics.rs',
                 'crates/sonium-qa/bin/support/auto_selection_dynamics.rs',
                 'crates/sonium-qa/bin/support/auto_selection_history.rs',
                 'crates/sonium-qa/bin/support/auto_selection_work.rs']
        hashes = {}
        for name in names:
            p = self.root/'snapshot'/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('synthetic audit fixture\n')
            hashes[name] = audit.sha(p)
        self.rows = [dict(time=t, cycle=i, dt=.0075,
                          final_force_epoch=i == 2,
                          channels=dict.fromkeys(self.reference, 0.))
                     for i, t in enumerate([0., .0075, .015])]
        self.summary = dict(time=.015, nodes=786, shells=322, springs=7,
                            physical_histories=175, physical_input_only=True,
                            source_response_drives_motion=False, force_epochs=3,
                            steps=2, maximum_dt=.0075, target=1.875e-8,
                            factor=.7, output_interval=.0075, samples=3,
                            maximum_executed_dt=.0075, active_cap_steps=2,
                            work_audit=dict(epochs=3, peak_external=1.,
                                            field_work=0., local_kinetic=0., cumulative_kinetic=0.))
        self.job = dict(case=audit.CASE, end=.015, factor=.7, physical_histories=175,
                        complete=True, normal_exit=0, source_response_drives_motion=False,
                        full_case_qualified=False, physical_work_certified=False,
                        executed_input_sha256=dict(original_starter=audit.STARTER),
                        executable=str(executable), executable_sha256=audit.sha(executable),
                        source_sha256=hashes, level='coarse', maximum_dt=.0075,
                        target=1.875e-8, output_interval=.0075,
                        history=str(self.root/'history.jsonl'), summary=str(self.root/'summary.json'))
        self.job['executed_input_sha256'] = {
            'original_starter.rad': audit.STARTER, 'original_engine.rad': audit.ENGINE}

    def load(self):
        history = Path(self.job['history'])
        history.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        self.job['history_sha256'] = audit.sha(history)
        Path(self.job['summary']).write_text(json.dumps(self.summary))
        job = self.root/'job.json'
        job.write_text(json.dumps(self.job))
        return audit.native(job, self.reference)

    def test_complete_all175_endpoint_and_work_coverage_is_retained(self):
        observed, job, _ = self.load()
        self.assertEqual(len(observed), 175)
        self.assertEqual(audit.compare(observed, observed, .001)['passed_histories'], 175)
        self.assertFalse(job['full_case_qualified'])

    def test_end_and_every_force_epoch_are_required(self):
        for mutate in [lambda: self.rows.pop(),
                       lambda: self.rows[-1].update(final_force_epoch=False),
                       lambda: self.summary.update(force_epochs=2),
                       lambda: self.summary['work_audit'].update(epochs=2)]:
            old_rows, old_summary = copy.deepcopy(self.rows), copy.deepcopy(self.summary)
            mutate()
            with self.assertRaises(ValueError):
                self.load()
            self.rows, self.summary = old_rows, old_summary

    def test_missing_or_nonfinite_history_is_rejected(self):
        name = next(iter(self.reference))
        for kind in ['missing', 'nan', 'backwards']:
            original = copy.deepcopy(self.rows)
            if kind == 'missing':
                del self.rows[1]['channels'][name]
            elif kind == 'nan':
                self.rows[1]['channels'][name] = float('nan')
            else:
                self.rows[1]['time'] = -.01
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.load()
            self.rows = original

    def test_failed_or_response_driven_runs_are_rejected(self):
        for key, value in [('complete', False), ('normal_exit', 1),
                           ('source_response_drives_motion', True), ('end', .0149)]:
            original = copy.deepcopy(self.job)
            self.job[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()
            self.job = original

    def test_changed_physical_input_is_rejected(self):
        self.job['executed_input_sha256']['original_engine.rad'] = 'changed'
        with self.assertRaises(ValueError):
            self.load()

    def test_changed_snapshot_or_executable_is_rejected(self):
        for path in [self.root/'snapshot/Cargo.lock', self.root/'native']:
            original = path.read_bytes()
            path.write_bytes(b'changed')
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.load()
            path.write_bytes(original)

    def test_inactive_refinement_cap_is_rejected(self):
        original = copy.deepcopy(self.summary)
        for level in ['coarse', 'fine', 'finest']:
            self.job['level'] = level
            for key, value in [('maximum_executed_dt', .001), ('active_cap_steps', 0)]:
                self.summary = copy.deepcopy(original)
                self.summary[key] = value
                with self.subTest(level=level, field=key), self.assertRaises(ValueError):
                    self.load()
        self.summary = original
        self.assertEqual(self.load()[1]['level'], 'finest')

    def test_invalid_work_is_rejected(self):
        for key, value in [('peak_external', 0.), ('field_work', float('nan')),
                           ('cumulative_kinetic', -1.)]:
            original = copy.deepcopy(self.summary)
            self.summary['work_audit'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()
            self.summary = original

    def test_nonpositive_controls_are_rejected(self):
        self.job['target'] = self.summary['target'] = 0.
        with self.assertRaises(ValueError):
            self.load()

    def test_both_admitted_source_refinements_keep_all175_histories(self):
        for name in ['source_v4_fine_reference.json.gz', 'source_v5_fine_reference.json.gz',
                     'source_dense_v2_fine_reference.json.gz', 'source_dense_v3_fine_reference.json.gz']:
            with self.subTest(name=name):
                self.assertEqual(set(audit.source(audit.DIRECTORY/name)), set(self.reference))

    def test_temporal_comparison_rejects_changed_target_or_wrong_levels(self):
        observed, coarse, summary = self.load()
        fine = dict(coarse, level='fine', maximum_dt=coarse['maximum_dt']/2.)
        for key, value in [('target', fine['target']*2.), ('level', 'original'),
                           ('maximum_dt', coarse['maximum_dt'])]:
            bad = dict(fine, **{key: value})
            with self.subTest(key=key), patch.object(audit, 'source', return_value=observed), \
                    patch.object(audit, 'native', side_effect=[(observed, coarse, summary),
                                                            (observed, bad, summary)]), \
                    self.assertRaises(ValueError):
                audit.audit(Path('coarse'), [Path('reference')], Path('fine'))

    def test_fine_finest_pair_keeps_the_same_frozen_physics(self):
        observed, job, summary = self.load()
        fine = dict(job, level='fine')
        finest = dict(job, level='finest', maximum_dt=job['maximum_dt']/2.)
        for changed in [None, 'executable', 'source']:
            candidate = copy.deepcopy(finest)
            if changed == 'executable':
                candidate['executable_sha256'] = 'changed'
            elif changed == 'source':
                candidate['source_sha256']['Cargo.lock'] = 'changed'
            with self.subTest(changed=changed), patch.object(audit, 'source', return_value=observed), \
                    patch.object(audit, 'native', side_effect=[(observed, fine, summary),
                                                            (observed, candidate, summary)]):
                if changed is None:
                    result = audit.audit(Path('fine'), [Path('reference')], Path('finest'))
                    self.assertEqual(result['native_convergence']['passed_histories'], 175)
                    self.assertFalse(result['full_case_qualified'])
                else:
                    with self.assertRaises(ValueError):
                        audit.audit(Path('fine'), [Path('reference')], Path('finest'))

    def test_history_agreement_cannot_hide_failed_physical_work(self):
        observed, job, summary = self.load()
        summary['work_audit']['field_work'] = 2e-4
        with patch.object(audit, 'source', return_value=observed), \
                patch.object(audit, 'native', return_value=(observed, job, summary)):
            result = audit.audit(Path('native'), [Path('reference')])
        self.assertEqual(result['comparisons']['reference']['passed_histories'], 175)
        self.assertFalse(result['work_passed']['field_work'])
        self.assertFalse(result['physical_work_certified'])
        self.assertFalse(result['full_case_qualified'])

    def suite_runs(self):
        observed, job, summary = self.load()
        jobs = [dict(job, level=level, maximum_dt=cap, target=target)
                for level, cap, target in [('original', 1e-4, 3e-7),
                                           ('coarse', 1e-8, 1.875e-8),
                                           ('fine', 5e-9, 1.875e-8)]]
        return [(copy.deepcopy(observed), j, copy.deepcopy(summary)) for j in jobs]

    def run_suite(self, runs, references=None, dense=False):
        with patch.object(audit, 'source', side_effect=references or [runs[0][0]]*3), \
                patch.object(audit, 'native', side_effect=runs):
            return audit.suite([self.root/'job.json']*3, dense=dense)

    def test_suite_requires_all1225_history_and9_work_budgets(self):
        runs = self.suite_runs()
        result = self.run_suite(runs)
        self.assertTrue(result['passed_all_checks'])
        self.assertEqual(sum(len(c['budgets']) for c in result['comparisons'].values()), 1225)
        self.assertEqual(sum(len(w['passed']) for w in result['work'].values()), 9)
        self.assertFalse(result['full_case_qualified'])
        for level in range(3):
            changed = copy.deepcopy(runs)
            name = next(iter(changed[level][0]))
            changed[level][0][name][1][-1] = 1.
            with self.subTest(level=level):
                self.assertFalse(self.run_suite(changed, [runs[0][0]]*3)['passed_all_checks'])
        for key in ['field_work', 'local_kinetic', 'cumulative_kinetic']:
            changed = copy.deepcopy(runs)
            changed[2][2]['work_audit'][key] = 1.
            with self.subTest(work=key):
                self.assertFalse(self.run_suite(changed)['passed_all_checks'])

    def test_suite_rejects_changed_native_identity_and_controls(self):
        for key, value in [('executable_sha256', 'changed'), ('target', 3e-7),
                           ('maximum_dt', 2e-8)]:
            runs = self.suite_runs()
            runs[1][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_suite(runs)

    def test_dense_suite_requires_deeper_caps_and_denser_observations(self):
        runs = self.suite_runs()
        for run,cap,cadence in zip(runs,[1e-4,1.25e-9,6.25e-10],[1e-4,1e-6,1e-6],strict=True):
            run[1].update(maximum_dt=cap,output_interval=cadence)
        result=self.run_suite(runs,dense=True)
        self.assertTrue(result['passed_all_checks'])
        self.assertEqual(len(result['comparisons']),7)
        runs[1][1]['output_interval']=1e-5
        with self.assertRaises(ValueError):self.run_suite(runs,dense=True)

    def test_dense_suite_retains_actual_fine_finest_levels(self):
        runs = self.suite_runs()
        for run, level, cap, cadence in zip(
                runs, ['original', 'fine', 'finest'],
                [1e-4, 6.25e-10, 3.125e-10], [1e-4, 1e-6, 1e-6], strict=True):
            run[1].update(level=level, maximum_dt=cap, output_interval=cadence)
        result = self.run_suite(runs, dense=True)
        self.assertEqual(result['native_levels'], ['original', 'fine', 'finest'])
        self.assertTrue(result['passed_all_checks'])
        self.assertFalse(result['full_case_qualified'])
        for key, value in [('level', 'coarse'), ('maximum_dt', 1.25e-9),
                           ('target', 3e-7), ('executable_sha256', 'changed')]:
            changed = copy.deepcopy(runs)
            changed[1][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_suite(changed, dense=True)
        with self.assertRaises(ValueError):
            self.run_suite(runs, dense=False)


if __name__ == '__main__':
    unittest.main()
