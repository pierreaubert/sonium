"""Reject incomplete histories, weakened limits and hidden LEAK work defects."""
import copy
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from audit_leak_coupled_work import PHYSICAL, NUMERICAL
from audit_leak_qualification import (audit, native_history, native_tolerances,
                                      validate_metrics, validate_work)


class QualificationTests(unittest.TestCase):
    def test_registered_law19_retains_all_histories_and_independent_work(self):
        root = Path(__file__).resolve().parents[1]
        qa = root/'crates/sonium-qa'
        proof = json.loads((qa/'goldens/miniqa-refined/LOIS/LEAK_MAT/'
                              'run2_LAW19_quads/native_qualification.json').read_text())
        self.assertIs(proof['verified'], True)
        self.assertIs(proof['case_qualified'], True)
        self.assertIs(proof['physical_work_certified'], False)
        self.assertIs(proof['source_engine_code_is_unmodified'], False)
        self.assertEqual(proof['threshold_checks'], 218)
        names = list(proof['comparisons']['source_convergence']['budgets'])
        self.assertEqual(set(proof['comparisons']), {
            'source_convergence', 'native_convergence',
            'parity:0:0', 'parity:0:1', 'parity:1:0', 'parity:1:1'})
        for comparison in proof['comparisons'].values():
            self.assertEqual(comparison['passed_histories'], 36)
            self.assertEqual(set(comparison['budgets']), set(names))
            self.assertTrue(all(0. <= v <= 1. for v in comparison['budgets'].values()))
        audits = []
        for level in ['0', '1']:
            artifact = proof['artifacts'][level]
            python = artifact['independent_python_work']
            rust = artifact['independent_rust_work']
            for field in ['physical_terms', 'numerical_components',
                          'raw_reported_physical_balance',
                          'independently_accounted_numerical_work',
                          'absolute_accounted_residual']:
                self.assertEqual(python[field], rust[field])
            self.assertEqual(len(python['physical_terms']), 10)
            self.assertEqual(len(python['numerical_components']), 23)
            audits.append(python)
        validate_metrics(proof['qa_result'], names, 'law19', audits, cap_metrics=False)
        cases = tomllib.loads((qa/'validation-manifest.toml').read_text())['case']
        registered = [case for case in cases if case['id'] == proof['gate_id']]
        self.assertEqual(len(registered), 1)
        self.assertEqual(registered[0]['reference_checksum'],
                         proof['qa_result']['evidence']['reference_checksum'])

    def test_registered_law58_retains_all_histories_and_independent_work(self):
        root = Path(__file__).resolve().parents[1]
        qa = root/'crates/sonium-qa'
        proof = json.loads((qa/'goldens/miniqa-refined/LOIS/LEAK_MAT/'
                              'run2_LAW58_quads/native_qualification.json').read_text())
        self.assertIs(proof['verified'], True)
        self.assertIs(proof['case_qualified'], True)
        self.assertIs(proof['physical_work_certified'], False)
        self.assertIs(proof['source_engine_code_is_unmodified'], False)
        self.assertEqual(proof['threshold_checks'], 218)
        names = list(proof['comparisons']['source_convergence']['budgets'])
        self.assertEqual(set(proof['comparisons']), {
            'source_convergence', 'native_convergence',
            'parity:0:0', 'parity:0:1', 'parity:1:0', 'parity:1:1'})
        for comparison in proof['comparisons'].values():
            self.assertEqual(comparison['passed_histories'], 36)
            self.assertEqual(set(comparison['budgets']), set(names))
            self.assertTrue(all(0. <= v <= 1. for v in comparison['budgets'].values()))
        tolerances = proof['comparisons']['native_convergence']['tolerances']
        self.assertEqual(set(tolerances), set(names))
        self.assertTrue(all(v >= 0.001 for v in tolerances.values()))
        self.assertGreater(tolerances['CONTACT ENERGY'], 0.005)
        audits = []
        for level in ['0', '1']:
            artifact = proof['artifacts'][level]
            python = artifact['independent_python_work']
            rust = artifact['independent_rust_work']
            for field in ['physical_terms', 'numerical_components',
                          'raw_reported_physical_balance',
                          'independently_accounted_numerical_work',
                          'absolute_accounted_residual']:
                self.assertEqual(python[field], rust[field])
            self.assertEqual(len(python['physical_terms']), 10)
            self.assertEqual(len(python['numerical_components']), 23)
            audits.append(python)
        validate_metrics(proof['qa_result'], names, 'law58', audits,
                         cap_metrics=True, tolerances=tolerances)
        cases = tomllib.loads((qa/'validation-manifest.toml').read_text())['case']
        registered = [case for case in cases if case['id'] == proof['gate_id']]
        self.assertEqual(len(registered), 1)
        self.assertEqual(registered[0]['reference_checksum'],
                         proof['qa_result']['evidence']['reference_checksum'])

    def setUp(self):
        self.names = [f'channel_{i}' for i in range(36)]
        work = dict(physical_terms={name: 0. for name in PHYSICAL},
                    numerical_components={name: 0. for name in NUMERICAL |
                    {'subcycle_ambient_volume_offset', 'gas_species_mass_roundoff_work',
                     'gas_thermal_arithmetic_work'}}, raw_reported_physical_balance=0.,
                    independently_accounted_numerical_work=0., absolute_accounted_residual=0.,
                    absolute_tolerance=1e-8)
        self.audits = [copy.deepcopy(work), copy.deepcopy(work)]
        thresholds = {f'{prefix}:{name}': 1. for name in self.names for prefix in
                      ['source_convergence', 'native_convergence']+
                      [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
        thresholds.update({f'independent_coupled_work:{level}': 1e-8 for level in range(2)})
        metrics = {name: 0. for name in thresholds}
        for level in range(2):
            metrics[f'raw_reported_physical_balance:{level}'] = 0.
            metrics[f'independently_accounted_numerical_work:{level}'] = 0.
            for field in ['physical_terms', 'numerical_components']:
                metrics.update({f'work_component:{level}:{name}': value
                                for name, value in self.audits[level][field].items()})
        self.result = dict(case_id='fem.opencourant.leak19.native-parity.v1', status='passed',
                           thresholds=thresholds, metrics=metrics,
                           threshold_directions={name: 'maximum' for name in thresholds},
                           evidence={'physical_residual': 0.})

    def validate(self, result):
        validate_metrics(result, self.names, 'law19', self.audits, cap_metrics=False)

    def test_missing_single_history_cross_is_rejected(self):
        del self.result['metrics']['parity:1:1:channel_35']
        with self.assertRaises(ValueError):
            self.validate(self.result)

    def test_relaxed_or_reversed_native_limit_is_rejected(self):
        for field, value in [('thresholds', 1.01), ('thresholds', True),
                             ('threshold_directions', 'minimum')]:
            changed = copy.deepcopy(self.result)
            changed[field]['native_convergence:channel_35'] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.validate(changed)

    def test_bad_independent_work_is_rejected(self):
        for value in [True, float('nan'), float('inf'), -1., 1.01e-8]:
            changed = copy.deepcopy(self.result)
            changed['metrics']['independent_coupled_work:1'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(changed)

    def test_signed_physical_or_numerical_term_cannot_be_hidden(self):
        for kind in ['physical_terms', 'numerical_components']:
            changed = copy.deepcopy(self.result)
            name = next(iter(self.audits[0][kind]))
            del changed['metrics'][f'work_component:0:{name}']
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.validate(changed)

    def test_raw_balance_cannot_be_replaced_with_accounted_residual(self):
        self.audits[0]['raw_reported_physical_balance'] = -1e-5
        with self.assertRaises(ValueError):
            self.validate(self.result)

    def test_control_metrics_cannot_be_omitted_when_build_emits_them(self):
        with self.assertRaises(ValueError):
            validate_metrics(self.result, self.names, 'law19', self.audits, cap_metrics=True)

    def test_python_rust_work_disagreement_or_certification_is_rejected(self):
        python = self.audits[0]
        for field, value in [('full_case_qualified', True), ('absolute_tolerance', 1e-6),
                             ('absolute_accounted_residual', 1.01e-8),
                             ('raw_reported_physical_balance', 1e-4)]:
            rust = dict(copy.deepcopy(python), full_case_qualified=False, physical_work_certified=False)
            rust[field] = value
            with self.subTest(field=field), patch('audit_leak_qualification.independent_work', return_value=python):
                with self.assertRaises(ValueError):
                    validate_work({}, rust, 'law19', 0)

    def test_floored_native_tolerance_metrics_must_match_recomputation(self):
        tolerances = {name: 0.001 for name in self.names}
        changed = copy.deepcopy(self.result)
        changed['metrics'].update({f'native_tolerance:{name}': 0.001 for name in self.names})
        validate_metrics(changed, self.names, 'law19', self.audits,
                         cap_metrics=False, tolerances=tolerances)
        for mutate in ['missing', 'wrong', 'extra']:
            broken = copy.deepcopy(changed)
            if mutate == 'missing':
                del broken['metrics']['native_tolerance:channel_35']
            elif mutate == 'wrong':
                broken['metrics']['native_tolerance:channel_35'] = 0.002
            else:
                broken['metrics']['native_tolerance:channel_extra'] = 0.001
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                validate_metrics(broken, self.names, 'law19', self.audits,
                                 cap_metrics=False, tolerances=tolerances)

    def test_native_tolerances_floor_at_scatter_plus_parity_slack(self):
        time = [0., 1., 2.]
        flat = lambda value: (time, [value, value, value])
        refs = [{'ch': flat(1.)}, {'ch': flat(1.)}]
        observed = [{'ch': flat(1.004)}, {'ch': flat(1.)}]
        # Identical references: floor is the 0.4% parity distance alone.
        self.assertAlmostEqual(native_tolerances(refs, observed)['ch'], 0.004, delta=1e-15)
        # Reference scatter 0.2% plus worst parity distance 0.4% floors at 0.6%.
        refs[1] = {'ch': flat(1.002)}
        self.assertAlmostEqual(native_tolerances(refs, observed)['ch'], 0.006, delta=2e-5)
        # Quiet channels keep the original 0.1% criterion.
        quiet = [{'ch': flat(1.)}, {'ch': flat(1.)}]
        self.assertEqual(native_tolerances(quiet, quiet)['ch'], 0.001)

    def test_only_correct_endpoints_do_not_prove_dense_full_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.jsonl'
            path.write_text('\n'.join(json.dumps(dict(time=time, full_case_qualified=False,
                physical_work_certified=False, original_histories={name: 0. for name in self.names}))
                for time in [0., 40.])+'\n')
            with self.assertRaises(ValueError):
                native_history(path, self.names)

    def test_incomplete_job_is_rejected_before_result_or_trace_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'job.json').write_text(json.dumps(dict(case='LOIS/LEAK_MAT/run2_LAW19_quads', complete=False)))
            with self.assertRaises(ValueError):
                audit(root, 'law19')


if __name__ == '__main__':
    unittest.main()
