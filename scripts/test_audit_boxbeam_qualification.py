"""Reject weakened, incomplete, or concealed original BOXBEAM qualification evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audit_boxbeam_qualification import (ID, NATIVE_CAPS, SOURCE_CAPS, audit,
                                         validate_metrics, validate_summary)


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.names = [f'channel_{i}' for i in range(36)]+['NO NAME']
        self.summaries = [{'steps': 100}, {'steps': 200}]
        self.work = [dict(recorded_every_step_worst=0., sampled_worst=0.,
                          raw_cross_balance_peak=100., raw_centered_balance_peak=120.) for _ in range(2)]
        thresholds = {f'{prefix}:{name}': 1. for name in self.names for prefix in
                      ['source_convergence', 'native_convergence']+
                      [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
        thresholds.update({f'independent_accounted_work:{level}': 1e-6 for level in range(2)})
        metrics = {name: 0. for name in thresholds}
        metrics['fixed_ams_target'] = SOURCE_CAPS[0]
        for level in range(2):
            metrics.update({f'native_cap:{level}': NATIVE_CAPS[level],
                            f'source_cap:{level}': SOURCE_CAPS[level],
                            f'work_observations:{level}': self.summaries[level]['steps']+1,
                            f'raw_cross_balance_peak:{level}': 100.,
                            f'raw_centered_balance_peak:{level}': 120.})
        self.result = dict(case_id=ID, status='passed', metrics=metrics, thresholds=thresholds,
                           threshold_directions={name: 'maximum' for name in thresholds},
                           evidence={'physical_residual': 0.})

    def validate(self, result):
        validate_metrics(result, self.names, self.summaries, self.work)

    def test_reported_energy_balance_must_pass_strict_native_refinement(self):
        self.result['metrics']['native_convergence:NO NAME'] = 1.001
        with self.assertRaises(ValueError):
            self.validate(self.result)
        del self.result['metrics']['native_convergence:NO NAME']
        with self.assertRaises(ValueError):
            self.validate(self.result)

    def test_missing_single_cross_is_rejected(self):
        del self.result['metrics']['parity:1:1:channel_35']
        with self.assertRaises(ValueError):
            self.validate(self.result)

    def test_relaxed_or_reversed_budget_is_rejected(self):
        for field, value in [('thresholds', 1.01), ('thresholds', True),
                             ('threshold_directions', 'minimum')]:
            changed = copy.deepcopy(self.result)
            changed[field]['native_convergence:NO NAME'] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.validate(changed)

    def test_raw_physical_residual_cannot_be_zeroed_or_dropped(self):
        for label in ['raw_cross_balance_peak:0', 'raw_centered_balance_peak:1']:
            changed = copy.deepcopy(self.result)
            changed['metrics'][label] = 0.
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.validate(changed)
            del changed['metrics'][label]
            with self.assertRaises(ValueError):
                self.validate(changed)

    def test_missing_final_work_observation_or_changed_cap_is_rejected(self):
        for label in ['work_observations:1', 'native_cap:1', 'fixed_ams_target']:
            changed = copy.deepcopy(self.result)
            changed['metrics'][label] *= .5
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.validate(changed)

    def test_nonfinite_negative_boolean_or_failed_accounted_work_is_rejected(self):
        for value in [float('nan'), float('inf'), True, -1., 1.01e-6]:
            changed = copy.deepcopy(self.result)
            changed['metrics']['independent_accounted_work:1'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(changed)

    def test_summary_must_reach_original_end_and_use_actual_refinement(self):
        summary = dict(steps=round(8.01/NATIVE_CAPS[0]), time=8.01,
                       maximum_dt=NATIVE_CAPS[0], target=SOURCE_CAPS[0], samples=801,
                       physical_histories=37, full_case_qualified=False, physical_work_certified=False)
        for field, value in [('steps', 100), ('time', 8.), ('maximum_dt', SOURCE_CAPS[0]),
                             ('target', SOURCE_CAPS[1]), ('samples', 800), ('physical_histories', 36)]:
            changed = copy.deepcopy(summary)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_summary(changed, 0)

    def test_incomplete_gate_is_rejected_before_trace_or_qa_result_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'job.json').write_text(json.dumps(dict(case='AMS/boxbeam', complete=False)))
            with self.assertRaises(ValueError):
                audit(root)


if __name__ == '__main__':
    unittest.main()
