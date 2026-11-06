"""Reject incomplete, weakened, or corrupt auto-selection qualification evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from audit_auto_selection_qualification import (ID, WORK_LIMITS, audit,
                                                trace, validate_metrics, validate_summary)


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.names = [f'channel_{i}' for i in range(175)]
        thresholds = {f'{prefix}:{name}': 1. for name in self.names for prefix in
                      ['original_controls', 'source_convergence', 'native_convergence']+
                      [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
        thresholds.update({f'{name}:{level}': limit for level in range(3)
                           for name, limit in WORK_LIMITS.items()})
        self.result = dict(case_id=ID, status='passed', thresholds=thresholds,
                           threshold_directions={name: 'maximum' for name in thresholds},
                           metrics={name: 0. for name in thresholds},
                           evidence={'physical_residual': 0.})

    def test_missing_single_cross_metric_is_rejected(self):
        del self.result['metrics']['parity:1:1:channel_174']
        with self.assertRaises(ValueError):
            validate_metrics(self.result, self.names)

    def test_one_relaxed_or_reversed_native_threshold_is_rejected(self):
        for field, value in [('thresholds', 1.01), ('thresholds', True),
                             ('threshold_directions', 'minimum')]:
            changed = copy.deepcopy(self.result)
            changed[field]['native_convergence:channel_174'] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_metrics(changed, self.names)

    def test_nonfinite_boolean_negative_or_failed_work_is_rejected(self):
        for value in [float('nan'), float('inf'), True, -1., 2e-9]:
            changed = copy.deepcopy(self.result)
            changed['metrics']['cumulative_kinetic:2'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_metrics(changed, self.names)

    def test_hidden_field_work_evidence_is_rejected(self):
        self.result['metrics']['field_work:2'] = 1e-6
        with self.assertRaises(ValueError):
            validate_metrics(self.result, self.names)

    def test_duplicate_or_missing_history_names_are_rejected(self):
        for names in [self.names[:-1], self.names[:-1]+[self.names[0]]]:
            with self.assertRaises(ValueError):
                validate_metrics(self.result, names)

    def test_incomplete_job_is_rejected_before_result_or_trace_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'job.json').write_text(json.dumps(dict(case='AMS/auto_element_selection',
                                                        complete=False)))
            with self.assertRaises(ValueError):
                audit(root)

    def test_forged_work_epoch_count_or_inactive_cap_is_rejected(self):
        summary = dict(time=.015, maximum_dt=6.25e-10, target=1.875e-8, steps=24000001,
                       force_epochs=24000002, active_cap_steps=24000000,
                       work=dict(epochs=24000002, peak_external=1., field_work=0.,
                                 local_kinetic=0., cumulative_kinetic=0.))
        for name, value in [('force_epochs', 24000001), ('active_cap_steps', 23999999),
                            ('time', .01499), ('target', 3e-7)]:
            changed = copy.deepcopy(summary)
            changed[name] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                validate_summary(changed, 1)
        changed = copy.deepcopy(summary)
        changed['work']['epochs'] -= 1
        with self.assertRaises(ValueError):
            validate_summary(changed, 1)

    def test_truncated_dense_trace_cannot_pass_with_correct_endpoints(self):
        summary = dict(time=.015, maximum_dt=1e-4, target=3e-7, steps=2,
                       force_epochs=3, active_cap_steps=0,
                       work=dict(epochs=3, peak_external=1., field_work=0.,
                                 local_kinetic=0., cumulative_kinetic=0.))
        work = {name: 0. for name in ['cumulative_kinetic_residual', 'external', 'field_residual',
                'injection', 'internal_nodal', 'kinetic', 'local_kinetic_residual',
                'material_and_numerical']}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.jsonl'
            path.write_text('\n'.join(json.dumps(dict(time=time, cycle=cycle, dt=1e-4,
                final_force_epoch=final, channels={name: 0. for name in self.names}, work=work))
                for time, cycle, final in [(0., 0, False), (.015, 2, True)])+'\n')
            with self.assertRaises(ValueError):
                trace(path, summary, 0, self.names)


if __name__ == '__main__':
    unittest.main()
