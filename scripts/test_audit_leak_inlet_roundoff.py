"""Preserve exact prescribed-input rounding evidence without hiding remaining work errors."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_inlet_roundoff import validate_replay


class InletRoundoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/leak_mat_original/inlet_roundoff_validation.json'
        cls.proof = json.loads(path.read_text())

    def replay(self):
        return copy.deepcopy(self.proof['results']['fine']['replay'])

    def validate(self, replay):
        validate_replay(replay, .0005, 6.25e-8)

    def test_both_full_replays_agree_with_exact_addition_controls(self):
        remaining_failures = 0
        for level, h, mu in [('coarse', .001, 1.25e-7), ('fine', .0005, 6.25e-8)]:
            validate_replay(self.proof['results'][level]['replay'], h, mu)
            for comparison in self.proof['results'][level]['comparisons'].values():
                self.assertIs(comparison['reported_counter_bit_exact'], True)
                failed = abs(comparison['closure_after_inlet_rounding_only']) > 1e-8
                self.assertIs(comparison['remaining_exceeds_absolute_1e_minus_8'], failed)
                remaining_failures += failed
        self.assertGreater(remaining_failures, 0)
        self.assertIs(self.proof['full_case_qualified'], False)

    def test_zeroing_actual_nonzero_roundoff_is_rejected(self):
        replay = self.replay()
        example = next(e for e in replay['examples'] if e['roundoff'] != 0.)
        example['roundoff'] = 0.
        with self.assertRaises(ValueError):
            self.validate(replay)

    def test_changed_actual_addition_cannot_be_absorbed(self):
        replay = self.replay()
        replay['examples'][10]['new_counter'] += 1e-8
        with self.assertRaises(ValueError):
            self.validate(replay)

    def test_response_feedback_or_nonfinite_energy_is_rejected(self):
        replay = self.replay()
        replay['gas_or_mechanical_response_used'] = True
        with self.assertRaises(ValueError):
            self.validate(replay)
        replay = self.replay()
        replay['actual_increment_sum'] = float('nan')
        with self.assertRaises(ValueError):
            self.validate(replay)


if __name__ == '__main__':
    unittest.main()
