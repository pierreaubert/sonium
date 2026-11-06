"""Negative controls for original auto-selection source observation admission."""
import copy
import gzip
import json
import unittest

from audit_auto_selection_runtime import FIXTURE, REFERENCE, audit


class RuntimeAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        cls.reference = json.loads(gzip.decompress(REFERENCE.read_bytes()))

    def test_complete_original_source_values_are_preserved(self):
        result = audit(self.fixture, self.reference)
        self.assertEqual(result['preserved_channel_values'], 26400)
        self.assertFalse(result['full_case_qualified'])

    def test_changed_history_is_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture['history']['channels']['INTERNAL ENERGY']['values'][10] += 1
        with self.assertRaisesRegex(ValueError, 'trajectory'):
            audit(fixture, self.reference)

    def test_frozen_thickness_or_wrong_shell_family_is_rejected(self):
        for field in [7, 10]:
            fixture = copy.deepcopy(self.fixture)
            fixture['shell_flags'][0][field] = 0
            with self.assertRaisesRegex(ValueError, 'QEPH'):
                audit(fixture, self.reference)

    def test_penalty_substitution_or_missing_secondary_is_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture['tie_modes'][0][6] = 1
        with self.assertRaisesRegex(ValueError, 'kinematic'):
            audit(fixture, self.reference)
        fixture['tie_modes'].pop()
        with self.assertRaisesRegex(ValueError, 'coverage'):
            audit(fixture, self.reference)

    def test_source_identity_and_termination_are_required(self):
        for key, value in [('engine_commit', 'different'), ('normal_termination', False)]:
            fixture = copy.deepcopy(self.fixture)
            fixture['history']['meta'][key] = value
            with self.assertRaisesRegex(ValueError, 'identity'):
                audit(fixture, self.reference)


if __name__ == '__main__':
    unittest.main()
