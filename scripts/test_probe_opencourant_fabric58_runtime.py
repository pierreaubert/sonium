"""Prevent changed physical cases from entering actual LAW58 point controls."""
import copy
import gzip
import json
from pathlib import Path
import unittest

from probe_opencourant_fabric58_runtime import PHYSICAL_INPUTS, validate_physical_launch


class PhysicalLaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).resolve().parents[1] / (
            'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_runtime_source.json.gz')
        cls.launch = json.loads(gzip.decompress(fixture.read_bytes()))['launch']

    def test_actual_original_launch_is_admitted(self):
        validate_physical_launch(self.launch)

    def test_changed_or_missing_physical_inputs_are_rejected(self):
        for name in PHYSICAL_INPUTS:
            for value in [None, '0' * 64]:
                with self.subTest(name=name, value=value):
                    launch = copy.deepcopy(self.launch)
                    if value is None:
                        launch['input_sha256'].pop(name)
                    else:
                        launch['input_sha256'][name] = value
                    with self.assertRaisesRegex(ValueError, 'physical LAW58 inputs'):
                        validate_physical_launch(launch)

    def test_distinct_law19_case_is_rejected(self):
        launch = copy.deepcopy(self.launch)
        launch['case'] = 'LOIS/LEAK_MAT/run2_LAW19_quads'
        with self.assertRaisesRegex(ValueError, 'Unrelated'):
            validate_physical_launch(launch)


if __name__ == '__main__':
    unittest.main()
