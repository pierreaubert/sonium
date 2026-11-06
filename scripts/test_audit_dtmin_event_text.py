"""Keep actual close event epochs distinct and reject damaged observation records."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_dtmin_event_text import END, compare, rows


class EventTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02/event_text_fixture.json'
        cls.fixture = json.loads(path.read_text())

    def parse(self, text):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'history.txt'
            path.write_text(text)
            return np.array(list(rows(path)))

    def test_actual_epochs_survive_float32_timestamp_collapse(self):
        data = self.parse(self.fixture['text'])
        self.assertEqual(data.shape, (2, 72))
        self.assertGreater(data[1, 0], data[0, 0])
        self.assertEqual(np.float32(data[0, 0]), np.float32(data[1, 0]))
        stored = data.astype(np.float32)
        stored[abs(stored) < np.finfo(np.float32).tiny] = 0.
        printed = np.array([float(format(x, '.6e')) for x in stored.ravel()]).reshape(data.shape)
        np.testing.assert_array_equal(printed, self.fixture['original_printed_rows'])

    def test_wrong_record_size_and_missing_record_are_rejected(self):
        text = self.fixture['text']
        with self.assertRaises(ValueError):
            self.parse(text.replace('23R', '22R', 1))
        with self.assertRaises((RuntimeError, ValueError)):
            self.parse(text[:text.rfind('ZZZZZEOR')])

    def test_comparison_stops_at_original_end_and_requires_coverage(self):
        a = np.array([[0., 0.], [END, 0.], [2*END, 1e9]])
        b = np.array([[0., 0.], [END, 0.], [2*END, -1e9]])
        self.assertEqual(compare(a, b, ['physical']), {'physical': 0.})
        with self.assertRaises(ValueError):
            compare(a[:1], b, ['physical'])


if __name__ == '__main__':
    unittest.main()
