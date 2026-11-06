"""Check exact physical-field retention and union-knot integration across block boundaries."""
import io
import base64
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from compact_type25_histories import CASE, END, NAMES, compare_arrays, fields, native, records, source_rows, write_cache
from diagnose_qbat_transient import budget
from diagnose_type25_hexa import BRICKS, BRICK_FIELDS, NODES, NODE_FIELDS


def row(index, dt):
    return dict(case=CASE, end=END, cycle=index, dt=dt, time=index * dt,
        internal_energy=index * .2, kinetic=index * .3, external_work=index * .5,
        nodes={node:{field:index * .125 for field in NODE_FIELDS} for node in NODES},
        elements={node:{field:index * .25 for field in BRICK_FIELDS} for node in BRICKS},
        interface_history=[index * .375] * 6, rigid_history=[index * .5] * 9)


class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/type25_original/hexa8/stream_history_source_fixture.json'
        cls.fixture = json.loads(path.read_text())

    def test_original_binary_matches_independently_decoded_source_json_bit_exactly(self):
        raw = base64.b64decode(self.fixture['binary_base64'])
        rows = list(source_rows(io.BytesIO(raw), self.fixture['source_meta']['dt']))
        np.testing.assert_array_equal([fields(row, source=True) for row in rows],
            [fields(row, source=True) for row in self.fixture['expected_samples']])

    def test_source_variable_identity_and_truncated_payload_are_rejected(self):
        raw = base64.b64decode(self.fixture['binary_base64'])
        recs = list(records(io.BytesIO(raw)))
        recs[28] = struct.pack('<6i', 1, 2, 3, 4, 5, 99)
        damaged = b''.join(struct.pack('<I', len(r)) + r + struct.pack('<I', len(r)) for r in recs)
        for data in [damaged, raw[:-1]]:
            with self.assertRaises(ValueError):
                list(source_rows(io.BytesIO(data), self.fixture['source_meta']['dt']))

    def test_every_epoch_and_all72_values_survive_bit_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [row(i, .5) for i in range(11)]
            source = root / 'input.jsonl'
            source.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            result = native(source, root / 'cache.npy')
            actual = np.load(root / 'cache.npy')
            np.testing.assert_array_equal(actual, [fields(r) for r in rows])
            self.assertEqual(result['rows'], 11)
            self.assertEqual(len(result['names']), 72)
            self.assertIs(result['every_epoch_retained'], True)
            self.assertIs(result['full_case_qualified'], False)

    def test_blocked_comparison_matches_original_exact_union_knot_budget(self):
        ta = np.array([0., .1, .31, 1.3, 2.9, 5.])
        tb = np.array([0., .04, .31 + 1e-15, 1., 1.8, 4., 5.])
        a = np.column_stack([ta] + [np.sin(ta * (i + 1)) for i in range(72)])
        b = np.column_stack([tb] + [np.cos(tb * (i + 1)) * .1 for i in range(72)])
        expected = {name: budget((ta, a[:, i + 1]), (tb, b[:, i + 1]), .001)
                    for i, name in enumerate(NAMES)}
        for block_size in [1, 2, 3, 32768]:
            actual = compare_arrays(a, b, .001, block_rows=block_size)
            for name in NAMES:
                self.assertAlmostEqual(actual['budgets'][name] / expected[name], 1., places=13)

    def test_missing_physical_channel_is_rejected(self):
        value = row(0, .5)
        del value['elements']['81']['BULK']
        with self.assertRaises(ValueError):
            fields(value)

    def test_truncated_grid_never_creates_completed_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'cache.npy'
            with self.assertRaises(ValueError):
                write_cache([row(i, .5) for i in range(10)], output, .5)
            self.assertFalse(output.exists())

    def test_nonfinite_values_and_changed_cycle_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for fault in ['nonfinite', 'cycle']:
                rows = [row(i, .5) for i in range(11)]
                if fault == 'cycle':
                    rows[4]['cycle'] = 5
                else:
                    rows[4]['nodes']['13']['VX'] = float('nan')
                with self.assertRaises(ValueError):
                    write_cache(rows, Path(directory) / (fault + '.npy'), .5)

    def test_malformed_record_markers_and_nonmonotone_cache_are_rejected(self):
        with self.assertRaises(ValueError):
            list(records(io.BytesIO(struct.pack('<I', 8) + b'12345678' + struct.pack('<I', 7))))
        a = np.ones((4, 73))
        a[:, 0] = [0., 1., .5, 5.]
        with self.assertRaises(ValueError):
            compare_arrays(a, a, .001)


if __name__ == '__main__':
    unittest.main()
