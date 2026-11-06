"""Validate all-epoch TYPE25 block retention against independent scalar decoding."""
import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from compact_type25_histories import fields, records, source_rows
from retain_type25_binary_history import LAYOUT, retain


def encoded(payloads):
    return b''.join(struct.pack('<I', len(p))+p+struct.pack('<I', len(p)) for p in payloads)


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads((Path(__file__).resolve().parents[1]/
            'crates/sonium-qa/decks/type25_original/hexa8/stream_history_source_fixture.json').read_text())
        cls.header = list(records(io.BytesIO(base64.b64decode(fixture['binary_base64']))))[:32]

    def history(self, times=(0., .4, 1.2, 2.8, 5.)):
        result = list(self.header)
        for i, time in enumerate(times):
            for j, (_, count) in enumerate(LAYOUT):
                values = [time] if j == 0 else [float(j*100+k)+i*.125 for k in range(count)]
                if i == 2 and j == 3:
                    values[0] = -0.
                result.append(struct.pack('<'+'d'*count, *values))
        return result

    def test_variable_epochs_all72_fields_and_signed_zero_match_scalar_bytes(self):
        raw = encoded(self.history())
        expected = np.asarray([fields(row, source=True) for row in
            source_rows(io.BytesIO(raw), 2.5, include_after_end=True)], dtype='<f8')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'history.bin'
            source.write_bytes(raw)
            for block in [1, 2, 5, 8192]:
                output = root/f'cache{block}.npy'
                metadata = retain(source, output, 2.5, 5, block_rows=block)
                self.assertEqual(np.load(output).tobytes(), expected.tobytes())
                self.assertEqual(metadata['rows'], 5)
                self.assertTrue(metadata['every_epoch_retained'])
                self.assertFalse(metadata['source_process_completion_verified'])
                self.assertFalse(metadata['full_case_qualified'])

    def test_corrupt_marker_inside_block_is_rejected(self):
        raw = bytearray(encoded(self.history()))
        header_size = len(encoded(self.header))
        struct.pack_into('<I', raw, header_size+2*792+208, 40)
        self.reject(bytes(raw))

    def test_changed_header_trailing_partial_frame_or_wrong_cycle_count_is_rejected(self):
        parts = self.history()
        parts[28] = struct.pack('<6i', 1, 2, 3, 4, 5, 99)
        for raw, cycles in [(encoded(parts), 5), (encoded(self.history())[:-1], 5),
                            (encoded(self.history()), 6), (encoded(self.header), 5)]:
            with self.subTest(cycles=cycles, length=len(raw)):
                self.reject(raw, cycles=cycles)

    def test_nonfinite_interior_history_or_nonmonotone_epoch_is_rejected(self):
        for fault in ['nan', 'time']:
            parts = self.history()
            index = 32+2*6+(3 if fault == 'nan' else 0)
            values = list(struct.unpack('<'+'d'*(len(parts[index])//8), parts[index]))
            values[0] = float('nan') if fault == 'nan' else .1
            parts[index] = struct.pack('<'+'d'*len(values), *values)
            self.reject(encoded(parts))

    def test_missing_original_end_is_rejected(self):
        self.reject(encoded(self.history(times=(0., .4, 1.2, 2.8, 4.9))))

    def test_existing_cache_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'source', root/'cache.npy'
            source.write_bytes(encoded(self.history()))
            output.write_bytes(b'preserve user artifact')
            with self.assertRaises(ValueError):
                retain(source, output, 2.5, 5)
            self.assertEqual(output.read_bytes(), b'preserve user artifact')

    def reject(self, raw, cycles=5):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'source', root/'cache.npy'
            source.write_bytes(raw)
            with self.assertRaises(ValueError):
                retain(source, output, 2.5, cycles, block_rows=5)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
