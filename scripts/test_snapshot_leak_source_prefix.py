"""Protect actual source epochs and physical identity in prefix evidence."""
from pathlib import Path
import struct
import tempfile
import unittest

from snapshot_leak_source_prefix import layout, physical_identity, records, sha


def record(payload):
    marker = struct.pack('>I', len(payload))
    return marker+payload+marker


class PrefixEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.raw = record(b'original header')
        for time in [0., .001, .002]:
            self.raw += record(struct.pack('>f', time))+record(struct.pack('>2f', 1., 2.))

    def test_layout_uses_every_actual_epoch(self):
        golden = {'time': [0., .001, .002]}
        self.assertEqual(layout(self.raw, golden), ('>', 1, 2, [4, 8]))
        with self.assertRaises(ValueError):
            layout(self.raw, {'time': [0., .001, .003]})

    def test_only_incomplete_tail_can_be_ignored(self):
        complete = records(self.raw)[1]
        self.assertEqual(records(self.raw+b'\x00\x00', partial=True)[1], complete)
        self.assertEqual(records(self.raw+record(b'next')[:-2], partial=True)[1], complete)
        with self.assertRaises(ValueError):
            records(self.raw+b'\x00\x00')
        corrupt = self.raw[:-1]+b'\xff'
        with self.assertRaises(ValueError):
            records(corrupt, partial=True)
        with self.assertRaises(ValueError):
            records(b'')

    def test_physical_cards_must_match_and_hashes_must_be_current(self):
        with tempfile.TemporaryDirectory() as directory:
            parent, baseline = [Path(directory)/n for n in ['parent', 'baseline']]
            case = 'LOIS/LEAK_MAT/run2_LAW19_quads'
            roots = [p/'miniqa'/case/'data' for p in [parent, baseline]]
            for i,root in enumerate(roots):
                root.mkdir(parents=True)
                (root/'RBPLI_0000.rad').write_bytes(b'/MAT/LAW19\n1\n')
                (root/'REFSTA_file').write_bytes(b'original state\n')
                (root/'qadiags.inc').write_bytes(f'Copyright> attribution {i}\n# comment\n/TH/NODE\n1\n'.encode())
            jobs = [dict(case=case, **{key:{p.name:sha(p) for p in root.iterdir()}})
                    for key,root in zip(['input_sha256', 'executed_input_sha256'],roots)]
            proof = physical_identity(parent, baseline, *jobs)
            self.assertEqual(len(proof), 3)
            (roots[0]/'RBPLI_0000.rad').write_bytes(b'/MAT/LAW19\n2\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                physical_identity(parent, baseline, *jobs)
            jobs[0]['input_sha256']['RBPLI_0000.rad'] = sha(roots[0]/'RBPLI_0000.rad')
            with self.assertRaisesRegex(ValueError, 'Matching'):
                physical_identity(parent, baseline, *jobs)


if __name__ == '__main__':
    unittest.main()
