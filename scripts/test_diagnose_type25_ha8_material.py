"""Integrity checks for observational material-trace comparisons."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from diagnose_type25_ha8_material import diagnose, ENGINE, STARTER


class TraceIntegrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.original, self.source = self.root/'original', self.root/'source'
        self.original.mkdir()
        self.source.mkdir()
        reference = dict(meta=dict(executables=dict(engine=ENGINE), original_sha256=STARTER,
                                   normal_termination=True, dt=.0002, end_time=.0002),
                         samples=[dict(time=0.), dict(time=.0002)])
        self.reference = reference
        for directory in [self.original, self.source]:
            (directory/'reference.json').write_text(json.dumps(reference))
        self.native = self.root/'native.jsonl'
        header = dict(dt=.0002)
        rows = [dict(cycle=cycle, time=cycle*.0002,
                     material_trace={'1': dict(force=[[0.]*3 for _ in range(8)],
                                               points=[dict(volume=1.) for _ in range(8)])})
                for cycle in range(2)]
        self.native.write_text('\n'.join(map(json.dumps, [header, *rows]))+'\n')
        self.provenance = self.root/'provenance.json'
        self.provenance.write_text(json.dumps(dict(instrumentation=dict(point_fields=['VOLN(I)']))))
        self.lines = []
        for cycle in range(2):
            for point in range(8):
                self.lines.append(f'QAHA8_POINT {cycle} 1 {point%2+1} {point//2%2+1} {point//4+1} 1')
            self.lines.append(f'QAHA8_ELEMENT {cycle} 1 {cycle*.0002} '+' '.join(['0']*24))
        self.write_lines()

    def write_lines(self):
        (self.source/'engine.log').write_text('\n'.join(self.lines)+'\n')

    def run_comparison(self):
        return diagnose(self.original, self.source, self.native, self.provenance)

    def test_complete_trace_remains_explicitly_unqualified(self):
        result = self.run_comparison()
        self.assertFalse(result['full_case_qualified'])
        self.assertEqual(result['point_records'], 16)

    def test_missing_and_duplicate_points_are_rejected(self):
        original = self.lines[:]
        self.lines = original[1:]
        self.write_lines()
        with self.assertRaises(ValueError):
            self.run_comparison()
        self.lines = original+[original[0]]
        self.write_lines()
        with self.assertRaises(ValueError):
            self.run_comparison()

    def test_nonfinite_source_value_is_rejected(self):
        self.lines[0] = self.lines[0].rsplit(' ', 1)[0]+' nan'
        self.write_lines()
        with self.assertRaises(ValueError):
            self.run_comparison()

    def test_duplicate_native_cycle_and_changed_clock_are_rejected(self):
        text = self.native.read_text()
        self.native.write_text(text+text.splitlines()[-1]+'\n')
        with self.assertRaises(ValueError):
            self.run_comparison()
        rows = list(map(json.loads, text.splitlines()))
        rows[-1]['time'] = .0003
        self.native.write_text('\n'.join(map(json.dumps, rows))+'\n')
        with self.assertRaises(ValueError):
            self.run_comparison()

    def test_changed_original_identity_and_observational_regression_are_rejected(self):
        changed = copy.deepcopy(self.reference)
        changed['meta']['executables']['engine'] = 'changed'
        (self.original/'reference.json').write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            self.run_comparison()
        (self.original/'reference.json').write_text(json.dumps(self.reference))
        changed = copy.deepcopy(self.reference)
        changed['samples'][1]['time'] = .0003
        (self.source/'reference.json').write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            self.run_comparison()


if __name__ == '__main__':
    unittest.main()
