"""Check actual adaptive epochs and unchanged full-history comparison requirements."""
import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from compact_type25_histories import compare_arrays, fields, records, source_rows
from probe_type25_failure_timestep import retain_variable


class AdaptiveEpochTests(unittest.TestCase):
    def test_native_retention_checks_actual_motion_intervals_and_final_force_epoch(self):
        from test_compact_type25_histories import row
        times = [0.,1.,1.125,1.126,2.,3.5,5.]
        rows = [dict(row(i,1.6),time=t,adaptive_failure_timestep=True,
                     actual_next_dt=times[i+1]-t if i+1<len(times) else 0.)
                for i,t in enumerate(times)]
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'native.npy'
            result=retain_variable(rows,output,1.6,None,source=False)
            self.assertEqual(result['rows'],len(times))
            np.testing.assert_array_equal(np.load(output)[:,0],times)
        for key, value in [('cycle',99),('actual_next_dt',.2),('adaptive_failure_timestep',False)]:
            broken=[dict(r) for r in rows]
            broken[3][key]=value
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    retain_variable(broken,Path(directory)/'native.npy',1.6,None,source=False)

    def rows(self):
        fixture = json.loads((Path(__file__).resolve().parents[1] /
            'crates/sonium-qa/decks/type25_original/hexa8/stream_history_source_fixture.json').read_text())
        raw = base64.b64decode(fixture['binary_base64'])
        original = fixture['expected_samples'][0]
        rows = []
        for epoch in [0., 1., 1.125, 1.126, 2., 3.5, 5.000001]:
            row = dict(original, time=epoch)
            rows.append(row)
        return rows, raw, fixture

    def test_actual_variable_epochs_and_every_physical_value_are_retained(self):
        rows, _, _ = self.rows()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'adaptive.npy'
            meta = retain_variable(iter(rows), output, 1.6, len(rows))
            np.testing.assert_array_equal(np.load(output), [fields(row, source=True) for row in rows])
            self.assertEqual(meta['rows'],len(rows))
            self.assertFalse(meta['full_case_qualified'])
        for broken, count in [(rows[:-1],len(rows)), (rows,len(rows)+1),
                              (rows[:3]+[rows[2]]+rows[3:],len(rows)+1)]:
            with tempfile.TemporaryDirectory() as directory:
                output=Path(directory)/'adaptive.npy'
                with self.assertRaises(ValueError):
                    retain_variable(iter(broken),output,1.6,count)
                self.assertFalse(output.exists())

    def test_adaptive_decoder_retains_actual_overshoot_without_changing_uniform_default(self):
        _, raw, fixture = self.rows()
        recs = list(records(io.BytesIO(raw)))
        recs[-6] = struct.pack('<d', 5.000001)
        modified = b''.join(struct.pack('<I',len(r))+r+struct.pack('<I',len(r)) for r in recs)
        default = list(source_rows(io.BytesIO(modified),fixture['source_meta']['dt']))
        actual = list(source_rows(io.BytesIO(modified),fixture['source_meta']['dt'],include_after_end=True))
        self.assertEqual(len(actual),len(default)+1)
        self.assertEqual(actual[-1]['time'],5.000001)

    def test_exact_original_end_comparison_requires_coverage_and_ignores_no_prior_history(self):
        a = np.column_stack([np.array([0.,1.,3.,5.1])]+[np.array([0.,1.,3.,5.1]) for _ in range(72)])
        b = np.column_stack([np.array([0.,2.,4.,5.2])]+[np.array([0.,2.,4.,5.2]) for _ in range(72)])
        result = compare_arrays(a,b,.001,block_rows=1,end=5.)
        self.assertEqual(result['passed_histories'],72)
        a[1,1] = 20.
        self.assertEqual(compare_arrays(a,b,.001,end=5.)['passed_histories'],71)
        with self.assertRaises(ValueError):
            compare_arrays(a,b,.001,end=5.15)


if __name__=='__main__':
    unittest.main()
