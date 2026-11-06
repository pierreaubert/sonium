"""Reject changed values and real binary clock collisions during precision decoding."""
import tempfile
import json
import unittest
from unittest.mock import patch
from pathlib import Path
from decode_oc_time_precision import verify
import decode_oc_time_precision as decoder


class PrecisionTests(unittest.TestCase):
    def check(self,old,new,times):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'old.csv',Path(directory)/'new.csv';a.write_text(old);b.write_text(new)
            return verify(a,b,times)

    def test_formatting_collision_recovers_actual_distinct_times(self):
        old='time,value\n1.228407e-02,3.000000e+00\n1.228407e-02,4.000000e+00\n'
        new='time,value\n1.2284068e-02,3.00000000000000000e+00\n1.2284072e-02,4.00000000000000000e+00\n'
        times,count=self.check(old,new,[.01228407,.01228407]);self.assertEqual(count,4);self.assertLess(times[0],times[1])

    def test_changed_value_or_header_rejected(self):
        old='time,value\n0.000000e+00,3.000000e+00\n'
        with self.assertRaises(ValueError):self.check(old,old.replace('3.000000','3.000001'),[0.])
        with self.assertRaises(ValueError):self.check(old,old.replace('value','other'),[0.])

    def test_actual_binary_collisions_and_missing_rows_rejected(self):
        data='time,value\n0,3\n0,4\n'
        with self.assertRaises(ValueError):self.check(data,data,[0.,0.])
        with self.assertRaises(ValueError):self.check('time,value\n0,3\n','time,value\n',[0.])


class CachedPrecisionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        work = self.root/'work'
        work.mkdir()
        self.history = self.root/'modelT01'
        self.history.write_bytes(b'synthetic binary history')
        (work/self.history.name).write_bytes(self.history.read_bytes())
        legacy = self.history.with_name(self.history.name+'.csv')
        precise = work/legacy.name
        legacy.write_text('time,value\n0.000000e+00,1.234568e+00\n1.000000e+00,2.000000e+00\n')
        precise.write_text('time,value\n0.00000000000000000e+00,1.23456789000000000e+00\n1.00000001000000000e+00,2.00000000000000000e+00\n')
        self.original = self.root/'original.json'
        doc = dict(case='test', time=[0.,1.], channels={'value':[1.234568,2.]}, meta={'normal_termination':True})
        self.original.write_text(json.dumps(doc))
        (self.root/'format_precision.c').write_text(decoder.SHIM)
        (self.root/'format_precision.so').write_bytes(b'synthetic formatting shim')
        self.converter = self.root/'converter'
        self.converter.write_bytes(b'pinned converter represented by mock digest')
        actual_sha = decoder.sha
        mocked = lambda path: decoder.CONVERTER_SHA if Path(path) == self.converter else actual_sha(path)
        self.patcher = patch.object(decoder, 'sha', side_effect=mocked)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        paths = dict(raw_history_sha256=self.history, legacy_csv_sha256=legacy,
                     precise_csv_sha256=precise, converter_sha256=self.converter,
                     format_shim_source_sha256=self.root/'format_precision.c',
                     format_shim_library_sha256=self.root/'format_precision.so', legacy_json_sha256=self.original)
        proof = {name:decoder.sha(path) for name,path in paths.items()}
        proof.update(samples=2,legacy_numeric_values_reproduced=4,channel_values_unchanged=True,
                     legacy_timestamp_roundtrip=True,strictly_increasing_binary_times=True)
        (self.root/'decode.json').write_text(json.dumps(proof))
        doc['time']=[0.,1.00000001]
        doc['meta']['timestamp_precision_decode']=proof
        self.reference=self.root/'reference.json'
        self.reference.write_text(json.dumps(doc))

    def load(self):
        return decoder.verified_reference(self.root,self.original,self.history,self.converter)

    def test_complete_cached_precision_reference_preserves_channel_values(self):
        doc=self.load()
        self.assertEqual(doc['time'],[0.,1.00000001])
        self.assertEqual(doc['channels']['value'],[1.234568,2.])

    def test_jitter_with_same_legacy_roundtrip_is_rejected(self):
        doc=json.loads(self.reference.read_text())
        doc['time'][1]=1.00000002
        self.assertEqual(format(doc['time'][1],'.6e'),'1.000000e+00')
        self.reference.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError,'actual binary timestamps'):
            self.load()

    def test_modified_channel_or_raw_history_is_rejected(self):
        doc=json.loads(self.reference.read_text())
        doc['channels']['value'][1]=3.
        self.reference.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):self.load()
        (self.root/'work'/self.history.name).write_bytes(b'changed binary history')
        with self.assertRaisesRegex(ValueError,'provenance'):self.load()


if __name__=='__main__':unittest.main()
