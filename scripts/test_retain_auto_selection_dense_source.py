"""Keep dense auto-selection references tied to original physics and real caps."""
import gzip
import json
import unittest
import tempfile
from pathlib import Path

from retain_auto_selection_dense_source import DIRECTORY, EXES, PIN, STARTER, REFINEMENT, audit_history, engine, retain_finer
from audit_auto_selection_runtime import canonical


class DenseSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = (DIRECTORY/'original_engine.rad').read_text()
        with gzip.open(DIRECTORY/'source_v4_fine_reference.json.gz', 'rt') as stream:
            cls.names = canonical(json.load(stream))

    def test_prepared_engine_changes_only_admitted_numerical_controls(self):
        current = self.original.replace('0.7 3e-7', '0.7 1.8749999999999999e-08')
        current = current.replace('1.000000e-004', '1e-6')+'\n/DTIX\n1e-8 1e-8\n'
        engine(self.original, current, 1e-8)
        engine(self.original, current.replace('1e-8 1e-8','2.5e-9 2.5e-9'), 2.5e-9)
        engine(self.original, current.replace('1e-8 1e-8','1.25e-9 1.25e-9'), 1.25e-9)
        for bad in [current.replace('0.015', '0.014'), current+'\n/RWALL/1\n',
                    current.replace('0.7 1.8749999999999999e-08', '0.7 3e-7'),
                    current.replace('1e-8 1e-8', '5e-9 5e-9')]:
            with self.assertRaises(ValueError):
                engine(self.original, bad, 1e-8)

    def test_additional_reference_cannot_be_retained_from_live_or_failed_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'fine').mkdir()
            with self.assertRaisesRegex(ValueError,'normal exit'):
                retain_finer(root,root)
            (root/'fine/exit-status').write_text('1\n')
            with self.assertRaisesRegex(ValueError,'normal exit'):
                retain_finer(root,root)

    def test_admitted_manifest_caps_match_actual_recorded_timesteps(self):
        proof=json.loads(REFINEMENT.read_text())
        for job in proof['jobs']:
            with gzip.open(job['reference_artifact'],'rt') as stream:
                recorded=canonical(json.load(stream))['TIME STEP']
            with self.subTest(level=job['level']):
                self.assertEqual(job['maximum_dt'],job['refinement'])
                self.assertEqual(job['maximum_dt'],min(recorded))
                self.assertEqual(job['maximum_dt'],max(recorded))

    def fixture(self):
        inputs = {'tstpeel_AUTOPART_0000.rad': STARTER, 'tstpeel_AUTOPART_0001.rad': 'refined-engine'}
        meta = dict(normal_termination=True, engine_commit=PIN, threads=1, np=1,
                    decimation=None, engine_decks=['tstpeel_AUTOPART_0001.rad'],
                    deck_sha256=dict(starter=STARTER, engine='refined-engine'),
                    exe_sha256=dict(engine=EXES['engine_linux64_gf'],starter=EXES['starter_linux64_gf'],
                                    th_to_csv=EXES['th_to_csv_linux64_gf']))
        zeros = [0.]*15000
        channels = {name: {'values': zeros} for name in self.names}
        channels['TIME STEP'] = {'values': [1e-8]*15000}
        doc = dict(case='AMS/auto_element_selection',meta=meta,time=[i*1e-6 for i in range(15000)],channels=channels)
        return doc,dict(maximum_dt=1e-8),inputs

    def test_dense_reference_retains_every_original_physical_history(self):
        doc,job,inputs=self.fixture()
        self.assertEqual(len(audit_history(doc,job,inputs)),175)

    def test_source_completion_and_input_identity_cannot_be_changed(self):
        for key,value in [('normal_termination',False),('engine_commit','changed'),('threads',2),
                          ('decimation',10),('engine_decks',['different.rad'])]:
            doc,job,inputs=self.fixture()
            doc['meta'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit_history(doc,job,inputs)

    def test_missing_epochs_or_inactive_cap_cannot_pass(self):
        doc,job,inputs=self.fixture()
        doc['time'].pop()
        with self.assertRaises(ValueError):audit_history(doc,job,inputs)
        doc,job,inputs=self.fixture()
        doc['channels']['TIME STEP']['values']=[5e-9]*15000
        with self.assertRaises(ValueError):audit_history(doc,job,inputs)

    def test_nonfinite_or_changed_physical_mass_is_rejected(self):
        for value in [float('nan'),1e-6]:
            doc,job,inputs=self.fixture()
            doc['channels']['ADDED MASS']={'values':[value]*15000}
            with self.subTest(value=value),self.assertRaises(ValueError):
                audit_history(doc,job,inputs)


if __name__ == '__main__':
    unittest.main()
