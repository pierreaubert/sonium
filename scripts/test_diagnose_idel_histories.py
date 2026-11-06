"""Reject incomplete original IDEL force epochs, channels and timestep metadata."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from diagnose_idel_histories import rows,native,CASE


class Histories(unittest.TestCase):
    def setUp(self):
        p=Path('crates/sonium-qa/goldens/miniqa/INTERF/INT_7/idel7=2.json')
        d=json.loads(p.read_text());self.names={k for k in d['channels'] if k not in ('TIME STEP','TIMESTEP')}
        self.records=[dict(time=0.,cycle=0,timestep=.05,original_histories=dict.fromkeys(self.names,0.)),dict(time=.05,cycle=1,timestep=.05,original_histories=dict.fromkeys(self.names,0.))]
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.path=Path(self.directory.name)/'history.jsonl'

    def write(self,records):
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in records));return self.path

    def test_every_physical_channel_and_full_duration_required(self):
        out,count=rows(self.write(self.records),self.names)
        self.assertEqual((len(out),count),(70,2))
        r=copy.deepcopy(self.records);r[1]['original_histories'].pop('PLASTIC WORK')
        with self.assertRaisesRegex(ValueError,'channel'):rows(self.write(r),self.names)
        with self.assertRaisesRegex(ValueError,'END0.05'):rows(self.write(self.records[:1]),self.names)

    def test_skipped_or_inconsistent_epochs_rejected(self):
        r=copy.deepcopy(self.records);r[1]['cycle']=2
        with self.assertRaisesRegex(ValueError,'force epoch'):rows(self.write(r),self.names)
        r=copy.deepcopy(self.records);r[0]['timestep']=.025
        with self.assertRaisesRegex(ValueError,'committed drift'):rows(self.write(r),self.names)
        with self.assertRaisesRegex(ValueError,'maximum'):rows(self.write(self.records),self.names,.01)

    def test_nonfinite_response_rejected(self):
        r=copy.deepcopy(self.records);r[1]['original_histories']['PLASTIC WORK']=float('nan')
        with self.assertRaises(ValueError):rows(self.write(r),self.names)

    def test_unfinished_or_response_driven_jobs_rejected(self):
        for job in [dict(case=CASE,complete=False),dict(case=CASE,complete=True,normal_exit=0,source_response_drives_motion=True)]:
            with self.assertRaisesRegex(ValueError,'independent native'):native(self.path,job,self.names)


if __name__=='__main__':unittest.main()
