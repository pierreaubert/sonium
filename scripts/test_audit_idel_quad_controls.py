"""Reject wrong hourglass dispatch and incomplete IDEL caller evidence."""
import copy
import gzip
import json
from pathlib import Path
import unittest
from audit_idel_quad_controls import controls


class CallerEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path('crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/quad_caller_source.json.gz')
        d=json.load(gzip.open(p,'rt'));cls.rows=d['records'];cls.ids={r[1] for r in cls.rows}

    def test_original_dispatch_and_inactive_storage(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:r[32:34]=[float('nan'),float('inf')]
        retained, flags=controls(rows,self.ids)
        self.assertEqual(flags['ihbe'],2)
        self.assertTrue(all(r[32:34]==[None,None] for r in retained))

    def test_wrong_chvis_branch_rejected(self):
        rows=copy.deepcopy(self.rows);rows[0][4]=3
        with self.assertRaisesRegex(ValueError,'ihbe'):controls(rows,self.ids)

    def test_missing_or_duplicate_element_rejected(self):
        with self.assertRaisesRegex(ValueError,'Incomplete'):controls(self.rows[:-1],self.ids)
        rows=copy.deepcopy(self.rows);rows[1]=rows[0]
        with self.assertRaisesRegex(ValueError,'duplicate'):controls(rows,self.ids)

    def test_nonfinite_active_storage_rejected(self):
        rows=copy.deepcopy(self.rows);rows[0][34]=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):controls(rows,self.ids)


if __name__=='__main__':unittest.main()
