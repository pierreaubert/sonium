"""Protect active LAW58 observations while excluding undefined small-strain storage."""
import tempfile
import unittest
from pathlib import Path

from audit_fabric58_numerical_controls import rows


class NumericalTraceAudit(unittest.TestCase):
    def test_only_explicitly_unused_smstr_slots_may_be_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'trace.txt'
            for i in range(49):
                fields=['1']*49
                fields[i]='NaN'
                p.write_text(' '.join(fields)+'\n')
                if 34<=i<40:
                    parsed=rows(p,49,1,range(34,40))
                    self.assertEqual(parsed[0][34:40],[None]*6)
                else:
                    with self.assertRaises(ValueError):rows(p,49,1,range(34,40))

    def test_finite_unused_storage_is_also_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'trace.txt';p.write_text(' '.join(['1']*49)+'\n')
            parsed=rows(p,49,1,range(34,40))
            self.assertEqual(parsed[0][:34],[1.]*34)
            self.assertEqual(parsed[0][34:40],[None]*6)
            self.assertEqual(parsed[0][40:],[1.]*9)

    def test_missing_duplicate_short_and_nonfinite_active_records_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'trace.txt'
            for text in ['', ' '.join(['1']*48), (' '.join(['1']*49)+'\n')*2,
                         ' '.join(['Infinity']+['1']*48)]:
                with self.subTest(text=text[:30]):
                    p.write_text(text)
                    with self.assertRaises(ValueError):rows(p,49,1,range(34,40))


if __name__=='__main__':unittest.main()
