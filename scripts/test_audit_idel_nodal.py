"""Negative controls for complete consecutive IDEL nodal observations."""
import tempfile
import unittest
from pathlib import Path
from audit_idel_nodal import rows


class NodalTests(unittest.TestCase):
    def check_rows(self, records):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'nodes.txt'
            path.write_text('\n'.join(' '.join(map(str,r)) for r in records)+'\n')
            return rows(path)

    def records(self):
        return [[cycle,0,0,0,0,node,1,1,*([0]*15)]
                for cycle in range(101) for node in range(1,451)]

    def test_full_coverage_is_retained(self):
        self.assertEqual(len(self.check_rows(self.records())),45450)

    def test_missing_and_duplicate_epochs_are_rejected(self):
        data=self.records()
        with self.assertRaises(ValueError):self.check_rows(data[:-1])
        data[-1]=data[0]
        with self.assertRaises(ValueError):self.check_rows(data)

    def test_changed_node_set_is_rejected(self):
        data=self.records();data[-1][5]=451
        with self.assertRaises(ValueError):self.check_rows(data)

    def test_nonfinite_and_fractional_identity_are_rejected(self):
        data=self.records();data[-1][22]=float('nan')
        with self.assertRaises(ValueError):self.check_rows(data)
        data[-1][22]=0;data[-1][5]=450.5
        with self.assertRaises(ValueError):self.check_rows(data)


if __name__=='__main__':unittest.main()
