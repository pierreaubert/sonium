"""Protect observed inactive drilling flags and original triangle coverage."""
import unittest
from audit_idel_triangle import controls


class TriangleTests(unittest.TestCase):
    def records(self):
        return [[1,c,e,0,2,1,*([0]*15)] for c in (10,100) for e in range(356,364)]

    def test_original_inactive_branch_is_retained(self):
        self.assertEqual(len(controls(self.records())),16)

    def test_active_drilling_or_changed_formulation_is_rejected(self):
        for column,value in [(3,2),(4,3),(5,0)]:
            data=self.records();data[0][column]=value
            with self.assertRaises(ValueError):controls(data)

    def test_missing_duplicate_and_nonfinite_records_are_rejected(self):
        data=self.records()
        with self.assertRaises(ValueError):controls(data[:-1])
        data[-1]=data[0]
        with self.assertRaises(ValueError):controls(data)
        data=self.records();data[0][-1]=float('nan')
        with self.assertRaises(ValueError):controls(data)
        data=self.records();data[0]=[1]
        with self.assertRaises(ValueError):controls(data)


if __name__=='__main__':unittest.main()
