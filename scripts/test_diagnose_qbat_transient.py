import unittest

import numpy as np

from diagnose_qbat_transient import budget


class ExactHistoryNormTests(unittest.TestCase):
    def test_between_reference_knots_is_not_hidden(self):
        value = budget(([0.,1.,2.],[0.,1.,0.]),([0.,2.],[0.,0.]),.01)
        self.assertAlmostEqual(value, np.sqrt(1./3.)/1e-8, places=6)

    def test_redundant_knots_preserve_norm(self):
        a = ([0.,1.,2.],[0.,1.,0.])
        b = ([0.,.25,1.,1.75,2.],[0.,.25,1.,.25,0.])
        self.assertLess(budget(a,b,.001),1e-12)

    def test_unshared_last_interval_is_not_extrapolated(self):
        self.assertEqual(budget(([0.,1.,2.],[1.,1.,100.]),([0.,1.],[1.,1.]),.01),0.)

    def test_nonfinite_and_duplicate_grids_are_rejected(self):
        for time,values in [([0.,0.],[0.,0.]),([0.,1.],[0.,float('nan')])]:
            with self.assertRaises(ValueError):
                budget((time,values),([0.,1.],[0.,0.]),.01)


if __name__ == "__main__":
    unittest.main()
