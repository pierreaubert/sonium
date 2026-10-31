"""Reject missing/nonfinite histories and preserve every comparison knot."""
import math
import unittest
from diagnose_python_tube import history_budget, interpolate


class HistoryTests(unittest.TestCase):
    def test_union_grid_catches_excursion_missing_from_other_grid(self):
        self.assertGreater(history_budget([0., .5, 1.], [0., 1., 0.],
                                          [0., 1.], [0., 0.], .01), 1.)

    def test_rms_contract_uses_duration_and_absolute_floor(self):
        self.assertAlmostEqual(history_budget([0., 2.], [2e-8, 2e-8],
                                              [0., 2.], [0., 0.], .01), 2.)
        self.assertAlmostEqual(history_budget([0., 2.], [1.01, 1.01],
                                              [0., 2.], [1., 1.], .01),
                               .01 / (.01 + 1e-8))

    def test_invalid_observations_are_rejected(self):
        for values in ([0., math.nan], [math.inf, 0.]):
            with self.assertRaises(ValueError):
                history_budget([0., 1.], values, [0., 1.], [0., 0.], .01)
        for times in ([0., 0.], [1., 0.], [0., math.nan]):
            with self.assertRaises(ValueError):
                interpolate(times, [0., 0.], [.5])
        with self.assertRaises(ValueError):
            interpolate([0., 1.], [0., 1.], [2.])
        with self.assertRaises(ValueError):
            history_budget([.1, 1.], [0., 0.], [0., 1.], [0., 0.], .01)


if __name__ == '__main__':
    unittest.main()
