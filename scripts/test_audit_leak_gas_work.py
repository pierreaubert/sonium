"""Independent caloric identities and fail-closed source-scope checks."""
import copy
import gzip
import json
import math
import unittest

from audit_leak_gas_work import (FIXTURE, analyze, audit, caloric_increment, gases,
                                 internal, linearization_defect, step_work)


class GasWorkTests(unittest.TestCase):
    def test_exact_caloric_integral_matches_independent_gauss_quadrature(self):
        # Eight-point Gauss integrates the polynomial terms exactly; the smooth
        # inverse-square term is resolved at this modest temperature interval.
        nodes = [.1834346424956498, .525532409916329, .7966664774136267, .9602898564975363]
        weights = [.362683783378362, .3137066458778873, .2223810344533745, .1012285362903763]
        for gas in gases():
            cp, constant = gas
            a, b, c, d, e, f = cp
            def cv(t):
                return a+b*t+c*t*t+d*t**3+e/(t*t)+f*t**4-constant
            for old, new in [(295., 315.), (315., 295.)]:
                mid, half = (old+new)/2, (new-old)/2
                integral = half*math.fsum(w*(cv(mid-half*x)+cv(mid+half*x))
                                          for x, w in zip(nodes, weights))
                self.assertAlmostEqual(caloric_increment(gas, old, new)/integral, 1., places=14)

    def test_constant_heat_capacity_has_zero_linearization_defect(self):
        gas = ((5., 0., 0., 0., 0., 0.), 2.)
        self.assertEqual(caloric_increment(gas, 300., 400.), 300.)
        self.assertEqual(linearization_defect(gas, 300., 400.), 0.)

    def test_nonlinear_caloric_defect_is_retained_without_residual_fitting(self):
        gas = ((5., .02, 0., 0., 0., 0.), 2.)
        old = [0.]*21
        old[1], old[2], old[6] = 300., 2., 2.
        new = old.copy()
        new[1] = 310.
        # Source linearizes cv at300: 2*(5+.02*300-2)*10=180.
        new[9] = 180.
        result = step_work(old, new, 0., [0.]*6, 1., [gas]*6)
        self.assertAlmostEqual(result['exact_internal_energy_change'], 182.)
        self.assertAlmostEqual(result['raw_first_law_residual'], 2.)
        self.assertAlmostEqual(result['caloric_linearization_defect'], 2.)
        self.assertAlmostEqual(result['independent_component_closure'], 0.)

    def test_small_temperature_drift_preserves_quadratic_defect(self):
        gas = ((5., .02, 0., 0., 0., 0.), 2.)
        old, new = 300., 300.+1e-8
        expected = .01*(new-old)**2
        self.assertEqual(linearization_defect(gas, old, new), expected)
        self.assertGreater(expected, 0.)

    def test_all_pinned_observations_close_but_do_not_certify_case(self):
        result = audit()
        self.assertEqual(result['checked_drifts'], 1320)
        self.assertEqual(len(result['results']), 8)
        self.assertLess(max(r['maximum_scaled_closure'] for r in result['results']), 1e-10)
        self.assertTrue(any(abs(r['cumulative_caloric_linearization_defect']) > 1e-6
                            for r in result['results']))
        self.assertFalse(result['full_case_qualified'])
        self.assertFalse(result['physical_work_certified'])

    def test_missing_epoch_or_corrupted_energy_cannot_pass(self):
        data = json.loads(gzip.decompress(FIXTURE.read_bytes()))
        for modification in ('missing', 'energy', 'mass', 'nonfinite'):
            altered = copy.deepcopy(data)
            if modification == 'missing':
                altered['histories'][0]['steps'].pop(50)
            else:
                index = {'energy': 9, 'mass': 2, 'nonfinite': 1}[modification]
                altered['histories'][0]['steps'][50]['response'][index] += (
                    float('nan') if modification == 'nonfinite' else 1.)
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                analyze(altered)


if __name__ == '__main__':
    unittest.main()
