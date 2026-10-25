"""Reject incomparable or inaccurate reference runs before publishing speedups."""

import copy
import unittest

import freefem_benchmarks as bench


def report(sonium=2., freefem=4.):
    pressures = [dict(source_idx=0, listener_idx=0, freq_idx=0, freq_hz=30., re=1., im=2.)]
    return dict(problem=dict(mesh_source='sonium', exported_mesh=dict(nodes=10, tetrahedra=12),
                             source_model='gaussian', source_directivity='isotropic',
                             gmres_tolerance=1e-6, frequencies=[30.], max_l2_relative=.01,
                             scenario='room'),
                sonium=dict(wall_clock_s=sonium, max_residual=1e-8),
                freefem=dict(wall_clock_s=freefem, freefem_solve_s=200.),
                metrics=dict(l2_rel=0.), sonium_pressures=copy.deepcopy(pressures),
                freefem_pressures=copy.deepcopy(pressures))


class FreefemBenchmarkTests(unittest.TestCase):
    def test_reference_accuracy_is_recomputed(self):
        value = report()
        value['sonium_pressures'][0]['re'] = 10.
        with self.assertRaisesRegex(ValueError, 'pressure L2'):
            bench.validate_report(value)

    def test_missing_reference_is_rejected(self):
        value = report()
        value['freefem'] = None
        with self.assertRaisesRegex(ValueError, 'completed FreeFEM'):
            bench.validate_report(value)

    def test_different_mesh_is_rejected(self):
        value = report()
        value['problem']['mesh_source'] = 'freefem-cube'
        with self.assertRaisesRegex(ValueError, 'same exported mesh'):
            bench.validate_report(value)

    def test_nonfinite_timing_and_failed_solver_are_rejected(self):
        for field, invalid in [('wall_clock_s', float('nan')), ('max_residual', .1)]:
            value = report()
            value['sonium'][field] = invalid
            with self.assertRaises(ValueError):
                bench.validate_report(value)

    def test_mismatched_pressure_indices_are_rejected(self):
        value = report()
        value['freefem_pressures'][0]['listener_idx'] = 1
        with self.assertRaisesRegex(ValueError, 'indices do not match'):
            bench.validate_report(value)

    def test_median_wall_times_determine_speedup(self):
        bundle = dict(schema=bench.SCHEMA, measured_at='today', hardware='CPU', provenance={},
                      cases=[dict(cpu_budget=1, warmups=1,
                                  samples=[report(1., 5.), report(2., 4.), report(30., 3.)])])
        row = bench.build_site_data(bundle)['rows'][0]
        self.assertEqual(row['sonium_wall_s'], 2.)
        self.assertEqual(row['freefem_wall_s'], 4.)
        self.assertEqual(row['speedup'], 2.)


if __name__ == '__main__':
    unittest.main()
