"""Independent virtual-work identities and original source admission checks."""
import copy
import gzip
import json
import unittest

from audit_leak_pressure_work import (DIRECTORY, PHYSICAL, SOURCES, analyze_epoch,
                                      analyze_source, audit, face_drift_work, face_power)


def epoch(points, velocity):
    return dict(cycle=0, time=0., nodes={str(i): dict(position=p, velocity=v)
                for i, (p, v) in enumerate(zip(points, velocity, strict=True))})


class PressurePowerTests(unittest.TestCase):
    def test_finite_affine_expansion_separates_explicit_quadrature_error(self):
        points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        displacement = [[.1*x, -.1*y, .05*z] for x, y, z in points]
        faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
        rows = [face_drift_work([points[n] for n in face],
                                [displacement[n] for n in face], 2.) for face in faces]
        totals = {key: sum(row[key] for row in rows) for key in rows[0]}
        self.assertAlmostEqual(totals['explicit_applied_work'], 2.*.05/6., places=14)
        self.assertAlmostEqual(totals['physical_volume_work'], 2.*(.0395)/6., places=14)
        self.assertAlmostEqual(totals['spatial_lumping_defect'], 0., places=14)
        self.assertAlmostEqual(totals['explicit_time_quadrature_defect'], 2.*.0105/6., places=14)
        self.assertAlmostEqual(totals['component_closure_error'], 0., places=14)

    def test_closed_tetrahedron_affine_and_nonaffine_virtual_work(self):
        points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        faces = [dict(nodes=n) for n in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
        for velocity, expected in [([[x, 2*y, 3*z] for x, y, z in points], 1.),
                                   ([[1., 2., 3.], [4., 0., 0.], [0., 5., 0.], [0., 0., 6.]], 1.5)]:
            result = analyze_epoch(epoch(points, velocity), faces)
            self.assertAlmostEqual(result['volume'], 1./6., places=14)
            for field in ['unit_pressure_nodal_power', 'analytic_volume_rate', 'complex_step_volume_rate']:
                self.assertAlmostEqual(result[field], expected, places=14)

    def test_warped_quad_geometry_defect_remains_visible(self):
        points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                  [0., 0., 1.], [1., 0., 1.], [1., 1., 1.2], [0., 1., 1.]]
        velocity = [[0., 0., 0.] for _ in points]
        velocity[4] = [.1, .2, .3]
        faces = [dict(nodes=n) for n in [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                                        [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]]
        result = analyze_epoch(epoch(points, velocity), faces)
        self.assertGreater(abs(result['pressure_geometry_power_defect']), 1e-5)
        self.assertLess(result['normalized_derivative_error'], 1e-14)

    def test_nonfinite_or_collapsed_faces_are_rejected(self):
        points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
        with self.assertRaises(ValueError):
            face_power(points, [[float('nan'), 0., 0.]]*3)
        with self.assertRaises(ValueError):
            face_power([points[0]]*3, [[0., 0., 0.]]*3)

    def test_complete_original_observations_do_not_certify_full_energy(self):
        result = audit()
        self.assertFalse(result['physical_work_certified'])
        self.assertFalse(result['full_case_qualified'])
        for report in result['results'].values():
            self.assertEqual(report['force_epochs'], 23)
            self.assertEqual(report['pressure_faces'], 612)
            self.assertGreater(report['worst']['relative_pressure_geometry_power_defect'], 0.)

    def test_missing_nodes_or_feedback_claims_are_rejected(self):
        mesh = json.loads(PHYSICAL.read_bytes())
        case, name, _, count = SOURCES[0]
        source = json.loads(gzip.decompress((DIRECTORY/name).read_bytes()))
        changed = copy.deepcopy(source)
        del changed['epochs'][0]['nodes']['1']
        with self.assertRaises(ValueError):
            analyze_source(changed, mesh, case, count)
        source['source_response_drives_motion'] = True
        with self.assertRaises(ValueError):
            analyze_source(source, mesh, case, count)


if __name__ == '__main__':
    unittest.main()
