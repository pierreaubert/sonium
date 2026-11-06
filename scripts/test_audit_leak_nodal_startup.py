"""Negative controls for complete original nodal phase reconstruction."""
import copy
import unittest

from audit_leak_nodal_startup import CYCLES, epochs


def observations():
    rows = []
    for stage in [0, 1]:
        for cycle in CYCLES:
            if stage == 1 and cycle == 0:
                continue
            previous = cycle if stage == 0 else cycle - 1
            for node in range(1, 603):
                rows.append([float(stage), float(cycle), cycle * .01,
                             0. if previous == 0 else .01, .01, float(node),
                             1., 2., *([0.] * 15)])
    return rows


class NodalPhases(unittest.TestCase):
    def setUp(self):
        self.rows = observations()

    def test_source_counter_advance_pairs_the_same_force_epoch(self):
        result = epochs(self.rows)
        self.assertEqual([e['cycle'] for e in result], CYCLES)
        self.assertIsNotNone(result[0]['nodes'][1]['acceleration'])
        self.assertIsNone(result[3]['nodes'][1]['acceleration'])

    def wall_rows(self):
        before = next(row for row in self.rows if row[0:2] == [0., 0.] and row[5] == 1.)
        after = next(row for row in self.rows if row[0:2] == [1., 1.] and row[5] == 1.)
        before[10] = after[10] = -1.499
        before[13] = -1.
        return before, after

    def test_verified_original_wall_projection_is_retained(self):
        self.wall_rows()
        result = epochs(self.rows, wall_projection=(-1.5, {1}))
        self.assertEqual(result[0]['nodes'][1]['projected_incoming_velocity'], [0., 0., 0.])
        self.assertEqual(result[0]['nodes'][1]['velocity'], [0., 0., -1.])

    def test_velocity_projection_without_original_candidate_is_rejected(self):
        self.wall_rows()
        for wall in [None, (-1.5, {2})]:
            with self.assertRaises(ValueError):
                epochs(self.rows, wall_projection=wall)

    def test_lateral_or_noncrossing_velocity_changes_are_rejected(self):
        before, after = self.wall_rows()
        after[11] = .001
        with self.assertRaises(ValueError):
            epochs(self.rows, wall_projection=(-1.5, {1}))
        after[11] = 0.
        before[10] = after[10] = -1.
        with self.assertRaises(ValueError):
            epochs(self.rows, wall_projection=(-1.5, {1}))

    def test_missing_node_is_rejected(self):
        with self.assertRaises(ValueError):
            epochs(self.rows[:-1])

    def test_duplicate_node_is_rejected(self):
        with self.assertRaises(ValueError):
            epochs(self.rows + [copy.copy(self.rows[0])])

    def test_nonfinite_force_is_rejected(self):
        self.rows[0][-1] = float('nan')
        with self.assertRaises(ValueError):
            epochs(self.rows)

    def test_drift_between_acceleration_and_velocity_is_rejected(self):
        next(row for row in self.rows if row[0:2] == [1., 1.])[8] = 1e-12
        with self.assertRaises(ValueError):
            epochs(self.rows)

    def test_source_clock_phase_mismatch_is_rejected(self):
        next(row for row in self.rows if row[0:2] == [1., 1.])[2] += 1e-8
        with self.assertRaises(ValueError):
            epochs(self.rows)

    def test_mixed_force_epoch_clocks_are_rejected(self):
        self.rows[0][4] += 1e-9
        with self.assertRaises(ValueError):
            epochs(self.rows)


if __name__ == '__main__':
    unittest.main()
