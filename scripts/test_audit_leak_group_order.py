"""Reject incomplete or malformed source group observations."""
import copy
import json
from pathlib import Path
import unittest

from audit_leak_group_order import groups


class GroupObservations(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original/group_order_source_validation.json'
        self.proof = json.loads(path.read_text())
        self.rows = [[6 if g['kind'] == 'quad' else 4, g['position'], g['position'],
                      g['elements'], 1, g['elements'], g['group'], g['material'],
                      g['property'], g['group'], g['cost']] for g in self.proof['groups']]

    def test_complete_source_group_order(self):
        self.assertEqual(groups(self.rows), self.proof['groups'])
        self.assertEqual([g['group'] for g in groups(self.rows)[6:]], [7, 9, 10, 8])

    def test_missing_duplicate_and_nonfinite_groups_rejected(self):
        for rows in [self.rows[:-1], copy.deepcopy(self.rows)]:
            if len(rows) == 10:
                if rows[0][6] != rows[1][6]:
                    rows[1][6] = rows[0][6]
            with self.assertRaises(ValueError):
                groups(rows)
        rows = copy.deepcopy(self.rows)
        rows[0][10] = float('nan')
        with self.assertRaises(ValueError):
            groups(rows)

    def test_unsorted_costs_and_inconsistent_counts_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[6][10], rows[9][10] = rows[9][10], rows[6][10]
        with self.assertRaises(ValueError):
            groups(rows)
        rows = copy.deepcopy(self.rows)
        rows[0][3] += 1
        with self.assertRaises(ValueError):
            groups(rows)


if __name__ == '__main__':
    unittest.main()
