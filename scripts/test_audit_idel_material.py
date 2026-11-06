"""Guard NPT3 material evidence against incomplete or changed source observations."""
import copy
import gzip
import json
from pathlib import Path
import unittest

from audit_idel_material import CYCLES, controls


class MaterialEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path('crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/idel7=2/material_runtime_source.json.gz')
        fixture = json.load(gzip.open(path, 'rt'))
        cls.ids = {c['element'] for c in fixture['controls']}
        cls.rows = []
        for c in fixture['controls']:
            head = [c['cycle'], 1, c['element']]
            old, new = c['old'], c['new']
            entry = [0, *head, 0, 0, 2, 2, 3, 1, 0, 0, 0, 0,
                     0, c['area'], c['thickness'], old['thickness'],
                     *c['membrane'], c['shear'][1], c['shear'][0], *c['curvature'],
                     1, 3e-10, 182574.18583505537, .35, 5/6, 0, 0, 0, 0, 1,
                     *old['energy'], *old['force'], *old['moment']]
            exit = [1, *head, new['thickness'], 182574.18583505537, 3e-10,
                    0, 0, 0, 0, 1, 5/6, *new['force'], *new['moment'], *new['energy']]
            cls.rows.extend([entry, exit])
            for tag, state in [(2, old), (3, new)]:
                for i, point in enumerate(state['points'], 1):
                    cls.rows.append([tag, *head, i, *point['stress'], point['plastic']])
        # Processed material record is read once per observed block at startup.
        cls.rows.append([4, 0, 1, min(cls.ids), 0, 1, 2, 0, .1, .2, 1, 1e31, 1e31, 0, 1, 0, 1e20, 1])

    def test_every_original_shell_and_point_is_required(self):
        self.assertEqual(len(controls(self.rows, self.ids)), len(CYCLES)*358)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            controls(self.rows[:-2] + self.rows[-1:], self.ids)

    def test_changed_integration_or_plasticity_flags_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0][8] = 5
        with self.assertRaisesRegex(ValueError, 'flags'):
            controls(rows, self.ids)

    def test_duplicate_point_epoch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            controls(self.rows + [self.rows[2]], self.ids)

    def test_material_parameters_and_nonfinite_histories_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[-1][8] = .11
        with self.assertRaisesRegex(ValueError, 'parameters'):
            controls(rows, self.ids)
        rows = copy.deepcopy(self.rows)
        rows[2][5] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            controls(rows, self.ids)


if __name__ == '__main__':
    unittest.main()
