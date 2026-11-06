"""Preserve the complete original physical surface mapping used by pressure observers."""
from pathlib import Path
import tempfile
import unittest

from audit_leak_pressure_runtime import physical_faces


class PhysicalFaces(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/leak_mat_original'
        self.path = self.root/'run2_LAW19_quads/RBPLI_0000.rad'

    def test_both_original_materials_have_the_same_complete_surface(self):
        first = physical_faces(self.path)
        second = physical_faces(self.root/'law58/RBPLI_0000.rad')
        self.assertEqual(first, second)
        self.assertEqual(sum(len(nodes) == 4 for nodes in first), 588)
        self.assertEqual(sum(len(nodes) == 3 for nodes in first), 24)
        self.assertEqual(len(set(first.values())), 612)

    def test_duplicate_surface_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'deck.rad'
            nodes, element = next((nodes, element) for nodes, element in
                                  physical_faces(self.path).items() if len(nodes) == 4)
            path.write_text(self.path.read_text()+'\n/SHELL/1\n'+
                            ' '.join(map(str, [element, *nodes]))+'\n')
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                physical_faces(path)

    def test_incomplete_surface_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'deck.rad'
            path.write_text('/SHELL/1\n1 1 2 3 4\n')
            with self.assertRaisesRegex(ValueError, 'Every original'):
                physical_faces(path)


if __name__ == '__main__':
    unittest.main()
