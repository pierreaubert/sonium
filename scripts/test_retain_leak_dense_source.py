"""Preserve original LEAK physics while densifying observations."""
from pathlib import Path
import unittest

from retain_leak_dense_source import engine


class DenseOriginal(unittest.TestCase):
    def test_only_output_density_can_change(self):
        original = Path('crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0001.rad').read_text()
        current = original.replace('/TFILE\n0.5', '/TFILE\n1e-9')
        engine(original, current)
        for changed in [current.replace('\n40\n', '\n39\n'), current+'\n/DT\n0.45 0\n',
                        current+'\n/DTIX\n0.001 0.001\n', current.replace('1e-9', '0.001')]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                engine(original, changed)


if __name__ == '__main__':
    unittest.main()
