"""Check the source observer's force/velocity phase pairing and restoration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from probe_leak_nodal_startup import RELATIVE, prepare, restore


class ObserverTests(unittest.TestCase):
    def test_custom_cycles_observe_each_force_and_its_following_velocity_phase(self):
        original = (b'              CHARACTER*13 CDUM\n'
                    b'                CALL ACCELE(NODES%A\n'
                    b'                CALL VELOCITY(\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'build' / RELATIVE
            source.parent.mkdir(parents=True)
            source.write_bytes(original)
            with patch('probe_leak_nodal_startup.subprocess.check_output', return_value=original):
                proof = prepare(root / 'vendor', root / 'build', root / 'observer', True, [0, 151, 200])
            instrumented = source.read_text()
            force, velocity = instrumented.split('                CALL ACCELE(NODES%A')
            self.assertIn('NCYCLE.EQ.151', force)
            self.assertIn('NCYCLE.EQ.200', force)
            self.assertIn('NCYCLE.EQ.152', velocity)
            self.assertIn('NCYCLE.EQ.201', velocity)
            self.assertEqual(proof['cycles'], [0, 151, 200])
            self.assertIn('cycle200', proof['scope'])
            restore(root / 'build', root / 'observer')
            self.assertEqual(source.read_bytes(), original)

    def test_invalid_cycles_are_rejected_before_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for cycles in ([], [1], [0, -1], [0, 2, 1], [0, 1, 1], [0, 5001], [0, 1.5]):
                with self.subTest(cycles=cycles), self.assertRaises(ValueError):
                    prepare(root, root, root / 'observer', True, cycles)
            with self.assertRaises(ValueError):
                prepare(root, root, root / 'observer', False, [0])
            self.assertFalse((root / 'observer').exists())


if __name__ == '__main__':
    unittest.main()
