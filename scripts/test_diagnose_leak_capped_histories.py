"""Preserve original LEAK physics and strict source/native history budgets."""
import unittest
from pathlib import Path

from diagnose_leak_capped_histories import cap_pair, engine, compare, admitted_end


class CappedControls(unittest.TestCase):
    def test_new_source_pair_requires_explicit_halving_and_matching_executed_cap(self):
        original = Path('crates/sonium-qa/decks/leak_mat_original/law58/RBPLI_0001.rad').read_text()
        current = original.replace('/TFILE\n0.5', '/TFILE\n0.001') + '\n/DTIX\n0.000015625 0.000015625\n'
        pair = dict(coarse=.00003125, fine=.000015625)
        engine(original, current, 'fine', pair)
        with self.assertRaises(ValueError):
            engine(original, current, 'fine')
        with self.assertRaises(ValueError):
            engine(original, current, 'coarse', pair)
        for invalid in [dict(coarse=0., fine=0.), dict(coarse=1., fine=.4),
                        dict(coarse=float('inf'), fine=float('inf')),
                        dict(coarse=True, fine=.5), dict(fine=.5)]:
            with self.subTest(pair=invalid), self.assertRaises(ValueError):
                cap_pair(invalid)

    def test_only_cap_and_output_density_may_change(self):
        original = Path('crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0001.rad').read_text()
        coarse = original.replace('/TFILE\n0.5', '/TFILE\n0.001')+'\n/DTIX\n0.0000625 0.0000625\n'
        fine = coarse.replace('0.0000625', '0.00003125')
        engine(original, coarse, 'coarse')
        engine(original, fine, 'fine')
        for changed in [coarse.replace('\n40\n', '\n39\n'), coarse+'\n/DT\n0.45 0\n',
                        coarse.replace('0.0000625', '0.00003125'), coarse.replace('/TFILE\n0.001', '/TFILE\n0.01')]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                engine(original, changed, 'coarse')

    def test_short_prefix_requires_explicit_duration_and_never_admits_as_fullEND40(self):
        original = Path('crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0001.rad').read_text()
        current = original.replace('/TFILE\n0.5', '/TFILE\n0.001').replace('/RUN/RBPLI/1\n40','/RUN/RBPLI/1\n0.1')
        current += '\n/DTIX\n0.000000125 0.000000125\n'
        caps=dict(coarse=.000000125,fine=.0000000625)
        engine(original,current,'coarse',caps,end=.1)
        self.assertEqual(admitted_end(.1),100)
        with self.assertRaises(ValueError):engine(original,current,'coarse',caps)
        with self.assertRaises(ValueError):engine(original,current,'coarse',caps,end=.2)
        for end in [True,0.,40.001,.0001,float('nan'),.1005]:
            with self.subTest(end=end),self.assertRaises(ValueError):admitted_end(end)

    def test_all36_histories_are_mandatory(self):
        reference = {str(i): ([0., 1.], [0., 1.]) for i in range(36)}
        self.assertEqual(compare(reference, reference, .001)['passed_histories'], 36)
        with self.assertRaises(ValueError):
            compare(reference, dict(list(reference.items())[:-1]), .001)

    def test_native_temporal_budget_stays_stricter_than_source_budget(self):
        reference = {str(i): ([0., 1.], [1., 1.]) for i in range(36)}
        changed = {str(i): ([0., 1.], [1.005, 1.005]) for i in range(36)}
        self.assertEqual(compare(reference, changed, .01)['passed_histories'], 36)
        self.assertEqual(compare(reference, changed, .001)['passed_histories'], 0)


if __name__ == '__main__':
    unittest.main()
