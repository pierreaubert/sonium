"""Check that source consistency cannot discard failed histories or endpoints."""
import copy
import unittest

from audit_leak_source_subcycle import compare, exact


class SubcycleHistoryTests(unittest.TestCase):
    def setUp(self):
        self.doc = dict(case='LOIS/LEAK_MAT/run2_LAW19_quads',time=[0.,.05,.1],
                        channels={str(i):{'values':[0.,1.,2.]} for i in range(36)})
        self.doc['channels']['TIME STEP'] = {'values':[1e-7]*3}

    def test_one_failed_physical_history_is_retained(self):
        changed = copy.deepcopy(self.doc)
        changed['channels']['35']['values'] = [0.,2.,4.]
        result = compare(changed,self.doc,.001,.1)
        self.assertEqual(result['passed_histories'],35)
        self.assertGreater(result['budgets']['35'],1.)

    def test_missing_history_and_incomplete_endpoint_are_rejected(self):
        changed = copy.deepcopy(self.doc)
        del changed['channels']['35']
        with self.assertRaises(ValueError):
            compare(changed,self.doc,.001,.1)
        changed = copy.deepcopy(self.doc)
        changed['time'][-1] = .09
        with self.assertRaises(ValueError):
            compare(changed,self.doc,.001,.1)

    def test_default_path_requires_exact_timestep_channel_too(self):
        changed = copy.deepcopy(self.doc)
        self.assertTrue(exact(changed,self.doc))
        changed['channels']['TIME STEP']['values'][1] *= 2.
        self.assertFalse(exact(changed,self.doc))


if __name__ == '__main__':
    unittest.main()
