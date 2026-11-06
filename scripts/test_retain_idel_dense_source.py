"""Reject missing or changed historical values when admitting denser source output."""
import copy
import unittest
from prepare_idel_dense_source import cadence
from retain_idel_dense_source import unchanged_samples


class DenseSourceTests(unittest.TestCase):
    def setUp(self):
        self.old=dict(time=[0.,1.],channels={'a':dict(values=[1.,2.]),'b':dict(values=[3.,4.])})
        self.dense=dict(time=[0.,.5,1.],channels={'a':dict(values=[1.,1.5,2.]),'b':dict(values=[3.,3.5,4.])})

    def test_every_earlier_value_is_retained(self):
        self.assertEqual(unchanged_samples(self.old,self.dense),4)

    def test_changed_or_missing_original_values_rejected(self):
        d=copy.deepcopy(self.dense);d['channels']['b']['values'][2]+=1e-6
        with self.assertRaises(ValueError):unchanged_samples(self.old,d)
        d=copy.deepcopy(self.dense);d['time'][2]=2.
        with self.assertRaises(ValueError):unchanged_samples(self.old,d)

    def test_changed_channel_coverage_or_ambiguous_epochs_rejected(self):
        d=copy.deepcopy(self.dense);del d['channels']['b']
        with self.assertRaises(ValueError):unchanged_samples(self.old,d)
        d=copy.deepcopy(self.dense);d['time'][1]=0.
        with self.assertRaises(ValueError):unchanged_samples(self.old,d)

    def test_only_single_output_card_is_rewritten(self):
        before='/RUN/model/1\n0.05\n/TFILE/4\n# interval\n1e-5\n/STOP\n'
        self.assertEqual(cadence(before,1e-12),before.replace('1e-5','9.9999999999999998e-13'))
        with self.assertRaises(ValueError):cadence('/TFILE/4\n/STOP\n',1e-12)
        with self.assertRaises(ValueError):cadence(before+before,1e-12)


if __name__=='__main__':unittest.main()
