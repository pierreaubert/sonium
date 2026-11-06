"""Independent contact primitives, power identities and corrupted-source controls."""
import copy
import gzip
import json
import math
import unittest

from audit_leak_contact_work import (DIRECTORY,audit,elastic_force,primitive,
                                    type11_controls,type11_runtime,type7_runtime)


def source(name):
    return json.loads(gzip.decompress((DIRECTORY/name).read_bytes()))


class ContactWorkTests(unittest.TestCase):
    def test_finite_gap_potential_matches_independent_force_quadrature(self):
        nodes=[.1834346424956498,.525532409916329,.7966664774136267,.9602898564975363]
        weights=[.362683783378362,.3137066458778873,.2223810344533745,.1012285362903763]
        for k,gap,overlap in [(3.,2.,.1),(.114,2.,.001),(.065,1.8,.3)]:
            mid=overlap/2
            integral=mid*math.fsum(w*(elastic_force(k,gap,mid-mid*x)+
                                     elastic_force(k,gap,mid+mid*x)) for x,w in zip(nodes,weights))
            self.assertAlmostEqual(primitive(k,gap,overlap)/integral,1.,places=13)

    def test_small_overlap_retains_positive_quadratic_potential(self):
        for overlap in [1e-12,1e-30]:
            value=primitive(3.,2.,overlap)
            self.assertGreater(value,0.)
            self.assertAlmostEqual(value/(.25*3.*overlap*overlap),1.,places=11)
        self.assertEqual(primitive(3.,2.,0.),0.)

    def test_nonfinite_negative_and_saturated_primitive_inputs_are_rejected(self):
        for args in [(1.,0.,0.),(-1.,2.,1.),(1.,2.,2.),(1.,2.,-1.),
                     (1.,2.,float('nan')),(True,2.,1.)]:
            with self.subTest(args=args),self.assertRaises(ValueError):primitive(*args)

    def test_all_source_points_retain_interpolation_defect_without_case_promotion(self):
        result=audit()
        self.assertFalse(result['full_case_qualified'])
        self.assertFalse(result['physical_work_certified'])
        r=result['results']
        self.assertEqual(r['type11_source.json.gz']['active'],738)
        self.assertEqual(r['contact_startup/type11_runtime.json.gz']['controls'],1805)
        self.assertEqual(r['fabric58_type7_runtime.json.gz']['controls'],1640)
        worst=r['fabric58_type7_runtime.json.gz']['worst_interpolation_defect']
        self.assertGreater(abs(worst['raw_power_defect']),1e-8)
        self.assertAlmostEqual(worst['raw_power_defect'],worst['predicted_interpolation_defect'],places=17)
        self.assertFalse(r['type11_source.json.gz']['deactivation_energy_certified'])

    def test_corrupted_type11_energy_force_and_runtime_power_are_rejected(self):
        data=source('type11_source.json.gz')
        active=next(i for i,c in enumerate(data['controls']) if c['deactivated']!=-1 and c['response'][7]>0.)
        for index in [11,12,14]:
            changed=copy.deepcopy(data);changed['controls'][active]['response'][index]+=1.
            with self.subTest(index=index),self.assertRaises(ValueError):type11_controls(changed)
        data=source('contact_startup/type11_runtime.json.gz')
        for index in [43,44]:
            changed=copy.deepcopy(data);changed['controls'][0]['output'][index]+=1.
            with self.subTest(index=index),self.assertRaises(ValueError):type11_runtime(changed)

    def test_type7_corrupt_forces_velocity_or_input_scope_are_rejected(self):
        data=source('fabric58_type7_runtime.json.gz')
        for index in [11,19,34,35]:
            changed=copy.deepcopy(data);changed['rows'][0][index]+=1.
            with self.subTest(index=index),self.assertRaises(ValueError):type7_runtime(changed)
        changed=copy.deepcopy(data);changed['rows'][0][63]=float('nan')
        with self.assertRaises(ValueError):type7_runtime(changed)
        changed=copy.deepcopy(data);changed['physical_work_certified']=True
        with self.assertRaises(ValueError):type7_runtime(changed)


if __name__=='__main__':unittest.main()
