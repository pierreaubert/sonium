"""Guard the frozen model and independent controls in the full BOXBEAM audit."""
import copy
import unittest

from audit_boxbeam_matching_target import CAPS, completed, controls


class MatchingTargetTests(unittest.TestCase):
    def jobs(self):
        return [dict(level=level,maximum_dt=cap,target=CAPS[0],factor=.67,
                     native_tolerance=1e-11,end=8.01,work_enabled=True,
                     source_response_drives_motion=False,full_case_qualified=False,
                     physical_work_certified=False,files={'physical.rs':'frozen'},
                     executable_sha256='same-executable')
                for level,cap in zip(['coarse','fine'],CAPS)]

    def test_cap_alone_must_change_between_levels(self):
        jobs = self.jobs()
        controls(jobs)
        for key,value in [('target',CAPS[1]),('maximum_dt',CAPS[0]),
                          ('factor',.7),('native_tolerance',1e-7),('end',8.)]:
            changed = copy.deepcopy(jobs)
            changed[1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                controls(changed)

    def test_source_changes_disabled_work_and_response_forcing_are_rejected(self):
        jobs = self.jobs()
        for key,value in [('files',{'physical.rs':'changed'}),('executable_sha256','changed'),
                          ('work_enabled',False),('source_response_drives_motion',True),
                          ('full_case_qualified',True),('physical_work_certified',True)]:
            changed = copy.deepcopy(jobs)
            changed[1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                controls(changed)

    def test_incomplete_or_failed_runs_cannot_be_normalized(self):
        for job in [dict(complete=False,normal_exit=0),dict(complete=True,normal_exit=1)]:
            with self.assertRaises(ValueError):
                completed(job)


if __name__ == '__main__':
    unittest.main()
