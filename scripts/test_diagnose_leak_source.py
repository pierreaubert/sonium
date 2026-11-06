"""Protect original LEAK source identity and unchanged convergence thresholds."""
import json
from pathlib import Path
import unittest
from diagnose_leak_source import audit,load

ROOT=Path(__file__).resolve().parents[1]
CASE='LOIS/LEAK_MAT/run2_LAW19_quads'
FIXTURE=ROOT/'crates/sonium-qa/goldens/miniqa-refined'/CASE


class SourceRefinementTests(unittest.TestCase):
    def setUp(self):
        # Retained job records are provenance controls; fixtures hold their inputs.
        old=FIXTURE/'coarse_reference.json.gz';fine=FIXTURE/'fine_reference.json.gz'
        self.legacy_paths=[old,fine]
        from diagnose_leak_source import REFERENCE_STATE,QADIAGS,STARTERS,DECKS_BY_SCALE
        def job(level,scale):
            h=DECKS_BY_SCALE[scale]
            return dict(case=CASE,level=level,scale=scale,end=40,output_interval=.01,reference_state_sha256=REFERENCE_STATE,engine_deck_sha256=h,executed_input_sha256={'RBPLI_0000.rad':STARTERS[CASE],'RBPLI_0001.rad':h,'REFSTA_file':REFERENCE_STATE,'qadiags.inc':QADIAGS})
        self.legacy_jobs=[job('coarse',.45),job('fine',.225)]
        self.jobs=[job('coarse',.1125),job('fine',.05625)]
        self.paths=[FIXTURE/'scale_0p1125_reference.json.gz',FIXTURE/'scale_0p05625_reference.json.gz']

    def test_legacy_pair_still_reproduces_all_original_budgets(self):
        result=audit(self.legacy_paths,self.legacy_jobs)
        original=json.loads((FIXTURE/'source_convergence.json').read_text())
        self.assertEqual(result['budgets'],original['budgets']);self.assertEqual(result['passed_histories'],21)

    def test_finer_pair_keeps_every_history_and_does_not_qualify_case(self):
        result=audit(self.paths,self.jobs)
        self.assertEqual(len(result['budgets']),36);self.assertFalse(result['verified']);self.assertFalse(result['physical_work_certified'])

    def test_unpinned_time_step_card_is_rejected(self):
        self.jobs[0]['engine_deck_sha256']='bad'
        with self.assertRaises(ValueError):load(self.paths[0],self.jobs[0])

    def test_changed_physical_reference_state_is_rejected(self):
        self.jobs[0]['reference_state_sha256']='bad'
        with self.assertRaises(ValueError):load(self.paths[0],self.jobs[0])

    def test_changed_executed_physical_starter_is_rejected(self):
        self.jobs[0]['executed_input_sha256']['RBPLI_0000.rad']='bad'
        with self.assertRaises(ValueError):load(self.paths[0],self.jobs[0])

    def test_unadmitted_refinement_pair_is_rejected(self):
        self.jobs[1]['scale']=.01
        with self.assertRaises(ValueError):audit(self.paths,self.jobs)

    def test_failed_or_incomplete_job_cannot_reuse_a_normal_reference(self):
        for status in [{'complete':False}, {'source_error_termination':True}]:
            with self.subTest(status=status):
                job=dict(self.jobs[0], **status)
                with self.assertRaises(ValueError):load(self.paths[0],job)

    def test_next_half_step_pair_retains_all_histories_and_failed_budgets(self):
        retained=json.loads((FIXTURE/'source_convergence_0p0140625_0p00703125.json').read_text())
        paths=[FIXTURE/'scale_0p0140625_reference.json.gz',FIXTURE/'scale_0p00703125_reference.json.gz']
        result=audit(paths,retained['source_jobs'])
        self.assertEqual(result['budgets'],retained['budgets'])
        self.assertEqual(result['passed_histories'],24)
        self.assertEqual(result['physical_histories'],36)
        self.assertFalse(result['verified'])

    def test_completed_law58_retry_preserves_every_failed_convergence_budget(self):
        fixture=ROOT/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/run2_LAW58_quads'
        retained=json.loads((fixture/'source_convergence_0p00703125_0p003515625.json').read_text())
        paths=[Path(j['reference_artifact']) for j in retained['source_jobs']]
        result=audit(paths,retained['source_jobs'])
        self.assertEqual(result['budgets'],retained['budgets'])
        self.assertEqual(result['passed_histories'],23)
        self.assertEqual(len(result['budgets']),36)
        self.assertFalse(result['verified'])


if __name__=='__main__':unittest.main()
