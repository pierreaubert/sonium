"""Ensure incomplete energy ledgers cannot certify parity or double-count work."""
import copy
import unittest
from diagnose_onefile_energy import audit_rows


def row(time, kinetic, internal, loss):
    return {"time": time, "observation": {"translational_kinetic": kinetic, "rotational_kinetic": 0.},
            "internal_energy": internal, "hourglass_work": 0., "contact_energy": 0.,
            "contact_work_diagnostic": {"normal_dissipation": 0., "geometric_defect": 900., "interpolation_defect": -900.},
            "stationary_wall_predicted_kinetic_loss": [loss,0.,0.], "rigid_wall_reported_work": 1000., "plastic_work": 500.}


class EnergyTests(unittest.TestCase):
    def test_viscous_hourglass_split_is_reported_without_double_counting(self):
        rows=[row(0.,10.,0.,0.),row(1.,8.,1.,0.)]
        for r,power,viscous in zip(rows,[0.,1.],[0.,0.25]):
            r["hourglass_physical_work"]=power
            r["hourglass_viscous_work"]=viscous
        result=audit_rows(rows)
        self.assertEqual(result["endpoint_terms"]["hourglass_viscous_work"],0.25)
        self.assertEqual(result["endpoint_terms"]["hourglass_elastic_work"],0.75)
        self.assertEqual(result["residuals"]["available_terms_only"]["endpoint_signed_residual"],0.)
        rows[-1]["hourglass_viscous_work"]=-0.1
        with self.assertRaisesRegex(ValueError,"negative hourglass viscous work"):audit_rows(rows)

    def test_source_defect_isolated_without_replacing_physical_residual(self):
        rows = [row(0.,10.,0.,0.),row(.5,12.,0.,0.),row(1.,9.,0.,0.)]
        for r, defect in zip(rows, [0.,2.,-1.]):
            r["constraint_physical_work"] = 0.
            r["contact_work_diagnostic"]["geometric_defect"] = 0.
            r["contact_work_diagnostic"]["interpolation_defect"] = defect
        result = audit_rows(rows)
        self.assertEqual(result["residuals"]["with_physical_constraint_work"]["maximum_absolute_residual"],2.)
        pairing = result["source_pairing_diagnostic"]
        self.assertEqual(pairing["maximum_absolute_remainder"],0.)
        self.assertEqual(pairing["endpoint_signed_source_defect"],-1.)
        self.assertFalse(pairing["physical_work_certified"])
        self.assertFalse(result["verified"])

    def test_closed_available_terms_do_not_certify_missing_work(self):
        result = audit_rows([row(0.,10.,0.,0.),row(1.,7.,2.,1.)])
        self.assertEqual(result["residuals"]["available_terms_only"]["endpoint_signed_residual"], -1.)
        self.assertEqual(result["residuals"]["with_stationary_projection_loss"]["endpoint_signed_residual"], 0.)
        self.assertFalse(result["verified"])
        self.assertFalse(result["physical_work_certified"])

    def test_physical_hourglass_work_does_not_change_source_reporting(self):
        rows = [row(0.,10.,0.,0.),row(1.,8.,1.,0.)]
        rows[0]["hourglass_physical_work"] = 0.
        rows[1]["hourglass_physical_work"] = 1.
        rows[1]["hourglass_work"] = 2.
        result = audit_rows(rows)
        self.assertEqual(result["endpoint_terms"]["source_reported_hourglass_work"],2.)
        self.assertEqual(result["residuals"]["available_terms_only"]["endpoint_signed_residual"],0.)
        self.assertFalse(result["physical_work_certified"])

    def test_reaction_work_does_not_count_fictitious_predictor_energy(self):
        rows = [row(0.,10.,0.,0.),row(1.,8.,2.,0.)]
        for r in rows:
            r["constraint_physical_work"] = 0.
            r["wall_constraint_predictor_work"] = 0.
        rows[1]["wall_constraint_predictor_work"] = -5.
        result = audit_rows(rows)
        self.assertEqual(result["residuals"]["with_physical_constraint_work"]["maximum_absolute_residual"],0.)
        self.assertEqual(result["residuals"]["with_all_constraint_predictor_work"]["maximum_absolute_residual"],5.)
        self.assertFalse(result["physical_work_certified"])

    def test_signed_loss_and_intermediate_peak_are_preserved(self):
        result = audit_rows([row(0.,10.,0.,0.),row(.5,15.,0.,-2.),row(1.,10.,0.,0.)])
        peak = result["residuals"]["with_stationary_projection_loss"]
        self.assertEqual(peak["peak_time"], .5)
        self.assertEqual(peak["maximum_absolute_residual"], 3.)

    def test_nonfinite_and_duplicate_times_rejected(self):
        rows = [row(0.,10.,0.,0.),row(1.,9.,0.,1.)]
        bad = copy.deepcopy(rows);bad[1]["plastic_work"] = float("nan")
        with self.assertRaises(ValueError): audit_rows(bad)
        bad = copy.deepcopy(rows);bad[1]["time"] = 0.
        with self.assertRaises(ValueError): audit_rows(bad)

    def test_moving_pair_changes_remain_separate_and_cannot_be_fabricated(self):
        rows = [row(0.,10.,0.,0.),row(1.,9.,0.,1.)]
        self.assertNotIn("moving_pair_net_predictor_change", audit_rows(rows)["endpoint_terms"])
        rows[0]["moving_wall_predicted_kinetic_work"] = [0.,0.]
        with self.assertRaises(ValueError): audit_rows(rows)
        rows[1]["moving_wall_predicted_kinetic_work"] = [-5.,6.]
        result = audit_rows(rows)
        self.assertEqual(result["endpoint_terms"]["moving_pair_net_predictor_change"], 1.)
        self.assertFalse(result["physical_work_certified"])

    def test_combined_correction_work_preserves_sign_without_double_counting(self):
        rows = [row(0.,10.,0.,0.),row(.5,14.,0.,3.),row(1.,9.,0.,4.)]
        for r, work in zip(rows, [0.,4.,-1.]):
            r["wall_constraint_predictor_work"] = work
        result = audit_rows(rows)
        balance = result["residuals"]["with_all_constraint_predictor_work"]
        self.assertEqual(balance["maximum_absolute_residual"], 0.)
        self.assertFalse(result["verified"])
        self.assertFalse(result["physical_work_certified"])
        del rows[-1]["wall_constraint_predictor_work"]
        with self.assertRaises(ValueError): audit_rows(rows)


if __name__ == "__main__":
    unittest.main()
