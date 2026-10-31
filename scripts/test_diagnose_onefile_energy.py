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
    def test_closed_available_terms_do_not_certify_missing_work(self):
        result = audit_rows([row(0.,10.,0.,0.),row(1.,7.,2.,1.)])
        self.assertEqual(result["residuals"]["available_terms_only"]["endpoint_signed_residual"], -1.)
        self.assertEqual(result["residuals"]["with_stationary_projection_loss"]["endpoint_signed_residual"], 0.)
        self.assertFalse(result["verified"])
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


if __name__ == "__main__":
    unittest.main()
