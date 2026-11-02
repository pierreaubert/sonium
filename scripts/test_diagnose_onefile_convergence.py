"""Independent timestep controls must retain all four parity comparisons."""
import tempfile
import unittest
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from diagnose_onefile_convergence import diagnose, refinement_pair, kinematics_metadata, native_history, SOURCE_NPT3_RULE, require_same_variant


class ConvergenceTests(unittest.TestCase):
    def test_elastic_history_epoch_is_independent_and_cannot_change_across_refinement(self):
        meta={"membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
              "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        base=kinematics_metadata(meta)
        with self.assertRaisesRegex(ValueError,"consistent work quadrature"):
            kinematics_metadata(dict(meta,hourglass_elastic_history_epoch="completed drift midpoint"))
        mid=kinematics_metadata(dict(meta,hourglass_elastic_history_epoch="completed drift midpoint",
            hourglass_physical_work_rule="elastic drift mean + drift quadratic power"))
        require_same_variant([mid,mid])
        with self.assertRaisesRegex(ValueError,"changes hourglass_elastic_history_epoch"):
            require_same_variant([base,mid])
        with self.assertRaisesRegex(ValueError,"unknown native elastic"):
            kinematics_metadata(dict(meta,hourglass_elastic_history_epoch="unknown"))

    def test_hourglass_prediction_requires_constraints_work_rule_and_same_variant(self):
        meta={"membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
              "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        baseline=kinematics_metadata(meta)
        predicted=dict(meta,hourglass_velocity_epoch="predicted current time")
        with self.assertRaisesRegex(ValueError,"fixed supports"):kinematics_metadata(predicted)
        predicted["hourglass_velocity_constraints"]="original fixed supports"
        with self.assertRaisesRegex(ValueError,"work quadrature"):kinematics_metadata(predicted)
        predicted["hourglass_physical_work_rule"]="elastic drift mean + trapezoidal current-time quadratic power"
        predicted=kinematics_metadata(predicted)
        require_same_variant([predicted,predicted])
        with self.assertRaisesRegex(ValueError,"changes hourglass_velocity_epoch"):
            require_same_variant([baseline,predicted])
        with self.assertRaisesRegex(ValueError,"unknown native hourglass"):
            kinematics_metadata(dict(meta,hourglass_velocity_epoch="unknown"))

    def test_contact_velocity_epoch_is_explicit_and_cannot_change_across_refinement(self):
        meta = {"membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
                "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        baseline = kinematics_metadata(meta)
        with self.assertRaisesRegex(ValueError,"preserve original fixed supports"):
            kinematics_metadata(dict(meta,contact_velocity_epoch="predicted current time"))
        predicted = kinematics_metadata(dict(meta,contact_velocity_epoch="predicted current time",
                                              contact_velocity_constraints="original fixed supports"))
        self.assertEqual(baseline["contact_velocity_epoch"],"stored previous halfstep")
        self.assertTrue(predicted["metadata_consistent"])
        require_same_variant([predicted,predicted])
        with self.assertRaisesRegex(ValueError,"changes contact_velocity_epoch"):
            require_same_variant([baseline,predicted])
        with self.assertRaisesRegex(ValueError,"unknown native contact velocity"):
            kinematics_metadata(dict(meta,contact_velocity_epoch="unknown"))

    def test_compressed_observations_preserve_scope_phase_and_raw_identity(self):
        meta = {"nodes":851,"shells":768,"end":20.,"dt":1e-5,"steps":1,
                "observation_phase":"after constrained acceleration, before motion",
                "part_observation_phase":"after constitutive update, before wall projection",
                "membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
                "shell_frame":"CNVEC3 ISHFRAM=2 /SHFRA/V4",
                "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        rows = [meta,{"step":0,"time":0.,"x":0.},{"step":1,"time":20.,"x":1.}]
        raw = ("\n".join(json.dumps(r) for r in rows)+"\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            plain,packed = Path(directory)/"plain",Path(directory)/"packed"
            plain.write_bytes(raw);packed.write_bytes(gzip.compress(raw,mtime=0))
            with patch("diagnose_onefile_convergence.channels",side_effect=lambda r:{"x":r["x"]}):
                self.assertEqual(native_history(plain,1e-5),native_history(packed,1e-5))
                broken = dict(meta);broken["nodes"]=850
                packed.write_bytes(gzip.compress((json.dumps(broken)+"\n").encode()+raw.split(b"\n",1)[1],mtime=0))
                with self.assertRaises(ValueError): native_history(packed,1e-5)

    def test_strain_epoch_cannot_silently_claim_the_other_correction(self):
        endpoint = {"membrane_transverse_motion_correction": "CDEFO3 IHBE<=1",
                    "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        self.assertTrue(kinematics_metadata(endpoint)["metadata_consistent"])
        midpoint = {"material_strain_epoch": "completed drift midpoint",
                    "membrane_transverse_motion_correction": "none; strain evaluated at drift midpoint",
                    "type7_quadratic_damping_ratio":.4,"shell_npt3_rule":SOURCE_NPT3_RULE}
        self.assertTrue(kinematics_metadata(midpoint)["metadata_consistent"])
        midpoint["membrane_transverse_motion_correction"] = "CDEFO3 IHBE<=1"
        legacy = kinematics_metadata(midpoint)
        self.assertFalse(legacy["metadata_consistent"])
        self.assertIn("stale", legacy["warning"])
        for bad in ({"material_strain_epoch": "unknown"},
                    {"membrane_transverse_motion_correction": "none; strain evaluated at drift midpoint"}):
            with self.assertRaises(ValueError): kinematics_metadata(bad)

    def test_wrong_or_unreported_contact_parameters_cannot_claim_source_fidelity(self):
        meta = {"membrane_transverse_motion_correction":"CDEFO3 IHBE<=1"}
        old = kinematics_metadata(meta)
        self.assertFalse(old["metadata_consistent"])
        self.assertIn("Historical diagnostic only", old["warning"])
        for ratio in (1e-4, .3, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError,"damping differs"):
                kinematics_metadata(dict(meta,type7_quadratic_damping_ratio=ratio))

    def test_unrounded_or_missing_moment_weights_are_not_source_evidence(self):
        meta = {"membrane_transverse_motion_correction":"CDEFO3 IHBE<=1",
                "type7_quadratic_damping_ratio":.4}
        self.assertFalse(kinematics_metadata(meta)["metadata_consistent"])
        wrong = [row.copy() for row in SOURCE_NPT3_RULE]
        wrong[0][2] = -.1875
        with self.assertRaisesRegex(ValueError,"quadrature differs"):
            kinematics_metadata(dict(meta,shell_npt3_rule=wrong))

    def test_invalid_pairs_are_rejected(self):
        for values in ([], [1.], [1., 1.], [0., 0.], [-2., -1.],
                       [float("inf"), 1.], [1., float("nan")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                refinement_pair(values, "native")

    def comparison(self, native_dt):
        original = "e06a0b1fbd3e0ed26b62ece4c08e142a3c30f7fda0612d30ce696bcd36c62e22"
        jobs = [{"level": level, "dt": dt, "end": 20,
                 "original_sha256": original, "modified_sha256": level}
                for level, dt in zip(("coarse", "fine"), (1e-5, 5e-6))]
        names = [f"channel{i}" for i in range(111)]
        refs = [{"meta": {"normal_termination": True,
                          "deck_sha256": {"starter": j["level"], "engine": j["level"]}},
                 "time": [0., 20.],
                 "channels": {n: {"values": [0., 1.]} for n in names}}
                for j in jobs]
        rows = [{n: v for n in names} for v in (0., 1.)]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/str(i) for i in range(4)]
            for path in paths:
                path.write_text("fixture")
            with patch("diagnose_onefile_convergence.read", side_effect=[jobs, *refs]), \
                 patch("diagnose_onefile_convergence.native_history",
                       return_value=([0., 20.], rows, "native-hash", {"metadata_consistent": True})) as native, \
                 patch("diagnose_onefile_convergence.history_budget", return_value=0.) as budget:
                report = diagnose(paths[:2], paths[2:], Path("jobs"), native_dt)
            self.assertEqual(budget.call_count, 111*6)
            self.assertEqual(report["passing"], 111)
            self.assertFalse(report["verified"])
            return report, [call.args[1] for call in native.call_args_list]

    def test_native_and_external_timesteps_are_independent(self):
        report, observed = self.comparison([2.5e-6, 1.25e-6])
        self.assertEqual(observed, [2.5e-6, 1.25e-6])
        self.assertEqual(report["native_timesteps"], observed)
        self.assertEqual(report["timesteps"], [1e-5, 5e-6])

    def test_default_retains_matched_timesteps(self):
        report, observed = self.comparison(None)
        self.assertEqual(observed, [1e-5, 5e-6])
        self.assertEqual(report["native_timesteps"], report["timesteps"])


if __name__ == "__main__":
    unittest.main()
