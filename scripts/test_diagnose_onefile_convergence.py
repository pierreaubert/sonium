"""Independent timestep controls must retain all four parity comparisons."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from diagnose_onefile_convergence import diagnose, refinement_pair


class ConvergenceTests(unittest.TestCase):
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
                       return_value=([0., 20.], rows, "native-hash")) as native, \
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
