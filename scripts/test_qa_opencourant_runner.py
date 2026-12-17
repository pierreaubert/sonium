"""Unit tests for scripts/qa_opencourant_runner.py."""

from __future__ import annotations

import pathlib
import sys
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import qa_opencourant_runner as runner  # noqa: E402
import qa_targets  # noqa: E402


class QaOpencourantRunnerTest(unittest.TestCase):
    def test_select_targets_covers_all_48_miniqa_parity_and_15_c3(self) -> None:
        registry = qa_targets.targets()
        manifest = runner.load_manifest()

        miniqa_fast = runner.select_targets(
            suite="miniqa",
            include_expensive=False,
            include_replay=False,
            filter_substr=None,
            max_timeout=None,
            manifest_by_bin=manifest,
            registry=registry,
        )
        self.assertEqual(len(miniqa_fast), 19)

        miniqa_all = runner.select_targets(
            suite="miniqa",
            include_expensive=True,
            include_replay=False,
            filter_substr=None,
            max_timeout=None,
            manifest_by_bin=manifest,
            registry=registry,
        )
        self.assertEqual(len(miniqa_all), 48)

        c3_only = runner.select_targets(
            suite="c3",
            include_expensive=False,
            include_replay=False,
            filter_substr=None,
            max_timeout=None,
            manifest_by_bin=manifest,
            registry=registry,
        )
        c3_live = [i for i in c3_only if i["group"] == "c3-live"]
        self.assertEqual(len(c3_live), 15)

        expensive_only = runner.select_targets(
            suite="expensive",
            include_expensive=False,
            include_replay=True,
            filter_substr=None,
            max_timeout=None,
            manifest_by_bin=manifest,
            registry=registry,
        )
        self.assertEqual(len(expensive_only), 29)
        self.assertTrue(all(i["group"] == "miniqa-expensive" for i in expensive_only))

        standard = runner.select_targets(
            suite="standard",
            include_expensive=False,
            include_replay=True,
            filter_substr=None,
            max_timeout=None,
            manifest_by_bin=manifest,
            registry=registry,
        )
        # 6 c3-native + 1 funct-python + 15 c3-live + 19 fast miniqa-parity + 6 miniqa-replay = 47
        self.assertEqual(len(standard), 47)
        self.assertTrue(all(i["group"] != "miniqa-expensive" for i in standard))

    def test_parse_accuracy_and_perf(self) -> None:
        sample_out = (
            "sonium: wall 1.506s, cycles 4704, dof 3744, correct true\n"
            'QA_RESULT: {"status":"passed","metrics":{"history_budget:0:a":0.25,'
            '"history_budget:0:b":0.42,"min_steps":100.0},'
            '"thresholds":{"history_budget:0:a":1.0,"history_budget:0:b":1.0,"min_steps":10.0},'
            '"threshold_directions":{"history_budget:0:a":"maximum","history_budget:0:b":"maximum","min_steps":"minimum"}}\n'
        )
        qa_res = runner.parse_qa_result(sample_out)
        self.assertIsNotNone(qa_res)
        acc = runner.summarize_accuracy(qa_res)
        self.assertEqual(acc["checks_passed"], 3)
        self.assertEqual(acc["checks_total"], 3)
        self.assertEqual(acc["worst_metric_kind"], "budget")
        self.assertAlmostEqual(acc["worst_metric_value"], 0.42)

        perf = runner.parse_sonium_perf(sample_out)
        self.assertAlmostEqual(perf["sonium_wall_s"], 1.506)
        self.assertEqual(perf["cycles"], 4704)
        self.assertEqual(perf["dof"], 3744)
        self.assertAlmostEqual(perf["ns_per_dof_cycle"], (1.506 * 1e9) / (4704 * 3744))


if __name__ == "__main__":
    unittest.main()
