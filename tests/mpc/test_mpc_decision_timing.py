"""Wall time per decision and asynchronous planning have different denominators."""
import importlib.util
from pathlib import Path
import unittest

from tests import PROJECT_ROOT


ROOT = PROJECT_ROOT
spec = importlib.util.spec_from_file_location("analyze_mpc", ROOT / "scripts/bounce_rl/mpc/analyze_mpc.py")
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


class MPCDecisionTimingTests(unittest.TestCase):
    def test_planner_is_counted_per_received_plan_and_bootstrap_is_separate(self):
        report = dict(control_mode="asynchronous", wall_time_s=.12, bootstrap_wall_time_s=2.,
                      steps=[dict(action_seconds=.001, planning_seconds=.8)] * 3,
                      planning_records=[dict(status="bootstrap", planning_seconds=.8),
                                        dict(status="scheduled", planning_seconds=.06)])
        result = timing.report_timings(report)
        self.assertAlmostEqual(result["mean_wall_ms_per_decision"], 40.)
        self.assertAlmostEqual(result["mean_controller_action_ms"], 1.)
        self.assertAlmostEqual(result["mean_replanning_compute_ms"], 60.)
        self.assertEqual(result["replans"], 1)
        self.assertEqual(result["bootstrap_wall_ms"], 2000.)

    def test_overall_mean_is_weighted_by_actual_executed_decisions(self):
        first = timing.report_timings(dict(control_mode="asynchronous", wall_time_s=.1,
                                            steps=[{}], planning_records=[]))
        second = timing.report_timings(dict(control_mode="asynchronous", wall_time_s=.36,
                                             steps=[{}] * 9, planning_records=[]))
        empty = timing.report_timings(dict(control_mode="asynchronous", wall_time_s=.05,
                                           steps=[], planning_records=[]))
        result = timing.aggregate([first, second, empty])
        self.assertAlmostEqual(result["mean_wall_ms_per_decision"], 46.)
        self.assertIsNone(result["mean_controller_action_ms"])
        self.assertIsNone(result["mean_replanning_compute_ms"])

    def test_no_decision_does_not_create_a_zero_latency_measurement(self):
        result = timing.report_timings(dict(control_mode="asynchronous", wall_time_s=0.,
                                            steps=[], planning_records=[]))
        self.assertIsNone(result["mean_wall_ms_per_decision"])


if __name__ == "__main__":
    unittest.main()
