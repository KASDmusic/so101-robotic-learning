"""Survival measurement must not confuse bounce success or a cap with survival."""
import importlib.util
from pathlib import Path
import unittest

from tests import PROJECT_ROOT


ROOT = PROJECT_ROOT


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/bounce_rl/mpc" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


search = load_script("optimize_mpc")
reporting = load_script("analyze_mpc")


class MPCSearchTests(unittest.TestCase):
    def test_only_full_duration_without_any_failure_qualifies(self):
        metrics = dict(elapsed_sim_time_s=6., fell=False, termination_reason=None,
                       paddle_ground_contact=False, ball_too_far=False, success=False)
        self.assertTrue(search.survived({"task_metrics": metrics}, 6.))
        for update in (dict(elapsed_sim_time_s=5.9, success=True), dict(fell=True),
                       dict(termination_reason="ball_fell"), dict(paddle_ground_contact=True),
                       dict(ball_too_far=True)):
            with self.subTest(update=update):
                self.assertFalse(search.survived({"task_metrics": {**metrics, **update}}, 6.))

    def test_full_survival_is_preferred_over_long_but_failed_episodes(self):
        failed = [dict(survival_s=5.9, full_survival=False, valid_bounces=20)] * 2
        one_success = [dict(survival_s=6., full_survival=True, valid_bounces=2),
                       dict(survival_s=1., full_survival=False, valid_bounces=0)]
        self.assertGreater(search.summarize(one_success, 6.)["score"],
                           search.summarize(failed, 6.)["score"])

    def test_survival_curve_rejects_failure_on_the_deadline(self):
        failed = dict(survival_s=2., duration_s=6., full_survival=False)
        self.assertTrue(reporting.survival_at(failed, 1.))
        self.assertFalse(reporting.survival_at(failed, 2.))
        complete = dict(survival_s=6. - 1e-10, duration_s=6., full_survival=True)
        self.assertTrue(reporting.survival_at(complete, 6.))

    def test_no_success_does_not_imply_zero_probability(self):
        low, high = reporting.wilson(0, 10)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, .27753, places=4)
        low, high = reporting.wilson(10, 10)
        self.assertAlmostEqual(high, 1.)
        self.assertLess(low, 1.)


if __name__ == "__main__":
    unittest.main()
