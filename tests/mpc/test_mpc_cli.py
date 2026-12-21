"""The three MPC entry points route each command to the intended workflow."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from tests import PROJECT_ROOT


def load_script(name):
    path = PROJECT_ROOT / "scripts/bounce_rl/mpc" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MPCCliTests(unittest.TestCase):
    def test_execution_and_replay_use_different_inputs(self):
        script = load_script("run_mpc")
        with patch.object(script, "run") as run, patch.object(script, "replay") as replay:
            script.main(["run", "--headless", "--steps", "3"])
            args = run.call_args.args[0]
            self.assertTrue(args.headless)
            self.assertEqual(args.steps, 3)
            replay.assert_not_called()
            run.reset_mock()
            script.main(["replay", "--report", "episode.json", "--gif", "episode.gif"])
            self.assertEqual(replay.call_args.args[0].report, Path("episode.json"))
            run.assert_not_called()

    def test_single_episode_search_keeps_configuration_count_and_seed(self):
        script = load_script("optimize_mpc")
        with patch.object(script, "single") as single, patch.object(script, "multi") as multi:
            script.main(["single", "--output", "study", "--configurations", "7", "--seed", "12"])
            args = single.call_args.args[0]
            self.assertEqual(args.configurations, 7)
            self.assertEqual(args.seed, 12)
            multi.assert_not_called()

    def test_repeated_search_keeps_phase_selection(self):
        script = load_script("optimize_mpc")
        with patch.object(script, "multi") as multi, patch.object(script, "single") as single:
            script.main(["multi", "--output", "study", "--trials", "4", "--phase", "search"])
            args = multi.call_args.args[0]
            self.assertEqual(args.trials, 4)
            self.assertEqual(args.phase, "search")
            single.assert_not_called()

    def test_summary_and_timing_route_separately(self):
        script = load_script("analyze_mpc")
        with patch.object(script, "summary") as summary, patch.object(script, "timing") as timing:
            script.main(["summary", "--input", "study", "--output", "report"])
            self.assertEqual(summary.call_args.args[0].output, Path("report"))
            timing.assert_not_called()
            summary.reset_mock()
            script.main(["timing", "--input", "study", "--watch", "10"])
            self.assertEqual(timing.call_args.args[0].watch, 10.)
            summary.assert_not_called()
