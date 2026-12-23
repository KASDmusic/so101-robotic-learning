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
            self.assertEqual(args.state_source, "mujoco")
            replay.assert_not_called()
            run.reset_mock()
            script.main(["replay", "--report", "episode.json", "--gif", "episode.gif"])
            self.assertEqual(replay.call_args.args[0].report, Path("episode.json"))
            run.assert_not_called()

    def test_vision_control_and_comparison_options_are_forwarded(self):
        runner = load_script("run_mpc")
        with patch.object(runner, "run") as run:
            runner.main(["run", "--state-source", "vision", "--vision-filter", "kalman"])
            args = run.call_args.args[0]
            self.assertEqual(args.state_source, "vision")
            self.assertEqual(args.vision_filter, "kalman")
            self.assertEqual((args.vision_width, args.vision_height), (1280, 720))
            self.assertEqual(args.vision_cameras, ["overview_cam"])
        analyzer = load_script("analyze_mpc")
        with patch.object(analyzer, "vision_compare") as compare:
            analyzer.main(["vision-compare", "--config", "config.json", "--output", "study", "--sync",
                           "--width", "1920", "--height", "1080",
                           "--cameras", "overview_cam", "overview_cam_2"])
            args = compare.call_args.args[0]
            self.assertEqual(args.config, Path("config.json"))
            self.assertTrue(args.sync)
            self.assertEqual((args.width, args.height), (1920, 1080))
            self.assertEqual(args.cameras, ["overview_cam", "overview_cam_2"])
        with patch.object(analyzer, "robust_compare") as compare:
            analyzer.main(["robust-compare", "--config", "config.json", "--output", "study",
                           "--timing-report", "episode.json", "--timing-only"])
            args = compare.call_args.args[0]
            self.assertTrue(args.timing_only)
            self.assertEqual(args.timing_report, Path("episode.json"))
        with patch.object(runner, "run") as run:
            runner.main(["run", "--vision-filter", "trajectory", "--vision-history-window", "4",
                         "--vision-reset-threshold", ".01"])
            self.assertEqual(run.call_args.args[0].vision_history_window, 4)
        with patch.object(analyzer, "trajectory_compare") as compare:
            analyzer.main(["trajectory-compare", "--config", "config.json", "--output", "study",
                           "--timing-report", "episode.json", "--timing-only"])
            self.assertTrue(compare.call_args.args[0].timing_only)
        with patch.object(runner, "run") as run:
            runner.main(["run", "--vision-filter", "hybrid", "--vision-cameras", "overview_cam", "overview_cam_2",
                         "--hybrid-config", "hybrid.json", "--camera-calibration", "cameras.json",
                         "--control-hz", "60", "--camera-hz", "120"])
            self.assertEqual(run.call_args.args[0].hybrid_config, Path("hybrid.json"))
            self.assertEqual(run.call_args.args[0].camera_calibration, Path("cameras.json"))
            self.assertEqual(run.call_args.args[0].control_hz, 60)
            self.assertEqual(run.call_args.args[0].camera_hz, 120.)
        with patch.object(analyzer, "calibration_compare") as compare:
            analyzer.main(["calibration-compare", "--config", "config.json", "--output", "study",
                           "--camera-calibration", "cameras.json"])
            self.assertEqual(compare.call_args.args[0].camera_calibration, Path("cameras.json"))
        with patch.object(analyzer, "camera_rate_compare") as compare:
            analyzer.main(["camera-rate-compare", "--config", "config.json", "--output", "study",
                           "--camera-calibration", "cameras.json"])
            self.assertEqual(compare.call_args.args[0].seconds, 10.)
        with patch.object(analyzer, "hybrid_compare") as compare:
            analyzer.main(["hybrid-compare", "--config", "config.json", "--output", "study"])
            self.assertEqual(compare.call_args.args[0].seconds, 10.)
        with patch.object(analyzer, "covariance_compare") as compare:
            analyzer.main(["covariance-compare", "--config", "config.json", "--output", "study",
                           "--risk-config", "risk.json", "--hybrid-config", "hybrid.json",
                           "--timing-report", "episode.json", "--timing-only"])
            args = compare.call_args.args[0]
            self.assertEqual(args.risk_config, Path("risk.json"))
            self.assertEqual(args.hybrid_config, Path("hybrid.json"))
            self.assertTrue(args.timing_only)
            self.assertEqual(args.seconds, 10.)

    def test_single_episode_search_keeps_configuration_count_and_seed(self):
        script = load_script("optimize_mpc")
        with patch.object(script, "single") as single, patch.object(script, "multi") as multi:
            script.main(["single", "--output", "study", "--configurations", "7", "--seed", "12"])
            args = single.call_args.args[0]
            self.assertEqual(args.configurations, 7)
            self.assertEqual(args.seed, 12)
            multi.assert_not_called()
        with patch.object(script, "trajectory") as search:
            script.main(["trajectory", "--config", "config.json", "--calibration-report", "record.json",
                         "--output", "study", "--trials", "12", "--benchmark-seed", "84"])
            args = search.call_args.args[0]
            self.assertEqual(args.trials, 12)
            self.assertEqual(args.benchmark_seed, 84)
        with patch.object(script, "covariance") as search:
            script.main(["covariance", "--config", "config.json", "--output", "study",
                         "--trials", "16", "--hybrid-config", "hybrid.json"])
            args = search.call_args.args[0]
            self.assertEqual(args.trials, 16)
            self.assertEqual(args.top, 2)
            self.assertEqual(args.benchmark_seconds, 10.)
            self.assertEqual(args.hybrid_config, Path("hybrid.json"))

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
