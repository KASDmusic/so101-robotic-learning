"""Trajectory estimation, interception objectives and visualization diagnostics."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from so101_robotic_learning.bounce_rl.mpc import evaluation
from so101_robotic_learning.bounce_rl.mpc.interception import reference, cost
from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig
from so101_robotic_learning.bounce_rl.mpc.tracking_visualization import prediction_errors, detected_outline
from so101_robotic_learning.bounce_rl.perception.monocular import MonocularBallTracker
from so101_robotic_learning.bounce_rl.mpc.trajectory_search import estimator_grid, episode_score


class InterceptionTests(unittest.TestCase):
    def test_reference_is_descending_and_uses_supplied_handoff_state(self):
        g = np.array([0., 0., -9.81])
        p, v = np.array([.38, 0, .7]), np.zeros(3)
        target = reference(p, v, g, .3, .02, .7, [.38, 0])
        self.assertAlmostEqual(target["time"], np.sqrt(2 * (.7 - .32) / 9.81))
        np.testing.assert_allclose(target["position"], [.38, 0, .3], atol=1e-12)
        np.testing.assert_allclose(target["normal"], [0, 0, 1])
        lead = .08
        shifted = reference(p + .5 * lead ** 2 * g, v + lead * g, g, .3, .02, .7, [.38, 0])
        self.assertAlmostEqual(shifted["time"], target["time"] - lead)
        np.testing.assert_allclose(shifted["position"], target["position"], atol=1e-12)
        self.assertIsNone(reference([0, 0, .1], [0, 0, -1], g, .3, .02, .7, [0, 0]))

    def test_cost_prefers_position_orientation_and_impact_speed(self):
        cfg = MPCConfig(rendezvous_weight=500.)
        target = dict(time=.08, position=np.array([.38, 0, .3]),
                      normal=np.array([0., 0., 1.]), normal_speed=0.)
        paddles = np.tile(target["position"], (4, 4, 1))
        normals = np.tile(target["normal"], (4, 4, 1))
        paddles[1, :, 0] += .1
        normals[2] = [1, 0, 0]
        paddles[3, 0, 2] -= .1
        values = cost(paddles, normals, target["position"], target["normal"], .04, target, cfg)
        self.assertEqual(values[0], 0)
        self.assertTrue(np.all(values[1:] > values[0]))
        with self.assertRaises(ValueError):
            replace(cfg, rendezvous_weight=-1)

    def test_no_impact_speed_penalty_before_out_of_horizon_interception(self):
        cfg = MPCConfig(rendezvous_weight=500.)
        target = dict(time=1., position=np.array([.38, 0, .3]),
                      normal=np.array([0., 0., 1.]), normal_speed=10.)
        paddle = np.tile(target["position"], (1, 4, 1))
        normal = np.tile(target["normal"], (1, 4, 1))
        self.assertEqual(cost(paddle, normal, target["position"], target["normal"], .04, target, cfg)[0], 0)


class TrackingVisualizationTests(unittest.TestCase):
    def test_error_uses_previous_estimate_and_exposes_a_velocity_change(self):
        g = np.array([0., 0., -9.81])
        p = np.array([.38, 0, .7])
        rows = [dict(time_s=0., estimate_position_m=p.tolist(), estimate_velocity_m_s=[0, 0, 0], true_position_m=p.tolist())]
        predicted = p + .5 * .04 ** 2 * g
        rows.append(dict(time_s=.04, estimate_position_m=predicted.tolist(), estimate_velocity_m_s=(.04 * g).tolist(), true_position_m=predicted.tolist()))
        changed = predicted + [.02, 0, .05]
        rows.append(dict(time_s=.08, estimate_position_m=changed.tolist(), estimate_velocity_m_s=[0, 0, 2], true_position_m=changed.tolist()))
        result = prediction_errors(rows, g)
        self.assertIsNone(result[0]["prediction_m"])
        self.assertAlmostEqual(result[1]["prediction_error_mm"], 0)
        self.assertGreater(result[2]["prediction_error_mm"], 50)
        self.assertEqual(result[2]["estimate_error_mm"], 0)

    def test_outline_matches_detected_orange_component_without_truth(self):
        background = np.zeros((240, 320, 3), dtype=np.uint8)
        rgb = background.copy()
        cv2.circle(rgb, (170, 120), 7, (255, 90, 5), -1)
        tracker = MonocularBallTracker(background, 55, np.zeros(3), np.eye(3))
        detection = tracker.detect(rgb, 0.)
        self.assertIsNotNone(detection)
        contour = detected_outline(rgb, tracker, detection)
        self.assertIsNotNone(contour)
        self.assertGreater(cv2.contourArea(contour), 100)
        self.assertIsNone(detected_outline(rgb, tracker, None))


class TrajectorySearchTests(unittest.TestCase):
    def test_grid_evaluates_fits_on_measured_positions_and_truth_only_scores(self):
        g = np.array([0., 0., -9.81])
        rows = []
        for timestamp in np.arange(10) * .04:
            position = np.array([.38, 0, .8]) + timestamp * np.array([.1, 0, .5]) + .5 * timestamp ** 2 * g
            velocity = np.array([.1, 0, .5]) + timestamp * g
            rows.append(dict(time_s=float(timestamp), measured=True, estimate_position_m=position.tolist(),
                             true_position_m=position.tolist(), true_velocity_m_s=velocity.tolist()))
        report = dict(vision_filter="raw", gravity_m_s2=9.81, perception_records=rows)
        grid = estimator_grid(report)
        self.assertEqual(len(grid), 42)
        self.assertTrue(all(r["resets"] == 0 for r in grid))
        # All samples after initialization recover exact current velocity.
        expected = np.linalg.norm([.1, 0, .5]) / len(rows)
        self.assertAlmostEqual(grid[0]["velocity_mean_m_s"], expected)
        self.assertLess(grid[0]["position_mean_mm"], 1e-10)
        with self.assertRaises(ValueError):
            estimator_grid(dict(report, vision_filter="kalman"))

    def test_survival_precedes_bounce_count_and_success_precedes_timeout_failure(self):
        row = dict(full_survival=False, survival_s=2., streak=20, bounces=40)
        self.assertGreater(episode_score(dict(row, survival_s=2.002, streak=0, bounces=0)), episode_score(row))
        self.assertGreater(episode_score(dict(row, full_survival=True)), episode_score(row))


class EvaluationTests(unittest.TestCase):
    def fake_episode(self, command, **kwargs):
        path = Path(command[command.index("--report") + 1])
        sync = "--sync" in command
        record = dict(planning_seconds=.01, job_seconds=.02, nominal_candidates=32,
                      scenario_candidates=0, planning_lead_seconds=.04)
        report = dict(task_metrics=dict(valid_bounces=0, max_consecutive_bounces=0,
                                       elapsed_sim_time_s=.08, termination_reason=None),
                      stop_reason=None, control_mode="synchronous" if sync else "asynchronous",
                      planning_records=[] if sync else [dict(record, status="bootstrap"), dict(record, status="accepted")],
                      steps=[record, record], state_source=command[command.index("--state-source") + 1],
                      vision_filter=command[command.index("--vision-filter") + 1],
                      perception_records=[dict(measured=True, position_error_m=.001, velocity_error_m_s=.1,
                                               capture_seconds=.005, trajectory_diagnostics={})],
                      bootstrap_wall_time_s=.1, vision_setup_seconds=.1, wall_time_s=.2,
                      real_time_factor=.4, late_plans=None if sync else 0,
                      accepted_plans=None if sync else 1, buffer_exhausted_steps=0)
        path.write_text(json.dumps(report), encoding="utf-8")

    def test_comparison_recipes_forward_modes_and_match_robust_work(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(evaluation.subprocess, "run", side_effect=self.fake_episode) as run, \
             patch.object(evaluation.platform, "platform", return_value="test"), \
             patch.object(evaluation, "snapshot_sources", return_value={}):
            root = Path(temporary)
            config = root / "config.json"
            config.write_text(json.dumps(dict(mpc=dict(horizon=4, knots=2, population=16, elites=4),
                                              **{"async": dict(replan_population=8)})))
            vision = evaluation.compare_vision(config, root / "vision", .08, synchronous=True)
            self.assertEqual(len(vision["results"]), 4)
            self.assertEqual(vision["results"]["vision_kalman"]["filtering"], "kalman")
            self.assertEqual(vision["results"]["exact_no_camera"]["state_source"], "mujoco")
            self.assertEqual(vision["results"]["vision_raw"]["planner_median_ms"], 10.)
            robust = evaluation.compare_robust(config, root / "robust", .08)
            self.assertEqual(robust["variants"]["nominal_matched_budget"]["mpc"]["population"], 80)
            self.assertEqual(robust["variants"]["nominal_matched_budget"]["async"]["replan_population"], 40)
            trajectory = evaluation.compare_trajectory(config, root / "trajectory", .08)
            self.assertEqual(trajectory["results"]["history_only"]["filtering"], "trajectory")
            self.assertEqual(trajectory["variants"]["history_only"]["mpc"]["rendezvous_weight"], 0)
            self.assertEqual(trajectory["variants"]["history_interception"]["mpc"]["rendezvous_weight"], 500)
            self.assertEqual(run.call_count, 10)
            self.assertTrue(all("--vision-history-window" in call.args[0] for call in run.call_args_list))
            with self.assertRaises(ValueError):
                evaluation.compare_trajectory(config, root / "trajectory", .08)

    def test_episode_reuses_completed_report_and_handles_empty_plans(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(evaluation.subprocess, "run", side_effect=self.fake_episode) as run:
            settings = dict(mpc={})
            _, result = evaluation.run_episode(settings, temporary, .08, 42, synchronous=True)
            self.assertTrue(result["full_survival"])
            self.assertIsNone(result["worker_ms"])
            self.assertEqual(result["planning"]["median_ms"], 10.)
            evaluation.run_episode(settings, temporary, .08, 42, synchronous=True, reuse=True)
            self.assertEqual(run.call_count, 1)
