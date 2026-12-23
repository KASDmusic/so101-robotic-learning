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
from so101_robotic_learning.bounce_rl.mpc.interception import reference, cost, ImpactRiskConfig, impact_risk_cost, state_covariance
from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig
from so101_robotic_learning.bounce_rl.mpc.tracking_visualization import prediction_errors, detected_outline
from so101_robotic_learning.bounce_rl.perception.monocular import MonocularBallTracker
from so101_robotic_learning.bounce_rl.mpc.trajectory_search import estimator_grid, episode_score, CovarianceSearch


class InterceptionTests(unittest.TestCase):
    def test_planner_requires_covariance_and_records_selected_candidate_risk(self):
        import mujoco
        from tests import PROJECT_ROOT
        from so101_robotic_learning.bounce_rl.mpc.mpc import ShootingMPC
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        config = MPCConfig(horizon=4, knots=2, population=8, elites=2, iterations=1, threads=1, impact_risk={})
        with self.assertRaises(ValueError):
            state_covariance(np.eye(6) * np.nan)
        planner = ShootingMPC(model, config=config)
        self.addCleanup(planner.close)
        before = data.qpos.copy()
        with self.assertRaises(ValueError):
            planner.plan(data)
        controls, info = planner.plan(data, covariance=np.eye(6) * 1e-4)
        self.assertEqual(info["cost_mode"], "covariance_impact")
        self.assertTrue(info["covariance_used"])
        self.assertTrue(np.isfinite(info["risk_penalty"]))
        self.assertTrue(np.isfinite(controls).all())
        np.testing.assert_array_equal(data.qpos, before)
        nominal = ShootingMPC(model, config=replace(config, impact_risk=None))
        disabled = ShootingMPC(model, config=replace(config, impact_risk={"weight": 0.}))
        self.addCleanup(nominal.close)
        self.addCleanup(disabled.close)
        expected, expected_info = nominal.plan(data)
        actual, actual_info = disabled.plan(data)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual_info["predicted_cost"], expected_info["predicted_cost"])

    def test_async_forecast_advances_covariance_through_committed_prefix(self):
        import mujoco
        from tests import PROJECT_ROOT
        from so101_robotic_learning.bounce_rl.mpc import async_mpc
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        config = MPCConfig(horizon=4, knots=2, population=8, elites=2, iterations=1, threads=1, impact_risk={})
        async_mpc._initialize_worker(model, 20, config, None, config)
        self.addCleanup(async_mpc._close_worker)
        snapshot = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, snapshot, mujoco.mjtState.mjSTATE_INTEGRATION)
        planner = async_mpc._worker_planner
        covariance = np.eye(6) * 1e-4
        with patch.object(planner, "plan", wraps=planner.plan) as plan:
            result, info = async_mpc._plan_in_worker(snapshot, np.tile(data.ctrl, (2, 1)),
                                                    np.tile(data.ctrl, (4, 1)), covariance)
        forwarded = plan.call_args.kwargs["covariance"]
        self.assertGreater(np.trace(forwarded), np.trace(covariance))
        self.assertAlmostEqual(result.start_time, .08)
        self.assertGreater(info["covariance_forecast_seconds"], 0)
        np.testing.assert_array_equal(covariance, np.eye(6) * 1e-4)

    def test_covariance_risk_penalizes_uncertain_edge_contacts_more_than_center(self):
        cfg = ImpactRiskConfig(acceleration_std=0., paddle_std=0., timing_std=0.)
        paddle = np.zeros((2, 8, 3))
        paddle[:, :, 2] = .3
        paddle[1, :, 0] = .04
        normals = np.tile([0., 0., 1.], (2, 8, 1))
        args = (paddle, normals, np.array([0., 0., .3]), np.array([0., 0., 1.]),
                np.array([0., 0., .7]), np.zeros(3))
        low, _ = impact_risk_cost(*args, np.eye(6) * 1e-10, np.array([0., 0., -9.81]), .04, .02, cfg)
        P = np.diag([.01 ** 2, .01 ** 2, .001 ** 2, .001 ** 2, .001 ** 2, .001 ** 2])
        high, diagnostics = impact_risk_cost(*args, P, np.array([0., 0., -9.81]), .04, .02, cfg)
        self.assertAlmostEqual(low[0], 0)
        self.assertAlmostEqual(low[1], 0)
        self.assertAlmostEqual(high[0], 0)
        self.assertGreater(high[1], high[0])
        self.assertGreater(diagnostics["risk_impact_sigma_m"][1], .009)
        self.assertLess(diagnostics["risk_contact_time_s"][0], .32)

    def test_impact_covariance_includes_vertical_uncertainty_and_lateral_velocity(self):
        paddle = np.tile([0., 0., .3], (1, 8, 1))
        normals = np.tile([0., 0., 1.], (1, 8, 1))
        P = np.diag([1e-8, 1e-8, .01 ** 2, 1e-8, 1e-8, 1e-8])
        def sigma(velocity):
            _, diagnostic = impact_risk_cost(paddle, normals, np.array([0., 0., .3]), np.array([0., 0., 1.]),
                np.array([0., 0., .7]), np.array(velocity), P, np.array([0., 0., -9.81]), .04, .02,
                ImpactRiskConfig(acceleration_std=0., paddle_std=0., timing_std=0.))
            return diagnostic["risk_impact_sigma_m"][0]
        self.assertGreater(sigma([1., 0, 0]), sigma([0., 0, 0]) * 5)

    def test_covariance_validation_and_risk_json_config(self):
        for value in (None, np.eye(3), np.diag([1, 1, 1, 1, 1, -1])):
            with self.assertRaises(ValueError):
                state_covariance(value)
        cfg = MPCConfig(impact_risk={"weight": 1000.})
        self.assertTrue(cfg.uses_covariance)
        self.assertIsInstance(cfg.impact_risk, ImpactRiskConfig)
        self.assertFalse(replace(cfg, impact_risk={"weight": 0.}).uses_covariance)
        with self.assertRaises(ValueError):
            MPCConfig(impact_risk={}, robust={})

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
    def test_logged_hybrid_prior_is_used_instead_of_ballistic_extrapolation(self):
        rows = [dict(time_s=0., estimate_position_m=[0, 0, .3], estimate_velocity_m_s=[0, 0, -2], true_position_m=[0, 0, .3]),
                dict(time_s=.04, estimate_position_m=[0, 0, .4], estimate_velocity_m_s=[0, 0, 2], true_position_m=[0, 0, .4],
                     hybrid_diagnostics=dict(predicted_position_m=[0, 0, .39]))]
        result = prediction_errors(rows, [0, 0, -9.81])
        self.assertAlmostEqual(result[1]["prediction_error_mm"], 10.)
        self.assertEqual(result[1]["prediction_m"], [0, 0, .39])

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
    def test_covariance_search_separates_selection_from_benchmark_and_caches_cases(self):
        from so101_robotic_learning.bounce_rl.mpc import trajectory_search as search
        def fake_episode(settings, directory, seconds, seed, **kwargs):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "config.json").write_text(json.dumps(settings))
            risk = settings["mpc"]["impact_risk"]
            duration = 1. if risk is None else 2.
            report = dict(task_metrics=dict(elapsed_sim_time_s=duration, valid_bounces=2,
                                           max_consecutive_bounces=2), late_plans=0, buffer_exhausted_steps=0)
            stats = dict(full_survival=False, stop_reason="ball_fell", worker_ms=dict(median=20.),
                         planning_ms=None, covariance_forecast_ms=None, capture_ms=None, risk_penalty=None)
            return report, stats
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(search, "snapshot_sources", return_value={}), \
             patch.object(search, "run_episode", side_effect=fake_episode) as run:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text(json.dumps(dict(mpc=dict(impact_risk={"weight": 300.}))))
            experiment = CovarianceSearch(config, root / "search", trials=1, top=1)
            result = experiment.run()
            self.assertEqual(len(result["selected"]), 1)
            self.assertEqual(result["selected"][0]["seed"], 42)
            self.assertTrue(all(r["seed"] == 84 and r["seconds"] == 10. for r in result["benchmark"]))
            self.assertEqual(run.call_count, 4)  # Finalist equals original risk, no repeated episode.
            original = next(r for r in result["benchmark"] if r["params"] is not None)
            self.assertEqual(set(original["aliases"]), {"original_risk", "selected_1"})
            self.assertTrue(all(call.kwargs["method"] == "hybrid" for call in run.call_args_list))
            self.assertTrue(all(call.kwargs["hybrid_config"] == experiment.observer for call in run.call_args_list))
            self.assertIsNone(experiment.base["mpc"]["impact_risk"])
            experiment.run()
            self.assertEqual(run.call_count, 4)
            with self.assertRaises(ValueError):
                CovarianceSearch(config, root / "search", trials=1, top=1, benchmark_seed=42)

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
    def test_recorded_states_replays_a_partial_final_control_step(self):
        import mujoco
        from tests import PROJECT_ROOT
        from so101_robotic_learning.bounce_rl.mpc.benchmark import recorded_states
        xml = str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml")
        model = mujoco.MjModel.from_xml_path(xml)
        model.opt.gravity[:] = [0, 0, -9.81]
        ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        model.body_mass[model.geom_bodyid[ball]] = .003
        for physics_dt, interval, frame_skip in ((.002, .04, 20), (1 / 600, 1 / 60, 10)):
            model.opt.timestep = physics_dt
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            targets = data.ctrl.copy()
            for _ in range(5):
                mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
            report = dict(xml=xml, gravity_m_s2=9.81, bounce_config=dict(ball_geom="ball"),
                          initial_pose="xml", initial_ball_position_override=None, decision_interval_s=interval,
                          steps=[dict(motor_targets_rad=targets.tolist(), sim_time_s=float(data.time),
                                      ball_position_m=data.geom_xpos[ball].tolist())])
            if frame_skip == 10:
                report.update(physics_timestep_s=physics_dt, frame_skip=frame_skip)
            reconstructed, states, error = recorded_states(report, 1)
            self.assertEqual(len(states), 1)
            self.assertEqual(error, 0)
            self.assertAlmostEqual(reconstructed.opt.timestep, physics_dt)

    def test_episode_duration_uses_native_or_overridden_control_frequency(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(evaluation.subprocess, "run", side_effect=self.fake_episode) as run:
            config = dict(mpc=dict(horizon=19), timing=dict(control_hz=60))
            evaluation.run_episode(config, Path(temporary) / "native", .1, 84)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--steps") + 1], "6")
            evaluation.run_episode(config, Path(temporary) / "override", .08, 84, control_hz=25)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--steps") + 1], "2")
            self.assertEqual(command[command.index("--control-hz") + 1], "25")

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
            covariance = evaluation.compare_covariance(config, root / "covariance", .08)
            self.assertEqual(run.call_count, 12)
            self.assertIsNone(covariance["variants"]["nominal"]["mpc"]["impact_risk"])
            self.assertEqual(covariance["variants"]["covariance"]["mpc"]["impact_risk"]["sigma_scale"], 2.5)
            self.assertTrue(all(row["filtering"] == "hybrid" for row in covariance["results"].values()))
            cameras = root / "cameras.json"
            cameras.write_text("{}", encoding="utf-8")
            with patch("so101_robotic_learning.bounce_rl.mpc.benchmark.benchmark_camera_calibration") as common:
                camera_cases = evaluation.compare_camera_calibration(config, cameras, root / "camera_calibration", .08)
            self.assertEqual(run.call_count, 14)
            self.assertEqual(camera_cases["variants"]["mujoco_geometry"], camera_cases["variants"]["checkerboard_geometry"])
            self.assertTrue(all(r["filtering"] == "hybrid" for r in camera_cases["results"].values()))
            commands = [c.args[0] for c in run.call_args_list[-2:]]
            self.assertEqual(sum("--camera-calibration" in c for c in commands), 1)
            self.assertEqual(common.call_count, 1)
            rate_cases = evaluation.compare_camera_rates(config, cameras, root / "camera_rates", .08)
            self.assertEqual(run.call_count, 16)
            commands = [c.args[0] for c in run.call_args_list[-2:]]
            self.assertEqual({float(c[c.index("--camera-hz") + 1]) for c in commands}, {25., 120.})
            self.assertEqual(rate_cases["variants"]["camera_25hz"], rate_cases["variants"]["camera_120hz"])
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
