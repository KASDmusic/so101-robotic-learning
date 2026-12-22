"""History fits must be causal and must not span a detected velocity change."""
import unittest
from dataclasses import replace

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.perception.trajectory import BallisticHistory
from so101_robotic_learning.bounce_rl.perception.hybrid import HybridBallFilter, HybridConfig, PaddleState, PaddleKinematics
from tests import PROJECT_ROOT


class TrajectoryTests(unittest.TestCase):
    def test_irregular_samples_recover_current_velocity_and_predict(self):
        g = np.array([0., 0., -9.81])
        p, v = np.array([.38, .01, .8]), np.array([.1, -.2, 1.])
        history = BallisticHistory(g)
        for t in (0., .035, .08, .125, .17):
            fitted, velocity, _ = history.update(p + t * v + .5 * t * t * g, t)
        np.testing.assert_allclose(fitted, p + .17 * v + .5 * .17 ** 2 * g, atol=1e-12)
        np.testing.assert_allclose(velocity, v + .17 * g, atol=1e-12)
        predicted, predicted_velocity = history.predict(.21)
        np.testing.assert_allclose(predicted, p + .21 * v + .5 * .21 ** 2 * g, atol=1e-12)
        np.testing.assert_allclose(predicted_velocity, v + .21 * g, atol=1e-12)
        with self.assertRaises(ValueError):
            history.update(p, .16)

    def test_detected_bounce_discards_old_flight_then_reacquires(self):
        g = np.array([0., 0., -9.81])
        history = BallisticHistory(g)
        for t in (0., .04, .08):
            history.update(np.array([.38, 0, .6]) + .5 * t * t * g, t)
        p = np.array([.38, 0, .65])
        _, _, diagnostics = history.update(p, .12)
        self.assertTrue(diagnostics["trajectory_reset"])
        self.assertEqual(len(history.samples), 1)
        v = np.array([0., 0., 2.])
        _, velocity, _ = history.update(p + .04 * v + .5 * .04 ** 2 * g, .16)
        np.testing.assert_allclose(velocity, v + .04 * g, atol=1e-12)

    def test_window_is_bounded_and_invalid_settings_rejected(self):
        for window in (0, 1, 2.5):
            with self.assertRaises(ValueError):
                BallisticHistory([0, 0, -9.81], window=window)
        history = BallisticHistory([0, 0, 0], window=3)
        for i in range(10):
            history.update(np.array([i, 0, 0]), float(i))
        self.assertEqual(len(history.samples), 3)


class HybridTests(unittest.TestCase):
    def paddle(self):
        return PaddleState([.38, 0, .3], [0, 0, 1], [0, 0, 0], [0, 0, 0])

    def test_free_flight_current_velocity_and_positive_covariance(self):
        gravity = np.array([0., 0., -9.81])
        tracker = HybridBallFilter(gravity)
        for time in np.arange(6) * .04:
            p, v, P, diagnostics = tracker.update(np.array([.38, 0, .7]) + .5 * time ** 2 * gravity,
                                                   float(time), np.eye(3) * 1e-6, self.paddle())
            self.assertTrue(diagnostics["measurement_accepted"])
            np.testing.assert_allclose(v, time * gravity, atol=1e-9)
            np.testing.assert_allclose(P, P.T, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(P).min(), 0)
        self.assertEqual(diagnostics["mode"], "flight")

    def test_impact_reverses_velocity_without_zeroing_it_or_contact_labels(self):
        tracker = HybridBallFilter([0, 0, -9.81])
        impact_time = np.sqrt(2 * (.7 - .32) / 9.81)
        outgoing = .85 * 9.81 * impact_time
        for time in np.arange(9) * .04:
            z = .7 - .5 * 9.81 * time ** 2 if time < impact_time else (
                .32 + outgoing * (time - impact_time) - .5 * 9.81 * (time - impact_time) ** 2)
            p, v, P, diagnostics = tracker.update([.38, 0, z], float(time), np.eye(3) * 1e-6, self.paddle())
            self.assertTrue(diagnostics["measurement_accepted"])
            if .28 <= time < .30:
                self.assertGreater(v[2], 1.)
                self.assertGreater(diagnostics["impact_probability"], .5)
                self.assertGreater(diagnostics["hypotheses"], 1)
                self.assertLess(abs(v[2] - (outgoing - 9.81 * (time - impact_time))), .5)

    def test_missing_and_rejected_observations_increase_uncertainty(self):
        tracker = HybridBallFilter([0, 0, -9.81])
        tracker.update([.38, 0, .7], 0., np.eye(3) * 1e-6)
        previous = tracker.covariance.copy()
        _, _, covariance, diagnostics = tracker.update(None, .04)
        self.assertFalse(diagnostics["measurement_accepted"])
        self.assertGreater(np.trace(covariance), np.trace(previous))
        p, _, _, diagnostics = tracker.update([10, 10, 10], .08, np.eye(3) * 1e-6)
        self.assertFalse(diagnostics["measurement_accepted"])
        self.assertLess(p[0], 1)

    def test_kinematics_does_not_read_ball_state_contacts_or_true_paddle_fields(self):
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        data = mujoco.MjData(model)
        ball = model.body_jntadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")]
        kinematics = PaddleKinematics(model, ball)
        expected = kinematics.update(data)
        class RestrictedArray:
            def __init__(self, source, allowed):
                self.source, self.allowed = source, set(allowed)
            def __getitem__(self, indices):
                if not set(indices).issubset(self.allowed):
                    raise AssertionError("Ball state was read")
                return self.source[indices]
        class Feedback:
            qpos = RestrictedArray(data.qpos, kinematics.robot_qpos)
            qvel = RestrictedArray(data.qvel, kinematics.robot_qvel)
        actual = kinematics.update(Feedback())
        np.testing.assert_array_equal(actual.position, expected.position)
        np.testing.assert_array_equal(actual.velocity, expected.velocity)

    def test_restitution_uncertainty_affects_impact_prediction_covariance(self):
        traces = []
        for std in (0., .3):
            tracker = HybridBallFilter([0, 0, -9.81], config=replace(HybridConfig(), restitution_std=std))
            for time in np.arange(7) * .04:
                tracker.update([.38, 0, .7 - .5 * 9.81 * time ** 2], float(time), np.eye(3) * 1e-6, self.paddle())
            _, _, covariance, _ = tracker.update(None, .28, paddle=self.paddle())
            traces.append(np.trace(covariance))
        self.assertGreater(traces[1], traces[0])

    def test_invalid_configuration_and_nonincreasing_time_are_rejected(self):
        with self.assertRaises(ValueError):
            HybridConfig(restitution=1.5)
        tracker = HybridBallFilter([0, 0, -9.81])
        tracker.update([0, 0, 1], 0., np.eye(3))
        with self.assertRaises(ValueError):
            tracker.update([0, 0, 1], 0., np.eye(3))
