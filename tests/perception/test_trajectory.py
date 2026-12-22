"""History fits must be causal and must not span a detected velocity change."""
import unittest

import numpy as np

from so101_robotic_learning.bounce_rl.perception.trajectory import BallisticHistory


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
