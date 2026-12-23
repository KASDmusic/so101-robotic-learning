"""Independent camera cadence must not change the physics or control interval."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.env.bounce_env import BounceEnv
from so101_robotic_learning.bounce_rl.perception.sampling import CameraClock
from so101_robotic_learning.bounce_rl.perception.stereo import StereoBallSensor, StereoCalibration
from so101_robotic_learning.bounce_rl.perception.hybrid import PaddleState
from so101_robotic_learning.bounce_rl.perception.monocular import TrackingLostError
from tests import PROJECT_ROOT, FIXTURES_DIR
from tests.perception.test_stereo import Renderer


class SamplingTests(unittest.TestCase):
    def test_120hz_on_500hz_grid_has_8_or_10ms_intervals_without_duplicates(self):
        clock = CameraClock(120., .002)
        frames = [0.]
        for timestamp in np.arange(1, 501) * .002:
            if clock.due(timestamp):
                frames.append(timestamp)
                self.assertFalse(clock.due(timestamp))
        self.assertEqual(len(frames), 121)
        np.testing.assert_array_equal(np.unique(np.rint(np.diff(frames) * 1000)), [8, 10])
        self.assertAlmostEqual(1 / np.mean(np.diff(frames)), 120.)
        deadlines = np.arange(1, 121) / 120
        delays = np.array(frames[1:]) - deadlines
        self.assertTrue(np.all(delays >= -1e-10))
        self.assertLess(float(delays.max()), .002)
        with self.assertRaises(ValueError):
            CameraClock(501., .002)

    def test_25hz_schedule_matches_existing_control_boundaries(self):
        clock = CameraClock(25., .002)
        frames = [t for t in np.arange(1, 501) * .002 if clock.due(t)]
        np.testing.assert_allclose(frames, np.arange(1, 26) * .04, atol=1e-12)

    def test_120hz_camera_and_60hz_control_align_on_600hz_physics(self):
        clock = CameraClock(120., 1 / 600)
        frames = [0.] + [t for t in np.arange(1, 601) / 600 if clock.due(t)]
        np.testing.assert_allclose(np.diff(frames), 1 / 120, atol=1e-12)
        np.testing.assert_allclose(frames[::2], np.arange(61) / 60, atol=1e-12)

    def test_physics_observer_callback_does_not_change_the_trajectory(self):
        times = []
        def observer(model, data):
            times.append(float(data.time))
        configs = dict(xml_path=str(FIXTURES_DIR / "bounce_fixture.xml"), render_observation_camera=False,
                       render_profile="train_fast", log_step_timing=False, frame_skip=20)
        baseline = BounceEnv(**configs)
        sampled = BounceEnv(**configs, physics_step_callback=observer)
        self.addCleanup(baseline.close)
        self.addCleanup(sampled.close)
        baseline.reset(seed=42)
        sampled.reset(seed=42)
        baseline.step(np.zeros(baseline.model.nu))
        sampled.step(np.zeros(sampled.model.nu))
        np.testing.assert_array_equal(sampled.data.qpos, baseline.data.qpos)
        np.testing.assert_array_equal(sampled.data.qvel, baseline.data.qvel)
        self.assertEqual(len(times), 20)
        self.assertAlmostEqual(times[-1], .04)

    def test_control_prediction_renders_no_image_and_does_not_skip_the_next_camera_frame(self):
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with patch("mujoco.Renderer", Renderer):
            sensor = StereoBallSensor(model, data, method="hybrid")
        self.addCleanup(sensor.close)
        point = np.array([.38, 0., .7])
        paddle = PaddleState([.38, 0., .3], [0, 0, 1], [0, 0, 0], [0, 0, 0])
        def centers(position):
            pixels = [P @ np.r_[position, 1.] for P in sensor.calibration.projections]
            return [p[:2] / p[2] for p in pixels]
        for tracker, center in zip(sensor.trackers, centers(point)):
            tracker.detect = lambda *_, value=center: dict(center=value)
        sensor.capture(SimpleNamespace(time=0.), paddle)
        with patch.object(sensor.renderers[0], "render", wraps=sensor.renderers[0].render) as render:
            predicted = sensor.predict_to(.008, paddle)
            render.assert_not_called()
        self.assertEqual(predicted.capture_seconds, 0.)
        self.assertEqual(sensor.last_image_time, 0.)
        np.testing.assert_allclose(predicted.position, point + .5 * .008 ** 2 * model.opt.gravity, atol=1e-12)
        for tracker, center in zip(sensor.trackers, centers(point + .5 * .01 ** 2 * model.opt.gravity)):
            tracker.detect = lambda *_, value=center: dict(center=value)
        measured = sensor.capture(SimpleNamespace(time=.01), paddle)
        self.assertTrue(measured.measured)
        self.assertAlmostEqual(sensor.last_image_time, .01)
        with self.assertRaises(TrackingLostError):
            sensor.predict_to(.2, paddle)
