"""Stereo uses image centers and calibration, without privileged ball state."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.perception.stereo import StereoCalibration, StereoBallSensor
from so101_robotic_learning.bounce_rl.perception.monocular import TrackingLostError
from tests import PROJECT_ROOT


class StereoTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
               for name in ("overview_cam", "overview_cam_2")]
        self.origins = self.data.cam_xpos[ids].copy()
        self.rotations = self.data.cam_xmat[ids].reshape(2, 3, 3).copy()
        self.fovys = self.model.cam_fovy[ids].copy()
        self.calibration = StereoCalibration(self.origins, self.rotations, self.fovys, 1920, 1080)

    def centers(self, point):
        values = [projection @ np.r_[point, 1.] for projection in self.calibration.projections]
        return [v[:2] / v[2] for v in values]

    def test_triangulation_recovers_known_points_and_uncertainty_is_positive(self):
        for point in ([.38, 0, .7], [.4, .05, .3], [.2, -.1, 1.]):
            centers = self.centers(point)
            actual, error = self.calibration.triangulate(centers)
            np.testing.assert_allclose(actual, point, atol=1e-12)
            self.assertLess(error, 1e-10)
            self.assertTrue((np.linalg.eigvalsh(self.calibration.covariance(centers)) > 0).all())
        with self.assertRaises(ValueError):
            StereoCalibration([self.origins[0]] * 2, self.rotations, self.fovys, 1920, 1080)

    def test_stereo_sensor_only_needs_rendering_and_timestamp_then_stops_on_loss(self):
        class Renderer:
            def __init__(self, *args, **kwargs):
                pass
            def update_scene(self, *args, **kwargs):
                pass
            def render(self):
                return np.zeros((1080, 1920, 3), dtype=np.uint8)
            def close(self):
                pass
        with patch("mujoco.Renderer", Renderer):
            sensor = StereoBallSensor(self.model, self.data)
        self.addCleanup(sensor.close)
        target = [.4, .01, .7]
        for tracker, center in zip(sensor.trackers, self.centers(target)):
            tracker.detect = lambda *_, value=center: dict(center=value)
        scene = SimpleNamespace(time=0.)  # No qpos, qvel, contact or warmstart access.
        estimate = sensor.capture(scene)
        np.testing.assert_allclose(estimate.position, target, atol=1e-12)
        self.assertTrue(estimate.measured)
        sensor.trackers[1].detect = lambda *_: None
        scene.time = .04
        self.assertFalse(sensor.capture(scene).measured)
        scene.time = .2
        with self.assertRaises(TrackingLostError):
            sensor.capture(scene)

    def test_history_sensor_uses_only_images_and_handles_a_missing_frame(self):
        class Renderer:
            def __init__(self, *args, **kwargs):
                pass
            def update_scene(self, *args, **kwargs):
                pass
            def render(self):
                return np.zeros((1080, 1920, 3), dtype=np.uint8)
            def close(self):
                pass
        with patch("mujoco.Renderer", Renderer):
            sensor = StereoBallSensor(self.model, self.data, method="trajectory")
        self.addCleanup(sensor.close)
        p, v, g = np.array([.38, 0, .7]), np.array([.1, 0, .5]), self.model.opt.gravity
        scene = SimpleNamespace(time=0.)
        for timestamp in (0., .04, .08):
            scene.time = timestamp
            for tracker, center in zip(sensor.trackers, self.centers(p + timestamp * v + .5 * timestamp ** 2 * g)):
                tracker.detect = lambda *_, value=center: dict(center=value)
            estimate = sensor.capture(scene)
        np.testing.assert_allclose(estimate.velocity, v + .08 * g, atol=1e-10)
        self.assertEqual(estimate.detection["history_samples"], 3)
        sensor.trackers[0].detect = lambda *_: None
        scene.time = .12
        estimate = sensor.capture(scene)
        np.testing.assert_allclose(estimate.position, p + .12 * v + .5 * .12 ** 2 * g, atol=1e-10)
        self.assertFalse(estimate.measured)
