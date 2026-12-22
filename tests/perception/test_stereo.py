"""Stereo uses image centers and calibration, without privileged ball state."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.perception.stereo import StereoCalibration, StereoBallSensor
from so101_robotic_learning.bounce_rl.perception.monocular import TrackingLostError
from so101_robotic_learning.bounce_rl.perception.hybrid import PaddleState
from tests import PROJECT_ROOT


class Renderer:
    def __init__(self, *args, **kwargs):
        pass
    def update_scene(self, *args, **kwargs):
        pass
    def render(self):
        return np.zeros((1080, 1920, 3), dtype=np.uint8)
    def close(self):
        pass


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

    def test_external_camera_positions_and_aim_preserve_requested_geometry(self):
        target = np.array([.22, 0, .52])
        np.testing.assert_allclose(np.linalg.norm(self.origins[:, :2], axis=1), .5, atol=1e-8)
        np.testing.assert_allclose(self.origins[:, 2], .95, atol=1e-12)
        for origin, rotation in zip(self.origins, self.rotations):
            toward = target - origin
            toward /= np.linalg.norm(toward)
            np.testing.assert_allclose(-rotation[:, 2], toward, atol=1e-8)

    def test_rgb_detector_accepts_large_nearby_ball_without_true_position(self):
        from so101_robotic_learning.bounce_rl.perception.monocular import MonocularBallTracker
        import cv2
        background = np.zeros((240, 320, 3), dtype=np.uint8)
        rgb = background.copy()
        cv2.circle(rgb, (160, 120), 20, (255, 90, 5), -1)
        tracker = MonocularBallTracker(background, 55, np.zeros(3), np.eye(3))
        detection = tracker.detect(rgb, 0.)
        self.assertIsNotNone(detection)
        self.assertLess(np.linalg.norm(detection["position"]), .5)

    def test_stereo_sensor_only_needs_rendering_and_timestamp_then_stops_on_loss(self):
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

    def test_hybrid_sensor_returns_covariance_without_privileged_scene_fields(self):
        with patch("mujoco.Renderer", Renderer):
            sensor = StereoBallSensor(self.model, self.data, method="hybrid")
        self.addCleanup(sensor.close)
        paddle = PaddleState([.38, 0, .3], [0, 0, 1], [0, 0, 0], [0, 0, 0])
        scene = SimpleNamespace(time=0.)
        for timestamp in (0., .04, .08):
            scene.time = timestamp
            point = np.array([.38, 0, .7]) + .5 * timestamp ** 2 * self.model.opt.gravity
            for tracker, center in zip(sensor.trackers, self.centers(point)):
                tracker.detect = lambda *_, value=center: dict(center=value)
            estimate = sensor.capture(scene, paddle=paddle)
        self.assertEqual(estimate.covariance.shape, (6, 6))
        np.testing.assert_allclose(estimate.velocity, .08 * self.model.opt.gravity, atol=1e-9)
        self.assertGreater(np.linalg.eigvalsh(estimate.covariance).min(), 0)
        sensor.trackers[0].detect = lambda *_: None
        scene.time = .12
        estimate = sensor.capture(scene, paddle=paddle)
        self.assertFalse(estimate.measured)
        self.assertGreater(estimate.age_s, 0)
        scene.time = .24
        with self.assertRaises(TrackingLostError):
            sensor.capture(scene, paddle=paddle)
