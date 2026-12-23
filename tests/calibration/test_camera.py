"""Check frame conventions, RGB orientation markers and independent pose fitting."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from so101_robotic_learning.bounce_rl.calibration import (
    BoardSpec, BoardPose, CameraIntrinsics, CameraPose, BoardNotFoundError,
    detect_board, estimate_camera, compare_pose,
)
from so101_robotic_learning.bounce_rl.calibration.simulation import build_scene, default_poses
from tests import PROJECT_ROOT


def reference_camera():
    position = np.array([.323, -.382, .95])
    forward = np.array([.27, 0., .5]) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation_cv = np.column_stack((right, np.cross(forward, right), forward))
    return CameraPose(rotation_cv.T, -rotation_cv.T @ position)


def render_board_image(board, pose, camera, optics):
    """Independent ideal image fixture through a plane homography, no MuJoCo."""
    density = 3200.
    low = -1.8 * board.square_size
    high = np.array([board.columns + .8, board.rows + .8]) * board.square_size
    size = np.ceil((high - low) * density).astype(int)
    texture = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    def pixel(xy):
        return tuple(np.rint((np.asarray(xy) - low) * density).astype(int))
    for r in range(board.rows + 1):
        for c in range(board.columns + 1):
            color = 10 if (c + r) % 2 == 0 else 245
            cv2.rectangle(texture, pixel([(c - 1) * board.square_size, (r - 1) * board.square_size]),
                          pixel([c * board.square_size, r * board.square_size]), [color] * 3, -1)
    cv2.rectangle(texture, pixel(board.marker[:2] - .2 * board.square_size),
                  pixel(board.marker[:2] + .2 * board.square_size), [8, 40, 240], -1)
    corners = np.array([[low, low, 0], [high[0], low, 0], [high[0], high[1], 0], [low, high[1], 0]])
    world = pose.world_points(corners)
    projected = cv2.projectPoints(world, cv2.Rodrigues(camera.world_to_camera)[0], camera.translation,
                                  optics.matrix, optics.distortion)[0].reshape(-1, 2)
    source = np.array([[0, 0], [size[0], 0], size, [0, size[1]]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, projected.astype(np.float32))
    return cv2.warpPerspective(texture, transform, (optics.width, optics.height),
                               flags=cv2.INTER_LINEAR, borderValue=(160, 160, 160))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.board = BoardSpec()
        self.optics = CameraIntrinsics.from_fovy(960, 720, 55.)
        self.camera = reference_camera()

    def test_metric_geometry_and_coordinate_conventions(self):
        self.assertEqual(self.board.points.shape, (35, 3))
        np.testing.assert_array_equal(self.board.points[0], [0, 0, 0])
        np.testing.assert_allclose(self.board.points[1], [.03, 0, 0])
        np.testing.assert_allclose(self.camera.position, [.323, -.382, .95])
        result = compare_pose(self.camera, self.camera.position, self.camera.rotation_mujoco)
        self.assertAlmostEqual(result["orientation_error_deg"], 0., places=10)
        self.assertAlmostEqual(result["position_error_mm"], 0., places=10)
        self.assertAlmostEqual(self.optics.matrix[0, 2], 479.5)
        for action in (lambda: BoardSpec(square_size=0), lambda: BoardSpec(columns=5, rows=5),
                       lambda: BoardPose([0, 0, 0], np.diag([1, 1, -1])),
                       lambda: CameraIntrinsics.from_fovy(960, 720, 180),
                       lambda: CameraIntrinsics(np.eye(3), 960, 720, [0, 0])):
            with self.assertRaises(ValueError):
                action()

    def test_rgb_marker_recovers_corner_order_even_with_camera_roll(self):
        pose = default_poses(self.board)[1]
        for roll in (0., 180.):
            turn = Rotation.from_euler("z", roll, degrees=True).as_matrix()
            camera = CameraPose(turn @ self.camera.world_to_camera, turn @ self.camera.translation)
            rgb = render_board_image(self.board, pose, camera, self.optics)
            corners, diagnostic = detect_board(rgb, self.board, self.optics)
            expected = cv2.projectPoints(pose.world_points(self.board.points), cv2.Rodrigues(camera.world_to_camera)[0],
                camera.translation, self.optics.matrix, self.optics.distortion)[0].reshape(-1, 2)
            self.assertLess(float(np.max(np.linalg.norm(corners - expected, axis=1))), 1.)
            self.assertLess(diagnostic["marker_error_px"], 2.)

    def test_missing_marker_and_missing_board_are_rejected(self):
        rgb = render_board_image(self.board, default_poses(self.board)[0], self.camera, self.optics)
        blue = (rgb[:, :, 2] > 150) & (rgb[:, :, 0] < 60) & (rgb[:, :, 1] < 100)
        rgb[blue] = 255
        for image in (rgb, np.full_like(rgb, 160)):
            with self.assertRaises(BoardNotFoundError):
                detect_board(image, self.board, self.optics)

    def test_multiview_fit_depends_on_known_board_frame_not_camera_truth(self):
        poses = default_poses(self.board)[:3]
        observations = [cv2.projectPoints(p.world_points(self.board.points), cv2.Rodrigues(self.camera.world_to_camera)[0],
                        self.camera.translation, self.optics.matrix, self.optics.distortion)[0].reshape(-1, 2) for p in poses]
        images = [np.zeros((1, 1, 3), dtype=np.uint8)] * 3  # Detector mocked, fitting remains real.
        transform = Rotation.from_euler("xyz", [10, 20, -35], degrees=True).as_matrix()
        shift = np.array([.2, -.3, .15])
        changed_poses = [BoardPose(transform @ p.origin + shift, transform @ p.rotation) for p in poses]
        for board_poses, position, rotation in (
                (poses, self.camera.position, self.camera.rotation_mujoco),
                (changed_poses, transform @ self.camera.position + shift, transform @ self.camera.rotation_mujoco)):
            with patch("so101_robotic_learning.bounce_rl.calibration.camera.detect_board",
                       side_effect=[(v.copy(), {}) for v in observations]):
                estimated, diagnostics = estimate_camera(list(zip(images, board_poses)), self.board, self.optics)
            errors = compare_pose(estimated, position, rotation)
            self.assertLess(errors["position_error_mm"], .01)
            self.assertLess(errors["orientation_error_deg"], .001)
            self.assertEqual(diagnostics["inliers"], 105)

    def test_bad_views_do_not_silently_produce_an_estimate(self):
        pose = default_poses(self.board)[0]
        with patch("so101_robotic_learning.bounce_rl.calibration.camera.detect_board",
                   side_effect=BoardNotFoundError("occluded")):
            with self.assertRaisesRegex(BoardNotFoundError, "Only 0 usable views"):
                estimate_camera([(None, pose)] * 3, self.board, self.optics)

    def test_scene_is_temporary_noncolliding_and_has_the_requested_board_pose(self):
        source = PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"
        before = source.read_bytes()
        pose = default_poses(self.board)[2]
        model, scene = build_scene(source, self.board, 960, 720, pose)
        self.assertEqual(source.read_bytes(), before)
        board = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calibration_board")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.xpos[board], pose.origin)
        np.testing.assert_allclose(data.xmat[board].reshape(3, 3), pose.rotation, atol=1e-12)
        self.assertTrue(np.all(model.geom_contype[model.geom_bodyid == board] == 0))
        self.assertTrue(np.all(model.geom_conaffinity[model.geom_bodyid == board] == 0))
        with tempfile.TemporaryDirectory() as temporary:
            exported = Path(temporary) / "scene.xml"
            exported.write_text(scene, encoding="utf-8")
            mujoco.MjModel.from_xml_path(str(exported))  # Absolute mesh paths remain usable.
