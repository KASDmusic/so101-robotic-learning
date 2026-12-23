"""Calibration geometry and RGB detection, independent of any simulator state."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

CV_TO_MUJOCO = np.diag([1., -1., -1.])


def vector(value, size, name):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {size}-vector")
    return result


@dataclass(frozen=True)
class BoardSpec:
    columns: int = 7  # Internal corners, not squares.
    rows: int = 5
    square_size: float = .03

    def __post_init__(self):
        if (type(self.columns) is not int or type(self.rows) is not int
                or min(self.columns, self.rows) < 3 or self.columns == self.rows
                or not np.isfinite(self.square_size) or self.square_size <= 0):
            raise ValueError("Use distinct corner counts >= 3 and a positive metric square size")

    @property
    def points(self):
        xy = np.mgrid[:self.columns, :self.rows].T.reshape(-1, 2)
        return np.c_[xy * self.square_size, np.zeros(len(xy))].astype(np.float64)

    @property
    def center(self):
        return np.array([(self.columns - 1) / 2, (self.rows - 1) / 2, 0.]) * self.square_size

    @property
    def marker(self):
        return np.array([-1.4, -1.4, 0.]) * self.square_size


@dataclass(frozen=True)
class BoardPose:
    """Known world pose of the first internal corner, board +Z facing cameras."""
    origin: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "origin", vector(self.origin, 3, "Board origin"))
        matrix = np.array(self.rotation, dtype=float, copy=True)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-8)
                or not np.isclose(np.linalg.det(matrix), 1., atol=1e-8)):
            raise ValueError("Board rotation must be a proper rotation matrix")
        object.__setattr__(self, "rotation", matrix)

    @classmethod
    def from_center(cls, board, center, angles_deg=(0., 0., 0.)):
        rotation = Rotation.from_euler("xyz", vector(angles_deg, 3, "Board angles"), degrees=True).as_matrix()
        return cls(vector(center, 3, "Board center") - rotation @ board.center, rotation)

    def world_points(self, points):
        return np.asarray(points) @ self.rotation.T + self.origin


@dataclass(frozen=True)
class CameraIntrinsics:
    matrix: np.ndarray
    width: int
    height: int
    distortion: np.ndarray = None

    def __post_init__(self):
        matrix = np.array(self.matrix, dtype=float, copy=True)
        distortion = np.zeros(5) if self.distortion is None else np.array(self.distortion, dtype=float).reshape(-1).copy()
        if (type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) < 1
                or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], [0, 0, 1])
                or not np.allclose([matrix[0, 1], matrix[1, 0]], 0)
                or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()):
            raise ValueError("Invalid OpenCV intrinsic matrix, image dimensions or distortion coefficients")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "distortion", distortion)

    @classmethod
    def from_fovy(cls, width, height, fovy_deg):
        if not np.isfinite(fovy_deg) or not 0 < fovy_deg < 180:
            raise ValueError("Vertical field of view must be between 0 and 180 degrees")
        focal = height / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
        return cls(np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]), width, height)

    def resized(self, width, height):
        sx, sy = width / self.width, height / self.height
        matrix = self.matrix.copy()
        matrix[0, 0] *= sx
        matrix[1, 1] *= sy
        matrix[0, 2] = (matrix[0, 2] + .5) * sx - .5
        matrix[1, 2] = (matrix[1, 2] + .5) * sy - .5
        return CameraIntrinsics(matrix, width, height, self.distortion)


@dataclass(frozen=True)
class CameraPose:
    """OpenCV world-to-camera transform: p_camera = R @ p_world + t."""
    world_to_camera: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        # Reuse rigid-transform validation, without changing its convention.
        checked = BoardPose(self.translation, self.world_to_camera)
        object.__setattr__(self, "translation", checked.origin)
        object.__setattr__(self, "world_to_camera", checked.rotation)

    @property
    def position(self):
        return -self.world_to_camera.T @ self.translation

    @property
    def rotation_mujoco(self):
        return self.world_to_camera.T @ CV_TO_MUJOCO

    def as_dict(self):
        rotation = Rotation.from_matrix(self.rotation_mujoco)
        q = rotation.as_quat()
        return dict(position_m=self.position.tolist(),
                    camera_to_world_mujoco=self.rotation_mujoco.tolist(),
                    euler_xyz_deg=rotation.as_euler("xyz", degrees=True).tolist(),
                    quaternion_wxyz=q[[3, 0, 1, 2]].tolist(),
                    world_to_camera_opencv=self.world_to_camera.tolist(),
                    translation_opencv_m=self.translation.tolist())


class BoardNotFoundError(ValueError):
    """The board or its orientation marker cannot be identified reliably."""


def detect_board(rgb, board, intrinsics, marker_tolerance_px=8.):
    """Return ordered internal corners using only RGB, geometry and intrinsics.

    A blue marker outside the negative-X/negative-Y board corner disambiguates
    checkerboard reversal. Planar pose alternatives are scored in image space.
    """
    if not np.isfinite(marker_tolerance_px) or marker_tolerance_px <= 0:
        raise ValueError("Marker tolerance must be finite and positive")
    image = np.asarray(rgb)
    if image.shape != (intrinsics.height, intrinsics.width, 3) or image.dtype != np.uint8:
        raise ValueError("RGB image must be uint8 and match the intrinsic image dimensions")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, (board.columns, board.rows),
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not found:
        raise BoardNotFoundError("Checkerboard internal corners not found")
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (100, 120, 45), (135, 255, 255))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    markers = centers[1:][stats[1:, cv2.CC_STAT_AREA] >= 6]
    if count <= 1 or not len(markers):
        raise BoardNotFoundError("Blue orientation marker not found")
    grid = corners.reshape(board.rows, board.columns, 2)
    alternatives = (grid, grid[::-1, ::-1], grid[::-1], grid[:, ::-1])
    best = None
    for candidate in alternatives:
        pixels = np.ascontiguousarray(candidate.reshape(-1, 2), dtype=np.float64)
        result = cv2.solvePnPGeneric(board.points, pixels, intrinsics.matrix, intrinsics.distortion,
                                    flags=cv2.SOLVEPNP_IPPE)
        for rvec, tvec in zip(result[1], result[2]):
            rvec, tvec = cv2.solvePnPRefineLM(board.points, pixels, intrinsics.matrix, intrinsics.distortion, rvec, tvec)
            rotation = cv2.Rodrigues(rvec)[0]
            position = -rotation.T @ tvec.reshape(3)
            depths = (board.points @ rotation.T + tvec.reshape(3))[:, 2]
            if position[2] <= 0 or np.min(depths) <= 0:
                continue
            marker = cv2.projectPoints(board.marker.reshape(1, 3), rvec, tvec,
                                       intrinsics.matrix, intrinsics.distortion)[0].reshape(2)
            marker_error = float(np.min(np.linalg.norm(markers - marker, axis=1)))
            reprojection = cv2.projectPoints(board.points, rvec, tvec, intrinsics.matrix,
                                             intrinsics.distortion)[0].reshape(-1, 2)
            rmse = float(np.sqrt(np.mean(np.sum((reprojection - pixels) ** 2, axis=1))))
            score = marker_error + rmse
            if best is None or score < best[0]:
                best = (score, pixels.copy(), marker_error, rmse)
    if best is None or best[2] > marker_tolerance_px or best[3] > 2.:
        raise BoardNotFoundError("Ambiguous board orientation or excessive reprojection error")
    return best[1], dict(marker_error_px=best[2], corner_rmse_px=best[3])


def estimate_camera(views, board, intrinsics, min_views=3):
    """Fit one fixed camera to (RGB, known BoardPose) views, without camera truth."""
    if type(min_views) is not int or min_views < 1:
        raise ValueError("min_views must be a positive integer")
    world, pixels, records = [], [], []
    initial = None
    for index, (rgb, pose) in enumerate(views):
        try:
            detected, diagnostic = detect_board(rgb, board, intrinsics)
        except BoardNotFoundError as error:
            records.append(dict(view=index, accepted=False, reason=str(error)))
            continue
        points = pose.world_points(board.points)
        world.append(points)
        pixels.append(detected)
        if initial is None:
            ok, rvec, tvec = cv2.solvePnP(board.points, detected, intrinsics.matrix, intrinsics.distortion,
                                         flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                raise ValueError("Initial planar pose could not be estimated")
            rotation = cv2.Rodrigues(rvec)[0] @ pose.rotation.T
            initial = (cv2.Rodrigues(rotation)[0], tvec.reshape(3, 1) - rotation @ pose.origin.reshape(3, 1))
        records.append(dict(view=index, accepted=True, detected_corners=len(detected), **diagnostic))
    if len(world) < min_views:
        raise BoardNotFoundError(f"Only {len(world)} usable views, require {min_views}: {records}")
    objects, images = np.concatenate(world), np.concatenate(pixels)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(objects, images, intrinsics.matrix, intrinsics.distortion,
        rvec=initial[0], tvec=initial[1], useExtrinsicGuess=True, iterationsCount=200,
        reprojectionError=2., confidence=.999, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < .8 * len(objects):
        raise ValueError("Too few consistent checkerboard correspondences")
    indices = inliers.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(objects[indices], images[indices], intrinsics.matrix,
                                     intrinsics.distortion, rvec, tvec)
    rotation = cv2.Rodrigues(rvec)[0]
    if np.min((objects @ rotation.T + tvec.reshape(3))[:, 2]) <= 0:
        raise ValueError("Estimated checkerboard points lie behind the camera")
    reprojection = cv2.projectPoints(objects, rvec, tvec, intrinsics.matrix, intrinsics.distortion)[0].reshape(-1, 2)
    errors = np.linalg.norm(reprojection - images, axis=1)
    return CameraPose(rotation, tvec.reshape(3)), dict(
        accepted_views=len(world), total_views=len(records), total_corners=len(objects), inliers=len(indices),
        reprojection_rmse_px=float(np.sqrt(np.mean(errors ** 2))),
        inlier_rmse_px=float(np.sqrt(np.mean(errors[indices] ** 2))),
        reprojection_max_px=float(errors.max()), views=records)


def compare_pose(estimate, reference_position, reference_rotation_mujoco):
    """Diagnostic-only comparison. Never called by the image estimator."""
    reference = BoardPose(reference_position, reference_rotation_mujoco)
    error = estimate.position - reference.origin
    angle = Rotation.from_matrix(reference.rotation.T @ estimate.rotation_mujoco).magnitude()
    return dict(position_error_mm=float(np.linalg.norm(error) * 1000),
                position_error_xyz_mm=(error * 1000).tolist(), orientation_error_deg=float(np.rad2deg(angle)))


def load_camera_calibration(path, cameras, width, height):
    """Load only checkerboard estimates, never fall back to reference extrinsics."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    values = {}
    for name in cameras:
        entry = report["cameras"][name]
        estimated = entry["estimated"]
        checked = BoardPose(estimated["position_m"], estimated["camera_to_world_mujoco"])
        optics = CameraIntrinsics(entry["intrinsics"]["matrix"], report["width"], report["height"],
                                  entry["intrinsics"].get("distortion"))
        if not np.isclose(width / height, optics.width / optics.height):
            raise ValueError("Simulation capture and checkerboard calibration must have the same aspect ratio")
        values[name] = (checked.origin, checked.rotation, optics.resized(width, height))
    return values
