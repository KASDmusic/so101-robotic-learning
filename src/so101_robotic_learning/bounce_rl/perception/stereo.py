"""Calibrated stereo reconstruction from synchronized RGB ball centers."""
from time import perf_counter

import cv2
import mujoco
import numpy as np

from .monocular import BallEstimate, BallisticFilter, MonocularBallTracker, TrackingLostError
from .trajectory import BallisticHistory
from .hybrid import HybridBallFilter, HybridConfig


class StereoCalibration:
    def __init__(self, origins, rotations, fovys, width, height):
        self.projections = []
        for origin, rotation, fovy in zip(origins, rotations, fovys):
            focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
            intrinsic = np.array([[focal, 0, (width - 1) / 2],
                                  [0, focal, (height - 1) / 2], [0, 0, 1]])
            # MuJoCo: right/up/back. OpenCV: right/down/forward.
            world_to_camera = np.diag([1., -1., -1.]) @ rotation.T
            self.projections.append(intrinsic @ np.c_[world_to_camera, -world_to_camera @ origin])
        if len(self.projections) != 2 or np.linalg.norm(np.asarray(origins[0]) - origins[1]) < 1e-6:
            raise ValueError("Two distinct calibrated camera origins are required")

    def triangulate(self, centers):
        centers = np.asarray(centers, dtype=float)
        homogeneous = cv2.triangulatePoints(self.projections[0], self.projections[1],
                                            centers[0].reshape(2, 1), centers[1].reshape(2, 1))[:, 0]
        if not np.isfinite(homogeneous).all() or abs(homogeneous[3]) < 1e-12:
            raise ValueError("Degenerate stereo observation")
        point = homogeneous[:3] / homogeneous[3]
        reprojection_error = 0.
        for projection, center in zip(self.projections, centers):
            image = projection @ np.r_[point, 1.]
            if image[2] <= 0:
                raise ValueError("Triangulated point is behind a camera")
            reprojection_error = max(reprojection_error, float(np.linalg.norm(image[:2] / image[2] - center)))
        return point, reprojection_error

    def covariance(self, centers, pixel_sigma=.5):
        centers = np.asarray(centers, dtype=float)
        jacobian = np.empty((3, 4))
        for i in range(4):
            perturbation = np.zeros(4)
            perturbation[i] = .1
            plus = self.triangulate(centers + perturbation.reshape(2, 2))[0]
            minus = self.triangulate(centers - perturbation.reshape(2, 2))[0]
            jacobian[:, i] = (plus - minus) / .2
        return pixel_sigma ** 2 * jacobian @ jacobian.T + 1e-10 * np.eye(3)


class StereoBallSensor:
    """Two ideal synchronized RGB cameras; no true ball state enters estimation."""
    def __init__(self, model, initial_data, camera_names=("overview_cam", "overview_cam_2"),
                 width=1920, height=1080, method="raw", max_prediction_age=.12,
                 history_window=6, reset_threshold=.008, hybrid_config=None):
        if method not in ("raw", "kalman", "trajectory", "hybrid") or len(camera_names) != 2:
            raise ValueError("Choose two cameras and raw, kalman, trajectory or hybrid estimation")
        if not np.isfinite(max_prediction_age) or max_prediction_age < 0:
            raise ValueError("max_prediction_age must be finite and nonnegative")
        self.model, self.method = model, method
        self.camera_names = tuple(camera_names)
        self.max_prediction_age = max_prediction_age
        self.gravity = model.opt.gravity.copy()
        self.history = BallisticHistory(self.gravity, history_window, reset_threshold)
        self.filter = BallisticFilter(self.gravity)
        self.renderers, self.trackers = [], []
        origins, rotations, fovys = [], [], []
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        if ball < 0:
            raise ValueError("A named ball geometry is required")
        config = HybridConfig(**hybrid_config) if isinstance(hybrid_config, dict) else hybrid_config
        self.hybrid = HybridBallFilter(self.gravity, float(model.geom_size[ball, 0]), config) if method == "hybrid" else None
        alpha = float(model.geom_rgba[ball, 3])
        try:
            for name in self.camera_names:
                camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                if camera < 0 or model.cam_bodyid[camera] != 0:
                    raise ValueError("Stereo cameras must be fixed in the world")
                origin = initial_data.cam_xpos[camera].copy()
                rotation = initial_data.cam_xmat[camera].reshape(3, 3).copy()
                origins.append(origin)
                rotations.append(rotation)
                fovys.append(float(model.cam_fovy[camera]))
                renderer = mujoco.Renderer(model, height=height, width=width)
                self.renderers.append(renderer)
                model.geom_rgba[ball, 3] = 0
                renderer.update_scene(initial_data, camera=name)
                background = renderer.render().copy()
                model.geom_rgba[ball, 3] = alpha
                self.trackers.append(MonocularBallTracker(background, model.cam_fovy[camera], origin, rotation))
            self.calibration = StereoCalibration(origins, rotations, fovys, width, height)
        except Exception:
            self.close()
            raise
        finally:
            model.geom_rgba[ball, 3] = alpha
        self.last_position = None
        self.last_velocity = np.zeros(3)
        self.last_measurement_time = None
        self.cached = None
        self.last_rgbs = []

    def capture(self, camera_scene, paddle=None):
        timestamp = float(camera_scene.time)
        if self.cached is not None and timestamp == self.cached.time_s:
            return self.cached
        started = perf_counter()
        if self.hybrid is not None and paddle is None:
            raise ValueError("Hybrid estimation requires paddle kinematics from robot encoders")
        detections = []
        self.last_rgbs = []
        for name, renderer, tracker in zip(self.camera_names, self.renderers, self.trackers):
            renderer.update_scene(camera_scene, camera=name)
            rgb = renderer.render().copy()
            self.last_rgbs.append(rgb)
            detections.append(tracker.detect(rgb, timestamp))
        detection = None
        if all(d is not None for d in detections):
            centers = [d["center"] for d in detections]
            try:
                position, error = self.calibration.triangulate(centers)
                if error <= 3.:
                    detection = dict(centers=centers, reprojection_error_px=error)
            except ValueError:
                pass
        estimation_started = perf_counter()
        measurement = position.copy() if detection is not None else None
        covariance = self.calibration.covariance(centers) if detection is not None else None
        if self.hybrid is not None:
            position, velocity, state_covariance, diagnostics = self.hybrid.update(measurement, timestamp, covariance, paddle)
            accepted = diagnostics["measurement_accepted"]
            if accepted:
                self.last_measurement_time = timestamp
            if self.last_measurement_time is None or timestamp - self.last_measurement_time > self.max_prediction_age + 1e-8:
                raise TrackingLostError("No recent accepted stereo observation")
            age = timestamp - self.last_measurement_time
            self.cached = BallEstimate(position, velocity, timestamp, accepted, age, perf_counter() - started,
                                       detection, covariance=state_covariance, measurement_position=measurement,
                                       measurement_covariance=covariance, diagnostics=diagnostics,
                                       estimation_seconds=perf_counter() - estimation_started)
            return self.cached
        if detection is None:
            if self.last_measurement_time is None or timestamp - self.last_measurement_time > self.max_prediction_age + 1e-8:
                raise TrackingLostError("No recent valid stereo observation")
            age = timestamp - self.last_measurement_time
            if self.method == "trajectory":
                position, velocity = self.history.predict(timestamp)
                self.cached = BallEstimate(position, velocity, timestamp, False, age,
                                           perf_counter() - started, None,
                                           estimation_seconds=perf_counter() - estimation_started)
                return self.cached
            if self.method == "kalman":
                position, velocity = self.filter.state[:3], self.filter.state[3:]
            else:
                position, velocity = self.last_position, self.last_velocity
            position = position + age * velocity + .5 * age ** 2 * self.gravity
            velocity = velocity + age * self.gravity
        else:
            age = 0.
            velocity = (np.zeros(3) if self.last_position is None else
                        (position - self.last_position) / (timestamp - self.last_measurement_time))
            self.last_position, self.last_velocity = position.copy(), velocity.copy()
            self.last_measurement_time = timestamp
            fp, fv = self.filter.update(position, timestamp, covariance)
            if self.method == "kalman":
                position, velocity = fp, fv
            elif self.method == "trajectory":
                position, velocity, diagnostics = self.history.update(position, timestamp)
                detection.update(diagnostics)
        self.cached = BallEstimate(position.copy(), velocity.copy(), timestamp, detection is not None,
                                   age, perf_counter() - started, detection, measurement_position=measurement,
                                   measurement_covariance=covariance,
                                   estimation_seconds=perf_counter() - estimation_started)
        return self.cached

    def close(self):
        for renderer in self.renderers:
            renderer.close()
