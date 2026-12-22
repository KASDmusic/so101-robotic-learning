"""RGB-only orange-ball tracking and causal position/velocity estimates."""
from dataclasses import dataclass
from time import perf_counter

import cv2
import mujoco
import numpy as np
from .trajectory import BallisticHistory


class MonocularBallTracker:
    """Only RGB, a calibration background, camera calibration and ball diameter."""
    def __init__(self, background, fovy, camera_position, camera_rotation, ball_diameter=.04,
                 ball_color="orange", depth_range=(.15, 3.)):
        self.ball_diameter = float(ball_diameter)
        self.ball_color = ball_color
        depths = np.asarray(depth_range, dtype=float)
        if depths.shape != (2,) or not np.isfinite(depths).all() or not 0 < depths[0] < depths[1]:
            raise ValueError("depth_range must contain increasing positive depths")
        self.min_depth, self.max_depth = depths
        self.background = background.astype(np.int16)
        self.height, self.width = background.shape[:2]
        self.focal = self.height / (2 * np.tan(np.deg2rad(fovy) / 2))
        self.origin = camera_position.copy()
        self.rotation = camera_rotation.copy()
        self.previous = None
        self.previous_velocity = np.zeros(2)
        self.previous_time = None
        self.history = []

    def detect(self, rgb, timestamp):
        start = perf_counter()
        difference = np.max(np.abs(rgb.astype(np.int16) - self.background), axis=2)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        # RGB/HSV only: no segmentation renderer, depth map, projected true
        # center or simulator-provided ROI. Orange hue limits are fixed before
        # evaluation and distinguish the ball from the yellow arm/red paddle.
        if self.ball_color == "orange":
            color = cv2.inRange(hsv, (5, 100, 50), (20, 255, 255)) > 0
        else:
            color = hsv[:, :, 1] < 50
        mask = ((difference > 12) & color).astype(np.uint8)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        candidates = []
        min_d = self.focal * self.ball_diameter / self.max_depth
        max_d = self.focal * self.ball_diameter / self.min_depth
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            diameter = 2 * np.sqrt(area / np.pi)
            if (area < max(6, 6 * (self.height / 320) ** 2)
                    or not .65 < w / h < 1.5 or not .45 < area / (w * h) < .95
                    or not min_d < diameter < max_d or x == 0 or y == 0
                    or x + w >= self.width or y + h >= self.height):
                continue
            center = centers[i]
            if self.previous is None:
                score = -float(area)  # Largest round foreground component.
            else:
                delta = timestamp - self.previous_time
                predicted = self.previous + self.previous_velocity * delta
                distance = float(np.linalg.norm(center - predicted))
                if distance > self.height * .25:
                    continue
                score = distance
            candidates.append((score, center, diameter))
        if not candidates:
            if self.previous_time is not None and timestamp - self.previous_time > .2:
                self.previous = None
                self.previous_velocity[:] = 0
            return None
        _, center, diameter = min(candidates, key=lambda row: row[0])
        if self.previous is not None:
            self.previous_velocity = (center - self.previous) / max(1e-6, timestamp - self.previous_time)
        self.previous, self.previous_time = center.copy(), timestamp
        depth = self.focal * self.ball_diameter / diameter
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        local = np.array([(center[0] - cx) * depth / self.focal,
                          -(center[1] - cy) * depth / self.focal, -depth])
        position = self.origin + self.rotation @ local
        return dict(position=position, center=center, diameter=diameter,
                    processing_ms=(perf_counter() - start) * 1000)


class BallisticFilter:
    """Causal constant-acceleration Kalman filter, no true state or bounce labels."""
    def __init__(self, gravity):
        self.gravity = np.asarray(gravity)
        self.state = None
        self.covariance = None
        self.time = None
        self.updates = 0

    def update(self, position, timestamp, measurement_covariance):
        if self.state is None:
            self.state = np.r_[position, np.zeros(3)]
            self.covariance = np.diag([.1 ** 2] * 3 + [3. ** 2] * 3)
        else:
            dt = timestamp - self.time
            F = np.eye(6)
            F[:3, 3:] = dt * np.eye(3)
            B = np.r_[.5 * dt ** 2 * np.eye(3), dt * np.eye(3)]
            self.state = F @ self.state + B @ self.gravity
            P = F @ self.covariance @ F.T + (20. ** 2) * (B @ B.T)
            H = np.c_[np.eye(3), np.zeros((3, 3))]
            innovation = position - self.state[:3]
            S = H @ P @ H.T + measurement_covariance
            K = np.linalg.solve(S, H @ P).T
            self.state += K @ innovation
            I = np.eye(6) - K @ H
            self.covariance = I @ P @ I.T + K @ measurement_covariance @ K.T
        self.time = timestamp
        self.updates += 1
        return self.state[:3].copy(), self.state[3:].copy()


@dataclass(frozen=True)
class BallEstimate:
    position: np.ndarray
    velocity: np.ndarray
    time_s: float
    measured: bool
    age_s: float
    capture_seconds: float
    detection: dict | None
    covariance: np.ndarray | None = None
    measurement_position: np.ndarray | None = None
    measurement_covariance: np.ndarray | None = None
    diagnostics: dict | None = None
    estimation_seconds: float = 0.


class TrackingLostError(RuntimeError):
    pass


class ExternalBallSensor:
    """Renderer is a simulated camera. Estimation consumes only its RGB pixels.

    No simulator ball pose, velocity, contact, depth or segmentation is used.
    Fixed camera calibration and a known sphere diameter are assumed available.
    """
    def __init__(self, model, initial_data, camera_name="overview_cam", width=1280, height=720,
                 method="raw", max_prediction_age=.12, history_window=6, reset_threshold=.008):
        if method not in ("raw", "kalman", "trajectory"):
            raise ValueError("method must be raw, kalman or trajectory")
        if max_prediction_age < 0 or not np.isfinite(max_prediction_age):
            raise ValueError("max_prediction_age must be finite and nonnegative")
        self.model = model
        self.method = method
        self.max_prediction_age = max_prediction_age
        self.camera_name = camera_name
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        if camera < 0 or ball < 0 or model.cam_bodyid[camera] != 0:
            raise ValueError("A fixed world camera and a named ball geometry are required")
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.rotation = initial_data.cam_xmat[camera].reshape(3, 3).copy()
        self.origin = initial_data.cam_xpos[camera].copy()
        # Calibration background only, before release. Restore scene appearance.
        alpha = float(model.geom_rgba[ball, 3])
        try:
            model.geom_rgba[ball, 3] = 0
            self.renderer.update_scene(initial_data, camera=camera_name)
            background = self.renderer.render().copy()
        finally:
            model.geom_rgba[ball, 3] = alpha
        self.tracker = MonocularBallTracker(background, model.cam_fovy[camera], self.origin, self.rotation)
        self.filter = BallisticFilter(model.opt.gravity.copy())
        self.gravity = model.opt.gravity.copy()
        self.history = BallisticHistory(self.gravity, history_window, reset_threshold)
        self.last_position = None
        self.last_velocity = np.zeros(3)
        self.last_measurement_time = None
        self.cached = None
        self.last_rgb = None

    def capture(self, camera_scene):
        # camera_scene is used for rendering and timestamping only. The detector
        # and filter never read its qpos, qvel, contact or warmstart arrays.
        timestamp = float(camera_scene.time)
        if self.cached is not None and timestamp == self.cached.time_s:
            return self.cached
        started = perf_counter()
        self.renderer.update_scene(camera_scene, camera=self.camera_name)
        rgb = self.renderer.render().copy()
        self.last_rgb = rgb
        detection = self.tracker.detect(rgb, timestamp)
        if detection is None:
            if self.last_measurement_time is None or timestamp - self.last_measurement_time > self.max_prediction_age + 1e-8:
                raise TrackingLostError("No recent image-only ball observation")
            age = timestamp - self.last_measurement_time
            if self.method == "trajectory":
                position, velocity = self.history.predict(timestamp)
                self.cached = BallEstimate(position, velocity, timestamp, False, age,
                                           perf_counter() - started, None)
                return self.cached
            if self.method == "kalman":
                position, velocity = self.filter.state[:3], self.filter.state[3:]
            else:
                position, velocity = self.last_position, self.last_velocity
            position = position + age * velocity + .5 * age ** 2 * self.gravity
            velocity = velocity + age * self.gravity
        else:
            age = 0.
            position = detection["position"].copy()
            if self.last_position is None:
                # Explicit launch-at-rest prior, not simulator velocity.
                velocity = np.zeros(3)
            else:
                velocity = (position - self.last_position) / (timestamp - self.last_measurement_time)
            self.last_velocity = velocity.copy()
            self.last_position = position.copy()
            self.last_measurement_time = timestamp
            lateral_sigma = np.linalg.norm(position - self.origin) / self.tracker.focal * .5
            depth_sigma = np.linalg.norm(position - self.origin) / detection["diameter"] * .5
            covariance = self.rotation @ np.diag([lateral_sigma ** 2] * 2 + [depth_sigma ** 2]) @ self.rotation.T
            fp, fv = self.filter.update(position, timestamp, covariance)
            if self.method == "kalman":
                position, velocity = fp, fv
            elif self.method == "trajectory":
                position, velocity, diagnostics = self.history.update(position, timestamp)
                detection.update(diagnostics)
        self.cached = BallEstimate(position.copy(), velocity.copy(), timestamp, detection is not None,
                                   age, perf_counter() - started, detection)
        return self.cached

    def close(self):
        self.renderer.close()


class EstimatedBallState:
    """Private planner data from robot encoders, known commands and ball estimate.

    Actual ball state and all simulator solver caches are excluded. Ball spin is
    unknown and initialized to zero. This assumption also applies to the camera-
    matched oracle comparison, so only linear ball state differs between modes.
    """
    def __init__(self, model, ball_joint):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ball_qpos = int(model.jnt_qposadr[ball_joint])
        self.ball_dof = int(model.jnt_dofadr[ball_joint])
        ball_q = set(range(self.ball_qpos, self.ball_qpos + 7))
        ball_v = set(range(self.ball_dof, self.ball_dof + 6))
        self.robot_qpos = [i for i in range(model.nq) if i not in ball_q]
        self.robot_qvel = [i for i in range(model.nv) if i not in ball_v]

    def update(self, robot_feedback, position, velocity, timestamp):
        position, velocity = np.asarray(position), np.asarray(velocity)
        if position.shape != (3,) or velocity.shape != (3,) or not np.isfinite(np.r_[position, velocity, timestamp]).all():
            raise ValueError("Estimated ball position, velocity and time must be finite")
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = timestamp
        self.data.qpos[self.robot_qpos] = robot_feedback.qpos[self.robot_qpos]
        self.data.qvel[self.robot_qvel] = robot_feedback.qvel[self.robot_qvel]
        self.data.ctrl[:] = robot_feedback.ctrl
        self.data.qpos[self.ball_qpos:self.ball_qpos + 3] = position
        self.data.qpos[self.ball_qpos + 3:self.ball_qpos + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_dof:self.ball_dof + 3] = velocity
        mujoco.mj_forward(self.model, self.data)
        # mj_forward may fill solver caches. Start every prediction with no
        # imported physical warmstart, identically in oracle and vision modes.
        self.data.qacc_warmstart[:] = 0
        return self.data
