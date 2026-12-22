"""Gaussian-sum flight/impact estimation from vision and robot encoders only.

Impact covariance uses numerical sensitivities, including the recomputed event
time. This is an approximate hybrid filter, not a certified saltation filter.
"""
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class HybridConfig:
    acceleration_std: float = .5
    observation_floor: float = .001
    initial_velocity_std: float = .5
    restitution: float = .85
    restitution_std: float = .15
    plane_std: float = .003
    impact_velocity_std: float = .2
    paddle_radius: float = .09
    contact_band: float = .01
    innovation_gate: float = 25.

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= self.restitution <= 1:
            raise ValueError("restitution must be between zero and one")
        if min(self.observation_floor, self.initial_velocity_std, self.paddle_radius, self.innovation_gate) <= 0:
            raise ValueError("Observation floor, initial uncertainty, paddle radius and gate must be positive")


@dataclass(frozen=True)
class PaddleState:
    position: np.ndarray
    normal: np.ndarray
    velocity: np.ndarray
    angular_velocity: np.ndarray

    def __post_init__(self):
        for name in vars(self):
            value = np.asarray(getattr(self, name), dtype=float).copy()
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite three-vector")
            if name == "normal":
                length = np.linalg.norm(value)
                if length < 1e-8:
                    raise ValueError("Paddle normal must be nonzero")
                value /= length
            value.flags.writeable = False
            object.__setattr__(self, name, value)


class PaddleKinematics:
    """Private forward kinematics that cannot import ball state or contacts."""
    def __init__(self, model, ball_joint, site_name="paddle_face"):
        self.model, self.data = model, mujoco.MjData(model)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site < 0 or model.jnt_type[ball_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("A paddle site and free ball joint are required")
        q, v = model.jnt_qposadr[ball_joint], model.jnt_dofadr[ball_joint]
        self.robot_qpos = np.setdiff1d(np.arange(model.nq), np.arange(q, q + 7))
        self.robot_qvel = np.setdiff1d(np.arange(model.nv), np.arange(v, v + 6))
        self.jac_position, self.jac_rotation = np.empty((3, model.nv)), np.empty((3, model.nv))

    def update(self, feedback):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.robot_qpos] = feedback.qpos[self.robot_qpos]
        self.data.qvel[self.robot_qvel] = feedback.qvel[self.robot_qvel]
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self.jac_position, self.jac_rotation, self.site)
        return PaddleState(self.data.site_xpos[self.site], self.data.site_xmat[self.site].reshape(3, 3)[:, 2],
                           self.jac_position @ self.data.qvel, self.jac_rotation @ self.data.qvel)


def _psd(covariance):
    covariance = .5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    return (vectors * np.maximum(values, 1e-12)) @ vectors.T


class HybridBallFilter:
    def __init__(self, gravity, radius=.02, config=None):
        self.gravity = np.asarray(gravity, dtype=float)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all() or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Require finite gravity and positive ball radius")
        self.radius, self.config = radius, config or HybridConfig()
        self.state = self.covariance = self.time = self.paddle = None

    def _flight(self, state, dt):
        return np.r_[state[:3] + state[3:] * dt + .5 * self.gravity * dt ** 2,
                     state[3:] + self.gravity * dt]

    def _contact_time(self, state, dt, previous, current, plane_offset=0.):
        normal = previous.normal + current.normal
        normal /= np.linalg.norm(normal)
        center = previous.position + plane_offset * normal
        velocity = (current.position - previous.position) / dt
        a = .5 * np.dot(normal, self.gravity)
        b = np.dot(normal, state[3:] - velocity)
        c = np.dot(normal, state[:3] - center) - self.radius
        if abs(a) < 1e-10:
            return -c / b if b < -1e-6 else None
        discriminant = b * b - 4 * a * c
        if discriminant <= 0:
            return None
        roots = [(-b - np.sqrt(discriminant)) / (2 * a), (-b + np.sqrt(discriminant)) / (2 * a)]
        descending = [t for t in roots if 2 * a * t + b < -.02]
        return min(descending, key=lambda t: abs(t - np.clip(t, 0, dt))) if descending else None

    def _impact(self, state, dt, previous, current, offset=0., plane_offset=0., restitution=None):
        time = self._contact_time(state, dt, previous, current, plane_offset)
        time = np.clip((dt / 2 if time is None else time) + offset, 0, dt)
        fraction = time / dt
        normal = (1 - fraction) * previous.normal + fraction * current.normal
        normal /= np.linalg.norm(normal)
        center = (1 - fraction) * previous.position + fraction * current.position + plane_offset * normal
        at = self._flight(state, time)
        omega = (1 - fraction) * previous.angular_velocity + fraction * current.angular_velocity
        paddle_velocity = ((1 - fraction) * previous.velocity + fraction * current.velocity
                           + np.cross(omega, at[:3] - center))
        e = self.config.restitution if restitution is None else restitution
        outgoing = at[3:] - (1 + e) * np.dot(at[3:] - paddle_velocity, normal) * normal
        remaining = dt - time
        return np.r_[at[:3] + outgoing * remaining + .5 * self.gravity * remaining ** 2,
                     outgoing + self.gravity * remaining]

    def _models(self, dt, paddle):
        cfg = self.config
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        B = np.r_[.5 * dt ** 2 * np.eye(3), dt * np.eye(3)]
        Q = cfg.acceleration_std ** 2 * B @ B.T
        models = [(self._flight(self.state, dt), _psd(F @ self.covariance @ F.T + Q), 1., "flight")]
        if paddle is None or self.paddle is None or np.dot(paddle.normal, self.paddle.normal) < .5:
            return models
        time = self._contact_time(self.state, dt, self.paddle, paddle)
        if time is None:
            return models
        clipped = np.clip(time, 0, dt)
        at = self._flight(self.state, clipped)
        normal = self.paddle.normal
        center = self.paddle.position + clipped / dt * (paddle.position - self.paddle.position)
        difference = at[:3] - center
        clearance = np.dot(difference, normal) - self.radius
        radial = np.linalg.norm(difference - np.dot(difference, normal) * normal)
        sigma = np.sqrt(max(0., normal @ models[0][1][:3, :3] @ normal) + cfg.plane_std ** 2)
        if abs(clearance) > cfg.contact_band + 3 * sigma or radial > cfg.paddle_radius + self.radius:
            return models
        event_prior = .9 if 0 <= time <= dt else .2
        models[0] = (*models[0][:2], 1 - event_prior, "flight")
        relative_speed = abs(np.dot(at[3:] - (paddle.position - self.paddle.position) / dt, normal))
        time_std = np.clip(sigma / max(relative_speed, .1), .001, dt * .25)
        for offset, weight in ((-time_std, .2), (0., .6), (time_std, .2)):
            def transition(state, **kwargs):
                return self._impact(state, dt, self.paddle, paddle, offset, **kwargs)
            mean = transition(self.state)
            J = np.empty((6, 6))
            for axis in range(6):
                perturbation = np.zeros(6)
                perturbation[axis] = 1e-5 if axis < 3 else 1e-4
                J[:, axis] = (transition(self.state + perturbation) - transition(self.state - perturbation)) / (2 * perturbation[axis])
            de = (transition(self.state, restitution=cfg.restitution + 1e-4)
                  - transition(self.state, restitution=cfg.restitution - 1e-4)) / 2e-4
            dh = (transition(self.state, plane_offset=1e-5) - transition(self.state, plane_offset=-1e-5)) / 2e-5
            G = np.r_[max(0., dt - clipped - offset) * np.eye(3), np.eye(3)]
            covariance = (J @ self.covariance @ J.T + Q + cfg.restitution_std ** 2 * np.outer(de, de)
                          + cfg.plane_std ** 2 * np.outer(dh, dh) + cfg.impact_velocity_std ** 2 * G @ G.T)
            models.append((mean, _psd(covariance), event_prior * weight, "impact"))
        return models

    def update(self, position, timestamp, measurement_covariance=None, paddle=None):
        if not np.isfinite(timestamp) or (self.time is not None and timestamp <= self.time):
            raise ValueError("Timestamps must be finite and strictly increasing")
        measured = position is not None
        if measured:
            position, R = np.asarray(position, dtype=float), np.asarray(measurement_covariance, dtype=float)
            if position.shape != (3,) or R.shape != (3, 3) or not np.isfinite(position).all() or not np.isfinite(R).all():
                raise ValueError("Require a finite position and 3x3 measurement covariance")
            if np.linalg.eigvalsh(.5 * (R + R.T)).min() < -1e-10:
                raise ValueError("Measurement covariance must be positive semidefinite")
            R = _psd(R) + self.config.observation_floor ** 2 * np.eye(3)
        if self.state is None:
            if not measured:
                raise ValueError("Initialization requires a measurement")
            self.state = np.r_[position, np.zeros(3)]
            self.covariance = np.zeros((6, 6))
            self.covariance[:3, :3] = R
            self.covariance[3:, 3:] = self.config.initial_velocity_std ** 2 * np.eye(3)
            models = [(self.state.copy(), self.covariance.copy(), 1., "flight")]
            nis, weights, accepted = [0.], np.ones(1), True
        else:
            models = self._models(timestamp - self.time, paddle)
            weights = np.array([m[2] for m in models])
            nis, log_likelihoods = [], []
            if measured:
                for mean, covariance, _, _ in models:
                    residual = position - mean[:3]
                    S = covariance[:3, :3] + R
                    distance = float(residual @ np.linalg.solve(S, residual))
                    nis.append(distance)
                    log_likelihoods.append(-.5 * (distance + np.linalg.slogdet(S)[1]))
            accepted = measured and min(nis) <= self.config.innovation_gate
            if accepted:
                log_weights = np.log(weights) + log_likelihoods
                weights = np.exp(log_weights - max(log_weights))
                weights /= weights.sum()
        corrected = []
        for mean, covariance, _, mode in models:
            if accepted and self.time is not None:
                K = np.linalg.solve(covariance[:3, :3] + R, covariance[:3, :]).T
                mean = mean + K @ (position - mean[:3])
                I = np.eye(6)
                I[:, :3] -= K
                covariance = _psd(I @ covariance @ I.T + K @ R @ K.T)
            corrected.append((mean, covariance, mode))
        prior = sum(mean * probability for mean, _, probability, _ in models)
        self.state = sum(mean * weight for (mean, _, _), weight in zip(corrected, weights))
        self.covariance = _psd(sum(weight * (covariance + np.outer(mean - self.state, mean - self.state))
                                   for (mean, covariance, _), weight in zip(corrected, weights)))
        impact_probability = float(sum(weight for (_, _, mode), weight in zip(corrected, weights) if mode == "impact"))
        self.time, self.paddle = timestamp, paddle
        diagnostics = dict(mode="impact" if impact_probability > .5 else "flight",
                           impact_probability=impact_probability, measurement_accepted=bool(accepted),
                           innovation_nis=min(nis) if nis else None, hypotheses=len(models),
                           predicted_position_m=prior[:3].tolist(), sigma_position_m=np.sqrt(np.diag(self.covariance)[:3]).tolist(),
                           sigma_velocity_m_s=np.sqrt(np.diag(self.covariance)[3:]).tolist())
        return self.state[:3].copy(), self.state[3:].copy(), self.covariance.copy(), diagnostics
