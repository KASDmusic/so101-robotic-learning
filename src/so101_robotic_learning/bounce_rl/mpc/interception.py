"""Ballistic rendezvous reference and vectorized candidate tracking cost."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ImpactRiskConfig:
    weight: float = 2000.
    sigma_scale: float = 2.5
    paddle_radius: float = .075
    edge_margin: float = .005
    paddle_std: float = .002
    timing_std: float = .002
    acceleration_std: float = .5
    min_approach_speed: float = .05

    def __post_init__(self):
        for name, value in vars(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.paddle_radius <= self.edge_margin or self.min_approach_speed <= 0:
            raise ValueError("Require a useful paddle radius and positive approach speed")


def state_covariance(value):
    if value is None:
        raise ValueError("Impact-risk scoring requires an estimated 6x6 state covariance")
    value = np.asarray(value, dtype=float)
    if value.shape != (6, 6) or not np.isfinite(value).all() or not np.allclose(value, value.T, atol=1e-10):
        raise ValueError("State covariance must be finite and symmetric, with shape 6x6")
    eigenvalues, vectors = np.linalg.eigh(value)
    if eigenvalues.min() < -1e-10:
        raise ValueError("State covariance must be positive semidefinite")
    return (vectors * np.maximum(eigenvalues, 0)) @ vectors.T


def impact_risk_cost(paddle, normals, initial_position, initial_normal, ball_position,
                     ball_velocity, covariance, gravity, dt, ball_radius, config):
    """Soft edge-margin score using a first-order uncertain contact projection.

    Ballistic motion is used only up to the next impact. Paddle motion comes
    from each candidate rollout. Beyond the horizon the terminal paddle is held.
    These covariance margins are heuristics, not certified chance constraints.
    """
    count, horizon, _ = paddle.shape
    centers = np.concatenate((np.broadcast_to(initial_position, (count, 1, 3)), paddle), axis=1)
    faces = np.concatenate((np.broadcast_to(initial_normal, (count, 1, 3)), normals), axis=1)
    times = np.arange(horizon + 1) * dt
    ball = ball_position + times[:, None] * ball_velocity + .5 * times[:, None] ** 2 * gravity
    gaps = np.sum((ball[None] - centers) * faces, axis=2) - ball_radius
    crossings = (gaps[:, :-1] > 0) & (gaps[:, 1:] <= 0)
    within = crossings.any(axis=1)
    index = np.argmax(crossings, axis=1)
    rows = np.arange(count)
    left_center, right_center = centers[rows, index], centers[rows, index + 1]
    left_normal, right_normal = faces[rows, index], faces[rows, index + 1]
    lower, upper = index * dt, (index + 1) * dt
    for _ in range(8):
        midpoint = .5 * (lower + upper)
        fraction = (midpoint - index * dt) / dt
        center = left_center + fraction[:, None] * (right_center - left_center)
        face = left_normal + fraction[:, None] * (right_normal - left_normal)
        face /= np.linalg.norm(face, axis=1)[:, None]
        at = ball_position + midpoint[:, None] * ball_velocity + .5 * midpoint[:, None] ** 2 * gravity
        positive = np.sum((at - center) * face, axis=1) > ball_radius
        lower, upper = np.where(positive, midpoint, lower), np.where(positive, upper, midpoint)
    time = .5 * (lower + upper)
    fraction = (time - index * dt) / dt
    center = left_center + fraction[:, None] * (right_center - left_center)
    face = left_normal + fraction[:, None] * (right_normal - left_normal)
    length = np.linalg.norm(face, axis=1)
    face /= length[:, None]
    center_velocity = (right_center - left_center) / dt
    normal_velocity = (right_normal - left_normal) / dt
    normal_velocity = (normal_velocity - np.sum(normal_velocity * face, axis=1)[:, None] * face) / length[:, None]
    # If no crossing occurs during the rollout, aim at a later descending
    # crossing of the frozen terminal paddle plane, matching rendezvous planning.
    terminal_face, terminal_center = faces[:, -1], centers[:, -1]
    a = .5 * (terminal_face @ gravity)
    b = terminal_face @ ball_velocity
    c = np.sum((ball_position - terminal_center) * terminal_face, axis=1) - ball_radius
    discriminant = b * b - 4 * a * c
    safe_a = np.where(np.abs(a) > 1e-10, a, -1e-10)
    future = (-b - np.sqrt(np.maximum(0, discriminant))) / (2 * safe_a)
    future_valid = (a < -1e-8) & (discriminant > 0) & (future >= horizon * dt) & (future <= 3.)
    time = np.where(within, time, np.clip(future, horizon * dt, 3.))
    center = np.where(within[:, None], center, terminal_center)
    face = np.where(within[:, None], face, terminal_face)
    center_velocity = np.where(within[:, None], center_velocity, 0.)
    normal_velocity = np.where(within[:, None], normal_velocity, 0.)
    position = ball_position + time[:, None] * ball_velocity + .5 * time[:, None] ** 2 * gravity
    velocity = ball_velocity + time[:, None] * gravity
    relative = position - center
    # Parallel-transport the tangent plane. Spin around its normal is irrelevant
    # for the circular-face approximation.
    omega = np.cross(face, normal_velocity)
    relative_velocity = velocity - center_velocity - np.cross(omega, relative)
    normal_speed = np.sum(relative_velocity * face, axis=1)
    valid = (within | future_valid) & (normal_speed < -config.min_approach_speed)
    projection = np.eye(3)[None] - face[:, :, None] * face[:, None, :]
    error = np.einsum("nij,nj->ni", projection, relative)
    A = np.zeros((count, 3, 6))
    A[:, :, :3] = np.eye(3)
    A[:, :, 3:] = time[:, None, None] * np.eye(3)
    position_covariance = A @ covariance @ np.swapaxes(A, 1, 2)
    position_covariance += (config.acceleration_std ** 2 * time ** 4 / 4)[:, None, None] * np.eye(3)
    denominator = np.minimum(normal_speed, -config.min_approach_speed)
    timing_projection = np.eye(3)[None] - relative_velocity[:, :, None] * face[:, None, :] / denominator[:, None, None]
    L = projection @ timing_projection
    impact_covariance = L @ position_covariance @ np.swapaxes(L, 1, 2)
    tangent_velocity = np.einsum("nij,nj->ni", projection, relative_velocity)
    impact_covariance += config.paddle_std ** 2 * projection
    impact_covariance += config.timing_std ** 2 * tangent_velocity[:, :, None] * tangent_velocity[:, None, :]
    impact_covariance = .5 * (impact_covariance + np.swapaxes(impact_covariance, 1, 2))
    sigma = np.sqrt(np.maximum(0., np.linalg.eigvalsh(impact_covariance)[:, -1]))
    distance = np.linalg.norm(error, axis=1)
    usable_radius = config.paddle_radius - ball_radius - config.edge_margin
    if usable_radius <= 0:
        raise ValueError("Paddle radius must exceed ball radius plus edge margin")
    overflow = np.maximum(0., distance + config.sigma_scale * sigma - usable_radius)
    penalties = config.weight * np.where(valid, overflow ** 2, (1 + distance) ** 2)
    diagnostics = dict(risk_penalty=penalties, risk_contact_time_s=time, risk_impact_distance_m=distance,
                       risk_impact_sigma_m=sigma, risk_edge_overflow_m=overflow,
                       risk_valid_contact=valid.astype(float))
    return penalties, diagnostics


def reference(position, velocity, gravity, height, radius, target_height, target_xy):
    position, velocity, gravity = map(lambda x: np.asarray(x, dtype=float), (position, velocity, gravity))
    g = -gravity[2]
    if g <= 1e-8:
        return None
    discriminant = velocity[2] ** 2 + 2 * g * (position[2] - height - radius)
    if discriminant <= 0:
        return None
    time = (velocity[2] + np.sqrt(discriminant)) / g
    if time <= 1e-8:
        return None
    hit = position + time * velocity + .5 * time ** 2 * gravity
    incoming = velocity + time * gravity
    outgoing_z = np.sqrt(2 * g * max(target_height - hit[2], 0))
    rise_time = outgoing_z / g
    outgoing = np.r_[(np.asarray(target_xy) - hit[:2]) / max(rise_time, .04), outgoing_z]
    normal = outgoing - incoming
    normal /= max(np.linalg.norm(normal), 1e-12)
    # Ideal elastic moving-plane approximation, used only as a soft objective.
    normal_speed = .5 * np.dot(outgoing + incoming, normal)
    return dict(time=float(time), position=hit - radius * normal, normal=normal,
                normal_speed=float(normal_speed))


def cost(paddle, normals, initial_position, initial_normal, dt, rendezvous, config):
    horizon = paddle.shape[1]
    sample_time = min(rendezvous["time"], horizon * dt)
    coordinate = sample_time / dt
    left = min(max(0, int(np.ceil(coordinate)) - 1), horizon - 1)
    fraction = coordinate - left
    positions = np.concatenate((np.broadcast_to(initial_position, (len(paddle), 1, 3)), paddle), axis=1)
    orientations = np.concatenate((np.broadcast_to(initial_normal, (len(paddle), 1, 3)), normals), axis=1)
    at = (1 - fraction) * positions[:, left] + fraction * positions[:, left + 1]
    normal = (1 - fraction) * orientations[:, left] + fraction * orientations[:, left + 1]
    result = config.rendezvous_weight * np.sum((at - rendezvous["position"]) ** 2, axis=1)
    result += config.rendezvous_normal_weight * np.sum((normal - rendezvous["normal"]) ** 2, axis=1)
    # When interception is outside the horizon, approach its position without
    # demanding impact speed prematurely. Simulated contacts retain existing costs.
    if rendezvous["time"] <= horizon * dt:
        speed = (positions[:, left + 1] - positions[:, left]) / dt
        result += config.rendezvous_velocity_weight * (
            speed @ rendezvous["normal"] - rendezvous["normal_speed"]) ** 2
    return result
