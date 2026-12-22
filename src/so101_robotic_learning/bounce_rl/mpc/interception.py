"""Ballistic rendezvous reference and vectorized candidate tracking cost."""
import numpy as np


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
