"""Camera scheduling on an unchanged, discrete physics clock."""
import numpy as np


class CameraClock:
    """Capture at the first physics tick on/after each nominal frame deadline.

    The initial frame at origin is captured separately. No interpolation or
    duplicate captures are invented between physics states.
    """
    def __init__(self, hz, physics_dt, origin=0.):
        if (not np.isfinite(hz) or hz <= 0 or not np.isfinite(physics_dt)
                or physics_dt <= 0 or hz > 1 / physics_dt or not np.isfinite(origin)):
            raise ValueError("Camera rate must be positive and no faster than the physics clock")
        self.hz, self.origin, self.index = float(hz), float(origin), 1
        self.last_time = float(origin)

    def due(self, timestamp):
        if not np.isfinite(timestamp) or timestamp < self.last_time - 1e-10:
            raise ValueError("Physics timestamps must be finite and nondecreasing")
        self.last_time = float(timestamp)
        if timestamp + 1e-10 < self.origin + self.index / self.hz:
            return False
        self.index = int(np.floor((timestamp - self.origin) * self.hz + 1e-8)) + 1
        return True
