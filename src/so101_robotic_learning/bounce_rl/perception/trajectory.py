"""Causal piecewise-ballistic least squares from timestamped measurements only."""
from collections import deque

import numpy as np


class BallisticHistory:
    def __init__(self, gravity, window=6, reset_threshold=.008):
        self.gravity = np.asarray(gravity, dtype=float)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all():
            raise ValueError("gravity must be a finite vector")
        if type(window) is not int or window < 2:
            raise ValueError("history window must be an integer >= 2")
        if not np.isfinite(reset_threshold) or reset_threshold <= 0:
            raise ValueError("reset threshold must be finite and positive")
        self.samples = deque(maxlen=window)
        self.reset_threshold = reset_threshold
        self.state = None
        self.time = None
        self.resets = 0

    def predict(self, timestamp):
        dt = timestamp - self.time
        return (self.state[:3] + dt * self.state[3:] + .5 * dt ** 2 * self.gravity,
                self.state[3:] + dt * self.gravity)

    def update(self, position, timestamp):
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(timestamp):
            raise ValueError("measurement must be finite")
        if self.time is not None and timestamp <= self.time:
            raise ValueError("measurement timestamps must increase")
        reset = False
        if len(self.samples) >= 2:
            predicted, _ = self.predict(timestamp)
            # A contact, occlusion gap or outlier can invalidate the flight fit.
            # Never consume simulator contact labels or pre-contact samples.
            reset = np.linalg.norm(position - predicted) > self.reset_threshold
            if reset:
                self.samples.clear()
                self.resets += 1
        self.samples.append((timestamp, position.copy()))
        if len(self.samples) == 1:
            fitted, velocity = position.copy(), np.zeros(3)
        else:
            times = np.array([s[0] - timestamp for s in self.samples])
            values = np.array([s[1] for s in self.samples]) - .5 * times[:, None] ** 2 * self.gravity
            coefficients = np.linalg.lstsq(np.c_[np.ones(len(times)), times], values, rcond=None)[0]
            fitted, velocity = coefficients
        self.state = np.r_[fitted, velocity]
        self.time = timestamp
        return fitted.copy(), velocity.copy(), dict(history_samples=len(self.samples),
                                                    trajectory_reset=bool(reset), resets=self.resets)
