"""Experimental shooting MPC for MuJoCo position-servo paddle environments.

The planner uses privileged simulation state, never camera observations. It
searches joint commands directly, without IK, on independent rollout data.
"""
from dataclasses import dataclass
from time import perf_counter

import mujoco
from mujoco import rollout
import numpy as np

from ..env.bounce_events import BounceConfig


@dataclass(frozen=True)
class MPCConfig:
    horizon: int = 15
    population: int = 64
    iterations: int = 3
    elites: int = 8
    knots: int = 4
    threads: int = 4
    seed: int = 42
    noise_std: float = .3
    min_std: float = .06
    max_target_rate: float = 6.  # radians/s for position-servo targets
    target_height: float = .8  # desired ball apex in world meters
    paddle_height: float = .30
    target_xy: tuple = (.38, 0.)
    nominal_targets: tuple | None = None  # optional joint-space initial guess
    upright_weight: float = 20.
    lateral_velocity_weight: float = 8.
    return_weight: float = 15.
    interception_weight: float = 750.

    def __post_init__(self):
        for key in ("horizon", "population", "iterations", "elites", "knots", "threads"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if not 2 <= self.elites < self.population or not 2 <= self.knots <= self.horizon:
            raise ValueError("Require 2 <= elites < population and 2 <= knots <= horizon.")
        for key in ("noise_std", "min_std", "max_target_rate", "target_height", "paddle_height",
                    "upright_weight", "lateral_velocity_weight", "interception_weight", "return_weight"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive.")
        if self.target_height <= self.paddle_height:
            raise ValueError("target_height must exceed paddle_height.")
        xy = np.asarray(self.target_xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("target_xy must be a finite XY pair.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if self.nominal_targets is not None:
            values = np.asarray(self.nominal_targets, dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("nominal_targets must be a finite vector.")


class ShootingMPC:
    def __init__(self, model, frame_skip=20, config=None, bounce_config=None):
        self.model = model
        self.config = config or MPCConfig()
        self.bounce_config = bounce_config or BounceConfig()
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer.")
        self.frame_skip = frame_skip
        self.dt = frame_skip * model.opt.timestep
        self.site = self._id(mujoco.mjtObj.mjOBJ_SITE, self.bounce_config.paddle_site)
        self.ball = self._id(mujoco.mjtObj.mjOBJ_GEOM, self.bounce_config.ball_geom)
        body = int(model.geom_bodyid[self.ball])
        joint = int(model.body_jntadr[body])
        if (model.body_jntnum[body] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
                or not np.allclose(model.geom_pos[self.ball], 0)):
            raise ValueError("MPC requires a centered ball geom on a free-joint body.")
        self.ball_qpos = int(model.jnt_qposadr[joint])
        self.ball_dof = int(model.jnt_dofadr[joint])
        self.radius = float(model.geom_size[self.ball, 0])
        self.low = model.actuator_ctrlrange[:, 0].copy()
        self.high = model.actuator_ctrlrange[:, 1].copy()
        if not model.nu or not np.all(model.actuator_ctrllimited) or np.any(self.low >= self.high):
            raise ValueError("MPC requires bounded position actuators.")
        if (self.config.nominal_targets is not None
                and np.asarray(self.config.nominal_targets).shape != (model.nu,)):
            raise ValueError("nominal_targets must have one value per actuator.")
        ancestors = set()
        paddle_body = int(model.site_bodyid[self.site])
        while paddle_body:
            ancestors.add(paddle_body)
            paddle_body = int(model.body_parentid[paddle_body])
        active = []
        for i in range(model.nu):
            j = int(model.actuator_trnid[i, 0])
            if (model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT
                    or j < 0 or model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                    or model.actuator_gainprm[i, 0] <= 0
                    or model.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE
                    or not np.allclose(model.actuator_gear[i], [1, 0, 0, 0, 0, 0])
                    or not np.isclose(model.actuator_biasprm[i, 1], -model.actuator_gainprm[i, 0])):
                raise ValueError("MPC requires scalar unit-gear position servos.")
            if int(model.jnt_bodyid[j]) in ancestors:
                active.append(i)
        if not active:
            raise ValueError("No actuators influence the paddle.")
        self.active = np.asarray(active)
        self.scratch = mujoco.MjData(model)
        self.worker_data = [mujoco.MjData(model) for _ in range(self.config.threads)]
        self.engine = rollout.Rollout(nthread=self.config.threads)
        self.rng = np.random.default_rng(self.config.seed)
        self.mean = None
        self.closed = False

    def _id(self, kind, name):
        index = mujoco.mj_name2id(self.model, kind, name)
        if index < 0:
            raise ValueError(f"MPC requires {name!r} in the model.")
        return index

    def reset(self):
        self.mean = None

    def _bounded(self, targets, initial):
        targets = np.clip(targets, self.low, self.high)
        delta = self.config.max_target_rate * self.dt
        previous = initial
        for step in range(self.config.horizon):
            targets[:, step] = np.clip(targets[:, step], previous - delta, previous + delta)
            previous = targets[:, step]
        # Commands not influencing the paddle (e.g. the gripper) are held.
        inactive = np.ones(self.model.nu, dtype=bool)
        inactive[self.active] = False
        targets[:, :, inactive] = initial[inactive]
        return targets

    def _cost(self, states, controls):
        cfg = self.config
        n = len(states)
        costs = np.zeros(n)
        g = max(1e-6, -float(self.model.opt.gravity[2]))
        for sample in range(n):
            trajectory = states[sample, self.frame_skip - 1::self.frame_skip]
            ball = trajectory[:, 1 + self.ball_qpos:4 + self.ball_qpos]
            velocity = trajectory[:, 1 + self.model.nq + self.ball_dof:4 + self.model.nq + self.ball_dof]
            paddle = np.empty_like(ball)
            normal = np.empty_like(ball)
            for step, state in enumerate(trajectory):
                self.scratch.qpos[:] = state[1:1 + self.model.nq]
                mujoco.mj_kinematics(self.model, self.scratch)
                paddle[step] = self.scratch.site_xpos[self.site]
                normal[step] = self.scratch.site_xmat[self.site].reshape(3, 3)[:, 2]
            gap = ball[:, 2] - paddle[:, 2] - self.radius
            proximity = np.exp(-np.maximum(gap, 0) / .20)
            xy_error = np.sum((paddle[:, :2] - ball[:, :2]) ** 2, axis=1)
            # Dense interception/face-up shaping makes initially missed impacts
            # searchable. The predicted post-impact trajectory supplies the task cost.
            costs[sample] += np.mean(cfg.interception_weight * proximity * xy_error + cfg.upright_weight * (1 - normal[:, 2])
                                     + 5 * (paddle[:, 2] - cfg.paddle_height) ** 2)
            costs[sample] += cfg.lateral_velocity_weight * np.mean(np.sum(velocity[:, :2] ** 2, axis=1))
            costs[sample] += 8 * np.mean(np.sum((ball[:, :2] - cfg.target_xy) ** 2, axis=1))
            below = ball[:, 2] < paddle[:, 2] - self.radius
            costs[sample] += 15 * np.mean(below) + 60 * np.mean(ball[:, 2] < self.bounce_config.fall_height)
            costs[sample] += 60 * np.mean(paddle[:, 2] < .1)
            upward = velocity[:, 2] > .1
            if np.any(upward):
                apex = ball[upward, 2] + velocity[upward, 2] ** 2 / (2 * g)
                peak_xy = ball[upward, :2] + velocity[upward, :2] * (velocity[upward, 2] / g)[:, None]
                costs[sample] += 8 * np.mean((apex - cfg.target_height) ** 2)
                costs[sample] += cfg.return_weight * np.mean(np.sum((peak_xy - cfg.target_xy) ** 2, axis=1))
                costs[sample] -= 3 * np.mean(upward)
            costs[sample] += .02 * np.mean(np.diff(controls[sample], axis=0) ** 2)
        return np.nan_to_num(costs, nan=1e12, posinf=1e12, neginf=1e12)

    def plan(self, data, initial_guess=None):
        """Return the full motor-target sequence, without changing live data."""
        if self.closed:
            raise RuntimeError("MPC is closed.")
        cfg = self.config
        start = perf_counter()
        initial = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, data, initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        if initial_guess is not None:
            guess = np.asarray(initial_guess, dtype=float)
            if guess.shape != (cfg.horizon, self.model.nu) or not np.isfinite(guess).all():
                raise ValueError("initial_guess must be a finite horizon x actuator array.")
            self.mean = self._bounded(guess[None].copy(), data.ctrl)[0]
        if self.mean is None:
            nominal = data.ctrl if cfg.nominal_targets is None else cfg.nominal_targets
            self.mean = self._bounded(np.tile(nominal, (1, cfg.horizon, 1)), data.ctrl)[0]
        knots = np.linspace(0, cfg.horizon - 1, cfg.knots).astype(int)
        mean = self.mean[knots].copy()
        std = np.full_like(mean, cfg.noise_std)
        best_cost = np.inf
        best = self.mean.copy()
        candidates_run = 0
        for _ in range(cfg.iterations):
            samples = self.rng.normal(mean, std, (cfg.population, cfg.knots, self.model.nu))
            commands = np.empty((cfg.population, cfg.horizon, self.model.nu))
            for actuator in range(self.model.nu):
                for sample in range(cfg.population):
                    commands[sample, :, actuator] = np.interp(np.arange(cfg.horizon), knots, samples[sample, :, actuator])
            commands = self._bounded(commands, data.ctrl)
            commands[0] = self._bounded(best[None].copy(), data.ctrl)[0]
            expanded = np.repeat(commands, self.frame_skip, axis=1)
            # Rollouts use separate MjData, never data. No camera rendering here.
            states, _ = self.engine.rollout(self.model, self.worker_data, initial[None], expanded,
                                           initial_warmstart=data.qacc_warmstart[None])
            costs = self._cost(states, commands)
            diverged = ~np.isfinite(states).all(axis=(1, 2)) | np.any(np.diff(states[:, :, 0], axis=1) <= 0, axis=1)
            costs[diverged] = 1e12
            elites = np.argsort(costs)[:cfg.elites]
            if costs[elites[0]] < best_cost:
                best_cost = float(costs[elites[0]])
                best = commands[elites[0]].copy()
            mean = np.mean(commands[elites][:, knots], axis=0)
            std = np.maximum(np.std(commands[elites][:, knots], axis=0), cfg.min_std)
            candidates_run += cfg.population
        self.mean = best.copy()
        elapsed = perf_counter() - start
        return best, {
            "planning_seconds": elapsed, "over_budget": elapsed > self.dt,
            "predicted_cost": best_cost, "candidates": candidates_run,
            "horizon_seconds": cfg.horizon * self.dt,
        }

    def action(self, data):
        """Synchronous compatibility: execute one command, then replan."""
        controls, info = self.plan(data)
        self.mean = np.concatenate([controls[1:], controls[-1:]])
        action = (2 * (controls[0] - self.low) / (self.high - self.low) - 1).astype(np.float32)
        return np.clip(action, -1, 1), info

    def close(self):
        if not self.closed:
            self.engine.close()
            self.closed = True
