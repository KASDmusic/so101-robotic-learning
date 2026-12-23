"""Experimental shooting MPC for MuJoCo position-servo paddle environments.

The planner consumes physics state supplied by its caller, either exact or
reconstructed from camera estimates. It never consumes RGB pixels directly.
It searches joint commands without IK on independent rollout data.
"""
from dataclasses import dataclass
from time import perf_counter

import mujoco
from mujoco import rollout
import numpy as np

from ..env.bounce_events import BounceConfig
from .robust import RobustSearch, RobustSearchConfig, rollout_failures
from . import interception


def control_timing(hz):
    """Return physics dt and integer substeps for supported exact control rates."""
    if type(hz) is not int or hz not in (25, 60):
        raise ValueError("Control frequency must be 25 or 60 Hz")
    return (.002, 20) if hz == 25 else (1 / 600, 10)


def retime_horizon(steps, reference_hz, target_hz, seconds=None):
    """Keep the physical lookahead when changing the control discretization."""
    control_timing(reference_hz)
    control_timing(target_hz)
    if type(steps) is not int or steps < 2:
        raise ValueError("The reference horizon must contain at least two steps")
    requested = steps / reference_hz if seconds is None else float(seconds)
    if not np.isfinite(requested) or requested <= 0:
        raise ValueError("The requested horizon duration must be finite and positive")
    result = int(round(requested * target_hz))
    if result < 2:
        raise ValueError("The requested horizon must span at least two control intervals")
    return result, requested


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
    robust: RobustSearchConfig | dict | None = None
    rendezvous_weight: float = 0.  # Explicit ballistic interception, opt-in.
    rendezvous_normal_weight: float = 10.
    rendezvous_velocity_weight: float = 1.
    impact_risk: interception.ImpactRiskConfig | dict | None = None

    def __post_init__(self):
        if isinstance(self.impact_risk, dict):
            object.__setattr__(self, "impact_risk", interception.ImpactRiskConfig(**self.impact_risk))
        if self.impact_risk is not None and not isinstance(self.impact_risk, interception.ImpactRiskConfig):
            raise TypeError("impact_risk must be ImpactRiskConfig, a mapping or None")
        if self.uses_covariance and self.robust is not None:
            raise ValueError("Use either covariance impact risk or robust scenario search")
        for key in ("rendezvous_weight", "rendezvous_normal_weight", "rendezvous_velocity_weight"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if isinstance(self.robust, dict):
            object.__setattr__(self, "robust", RobustSearchConfig(**self.robust))
        if self.robust is not None and not isinstance(self.robust, RobustSearchConfig):
            raise TypeError("robust must be RobustSearchConfig, a mapping or None")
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

    @property
    def uses_covariance(self):
        return self.impact_risk is not None and self.impact_risk.weight > 0

    @property
    def rollouts_per_iteration(self):
        extra = 0 if self.robust is None else (
            self.population if self.robust.shortlist is None else min(self.population, self.robust.shortlist)
        ) * (self.robust.scenarios - 1)
        return self.population + extra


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
        self._interpolation = {}
        self._rollout_buffers = {}
        self.robust_search = RobustSearch(model, self.ball_qpos, self.ball_dof, frame_skip, self.config.seed)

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
        """Score all candidates together, retaining exact MuJoCo kinematics."""
        cfg = self.config
        trajectory = states[:, self.frame_skip - 1::self.frame_skip]
        ball = trajectory[:, :, 1 + self.ball_qpos:4 + self.ball_qpos]
        velocity = trajectory[:, :, 1 + self.model.nq + self.ball_dof:4 + self.model.nq + self.ball_dof]
        paddle = np.empty_like(ball)
        normal = np.empty_like(ball)
        # Only the small MuJoCo forward-kinematics calls remain sequential.
        for sample in range(len(trajectory)):
            for step, state in enumerate(trajectory[sample]):
                self.scratch.qpos[:] = state[1:1 + self.model.nq]
                mujoco.mj_kinematics(self.model, self.scratch)
                paddle[sample, step] = self.scratch.site_xpos[self.site]
                normal[sample, step] = self.scratch.site_xmat[self.site].reshape(3, 3)[:, 2]
        gap = ball[:, :, 2] - paddle[:, :, 2] - self.radius
        proximity = np.exp(-np.maximum(gap, 0) / .20)
        xy_error = np.sum((paddle[:, :, :2] - ball[:, :, :2]) ** 2, axis=2)
        costs = np.mean(cfg.interception_weight * proximity * xy_error
                        + cfg.upright_weight * (1 - normal[:, :, 2])
                        + 5 * (paddle[:, :, 2] - cfg.paddle_height) ** 2, axis=1)
        costs += cfg.lateral_velocity_weight * np.mean(np.sum(velocity[:, :, :2] ** 2, axis=2), axis=1)
        costs += 8 * np.mean(np.sum((ball[:, :, :2] - cfg.target_xy) ** 2, axis=2), axis=1)
        costs += 15 * np.mean(ball[:, :, 2] < paddle[:, :, 2] - self.radius, axis=1)
        costs += 60 * np.mean(ball[:, :, 2] < self.bounce_config.fall_height, axis=1)
        costs += 60 * np.mean(paddle[:, :, 2] < .1, axis=1)
        upward = velocity[:, :, 2] > .1
        count = np.maximum(1, np.sum(upward, axis=1))
        g = max(1e-6, -float(self.model.opt.gravity[2]))
        apex = ball[:, :, 2] + velocity[:, :, 2] ** 2 / (2 * g)
        peak_xy = ball[:, :, :2] + velocity[:, :, :2] * (velocity[:, :, 2] / g)[:, :, None]
        costs += 8 * np.sum(np.where(upward, (apex - cfg.target_height) ** 2, 0), axis=1) / count
        costs += cfg.return_weight * np.sum(
            np.where(upward, np.sum((peak_xy - cfg.target_xy) ** 2, axis=2), 0), axis=1) / count
        costs -= 3 * np.mean(upward, axis=1)
        costs += .02 * np.mean(np.diff(controls, axis=1) ** 2, axis=(1, 2))
        if cfg.uses_covariance:
            penalty, self._risk_diagnostics = interception.impact_risk_cost(
                paddle, normal, self.initial_paddle, self.initial_normal,
                self.initial_ball_position, self.initial_ball_velocity, self.posterior_covariance,
                self.model.opt.gravity, self.dt, self.radius, cfg.impact_risk)
            costs += penalty
        if cfg.rendezvous_weight and getattr(self, "rendezvous", None) is not None:
            costs += interception.cost(paddle, normal, self.initial_paddle, self.initial_normal,
                                       self.dt, self.rendezvous, cfg)
        return np.nan_to_num(costs, nan=1e12, posinf=1e12, neginf=1e12)

    def _commands(self, samples, knots):
        """Match np.interp without a Python call per candidate and actuator."""
        key = (self.config.horizon, tuple(knots))
        if key not in self._interpolation:
            steps = np.arange(self.config.horizon)
            left = np.searchsorted(knots, steps, side="right") - 1
            right = np.minimum(left + 1, len(knots) - 1)
            span = np.maximum(1, knots[right] - knots[left])
            self._interpolation[key] = left, right, span, steps - knots[left]
        left, right, span, offset = self._interpolation[key]
        start = samples[:, left]
        return start + ((samples[:, right] - start) / span[None, :, None]) * offset[None, :, None]

    def _rollout(self, data, initial, commands, warmstarts=None):
        """Reuse output and expanded-control storage across planning calls."""
        key = (len(commands), commands.shape[1], self.frame_skip)
        if key not in self._rollout_buffers:
            n, horizon, skip = key
            self._rollout_buffers[key] = (
                np.empty((n, horizon * skip, self.model.nu)),
                np.empty((n, horizon * skip, np.asarray(initial).shape[-1])),
                np.empty((n, horizon * skip, self.model.nsensordata)),
            )
        expanded, states, sensors = self._rollout_buffers[key]
        expanded.reshape(len(commands), commands.shape[1], self.frame_skip, self.model.nu)[:] = commands[:, :, None, :]
        return self.engine.rollout(self.model, self.worker_data, np.atleast_2d(initial), expanded,
                                   initial_warmstart=data.qacc_warmstart[None] if warmstarts is None else warmstarts,
                                   state=states, sensordata=sensors)[0]

    def plan(self, data, initial_guess=None, uncertainty=None, covariance=None):
        """Return the full motor-target sequence, without changing live data."""
        if self.closed:
            raise RuntimeError("MPC is closed.")
        cfg = self.config
        start = perf_counter()
        self._risk_diagnostics = {}
        self.posterior_covariance = interception.state_covariance(covariance) if cfg.uses_covariance else None
        if cfg.rendezvous_weight or cfg.uses_covariance:
            self.initial_paddle = data.site_xpos[self.site].copy()
            self.initial_normal = data.site_xmat[self.site].reshape(3, 3)[:, 2].copy()
        if cfg.uses_covariance:
            self.initial_ball_position = data.qpos[self.ball_qpos:self.ball_qpos + 3].copy()
            self.initial_ball_velocity = data.qvel[self.ball_dof:self.ball_dof + 3].copy()
        self.rendezvous = None
        if cfg.rendezvous_weight:
            # data is already forecast to the asynchronous handoff by the worker.
            self.rendezvous = interception.reference(
                data.qpos[self.ball_qpos:self.ball_qpos + 3],
                data.qvel[self.ball_dof:self.ball_dof + 3], self.model.opt.gravity,
                cfg.paddle_height, self.radius, cfg.target_height, cfg.target_xy)
        if cfg.robust is not None and uncertainty is None:
            uncertainty = self.robust_search.prepare(data, cfg.robust)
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
        nominal_candidates_run = 0
        scenario_candidates_run = 0
        selected_diagnostics = {}
        for _ in range(cfg.iterations):
            samples = self.rng.normal(mean, std, (cfg.population, cfg.knots, self.model.nu))
            commands = self._commands(samples, knots)
            commands = self._bounded(commands, data.ctrl)
            commands[0] = self._bounded(best[None].copy(), data.ctrl)[0]
            # Rollouts use separate MjData, never data. No camera rendering here.
            states = self._rollout(data, initial, commands)
            costs = self._cost(states, commands)
            diverged, failures = rollout_failures(states, self.ball_qpos, self.bounce_config.fall_height)
            costs[diverged] = 1e12
            if cfg.robust is None:
                elites = np.argsort(costs)[:cfg.elites]
                winner, winning_cost = elites[0], float(costs[elites[0]])
                diagnostics = {}
            else:
                ranked, scores, diagnostics, extra = self.robust_search.score(
                    self, data, commands, costs, failures, uncertainty)
                scenario_candidates_run += extra
                elite_count = cfg.elites if cfg.robust.shortlist is None else min(cfg.elites, max(2, len(ranked) // 2))
                elites = ranked[:elite_count]
                winner, winning_cost = ranked[0], float(scores[0])
            if winning_cost < best_cost:
                best_cost = winning_cost
                best = commands[winner].copy()
                selected_diagnostics = diagnostics
                if cfg.uses_covariance:
                    selected_diagnostics = {key: float(values[winner]) for key, values in self._risk_diagnostics.items()}
            mean = np.mean(commands[elites][:, knots], axis=0)
            std = np.maximum(np.std(commands[elites][:, knots], axis=0), cfg.min_std)
            nominal_candidates_run += cfg.population
        candidates_run = nominal_candidates_run + scenario_candidates_run
        self.mean = best.copy()
        elapsed = perf_counter() - start
        return best, {
            "planning_seconds": elapsed, "over_budget": elapsed > self.dt,
            "predicted_cost": best_cost, "candidates": candidates_run,
            "horizon_seconds": cfg.horizon * self.dt,
            "nominal_candidates": nominal_candidates_run, "scenario_candidates": scenario_candidates_run,
            "cost_mode": "covariance_impact" if cfg.uses_covariance else ("nominal" if cfg.robust is None else "scenario_robust"),
            "covariance_used": cfg.uses_covariance,
            "rendezvous_time_s": None if self.rendezvous is None else self.rendezvous["time"],
            "uncertainty_preparation_seconds": 0. if uncertainty is None else uncertainty["seconds"],
            **selected_diagnostics,
        }

    def action(self, data, covariance=None):
        """Synchronous compatibility: execute one command, then replan."""
        controls, info = self.plan(data, covariance=covariance)
        self.mean = np.concatenate([controls[1:], controls[-1:]])
        action = (2 * (controls[0] - self.low) / (self.high - self.low) - 1).astype(np.float32)
        return np.clip(action, -1, 1), info

    def close(self):
        if not self.closed:
            self.engine.close()
            self.closed = True
