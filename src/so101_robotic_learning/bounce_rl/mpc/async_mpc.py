"""Time-stamped MPC buffers, planned in a separate process while physics runs."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
import multiprocessing as mp
from time import perf_counter

import mujoco
import numpy as np

from .mpc import MPCConfig, ShootingMPC


@dataclass(frozen=True)
class CommandPlan:
    start_time: float
    interval: float
    controls: np.ndarray

    def __post_init__(self):
        controls = np.array(self.controls, dtype=float, copy=True)
        if (not np.isfinite(self.start_time) or not np.isfinite(self.interval) or self.interval <= 0
                or controls.ndim != 2 or not len(controls) or not np.isfinite(controls).all()):
            raise ValueError("A plan requires finite times, a positive interval and finite command rows.")
        controls.flags.writeable = False
        object.__setattr__(self, "controls", controls)

    def index(self, time):
        if not np.isfinite(time) or time < self.start_time - 1e-8:
            raise ValueError("Cannot execute a plan before its start time.")
        # Tolerance only compensates for accumulated simulation roundoff.
        return max(0, int(np.floor((time - self.start_time) / self.interval + 1e-7)))

    def at(self, time):
        index = self.index(time)
        return self.controls[min(index, len(self.controls) - 1)].copy(), index >= len(self.controls)

    def tail(self, time, length):
        index = self.index(time)
        indices = np.minimum(np.arange(index, index + length), len(self.controls) - 1)
        return self.controls[indices].copy()


_worker_planner = None
_worker_data = None
_worker_initial_config = None
_worker_replan_config = None


def _initialize_worker(model, frame_skip, config, bounce_config, replan_config):
    global _worker_planner, _worker_data, _worker_initial_config, _worker_replan_config
    _worker_planner = ShootingMPC(model, frame_skip, config, bounce_config)
    _worker_data = mujoco.MjData(model)
    _worker_initial_config, _worker_replan_config = config, replan_config


def _plan_in_worker(state, prefix, guess, covariance=None):
    """Predict the handoff under the active plan, then optimize from there."""
    planner, data = _worker_planner, _worker_data
    started = perf_counter()
    mujoco.mj_setState(planner.model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(planner.model, data)
    if guess is None:
        planner.reset()
    planner.config = _worker_initial_config if guess is None else _worker_replan_config
    covariance_predictor = None
    covariance_started = perf_counter()
    if planner.config.uses_covariance:
        from .interception import state_covariance
        from ..perception.hybrid import HybridBallFilter, HybridConfig, PaddleKinematics
        covariance = state_covariance(covariance)
        if len(prefix):
            if not hasattr(planner, "risk_kinematics"):
                joint = planner.model.body_jntadr[planner.model.geom_bodyid[planner.ball]]
                planner.risk_kinematics = PaddleKinematics(planner.model, joint, planner.bounce_config.paddle_site)
            covariance_predictor = HybridBallFilter(planner.model.opt.gravity, planner.radius,
                HybridConfig(acceleration_std=planner.config.impact_risk.acceleration_std))
            covariance_predictor.state = np.r_[data.qpos[planner.ball_qpos:planner.ball_qpos + 3],
                                               data.qvel[planner.ball_dof:planner.ball_dof + 3]].copy()
            covariance_predictor.covariance = covariance.copy()
            covariance_predictor.time = float(data.time)
            covariance_predictor.paddle = planner.risk_kinematics.update(data)
    covariance_seconds = perf_counter() - covariance_started if planner.config.uses_covariance else 0.
    uncertainty = (None if planner.config.robust is None else
                   planner.robust_search.prepare(data, planner.config.robust, prefix))
    for ctrl in prefix:
        data.ctrl[:] = ctrl
        for _ in range(planner.frame_skip):
            mujoco.mj_step(planner.model, data)
            # Match BounceEnv's synchronization after every physics substep.
            mujoco.mj_forward(planner.model, data)
        if covariance_predictor is not None:
            covariance_started = perf_counter()
            covariance_predictor.update(None, float(data.time), paddle=planner.risk_kinematics.update(data))
            nominal = np.r_[data.qpos[planner.ball_qpos:planner.ball_qpos + 3], data.qvel[planner.ball_dof:planner.ball_dof + 3]]
            bias = covariance_predictor.state - nominal
            # Recenter the second moment conservatively around the MuJoCo
            # handoff mean, retaining model/prediction disagreement.
            covariance = covariance_predictor.covariance + np.outer(bias, bias)
            covariance_predictor.state = nominal.copy()
            covariance_predictor.covariance = covariance
            covariance_seconds += perf_counter() - covariance_started
    controls, info = planner.plan(data, initial_guess=guess, uncertainty=uncertainty, covariance=covariance)
    info["covariance_forecast_seconds"] = covariance_seconds
    info["job_seconds"] = perf_counter() - started
    return CommandPlan(float(data.time), planner.dt, controls), info


def _close_worker():
    if _worker_planner is not None:
        _worker_planner.close()


class AsyncMPC:
    """Main-process executor plus one independent planner process.

    reset() computes the first buffer synchronously before simulation time moves.
    Subsequent action() calls never wait for planning. Call them once per decision,
    and pace the simulation in wall time when testing real-time behavior.
    """

    def __init__(self, model, frame_skip=20, config=None, bounce_config=None, planning_lead=None,
                 replan_iterations=1, replan_population=None):
        if type(frame_skip) is not int or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer.")
        if planning_lead is not None and (not np.isfinite(planning_lead) or planning_lead <= 0):
            raise ValueError("planning_lead must be finite and positive, or None.")
        self.model = model
        self.config = config or MPCConfig()
        if type(replan_iterations) is not int or replan_iterations < 1:
            raise ValueError("replan_iterations must be a positive integer.")
        population = min(self.config.population, max(32, self.config.elites + 1)) if replan_population is None else replan_population
        self.replan_config = replace(self.config, population=population, iterations=replan_iterations,
                                     noise_std=min(.2, self.config.noise_std))
        self.frame_skip = frame_skip
        self.dt = frame_skip * model.opt.timestep
        self.low = model.actuator_ctrlrange[:, 0].copy()
        self.high = model.actuator_ctrlrange[:, 1].copy()
        self.planning_lead = planning_lead
        self.lead_steps = 1 if planning_lead is None else max(1, int(np.ceil(planning_lead / self.dt)))
        self.executor = ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"),
            initializer=_initialize_worker, initargs=(model, frame_skip, self.config, bounce_config, self.replan_config),
        )
        self.plan = None
        self.scheduled = None
        self.pending = None
        self.closed = False
        self.plan_records = []
        self.accepted_plans = 0
        self.late_plans = 0
        self.last_planning_seconds = 0.
        self.last_cost = 0.
        self.last_time = None

    def _snapshot(self, data):
        state = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return state

    def reset(self, data, covariance=None):
        if self.closed:
            raise RuntimeError("MPC is closed.")
        # Discard any computation from the previous episode before bootstrapping.
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        self.scheduled = None
        self.plan_records.clear()
        self.accepted_plans = self.late_plans = 0
        self.plan, info = self.executor.submit(_plan_in_worker, self._snapshot(data), [], None, covariance).result()
        self._record(info, self.plan, "bootstrap", float(data.time))
        self.accepted_plans = 1
        self.last_time = float(data.time)
        self._submit(data, covariance)

    def _record(self, info, plan, status, now):
        self.last_planning_seconds = info["planning_seconds"]
        self.last_cost = info["predicted_cost"]
        self.plan_records.append({
            **info, "valid_from_s": plan.start_time, "received_at_s": now, "status": status,
        })
        if self.planning_lead is None or status == "late":
            # Include forecasting time, with margin; round to decision boundaries.
            duration = info["job_seconds"]
            if status == "bootstrap":
                ratio = (self.replan_config.rollouts_per_iteration * self.replan_config.iterations
                         / (self.config.rollouts_per_iteration * self.config.iterations))
                duration = info["planning_seconds"] * ratio + .01
            self.lead_steps = max(1, int(np.ceil(1.3 * duration / self.dt)))

    def _submit(self, data, covariance=None):
        now = float(data.time)
        if self.pending is not None or self.scheduled is not None:
            return
        prefix = self.plan.tail(now, self.lead_steps)
        previous = data.ctrl.copy()
        max_change = self.config.max_target_rate * self.dt
        for index in range(len(prefix)):
            prefix[index] = np.clip(prefix[index], previous - max_change, previous + max_change)
            prefix[index] = np.clip(prefix[index], self.low, self.high)
            previous = prefix[index]
        handoff = now + self.lead_steps * self.dt
        guess = self.plan.tail(handoff, self.config.horizon)
        self.pending = self.executor.submit(_plan_in_worker, self._snapshot(data), prefix, guess, covariance)

    def action(self, data, covariance=None):
        if self.closed:
            raise RuntimeError("MPC is closed.")
        if self.plan is None:
            raise RuntimeError("Call reset(data) to prepare the first command buffer.")
        started = perf_counter()
        now = float(data.time)
        if now < self.last_time - 1e-8:
            raise ValueError("Simulation time went backwards. Call reset(data) after an episode reset.")
        self.last_time = now
        if self.pending is not None and self.pending.done():
            plan, info = self.pending.result()  # Propagate planner errors, do not hide them.
            self.pending = None
            if now > plan.start_time + 1e-7:
                # Those early optimized commands were never executed. Their
                # predicted state is no longer valid: do not replay stale actions.
                self.late_plans += 1
                self._record(info, plan, "late", now)
            else:
                self.scheduled = plan
                self._record(info, plan, "scheduled", now)
        if self.scheduled is not None and now >= self.scheduled.start_time - 1e-7:
            self.plan, self.scheduled = self.scheduled, None
            self.accepted_plans += 1
        ctrl, exhausted = self.plan.at(now)
        # A late handoff or a model discrepancy must not cause a target jump.
        max_change = self.config.max_target_rate * self.dt
        ctrl = np.clip(ctrl, data.ctrl - max_change, data.ctrl + max_change)
        ctrl = np.clip(ctrl, self.low, self.high)
        action = (2 * (ctrl - self.low) / (self.high - self.low) - 1).astype(np.float32)
        self._submit(data, covariance)
        return np.clip(action, -1, 1), {
            "planning_seconds": self.last_planning_seconds,
            "over_budget": self.last_planning_seconds > self.dt,
            "predicted_cost": self.last_cost, "horizon_seconds": self.config.horizon * self.dt,
            "action_seconds": perf_counter() - started,
            "buffer_exhausted": exhausted,
            "buffer_remaining_steps": max(0, len(self.plan.controls) - self.plan.index(now)),
            "plan_age_seconds": now - self.plan.start_time,
            "accepted_plans": self.accepted_plans, "late_plans": self.late_plans,
            "planning_lead_seconds": self.lead_steps * self.dt,
        }

    def close(self):
        if not self.closed:
            try:
                # Queued after the final planning request, never races rollout().
                self.executor.submit(_close_worker).result()
            except BrokenProcessPool:
                # The original failure is propagated by action()/reset().
                pass
            finally:
                self.executor.shutdown(wait=True, cancel_futures=True)
                self.closed = True
