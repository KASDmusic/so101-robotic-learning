"""Scenario-aware sequence optimization, without runtime ground truth."""
from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np


@dataclass(frozen=True)
class RobustSearchConfig:
    shortlist: int | None = None  # None scores every sequence in every generation.
    scenarios: int = 5  # Nominal plus antithetic perturbation pairs.
    position_std: tuple = (.002, .002, .002)
    velocity_std: tuple = (.03, .03, .3)
    risk_std_weight: float = .5
    failure_weight: float = 200.

    def __post_init__(self):
        if self.shortlist is not None and (type(self.shortlist) is not int or self.shortlist < 3):
            raise ValueError("robust shortlist must be None or an integer >= 3")
        if type(self.scenarios) is not int or self.scenarios < 3 or self.scenarios % 2 != 1:
            raise ValueError("robust scenarios must be an odd integer >= 3")
        for name in ("position_std", "velocity_std"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"{name} must contain three finite nonnegative scales")
        for name in ("risk_std_weight", "failure_weight"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


def diverse_shortlist(commands, costs, size, active, ranges):
    """Keep the incumbent, nominal quality and diverse reasonably ranked commands."""
    size = min(size, len(commands))
    ranking = np.argsort(costs, kind="stable")
    chosen = [0]  # Candidate zero is the incumbent/warm-start buffer.
    quality_count = max(2, (size + 1) // 2)
    for candidate in ranking:
        if int(candidate) not in chosen:
            chosen.append(int(candidate))
        if len(chosen) >= quality_count:
            break
    pool = list(dict.fromkeys([*map(int, ranking[:max(size, len(commands) // 2)]), *chosen]))
    scaled = (commands[:, :, active] / ranges[active]).reshape(len(commands), -1)
    while len(chosen) < size:
        candidates = [i for i in pool if i not in chosen]
        distances = np.mean((scaled[candidates, None] - scaled[None, chosen]) ** 2, axis=2)
        candidate = candidates[int(np.argmax(np.min(distances, axis=1)))]
        chosen.append(candidate)
    return np.asarray(chosen, dtype=int)


def aggregate_costs(costs, failures, config):
    """Finite scenario heuristic, not a certified probability or worst-case bound."""
    return (np.mean(costs, axis=1) + config.risk_std_weight * np.std(costs, axis=1)
            + config.failure_weight * np.mean(failures, axis=1))


def rollout_failures(states, ball_qpos, fall_height):
    diverged = (~np.isfinite(states).all(axis=(1, 2))
                | np.any(np.diff(states[:, :, 0], axis=1) <= 0, axis=1))
    fallen = np.any(states[:, :, 1 + ball_qpos + 2] < fall_height, axis=1)
    return diverged, diverged | fallen


class RobustSearch:
    def __init__(self, model, ball_qpos, ball_dof, frame_skip, seed):
        self.model, self.ball_qpos, self.ball_dof = model, ball_qpos, ball_dof
        self.frame_skip = frame_skip
        # Never consume or reseed the nominal candidate generator.
        self.rng = np.random.default_rng(seed + 1_000_003)
        self.scratch = mujoco.MjData(model)

    def prepare(self, data, config, prefix=()):
        """Perturb measurement-time state, then forecast each committed prefix.

        All candidates/iterations see the same scenarios. No actual environment
        state is read here: data is the caller's estimated planner state.
        """
        started = perf_counter()
        pairs = (config.scenarios - 1) // 2
        directions = self.rng.normal(size=(pairs, 6))
        # Explicit vertical-speed stress covers the dominant observed bias.
        directions[0] = [0, 0, 0, 0, 0, 1]
        offsets = np.concatenate((directions, -directions))
        offsets *= np.r_[config.position_std, config.velocity_std]
        full = mujoco.mjtState.mjSTATE_FULLPHYSICS
        integration = mujoco.mjtState.mjSTATE_INTEGRATION
        snapshot = np.empty(mujoco.mj_stateSize(self.model, integration))
        mujoco.mj_getState(self.model, data, snapshot, integration)
        states = np.empty((len(offsets), mujoco.mj_stateSize(self.model, full)))
        warmstarts = np.empty((len(offsets), self.model.nv))
        for index, offset in enumerate(offsets):
            mujoco.mj_resetData(self.model, self.scratch)
            mujoco.mj_setState(self.model, self.scratch, snapshot, integration)
            self.scratch.qpos[self.ball_qpos:self.ball_qpos + 3] += offset[:3]
            self.scratch.qvel[self.ball_dof:self.ball_dof + 3] += offset[3:]
            mujoco.mj_forward(self.model, self.scratch)
            # Preserve the caller's (estimated-state) starting solver seed.
            self.scratch.qacc_warmstart[:] = data.qacc_warmstart
            for ctrl in prefix:
                self.scratch.ctrl[:] = ctrl
                for _ in range(self.frame_skip):
                    mujoco.mj_step(self.model, self.scratch)
                    mujoco.mj_forward(self.model, self.scratch)
            mujoco.mj_getState(self.model, self.scratch, states[index], full)
            warmstarts[index] = self.scratch.qacc_warmstart
        return dict(states=states, warmstarts=warmstarts, seconds=perf_counter() - started,
                    offsets=offsets)

    def score(self, planner, data, commands, nominal_costs, nominal_failures, ensemble):
        config = planner.config.robust
        if config.shortlist is None:
            # No nominal preselection: uncertainty participates in every CEM
            # generation, including candidates that look poor nominally.
            indices = np.arange(len(commands))
        else:
            indices = diverse_shortlist(commands, nominal_costs, config.shortlist, planner.active,
                                        planner.high - planner.low)
        count = config.scenarios - 1
        expanded_commands = np.repeat(commands[indices], count, axis=0)
        initial = np.tile(ensemble["states"], (len(indices), 1))
        warmstarts = np.tile(ensemble["warmstarts"], (len(indices), 1))
        # Copy cached nominal scores/flags before a same-sized output buffer
        # can be reused by the second stage.
        cost_matrix = np.empty((len(indices), config.scenarios))
        failure_matrix = np.empty_like(cost_matrix, dtype=bool)
        cost_matrix[:, 0] = nominal_costs[indices]
        failure_matrix[:, 0] = nominal_failures[indices]
        states = planner._rollout(data, initial, expanded_commands, warmstarts=warmstarts)
        extra_costs = planner._cost(states, expanded_commands)
        diverged, failures = rollout_failures(states, planner.ball_qpos, planner.bounce_config.fall_height)
        extra_costs[diverged] = 1e12
        cost_matrix[:, 1:] = extra_costs.reshape(len(indices), count)
        failure_matrix[:, 1:] = failures.reshape(len(indices), count)
        scores = aggregate_costs(cost_matrix, failure_matrix, config)
        ranking = np.argsort(scores, kind="stable")
        selected = int(ranking[0])
        diagnostics = dict(robust_nominal_cost=float(cost_matrix[selected, 0]),
                           robust_cost_mean=float(np.mean(cost_matrix[selected])),
                           robust_cost_std=float(np.std(cost_matrix[selected])),
                           robust_failure_fraction=float(np.mean(failure_matrix[selected])),
                           robust_worst_cost=float(np.max(cost_matrix[selected])),
                           robust_scenarios=config.scenarios, robust_shortlist=len(indices))
        return indices[ranking], scores[ranking], diagnostics, len(expanded_commands)
