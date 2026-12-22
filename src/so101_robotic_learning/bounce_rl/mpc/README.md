# MPC controller

A controller independent of PPO/SAC is available in `bounce_rl.mpc`.
It simulates joint command sequences with `mujoco.rollout`, selects the best
using CEM sampling and executes the resulting buffer until the next plan takes over.
The motors execute these commands in the environment's actual physics simulation.
No IK solver is used.

## Code organization

The controller lives in `mpc.py` and `async_mpc.py`, with optional interception
and robust objectives in `interception.py` and `robust.py`. Experiment code shares
`evaluation.py` for episode execution, metrics and vision/robust/trajectory
comparisons, and `benchmark.py` for timing measurements. `trajectory_search.py`
reuses the same episode runner for optimization. `tracking_visualization.py`
produces synchronized camera replays. The three script entry points are unchanged.

## Planning and command buffers

The planner first predicts the state at handoff time by executing the scheduled
commands in a copy of the physics. A new buffer becomes active only at that time.
A result that arrives too late is rejected without replaying expired commands,
and the planning lead time is increased. If the buffer runs out, the last motor
command is held and `buffer_exhausted=True` is recorded.
Command changes remain bounded when switching plans.

The initial calculation uses 64 candidates over 3 iterations. Replanning reuses
the remaining buffer with 32 candidates over a single iteration and finer exploration.
`--replan-population` and `--replan-iterations` adjust this budget independently
of the initial calculation. Automatic lead-time estimation accounts for this
reduced budget from startup.

`--planning-lead 0.4` sets an initial lead time of 400 ms. Without this option,
it is estimated from observed computation time. `--sync` restores the original
blocking mode for comparison. Asynchronous mode spaces out corrections based on
new observations rather than making computation faster. Its timing depends on
CPU load, so a seed alone does not exactly reproduce an execution.

`MPCConfig` controls the horizon (15 decisions, or 0.6 s by default), population,
iterations, threads, target ball height, target XY region and maximum rate of
change of motor commands. The cost function encourages an upward-facing paddle,
centered impacts, a target flight height and the ball's return to the XY region.
It penalizes drops, lateral ball velocity and abrupt command changes.
`interception_weight`, `upright_weight`, `lateral_velocity_weight` and
`return_weight` are configurable in `MPCConfig`.
Bounce validation criteria in `BounceConfig` are unchanged.
This planning cost is separate from the PPO/SAC reward. Gripper commands remain
fixed because the gripper does not affect the paddle.

By default this prototype uses exact MuJoCo positions and velocities. The optional
camera mode reconstructs the ball's position and velocity from external RGB images
and supplies a private estimated state to the same planner. See the
[perception implementation](../perception/README.md) and
[comparison commands](../../../../scripts/bounce_rl/mpc/README.md#camera-driven-closed-loop-comparison).
Predictions run without rendering on separate simulation data. It does not guarantee
stable juggling or compliance with the real-time budget, and it is not a physical
robot driver. The script does not change PPO/SAC training.

Before optimization, five local asynchronous trials (seeds 40 to 44, gravity 9.81,
prepared pose, ball at `(0.38, 0, 0.7)`, up to 150 decisions) achieved best streaks
of **4, 1, 1, 3 and 0 bounces**, respectively. Multiple bounces are possible,
but juggling remains unstable. No buffer ran out during these five trials.
Results also depend on computation timing and CPU load.

Commands, GIF exports, optimization and analysis are described in the [MPC scripts guide](../../../../scripts/bounce_rl/mpc/README.md).

[Back to Bounce RL](../README.md)

## Explicit ballistic interception objective

The existing simulated-trajectory costs remain active. To add an explicit
rendezvous objective, set these keys in the JSON `mpc` object:

```json
{
  "robust": null,
  "rendezvous_weight": 500.0,
  "rendezvous_normal_weight": 10.0,
  "rendezvous_velocity_weight": 1.0
}
```

Combine this with `--vision-filter trajectory` for history-based ball estimates.
The default `rendezvous_weight=0` disables the new objective and preserves
existing behavior. These are initial weights, not optimized parameters.

The planner predicts the next descending crossing of `paddle_height + ball_radius`.
It scores the simulated paddle position at that time against the interception
point. It also scores paddle normal and normal velocity against an ideal elastic
moving-plane approximation that sends the ball toward the desired apex and XY
target. This is a soft reference, not an inverse-kinematics controller or a
guarantee that the robot can reach the target. MuJoCo still simulates each command
sequence and its contacts. The objective participates in every CEM generation.

For crossings beyond the planning horizon, terminal position and normal are
guided toward the rendezvous without an early impact-speed requirement. If no
future descending crossing exists, the extra cost is disabled. Plane height
assumes a nearly upright paddle and real impact restitution can differ from
the ideal elastic approximation.

The asynchronous worker computes this reference after propagating the committed
prefix, using the estimated state at plan activation. It never reads the live
ball truth. No extra uncertainty rollouts are generated.

## Optional covariance-aware impact margin

Set `mpc.impact_risk` in the configuration, leaving `mpc.robust` as `null`:

```json
"impact_risk": {
  "weight": 2000.0,
  "sigma_scale": 2.5,
  "paddle_radius": 0.075,
  "edge_margin": 0.005,
  "paddle_std": 0.002,
  "timing_std": 0.002,
  "acceleration_std": 0.5,
  "min_approach_speed": 0.05
}
```

The runner requires `--state-source vision --vision-filter hybrid`. The Python
API accepts the corresponding estimated XYZ position/velocity covariance through
`plan(..., covariance=P)`, `action(..., covariance=P)` and asynchronous
`reset(..., covariance=P)`. `P` must be a finite symmetric positive semidefinite
6x6 matrix, ordered `[x, y, z, vx, vy, vz]`. `None` or a zero `weight` in
`impact_risk` disables this feature. Active scenario search and this cost cannot
be combined.

Each candidate gets an additional soft penalty on its predicted next contact:

```text
usable_radius = paddle_radius - ball_radius - edge_margin
overflow = max(0, impact_distance + sigma_scale * impact_std - usable_radius)
cost += weight * overflow**2
```

`impact_distance` is the radial distance from the paddle center. `impact_std`
is the largest tangent-plane standard deviation, including uncertainty in the
contact time. It depends on candidate paddle motion and orientation, incoming
ball velocity, and propagated position/velocity covariance. Paddle position and
execution timing errors add configurable uncertainty. Covariance propagation
adds a constant acceleration-error assumption with standard deviation
`acceleration_std`, contributing `acceleration_std**2 * time**4 / 4` to position
variance. Invalid or receding contact predictions receive a missing-contact
penalty. The score selects CEM elites during every generation.

For asynchronous control, the worker first propagates covariance through the
committed command prefix with the hybrid predictor. It conservatively includes
disagreement between that predictor and the private MuJoCo forecast when
recentering the covariance. No true live ball coordinates are supplied.

This is a first-order, circular-paddle approximation of the next impact only.
It uses ballistic flight and interpolated paddle poses. For contact beyond the
planning horizon, the terminal paddle pose is held for up to 3 seconds. Radius,
model error and confidence multiplier need calibration. These margins do not
provide a certified collision probability or guarantee future bounces.

The first close-camera comparison regressed from 4 bounces / 2.526 seconds to
1 bounce / 2.124 seconds, so the feature remains off by default. See the
[comparison command](../../../../scripts/bounce_rl/mpc/README.md#covariance-aware-impact-comparison).

## Optional robust sequence optimization

Set `MPCConfig.robust` to `RobustSearchConfig(...)`, or add a `robust` object to
the existing JSON `mpc` settings. Leaving it `None` preserves nominal search.

```python
settings["mpc"]["robust"] = {
    "shortlist": None,  # Use null in JSON.
    "scenarios": 5,
    "position_std": [0.002, 0.002, 0.002],
    "velocity_std": [0.03, 0.03, 0.3],
    "risk_std_weight": 0.5,
    "failure_weight": 200.0,
}
```

By default, every sequence in every CEM generation is evaluated under every
uncertainty hypothesis. There is no nominal preselection. Robust scores select
the elites used to update the sampling mean and standard deviation for the next
generation, as well as the best sequence to execute. The incumbent remains a
candidate. Nominal rollouts are cached as one scenario, not used as a filter.

Setting `shortlist` to an integer, such as `8`, explicitly restores the older
two-stage method: nominal quality and command diversity select finalists first.

Five scenarios mean the cached nominal result plus four perturbations: a fixed
pair stressing vertical velocity and one antithetic random pair perturbing XYZ
position/velocity. All candidates and CEM iterations in a planning call share
the same hypotheses. The uncertainty RNG is separate from candidate sampling.

```text
score = scenario_mean_cost
      + risk_std_weight * scenario_cost_std
      + failure_weight * sampled_failure_fraction
```

Sampled failures include ball height below `fall_height` at any physics substep
or a diverged rollout. Existing cost terms remain active. This does not certify
other constraints or safety. The failure fraction is a finite-scenario score,
not an estimated real-world failure probability.

For asynchronous control, perturbations are created at measurement time and
each is advanced through the already committed command prefix before evaluating
future candidate controls. The best robust candidates update the CEM distribution.
Automatic initial lead-time estimation includes the extra scenario work.

With 32 candidates and 5 scenarios, a recalculation simulates `32 * 5 = 160`
trajectories per iteration. The 64-candidate bootstrap uses 320 per iteration.
The legacy `shortlist=8` mode uses 64 and 96 respectively. Scenario costs reuse
allocated rollout buffers. Lead estimation includes the chosen mode's full work.

These default uncertainty scales are engineering stress assumptions, not
statistically calibrated confidence bounds. The feature does not correct a
velocity bias or model future process/model uncertainty. Legacy shortlisting can
exclude a useful robust command. Both modes can miss failures beyond the horizon.

See the [comparison commands](../../../../scripts/bounce_rl/mpc/README.md#robust-search-comparison).
