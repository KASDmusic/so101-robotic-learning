# MPC controller

A controller independent of PPO/SAC is available in `bounce_rl.mpc`.
It simulates joint command sequences with `mujoco.rollout`, selects the best
using CEM sampling and executes the resulting buffer until the next plan takes over.
The motors execute these commands in the environment's actual physics simulation.
No IK solver is used.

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

This prototype uses exact MuJoCo positions and velocities without camera perception.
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
