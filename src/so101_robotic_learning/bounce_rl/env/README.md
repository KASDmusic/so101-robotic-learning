# MuJoCo environment

`BounceEnv` provides the Gymnasium environment. `bounce_events.py` detects bounces and failures at every physics substep.
`BounceConfig` configures bounce criteria and distance limits.

- `bounce_env.py`: observations, actions, simulation and rendering
- `bounce_events.py`: contacts, bounce validation and juggling metrics
- `gravity_curriculum.py`: gravity curriculum configuration and progression

## Episode termination

PPO and SAC end an episode when the ball falls below 0.1 m, the collision paddle
contacts the ground, or the ball centre moves strictly more than 2 m from the
`paddle_face` site (3D Euclidean distance). All checks run at every physics substep.
The default objective applies `FailurePenalty` with weight 5 to each failure, once per terminal step.
Reaching the episode step limit remains a truncation without a failure penalty.

Both notebooks expose `BounceConfig(max_ball_paddle_distance=2.0)`. Ground planes
attached to the world are detected automatically, including unnamed planes.
For another ground geometry, set `ground_geom="geom_name"` in `BounceConfig`.

`info["termination_reason"]` distinguishes `ball_fell`, `paddle_ground_contact`
and `ball_too_far`. Episode reports retain these causes. TensorBoard logs
`eval/paddle_ground_contact_rate` and `eval/ball_too_far_rate` separately from
`eval/fall_rate`. Vector environments reset automatically after termination.
Direct users of `BounceEnv` must call `reset()` after `terminated=True`.

## Optional observation-camera rendering

`render_observation_camera=True` is the default for PPO/SAC. Controllers that do
not consume images, such as MPC, can pass `False` to avoid creating or rendering
the policy camera. The observation dictionary keeps the same shape with zero
image pixels. State observations, physics and rewards are unchanged. The viewer
and explicitly requested video camera remain available independently.

See [rewards/](../rewards/README.md) for the objective and [rl/](../rl/README.md#gravity-curriculum) for the curriculum.

## Physics-step observers

`physics_step_callback(model, data)` is an optional observation callback after
each synchronized, nonterminal physics substep. It defaults to `None`. The
callback must not modify simulation state or model parameters. MPC uses it for
camera sampling between control ticks, without changing physics timestep,
action holding or reward accumulation. Callback exceptions propagate normally.
The MPC camera sampler handles tracking loss itself and stops at the next
control boundary. A reset also requires resetting any callback-owned clock.

[Back to Bounce RL](../README.md)
