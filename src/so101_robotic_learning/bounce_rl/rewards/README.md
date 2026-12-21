# Rewards and penalties

## Composing an objective

`reward` is the single parameter for the **complete objective** in `BounceEnv`
and in PPO/SAC `train()` and `test()`. A provided objective is used as-is, with
no extra shaping factor, bounce bonus or penalty added by the environment.
Leaving it unset, or passing `None`, creates a fresh default composite:

| Component | Weight |
|---|---:|
| `bounces` | 5.0 |
| `shaping` (alignment and paddle orientation) | 0.05 |
| `failure` | 5.0 |
| `energy` | 0.01 |
| `ball_segment` | 1.0 |

These defaults are identical for direct environments, training and policy tests.
For a quick configuration:

```python
from so101_robotic_learning.bounce_rl.rewards import make_default_reward

reward = make_default_reward()
reward.set_weight("energy", 0.02)
train_config["reward"] = reward
```

For an explicit tree, as used in both training notebooks:

```python
from so101_robotic_learning.bounce_rl.rewards import (
    RewardMultiObjectif, BounceReward, FailurePenalty,
    EnergyPenalty, BallSegmentPenalty,
)
from so101_robotic_learning.bounce_rl.rewards.reward_ball_aligned_on_z_and_above_paddle import (
    BallAlignedOnZAndAbovePaddleReward,
)

reward = (
    RewardMultiObjectif()
    .add_reward("bounces", BounceReward(), weight=5.0)
    .add_reward("shaping", BallAlignedOnZAndAbovePaddleReward(), weight=0.05)
    .add_penalty("failure", FailurePenalty(), weight=5.0)
    .add_penalty("energy", EnergyPenalty(), weight=0.01)
    .add_penalty("ball_segment", BallSegmentPenalty(), weight=1.0)
)
train_config["reward"] = reward
```

Pass that same object to policy tests, for example
`train_sac.test(..., reward=train_config["reward"], env_kwargs=env_kwargs)`.
Geometric settings, episode limits and physical parameters remain in
`env_kwargs`. Failure detection remains active regardless of the objective,
so include `FailurePenalty` when those events should reduce the reward.

`RewardMultiObjectif` implements the Composite pattern through the common
`RewardComponent` interface. Children can be leaves or other composites.
Existing `compute(model, data)` classes are automatically adapted. A standalone
leaf also defines the complete objective and is used at weight 1.0.

```text
total = sum(weight * reward_value) - sum(weight * abs(penalty_value))
```

`add_penalty` accepts positive costs and existing negative penalty scores
without turning them into bonuses. There is no implicit normalization. Weights
must be finite and nonnegative, names unique and nonempty, and cycles are
rejected. Weight zero still evaluates diagnostics. Use `set_weight(name, weight)`
and `remove(name)` to edit the tree before training, or edit `env.reward` for an
existing environment. Every provided objective is copied per environment.
Stateful leaves can inherit `RewardComponent` and implement `reset(model, data)`.

The immutable `RewardContext` supplies `bounce_count`, `failed`, `energy_j` and
`segment_distance_integral_m_s`, including all executed physics substeps.
`info["reward_components"]` exposes each child's raw value, weight, kind, signed
contribution and details. Nested composites retain their own tree in `details`.
Legacy flat diagnostic channels follow canonical top-level component names.
Episode reports include cumulative contributions, and TensorBoard logs their
mean episode sums under `eval/reward_components/<name>`.

Migration: the old `reward_composite` option and separate reward weights in
`env_kwargs` have been removed. Move all weights into the tree and pass it as
`reward`. Existing two-argument reward classes still work, but their value is
now the whole score. To keep an old auxiliary shaping function, explicitly add
it to a composite with the desired weight alongside the other components.

## Mechanical energy penalty

The `EnergyPenalty` component subtracts its weight multiplied by `energy_step_j` from each decision reward.
The energy proxy integrates `sum(abs(actuator_force * actuator_velocity)) * dt`
at every executed physics substep, using end-of-substep samples. Motor and
braking work both count positively. Opposite motor powers cannot cancel out.
An early episode termination counts only the substeps actually simulated.

The default objective and both notebooks use weight 0.01 for the `energy`
component, subtracting 0.01 reward per joule of absolute mechanical work.
Adjust it on the reward object before starting a run:

```python
reward.set_weight("energy", 0.01)
```

Weight zero disables its contribution while retaining the measurements.
The same default objective is used by direct `BounceEnv`, PPO and SAC calls.

Step info contains `energy_step_j` and the signed contribution `penalty_energy`.
Episode `task_metrics` and JSON reports include cumulative `mechanical_energy_j`
and `energy_penalty`. TensorBoard records `eval/mean_mechanical_energy_j` and
`eval/mean_energy_penalty`. Totals reset at the start of every episode.

This measures mechanical work, not electrical consumption. Motor losses,
electronics and holding torque at zero velocity are not included. It does not
replace a separate action-smoothness or torque-squared penalty.

## Ball distance to the target segment

The target is a finite vertical segment, aligned with world Z (perpendicular
to the horizontal ground). It follows the current `paddle_face` position but
not the paddle orientation. Its lower endpoint is 0.2 m above that centre and
its upper endpoint is 1.2 m above it, giving a total length of 1 m.

For paddle centre `(px, py, pz)` and ball centre `(bx, by, bz)`, the nearest
point is `(px, py, clip(bz, pz + 0.2, pz + 1.2))`. The Euclidean distance to
this point is zero anywhere on the segment and positive outside it, including
above and below the endpoints.

Each physics substep adds `distance_m * dt` to a distance integral. The decision
reward subtracts the `BallSegmentPenalty` weight times `integral_m_s`, independently
of the energy and failure penalties and the existing reward shaping. The time
integration avoids multiplying the penalty when reducing `frame_skip` and
includes only executed substeps when an episode ends early.

Both notebooks keep the geometry in `env_kwargs` and the weight in the reward:

```python
env_kwargs.update(ball_segment_start_height=0.2, ball_segment_length=1.0)
reward.set_weight("ball_segment", 1.0)
```

The default weight is 1.0 reward per metre-second. Remaining 0.5 m away for one
simulated second subtracts 0.5 reward. Weight zero disables this contribution
while retaining the measurements.

Step info exposes `ball_segment_distance_m`, `segment_closest_point`, the
step's `segment_distance_integral_m_s` and its signed `penalty_ball_segment`.
Episode reports contain the cumulative integral, the time-weighted
`mean_ball_segment_distance_m` and cumulative signed `ball_segment_penalty`.
TensorBoard records `eval/mean_ball_segment_distance_m` (the mean of episode
averages) and `eval/mean_ball_segment_penalty`. Cumulative values reset with
every episode and the average distance is undefined before any simulated step.

See also the [episode termination conditions](../env/README.md#episode-termination).

[Back to Bounce RL](../README.md)
