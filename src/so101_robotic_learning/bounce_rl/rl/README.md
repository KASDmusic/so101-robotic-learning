# PPO and SAC training

The `train_ppo.py` and `train_sac.py` modules expose `train()` and `test()`. Configurable examples are available in the [notebooks](../../../../notebooks/bounce_rl/README.md).

Run all commands on this page from the repository root.

## Parallel PPO and SAC environments

In the notebook's `train_config` dictionary:

```python
train_config["vec_env_backend"] = "subproc"
train_config["nb_vec_env_train"] = 5
train_config["train_render_mode"] = None
```

`"subproc"` starts one process per training environment. Each runs its MuJoCo loop,
with the same bounce and episode termination checks at every substep.
`"dummy"` remains the default and executes environments sequentially.

Camera observations remain active in the worker processes. Evaluations and
TensorBoard GIFs are handled in the main process. The interactive viewer is
available for evaluation, but not in training workers.

Performance measurements are described in the [benchmark guide](../../../../scripts/bounce_rl/rl/README.md#dummy-and-subproc-benchmark).

In a Python script, call `train()` under `if __name__ == "__main__":`.

## Resuming PPO or SAC training

In the notebook, keep the new dated directory and specify the checkpoint:

```python
train_config["resume_from"] = root / "models/ancien_run/sac_bounce_last.zip"
train_config["total_timesteps"] = 100_000  # additional timesteps
train_sac.train(**train_config)
```

For PPO, use a `ppo_bounce_last.zip` or `ppo_bounce_best.zip` checkpoint
and call `train_ppo.train`. Relative paths are resolved from `root`.
The architecture, optimizer and hyperparameters are restored from the model.
Corresponding arguments in the new call are ignored when resuming.
The environment, reward, device and evaluation use the new configuration.
Observations and actions must remain compatible. The simulation starts with a reset,
without restoring a physical trajectory or a partial PPO rollout.

A new TensorBoard run uses cumulative timesteps. The budget is additional,
with possible rounding to a PPO rollout or SAC collection interval.
Episode counters and best-model ranking restart for this session.
Use a new `model_dir_name` to preserve previous checkpoints.

By default, SAC saves `*_best_replay_buffer.pkl` and `*_last_replay_buffer.pkl`.
The buffer next to the checkpoint is loaded automatically. `replay_buffer_from`
selects another file. The number of environments must match, and capacity
comes from the loaded buffer. Without a buffer, model weights are retained and
`learning_starts` sets the number of new collection steps before updates begin.
For an empty buffer, use a copy of the `.zip` without a neighboring buffer.
Stored rewards are not recalculated if the objective changes.
`save_replay_buffer=False` disables these potentially large exports.

## Gravity curriculum

Available for PPO and SAC without changing observations, rewards or bounce criteria.
It is disabled by default (`gravity_curriculum=None`). To enable it in the notebooks:

```python
from so101_robotic_learning.bounce_rl.env.gravity_curriculum import GravityCurriculumConfig

train_config["gravity_curriculum"] = GravityCurriculumConfig(
    start_gravity=3.0,
    gravity_step=1.0,
    target_gravity=9.81,
    success_bounces=5,
    success_on_timeout=True,
)
```

Values are positive magnitudes in m/s². MuJoCo's global gravity is `(0, 0, -g)`
for both the ball and the robot.
The default progression is `3 → 4 → 5 → 6 → 7 → 8 → 9 → 9.81`.
A training environment schedules the next stage after 5 validated consecutive bounces,
or after surviving until `max_episode_steps` without a drop, paddle-ground contact
or excessive ball distance. Raw contacts or nonconsecutive bounce totals do not
satisfy the bounce criterion.
`success_on_timeout=True` enables the survival criterion by default. Set it to
`False` to require bounces only. A failure on the final step prevents survival success.
An episode can advance only one stage, even if it later exceeds 10 or 15 bounces.
Gravity remains constant during the episode and changes at the next reset, without
forcing an extra reset on success. Progression stops at the target gravity.

Workers share progression with `DummyVecEnv` and `SubprocVecEnv`. Successes from
episodes still running at an older stage cannot skip stages. Each worker joins
the current stage at its next reset.
Evaluations and policy tests use the saved or current stage without advancing it.
With the curriculum enabled, their `success_rate` counts bounces or full survival.
An evaluation cut short by `eval_max_steps` before the environment's actual horizon
does not qualify as survival. Time to a potential drop remains censored at that limit.
Best checkpoints are ranked by stage first, then by juggling metrics.
This allows a model evaluated at higher gravity to replace an easier-stage checkpoint.

`*_best_curriculum.json` and `*_last_curriculum.json` store the configuration and
next stage to apply. Keep them beside the `.zip` files so `resume_from` restores
the curriculum automatically, even if the new call leaves `gravity_curriculum=None`.
A different explicit configuration is rejected. An older model without this file
can start a new curriculum by providing `GravityCurriculumConfig(...)`.

TensorBoard records `curriculum/train_gravity_m_s2` (gravity actually used),
`curriculum/next_gravity_m_s2` (scheduled stage), `curriculum/level`,
`curriculum/complete` and `eval/mean_gravity_m_s2`.
`eval/max_duration_survival_rate` tracks full-duration survival,
`eval/bounce_success_rate` tracks bounce success and `eval/curriculum_success_rate`
tracks combined success. Reports also include `curriculum_success_reason`
(`bounces` or `max_duration`), the stage and each episode's gravity.
The SAC buffer is retained between stages. Hyperparameter search requires fixed
gravity, so use `gravity_curriculum=None` to compare configurations on the same task.

## Hyperparameter search (optional)

Install from the repository root:

```bash
pip install -e ".[hpo]"
```

Open the [search notebook](../../../../notebooks/bounce_rl/notebook_hyperparameter_search.ipynb).
It complements the existing PPO and SAC notebooks. Choose `ALGORITHM`, `METHOD`,
the budget and parameters to explore, then execute the cells in order.

The same module can be called from Python with an existing training configuration:

```python
from so101_robotic_learning.bounce_rl.rl.hyperparameter_search import optimize

study = optimize(
    algorithm="ppo",
    base_config=train_config,
    method="grid",  # "tpe", "gp" or "bayesian" for a Gaussian process
    search_space={
        "learning_rate": [1e-4, 3e-4],
        "batch_size": [64, 128],
    },
    study_name="ppo_grid_essai_01",
    n_trials=None,
    eval_every_timesteps=10_000,
    seed=42,
)
print(study.best_params)
```

For TPE/GP, parameters can also use continuous distributions:
`{"learning_rate": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True}}`.
Integer distributions use `"type": "int"` with `low`, `high` and optionally `step`.
`n_steps` and `train_freq` use lists of positive integers to maintain a common budget.
Without `search_space`, each method provides a default space suited to PPO or SAC.

`n_trials=None` explores the entire remaining grid or starts 10 new TPE/GP trials.
An integer sets the maximum number of additional trials. Trials run sequentially.
The transition budget is rounded to a collection boundary shared by all configurations.
PPO combinations whose batch size does not divide the rollout are skipped without training.
The task, reward and seed remain fixed. `resume_from` must be `None`.
The score maximizes `mean_max_consecutive_bounces` for the final policy after its updates.
This differs from the usual `*_best.zip` checkpoint ranking.
`pruning=True` enables early stopping after `pruning_warmup_steps` and the initial trials.
Pruning is disabled by default. `timeout` limits the start of new trials without
interrupting an ongoing training run.

Results are stored in `models/<study_name>/`:

- `study.db` to resume the search with the same name and parameters
- `search_config.json` for the configuration, reward and effective budget
- `trials.csv`, `best_params.json` and `best_trial.json` for results
- `trial_0000/`, etc., for models, configurations and evaluation reports

Logs remain under `runs/ppo_bounce/<study_name>/` or `runs/sac_bounce/<study_name>/`.
GIFs and replay buffer exports are disabled during the search.
Completed trials are retained on resumption. An interrupted trial does not resume
its training. A completed grid does not rerun its combinations.
Changing the budget, task or search space requires a new study name.

To retrain with the best settings, merge `study.best_params` into the usual
configuration and use a new dated directory. The notebook's final cell shows an example.
Check finalists with multiple seeds. The current fixed initial states limit
robustness assessment, even with repeated evaluations.

## TensorBoard

```bash
tensorboard --logdir runs
```

Training logs are written to `runs/ppo_bounce/` and `runs/sac_bounce/`. Evaluations
can include synchronized GIFs of the external and gripper views. Models are saved
in the configured `model_dir_name`, usually under `models/`.

[Back to Bounce RL](../README.md)
