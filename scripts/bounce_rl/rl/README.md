# PPO and SAC scripts

Run commands from the repository root after activating the project's Conda environment.

| Script | Usage |
|---|---|
| `train_ppo.py` | PPO training example |
| `train_sac.py` | SAC training example |
| `test_ppo.py` | PPO checkpoint evaluation and visualization |
| `test_sac.py` | SAC checkpoint evaluation and visualization |
| `benchmark_vec_env.py` | Timing comparison between DummyVecEnv and SubprocVecEnv |

```bash
python scripts/bounce_rl/rl/train_ppo.py
python scripts/bounce_rl/rl/train_sac.py
```

Update `model_path` in the evaluation scripts before running them:

```bash
python scripts/bounce_rl/rl/test_ppo.py
python scripts/bounce_rl/rl/test_sac.py
```

The [notebooks](../../../notebooks/bounce_rl/README.md) provide interactive configuration.
See the [training guide](../../../src/so101_robotic_learning/bounce_rl/rl/README.md) for resumption, curriculum and hyperparameter search.

## Dummy and Subproc benchmark

To measure collection time with an equal transition budget:

```bash
python scripts/bounce_rl/rl/benchmark_vec_env.py --n-envs 5 --steps 1000 --repeats 3
```

Each backend performs 200 vectorized `step` calls, or 1,000 transitions with 5 environments.
The script compares median times, excluding initialization and warmup. It retains
observation rendering but excludes network training and evaluations.
Startup is timed separately.

To compare full training runs, use `--mode ppo` or `--mode sac`:

```bash
python scripts/bounce_rl/rl/benchmark_vec_env.py --mode ppo --n-envs 5 --steps 1000 --repeats 3 --eval-every 500
```

The timer includes startup, observation-camera rendering, network updates,
evaluations with TensorBoard GIFs and model saving. Each run uses a temporary
directory. A final evaluation is always performed.
`--eval-every` adds periodic evaluations. CPU is the default, while `--device auto`
uses the automatic device selection used in the notebooks.
For PPO, the budget must be a multiple of `--n-envs × --rollout-steps`.

PPO and SAC modes report phase timings for each run and compare medians for
`dummy` and `subproc`:

- `rollouts`: action selection, simulation, observation rendering, interprocess transfers and transition storage.
- `network updates`: network parameter updates.
- `evaluations`: evaluation simulation, GIFs and related writes, including best checkpoints.
- `train env startup` and `eval env startup`: environment creation, including process startup and rendering initialization.
- `model init` and `learning setup`: model creation followed by learning preparation, including the first training environment reset.
- `training logs` and `final checkpoint`: log writes outside evaluation and final checkpoint saving.
- `env shutdown` and `logger shutdown`: closing environments and loggers.
- `unattributed`: remaining total time without a dedicated measurement. Temporary directory cleanup is outside the timer.

An evaluation triggered during a rollout is counted only in `evaluations`.
Measurements synchronize the GPU at phase boundaries to time asynchronous computation.

In Python scripts, call `train()` under `if __name__ == "__main__":`,
as shown in the provided examples.

See the [parallel environment configuration](../../../src/so101_robotic_learning/bounce_rl/rl/README.md#parallel-ppo-and-sac-environments).

[Back to scripts](../README.md)
