# Bounce RL notebooks

Activate the project's Conda environment and select it as the Python kernel. Execute cells in order.

| Notebook | Usage |
|---|---|
| [notebook_train_ppo.ipynb](notebook_train_ppo.ipynb) | Configure and run PPO |
| [notebook_train_sac.ipynb](notebook_train_sac.ipynb) | Configure and run SAC |
| [notebook_hyperparameter_search.ipynb](notebook_hyperparameter_search.ipynb) | Grid, TPE or Gaussian-process search for PPO/SAC |
| [notebook_pca_mpc.ipynb](notebook_pca_mpc.ipynb) | PCA, survival and decision timing analysis from MPC results |
| [notebook_monocular_ball_tracking.ipynb](notebook_monocular_ball_tracking.ipynb) | Orange/gray ball tracking in HD, with RGB-only position/velocity estimates compared with MuJoCo ground truth |
| [test_ping_pong_env.ipynb](test_ping_pong_env.ipynb) | Explore the environment |

The training notebooks define the reward, `env_kwargs` and `train_config`. Resumption, curriculum, parallelism and search settings are described in the [PPO/SAC guide](../../src/so101_robotic_learning/bounce_rl/rl/README.md).

For PCA, `study_directory` selects MPC results. The notebook reads `cases.csv` and `protocol.json`, along with decision timings when available. Plots are displayed in the notebook. `export_results` enables file exports.

[Back to the project](../../README.md)
