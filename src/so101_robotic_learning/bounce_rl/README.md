# Bounce RL

A Gymnasium/MuJoCo environment for controlling the SO101 arm and keeping a ball bouncing on its paddle.
The project supports PPO/SAC training and an experimental MPC controller.

## Documentation

- [Environment and episode termination](env/README.md)
- [Rewards and penalties](rewards/README.md)
- [PPO/SAC training, resumption, curriculum and hyperparameter search](rl/README.md)
- [How the MPC works](mpc/README.md)
- [Camera-based ball state estimation](perception/README.md)
- [Checkerboard camera pose calibration](calibration/README.md)
- [Scripts and benchmarking](../../../scripts/bounce_rl/README.md)
- [Notebooks](../../../notebooks/bounce_rl/README.md)

## TODO

- [x] **Fix and implement rewards and penalties**
  - [x] Create a composite reward for `RewardMultiObjectif`.
  - [x] Implement additional rewards:
    - [x] Penalize ball distance to a vertical 1 m segment starting 20 cm above the paddle centre.
    - [x] End the episode if the paddle touches the ground or the ball moves more than 2 m from the paddle.
    - [x] Penalize absolute actuator mechanical work, including braking.
- [x] **Start training from a pretrained model**
- [x] **Run a hyperparameter optimization.** (grid search, Bayesian optimization)
- [x] **Curriculum learning** (gravity)
- [ ] **Add variations to environment initialization.**
  - [ ] Implement a seeding system.
  - [ ] Vary the ball’s position and velocity vector (its trajectory must head toward the paddle).
  - [ ] Vary the ball’s mass and other properties.
  - [ ] Vary the robot/paddle position.
  - [ ] Vary the lighting.
- [ ] **When it is working, remove information unrelated to the arm (e.g., ball information).**
- [x] **Add support for `SubprocVecEnv`.**
- [ ] **Optimize environment execution?** (Test whether removing the paddle’s collision mesh and/or the arm’s mesh has a significant impact, reducing frame rendering and explore other optimizations, such as JAX.)
- [ ] **Sim2Real.**

## Implemented changes
- **bounce_rl:**
  - **Juggling objective**: bounce detection at every substep, bounce bonus, auxiliary reward shaping, and drop penalty.
  - **Episode failures**: terminate at the first physics substep with paddle-ground contact or a ball-to-paddle distance greater than 2 m. Apply the existing failure penalty once (-5 by default). Record each cause separately in reports and TensorBoard.
  - **Energy penalty**: integrate absolute actuator mechanical work at every physics substep. Configurable weight, enabled at `0.01` in PPO/SAC notebooks, with episode totals and penalties logged in TensorBoard.
  - **Ball alignment penalty**: penalize distance to the nearest point on a vertical segment from 0.2 m to 1.2 m above `paddle_face`. Integrate over simulated time and expose configuration and metrics in PPO/SAC notebooks and TensorBoard.
  - **Composite rewards**: `RewardMultiObjectif` combines named weighted rewards, penalties and nested composites. Existing rewards remain compatible. Per-component contributions are available in episode reports and TensorBoard.
  - **Gravity curriculum**: optional PPO/SAC progression from 3 to 9.81 m/s², advancing after 5 consecutive training bounces or survival to the full episode horizon without failure. Stages apply at reset, are shared across workers and persist beside checkpoints. Evaluation is read-only.
  - **Parallel training environments**: optional `SubprocVecEnv` for PPO/SAC, with shared gravity stages and local evaluation GIFs.
  - **Hyperparameter search**: optional Optuna grid, TPE and Gaussian-process searches for PPO/SAC, with a dedicated notebook, resumable SQLite studies and JSON/CSV exports. Existing training notebooks are preserved.
  - **Resume training**: PPO/SAC accept `resume_from`. Continue timestep counters in a new TensorBoard run. SAC saves and restores replay buffers beside best and last checkpoints.
  - **Unified reward API**: `reward` defines the full objective everywhere. Weights live in the composite, and geometric settings stay in `env_kwargs`. PPO/SAC notebooks and policy tests share the same configured reward.
  - **Corrected rewards**: computation without modifying the physics, local `paddle_face` frame, active face only, and a shared default reward for PPO/SAC.
  - **Metrics and checkpoints**: tracking of streaks, success, drops, and impact dispersion. Best-model selection based on juggling performance, with JSON reports.
  - **Reliable evaluation**: handling of vectorized environments, step limits, callback thresholds, and terminal frames before reset.
  - **TensorBoard**: metrics logged at every evaluation and PPO/SAC losses verified. Logs stored in `runs/ppo_bounce/` and `runs/sac_bounce/`, without `experiments`.
  - **Cameras**: external view reserved for visualization, gripper view retained for the agent, and synchronized GIFs of both views with a single slider. MP4 exports removed, including during tests.
  - **Updated notebooks**: current configurations, robust paths, dated runs, and old outputs cleared.
  - **Faster rendering**: `train_fast` profile, one frame per decision, and external camera limited to the recorded episode. Physics unchanged. Local speedup of approximately **6×**, excluding neural network training.
  - **Validation**: tests cover parallel PPO/SAC training, shared gravity stages, full-horizon survival and resumption, grid/TPE/GP searches, study resumption and pruning, checkpoint resumption, replay buffers, composite objectives, penalties, episode termination, notebooks and TensorBoard files.

[Back to the project](../../../README.md)
