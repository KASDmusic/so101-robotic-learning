# Tests

Tests are grouped by functionality:

```text
tests/
  env/         Bounce detection, episode termination and curriculum
  rewards/     Composite rewards and penalties
  rl/          Training, evaluation, checkpoints, TensorBoard and search
  mpc/         Planning, asynchronous buffers and MPC search tools
  perception/  Image-based ball state and checks against privileged-state leakage
  calibration/ Checkerboard detection, camera extrinsics and frame conventions
  rendering/   Cameras and rendering performance
  notebooks/   Notebook execution
  support/     Mock environments and shared helpers
  assets/      MuJoCo test scenes
```

From the repository root, with the project dependencies installed:

```bash
python -m unittest discover -s tests -t . -v
```

For a category or module:

```bash
python -m unittest discover -s tests/mpc -t . -v
python -m unittest tests.env.test_bounce_objective -v
```

Repository and fixture paths are centralized in `tests/__init__.py`.
Shared imports use `tests.support` so they remain independent of the directories
used for test discovery.

MPC trajectory, interception, tracking visualization and comparison-runner checks
are grouped in `tests/mpc/test_trajectory.py`.

`tests/perception/test_sampling.py` checks camera scheduling, control-time
prediction without rendering, and unchanged physics under an observation hook.
