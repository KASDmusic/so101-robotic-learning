# so101-robotic-learning

## bounce_rl

A MuJoCo environment where the SO101 arm controls a paddle to keep a ball bouncing. The project explores two approaches: predictive planning and reinforcement learning.

### MPC control

The controller simulates candidate movement sequences and selects the one that best maintains the bounces. The robot executes the selected commands while the next plan is being computed.

#### 1) MPC using ground-truth positions and velocities from the simulation

<div align="center">
<img src="img/mpc.gif" width="640" alt="SO101 juggling with MPC control, seen from the external camera">
</div>

#### 2) Camera-based MPC with synchronized ball tracking and camera calibration to dynamically know the camera's relative positions.

<div align="center">
<img src="img/mpc_tracking.gif" width="960" alt="Two synchronized camera views with ball detection contours, predicted positions and dynamic prediction-error curves">
</div>

### Machine learning control

A policy learns to control the arm through repeated trials in simulation. PPO and SAC use observations and rewards to improve its movements and extend bounce streaks.

#### PPO

<div align="center">
<img src="img/imageData.gif" width="640" alt="SO101 simulation controlled by a PPO policy, seen from the external camera">
</div>

## Recent changes

Composite rewards, gravity curriculum, parallel training, checkpoint resumption and asynchronous MPC.
See the [detailed changes](src/so101_robotic_learning/bounce_rl/README.md#implemented-changes).

## Installation

From the repository root:

```bash
conda env create -f environment.yml
conda activate so101-robotic-learning
```

Start with the [PPO and SAC notebooks](notebooks/bounce_rl/README.md), or run the MPC:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run
```

## Documentation

| Topic | Guide |
|---|---|
| Overview and TODO | [Bounce RL](src/so101_robotic_learning/bounce_rl/README.md) |
| Simulation and episode termination | [Environment](src/so101_robotic_learning/bounce_rl/env/README.md) |
| Learning objective | [Rewards and penalties](src/so101_robotic_learning/bounce_rl/rewards/README.md) |
| PPO/SAC, resumption, curriculum and hyperparameters | [Training](src/so101_robotic_learning/bounce_rl/rl/README.md) |
| Predictive controller | [MPC](src/so101_robotic_learning/bounce_rl/mpc/README.md) |
| Camera pose calibration | [Calibration](src/so101_robotic_learning/bounce_rl/calibration/README.md) |
| Execution and performance measurements | [Scripts and benchmarking](scripts/bounce_rl/README.md) |
| Interactive configuration and PCA | [Notebooks](notebooks/bounce_rl/README.md) |
| Validation | [Tests](tests/README.md) |

## TensorBoard and tests

```bash
tensorboard --logdir runs
python -m unittest discover -s tests -t . -v
```
