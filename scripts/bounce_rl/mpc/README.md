# MPC scripts

A controller without neural network training. See [how the MPC works](../../../src/so101_robotic_learning/bounce_rl/mpc/README.md).
Run all commands from the repository root.

MPC tools are grouped into three scripts:

| Script | Subcommands |
|---|---|
| `run_mpc.py` | `run` to control the robot, `replay` to render a saved report as a GIF |
| `optimize_mpc.py` | `single`, `multi`, `trajectory` and `covariance` parameter searches |
| `analyze_mpc.py` | `summary`, `timing`, `benchmark`, `vision-compare`, `robust-compare`, `trajectory-compare`, `hybrid-compare` and `covariance-compare` |

Add `--help` after a script or subcommand to display its options.

From the repository root:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run
```

The MuJoCo viewer opens. The script stops at the first episode termination.
The unused policy camera is disabled by default, while the viewer and GIF camera
remain available. `--observation-camera` restores policy-camera rendering for
comparisons. `--verbose-steps` enables per-decision console diagnostics.
Asynchronous mode is the default: after an initial calculation while the robot
is stationary, the arm executes timestamped commands from a buffer while a separate
process prepares the next one. The default control interval is 40 ms (25 Hz).
`--control-hz 60` selects 16.667 ms. The loop attempts wall-clock pacing, but
rendering and computation can make simulation slower than real time.
To start with a horizontal paddle and a ball above it:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run --start-ready --ball-position 0.38 0 0.7
```

`--start-ready` explicitly changes the SO101's initial pose. `--ball-position`
explicitly changes the ball's initial position. Without these options, the initial
state comes from the XML. During control, the MPC never directly changes positions.
A nominal joint pose provides the starting point for the search.

A headless run can produce a report and a GIF:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run --headless --start-ready --ball-position 0.38 0 0.7 --steps 150 --report runs/mpc_demo/report.json --gif runs/mpc_demo/demo.gif
```

The GIF shows slow-motion simulation and does not demonstrate real-time performance.
To create a GIF from recorded commands without recalculating the MPC:

```bash
python scripts/bounce_rl/mpc/run_mpc.py replay --report runs/mpc_demo/report.json --gif runs/mpc_demo/replay.gif --camera overview_cam
```

The report contains bounces validated by `BounceTracker`, planning times,
initial waiting time, plan switches and buffer exhaustion events.
It also includes ball positions and velocities, paddle pose and motor targets
at each decision to help analyze missed impacts.

For two synchronized camera views with RGB ball outlines, prediction markers
and animated prediction-error curves:

```bash
python scripts/bounce_rl/mpc/run_mpc.py replay --tracking --report runs/trajectory_optimization/visualization_10s/report.json --gif reports/trajectory_optimization/visualization_10s/dual_camera.gif --width 640 --height 360
```

The saved report must contain two cameras and an observation per decision. The
replay executes the recorded commands without replanning and verifies robot/ball
positions, observation timestamps and bounce count against the original episode.
Outlines are detected again from RGB at GIF resolution. They are visual annotations,
not replacements for the original Full HD control measurements.

For hybrid recordings, the magenta marker uses the logged flight/impact prior
before the image measurement update. Other recordings use the previous estimated
position/velocity and gravity. Errors
compare that prediction and the corrected estimate separately against simulator
truth in 3D. This is a prediction at the next observation, not the entire MPC
rollout or the predicted interception point. The first frame has no prediction.
Truth is used only for offline diagnostics. The 2 mm reset threshold concerns
prediction-versus-camera innovation, not prediction-versus-truth error.

Output includes the GIF, a static `.error.png`, the `.errors.csv` time series,
a `.preview.png` and a `.json` replay verification. Frames occur at camera/control
observation times, just before each step. No synthetic terminal measurement is
added after failure. The GIF shows simulated time, excluding calculation waits.

A dedicated TPE search measures full-duration survival, then checks finalists
with separate seeds and explores their limits. Episodes run sequentially to
preserve the asynchronous controller's CPU budget.

```bash
python scripts/bounce_rl/mpc/optimize_mpc.py multi --output runs/mpc_search/nouvelle_etude --trials 32
python scripts/bounce_rl/mpc/analyze_mpc.py summary --input runs/mpc_search/nouvelle_etude --output reports/mpc_nouvelle_etude
```

`--seconds 6` sets the required survival duration and `--threads 4` sets the number
of rollout threads. `--phase search`, `--phase validate` and `--phase limits`
run individual stages. Reusing the same directory resumes the study and retains
measured episodes. A different directory creates an independent replication.

Reports are generated locally under `reports/`. To try an exported configuration,
add `--config path/to/best_config.json` to `run_mpc.py run`. Its `mpc` and `async`
sections override the corresponding command-line settings. The seed and initial
conditions remain controlled by the command line.

A larger search with one episode per configuration is also available:

```bash
python scripts/bounce_rl/mpc/optimize_mpc.py single --output runs/mpc_search/etude_large --configurations 500 --seconds 6 --seed 42
```

It tests distinct configurations with a fixed seed and no additional multiseed
validation. Duplicates are rejected before simulation. The directory contains
an updated `README.md`, `status.json`, `cases.csv` and `best_config.json`.
The status includes the number of completed configurations and an estimated
remaining time. A lock prevents two searches from using the same directory at once.
One successful episode does not establish a configuration's reliability.

Mean decision time can be calculated from existing reports without rerunning the search:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py timing --input runs/mpc_search/2026-12-18_large_single --watch 10
```

The command refreshes `decision_timing.json` and `decision_timings.csv` every
10 seconds. The CSV contains measurements for each configuration.
`mean_wall_ms_per_decision` measures elapsed wall-clock time per decision,
including cadence waits and excluding initial buffer preparation.
`mean_controller_action_ms` measures buffer retrieval and command submission.
`mean_replanning_compute_ms` measures computation of a new buffer in parallel.
Pure decision computation time excluding waits and simulation cannot be
reconstructed from older reports. The overall mean is weighted by executed decisions.

Explore results in the [MPC PCA notebook](../../../notebooks/bounce_rl/notebook_pca_mpc.ipynb).
`study_directory` selects the results directory. Cells display PCA, survival,
component loadings and decision timings. The notebook is self-contained and does
not import the control package. Figure and coordinate exports are optional
and controlled by `export_results`.

## Benchmarking planner changes

Archive the reference `mpc.py` and `async_mpc.py` together before changing the planner.
Use a saved six-second episode report containing motor targets and planning configuration:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py benchmark --report runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/report.json --baseline runs/mpc_speed_benchmark/baseline/mpc.py --output runs/mpc_speed_benchmark/comparison.json --samples 24 --repeats 5 --execution --episodes
```

The planner benchmark reconstructs recorded states and interleaves alternatives
with identical states, warmstarts, initial guesses and random seeds. It reports
median and 95th-percentile latency, checks plan equivalence, and compares cost
vectorization, interpolation, reusable buffers, 1/2/4 threads and 16/24/32 candidates.
Warmup, rendering and process startup are excluded from planner timing.

`--execution` separately replays the same commands with and without observation
rendering and flushed file logging, checking that physics and bounce counts match.
`--episodes` runs one asynchronous episode per alternative and records survival,
bounces, real-time factor, late plans and buffer exhaustion. This single episode
does not estimate reliability. All alternatives run sequentially.

## Camera-driven closed-loop comparison

The runner can use the orange ball's estimated position and velocity from the
external RGB camera instead of the true ball state:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run --headless --start-ready --ball-position 0.38 0 0.7 --steps 150 --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --state-source vision --vision-filter raw --report runs/vision_episode/report.json
```

`--vision-width 1280 --vision-height 720` selects HD, the default. `--vision-filter`
accepts `raw` (successive image-position differences) or `kalman` (causal ballistic
filter). Unknown initial velocity uses a zero prior. Detections may be propagated
ballistically for at most 120 ms before stopping with `vision_tracking_lost`.
No exact-state fallback is used.

Run the four sequential comparisons with the same configuration, seed and release:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py vision-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/vision_mpc_comparison/new_comparison --seconds 6 --seed 42
```

Add `--width 1920 --height 1080` for Full HD instead of the default 1280 × 720.
Resolution changes are recorded in the comparison metadata and forwarded to each
camera-driven case. Use a new output directory for each comparison.

For synchronized stereo triangulation, add the second fixed camera:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py vision-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/vision_mpc_comparison/new_stereo --seconds 6 --seed 42 --width 1920 --height 1080 --cameras overview_cam overview_cam_2
```

The runner's equivalent option is `--vision-cameras overview_cam overview_cam_2`.
Each camera supplies a detected RGB center. Calibrated projection matrices
triangulate the position, with a 3-pixel reprojection consistency check. Both
rendered images use the same simulation timestamp. This assumes synchronized
and accurately calibrated cameras. The second camera is at `(1.1, 1.3, 0.95)` m,
mirrored across Y from the first camera at `(1.1, -1.3, 0.95)` m.

The cases are exact state without a camera, exact ball state with camera and
estimation overhead (`oracle-camera`), raw vision and Kalman vision. The matched
oracle and vision cases use private planner data with identical assumptions:
exact robot joint feedback, known controls/calibration, unknown ball spin set to
zero, and no imported simulator solver warmstarts. Only linear ball position and
velocity supplied to the MPC differ. True ball state is read only for oracle
inputs and diagnostic scoring, never by vision estimation.

Results include actual survival, bounce streaks, estimation errors, camera costs,
late plans, tracking losses and real-time factors. Each case runs once, which is
not a reliability estimate. `--sync` uses synchronous planning to remove asynchronous
handoff timing as a confounder, while retaining the same configuration.

This is a simulation experiment, not full sim2real: images are noiseless snapshots
at the current simulation time and physics pauses during rendering/processing.
Slow real-time factors do not validate physical deadlines. Camera exposure,
delivery latency and noisy motor feedback are not emulated.

## Hybrid observer comparison

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py hybrid-compare --config reports/trajectory_optimization/presets/selected_1/config.json --output runs/hybrid_mpc_comparison/new_closed_loop --seconds 10 --seed 84
```

This compares `trajectory` (eight measurements, 2 mm history reset) with `hybrid`
using the same MPC configuration, initial state and seed, two Full HD cameras
and no robust search. Cases run sequentially, once each, with source snapshots.
`--hybrid-config` optionally supplies the observer settings JSON. The default
observer parameters are not tuned from benchmark outcomes.

To enable the observer for a normal run, use `--vision-filter hybrid` and
`--vision-cameras overview_cam overview_cam_2`. Reports include state covariance,
raw measured position/covariance, hypothesis diagnostics, estimation times and
robot-kinematics timing. Truth is read afterwards for diagnostic errors only.

The same recorded stereo observations can then compare estimator accuracy and
paired MPC worker times, without rendering or new closed-loop episodes:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py hybrid-compare --config reports/trajectory_optimization/presets/selected_1/config.json --output runs/hybrid_mpc_comparison/new_timing --timing-only --timing-report runs/hybrid_mpc_comparison/closed_loop/trajectory/report.json --samples 12 --repeats 3
```

The reference must contain original measurements from the `trajectory` stereo
baseline. Robot feedback is reconstructed from recorded commands and camera
estimates replace ball state before planning. Early failure partway through a
control interval is replayed with its actual recorded substep count.
The offline report includes marginal two-sigma coverage, which is an empirical
diagnostic and not a joint probabilistic guarantee. Live observer timing includes
covariance calculation, and its total includes robot forward kinematics. Offline
filter timing excludes both triangulation and robot forward kinematics.

## Trajectory and interception parameter optimization

```bash
python scripts/bounce_rl/mpc/optimize_mpc.py trajectory --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --calibration-report runs/vision_mpc_comparison_stereo/sync/vision_raw/report.json --output runs/trajectory_optimization/search_001 --trials 12 --search-seconds 3 --benchmark-seconds 6 --seed 42 --benchmark-seed 84 --top 2
```

The calibration stage evaluates 42 causal estimator settings: history windows
2, 3, 4, 6, 8 and 10, and reset thresholds from 2 to 40 mm. It ranks average
velocity error plus 0.1 times its p95 plus a small position-error term. Recorded
true state is used only for offline error scoring. Five estimator choices,
including the previous defaults and distinct promising windows, enter live search.

Sequential Optuna TPE trials vary estimator choice and interception position,
normal and velocity weights. Trials use one asynchronous episode per unique
configuration, two Full HD cameras, RGB-only ball estimation and no robust search.
Survival is the objective, with streak and bounce count as tie breakers.
Duplicate trials are pruned without running an additional episode.

The selected configurations are frozen before benchmarking. They are compared
against raw MPC and the previous trajectory defaults on a longer episode using
a different candidate-generation seed. There is one benchmark episode per
configuration. This is a separate-seed check, not a statistical reliability test
or a test of different initial ball conditions. Selection must use search results,
not the benchmark scores. A capped search episode can favor short-term solutions.

The output contains `protocol.json`, `estimator_grid.json`, `study.sqlite3`,
`cases.json`, `selected.json`, `results.json`, `progress.json`, source snapshots,
and each episode's configuration, full report and log. Re-running the exact same
command resumes the study and reuses completed episodes. It refuses to resume if
the protocol or snapshotted source changed. Do not edit source during a search.

Monitor from PowerShell without importing the training libraries:

```powershell
Get-Content runs/trajectory_optimization/search_001/progress.json
```

To use a selected configuration, pass the saved episode `config.json` to
`run_mpc.py run`, together with `--vision-filter trajectory`, its recorded
`--vision-history-window` and `--vision-reset-threshold` values. Camera estimator
settings are recorded separately from the MPC JSON, so all three are required.

## Trajectory estimation and interception comparison

Run the nominal asynchronous planner with stereo history estimation:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run --headless --start-ready --state-source vision --vision-filter trajectory --vision-cameras overview_cam overview_cam_2 --vision-width 1920 --vision-height 1080 --config path/to/config.json --report runs/history_episode.json
```

Set `mpc.rendezvous_weight=500.0` and `mpc.robust=null` in the configuration to
enable the explicit interception cost. Its normal and velocity weights default
to 10 and 1. Keep `rendezvous_weight=0` to test estimation alone.

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py trajectory-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/trajectory_mpc_comparison/new_closed_loop --seconds 6 --seed 42
```

This compares raw estimation, history alone and history plus interception, with
robust search disabled and unchanged CEM population, horizon and iterations.
Every variant runs once with two Full HD cameras, and source snapshots are saved.
Reports include measured errors, bounces, survival, worker and camera costs.

For causal estimation accuracy on the same recorded raw stereo positions and
interleaved worker timings (12 robot states, 3 rounds, fixed two-step prefix):

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py trajectory-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/trajectory_mpc_comparison/new_timing --timing-only --timing-report runs/vision_mpc_comparison_stereo/sync/vision_raw/report.json --samples 12 --repeats 3
```

Worker timing excludes camera rendering, startup and IPC. Ground truth in the
recorded report is used only for error scoring and reconstructing ideal robot
feedback, then ball inputs are replaced with camera estimates. Asynchronous
handoffs depend on computation timing and ideal simulation cameras pause physics.

## Robust search comparison

Compare nominal, robust and equal-rollout-budget nominal search, using asynchronous
control, two Full HD cameras and raw stereo estimates throughout:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py robust-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/robust_mpc_comparison/new_comparison --seconds 6 --seed 42
```

The comparison runs one episode per variant sequentially and saves each configuration,
raw report, log and source snapshot. It measures valid bounces, streaks, survival,
replanning/worker latency, lead times, late plans and buffer exhaustion. A larger
nominal population matches the robust variant's trajectory count at both bootstrap
and replanning, which does not guarantee identical wall time.

`--robust-config path/to/settings.json` overrides the
[robust search settings](../../../src/so101_robotic_learning/bounce_rl/mpc/README.md#optional-robust-sequence-optimization).
The file contains only the robust settings object, not the full MPC configuration.
Default scales are initial stress assumptions and have no robustness guarantee.
The normal runner remains nominal unless its JSON `mpc.robust` setting is supplied.
By default `shortlist=null`, so all sequences are scored robustly in every CEM
generation (`robust_population` in reports). Set `shortlist=8` explicitly to
reproduce the previous two-stage comparison (`robust_two_stage`). Historical
measurements of the two-stage mode do not describe the new full-population mode.

For interleaved worker timing on identical stereo-estimated states, without rendering:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py robust-compare --config runs/mpc_search/2026-12-18_large_single/episodes/0adfb76a66714d58/config.json --output runs/robust_mpc_comparison/new_timing --timing-only --timing-report runs/vision_mpc_comparison_stereo/sync/vision_raw/report.json --samples 12 --repeats 3
```

This benchmark reconstructs robot feedback, replaces the ball with saved vision
estimates and forecasts the same two-step committed prefix for every alternative.
Warmup, rendering, process startup, IPC and sleeps are excluded. Supplying
`--reference-planner path/to/archived/mpc.py` also checks that disabled robust search
preserves the prior nominal planner's commands and costs.

## Covariance-aware impact comparison

### Parameter optimization

```bash
python scripts/bounce_rl/mpc/optimize_mpc.py covariance --config path/to/config.json --output runs/covariance_optimization --trials 16 --search-seconds 6 --benchmark-seconds 10 --seed 42 --benchmark-seed 84 --top 2
```

This sequential TPE search varies only the impact-cost weight (1–2000, log),
uncertainty multiplier (1–3), edge margin (0–10 mm), and assumed acceleration
error (0.02–0.5 m/s², log). Paddle radius, position/timing noise, measured observer
settings, CEM parameters, scene and cameras remain fixed. The acceleration scale
affects the cost forecast and committed-prefix covariance prediction, not the
camera observer. These are control-cost tuning assumptions, not a sensor-noise
calibration or a demonstrated safety bound.

There is one episode per configuration during search. Full-duration survival is
ranked first, then survival time, streak and bounce count. The two finalists are
selected before the benchmark, which uses a distinct seed and compares them to
nominal MPC and the initial covariance-cost settings. A duplicate finalist/control
configuration shares one benchmark episode, with its names saved as aliases.
The longer benchmark is still one episode per distinct configuration, so its
results are exploratory rather than a reliability estimate.

An optional `--hybrid-config hybrid.json` fixes the same observer for every case.
`progress.json` shows the running phase/configuration, `cases.json` contains
completed episodes, and `presets/selected_1/config.json` and `selected_2/config.json`
contain the finalists. `results.json` contains their final benchmark metrics.
Optuna state, source snapshots and the protocol are saved. Repeating the same
command resumes completed cases. Changed sources/protocol require a new output
directory. A stale `.run.lock` after a forced process kill must be inspected
before resuming to avoid concurrent experiments.

In PowerShell, inspect progress with:

```powershell
Get-Content runs/covariance_optimization/progress.json
```

### Fixed-configuration comparison

Compare nominal and covariance-aware costs with the same hybrid observer, two
Full HD cameras and asynchronous control. Each variant runs once, with a
10-second simulation limit by default:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py covariance-compare --config path/to/config.json --output runs/covariance_comparison --seconds 10 --seed 84
```

Optional `--risk-config risk.json` overrides the
[impact margin settings](../../../src/so101_robotic_learning/bounce_rl/mpc/README.md#optional-covariance-aware-impact-margin).
The JSON contains only the `impact_risk` object. `--hybrid-config hybrid.json`
sets the same observer settings for both variants. Reports, configuration and
source snapshots are saved for both episodes. The normal runner keeps this
cost disabled unless `mpc.impact_risk` is explicitly supplied.

For paired timing on identical saved hybrid means and covariance, using a
two-step committed prefix, 12 states and 3 repetitions per state:

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py covariance-compare --config path/to/config.json --output runs/covariance_timing --timing-only --timing-report path/to/hybrid/report.json --samples 12 --repeats 3
```

This timing excludes rendering, estimation, startup and IPC. The covariance
forecast and candidate cost are included. One closed-loop episode does not
establish a reliability improvement, and the first tested settings regressed.

## Checkerboard versus exact camera geometry

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py calibration-compare --config path/to/config.json --camera-calibration reports/camera_calibration/calibration.json --output runs/camera_calibration_mpc/new_comparison --seconds 10 --seed 84
```

Both variants estimate ball position and velocity from RGB. Only the camera
geometry changes: MuJoCo extrinsics versus poses estimated from the checkerboard.
The same hybrid observer and MPC cost are retained, including any optional
impact margin in the supplied configuration. `--hybrid-config` sets observer
parameters for both variants. Each variant runs once, sequentially.

The output also contains `common_observations.json`, which reconstructs the ball
from identical saved pixels and encoder feedback with both camera geometries.
This isolates calibration error from the different closed-loop trajectories.
See [calibration assumptions and conventions](../../../src/so101_robotic_learning/bounce_rl/calibration/README.md).

For a single vision run, add `--camera-calibration path/to/calibration.json` to
`run_mpc.py run`, together with `--state-source vision` and two `--vision-cameras`.
Without this flag, the existing exact-camera geometry is retained.

## Independent camera rate: 25 Hz versus 120 Hz

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py camera-rate-compare --config path/to/config.json --camera-calibration reports/camera_calibration/calibration.json --output runs/camera_rate_comparison/new_comparison --seconds 10 --seed 84
```

Both cases use the same checkerboard geometry, hybrid observer, Full HD stereo
images and MPC settings. `--hybrid-config` optionally fixes observer settings.
Each case runs once, sequentially. The baseline uses 25 Hz camera sampling and
the alternative requests 120 Hz. Both use the configuration's native control
rate, defaulting to 25 Hz with 500 Hz physics. Control rate and planning horizon
are identical between variants. A native 60 Hz preset uses 600 Hz physics.

For a single run, pass `--camera-hz 120` to `run_mpc.py run`, with
`--state-source vision --vision-filter hybrid --vision-cameras overview_cam overview_cam_2`.
Without this flag, the existing capture-at-control-step behavior is retained.

Images are rendered on the first 2 ms physics tick at or after each camera
deadline. At 120 Hz, actual gaps alternate between 8 and 10 ms, with less than
2 ms scheduling delay. Both cameras observe the same simulated instant, with
physics paused while they render. These are simulated sensor timestamps, not
an assertion that the computer renders 120 stereo pairs per wall-clock second.

The observer updates at every camera capture. If a control tick falls between
images, the hybrid observer predicts forward using robot encoder feedback,
without generating an additional image. The next camera update remains at its
scheduled timestamp. `camera_records` contains actual image observations and
`perception_records` contains the state estimates supplied at control ticks.

The existing 120 ms accepted-measurement age limit remains active. A camera
failure during a control interval is logged with its actual physics timestamp.
The current held command finishes that interval, then execution stops before
another command is issued. `camera_failure.time_s` identifies detection of the
failure, while task duration can be up to one control interval later. Physical terminations
still stop immediately at the physics substep.

Reports include simulated and wall-clock capture rates, sample intervals,
camera/control estimation errors, planning costs, bounces and stop causes.
Wall-clock camera rate excludes the initial setup/bootstrap image. The sampler
adds no simulated exposure delay, rolling shutter or motion blur. Observer
parameters are held fixed, not retuned for the faster update rate.

## 60 Hz control

Add `--control-hz 60` to a normal `run_mpc.py run` command. Camera rate remains
independent, so use `--camera-hz 120` for two camera updates per control interval.
The exact clocks are 600 Hz physics, ten substeps per command and five substeps
per camera frame. This changes the physics timestep from 2 ms to 1.667 ms.

The runner preserves the configuration's physical lookahead as closely as an
integer horizon allows. An old 25 Hz configuration with eight horizon steps
(0.32 s) becomes nineteen steps at 60 Hz (0.316667 s). Fifteen steps at 25 Hz
(0.6 s) become thirty-six. `--horizon-seconds 0.32` supplies an explicit duration.
Rates of joint-target change remain expressed in radians per second.

Old configuration files are assumed to describe 25 Hz steps. To save a native
60 Hz configuration without rescaling its horizon again, include:

```json
{
  "timing": {"control_hz": 60},
  "mpc": {"horizon": 19},
  "async": {"replan_iterations": 1, "replan_population": 32}
}
```

`--control-hz` overrides the file's native rate while retaining its lookahead.
Without an override, the file's rate is used. Without a `timing` section or flag,
the existing 25 Hz behavior is retained. `--steps` counts commands, so 600 steps
now represent ten simulated seconds. Episode/replay tools use recorded timestep
and substep metadata rather than assuming a 2 ms physics step.

This changes command execution frequency. Sequence optimization stays
asynchronous and is not guaranteed to finish sixty plans per wall-clock second.
Full HD camera processing still limits real-time performance. Increasing the
rate alone does not demonstrate improved stability and requires separate
performance validation with the new physics timestep.

[Back to scripts](../README.md)
