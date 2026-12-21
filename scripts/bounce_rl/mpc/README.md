# MPC scripts

A controller without neural network training. See [how the MPC works](../../../src/so101_robotic_learning/bounce_rl/mpc/README.md).
Run all commands from the repository root.

MPC tools are grouped into three scripts:

| Script | Subcommands |
|---|---|
| `run_mpc.py` | `run` to control the robot, `replay` to render a saved report as a GIF |
| `optimize_mpc.py` | `single` for one episode per configuration, `multi` for search with repeated validation |
| `analyze_mpc.py` | `summary` for the report after validation, `timing` for decision timings |

Add `--help` after a script or subcommand to display its options.

From the repository root:

```bash
python scripts/bounce_rl/mpc/run_mpc.py run
```

The MuJoCo viewer opens. The script stops at the first episode termination.
Asynchronous mode is the default: after an initial calculation while the robot
is stationary, the arm executes timestamped commands from a buffer while a separate
process prepares the next one. The simulation targets one decision every 40 ms
of wall-clock time.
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

[Back to scripts](../README.md)
