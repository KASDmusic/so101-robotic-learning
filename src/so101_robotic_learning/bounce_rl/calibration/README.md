# Camera extrinsic calibration

Estimate fixed-camera **position and orientation** from RGB views of a metric
checkerboard. Compare the result to MuJoCo only after estimation. This module
does not change the cameras or the calibration used by existing MPC/RL runs.

## Run the simulation experiment

From the repository root, in the project environment:

```bash
python -m so101_robotic_learning.bounce_rl.calibration --output reports/camera_calibration --width 1280 --height 720
```

Use a new output directory for another experiment. By default, both
`overview_cam` and `overview_cam_2` observe six known checkerboard poses.
The original robot scene is augmented **in memory**, with a noncolliding mocap
board. No physics integration or training takes place. The calibration-only
scene hides the ball so it cannot cover corners. The original XML stays intact.

The default board has **7 × 5 internal corners**, thus **8 × 6 squares**, each
**30 mm** wide. It has a white border and a small blue orientation marker.
The marker is outside the negative-X/negative-Y corner, resolving reversal of a
symmetric checkerboard. Both cameras view its printed +Z face. In a front view
with +X right and +Y up, the marker is near the lower-left corner.

## Assumptions

The estimator needs these known inputs:

- Square size and corner counts.
- Board origin and orientation in the desired world/robot frame for each image.
- Camera intrinsic matrix, image dimensions and lens-distortion coefficients.

By default, the simulation's known vertical field of view supplies ideal
intrinsics, with zero distortion and integer-pixel principal point
`((width - 1)/2, (height - 1)/2)`. **No camera position, camera rotation, depth,
segmentation or simulator corner projections enter estimation.** RGB detection,
the specified board poses and intrinsics are sufficient inputs.

This is extrinsic calibration, not simultaneous estimation of unknown focal
length and distortion. If the board pose is unknown, its dimensions alone give
a camera pose relative to the board, not an absolute pose in robot coordinates.
Real-world absolute calibration therefore requires a measured board placement
or a surveyed board fixture in the robot frame.

## Method

1. Render each camera at each prescribed board pose.
2. Detect the internal corners with OpenCV `findChessboardCornersSB`.
3. Detect the blue marker from RGB. Test corner-order alternatives with planar
   PnP, resolving orientation from marker reprojection and positive depth.
4. Transform detected board corners into the known world frame.
5. Estimate one fixed world-to-camera transform from all usable views with
   PnP/RANSAC, then refine the inlier correspondences with Levenberg–Marquardt.
6. Only then read MuJoCo camera poses and calculate comparison errors.

Missing boards, missing/ambiguous markers and poor reprojections are rejected.
At least three usable views and 80% inlier correspondences are required. The
default six poses vary board translation and tilt to reduce planar ambiguity.
This pipeline assumes a fixed camera during the capture series. Cameras attached
to the moving gripper are deliberately rejected by the simulation command.

## Outputs and conventions

The output directory contains:

```text
calibration.json                 Estimated poses, reference poses and errors
board_poses.json                 Known board origins and rotations
calibration_scene.xml            Temporary scene with the first board pose
overview_cam/view_00.png         Raw RGB, repeated for each view/camera
overview_cam/view_00_detected.png Detected corners and reprojected board axes
```

The exported scene has absolute local mesh paths, so it remains loadable from
the output directory on the same machine. The blue marker, rather than a
ground-truth corner annotation, supplies board orientation.

`calibration.json` includes estimated camera XYZ in world meters, the
camera-to-world MuJoCo rotation, extrinsic XYZ Euler angles in degrees, a
`[w,x,y,z]` quaternion, and the OpenCV world-to-camera rotation/translation.

OpenCV camera axes are right/down/forward. MuJoCo camera axes are right/up/back.
The conversion is `diag(1,-1,-1)`. Euler angles describe the camera-to-world
MuJoCo rotation using SciPy's lowercase `xyz` convention. Angular error is the
geodesic SO(3) angle between rotation matrices, not a component-wise Euler
subtraction. Position error is the Euclidean camera-center distance in mm.
Reprojection RMSE and maximum error are in pixels.

## Custom geometry, board poses and real intrinsics

```bash
python -m so101_robotic_learning.bounce_rl.calibration --output reports/calibration_custom --columns 7 --rows 5 --square-size 0.03 --poses poses.json --intrinsics intrinsics.json
```

`poses.json` contains at least three entries. Centers refer to the geometric
center of the checkerboard, not the first internal corner:

```json
[
  {"center_m": [0.27, 0, 0.50], "angles_xyz_deg": [0, 0, 0]},
  {"center_m": [0.26, -0.02, 0.52], "angles_xyz_deg": [12, -10, 8]},
  {"center_m": [0.28, 0.02, 0.48], "angles_xyz_deg": [-12, 10, -8]}
]
```

`intrinsics.json` maps each camera name to `matrix`, `width`, `height` and optional
`distortion`. Intrinsics must match the capture resolution. This option changes
the estimator inputs, not the MuJoCo optical model. Supplying real lens
distortion to ideal, undistorted simulation images is therefore inappropriate.

For real RGB images, use the simulator-independent API directly:

```python
from so101_robotic_learning.bounce_rl.calibration import (
    BoardSpec, BoardPose, CameraIntrinsics, estimate_camera,
)

board = BoardSpec(columns=7, rows=5, square_size=0.03)
optics = CameraIntrinsics(K, width=1280, height=720, distortion=dist_coeffs)
# rgb is uint8 RGB. Poses come from measured placements, not camera truth.
views = [(rgb, BoardPose.from_center(board, center_m, angles_xyz_deg))
         for rgb, center_m, angles_xyz_deg in measured_views]
pose, diagnostics = estimate_camera(views, board, optics)
print(pose.position, pose.as_dict()["euler_xyz_deg"])
```

## Use estimated poses for vision MPC

The runner accepts `--camera-calibration path/to/calibration.json`. It reads only
the `estimated` poses and intrinsics from that report, never `mujoco_reference`.
Both camera translations and rotations replace the exact geometry used for
triangulation. Camera rendering and robot physics remain in their original scene.

```bash
python scripts/bounce_rl/mpc/analyze_mpc.py calibration-compare --config reports/covariance_optimization/presets/selected_1/config.json --camera-calibration reports/camera_calibration/calibration.json --output runs/camera_calibration_mpc/new_comparison --seconds 10 --seed 84 --hybrid-config reports/hybrid_mpc_comparison/hybrid_config.json
```

This runs one episode with exact camera geometry and one with checkerboard
geometry. Both controllers use RGB-derived ball state with the same hybrid
observer, cost and initial state. It then reprocesses the reference's identical
image centers and encoder feedback with both geometries, isolating reconstruction
error from closed-loop trajectory/timing differences. `comparison.json` contains
live metrics and `common_observations.json` contains that paired perception test.

Intrinsic matrices scale with resolution using pixel-center coordinates. The
simulation runner requires the same aspect ratio, so the 1280 × 720 calibration
can be used at 1920 × 1080. Lens distortion is supported in triangulation, but
the simulator's ideal images should use zero distortion.

Reports record the exact input camera poses/matrices, calibration source and raw
stereo centers before geometric/filter acceptance. The paired test verifies that
the exact-geometry observer reproduces the recorded estimates. Calibration poses
are treated as fixed point estimates. Their uncertainty is not propagated to the
hybrid observer or MPC margin. Predicted-position errors refer to the hybrid
observer prior, not the whole MPC horizon.

## Validation

The 1280 × 720, six-view experiment in the current ideal scene gives:

| Camera | Center error | Orientation error | Reprojection RMSE |
|---|---:|---:|---:|
| `overview_cam` | 0.289 mm | 0.0282° | 0.087 px |
| `overview_cam_2` | 0.512 mm | 0.0495° | 0.110 px |

Both cameras use all six views and 210 corners. This checks simulation geometry,
not real-camera accuracy. Noise, blur, board flatness, lens distortion and errors
in the measured board pose can increase error in reality.

```bash
python -m unittest tests.calibration.test_camera -v
```

Tests cover camera conventions, marker disambiguation after a 180° camera roll,
missing detections, known-frame changes, joint multiview fitting and temporary
scene export. The frame-change test keeps observations identical and transforms
the known board poses, verifying the estimated camera follows that frame change.

[Back to Bounce RL](../README.md)
