# Camera-based ball state estimation

`monocular.py` supplies the RGB estimator shared by the offline tracking notebook
and camera-driven MPC. It assumes an orange sphere of known diameter (4 cm), a
fixed calibrated external camera and an empty-ball background captured before release.

- `MonocularBallTracker` detects orange foreground components with a fixed HSV
  mask and shape constraints. Apparent diameter supplies depth through `Z = f D / d`.
  The detector receives RGB pixels and calibration only.
- `BallisticFilter` estimates position and velocity causally with gravity and
  acceleration process noise. It has no true-state or bounce-event inputs.
- `ExternalBallSensor` renders a simulated HD camera and emits raw or filtered
  estimates. The initial velocity prior is zero. Missing detections are predicted
  for at most 120 ms before raising `TrackingLostError`.
- `EstimatedBallState` constructs private MuJoCo data from robot joint feedback,
  known actuator commands and the estimated ball position/velocity. Actual ball
  coordinates, angular motion and solver caches are not copied from the environment.

Raw velocity is a finite difference over the previous measurement interval. It
is not an instantaneous velocity measurement, especially when an impact occurs
inside that interval. The ballistic filter can also lag after impacts.

## Stereo option

`stereo.py` adds `StereoCalibration` and `StereoBallSensor`. The two fixed cameras
`overview_cam` and `overview_cam_2` are at `(1.1, -1.3, 0.95)` and `(1.1, 1.3, 0.95)` m,
with a 2.6 m baseline and 55° vertical field of view. The camera axes are mirrored
to observe the same juggling region.

Both orange-ball detectors run on RGB images at the same simulation timestamp.
OpenCV triangulation uses their image centers and calibrated projection matrices,
rather than apparent diameter for depth. Observations behind a camera or with
reprojection error above 3 pixels are rejected. Kalman position covariance is
propagated from an assumed 0.5-pixel center uncertainty through the triangulation
Jacobian. Velocity estimation and the 120 ms missing-observation policy remain
the same as in the monocular comparison.

The stereo tests recover known synthetic 3D points from their projections and
check that the sensor can operate on a timestamp-only rendering proxy, with no
access to actual ball coordinates or velocity.

The current comparison assumes exact robot joint feedback and camera calibration,
no distortion, no motion blur and no camera delivery latency. Rendering and image
processing pause simulation physics. It is not a real-robot camera implementation.

See the [offline accuracy notebook](../../../../notebooks/bounce_rl/notebook_monocular_ball_tracking.ipynb)
and the [closed-loop comparison commands](../../../../scripts/bounce_rl/mpc/README.md#camera-driven-closed-loop-comparison).

The [perception tests](../../../../tests/perception/test_estimated_state.py) check
that poisoned true ball coordinates and warmstarts cannot leak into planner inputs,
and that missing observations never fall back to the simulator's true ball state.

## Ballistic history estimation

`--vision-filter trajectory` fits up to six timestamped measured positions with
known constant gravity. A least-squares line is fitted after subtracting the
gravity term. Position and velocity are evaluated at the latest timestamp,
avoiding the half-interval velocity lag of raw finite differences in free flight.
It is supported by both monocular and stereo sensors.

`--vision-history-window 6` controls the maximum sample count.
`--vision-reset-threshold 0.008` resets history when the prediction residual
exceeds 8 mm. This image-only heuristic can detect contacts, but also responds
to outliers and can miss weak contacts. It never uses simulator bounce labels.
After a reset one measurement starts a new flight with zero velocity prior,
and the next measurement recovers velocity with gravity compensation. The
120 ms missing-observation limit still applies, with ballistic extrapolation.

The estimator does not model drag or spin and cannot resolve an impact between
two measurements exactly. Thresholds require calibration with real camera noise.

[Back to Bounce RL](../README.md)
