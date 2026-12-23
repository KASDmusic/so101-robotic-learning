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
`overview_cam` and `overview_cam_2` are at approximately `(0.323, -0.382, 0.95)`
and `(0.323, 0.382, 0.95)` m. Each is 0.50 m from the robot base in the XY plane,
with height unchanged at 0.95 m. Their baseline is about 0.763 m and the vertical
field of view remains 55°. Both look toward `(0.22, 0, 0.52)` m to cover the arm
and juggling region. Calibration is read from the current scene at initialization.

The RGB detector accepts apparent sphere sizes corresponding to optical depths
between 0.15 and 3 m (`MonocularBallTracker.depth_range`). The nearer limit supports
these close cameras, whose distance to the ball can be less than 0.50 m. Blob
selection still uses only RGB foreground/color/shape and image history.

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

## Hybrid flight/impact observer with uncertainty

`--vision-filter hybrid` enables a stereo Gaussian-sum observer with state
`[position, velocity]` and a 6 by 6 covariance. It needs both fixed cameras and
the paddle pose, linear velocity and angular velocity from robot encoders.
`PaddleKinematics` computes these on private MuJoCo data, copying only robot
joint coordinates and velocities. It reads no ball state, true contact labels
or live paddle-state fields. The runner passes its output to `sensor.capture`.

Each observation interval compares free flight with up to three impact-time
hypotheses. A moving-plane model reflects relative velocity with uncertain
restitution. Camera likelihoods weight and correct the hypotheses, and the
observer moment-matches their means and covariances. Between-hypothesis variance
is retained. Numerical sensitivities recompute contact time when perturbing the
state, with extra covariance for restitution, plane height and impact velocity.
This approximate hybrid Gaussian filter is not a certified Salted Kalman Filter.
Mode probability refers to a possible impact during the observation interval,
and is distinct from the task's validated bounce count.

Missing or rejected observations advance the model without a measurement update.
The 120 ms limit is measured since the last accepted observation. A normalized
innovation gate rejects measurements incompatible with all hypotheses. No reset
to zero velocity is performed at an inferred impact. The zero initial velocity
prior is used only at initialization, with nonzero uncertainty.

`HybridConfig` defaults are initial engineering assumptions, frozen before the
comparison. `--hybrid-config path/to/settings.json` overrides its fields:

```json
{
  "acceleration_std": 0.5,
  "observation_floor": 0.001,
  "initial_velocity_std": 0.5,
  "restitution": 0.85,
  "restitution_std": 0.15,
  "plane_std": 0.003,
  "impact_velocity_std": 0.2,
  "paddle_radius": 0.09,
  "contact_band": 0.01,
  "innovation_gate": 25.0
}
```

Distances are in meters, velocities in m/s and acceleration in m/s squared.
The gate is a squared Mahalanobis distance, not a distance in millimeters.
The history-window/reset-threshold options apply to the `trajectory` baseline,
not to the recursive hybrid observer. The plane and circular face are approximations
of the mesh, and tangential friction and spin are not estimated.

`BallEstimate.covariance` exports the state covariance. Stereo estimates also
expose original measured position and covariance, observer timing and diagnostic
mode probabilities. Reports save these separately from simulator truth. The MPC
still consumes the estimated mean with its existing cost. Covariance affects
observer updates and is logged, without adding stochastic constraints to the MPC.
Confidence estimates require validation and calibration on real sensors.

## Camera and control clocks

The MPC runner's optional `--camera-hz` flag samples hybrid stereo observations
at physics substeps, independently of the selected control rate. `CameraClock` schedules the
first available physics state on or after each frame deadline. At 500 Hz physics,
120 Hz images have 8/10 ms intervals rather than perfectly uniform 8.333 ms gaps.
With `--control-hz 60`, physics runs at 600 Hz, so 120 Hz images are uniformly
spaced at 8.333 ms and each control tick coincides with every second image.
`StereoBallSensor.predict_to` propagates the observer to an intervening control
tick without rendering. Image and control timestamps are logged separately.
See the [camera-rate benchmark](../../../../scripts/bounce_rl/mpc/README.md#independent-camera-rate-25-hz-versus-120-hz).

[Back to Bounce RL](../README.md)
