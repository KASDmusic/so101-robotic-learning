"""Execute the MPC or replay a recorded command sequence as a GIF."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from so101_robotic_learning.bounce_rl.env.bounce_env import BounceEnv
from so101_robotic_learning.bounce_rl.env.bounce_events import BounceConfig
from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig, ShootingMPC, control_timing, retime_horizon
from so101_robotic_learning.bounce_rl.mpc.async_mpc import AsyncMPC


SO101_NOMINAL = {
    "shoulder_pan": 0., "shoulder_lift": -.8, "elbow_flex": .4,
    "wrist_flex": .4, "wrist_roll": -1.52, "gripper": 0.,
}


def configure_run(parser):
    parser.add_argument("--state-source", choices=("mujoco", "oracle-camera", "vision"), default="mujoco",
                        help="Exact state, camera-matched exact-ball control, or RGB-only estimated ball state.")
    parser.add_argument("--vision-filter", choices=("raw", "kalman", "trajectory", "hybrid"), default="raw")
    parser.add_argument("--hybrid-config", type=Path, help="Optional HybridConfig JSON settings, stereo only.")
    parser.add_argument("--camera-calibration", type=Path, help="Checkerboard calibration JSON, estimated poses only.")
    parser.add_argument("--camera-hz", type=float, help="Independent simulated camera rate, hybrid stereo only.")
    parser.add_argument("--control-hz", type=int, choices=(25, 60), help="Control rate, default taken from timing.control_hz or 25 Hz.")
    parser.add_argument("--horizon-seconds", type=float, help="Override physical lookahead, rounded to the closest control interval.")
    parser.add_argument("--vision-history-window", type=int, default=6)
    parser.add_argument("--vision-reset-threshold", type=float, default=.008,
                        help="Ballistic prediction residual that resets history, in meters.")
    parser.add_argument("--vision-width", type=int, default=1280)
    parser.add_argument("--vision-height", type=int, default=720)
    parser.add_argument("--vision-cameras", nargs="+", default=["overview_cam"],
                        help="One camera for apparent-size depth, or two cameras for stereo triangulation.")
    parser.add_argument("--observation-camera", action="store_true", help="Render the unused policy camera for timing comparisons.")
    parser.add_argument("--verbose-steps", action="store_true", help="Print diagnostics at every decision.")
    parser.add_argument("--xml", type=Path, default=ROOT / "assets/mjcf/so101_new_calib copy.xml")
    parser.add_argument("--headless", action="store_true", help="Run without the native viewer.")
    parser.add_argument("--sync", action="store_true", help="Use the original blocking MPC for comparison.")
    parser.add_argument("--planning-lead", type=float,
                        help="Future handoff delay in seconds. Default: estimate from planning duration.")
    parser.add_argument("--steps", type=int, default=100, help="Maximum real environment decisions.")
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--replan-iterations", type=int, default=1)
    parser.add_argument("--replan-population", type=int,
                        help="Async replanning candidates, default min(population, 32).")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-height", type=float, default=.8)
    parser.add_argument("--target-xy", type=float, nargs=2, default=(.38, 0.))
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--start-ready", action="store_true",
                        help="Start at the documented SO101 horizontal nominal pose instead of XML joint positions.")
    parser.add_argument("--ball-position", type=float, nargs=3,
                        help="Optional explicit initial world XYZ meters, instead of the XML ball position.")
    parser.add_argument("--gif", type=Path, help="Save a slow-motion GIF with planning times.")
    parser.add_argument("--report", type=Path, help="Write diagnostics and actual BounceTracker metrics as JSON.")
    parser.add_argument("--config", type=Path,
                        help="JSON with mpc/async settings and optional timing.control_hz.")


def run(args, parser):
    settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if not isinstance(settings, dict) or set(settings) - {"mpc", "async", "timing"}:
        parser.error("--config must contain only mpc, async and optional timing objects.")
    mpc_settings, async_settings = settings.get("mpc", {}), settings.get("async", {})
    timing_settings = settings.get("timing", {})
    if not isinstance(timing_settings, dict) or set(timing_settings) - {"control_hz"}:
        parser.error("timing accepts only control_hz")
    reference_control_hz = timing_settings.get("control_hz", 25)
    control_hz = reference_control_hz if args.control_hz is None else args.control_hz
    try:
        control_timing(reference_control_hz)
        physics_dt, frame_skip = control_timing(control_hz)
    except ValueError as error:
        parser.error(str(error))
    if (not isinstance(mpc_settings, dict) or not isinstance(async_settings, dict)
            or {"seed", "nominal_targets"}.intersection(mpc_settings)
            or set(async_settings) - {"planning_lead", "replan_iterations", "replan_population"}):
        parser.error("Invalid config objects. seed and nominal_targets are set by the script.")
    if args.steps < 1 or not np.isfinite(args.gravity) or args.gravity <= 0:
        parser.error("--steps and --gravity must be positive.")
    if args.vision_width < 1 or args.vision_height < 1:
        parser.error("Vision image dimensions must be positive.")
    if len(args.vision_cameras) not in (1, 2) or len(set(args.vision_cameras)) != len(args.vision_cameras):
        parser.error("Choose one or two distinct vision cameras.")
    if args.vision_filter == "hybrid" and len(args.vision_cameras) != 2:
        parser.error("Hybrid estimation currently requires two cameras")
    if args.camera_calibration is not None and (args.state_source != "vision" or len(args.vision_cameras) != 2):
        parser.error("--camera-calibration requires vision control with two cameras")
    if args.camera_hz is not None and (not np.isfinite(args.camera_hz) or not 0 < args.camera_hz <= 1 / physics_dt
            or args.state_source != "vision" or args.vision_filter != "hybrid" or len(args.vision_cameras) != 2):
        parser.error("--camera-hz requires hybrid stereo vision and a rate no faster than physics")
    if args.ball_position is not None and not np.isfinite(args.ball_position).all():
        parser.error("--ball-position must be finite.")
    if args.planning_lead is not None and (not np.isfinite(args.planning_lead) or args.planning_lead <= 0):
        parser.error("--planning-lead must be finite and positive.")

    env = None
    controller = None
    sensor = None
    try:
        env = BounceEnv(str(args.xml.resolve()), render_mode=None if args.headless else "human",
                        frame_skip=frame_skip, mujoco_step_periode=physics_dt,
                        max_episode_steps=args.steps, render_profile="train_fast",
                        video_camera_name="overview_cam", video_width=480, video_height=320,
                        record_video=args.gif is not None, log_step_timing=False,
                        render_observation_camera=args.observation_camera)
        env.reset(seed=args.seed)
        env.model.opt.gravity[:] = (0, 0, -args.gravity)
        names = [env.model.actuator(i).name for i in range(env.model.nu)]
        nominal = tuple(SO101_NOMINAL.get(name, float(env.data.ctrl[i])) for i, name in enumerate(names))
        if args.start_ready:
            if not set(names).issubset(SO101_NOMINAL):
                parser.error("--start-ready is defined only for the SO101 position actuators.")
            # Explicit alternative initial condition, never a controller action.
            for i, value in enumerate(nominal):
                joint = env.model.actuator_trnid[i, 0]
                env.data.qpos[env.model.jnt_qposadr[joint]] = value
                env.data.ctrl[i] = value
        if args.ball_position is not None:
            body = env.model.geom_bodyid[env.bounce_tracker.ball]
            joint = env.model.body_jntadr[body]
            if env.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                parser.error("--ball-position requires a free ball joint.")
            address = env.model.jnt_qposadr[joint]
            env.data.qpos[address:address + 3] = args.ball_position
        mujoco.mj_forward(env.model, env.data)
        env.bounce_tracker.reset(env.data)
        # Refresh the recording after any explicit initial-state override.
        env.pop_render_frames()
        env.pop_observation_frames()
        env.next_frame_time = 0.
        env._last_observation_time = None
        env._sync_human_viewer()
        config_values = dict(horizon=args.horizon, population=args.population, iterations=args.iterations,
                             threads=args.threads, target_height=args.target_height, target_xy=tuple(args.target_xy))
        config_values.update(mpc_settings)
        try:
            config_values["horizon"], requested_horizon_seconds = retime_horizon(
                config_values["horizon"], reference_control_hz, control_hz, args.horizon_seconds)
        except ValueError as error:
            parser.error(str(error))
        config_values.setdefault("elites", max(2, min(8, config_values["population"] // 4)))
        config_values.setdefault("knots", min(4, config_values["horizon"]))
        config = MPCConfig(**config_values, seed=args.seed, nominal_targets=nominal)
        if config.uses_covariance and (args.vision_filter != "hybrid" or args.state_source != "vision"):
            parser.error("Covariance impact cost requires --state-source vision --vision-filter hybrid")
        ball_joint = env.model.body_jntadr[env.bounce_tracker.ball_body]
        ball_dof = int(env.model.jnt_dofadr[ball_joint])
        perception_records = []
        last_estimate = None
        paddle_kinematics = None
        hybrid_settings = None
        initial_vision_seconds = 0.
        camera_records = []
        camera_clock = None
        camera_failure = None
        camera_attempts = 0
        if args.state_source != "mujoco":
            from so101_robotic_learning.bounce_rl.perception.monocular import (
                ExternalBallSensor, EstimatedBallState, TrackingLostError,
            )
            vision_started = time.perf_counter()
            if len(args.vision_cameras) == 1:
                sensor = ExternalBallSensor(env.model, env.data, camera_name=args.vision_cameras[0],
                                            width=args.vision_width, height=args.vision_height,
                                            method=args.vision_filter, history_window=args.vision_history_window,
                                            reset_threshold=args.vision_reset_threshold)
            else:
                from so101_robotic_learning.bounce_rl.perception.stereo import StereoBallSensor
                if args.vision_filter == "hybrid":
                    from so101_robotic_learning.bounce_rl.perception.hybrid import HybridConfig, PaddleKinematics
                    hybrid_settings = {} if args.hybrid_config is None else json.loads(args.hybrid_config.read_text(encoding="utf-8"))
                    hybrid_settings = asdict(HybridConfig(**hybrid_settings))
                    paddle_kinematics = PaddleKinematics(env.model, ball_joint, env.bounce_tracker.config.paddle_site)
                sensor = StereoBallSensor(env.model, env.data, camera_names=args.vision_cameras,
                                          width=args.vision_width, height=args.vision_height,
                                          method=args.vision_filter, history_window=args.vision_history_window,
                                          reset_threshold=args.vision_reset_threshold, hybrid_config=hybrid_settings,
                                          camera_calibration=args.camera_calibration)
            bridge = EstimatedBallState(env.model, ball_joint)
            last_estimate = (sensor.capture(env.data) if paddle_kinematics is None else
                             sensor.capture(env.data, paddle=paddle_kinematics.update(env.data)))
            initial_vision_seconds = time.perf_counter() - vision_started

        def acquire_estimate(predict=False):
            nonlocal last_estimate
            kinematics_started = time.perf_counter()
            paddle = None if paddle_kinematics is None else paddle_kinematics.update(env.data)
            kinematics_seconds = time.perf_counter() - kinematics_started if paddle is not None else 0.
            last_estimate = (sensor.predict_to(float(env.data.time), paddle) if predict else
                             sensor.capture(env.data) if paddle is None else sensor.capture(env.data, paddle=paddle))
            if paddle is not None:
                last_estimate = replace(last_estimate, diagnostics=dict(last_estimate.diagnostics,
                                       kinematics_seconds=kinematics_seconds,
                                       paddle={name: getattr(paddle, name).tolist() for name in vars(paddle)}))
            return last_estimate

        def estimate_record(estimate, zero_timing=False, actual_capture=True):
            # Simulator ball truth is read only after the estimate was produced.
            true_position = env.data.geom_xpos[env.bounce_tracker.ball].copy()
            true_velocity = env.data.qvel[ball_dof:ball_dof + 3].copy()
            return dict(time_s=estimate.time_s, measured=estimate.measured, age_s=estimate.age_s,
                estimation_seconds=0. if zero_timing else estimate.estimation_seconds,
                state_covariance=None if estimate.covariance is None else estimate.covariance.tolist(),
                measurement_position_m=None if estimate.measurement_position is None else estimate.measurement_position.tolist(),
                measurement_covariance=None if estimate.measurement_covariance is None else estimate.measurement_covariance.tolist(),
                hybrid_diagnostics=estimate.diagnostics,
                image_centers_px=getattr(sensor, "last_centers", None) if actual_capture else None,
                trajectory_diagnostics={key: estimate.detection[key] for key in ("history_samples", "trajectory_reset", "resets")
                    if estimate.detection is not None and key in estimate.detection},
                estimate_position_m=estimate.position.tolist(), estimate_velocity_m_s=estimate.velocity.tolist(),
                true_position_m=true_position.tolist(), true_velocity_m_s=true_velocity.tolist(),
                position_error_m=float(np.linalg.norm(estimate.position - true_position)),
                velocity_error_m_s=float(np.linalg.norm(estimate.velocity - true_velocity)),
                capture_seconds=0. if zero_timing else estimate.capture_seconds)

        def sample_camera(model, data):
            nonlocal camera_attempts, camera_failure
            if camera_failure is not None or not camera_clock.due(float(data.time)):
                return
            camera_attempts += 1
            started_capture = time.perf_counter()
            try:
                estimate = acquire_estimate()
            except TrackingLostError as error:
                # Preserve the completed physics/control step for exact replay.
                # Stop before issuing the next control command, never use stale state.
                camera_failure = dict(time_s=float(data.time), reason=str(error),
                                      capture_seconds=time.perf_counter() - started_capture)
                return
            camera_records.append(estimate_record(estimate))
            if len(camera_records) % 100 == 0:
                print(f"Camera sampling: {len(camera_records)} pairs at simulated t={data.time:.3f}s", flush=True)

        if args.camera_hz is not None:
            from so101_robotic_learning.bounce_rl.perception.sampling import CameraClock
            camera_clock = CameraClock(args.camera_hz, float(env.model.opt.timestep), float(env.data.time))
            camera_attempts = 1
            camera_records.append(estimate_record(acquire_estimate()))
            env.physics_step_callback = sample_camera

        def planner_state():
            if sensor is None:
                return env.data
            if camera_failure is not None:
                raise TrackingLostError(camera_failure["reason"])
            acquire_estimate(predict=camera_clock is not None)
            if args.state_source == "vision":
                # The only ball inputs here come from RGB estimation.
                position, velocity = last_estimate.position, last_estimate.velocity
            else:
                # Explicit oracle control, with the SAME rendering/estimation
                # overhead and private-state sanitization as the vision mode.
                position = env.data.geom_xpos[env.bounce_tracker.ball]
                velocity = env.data.qvel[ball_dof:ball_dof + 3]
            return bridge.update(env.data, position, velocity, float(env.data.time))

        bootstrap_seconds = 0.
        if args.sync:
            controller = ShootingMPC(env.model, env.frame_skip, config, env.bounce_tracker.config)
        else:
            async_values = dict(planning_lead=args.planning_lead, replan_iterations=args.replan_iterations,
                                replan_population=args.replan_population)
            async_values.update(async_settings)
            controller = AsyncMPC(env.model, env.frame_skip, config, env.bounce_tracker.config, **async_values)
            print("Preparing the first MPC buffer (simulation paused)...", flush=True)
            bootstrap_started = time.perf_counter()
            initial_data = planner_state()
            if config.uses_covariance:
                controller.reset(initial_data, covariance=last_estimate.covariance)
            else:
                controller.reset(initial_data)
            bootstrap_seconds = time.perf_counter() - bootstrap_started
            print("Buffer ready. Physics and planning now run concurrently.", flush=True)
        records, frames = [], []
        started = time.perf_counter()
        sim_started = float(env.data.time)
        info = {"task_metrics": env._task_metrics()}
        stop_reason = None
        for step in range(args.steps):
            if env.viewer is not None and not env.viewer.is_running():
                break
            loop_started = time.perf_counter()
            try:
                planning_data = planner_state()
            except RuntimeError as error:
                if sensor is None or not isinstance(error, TrackingLostError):
                    raise
                stop_reason = "vision_tracking_lost"
                break
            if last_estimate is not None:
                # Ground truth below is DIAGNOSTIC ONLY, after the estimated
                # planner state has been built. It never updates the tracker.
                actual_capture = camera_clock is None or sensor.last_image_time == last_estimate.time_s
                perception_records.append(estimate_record(last_estimate, zero_timing=step == 0, actual_capture=actual_capture))
            action, plan = (controller.action(planning_data, covariance=last_estimate.covariance)
                            if config.uses_covariance else controller.action(planning_data))
            _, reward, terminated, truncated, info = env.step(action)
            record = {"step": step, "sim_time_s": float(env.data.time), "reward": float(reward), **plan}
            ball_joint = env.model.body_jntadr[env.bounce_tracker.ball_body]
            ball_dof = env.model.jnt_dofadr[ball_joint]
            record.update(
                ball_position_m=env.data.geom_xpos[env.bounce_tracker.ball].tolist(),
                ball_velocity_m_s=env.data.qvel[ball_dof:ball_dof + 3].tolist(),
                paddle_position_m=env.data.site_xpos[env.bounce_tracker.site].tolist(),
                paddle_normal=env.data.site_xmat[env.bounce_tracker.site].reshape(3, 3)[:, 2].tolist(),
                motor_targets_rad=env.data.ctrl.tolist(),
                bounce_events=info["bounce_events"],
            )
            records.append(record)
            frames.extend((frame, plan["planning_seconds"]) for frame in env.pop_render_frames())
            if args.verbose_steps:
                print(f"step={step} sim={env.data.time:.3f}s plan={plan['planning_seconds'] * 1000:.1f}ms "
                      f"buffer={plan.get('buffer_remaining_steps', '-')} "
                      f"exhausted={plan.get('buffer_exhausted', False)} "
                      f"bounces={info['task_metrics']['valid_bounces']}", flush=True)
            record["execution_seconds"] = time.perf_counter() - loop_started
            if terminated or truncated or camera_failure is not None:
                if camera_failure is not None and not terminated:
                    stop_reason = "vision_tracking_lost"
                break
            if not args.sync:
                # Keep wall and simulation time aligned while the process plans.
                deadline = started + float(env.data.time) - sim_started
                time.sleep(max(0., deadline - time.perf_counter()))
        elapsed = time.perf_counter() - started
        plans = records if args.sync else controller.plan_records
        times = [r["planning_seconds"] for r in plans]
        report = {"created_at": datetime.now().isoformat(), "config": asdict(config),
                  "state_source": args.state_source, "vision_filter": args.vision_filter,
                  "vision_history_window": args.vision_history_window,
                  "vision_reset_threshold_m": args.vision_reset_threshold,
                  "hybrid_config": hybrid_settings,
                  "camera_calibration": None if args.camera_calibration is None else str(args.camera_calibration.resolve()),
                  "camera_geometry_source": getattr(sensor, "geometry_source", None),
                  "camera_geometry": getattr(sensor, "geometry", None),
                  "camera_hz_requested": args.camera_hz,
                  "camera_records": camera_records, "camera_capture_attempts": camera_attempts,
                  "camera_failure": camera_failure,
                  "physics_timestep_s": float(env.model.opt.timestep), "frame_skip": env.frame_skip,
                  "control_hz": control_hz, "reference_control_hz": reference_control_hz,
                  "horizon_seconds_requested": requested_horizon_seconds,
                  "ball_radius_m": float(env.model.geom_size[env.bounce_tracker.ball, 0]),
                  "vision_resolution": [args.vision_width, args.vision_height] if sensor else None,
                  "vision_cameras": args.vision_cameras if sensor else None,
                  "vision_setup_seconds": initial_vision_seconds, "stop_reason": stop_reason,
                  "perception_records": perception_records,
                  "state_assumptions": ("Exact simulated state" if sensor is None else
                      "Exact robot joint feedback and selected camera geometry. Unknown ball spin set to zero. "
                      "No simulator ball warmstarts. Vision bootstrap velocity prior is zero. "
                      "Images are ideal, captured at current simulation time; no sensor latency is emulated."),
                  "observation_camera": args.observation_camera, "verbose_steps": args.verbose_steps,
                  "bounce_config": asdict(env.bounce_tracker.config),
                  "control_mode": "synchronous" if args.sync else "asynchronous",
                  "replan_config": None if args.sync else asdict(controller.replan_config),
                  "bootstrap_wall_time_s": bootstrap_seconds,
                  "xml": str(args.xml.resolve()), "initial_pose": "ready" if args.start_ready else "xml",
                  "initial_ball_position_override": args.ball_position, "gravity_m_s2": args.gravity,
                  "decision_interval_s": controller.dt, "wall_time_s": elapsed,
                  "real_time_factor": (float(env.data.time) - sim_started) / elapsed,
                  "planning_mean_s": float(np.mean(times)) if times else None,
                  "planning_max_s": max(times, default=None),
                  "over_budget_plans": sum(r["over_budget"] for r in plans),
                  "buffer_exhausted_steps": sum(r.get("buffer_exhausted", False) for r in records),
                  "accepted_plans": None if args.sync else controller.accepted_plans,
                  "late_plans": None if args.sync else controller.late_plans,
                  "planning_records": [] if args.sync else controller.plan_records.copy(),
                  "task_metrics": info.get("task_metrics", {}), "steps": records}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        if args.gif and frames:
            images = []
            for frame, planning_time in frames:
                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 22), fill="black")
                draw.text((6, 5), f"MPC simulation | planning {planning_time * 1000:.0f} ms / budget {controller.dt * 1000:.1f} ms", fill="white")
                images.append(image)
            args.gif.parent.mkdir(parents=True, exist_ok=True)
            images[0].save(args.gif, save_all=True, append_images=images[1:], loop=0,
                           duration=120, disposal=2)
        print(json.dumps({key: value for key, value in report.items()
                          if key not in ("steps", "camera_records", "perception_records")}, indent=2))
    finally:
        if controller is not None:
            controller.close()
        if sensor is not None:
            sensor.close()
        if env is not None:
            env.close()


def action_from_targets(targets, ranges):
    # Keep float64 during inversion. BounceEnv casts the resulting motor targets
    # to float32, recovering the exact recorded target values.
    targets, ranges = np.asarray(targets, dtype=float), np.asarray(ranges, dtype=float)
    if targets.shape != ranges[:, 0].shape or not np.isfinite(targets).all():
        raise ValueError("Invalid recorded motor targets.")
    return np.clip(2 * (targets - ranges[:, 0]) / (ranges[:, 1] - ranges[:, 0]) - 1, -1, 1)



def configure_replay(parser):
    parser.add_argument("--tracking", action="store_true", help="Two-camera RGB contours, prediction overlay and error plots.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gif", type=Path, required=True)
    parser.add_argument("--camera", default="overview_cam")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--slowdown", type=float, default=1.)


def replay(args, parser):
    if args.width < 1 or args.height < 1 or not np.isfinite(args.slowdown) or args.slowdown <= 0:
        parser.error("Require positive image dimensions and slowdown.")
    if args.tracking:
        from so101_robotic_learning.bounce_rl.mpc.tracking_visualization import replay as tracking_replay
        tracking_replay(args.report, args.gif, args.width, args.height, args.slowdown)
        return
    report = json.loads(args.report.read_text(encoding="utf-8"))
    records = report["steps"]
    if not records or any("motor_targets_rad" not in row for row in records):
        parser.error("The report must contain recorded motor targets for every decision.")
    dt = report["decision_interval_s"]
    physics_dt = report.get("physics_timestep_s", .002)
    frame_skip = report.get("frame_skip", round(dt / physics_dt))
    if frame_skip < 1 or not np.isclose(frame_skip * physics_dt, dt):
        parser.error("Recorded physics and control intervals are inconsistent.")
    env = BounceEnv(report["xml"], frame_skip=frame_skip, max_episode_steps=len(records),
                    mujoco_step_periode=physics_dt,
                    render_mode=None, render_profile="train_fast", camera_fps=round(1 / dt),
                    record_video=True, video_camera_name=args.camera, video_width=args.width,
                    video_height=args.height, video_render_profile="standard",
                    bounce_config=BounceConfig(**report["bounce_config"]), log_step_timing=False)
    frames = []
    max_error = 0.
    try:
        env.reset(seed=report["config"]["seed"])
        env.model.opt.gravity[:] = (0, 0, -report["gravity_m_s2"])
        if report["initial_pose"] == "ready":
            for i, value in enumerate(report["config"]["nominal_targets"]):
                joint = env.model.actuator_trnid[i, 0]
                env.data.qpos[env.model.jnt_qposadr[joint]] = value
                env.data.ctrl[i] = value
        if report["initial_ball_position_override"] is not None:
            joint = env.model.body_jntadr[env.bounce_tracker.ball_body]
            start = env.model.jnt_qposadr[joint]
            env.data.qpos[start:start + 3] = report["initial_ball_position_override"]
        mujoco.mj_forward(env.model, env.data)
        env.bounce_tracker.reset(env.data)
        env.pop_render_frames()
        env.pop_observation_frames()
        env.next_frame_time = 0.
        env._last_observation_time = None
        env._maybe_update_camera()
        frames.extend((frame, float(env.data.time), 0) for frame in env.pop_render_frames())
        for index, row in enumerate(records):
            action = action_from_targets(row["motor_targets_rad"], env.model.actuator_ctrlrange)
            _, _, terminated, truncated, info = env.step(action)
            np.testing.assert_array_equal(env.data.ctrl, row["motor_targets_rad"],
                                          err_msg=f"Motor target mismatch at decision {index}.")
            error = max(float(np.max(np.abs(env.data.geom_xpos[env.bounce_tracker.ball] - row["ball_position_m"]))),
                        float(np.max(np.abs(env.data.site_xpos[env.bounce_tracker.site] - row["paddle_position_m"]))))
            max_error = max(max_error, error)
            if error > 1e-6 or abs(env.data.time - row["sim_time_s"]) > 1e-8:
                raise RuntimeError(f"Replay diverged at decision {index}: error {error:g} m.")
            bounces = info["task_metrics"]["valid_bounces"]
            frames.extend((frame, float(env.data.time), bounces) for frame in env.pop_render_frames())
            if (terminated or truncated) and index != len(records) - 1:
                raise RuntimeError("Replay ended before the recorded episode.")
        metrics = info["task_metrics"]
        if metrics["valid_bounces"] != report["task_metrics"]["valid_bounces"]:
            raise RuntimeError("Replay bounce count does not match the recorded episode.")
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        images = []
        for frame, timestamp, bounces in frames:
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 28), fill="black")
            draw.text((8, 5), f"Replay | external camera | t={timestamp:.2f}s | bounces={bounces}",
                      fill="white", font=font)
            images.append(image)
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(args.gif, save_all=True, append_images=images[1:], loop=0,
                       duration=round(dt * args.slowdown * 1000), disposal=2)
        verification = dict(source_report=str(args.report), camera=args.camera,
                            recorded_decisions=len(records), frames=len(images),
                            slowdown=args.slowdown, max_position_error_m=max_error,
                            task_metrics=metrics, recorded_metrics=report["task_metrics"])
        args.gif.with_suffix(".json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
        # A few representative frames make camera/framing inspection convenient.
        preview = Image.new("RGB", (args.width * 3, args.height * 2))
        for slot, i in enumerate(np.linspace(0, len(images) - 1, 6).astype(int)):
            preview.paste(images[i], ((slot % 3) * args.width, (slot // 3) * args.height))
        preview.save(args.gif.with_suffix(".preview.png"))
        print(json.dumps({key: value for key, value in verification.items() if key != "recorded_metrics"}, indent=2))
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", help="Run the MPC with optional viewer, JSON report and GIF.")
    configure_run(command)
    command.set_defaults(handler=run, command_parser=command)
    command = commands.add_parser("replay", help="Replay recorded commands and verify the trajectory.")
    configure_replay(command)
    command.set_defaults(handler=replay, command_parser=command)
    args = parser.parse_args(argv)
    args.handler(args, args.command_parser)


if __name__ == "__main__":
    main()
