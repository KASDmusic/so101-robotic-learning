"""Verified command replay with RGB outlines and causal prediction diagnostics."""
import csv
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..env.bounce_env import BounceEnv
from ..env.bounce_events import BounceConfig
from ..perception.monocular import MonocularBallTracker
from ..perception.stereo import StereoCalibration


def prediction_errors(records, gravity):
    """Use logged hybrid priors, or a previous-estimate ballistic prediction."""
    gravity = np.asarray(gravity)
    result = []
    previous = None
    for row in records:
        prediction = None
        if previous is not None:
            dt = row["time_s"] - previous["time_s"]
            if dt <= 0:
                raise ValueError("Observation timestamps must increase")
            prediction = (np.array(previous["estimate_position_m"]) + dt * np.array(previous["estimate_velocity_m_s"])
                          + .5 * dt ** 2 * gravity)
            prior = (row.get("hybrid_diagnostics") or {}).get("predicted_position_m")
            if prior is not None:
                # This prior was logged before the image measurement update.
                prediction = np.asarray(prior, dtype=float)
                if prediction.shape != (3,) or not np.isfinite(prediction).all():
                    raise ValueError("Invalid recorded hybrid prediction")
        truth = np.array(row["true_position_m"])
        result.append(dict(time_s=row["time_s"],
                           prediction_m=None if prediction is None else prediction.tolist(),
                           prediction_error_mm=None if prediction is None else float(np.linalg.norm(prediction - truth) * 1000),
                           estimate_error_mm=float(np.linalg.norm(np.array(row["estimate_position_m"]) - truth) * 1000),
                           trajectory_reset=row.get("trajectory_diagnostics", {}).get("trajectory_reset", False)))
        previous = row
    return result


def detected_outline(rgb, tracker, detection):
    """Select the RGB foreground component identified by the image detector."""
    if detection is None:
        return None
    difference = np.max(np.abs(rgb.astype(np.int16) - tracker.background), axis=2)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    color = (cv2.inRange(hsv, (5, 100, 50), (20, 255, 255)) > 0
             if tracker.ball_color == "orange" else hsv[:, :, 1] < 50)
    count, labels, _, centers = cv2.connectedComponentsWithStats(((difference > 12) & color).astype(np.uint8))
    if count <= 1:
        return None
    label = 1 + np.argmin(np.linalg.norm(centers[1:] - detection["center"], axis=1))
    contours, _ = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def replay(report_path, gif_path, width=640, height=360, slowdown=1.):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if width < 1 or height < 1 or not np.isfinite(slowdown) or slowdown <= 0:
        raise ValueError("Require positive dimensions and slowdown")
    report_path, gif_path = Path(report_path), Path(gif_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records, observations = report["steps"], report["perception_records"]
    cameras = report["vision_cameras"]
    if len(cameras) != 2 or not records or len(observations) != len(records):
        raise ValueError("A two-camera report with one observation per decision is required")
    dt = report["decision_interval_s"]
    errors = prediction_errors(observations, [0, 0, -report["gravity_m_s2"]])
    physics_dt = report.get("physics_timestep_s", .002)
    env = BounceEnv(report["xml"], frame_skip=report.get("frame_skip", round(dt / physics_dt)),
                    mujoco_step_periode=physics_dt, max_episode_steps=len(records),
                    render_mode=None, render_profile="train_fast", record_video=False,
                    render_observation_camera=False, bounce_config=BounceConfig(**report["bounce_config"]),
                    log_step_timing=False)
    renderers, trackers, frames = [], [], []
    max_error, max_observation_error = 0., 0.
    misses = [0, 0]
    fig = None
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
        origins, rotations, fovys = [], [], []
        ball = env.bounce_tracker.ball
        alpha = float(env.model.geom_rgba[ball, 3])
        try:
            for name in cameras:
                camera = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
                if camera < 0 or env.model.cam_bodyid[camera] != 0:
                    raise ValueError("Diagnostic projection requires fixed world cameras")
                origins.append(env.data.cam_xpos[camera].copy())
                rotations.append(env.data.cam_xmat[camera].reshape(3, 3).copy())
                fovys.append(float(env.model.cam_fovy[camera]))
                renderer = mujoco.Renderer(env.model, width=width, height=height)
                renderers.append(renderer)
                env.model.geom_rgba[ball, 3] = 0
                renderer.update_scene(env.data, camera=name)
                background = renderer.render().copy()
                env.model.geom_rgba[ball, 3] = alpha
                trackers.append(MonocularBallTracker(background, fovys[-1], origins[-1], rotations[-1]))
        finally:
            env.model.geom_rgba[ball, 3] = alpha
        calibration = StereoCalibration(origins, rotations, fovys, width, height)
        times = np.array([r["time_s"] for r in errors])
        predicted_errors = np.array([np.nan if r["prediction_error_mm"] is None else r["prediction_error_mm"] for r in errors])
        estimated_errors = np.array([r["estimate_error_mm"] for r in errors])
        fig, axes = plt.subplots(2, 1, figsize=(2 * width / 100, 2.8), dpi=100, sharex=True)
        lines, cursors = [], []
        for ax, values, color, label in zip(axes, (predicted_errors, estimated_errors),
                                          ("#c02b99", "#1976a9"),
                                          ("Prédiction avant mesure", "Estimation après mesure")):
            line, = ax.plot([], [], color=color, linewidth=1.6)
            lines.append(line)
            cursors.append(ax.axvline(0, color="black", linewidth=.8))
            ax.set_xlim(0, max(dt, report["task_metrics"]["elapsed_sim_time_s"]))
            finite = values[np.isfinite(values)]
            ax.set_ylim(0, max(1., float(np.max(finite)) * 1.15) if len(finite) else 1.)
            ax.set_ylabel("Écart 3D (mm)", fontsize=8)
            ax.text(.01, .82, label, transform=ax.transAxes, fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
            ax.grid(alpha=.25)
        axes[-1].set_xlabel("Temps simulé (s)", fontsize=9)
        fig.tight_layout(pad=.5)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        bounces = 0
        for index, row in enumerate(records):
            t = float(env.data.time)
            if abs(t - observations[index]["time_s"]) > 1e-8:
                raise RuntimeError("Observation/replay timestamps differ")
            truth = env.data.geom_xpos[ball]
            max_observation_error = max(max_observation_error, float(np.max(np.abs(truth - observations[index]["true_position_m"]))))
            if max_observation_error > 1e-6:
                raise RuntimeError("Recorded camera truth differs from replay")
            panels = []
            for camera_index, (name, renderer, tracker) in enumerate(zip(cameras, renderers, trackers)):
                renderer.update_scene(env.data, camera=name)
                rgb = renderer.render().copy()
                detection = tracker.detect(rgb, t)
                contour = detected_outline(rgb, tracker, detection)
                if contour is not None:
                    cv2.drawContours(rgb, [contour], -1, (0, 255, 70), 1)
                else:
                    misses[camera_index] += 1
                prediction = errors[index]["prediction_m"]
                if prediction is not None:
                    pixel = calibration.projections[camera_index] @ np.r_[prediction, 1.]
                    if pixel[2] > 0:
                        x, y = pixel[:2] / pixel[2]
                        if 0 <= x < width and 0 <= y < height:
                            # Hollow marker keeps the orange ball visible when
                            # prediction and detection agree.
                            cv2.circle(rgb, (round(x), round(y)), 9, (255, 0, 220), 1)
                panel = Image.fromarray(rgb)
                draw = ImageDraw.Draw(panel)
                draw.rectangle((0, 0, width, 25), fill="black")
                draw.text((8, 3), name, fill="white", font=font)
                if detection is not None:
                    x, y = map(round, detection["center"])
                    zoom = panel.crop((x - 14, y - 14, x + 15, y + 15)).resize((100, 100), Image.Resampling.NEAREST)
                    panel.paste(zoom, (width - 110, height - 110))
                    draw.rectangle((width - 110, height - 110, width - 10, height - 10), outline=(0, 255, 70), width=2)
                panels.append(panel)
            for line, values in zip(lines, (predicted_errors, estimated_errors)):
                line.set_data(times[:index + 1], values[:index + 1])
            for cursor in cursors:
                cursor.set_xdata([t, t])
            fig.canvas.draw()
            plot = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
            canvas = Image.new("RGB", (2 * width, height + 60 + plot.height), "black")
            draw = ImageDraw.Draw(canvas)
            label = "MPC A, estimateur hybride" if report["vision_filter"] == "hybrid" else "MPC réglage A"
            draw.text((10, 4), f"{label} | t = {t:.2f} s | rebonds validés = {bounces}", fill="white", font=font)
            draw.text((10, 30), "Vert : contour RGB | Rose : prédiction avant mesure | zooms en bas à droite", fill="white", font=font)
            for i, panel in enumerate(panels):
                canvas.paste(panel, (i * width, 60))
            canvas.paste(plot, (0, height + 60))
            frames.append(canvas.quantize(colors=128, dither=Image.Dither.NONE))
            bounds = env.model.actuator_ctrlrange
            targets = np.asarray(row["motor_targets_rad"])
            action = np.clip(2 * (targets - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]) - 1, -1, 1)
            _, _, terminated, truncated, info = env.step(action)
            np.testing.assert_array_equal(env.data.ctrl, targets)
            error = max(float(np.max(np.abs(env.data.geom_xpos[ball] - row["ball_position_m"]))),
                        float(np.max(np.abs(env.data.site_xpos[env.bounce_tracker.site] - row["paddle_position_m"]))),
                        abs(float(env.data.time) - row["sim_time_s"]))
            max_error = max(max_error, error)
            if error > 1e-6 or ((terminated or truncated) and index != len(records) - 1):
                raise RuntimeError(f"Replay diverged at frame {index}: {error:g}")
            bounces = info["task_metrics"]["valid_bounces"]
            if (index + 1) % 25 == 0:
                print(f"Tracking replay: {index + 1}/{len(records)} frames", flush=True)
        if bounces != report["task_metrics"]["valid_bounces"]:
            raise RuntimeError("Replay bounce count differs")
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], loop=0,
                       duration=round(dt * slowdown * 1000), disposal=2)
        for cursor in cursors:
            cursor.set_visible(False)
        fig.savefig(gif_path.with_suffix(".error.png"), dpi=180)
        frames[len(frames) // 2].convert("RGB").save(gif_path.with_suffix(".preview.png"))
        with gif_path.with_suffix(".errors.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["time_s", "prediction_error_mm", "estimate_error_mm", "trajectory_reset"])
            writer.writeheader()
            writer.writerows({key: r[key] for key in writer.fieldnames} for r in errors)
        verification = dict(source_report=str(report_path), cameras=cameras, frames=len(frames),
                            camera_positions_m=[origin.tolist() for origin in origins],
                            camera_horizontal_distances_m=[float(np.linalg.norm(origin[:2])) for origin in origins],
                            camera_fovy_deg=fovys,
                            camera_view_size=[width, height], controller_resolution=report["vision_resolution"],
                            simulated_duration_s=report["task_metrics"]["elapsed_sim_time_s"],
                            max_replay_error_m=max_error, max_observation_truth_error_m=max_observation_error,
                            contour_misses=misses, task_metrics=report["task_metrics"],
                            notes=["Commands replayed without replanning. Full original trajectory verified.",
                                   "RGB outlines redetected at GIF resolution, for visualization only.",
                                   "Errors use original Full HD control estimates, not GIF detections.",
                                   "Prediction uses a logged pre-measurement hybrid prior when available, otherwise previous estimate and gravity.",
                                   "Simulator truth is diagnostic only. No observation at the terminal post-step state."])
        gif_path.with_suffix(".json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
        print(json.dumps(verification, indent=2), flush=True)
        return verification
    finally:
        if fig is not None:
            plt.close(fig)
        for renderer in renderers:
            renderer.close()
        env.close()
