"""Paired MPC timing comparisons on identical recorded physical states."""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import mujoco
import numpy as np

from .mpc import MPCConfig, ShootingMPC


def load_reference(path):
    # Keep package-relative imports working for an archived mpc.py.
    name = "so101_robotic_learning.bounce_rl.mpc._benchmark_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ShootingMPC


def recorded_states(report, count):
    """Reconstruct real episode states, including warmstarts, without rendering."""
    model = mujoco.MjModel.from_xml_path(report["xml"])
    model.opt.timestep = report.get("physics_timestep_s", .002)
    model.opt.gravity[:] = (0, 0, -report["gravity_m_s2"])
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, report["bounce_config"]["ball_geom"])
    body = int(model.geom_bodyid[ball])
    model.body_mass[body] = .003  # BounceEnv default, same as the recorded study.
    data = mujoco.MjData(model)
    if report["initial_pose"] == "ready":
        for i, value in enumerate(report["config"]["nominal_targets"]):
            data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = value
            data.ctrl[i] = value
    position = report["initial_ball_position_override"]
    if position is not None:
        start = model.jnt_qposadr[model.body_jntadr[body]]
        data.qpos[start:start + 3] = position
    mujoco.mj_forward(model, data)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    selected = set(np.linspace(0, len(report["steps"]) - 1, count).astype(int))
    states = []
    max_error = 0.
    for i, step in enumerate(report["steps"]):
        if i in selected:
            state = np.empty(mujoco.mj_stateSize(model, spec))
            mujoco.mj_getState(model, data, state, spec)
            states.append(state)
        data.ctrl[:] = step["motor_targets_rad"]
        substeps = round((step["sim_time_s"] - data.time) / model.opt.timestep)
        if not 1 <= substeps <= round(report["decision_interval_s"] / model.opt.timestep):
            raise ValueError("Invalid recorded physics step duration")
        for _ in range(substeps):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        error = float(np.max(np.abs(data.geom_xpos[ball] - step["ball_position_m"])))
        max_error = max(max_error, error)
    if max_error > 1e-6:
        raise ValueError(f"Reference reconstruction diverged: {max_error:g} m.")
    return model, states, max_error


def legacy_commands(self, samples, knots):
    commands = np.empty((len(samples), self.config.horizon, self.model.nu))
    for actuator in range(self.model.nu):
        for sample in range(len(samples)):
            commands[sample, :, actuator] = np.interp(
                np.arange(self.config.horizon), knots, samples[sample, :, actuator])
    return commands


def legacy_rollout(self, data, initial, commands):
    expanded = np.repeat(commands, self.frame_skip, axis=1)
    return self.engine.rollout(self.model, self.worker_data, initial[None], expanded,
                               initial_warmstart=data.qacc_warmstart[None])[0]


def measurements(values):
    return dict(samples=len(values), median_ms=float(np.median(values) * 1000),
                p95_ms=float(np.quantile(values, .95) * 1000),
                max_ms=float(np.max(values) * 1000))


def _paired_workers(report, configs, estimates, samples, repeats, reference_planner=None, covariances=None):
    """One timing engine for robust-search and trajectory-estimation ablations."""
    from . import async_mpc
    from ..perception.monocular import EstimatedBallState
    if samples < 1 or repeats < 1:
        raise ValueError("samples and repeats must be positive")
    model, true_states, replay_error = recorded_states(report, samples)
    indices = sorted(set(np.linspace(0, len(report["steps"]) - 1, samples).astype(int)))
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    bridge = EstimatedBallState(model, model.body_jntadr[model.geom_bodyid[ball]])
    feedback = mujoco.MjData(model)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    states, prefixes = {name: [] for name in configs}, []
    for index, state in zip(indices, true_states):
        mujoco.mj_setState(model, feedback, state, spec)
        mujoco.mj_forward(model, feedback)
        for name in configs:
            p, v = estimates[name][index]
            private = bridge.update(feedback, p, v, report["perception_records"][index]["time_s"])
            snapshot = np.empty(mujoco.mj_stateSize(model, spec))
            mujoco.mj_getState(model, private, snapshot, spec)
            states[name].append(snapshot)
        prefixes.append(np.tile(feedback.ctrl, (2, 1)))
    frame_skip = report.get("frame_skip", round(report["decision_interval_s"] / model.opt.timestep))
    planners = {name: ShootingMPC(model, frame_skip=frame_skip, config=cfg) for name, cfg in configs.items()}
    data = {name: mujoco.MjData(model) for name in configs}
    golden = None if reference_planner is None else load_reference(Path(reference_planner))(model, frame_skip=frame_skip, config=configs["current_nominal"])
    times, records = {name: [] for name in configs}, {name: [] for name in configs}
    fields = ("_worker_planner", "_worker_data", "_worker_initial_config", "_worker_replan_config")
    previous = [getattr(async_mpc, name) for name in fields]
    compatibility_error = 0.
    def job(name, index):
        planner = planners[name]
        planner.reset()
        planner.rng = np.random.default_rng(42 + index)
        planner.robust_search.rng = np.random.default_rng(1_000_045 + index)
        async_mpc._worker_planner, async_mpc._worker_data = planner, data[name]
        async_mpc._worker_initial_config = async_mpc._worker_replan_config = configs[name]
        guess = np.tile(prefixes[index][0], (configs[name].horizon, 1))
        started = perf_counter()
        covariance = None if covariances is None else covariances[name][indices[index]]
        plan, info = async_mpc._plan_in_worker(states[name][index], prefixes[index], guess, covariance)
        return perf_counter() - started, plan, info, guess
    try:
        for name in configs:
            for index in range(min(3, len(indices))):
                job(name, index)
        if golden is not None:
            for index in range(len(indices)):
                _, plan, info, guess = job("current_nominal", index)
                golden.reset()
                golden.rng = np.random.default_rng(42 + index)
                expected, old = golden.plan(data["current_nominal"], initial_guess=guess)
                compatibility_error = max(compatibility_error, float(np.max(np.abs(expected - plan.controls))))
                np.testing.assert_array_equal(expected, plan.controls)
                if abs(old["predicted_cost"] - info["predicted_cost"]) > 1e-12:
                    raise AssertionError("Disabled robust search changed nominal costs")
        rng = np.random.default_rng(20261222)
        for _ in range(repeats):
            for index in rng.permutation(len(indices)):
                for name in rng.permutation(list(configs)):
                    duration, _, info, _ = job(name, index)
                    times[name].append(duration)
                    records[name].append(info)
    finally:
        for planner in planners.values():
            planner.close()
        if golden is not None:
            golden.close()
        for field, value in zip(fields, previous):
            setattr(async_mpc, field, value)
    return times, records, replay_error, compatibility_error if golden is not None else None, len(indices)


def _replan_config(settings, seed=None):
    values = dict(settings["mpc"])
    if seed is not None:
        values["seed"] = seed
    initial = MPCConfig(**values)
    asynchronous = settings.get("async", {})
    population = asynchronous.get("replan_population")
    if population is None:
        population = min(initial.population, max(32, initial.elites + 1))
    return replace(initial, population=population, iterations=asynchronous.get("replan_iterations", 1),
                   noise_std=min(.2, initial.noise_std))


def _save_measurement(output, payload):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def benchmark_robust(config_path, reference_report, output, samples=12, repeats=3,
                     robust_config_path=None, reference_planner=None):
    from .evaluation import robust_configurations
    from .robust import RobustSearchConfig
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    scales = {} if robust_config_path is None else json.loads(Path(robust_config_path).read_text(encoding="utf-8"))
    variants = robust_configurations(base, RobustSearchConfig(**scales))
    configs = {name: _replan_config(value, report["config"]["seed"]) for name, value in variants.items()}
    estimates = [(row["estimate_position_m"], row["estimate_velocity_m_s"]) for row in report["perception_records"]]
    times, records, error, compatibility, count = _paired_workers(
        report, configs, {name: estimates for name in configs}, samples, repeats, reference_planner)
    results = {}
    for name, values in times.items():
        results[name] = dict(samples=len(values), job_median_ms=float(np.median(values) * 1000),
                             job_p95_ms=float(np.quantile(values, .95) * 1000),
                             planning_median_ms=float(np.median([r["planning_seconds"] * 1000 for r in records[name]])),
                             nominal_candidates=records[name][0]["nominal_candidates"],
                             scenario_candidates=records[name][0]["scenario_candidates"])
        print(name, results[name], flush=True)
    return _save_measurement(output, dict(reference_report=str(reference_report), estimated_states=count, repeats=repeats,
        prefix_steps=2, replay_max_position_error_m=error, nominal_compatibility_max_command_error=compatibility,
        results=results, raw_worker_seconds=times, raw_plans=records,
        notes=["Identical stereo-estimated inputs and robot feedback. Fixed RNG per state.",
               "Interleaved order, warmup excluded, two committed steps. No rendering, startup or IPC."]))


def benchmark_trajectory(config_path, reference_report, output, samples=12, repeats=3, rendezvous_weight=500.):
    from .evaluation import statistics
    from ..perception.trajectory import BallisticHistory
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    if report["vision_filter"] != "raw":
        raise ValueError("Reference must contain raw camera measurements")
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base["mpc"].update(robust=None, rendezvous_weight=0.)
    config = _replan_config(base)
    configs = dict(current_raw=config, history_only=config,
                   history_interception=replace(config, rendezvous_weight=rendezvous_weight))
    history = BallisticHistory([0, 0, -report["gravity_m_s2"]])
    fitted, raw, errors, raw_errors, fit_times = [], [], [], [], []
    for row in report["perception_records"]:
        started = perf_counter()
        p, v = (history.update(row["estimate_position_m"], row["time_s"])[:2] if row["measured"] else history.predict(row["time_s"]))
        fit_times.append(perf_counter() - started)
        fitted.append((p, v))
        raw.append((row["estimate_position_m"], row["estimate_velocity_m_s"]))
        errors.append([np.linalg.norm(p - row["true_position_m"]), np.linalg.norm(v - row["true_velocity_m_s"])])
        raw_errors.append([row["position_error_m"], row["velocity_error_m_s"]])
    times, records, error, _, count = _paired_workers(report, configs,
        dict(current_raw=raw, history_only=fitted, history_interception=fitted), samples, repeats)
    def accuracy(values):
        values = np.asarray(values)
        return dict(position_mm=statistics(values[:, 0] * 1000), velocity_m_s=statistics(values[:, 1]))
    return _save_measurement(output, dict(reference_report=str(reference_report), replay_error_m=error,
        samples=count, repeats=repeats, prefix_steps=2, resets=history.resets,
        fit_microseconds=statistics(np.asarray(fit_times) * 1e6), raw_accuracy=accuracy(raw_errors),
        history_accuracy=accuracy(errors), worker_ms={name: statistics(np.asarray(t) * 1000) for name, t in times.items()},
        raw_worker_seconds=times, raw_plans=records))


def benchmark_hybrid(reference_report, output, samples=12, repeats=3, hybrid_config_path=None):
    """Causal observer accuracy and paired worker timing on common stereo inputs."""
    from .evaluation import statistics
    from ..perception.hybrid import HybridBallFilter, HybridConfig, PaddleKinematics
    from ..perception.trajectory import BallisticHistory
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    if report["vision_filter"] != "trajectory" or len(report.get("vision_cameras", [])) != 2 or not all(
            "measurement_position_m" in r and (not r["measured"] or r["measurement_position_m"] is not None)
            for r in report["perception_records"]):
        raise ValueError("Require a trajectory report containing original stereo measurements")
    values = {} if hybrid_config_path is None else json.loads(Path(hybrid_config_path).read_text(encoding="utf-8"))
    config = HybridConfig(**values)
    model, states, replay_error = recorded_states(report, len(report["steps"]))
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    kinematics = PaddleKinematics(model, model.body_jntadr[model.geom_bodyid[ball]])
    history = BallisticHistory(model.opt.gravity, report["vision_history_window"], report["vision_reset_threshold_m"])
    hybrid = HybridBallFilter(model.opt.gravity, float(model.geom_size[ball, 0]), config)
    feedback = mujoco.MjData(model)
    estimates = dict(trajectory=[], hybrid=[])
    times = dict(trajectory=[], hybrid=[])
    rows = []
    for row, state in zip(report["perception_records"], states):
        mujoco.mj_setState(model, feedback, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model, feedback)
        paddle = kinematics.update(feedback)
        started = perf_counter()
        p, v = (history.update(row["measurement_position_m"], row["time_s"])[:2]
                if row["measured"] else history.predict(row["time_s"]))
        times["trajectory"].append(perf_counter() - started)
        np.testing.assert_allclose(p, row["estimate_position_m"], atol=1e-10)
        np.testing.assert_allclose(v, row["estimate_velocity_m_s"], atol=1e-10)
        estimates["trajectory"].append((p, v))
        started = perf_counter()
        hp, hv, P, diagnostic = hybrid.update(row["measurement_position_m"], row["time_s"],
                                             row["measurement_covariance"], paddle)
        times["hybrid"].append(perf_counter() - started)
        estimates["hybrid"].append((hp, hv))
        truth = np.r_[row["true_position_m"], row["true_velocity_m_s"]]
        error = np.r_[hp, hv] - truth
        rows.append(dict(time_s=row["time_s"], trajectory_position_error_m=row["position_error_m"],
                         trajectory_velocity_error_m_s=row["velocity_error_m_s"],
                         hybrid_position_error_m=float(np.linalg.norm(error[:3])),
                         hybrid_velocity_error_m_s=float(np.linalg.norm(error[3:])),
                         hybrid_error=error.tolist(), covariance=P.tolist(),
                         within_two_sigma=(np.abs(error) <= 2 * np.sqrt(np.diag(P))).tolist(), **diagnostic))
    cfg = MPCConfig(**report["replan_config"])
    worker_times, records, _, _, count = _paired_workers(report, dict(trajectory=cfg, hybrid=cfg), estimates, samples, repeats)
    accuracy = {}
    for name in estimates:
        accuracy[name] = dict(position_mm=statistics([r[name + "_position_error_m"] * 1000 for r in rows]),
                              velocity_m_s=statistics([r[name + "_velocity_error_m_s"] for r in rows]))
    return _save_measurement(output, dict(reference_report=str(reference_report), replay_error_m=replay_error,
        samples=count, repeats=repeats, prefix_steps=2, accuracy=accuracy,
        observer_ms={name: statistics(np.asarray(t) * 1000) for name, t in times.items()},
        worker_ms={name: statistics(np.asarray(t) * 1000) for name, t in worker_times.items()},
        marginal_two_sigma_coverage=np.mean([r["within_two_sigma"] for r in rows], axis=0).tolist(),
        rows=rows, raw_worker_seconds=worker_times, raw_plans=records,
        notes=["Both observers consume the same original stereo positions. Truth scores errors only.",
               "Robot feedback reconstructed from recorded commands. Ball state excluded from kinematics.",
               "Observer timing excludes triangulation, rendering and robot forward kinematics.",
               "Covariance is an engineering approximation. Two-sigma coverage is marginal, not a joint guarantee."]))


def benchmark_covariance(reference_report, output, samples=12, repeats=3, risk_config_path=None):
    from .evaluation import statistics
    from .interception import ImpactRiskConfig
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    if report["vision_filter"] != "hybrid" or any(r.get("state_covariance") is None for r in report["perception_records"]):
        raise ValueError("Require a hybrid report with state covariance at every observation")
    values = {} if risk_config_path is None else json.loads(Path(risk_config_path).read_text(encoding="utf-8"))
    config = MPCConfig(**report["replan_config"])
    nominal = replace(config, robust=None, impact_risk=None)
    configs = dict(nominal=nominal, covariance=replace(nominal, impact_risk=ImpactRiskConfig(**values)))
    estimates = [(r["estimate_position_m"], r["estimate_velocity_m_s"]) for r in report["perception_records"]]
    covariance = [r["state_covariance"] for r in report["perception_records"]]
    times, records, error, _, count = _paired_workers(report, configs, {name: estimates for name in configs},
        samples, repeats, covariances=dict(nominal=[None] * len(estimates), covariance=covariance))
    return _save_measurement(output, dict(reference_report=str(reference_report), replay_error_m=error,
        samples=count, repeats=repeats, prefix_steps=2,
        worker_ms={name: statistics(np.asarray(t) * 1000) for name, t in times.items()},
        covariance_forecast_ms={name: statistics([r["covariance_forecast_seconds"] * 1000 for r in rows])
                                 for name, rows in records.items()},
        raw_worker_seconds=times, raw_plans=records,
        notes=["Same hybrid means, covariance, encoder feedback, guesses and candidate seeds.",
               "Interleaved worker calls with two committed steps, warmup excluded.",
               "No camera rendering, state estimation, process startup or IPC."]))


def benchmark_camera_calibration(reference_report, calibration_path, output):
    """Replay identical stereo pixels/encoder inputs with two camera geometries."""
    from .evaluation import statistics
    from ..calibration.camera import CameraIntrinsics, load_camera_calibration
    from ..perception.stereo import StereoCalibration
    from ..perception.hybrid import HybridBallFilter, HybridConfig, PaddleState
    report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    if report["vision_filter"] != "hybrid" or report["camera_geometry_source"] != "mujoco":
        raise ValueError("Require a hybrid reference report with exact camera geometry")
    width, height = report["vision_resolution"]
    names = report["vision_cameras"]
    observed = report["perception_records"]
    if len(names) != 2 or any("image_centers_px" not in row for row in observed):
        raise ValueError("Reference must include two-camera image centers at every recorded decision")
    estimated = load_camera_calibration(calibration_path, names, width, height)
    exact = {name: (np.array(g["position_m"]), np.array(g["camera_to_world_mujoco"]),
                   CameraIntrinsics(g["matrix"], width, height, g["distortion"]))
             for name, g in report["camera_geometry"].items()}
    ball_radius = float(report["ball_radius_m"])
    settings = HybridConfig(**report["hybrid_config"])
    cases = {}
    for label, geometry in (("mujoco_geometry", exact), ("checkerboard_geometry", estimated)):
        values = [geometry[name] for name in names]
        calibration = StereoCalibration([v[0] for v in values], [v[1] for v in values], None,
                                         width, height, [v[2] for v in values])
        observer = HybridBallFilter([0, 0, -report["gravity_m_s2"]], ball_radius, settings)
        rows = []
        for row in observed:
            paddle = PaddleState(**row["hybrid_diagnostics"]["paddle"])
            measurement, covariance = None, None
            if row["image_centers_px"] is not None:
                try:
                    candidate, error = calibration.triangulate(row["image_centers_px"])
                    if error <= 3.:
                        measurement, covariance = candidate, calibration.covariance(row["image_centers_px"])
                except ValueError:
                    pass
            p, v, P, diagnostic = observer.update(measurement, row["time_s"], covariance, paddle)
            if label == "mujoco_geometry":
                np.testing.assert_allclose(p, row["estimate_position_m"], atol=1e-8, rtol=0)
                np.testing.assert_allclose(v, row["estimate_velocity_m_s"], atol=1e-8, rtol=0)
            prior = diagnostic.get("predicted_position_m")
            rows.append(dict(time_s=row["time_s"], position_m=p.tolist(), velocity_m_s=v.tolist(),
                measurement_position_m=None if measurement is None else measurement.tolist(),
                position_mm=float(np.linalg.norm(p - row["true_position_m"]) * 1000),
                velocity_m_s_error=float(np.linalg.norm(v - row["true_velocity_m_s"])),
                measurement_mm=None if measurement is None else float(np.linalg.norm(measurement - row["true_position_m"]) * 1000),
                prediction_mm=None if prior is None else float(np.linalg.norm(np.array(prior) - row["true_position_m"]) * 1000),
                measurement_accepted=diagnostic["measurement_accepted"]))
        metrics = {key: statistics([r[key] for r in rows if r[key] is not None])
                   for key in ("position_mm", "velocity_m_s_error", "measurement_mm", "prediction_mm")}
        cases[label] = dict(metrics=metrics, rejected=sum(not r["measurement_accepted"] for r in rows), rows=rows)
    differences = dict(position_mm=[], velocity_m_s=[], measurement_mm=[])
    for exact_row, estimated_row in zip(cases["mujoco_geometry"]["rows"], cases["checkerboard_geometry"]["rows"]):
        differences["position_mm"].append(float(np.linalg.norm(np.array(estimated_row["position_m"]) - exact_row["position_m"]) * 1000))
        differences["velocity_m_s"].append(float(np.linalg.norm(np.array(estimated_row["velocity_m_s"]) - exact_row["velocity_m_s"])))
        if exact_row["measurement_position_m"] is not None and estimated_row["measurement_position_m"] is not None:
            differences["measurement_mm"].append(float(np.linalg.norm(np.array(estimated_row["measurement_position_m"]) - exact_row["measurement_position_m"]) * 1000))
    return _save_measurement(output, dict(reference_report=str(reference_report), camera_calibration=str(calibration_path),
        observations=len(observed), ball_radius_m=ball_radius, results=cases,
        reconstruction_difference={name: statistics(values) for name, values in differences.items()},
        notes=["Identical image centers, timestamps and encoder-derived paddle feedback.",
               "Exact-geometry observer replay verified against every recorded state estimate.",
               "Truth scores errors only. Predictions are hybrid observer priors, not full MPC rollouts.",
               "Estimated extrinsics are fixed point estimates. Their uncertainty is not propagated."]))


def benchmark(report_path, baseline_path, output, samples=12, repeats=3):
    report_path, baseline_path, output = map(Path, (report_path, baseline_path, output))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model, states, replay_error = recorded_states(report, samples)
    config = MPCConfig(**report["replan_config"])
    reference = load_reference(baseline_path)
    cost = type("CostOnly", (ShootingMPC,),
                {"_commands": legacy_commands, "_rollout": legacy_rollout})
    interpolation = type("InterpolationOnly", (ShootingMPC,),
                         {"_cost": reference._cost, "_rollout": legacy_rollout})
    buffers = type("BuffersOnly", (ShootingMPC,),
                   {"_cost": reference._cost, "_commands": legacy_commands})
    variants = {
        "baseline": (reference, config),
        "vectorized_cost": (cost, config),
        "vectorized_interpolation": (interpolation, config),
        "preallocated_buffers": (buffers, config),
        "combined": (ShootingMPC, config),
        "threads_1": (ShootingMPC, replace(config, threads=1)),
        "threads_2": (ShootingMPC, replace(config, threads=2)),
        "population_24": (ShootingMPC, replace(config, population=24)),
        "population_16": (ShootingMPC, replace(config, population=16)),
    }
    frame_skip = report.get("frame_skip", round(report["decision_interval_s"] / model.opt.timestep))
    controllers = {name: cls(model, frame_skip=frame_skip, config=cfg) for name, (cls, cfg) in variants.items()}
    data = mujoco.MjData(model)
    timings = {name: [] for name in variants}
    differences = {name: dict(max_command_error=0., max_cost_error=0.) for name in variants}
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    rng = np.random.default_rng(20261221)
    try:
        def plan(controller, index):
            mujoco.mj_setState(model, data, states[index], spec)
            mujoco.mj_forward(model, data)
            controller.reset()
            controller.rng = np.random.default_rng(config.seed + index)
            guess = np.tile(data.ctrl, (config.horizon, 1))
            start = perf_counter()
            commands, info = controller.plan(data, initial_guess=guess)
            return perf_counter() - start, commands, info["predicted_cost"]

        # Initialize threads, caches and allocations before measuring.
        for controller in controllers.values():
            for index in range(min(3, len(states))):
                plan(controller, index)
        expected = [plan(controllers["baseline"], index)[1:] for index in range(len(states))]
        for repeat in range(repeats):
            for index in rng.permutation(len(states)):
                # Interleave alternatives to reduce bias from CPU load and heat.
                for name in rng.permutation(list(controllers)):
                    duration, commands, score = plan(controllers[name], index)
                    timings[name].append(duration)
                    target, target_score = expected[index]
                    differences[name]["max_command_error"] = max(
                        differences[name]["max_command_error"], float(np.max(np.abs(commands - target))))
                    differences[name]["max_cost_error"] = max(
                        differences[name]["max_cost_error"], float(abs(score - target_score)))
            print(f"MPC timing round {repeat + 1}/{repeats} complete.", flush=True)
    finally:
        for controller in controllers.values():
            controller.close()
    baseline = float(np.median(timings["baseline"]))
    combined = float(np.median(timings["combined"]))
    results = {}
    for name in variants:
        result = {**measurements(timings[name]), **differences[name]}
        result["gain_vs_baseline_pct"] = 100 * (1 - np.median(timings[name]) / baseline)
        result["gain_vs_combined_pct"] = 100 * (1 - np.median(timings[name]) / combined)
        if name not in ("population_24", "population_16"):
            if result["max_command_error"] > 1e-10 or result["max_cost_error"] > 1e-8:
                raise AssertionError(f"Behavior-preserving variant differs: {name}: {result}")
        results[name] = result
    payload = dict(platform=platform.platform(), mujoco=mujoco.__version__,
                   report=str(report_path), baseline=str(baseline_path),
                   baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                   implementation_sha256=hashlib.sha256(Path(__file__).with_name("mpc.py").read_bytes()).hexdigest(),
                   config=report["replan_config"], replay_max_position_error_m=replay_error,
                   corpus_states=len(states), repeats=repeats, results=results,
                   raw_seconds=timings,
                   notes=["Identical recorded states, warmstarts, guesses and RNG seeds.",
                          "Warmup excluded. Interleaved order. No rendering, sleeps or process startup.",
                          "Smaller populations change search quality and need episode validation."])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, result in results.items():
        print(f"{name:26} median={result['median_ms']:7.3f} ms "
              f"p95={result['p95_ms']:7.3f} ms gain={result['gain_vs_baseline_pct']:+6.1f}%")
    return payload


def benchmark_execution(report_path, output, repeats=3):
    """Replay identical commands to isolate rendering and per-step file logging."""
    from ..env.bounce_env import BounceEnv
    from ..env.bounce_events import BounceConfig

    report_path, output = map(Path, (report_path, output))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    variants = {"camera_and_logs": (True, True), "camera_no_logs": (True, False),
                "no_camera_logs": (False, True), "no_camera_no_logs": (False, False)}
    values = {name: [] for name in variants}
    rng = np.random.default_rng(20261222)
    for repeat in range(repeats):
        for name in rng.permutation(list(variants)):
            camera, logging = variants[name]
            env = BounceEnv(report["xml"], max_episode_steps=len(report["steps"]),
                            frame_skip=report.get("frame_skip", round(report["decision_interval_s"] / report.get("physics_timestep_s", .002))),
                            mujoco_step_periode=report.get("physics_timestep_s", .002),
                            render_mode=None, render_profile="train_fast", log_step_timing=False,
                            bounce_config=BounceConfig(**report["bounce_config"]),
                            render_observation_camera=camera)
            try:
                env.reset(seed=report["config"]["seed"])
                env.model.opt.gravity[:] = (0, 0, -report["gravity_m_s2"])
                if report["initial_pose"] == "ready":
                    for i, value in enumerate(report["config"]["nominal_targets"]):
                        env.data.qpos[env.model.jnt_qposadr[env.model.actuator_trnid[i, 0]]] = value
                        env.data.ctrl[i] = value
                if report["initial_ball_position_override"] is not None:
                    joint = env.model.body_jntadr[env.bounce_tracker.ball_body]
                    address = env.model.jnt_qposadr[joint]
                    env.data.qpos[address:address + 3] = report["initial_ball_position_override"]
                mujoco.mj_forward(env.model, env.data)
                env.bounce_tracker.reset(env.data)
                # Initialize camera caches at the overridden state, outside timing.
                env.next_frame_time = 0.
                env._last_observation_time = None
                env._maybe_update_camera()
                durations = []
                max_error = 0.
                low, high = env.model.actuator_ctrlrange.T
                with (output.parent / "execution_stdout.log").open("w", encoding="utf-8") as log:
                    for index, row in enumerate(report["steps"]):
                        action = np.clip(2 * (np.asarray(row["motor_targets_rad"]) - low) / (high - low) - 1, -1, 1)
                        start = perf_counter()
                        _, reward, terminated, truncated, info = env.step(action)
                        if logging:
                            print(f"step={index} sim={env.data.time:.3f}s reward={reward:.3f} "
                                  f"bounces={info['task_metrics']['valid_bounces']}", file=log, flush=True)
                        durations.append(perf_counter() - start)
                        max_error = max(max_error, float(np.max(np.abs(
                            env.data.geom_xpos[env.bounce_tracker.ball] - row["ball_position_m"]))))
                        if (terminated or truncated) and index != len(report["steps"]) - 1:
                            raise AssertionError(f"Replay ended early: {name}")
                metrics = info["task_metrics"]
                if max_error > 1e-6 or metrics["valid_bounces"] != report["task_metrics"]["valid_bounces"]:
                    raise AssertionError(f"Execution changed physics: {name}, {max_error}")
                values[name].append(dict(step_seconds=durations, total_s=sum(durations),
                                         max_position_error_m=max_error, task_metrics=metrics))
            finally:
                env.close()
        print(f"Rendering/logging round {repeat + 1}/{repeats} complete.", flush=True)
    results = {}
    reference = np.median([run["total_s"] for run in values["camera_and_logs"]])
    for name, runs in values.items():
        result = measurements([dt for run in runs for dt in run["step_seconds"]])
        result["median_episode_s"] = float(np.median([run["total_s"] for run in runs]))
        result["gain_vs_camera_and_logs_pct"] = 100 * (1 - result["median_episode_s"] / reference)
        results[name] = result
        print(f"{name:26} episode={result['median_episode_s']:.3f}s "
              f"gain={result['gain_vs_camera_and_logs_pct']:+.1f}%", flush=True)
    payload = dict(report=str(report_path), repeats=repeats, results=results, runs=values,
                   notes=["Identical recorded actions and physics, no planner, sleep or viewer.",
                          "Startup/reset excluded. Per-step logging to a flushed file, like optimization runs.",
                          "Logging to an interactive terminal can have different overhead."])
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def benchmark_episodes(report_path, baseline_path, output):
    """One real-clock episode per variant, including bootstrap and async handoffs."""
    report_path, baseline_path, output = map(Path, (report_path, baseline_path, output))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[4]
    output.parent.mkdir(parents=True, exist_ok=True)
    legacy = output.parent / "legacy_mpc"
    legacy.mkdir(exist_ok=True)
    (legacy / "__init__.py").write_text("", encoding="utf-8")
    source = baseline_path.read_text(encoding="utf-8").replace(
        "from ..env.bounce_events", "from so101_robotic_learning.bounce_rl.env.bounce_events")
    (legacy / "mpc.py").write_text(source, encoding="utf-8")
    (legacy / "async_mpc.py").write_text(baseline_path.with_name("async_mpc.py").read_text(encoding="utf-8"), encoding="utf-8")
    runner = '''import importlib.util, json, sys
from pathlib import Path
root = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("mpc_benchmark_runner", root / "scripts/bounce_rl/mpc/run_mpc.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if sys.argv[3] == "baseline":
    from legacy_mpc.mpc import ShootingMPC
    from legacy_mpc.async_mpc import AsyncMPC
    module.ShootingMPC, module.AsyncMPC = ShootingMPC, AsyncMPC
module.main(json.loads(sys.argv[4]))
'''
    variants = {
        "baseline": ("baseline", True, True, 32),
        "optimized_planner": ("optimized", True, True, 32),
        "optimized_execution": ("baseline", False, False, 32),
        "optimized_all": ("optimized", False, False, 32),
        "population_24": ("optimized", False, False, 24),
        "population_16": ("optimized", False, False, 16),
    }
    results = {}
    for name in np.random.default_rng(20261223).permutation(list(variants)):
        implementation, camera, logging, population = variants[name]
        settings = {"mpc": dict(report["config"]), "async": dict(
            replan_population=population, replan_iterations=1, planning_lead=None)}
        settings["mpc"].pop("seed")
        settings["mpc"].pop("nominal_targets")
        directory = output.parent / "episodes" / name
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        path = directory / "report.json"
        args = ["run", "--headless", "--gravity", str(report["gravity_m_s2"]),
                "--steps", str(len(report["steps"])), "--seed", str(report["config"]["seed"]),
                "--config", str(config_path.resolve()), "--report", str(path.resolve())]
        if report["initial_pose"] == "ready":
            args.append("--start-ready")
        if report["initial_ball_position_override"] is not None:
            args += ["--ball-position", *map(str, report["initial_ball_position_override"])]
        if camera:
            args.append("--observation-camera")
        if logging:
            args.append("--verbose-steps")
        start = perf_counter()
        with (directory / "stdout.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-c", runner, str(output.parent.resolve()), str(root),
                            implementation, json.dumps(args)], cwd=root, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=180)
        elapsed = perf_counter() - start
        value = json.loads(path.read_text(encoding="utf-8"))
        plans = [p for p in value["planning_records"] if p["status"] != "bootstrap"]
        results[name] = dict(end_to_end_s=elapsed, wall_time_s=value["wall_time_s"],
                             real_time_factor=value["real_time_factor"],
                             bootstrap_s=value["bootstrap_wall_time_s"],
                             wall_ms_per_decision=value["wall_time_s"] * 1000 / len(value["steps"]),
                             replanning=measurements([p["planning_seconds"] for p in plans]) if plans else None,
                             job=measurements([p["job_seconds"] for p in plans]) if plans else None,
                             late_plans=value["late_plans"],
                             buffer_exhausted_steps=value["buffer_exhausted_steps"],
                             planning_lead_ms_p95=float(np.quantile([
                                 s["planning_lead_seconds"] * 1000 for s in value["steps"]], .95)),
                             task_metrics=value["task_metrics"], report=str(path))
        print(f"Episode {name:24} survival={value['task_metrics']['elapsed_sim_time_s']:.3f}s "
              f"bounces={value['task_metrics']['valid_bounces']} "
              f"real_time_factor={value['real_time_factor']:.3f}", flush=True)
        output.write_text(json.dumps(dict(results=results, notes=[
            f"Exactly one episode per variant, seed {report['config']['seed']}. Not a reliability estimate.",
            "Real-clock asynchronous planning. Timing changes can change trajectories.",
            "Process/model startup and initial planning are outside wall_time_s."]), indent=2), encoding="utf-8")
    return results
