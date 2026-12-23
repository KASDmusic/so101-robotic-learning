"""Shared episode execution, metrics and recipes for MPC comparisons."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import mujoco
import numpy as np

from .mpc import MPCConfig, control_timing
from .robust import RobustSearchConfig

ROOT = Path(__file__).resolve().parents[4]
STEREO_CAMERAS = ("overview_cam", "overview_cam_2")


def statistics(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), max=float(values.max())) if values.size else None


def snapshot_sources(output):
    paths = [ROOT / "scripts/bounce_rl/mpc/run_mpc.py", ROOT / "scripts/bounce_rl/mpc/optimize_mpc.py",
             *Path(__file__).parent.glob("*.py"),
             *(Path(__file__).parent.parent / "perception").glob("*.py"),
             *(Path(__file__).parent.parent / "calibration").glob("*.py"),
             Path(__file__).parent.parent / "env/bounce_env.py",
             ROOT / "assets/mjcf/so101_new_calib copy.xml"]
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        destination = Path(output) / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def run_episode(settings, directory, seconds, seed, source="vision", method="raw",
                cameras=STEREO_CAMERAS, width=1920, height=1080, synchronous=False,
                history_window=6, reset_threshold=.008, reuse=False, timeout=None, hybrid_config=None, camera_calibration=None,
                camera_hz=None, control_hz=None, horizon_seconds=None):
    selected_hz = settings.get("timing", {}).get("control_hz", 25) if control_hz is None else control_hz
    control_timing(selected_hz)
    if seconds <= 0 or not np.isfinite(seconds) or abs(seconds * selected_hz - round(seconds * selected_hz)) > 1e-6:
        raise ValueError("seconds must be a positive multiple of the selected control interval")
    if seed < 0 or width < 1 or height < 1 or len(cameras) not in (1, 2) or len(set(cameras)) != len(cameras):
        raise ValueError("Require a nonnegative seed, positive dimensions and one or two distinct cameras")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config, report_path = directory / "config.json", directory / "report.json"
    config.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    command = [sys.executable, str(ROOT / "scripts/bounce_rl/mpc/run_mpc.py"), "run", "--headless",
               "--start-ready", "--ball-position", ".38", "0", ".7", "--seed", str(seed),
               "--steps", str(round(seconds * selected_hz)), "--state-source", source,
               "--vision-filter", method, "--vision-width", str(width), "--vision-height", str(height),
               "--vision-cameras", *cameras, "--vision-history-window", str(history_window),
               "--vision-reset-threshold", str(reset_threshold), "--config", str(config), "--report", str(report_path)]
    if synchronous:
        command.append("--sync")
    if hybrid_config is not None:
        path = directory / "hybrid_config.json"
        path.write_text(json.dumps(hybrid_config, indent=2), encoding="utf-8")
        command.extend(("--hybrid-config", str(path)))
    if camera_calibration is not None:
        command.extend(("--camera-calibration", str(Path(camera_calibration).resolve())))
    if camera_hz is not None:
        command.extend(("--camera-hz", str(camera_hz)))
    if control_hz is not None:
        command.extend(("--control-hz", str(control_hz)))
    if horizon_seconds is not None:
        command.extend(("--horizon-seconds", str(horizon_seconds)))
    started = perf_counter()
    if not reuse or not report_path.exists():
        with (directory / "stdout.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout or max(180, seconds * (max(60, camera_hz * 1.5) if camera_hz else 60)))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report, episode_metrics(report, seconds, report_path, perf_counter() - started)


def episode_metrics(report, seconds, report_path, elapsed=0.):
    plans = [p for p in report["planning_records"] if p["status"] != "bootstrap"]
    metrics, observations = report["task_metrics"], report["perception_records"]
    planning = report["steps"] if report["control_mode"] == "synchronous" else plans
    def ms(rows, key):
        return statistics([r[key] * 1000 for r in rows])
    def named_ms(stats):
        return {key + "_ms": value for key, value in stats.items()} if stats else None
    def average(key):
        return float(np.mean([p[key] for p in plans])) if plans else None
    planner, worker = ms(planning, "planning_seconds"), ms(plans, "job_seconds")
    camera_records = report.get("camera_records") or []
    capture_rows = camera_records[1:] if camera_records else observations
    capture = statistics([r["capture_seconds"] * 1000 for r in capture_rows if r["capture_seconds"] > 0])
    camera_intervals = np.diff([r["time_s"] for r in camera_records])
    measured = [r for r in observations if r["measured"]]
    selected = [p["robust_failure_fraction"] for p in plans if "robust_failure_fraction" in p]
    observer = [r for r in observations if r.get("estimation_seconds", 0) > 0]
    return dict(task_metrics=metrics, decisions=len(report["steps"]),
                full_survival=metrics["elapsed_sim_time_s"] >= seconds - 1e-6
                    and metrics["termination_reason"] is None and report["stop_reason"] is None,
                stop_reason=report["stop_reason"] or metrics["termination_reason"],
                state_source=report["state_source"], filtering=report["vision_filter"],
                camera_geometry_source=report.get("camera_geometry_source"),
                control_hz=report.get("control_hz"),
                camera_hz_requested=report.get("camera_hz_requested"), camera_frames=len(camera_records),
                camera_hz_simulated=float(1 / np.mean(camera_intervals)) if len(camera_intervals) else None,
                camera_interval_ms=statistics(camera_intervals * 1000),
                camera_hz_wall=(report.get("camera_capture_attempts", 1) - 1) / report["wall_time_s"] if camera_records else None,
                camera_failure=report.get("camera_failure"),
                camera_position_error_mm=statistics([r["position_error_m"] * 1000 for r in camera_records]),
                camera_velocity_error_m_s=statistics([r["velocity_error_m_s"] for r in camera_records]),
                control_position_error_mm=statistics([r["position_error_m"] * 1000 for r in observations]),
                control_velocity_error_m_s=statistics([r["velocity_error_m_s"] for r in observations]),
                planning=named_ms(planner), job=named_ms(worker), worker_ms=worker, planning_ms=planner,
                position_error_mm=statistics([r["position_error_m"] * 1000 for r in measured]),
                velocity_error_m_s=statistics([r["velocity_error_m_s"] for r in measured]), capture_ms=capture,
                estimation_ms=statistics([r["estimation_seconds"] * 1000 for r in observer]),
                observer_total_ms=statistics([(r["estimation_seconds"] + (r.get("hybrid_diagnostics") or {}).get("kinematics_seconds", 0)) * 1000 for r in observer]),
                rejected_measurements=sum(r.get("measurement_position_m") is not None and not r["measured"] for r in observations),
                impact_mode_frames=sum((r.get("hybrid_diagnostics") or {}).get("mode") == "impact" for r in observations),
                covariance_forecast_ms=statistics([p["covariance_forecast_seconds"] * 1000 for p in plans if "covariance_forecast_seconds" in p]),
                risk_penalty=statistics([p["risk_penalty"] for p in plans if "risk_penalty" in p]),
                risk_edge_overflow_m=statistics([p["risk_edge_overflow_m"] for p in plans if "risk_edge_overflow_m" in p]),
                resets=sum(r.get("trajectory_diagnostics", {}).get("trajectory_reset", False) for r in observations),
                planner_median_ms=planner["median"] if planner else None,
                capture_median_ms=capture["median"] if capture else None,
                vision_position_mean_error_m=float(np.mean([r["position_error_m"] for r in observations])) if observations else None,
                vision_velocity_mean_error_m_s=float(np.mean([r["velocity_error_m_s"] for r in observations[1:]])) if len(observations) > 1 else None,
                measured_frames=len(measured), perception_frames=len(observations),
                bootstrap_s=report["bootstrap_wall_time_s"], camera_setup_s=report["vision_setup_seconds"],
                end_to_end_s=elapsed, wall_time_s=report["wall_time_s"], real_time_factor=report["real_time_factor"],
                late_plans=report["late_plans"], accepted_plans=report["accepted_plans"],
                buffer_exhausted_steps=report["buffer_exhausted_steps"],
                planning_lead_p95_ms=float(np.quantile([r["planning_lead_seconds"] * 1000 for r in report["steps"]], .95)) if plans else None,
                nominal_candidates_per_plan=average("nominal_candidates"), scenario_candidates_per_plan=average("scenario_candidates"),
                selected_failure_fraction_mean=float(np.mean(selected)) if selected else None, report=str(report_path))


def robust_configurations(base, robust):
    nominal = json.loads(json.dumps(base))
    nominal.setdefault("mpc", {})["robust"] = None
    protected = json.loads(json.dumps(nominal))
    protected["mpc"]["robust"] = asdict(robust)
    initial = MPCConfig(**protected["mpc"])
    settings = protected.get("async", {})
    population = settings.get("replan_population")
    if population is None:
        population = min(initial.population, max(32, initial.elites + 1))
    replan = replace(initial, population=population, iterations=settings.get("replan_iterations", 1))
    matched = json.loads(json.dumps(nominal))
    matched["mpc"]["population"] = initial.rollouts_per_iteration
    matched.setdefault("async", {})["replan_population"] = replan.rollouts_per_iteration
    return {"current_nominal": nominal, "robust_population" if robust.shortlist is None else "robust_two_stage": protected,
            "nominal_matched_budget": matched}


def compare_cases(base, cases, output, seconds, seed, **options):
    output = Path(output).resolve()
    if (output / "comparison.json").exists():
        raise ValueError("Use a new output directory to preserve previous comparisons")
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(config=base, seed=seed, seconds=seconds,
                   resolution=[options.get("width", 1920), options.get("height", 1080)],
                   cameras=list(options.get("cameras", STEREO_CAMERAS)),
                   mode="synchronous" if options.get("synchronous") else "asynchronous",
                   camera_rates_hz={name: case["camera_hz"] for name, case in cases.items() if case.get("camera_hz") is not None},
                   episodes_per_case=1, variants={name: case["config"] for name, case in cases.items()},
                   platform=platform.platform(), mujoco=mujoco.__version__, results={},
                   source_sha256=snapshot_sources(output),
                   notes=["One episode per case, same initial pose and ball release. Cases run sequentially.",
                          "Camera estimators consume RGB only. Exact/oracle modes are explicitly labelled.",
                          "Camera processing freezes physics. This does not validate real hardware deadlines.",
                          "Asynchronous timing depends on CPU load. One episode is not a reliability estimate."])
    (output / "config.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    (output / "protocol.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name in np.random.default_rng(seed).permutation(list(cases)):
        case = cases[name]
        _, result = run_episode(case["config"], output / name, seconds, seed,
                                source=case.get("source", "vision"), method=case.get("method", "raw"),
                                hybrid_config=case.get("hybrid_config"), camera_calibration=case.get("camera_calibration"),
                                camera_hz=case.get("camera_hz"), **options)
        payload["results"][name] = result
        (output / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        metrics = result["task_metrics"]
        print(f"{name}: {metrics['valid_bounces']} bounces, survival {metrics['elapsed_sim_time_s']:.3f}s", flush=True)
    return payload


def compare_vision(config_path, output, seconds=6., seed=42, synchronous=False, width=1280, height=720, cameras=None):
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    modes = {"exact_no_camera": ("mujoco", "raw"), "exact_with_camera": ("oracle-camera", "raw"),
             "vision_raw": ("vision", "raw"), "vision_kalman": ("vision", "kalman")}
    cases = {name: dict(config=base, source=source, method=method) for name, (source, method) in modes.items()}
    return compare_cases(base, cases, output, seconds, seed, synchronous=synchronous, width=width,
                         height=height, cameras=("overview_cam",) if cameras is None else cameras)


def compare_robust(config_path, output, seconds=6., seed=42, robust_config_path=None):
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    values = {} if robust_config_path is None else json.loads(Path(robust_config_path).read_text(encoding="utf-8"))
    cases = {name: dict(config=config) for name, config in robust_configurations(base, RobustSearchConfig(**values)).items()}
    return compare_cases(base, cases, output, seconds, seed)


def compare_trajectory(config_path, output, seconds=6., seed=42, rendezvous_weight=500.):
    if not np.isfinite(rendezvous_weight) or rendezvous_weight <= 0:
        raise ValueError("rendezvous_weight must be finite and positive")
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base["mpc"].update(robust=None, rendezvous_weight=0.)
    protected = json.loads(json.dumps(base))
    protected["mpc"]["rendezvous_weight"] = rendezvous_weight
    cases = dict(current_raw=dict(config=base), history_only=dict(config=base, method="trajectory"),
                 history_interception=dict(config=protected, method="trajectory"))
    return compare_cases(base, cases, output, seconds, seed)


def compare_hybrid(config_path, output, seconds=10., seed=84, hybrid_config_path=None):
    from ..perception.hybrid import HybridConfig
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base.setdefault("mpc", {})["robust"] = None
    settings = {} if hybrid_config_path is None else json.loads(Path(hybrid_config_path).read_text(encoding="utf-8"))
    config = asdict(HybridConfig(**settings))
    cases = dict(trajectory=dict(config=base, method="trajectory"),
                 hybrid=dict(config=base, method="hybrid", hybrid_config=config))
    return compare_cases(base, cases, output, seconds, seed, history_window=8, reset_threshold=.002)


def compare_covariance(config_path, output, seconds=10., seed=84, risk_config_path=None, hybrid_config_path=None):
    from .interception import ImpactRiskConfig
    from ..perception.hybrid import HybridConfig
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    base.setdefault("mpc", {}).update(robust=None, impact_risk=None)
    risk = {} if risk_config_path is None else json.loads(Path(risk_config_path).read_text(encoding="utf-8"))
    observer = {} if hybrid_config_path is None else json.loads(Path(hybrid_config_path).read_text(encoding="utf-8"))
    protected = json.loads(json.dumps(base))
    protected["mpc"]["impact_risk"] = asdict(ImpactRiskConfig(**risk))
    cases = {name: dict(config=settings, method="hybrid", hybrid_config=asdict(HybridConfig(**observer)))
             for name, settings in (("nominal", base), ("covariance", protected))}
    return compare_cases(base, cases, output, seconds, seed)


def compare_camera_calibration(config_path, calibration_path, output, seconds=10., seed=84, hybrid_config_path=None):
    from ..perception.hybrid import HybridConfig
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    observer = {} if hybrid_config_path is None else json.loads(Path(hybrid_config_path).read_text(encoding="utf-8"))
    directory = Path(output).resolve()
    if (directory / "comparison.json").exists():
        raise ValueError("Use a new output directory to preserve previous comparisons")
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "checkerboard_calibration.json"
    saved.write_bytes(Path(calibration_path).read_bytes())
    cases = {name: dict(config=base, method="hybrid", hybrid_config=asdict(HybridConfig(**observer)),
                       camera_calibration=path)
             for name, path in (("mujoco_geometry", None), ("checkerboard_geometry", saved))}
    result = compare_cases(base, cases, directory, seconds, seed)
    from .benchmark import benchmark_camera_calibration
    common = directory / "common_observations.json"
    benchmark_camera_calibration(result["results"]["mujoco_geometry"]["report"], saved, common)
    result["camera_calibration"] = str(saved)
    result["common_observations"] = str(common)
    (directory / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def compare_camera_rates(config_path, calibration_path, output, seconds=10., seed=84, hybrid_config_path=None):
    from ..perception.hybrid import HybridConfig
    base = json.loads(Path(config_path).read_text(encoding="utf-8"))
    values = {} if hybrid_config_path is None else json.loads(Path(hybrid_config_path).read_text(encoding="utf-8"))
    directory = Path(output).resolve()
    if (directory / "comparison.json").exists():
        raise ValueError("Use a new output directory to preserve previous comparisons")
    directory.mkdir(parents=True, exist_ok=True)
    saved = directory / "checkerboard_calibration.json"
    saved.write_bytes(Path(calibration_path).read_bytes())
    cases = {f"camera_{rate}hz": dict(config=base, method="hybrid", camera_calibration=saved,
              hybrid_config=asdict(HybridConfig(**values)), camera_hz=rate) for rate in (25, 120)}
    return compare_cases(base, cases, directory, seconds, seed)
