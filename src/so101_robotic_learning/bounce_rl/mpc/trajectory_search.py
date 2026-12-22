"""Sequential, resumable RGB-only trajectory/interception parameter search."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna

from ..perception.trajectory import BallisticHistory
from .evaluation import ROOT, run_episode, snapshot_sources
from .interception import ImpactRiskConfig
from ..perception.hybrid import HybridConfig


def estimator_grid(report):
    """Score causal fits offline, never feed diagnostic truth to the estimator."""
    if report["vision_filter"] != "raw":
        raise ValueError("Calibration requires raw camera measurements")
    rows = report["perception_records"]
    results = []
    for window in (2, 3, 4, 6, 8, 10):
        for threshold in (.002, .004, .006, .008, .012, .02, .04):
            history = BallisticHistory([0, 0, -report["gravity_m_s2"]], window, threshold)
            errors = []
            for row in rows:
                if row["measured"]:
                    p, v, _ = history.update(row["estimate_position_m"], row["time_s"])
                else:
                    p, v = history.predict(row["time_s"])
                errors.append([np.linalg.norm(p - row["true_position_m"]),
                               np.linalg.norm(v - row["true_velocity_m_s"])])
            errors = np.asarray(errors)
            result = dict(window=window, threshold=threshold, resets=history.resets,
                          position_mean_mm=float(errors[:, 0].mean() * 1000),
                          velocity_mean_m_s=float(errors[:, 1].mean()),
                          velocity_p95_m_s=float(np.quantile(errors[:, 1], .95)))
            # Balance average error and impact tails, with a small position term.
            result["score"] = (result["velocity_mean_m_s"] + .1 * result["velocity_p95_m_s"]
                               + .001 * result["position_mean_mm"])
            results.append(result)
    return sorted(results, key=lambda row: row["score"])


def episode_score(row):
    # Survival has priority, streak and bounce count break near-exact ties.
    return (10 * row["full_survival"] + row["survival_s"]
            + 1e-6 * min(row["streak"], 100) + 1e-8 * min(row["bounces"], 100))


class TrajectorySearch:
    def __init__(self, config, calibration, output, trials=12, search_seconds=3.,
                 benchmark_seconds=6., seed=42, benchmark_seed=84, top=2):
        if trials < 1 or top < 1 or seed < 0 or benchmark_seed < 0:
            raise ValueError("Require positive counts and nonnegative seeds")
        for seconds in (search_seconds, benchmark_seconds):
            if not np.isfinite(seconds) or seconds <= 0 or abs(seconds / .04 - round(seconds / .04)) > 1e-6:
                raise ValueError("Durations must be positive multiples of 40 ms")
        self.root = ROOT
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.base = json.loads(Path(config).read_text(encoding="utf-8"))
        self.base["mpc"]["robust"] = None
        self.grid = estimator_grid(json.loads(Path(calibration).read_text(encoding="utf-8")))
        self.trials, self.search_seconds, self.benchmark_seconds = trials, search_seconds, benchmark_seconds
        self.seed, self.benchmark_seed, self.top = seed, benchmark_seed, top
        # Keep distinct window sizes instead of several nearly equivalent thresholds.
        self.estimators = [dict(window=6, threshold=.008)]
        for row in self.grid:
            candidate = {key: row[key] for key in ("window", "threshold")}
            if candidate not in self.estimators and (len(self.estimators) == 1 or
                    row["window"] not in [r["window"] for r in self.estimators]):
                self.estimators.append(candidate)
            if len(self.estimators) == 5:
                break
        protocol = dict(config=self.base, calibration=str(Path(calibration).resolve()),
                        calibration_sha256=hashlib.sha256(Path(calibration).read_bytes()).hexdigest(),
                        trials=trials, search_seconds=search_seconds, benchmark_seconds=benchmark_seconds,
                        seed=seed, benchmark_seed=benchmark_seed, top=top, estimators=self.estimators,
                        cameras=["overview_cam", "overview_cam_2"], resolution=[1920, 1080],
                        search_space=dict(estimator=list(range(len(self.estimators))),
                                          rendezvous_weight=[0., 50., 100., 250., 500., 1000., 2000.],
                                          normal_weight=[0., 5., 10., 30., 60.], velocity_weight=[0., .25, 1., 4., 8.]))
        protocol_path = self.output / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Existing search protocol differs. Choose a new output directory.")
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        self.save("estimator_grid.json", self.grid)
        self.cases = json.loads((self.output / "cases.json").read_text()) if (self.output / "cases.json").exists() else []
        snapshot = self.output / "source_snapshot"
        if not snapshot.exists():
            self.save("source_sha256.json", snapshot_sources(self.output))
        else:
            hashes = json.loads((self.output / "source_sha256.json").read_text())
            if any(hashlib.sha256((self.root / name).read_bytes()).hexdigest() != value for name, value in hashes.items()):
                raise ValueError("Source changed since search started. Choose a new output directory.")

    def save(self, name, data):
        (self.output / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def episode(self, params, phase, label, seed, seconds, method="trajectory"):
        settings = json.loads(json.dumps(self.base))
        settings["mpc"].update(rendezvous_weight=params["rendezvous_weight"],
                               rendezvous_normal_weight=params["normal_weight"],
                               rendezvous_velocity_weight=params["velocity_weight"])
        estimator = self.estimators[params["estimator"]]
        identity = dict(settings=settings, estimator=estimator, phase=phase, seed=seed,
                        seconds=seconds, method=method)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        cached = [r for r in self.cases if r["id"] == digest]
        if cached:
            return cached[0]
        directory = self.output / phase / digest
        config, report_path = directory / "config.json", directory / "report.json"
        report, stats = run_episode(settings, directory, seconds, seed, method=method,
                                    history_window=estimator["window"], reset_threshold=estimator["threshold"],
                                    reuse=True, timeout=max(240, seconds * 90))
        metrics = report["task_metrics"]
        row = dict(id=digest, phase=phase, label=label, seed=seed, seconds=seconds, method=method,
                   params=params, estimator=estimator, survival_s=metrics["elapsed_sim_time_s"],
                   full_survival=stats["full_survival"],
                   bounces=metrics["valid_bounces"], streak=metrics["max_consecutive_bounces"],
                   stop_reason=report["stop_reason"] or metrics["termination_reason"],
                   worker_ms=stats["worker_ms"], camera_ms=stats["capture_ms"],
                   late_plans=report["late_plans"], exhausted=report["buffer_exhausted_steps"],
                   report=str(report_path), config=str(config))
        row["score"] = episode_score(row)
        self.cases.append(row)
        self.save("cases.json", self.cases)
        print(f"{phase} {label}: {row['bounces']} bounces, streak {row['streak']}, "
              f"survival {row['survival_s']:.3f}s, worker {row['worker_ms']['median']:.1f}ms", flush=True)
        return row

    def run(self):
        storage = "sqlite:///" + (self.output / "study.sqlite3").as_posix()
        study = optuna.create_study(study_name="trajectory", storage=storage, load_if_exists=True,
                                    direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed, n_startup_trials=4))
        default = dict(estimator=0, rendezvous_weight=500., normal_weight=10., velocity_weight=1.)
        best_estimator = next((i for i, p in enumerate(self.estimators)
                               if p == {key: self.grid[0][key] for key in ("window", "threshold")}), 0)
        if not study.trials:
            study.enqueue_trial(default)
            study.enqueue_trial(dict(default, estimator=best_estimator, rendezvous_weight=0.))
            study.enqueue_trial(dict(default, estimator=best_estimator))
            study.enqueue_trial(dict(default, estimator=best_estimator, rendezvous_weight=100., normal_weight=5., velocity_weight=.25))
        def objective(trial):
            params = {name: trial.suggest_categorical(name, choices) for name, choices in
                      json.loads((self.output / "protocol.json").read_text())["search_space"].items()}
            if any(t.state == optuna.trial.TrialState.COMPLETE and t.params == params for t in study.trials):
                raise optuna.TrialPruned("Duplicate configuration, no additional episode")
            row = self.episode(params, "search", f"trial_{trial.number:03}", self.seed, self.search_seconds)
            trial.set_user_attr("case_id", row["id"])
            self.save("progress.json", dict(phase="search", completed=len([r for r in self.cases if r["phase"] == "search"]),
                                            trial=trial.number, latest=row))
            return row["score"]
        finished = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
        study.optimize(objective, n_trials=max(0, self.trials - finished), n_jobs=1, gc_after_trial=True)
        selected = sorted([r for r in self.cases if r["phase"] == "search"], key=lambda r: r["score"], reverse=True)[:self.top]
        self.save("selected.json", selected)
        candidates = [("current_raw", dict(default, rendezvous_weight=0.), "raw"),
                      ("previous_defaults", default, "trajectory"),
                      *[(f"selected_{i + 1}", r["params"], "trajectory") for i, r in enumerate(selected)]]
        for index in np.random.default_rng(self.benchmark_seed).permutation(len(candidates)):
            name, params, method = candidates[index]
            self.save("progress.json", dict(phase="benchmark", running=name, selected=[r["id"] for r in selected]))
            self.episode(params, "benchmark", name, self.benchmark_seed, self.benchmark_seconds, method)
        self.save("progress.json", dict(phase="completed", search_cases=sum(r["phase"] == "search" for r in self.cases),
                                        benchmark_cases=sum(r["phase"] == "benchmark" for r in self.cases)))
        self.save("results.json", dict(estimator_grid=self.grid, selected=selected,
                                       benchmark=[r for r in self.cases if r["phase"] == "benchmark"]))
        return self.cases


class CovarianceSearch:
    """Tune only the impact margin, then evaluate fixed finalists on a new seed."""

    def __init__(self, config, output, trials=16, search_seconds=6., benchmark_seconds=10.,
                 seed=42, benchmark_seed=84, top=2, hybrid_config=None):
        if trials < 1 or not 1 <= top <= trials or seed < 0 or benchmark_seed < 0 or seed == benchmark_seed:
            raise ValueError("Require positive counts, top <= trials, and distinct nonnegative seeds")
        for duration in (search_seconds, benchmark_seconds):
            if not np.isfinite(duration) or duration <= 0 or abs(duration / .04 - round(duration / .04)) > 1e-6:
                raise ValueError("Durations must be positive multiples of 40 ms")
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.base = json.loads(Path(config).read_text(encoding="utf-8"))
        self.base.setdefault("mpc", {}).update(robust=None, impact_risk=None)
        values = {} if hybrid_config is None else json.loads(Path(hybrid_config).read_text(encoding="utf-8"))
        self.observer = asdict(HybridConfig(**values))
        self.trials, self.top = trials, top
        self.search_seconds, self.benchmark_seconds = search_seconds, benchmark_seconds
        self.seed, self.benchmark_seed = seed, benchmark_seed
        self.space = dict(weight=[1., 2000.], sigma_scale=[1., 3.],
                          edge_margin=[0., .01], acceleration_std=[.02, .5])
        protocol = dict(config=self.base, hybrid_config=self.observer, trials=trials, top=top,
                        search_seconds=search_seconds, benchmark_seconds=benchmark_seconds,
                        seed=seed, benchmark_seed=benchmark_seed, search_space=self.space,
                        fixed_risk=asdict(ImpactRiskConfig()), cameras=["overview_cam", "overview_cam_2"],
                        resolution=[1920, 1080], episodes_per_configuration_per_phase=1,
                        objective="full survival, then survival time, then streak and bounces",
                        sampler="TPE, six startup trials, log weight and acceleration scale")
        path = self.output / "protocol.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Search protocol changed. Use a new output directory.")
        self.save("protocol.json", protocol)
        hashes = self.output / "source_sha256.json"
        if hashes.exists():
            old = json.loads(hashes.read_text(encoding="utf-8"))
            if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != value for name, value in old.items()):
                raise ValueError("Sources changed since search started. Use a new output directory.")
        else:
            self.save("source_sha256.json", snapshot_sources(self.output))
        path = self.output / "cases.json"
        self.cases = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def save(self, name, data):
        path = self.output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)

    def episode(self, params, phase, label, seed, seconds):
        settings = json.loads(json.dumps(self.base))
        settings["mpc"]["impact_risk"] = None if params is None else asdict(ImpactRiskConfig(**params))
        identity = dict(settings=settings, phase=phase, seed=seed, seconds=seconds, observer=self.observer)
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        cached = next((r for r in self.cases if r["id"] == digest), None)
        if cached is not None:
            if label not in cached["aliases"]:
                cached["aliases"].append(label)
                self.save("cases.json", self.cases)
            return cached
        self.save("progress.json", dict(phase=phase, running=label, case_id=digest, params=params,
                                        completed_search=sum(r["phase"] == "search" for r in self.cases)))
        directory = self.output / phase / digest
        report, stats = run_episode(settings, directory, seconds, seed, method="hybrid",
                                    hybrid_config=self.observer, reuse=True, timeout=max(300, seconds * 120))
        metrics = report["task_metrics"]
        row = dict(id=digest, phase=phase, label=label, aliases=[label], seed=seed, seconds=seconds, params=params,
                   survival_s=metrics["elapsed_sim_time_s"], full_survival=stats["full_survival"],
                   bounces=metrics["valid_bounces"], streak=metrics["max_consecutive_bounces"],
                   stop_reason=stats["stop_reason"], worker_ms=stats["worker_ms"],
                   planning_ms=stats["planning_ms"], covariance_forecast_ms=stats["covariance_forecast_ms"],
                   camera_ms=stats["capture_ms"], late_plans=report["late_plans"],
                   exhausted=report["buffer_exhausted_steps"], risk_penalty=stats["risk_penalty"],
                   report=str(directory / "report.json"), config=str(directory / "config.json"))
        row["score"] = episode_score(row)
        self.cases.append(row)
        self.save("cases.json", self.cases)
        print(f"{phase} {label}: {row['bounces']} bounces, streak {row['streak']}, "
              f"survival {row['survival_s']:.3f}/{seconds:g}s", flush=True)
        return row

    def run(self):
        lock = self.output / ".run.lock"
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(os.getpid()))
        try:
            return self._run()
        finally:
            if hasattr(self, "storage"):
                self.storage.remove_session()
                self.storage.engine.dispose()
            lock.unlink()

    def _run(self):
        self.episode(None, "reference", "nominal", self.seed, self.search_seconds)
        # Optuna formats storage URLs, so literal braces in Windows paths need escaping.
        storage = ("sqlite:///" + (self.output / "study.sqlite3").as_posix()).replace("{", "{{").replace("}", "}}")
        self.storage = optuna.storages.RDBStorage(storage)
        study = optuna.create_study(study_name="covariance", storage=self.storage,
            load_if_exists=True, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed, n_startup_trials=6))
        # A saved case can finish an interrupted Optuna transaction without a new episode.
        for trial in study.get_trials(states=[optuna.trial.TrialState.RUNNING]):
            saved = next((r for r in self.cases if r["phase"] == "search" and r["params"] == trial.params), None)
            if saved is None:
                raise RuntimeError("An interrupted trial has no saved case. Inspect it before resuming.")
            study.tell(trial.number, saved["score"])
        if not study.trials:
            for params in (dict(weight=2000., sigma_scale=2.5, edge_margin=.005, acceleration_std=.5),
                           dict(weight=100., sigma_scale=2., edge_margin=.005, acceleration_std=.1),
                           dict(weight=10., sigma_scale=1., edge_margin=.002, acceleration_std=.05),
                           dict(weight=500., sigma_scale=2., edge_margin=.005, acceleration_std=.05)):
                study.enqueue_trial(params, skip_if_exists=True)
        def objective(trial):
            params = {name: trial.suggest_float(name, *bounds, log=name in ("weight", "acceleration_std"))
                      for name, bounds in self.space.items()}
            if any(t.state == optuna.trial.TrialState.COMPLETE and t.params == params for t in study.trials):
                raise optuna.TrialPruned("Duplicate configuration, no additional episode")
            row = self.episode(params, "search", f"trial_{trial.number:03}", self.seed, self.search_seconds)
            trial.set_user_attr("case_id", row["id"])
            return row["score"]
        finished = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
        study.optimize(objective, n_trials=max(0, self.trials - finished), n_jobs=1, gc_after_trial=True)
        selected = sorted((r for r in self.cases if r["phase"] == "search"),
                          key=lambda r: r["score"], reverse=True)[:self.top]
        self.save("selected.json", selected)
        for i, row in enumerate(selected, 1):
            path = self.output / "presets" / f"selected_{i}"
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_bytes(Path(row["config"]).read_bytes())
            (path / "risk_config.json").write_text(json.dumps(asdict(ImpactRiskConfig(**row["params"])), indent=2), encoding="utf-8")
        candidates = [("current_nominal", None), ("original_risk", asdict(ImpactRiskConfig())),
                      *[(f"selected_{i}", row["params"]) for i, row in enumerate(selected, 1)]]
        for index in np.random.default_rng(self.benchmark_seed).permutation(len(candidates)):
            name, params = candidates[index]
            self.episode(params, "benchmark", name, self.benchmark_seed, self.benchmark_seconds)
        result = dict(selected=selected, reference=[r for r in self.cases if r["phase"] == "reference"],
                      benchmark=[r for r in self.cases if r["phase"] == "benchmark"])
        self.save("results.json", result)
        self.save("progress.json", dict(phase="completed", search_cases=sum(r["phase"] == "search" for r in self.cases),
                                        benchmark_cases=len(result["benchmark"])))
        return result
