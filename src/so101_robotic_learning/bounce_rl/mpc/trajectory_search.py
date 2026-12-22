"""Sequential, resumable RGB-only trajectory/interception parameter search."""
import hashlib
import json
from pathlib import Path

import numpy as np
import optuna

from ..perception.trajectory import BallisticHistory
from .evaluation import ROOT, run_episode, snapshot_sources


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
