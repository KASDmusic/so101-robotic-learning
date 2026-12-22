"""Single-episode or repeated-validation TPE search for the async MPC.

Every case runs run_mpc.py unchanged physics in its own process. Jobs must stay
sequential because CPU contention changes asynchronous plan handoff times.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback

import mujoco
import optuna

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig


def survived(report, duration):
    """Task success is full duration without any failure, not bounce success."""
    metrics = report["task_metrics"]
    return (metrics["elapsed_sim_time_s"] >= duration - 1e-7
            and not metrics.get("termination_reason") and not metrics.get("fell", False)
            and not metrics.get("paddle_ground_contact", False) and not metrics.get("ball_too_far", False))


def summarize(rows, duration):
    fractions = [min(1., r["survival_s"] / duration) for r in rows]
    rate = statistics.mean(r["full_survival"] for r in rows)
    return dict(cases=len(rows), full_successes=sum(r["full_survival"] for r in rows),
                success_rate=rate, min_survival_s=min(r["survival_s"] for r in rows),
                mean_survival_s=statistics.mean(r["survival_s"] for r in rows),
                mean_bounces=statistics.mean(r["valid_bounces"] for r in rows),
                score=10 * rate + min(fractions) + statistics.mean(fractions))


def trial_settings(params):
    return {"mpc": {key: value for key, value in params.items() if key != "replan_population"},
            "async": {"replan_population": params.get("replan_population", 32), "replan_iterations": 1}}


class Experiment:
    def __init__(self, directory, seconds, threads):
        self.directory, self.seconds, self.threads = directory.resolve(), seconds, threads
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cases_path = self.directory / "cases.json"
        self.rows = json.loads(self.cases_path.read_text()) if self.cases_path.exists() else []

    def save(self):
        self.cases_path.write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        if self.rows:
            with (self.directory / "cases.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)

    def case(self, settings, seed, phase, label, position=(.38, 0., .7), seconds=None, ready=True):
        seconds = self.seconds if seconds is None else seconds
        settings = json.loads(json.dumps(settings))
        settings.setdefault("mpc", {})["threads"] = self.threads
        key = dict(settings=settings, seed=seed, phase=phase, label=label, position=position,
                   seconds=seconds, ready=ready)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        cached = [row for row in self.rows if row["id"] == digest]
        if cached:
            return cached[0]
        destination = self.directory / "episodes" / digest
        destination.mkdir(parents=True, exist_ok=True)
        config = destination / "config.json"
        config.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        report_path = destination / "report.json"
        command = [sys.executable, str(ROOT / "scripts/bounce_rl/mpc/run_mpc.py"), "run", "--headless",
                   "--steps", str(round(seconds / .04)), "--seed", str(seed), "--config", str(config),
                   "--report", str(report_path)]
        if ready:
            command.append("--start-ready")
        if position is not None:
            command += ["--ball-position", *map(str, position)]
        with (destination / "stdout.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=max(180, seconds * 20))
        report = json.loads(report_path.read_text())
        actual_duration = round(seconds / .04) * report["decision_interval_s"]
        if abs(actual_duration - seconds) > 1e-7:
            raise ValueError("The scene no longer uses a 40 ms decision interval.")
        metrics = report["task_metrics"]
        row = dict(id=digest, phase=phase, label=label, seed=seed, duration_s=seconds,
                   initial_position=json.dumps(position), ready=ready,
                   full_survival=survived(report, seconds), survival_s=metrics["elapsed_sim_time_s"],
                   failure=metrics.get("termination_reason"), valid_bounces=metrics["valid_bounces"],
                   best_streak=metrics["max_consecutive_bounces"],
                   planning_ms=report["planning_mean_s"] * 1000,
                   real_time_factor=report["real_time_factor"], late_plans=report["late_plans"],
                   exhausted_steps=report["buffer_exhausted_steps"],
                   settings=json.dumps(settings, sort_keys=True), report=str(report_path.relative_to(ROOT)))
        self.rows.append(row)
        self.save()
        print(f"{phase:12} {label:22} seed={seed:3} survival={row['survival_s']:.3f}/{seconds:g}s "
              f"success={row['full_survival']} bounces={row['valid_bounces']}", flush=True)
        return row


def search(experiment, study, trials):
    if not study.trials:
        study.enqueue_trial(dict(horizon=15, replan_population=32, noise_std=.3,
                                 max_target_rate=6., target_height=.8, upright_weight=20.,
                                 interception_weight=750., lateral_velocity_weight=8.))
    def objective(trial):
        params = dict(horizon=trial.suggest_categorical("horizon", [10, 15, 20, 25]),
                      replan_population=trial.suggest_categorical("replan_population", [16, 32, 48, 64]),
                      noise_std=trial.suggest_categorical("noise_std", [.15, .3, .5]),
                      max_target_rate=trial.suggest_categorical("max_target_rate", [2., 4., 6., 8.]),
                      target_height=trial.suggest_categorical("target_height", [.65, .8, 1.]),
                      upright_weight=trial.suggest_categorical("upright_weight", [5., 20., 60.]),
                      interception_weight=trial.suggest_categorical("interception_weight", [250., 750., 2000.]),
                      lateral_velocity_weight=trial.suggest_categorical("lateral_velocity_weight", [2., 8., 20.]))
        rows = [experiment.case(trial_settings(params), seed, "search", f"trial_{trial.number:03}")
                for seed in (40, 41)]
        summary = summarize(rows, experiment.seconds)
        trial.set_user_attr("summary", summary)
        return summary["score"]
    remaining = max(0, trials - len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])))
    if remaining:
        study.optimize(objective, n_trials=remaining)
    (experiment.directory / "trials.json").write_text(json.dumps([
        dict(number=t.number, params=t.params, score=t.value, state=t.state.name,
             summary=t.user_attrs.get("summary")) for t in study.trials], indent=2), encoding="utf-8")


def validate(experiment, study):
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise ValueError("No completed search trials. Run --phase search first.")
    finalists, seen = [], set()
    for trial in sorted(complete, key=lambda t: t.value, reverse=True):
        settings = trial_settings(trial.params)
        key = json.dumps(settings, sort_keys=True)
        if key not in seen:
            finalists.append((f"trial_{trial.number:03}", settings))
            seen.add(key)
        if len(finalists) == 3:
            break
    ranked = []
    for label, settings in finalists:
        rows = [experiment.case(settings, seed, "selection", label) for seed in range(100, 105)]
        ranked.append((summarize(rows, experiment.seconds)["score"], label, settings))
    _, label, best = max(ranked, key=lambda row: row[0])
    best["mpc"]["threads"] = experiment.threads
    (experiment.directory / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    (experiment.directory / "selected.json").write_text(json.dumps(dict(label=label, settings=best), indent=2))
    for seed in range(200, 210):
        order = [("baseline", {}), ("confirmation", best)]
        if seed % 2:
            order.reverse()
        for phase, settings in order:
            experiment.case(settings, seed, phase, label if phase == "confirmation" else "default")
    return best


def limits(experiment, best):
    # One variable at a time around the selected setting, never around a new optimum.
    for field, values in (("horizon", [5, 10, 15, 20, 25, 30]),
                          ("replan_population", [16, 32, 48, 64, 96]),
                          ("max_target_rate", [1., 2., 4., 6.]),
                          ("target_height", [.5, .65, .8, 1.])):
        for value in values:
            modified = json.loads(json.dumps(best))
            modified["async" if field == "replan_population" else "mpc"][field] = value
            for seed in (300, 301):
                experiment.case(modified, seed, "limits", f"{field}={value}")
    for dx, dy in ((-.04, 0), (.04, 0), (0, -.04), (0, .04)):
        for seed in (300, 301):
            experiment.case(best, seed, "stress", f"offset={dx:g},{dy:g}", position=(.38 + dx, dy, .7))
    for height in (.5, .9):
        for seed in (300, 301):
            experiment.case(best, seed, "stress", f"ball_z={height:g}", position=(.38, 0, height))
    for seed in (300, 301):
        experiment.case(best, seed, "stress", "xml_initial", position=None, ready=False)
    for seed in range(300, 305):
        experiment.case(best, seed, "extended", "10_seconds", seconds=10.)


def configure_multi(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=("search", "validate", "limits", "all"), default="all")


def multi(args, parser):
    if (args.trials < 1 or not math.isfinite(args.seconds) or args.seconds <= 0
            or abs(args.seconds / .04 - round(args.seconds / .04)) > 1e-6):
        parser.error("Require positive trials and a duration which is a positive multiple of 40 ms.")
    if args.threads < 1:
        parser.error("threads must be positive.")
    experiment = Experiment(args.output, args.seconds, args.threads)
    protocol = dict(seconds=args.seconds, threads=args.threads, gravity=9.81, frame_skip=20,
                    initial_position=[.38, 0, .7], initial_pose="ready", search_seeds=[40, 41],
                    selection_seeds=list(range(100, 105)), confirmation_seeds=list(range(200, 210)),
                    limits_seeds=[300, 301], paced_async=True, viewer=False, gif=False,
                    objective="10 * success_rate + min_survival_fraction + mean_survival_fraction",
                    baseline_mpc=asdict(MPCConfig()))
    protocol_path = experiment.directory / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError("Output directory already belongs to a different experiment protocol.")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    metadata = experiment.directory / "metadata.json"
    if not metadata.exists():
        sources = experiment.directory / "source_snapshot"
        sources.mkdir(exist_ok=True)
        hashes = {}
        for path in [Path(__file__), ROOT / "scripts/bounce_rl/mpc/run_mpc.py",
                     ROOT / "src/so101_robotic_learning/bounce_rl/mpc/mpc.py",
                     ROOT / "src/so101_robotic_learning/bounce_rl/mpc/async_mpc.py",
                     ROOT / "assets/mjcf/so101_new_calib copy.xml"]:
            hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            shutil.copy2(path, sources / path.name)
        metadata.write_text(json.dumps(dict(started=datetime.now().isoformat(), platform=platform.platform(),
                            cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                            logical_cpus=os.cpu_count(), python=sys.version, mujoco=mujoco.__version__,
                            optuna=optuna.__version__, source_sha256=hashes), indent=2), encoding="utf-8")
    recorded = json.loads(metadata.read_text())
    for relative, expected in recorded["source_sha256"].items():
        relative = relative.replace("\\", "/")
        if relative == "scripts/bounce_rl/mpc/optimize_mpc.py":
            continue  # Phase orchestration is snapshotted separately below.
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed during the experiment: {relative}. Use a new output directory.")
    phase_source = Path(__file__).read_bytes()
    shutil.copy2(Path(__file__), experiment.directory / "source_snapshot" / f"optimize_mpc_{args.phase}.py")
    phase_metadata = json.loads(metadata.read_text())
    phase_metadata.setdefault("phase_source_sha256", {})[args.phase] = hashlib.sha256(phase_source).hexdigest()
    metadata.write_text(json.dumps(phase_metadata, indent=2), encoding="utf-8")
    storage = "sqlite:///" + (experiment.directory / "study.sqlite3").as_posix()
    study = optuna.create_study(study_name="async_mpc_survival", storage=storage,
                               direction="maximize", load_if_exists=True,
                               sampler=optuna.samplers.TPESampler(seed=20261218, n_startup_trials=8))
    if args.phase in ("search", "all"):
        search(experiment, study, args.trials)
    if args.phase in ("validate", "all"):
        best = validate(experiment, study)
    else:
        best_path = experiment.directory / "best_config.json"
        best = json.loads(best_path.read_text()) if best_path.exists() else None
    if args.phase in ("limits", "all"):
        if best is None:
            parser.error("Run validate before limits.")
        limits(experiment, best)


PARAMETERS = ("horizon", "replan_population", "noise_std", "max_target_rate", "target_height",
              "upright_weight", "interception_weight", "lateral_velocity_weight")
SPACE = dict(horizon=[5, 8, 10, 12, 15, 20, 25], replan_population=[16, 24, 32, 48, 64, 96],
             noise_std=dict(low=.06, high=.5, log=True), max_target_rate=dict(low=.5, high=8., log=True),
             target_height=dict(low=.5, high=1.1), upright_weight=dict(low=1., high=80., log=True),
             interception_weight=dict(low=100., high=3000., log=True),
             lateral_velocity_weight=dict(low=.5, high=40., log=True))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class AtomicExperiment(Experiment):
    def save(self):
        atomic_json(self.cases_path, self.rows)
        if self.rows:
            path = self.directory / "cases.csv"
            temporary = path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            temporary.replace(path)


def settings_from_params(params, threads):
    values = asdict(MPCConfig())
    values.pop("seed")
    values.pop("nominal_targets")
    values.update({key: value for key, value in params.items() if key != "replan_population"})
    values["threads"] = threads
    # Validate before launching a process. Seed/initial pose come from the runner.
    MPCConfig(**values)
    return {"mpc": values, "async": dict(replan_population=params["replan_population"],
                                         replan_iterations=1, planning_lead=None)}


def signature(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def score(row, duration):
    # One physical timestep of survival outweighs the entire bounce tiebreaker.
    return (10. * row["full_survival"] + 2. * min(row["survival_s"] / duration, 1.)
            + 1e-6 * min(row["valid_bounces"], 10))


def suggest(trial):
    return {name: trial.suggest_categorical(name, domain) if isinstance(domain, list)
            else trial.suggest_float(name, **domain) for name, domain in SPACE.items()}


def anchors():
    original = dict(horizon=15, replan_population=32, noise_std=.3, max_target_rate=6.,
                    target_height=.8, upright_weight=20., interception_weight=750., lateral_velocity_weight=8.)
    promising = dict(horizon=10, replan_population=48, noise_std=.15, max_target_rate=2.,
                     target_height=.65, upright_weight=5., interception_weight=750., lateral_velocity_weight=20.)
    result = [original, promising]
    for horizon, population, rate in ((5, 48, 2.), (10, 64, 2.), (10, 48, 1.),
                                       (5, 64, 1.), (8, 32, 1.), (8, 64, .75)):
        result.append({**promising, "horizon": horizon, "replan_population": population, "max_target_rate": rate})
    return result


class LargeSearch:
    def __init__(self, args):
        self.args = args
        self.directory = args.output.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.experiment = AtomicExperiment(self.directory, args.seconds, args.threads)
        self.started = time.perf_counter()
        self.initial_count = len(self.experiment.rows)
        self.study = None
        self.current_trial = None
        self.state = "starting"
        self.error = None

    def export(self):
        rows = self.experiment.rows
        ordered = sorted(rows, key=lambda row: score(row, self.args.seconds), reverse=True)
        elapsed = time.perf_counter() - self.started
        fresh = len(rows) - self.initial_count
        remaining = max(0, self.args.configurations - len(rows))
        best = ordered[0] if ordered else None
        status = dict(state=self.state, pid=os.getpid(), updated=datetime.now().isoformat(),
                      configurations_completed=len(rows), configurations_target=self.args.configurations,
                      episodes_per_configuration=1, seed=self.args.seed, seconds=self.args.seconds,
                      successful_configurations=sum(row["full_survival"] for row in rows),
                      current_trial=self.current_trial, session_elapsed_s=elapsed,
                      estimated_remaining_s=elapsed / fresh * remaining if fresh else None,
                      best=None if best is None else dict(id=best["id"], survival_s=best["survival_s"],
                                                          valid_bounces=best["valid_bounces"],
                                                          full_survival=best["full_survival"]), error=self.error)
        atomic_json(self.directory / "status.json", status)
        if best:
            atomic_json(self.directory / "best_config.json", json.loads(best["settings"]))
        if self.study is not None:
            trials = [dict(number=t.number, state=t.state.name, score=t.value, params=t.params,
                           config_signature=t.user_attrs.get("config_signature"),
                           episode_id=t.user_attrs.get("episode_id"), reason=t.user_attrs.get("reason"))
                      for t in self.study.trials]
            atomic_json(self.directory / "trials.json", trials)
        lines = ["# Recherche MPC approfondie — un épisode par configuration", "",
                 f"État : **{self.state}**. {len(rows)}/{self.args.configurations} configurations distinctes terminées.",
                 f"Un seul épisode de {self.args.seconds:g} secondes simulées par configuration, seed {self.args.seed}.", "",
                 "La gravité, la posture initiale et les critères de fin restent ceux de l’étude précédente. "
                 "Aucune répétition multiseed, validation répétée ni évaluation supplémentaire n’est lancée.", "",
                 f"Configurations ayant tenu toute la durée : {status['successful_configurations']}.", "",
                 "Une réussite est une observation unique. Elle ne permet pas de mesurer la fiabilité du réglage.", "",
                 "## Meilleures observations", "",
                 "| Configuration | Survie (s) | Épisode complet | Rebonds valides | Série maximale | Calcul moyen (ms) |",
                 "|---|---:|---|---:|---:|---:|"]
        for row in ordered[:15]:
            lines.append(f"| `{row['id']}` | {row['survival_s']:.3f} | {row['full_survival']} | "
                         f"{row['valid_bounces']} | {row['best_streak']} | {row['planning_ms']:.1f} |")
        lines += ["", "Le classement privilégie la survie complète, puis la durée observée. "
                  "Un très faible bonus départage les égalités selon les rebonds valides.", "",
                  "- [État et estimation du temps restant](status.json)",
                  "- [Tous les épisodes](cases.csv)", "- [Configurations Optuna](trials.json)",
                  "- [Meilleure configuration observée](best_config.json)", "- [Protocole](protocol.json)", "",
                  "## Espace de recherche", "", "```json", json.dumps(SPACE, indent=2), "```", ""]
        temporary = self.directory / "README.md.tmp"
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(self.directory / "README.md")

    def initialize(self):
        protocol = dict(configurations=self.args.configurations, episodes_per_configuration=1,
                        seed=self.args.seed, seconds=self.args.seconds, threads=self.args.threads,
                        initial_position=[.38, 0., .7], initial_pose="ready", gravity=9.81,
                        frame_skip=20, baseline_mpc=asdict(MPCConfig()), search_space=SPACE,
                        sampler="multivariate TPE", sampler_seed=20261219,
                        startup_trials=50, additional_validation=False)
        path = self.directory / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("The output directory belongs to another protocol. Use a new directory.")
        atomic_json(path, protocol)
        paths = [Path(__file__),
                 ROOT / "scripts/bounce_rl/mpc/run_mpc.py",
                 ROOT / "src/so101_robotic_learning/bounce_rl/mpc/mpc.py",
                 ROOT / "src/so101_robotic_learning/bounce_rl/mpc/async_mpc.py",
                 ROOT / "src/so101_robotic_learning/bounce_rl/env/bounce_env.py",
                 ROOT / "src/so101_robotic_learning/bounce_rl/env/bounce_events.py",
                 ROOT / "assets/mjcf/so101_new_calib copy.xml"]
        hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        path = self.directory / "metadata.json"
        if path.exists():
            if json.loads(path.read_text())["source_sha256"] != hashes:
                raise ValueError("Sources changed since this study started. Use a new output directory.")
        else:
            atomic_json(path, dict(started=datetime.now().isoformat(), platform=platform.platform(),
                                   cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                                   logical_cpus=os.cpu_count(), python=sys.version, source_sha256=hashes))
            snapshot = self.directory / "source_snapshot"
            for source in paths:
                target = snapshot / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        storage = "sqlite:///" + (self.directory / "study.sqlite3").as_posix()
        self.study = optuna.create_study(study_name="mpc_single_episode_large", storage=storage,
                                        direction="maximize", load_if_exists=True,
                                        sampler=optuna.samplers.TPESampler(seed=20261219, multivariate=True,
                                                                         n_startup_trials=50, n_ei_candidates=48))
        # A previous interrupted trial must not silently trigger another episode.
        for trial in self.study.get_trials(states=[optuna.trial.TrialState.RUNNING]):
            settings = settings_from_params(trial.params, self.args.threads)
            saved = [r for r in self.experiment.rows
                     if signature(json.loads(r["settings"])) == signature(settings)]
            if not saved:
                raise RuntimeError(f"Trial {trial.number} was interrupted without a saved episode. "
                                   "Inspect its episode directory before resuming, to avoid an unintended repetition.")
            self.study.tell(trial.number, score(saved[0], self.args.seconds))
        if not self.study.trials:
            for params in anchors():
                self.study.enqueue_trial(params, skip_if_exists=True)

    def objective(self, trial):
        self.current_trial = trial.number
        settings = settings_from_params(suggest(trial), self.args.threads)
        key = signature(settings)
        trial.set_user_attr("config_signature", key)
        existing = [t for t in self.study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
                    if t.user_attrs.get("config_signature") == key]
        if existing:
            trial.set_user_attr("reason", f"duplicate_of_{existing[0].number}")
            raise optuna.TrialPruned("Duplicate configuration, no additional episode.")
        self.export()
        row = self.experiment.case(settings, self.args.seed, "search", "cfg_" + key[:16])
        trial.set_user_attr("episode_id", row["id"])
        return score(row, self.args.seconds)

    def run(self):
        lock = self.directory / ".run.lock"
        # Exclusive creation prevents two runners from simulating the same configuration.
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(os.getpid()))
        initialized = False
        try:
            self.initialize()
            initialized = True
            self.state = "running"
            self.export()
            while len(self.experiment.rows) < self.args.configurations:
                self.study.optimize(self.objective, n_trials=1,
                                    callbacks=[lambda *_: self.export()], gc_after_trial=True)
            self.state = "complete"
        except KeyboardInterrupt:
            self.state = "interrupted"
            self.error = "Interrupted. Completed episodes are preserved."
            raise
        except Exception:
            self.state = "failed"
            self.error = traceback.format_exc()
            raise
        finally:
            if initialized:
                self.export()
            lock.unlink()



def configure_single(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configurations", type=int, default=500)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)


def single(args, parser):
    if (args.configurations < 1 or args.threads < 1 or args.seed < 0 or not math.isfinite(args.seconds)
            or args.seconds <= 0 or abs(args.seconds / .04 - round(args.seconds / .04)) > 1e-6):
        parser.error("Require positive counts and duration in multiples of 40 ms, with a nonnegative seed.")
    LargeSearch(args).run()


def trajectory(args, parser):
    from so101_robotic_learning.bounce_rl.mpc.trajectory_search import TrajectorySearch
    TrajectorySearch(args.config, args.calibration_report, args.output, args.trials,
                     args.search_seconds, args.benchmark_seconds, args.seed,
                     args.benchmark_seed, args.top).run()


def covariance(args, parser):
    from so101_robotic_learning.bounce_rl.mpc.trajectory_search import CovarianceSearch
    CovarianceSearch(args.config, args.output, args.trials, args.search_seconds,
                     args.benchmark_seconds, args.seed, args.benchmark_seed,
                     args.top, args.hybrid_config).run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("single", help="One episode per unique configuration, resumable search.")
    configure_single(command)
    command.set_defaults(handler=single, command_parser=command)
    command = commands.add_parser("multi", help="Search, repeated validation and limits exploration.")
    configure_multi(command)
    command.set_defaults(handler=multi, command_parser=command)
    command = commands.add_parser("trajectory", help="Optimize ballistic history and interception with stereo RGB.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--calibration-report", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--trials", type=int, default=12)
    command.add_argument("--search-seconds", type=float, default=3.)
    command.add_argument("--benchmark-seconds", type=float, default=6.)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--benchmark-seed", type=int, default=84)
    command.add_argument("--top", type=int, default=2)
    command.set_defaults(handler=trajectory, command_parser=command)
    command = commands.add_parser("covariance", help="Tune the covariance impact cost with hybrid stereo inputs.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--hybrid-config", type=Path)
    command.add_argument("--trials", type=int, default=16)
    command.add_argument("--search-seconds", type=float, default=6.)
    command.add_argument("--benchmark-seconds", type=float, default=10.)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--benchmark-seed", type=int, default=84)
    command.add_argument("--top", type=int, default=2)
    command.set_defaults(handler=covariance, command_parser=command)
    args = parser.parse_args(argv)
    args.handler(args, args.command_parser)


if __name__ == "__main__":
    main()
