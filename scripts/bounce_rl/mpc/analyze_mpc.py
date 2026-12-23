"""Analyze MPC survival results or monitor decision timings from saved reports."""
import argparse
import csv
from datetime import datetime
import time
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return max(0., center - margin), min(1., center + margin)


def rate_text(rows):
    n = len(rows)
    k = sum(row["full_survival"] for row in rows)
    low, high = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f} %, IC 95 % {100 * low:.0f}–{100 * high:.0f} %)"


def survival_at(row, time):
    # A failure exactly on the deadline is still a failure.
    return row["survival_s"] > time + 1e-7 or (row["full_survival"] and row["duration_s"] >= time - 1e-7)


def render(source, destination):
    rows = json.loads((source / "cases.json").read_text())
    protocol = json.loads((source / "protocol.json").read_text())
    metadata = json.loads((source / "metadata.json").read_text())
    selected = json.loads((source / "selected.json").read_text())
    trials = json.loads((source / "trials.json").read_text())
    completed = [trial for trial in trials if trial["state"] == "COMPLETE"]
    unique = len({json.dumps(trial["params"], sort_keys=True) for trial in completed})
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"]].append(row)
    baseline, confirmation = groups["baseline"], groups["confirmation"]
    if not baseline or not confirmation:
        raise ValueError("Run validation and confirmation before generating the report.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("cases.csv", "metadata.json", "protocol.json", "trials.json"):
        shutil.copy2(source / name, destination / name)
    exported_mpc = dict(protocol["baseline_mpc"])
    exported_mpc.pop("seed", None)
    exported_mpc.pop("nominal_targets", None)
    exported_mpc.update(selected["settings"]["mpc"])
    exported = {"mpc": exported_mpc, "async": {"planning_lead": None, **selected["settings"]["async"]}}
    (destination / "best_config.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    times = np.linspace(0, protocol["seconds"], 151)
    for label, cases, color in (("Réglage initial", baseline, "#777777"),
                                ("Réglage sélectionné", confirmation, "#246bc0")):
        successes = [sum(survival_at(row, time) for row in cases) for time in times]
        rates = np.array(successes) / len(cases)
        intervals = np.array([wilson(k, len(cases)) for k in successes])
        axes[0].step(times, rates * 100, where="post", label=label, color=color)
        axes[0].fill_between(times, intervals[:, 0] * 100, intervals[:, 1] * 100, color=color, alpha=.12)
    axes[0].set(xlabel="Durée simulée (s)", ylabel="Essais sans échec (%)", ylim=(0, 105),
                title="Confirmation sur des seeds distinctes de la recherche")
    axes[0].legend()
    labels = [str(seed) for seed in sorted({r["seed"] for r in confirmation})]
    axes[1].bar(labels, [r["survival_s"] for r in sorted(confirmation, key=lambda r: r["seed"])], color="#246bc0")
    axes[1].axhline(protocol["seconds"], linestyle="--", color="#b33", label="Durée demandée")
    axes[1].set(xlabel="Seed", ylabel="Survie simulée (s)", title="Variabilité du réglage sélectionné")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(destination / "survival.png", dpi=160)
    plt.close(figure)

    n_full = sum(r["full_survival"] for r in confirmation)
    duration = protocol["seconds"]
    evidence = (f"Le réglage sélectionné tient {duration:g} secondes sur {n_full}/{len(confirmation)} essais de confirmation. "
                + ("Aucune zone de performance fiable à cette durée n’a été identifiée."
                   if n_full < len(confirmation) else
                   "Tous ces essais ont réussi, ce qui reste une observation sur un échantillon limité."))
    text = [f"# Optimisation expérimentale du MPC — {metadata['started'][:10]}", "", evidence, "",
            "![Survie mesurée et variabilité](survival.png)", "",
            "Les bandes ombrées représentent les intervalles de Wilson à 95 %. "
            "Les barres montrent la durée atteinte par chaque essai du réglage sélectionné.", "",
            "## Critère et protocole", "",
            f"Un essai réussit uniquement s’il atteint {duration:g} secondes simulées sans chute de la balle, "
            "contact raquette-sol ni éloignement excessif. Un simple nombre de rebonds validés ne suffit pas. "
            "Les seuils physiques de `BounceConfig` et le modèle MuJoCo restent inchangés.", "",
            "Ce critère suit la demande de survie. Il ne garantit pas à lui seul un jonglage continu, "
            "par exemple si la balle reste posée sur la raquette. Les rebonds effectivement validés sont donc "
            "rapportés séparément. Il s’agit d’une optimisation du contrôleur MPC, sans entraînement de réseau.", "",
            "- Gravité de 9,81 m/s², posture préparée et balle en (0,38, 0, 0,7) m.",
            "- Décision toutes les 40 ms, 20 sous-pas physiques de 2 ms.",
            "- Exécution asynchrone, séquentielle entre essais, sans viewer et sans GIF. "
            "Le script conserve les observations caméra habituelles, le MPC utilise l’état exact.",
            f"- {len(groups['search'])} épisodes de recherche TPE sur les seeds 40 et 41. "
            "Trois finalistes départagés sur les seeds 100 à 104.",
            "- Confirmation du réglage retenu et du réglage initial sur les seeds 200 à 209, "
            "avec alternance de leur ordre d’exécution. "
            "Ces seeds ne servent pas à choisir les hyperparamètres.",
            "- Balayages autour du réglage retenu sur les seeds 300 et 301, sans nouvelle optimisation. "
            "Deux essais par point décrivent une sensibilité, pas une frontière garantie.",
            "- Score de recherche : 10 × taux de réussite + survie minimale normalisée + survie moyenne normalisée.",
            "", f"Machine : {metadata['cpu']}, {metadata['logical_cpus']} processeurs logiques, "
            f"{protocol['threads']} threads de rollout, MuJoCo {metadata['mujoco']}, Optuna {metadata['optuna']}. "
            "Le calendrier asynchrone dépend de la charge CPU. Une seed ne suffit pas à reproduire exactement un essai.",
            "", "## Recherche", "",
            f"{len(completed)} essais Optuna terminés, soit {unique} configurations distinctes, "
            "dont le réglage initial. Les répétitions évaluent aussi la variabilité temporelle. Espace exploré :", "",
            "| Paramètre | Valeurs |", "|---|---|",
            "| Horizon | 10, 15, 20, 25 décisions |",
            "| Candidats par recalcul | 16, 32, 48, 64 |",
            "| Exploration initiale | 0,15, 0,3, 0,5 rad |",
            "| Variation maximale des consignes | 2, 4, 6, 8 rad/s |",
            "| Sommet visé | 0,65, 0,8, 1 m |",
            "| Poids d’orientation | 5, 20, 60 |",
            "| Poids de centrage | 250, 750, 2000 |",
            "| Poids de vitesse latérale | 2, 8, 20 |", "",
            "Le premier calcul garde 64 candidats et 3 itérations. Les recalculs utilisent une itération, "
            "avec une exploration plafonnée à 0,2 rad et une anticipation temporelle automatique. "
            "Cette recherche limitée ne couvre pas toutes les combinaisons et ne démontre pas un optimum global.",
            "", "## Résultats de confirmation", "",
            "| Réglage | Survie complète, intervalle de Wilson | Survie minimale | Survie moyenne | Rebonds moyens |", "|---|---|---:|---:|---:|"]
    for label, cases in (("Initial", baseline), ("Sélectionné", confirmation)):
        text.append(f"| {label} | {rate_text(cases)} | {min(r['survival_s'] for r in cases):.3f} s | "
                    f"{statistics.mean(r['survival_s'] for r in cases):.3f} s | "
                    f"{statistics.mean(r['valid_bounces'] for r in cases):.1f} |")
    finalist_text = ["## Sélection des finalistes", "",
                     "| Essai | Recherche, 2 seeds | Sélection, 5 nouvelles seeds | Survie moyenne en sélection |",
                     "|---|---|---|---:|"]
    for label in dict.fromkeys(r["label"] for r in groups["selection"]):
        training = [r for r in groups["search"] if r["label"] == label]
        selection = [r for r in groups["selection"] if r["label"] == label]
        finalist_text.append(f"| `{label}` | {rate_text(training)} | {rate_text(selection)} | "
                             f"{statistics.mean(r['survival_s'] for r in selection):.3f} s |")
    finalist_text += ["", "Les données de sélection servent à choisir le réglage. "
                      "La confirmation qui suit utilise encore d’autres seeds.", ""]
    position = text.index("## Résultats de confirmation")
    text[position:position] = finalist_text
    text += ["", "Les intervalles supposent des essais indépendants et comparables. "
             "Ils ne couvrent pas les changements de machine, de scène ou de charge CPU.", "",
             "| Durée visée | Réglage initial | Réglage sélectionné |", "|---|---:|---:|"]
    all_success_limits = []
    for time in (.5, 1., 1.5, 2., 3., 4., duration):
        if time > duration:
            continue
        initial = sum(survival_at(r, time) for r in baseline)
        improved = sum(survival_at(r, time) for r in confirmation)
        text.append(f"| {time:g} s | {initial}/{len(baseline)} | {improved}/{len(confirmation)} |")
        if improved == len(confirmation):
            all_success_limits.append(time)
    if all_success_limits:
        text += ["", f"La plus longue durée du tableau tenue par tous les essais de confirmation est "
                 f"**{max(all_success_limits):g} seconde(s)**. Cela ne garantit pas une réussite sur un nouvel essai. "
                 "Les durées courtes peuvent être tenues avant le premier rebond et ne prouvent pas un jonglage."]
    text += ["", "## Réglage sélectionné", "", f"Finaliste retenu : `{selected['label']}`.", "", "```json",
             json.dumps(selected["settings"], indent=2), "```", "",
             "Le réglage est exporté dans [best_config.json](best_config.json). Il n’est pas appliqué aux valeurs "
             "par défaut du contrôleur ni aux notebooks PPO/SAC. L’export fige aussi les autres paramètres "
             "de `MPCConfig`, sauf la seed et la posture nominale qui restent définies par le script.", "", "Pour essayer avec le viewer depuis la racine du dépôt :", "",
             "```bash", f"python scripts/bounce_rl/mpc/run_mpc.py run --config {destination.as_posix()}/best_config.json "
             f"--start-ready --ball-position 0.38 0 0.7 --steps {round(duration / .04)} --seed 200", "```", "",
             "## Limites mesurées autour du réglage retenu", "",
             "Chaque ligne conserve les autres hyperparamètres. Un échec ne prouve pas qu’aucun autre "
             "réglage ne pourrait fonctionner à cette valeur. Les performances ne sont pas nécessairement "
             "monotones : davantage de candidats ou un horizon plus long peut aussi retarder les corrections.", "",
             "`offset=dx,dy` décale la position initiale de la balle en mètres. `ball_z` change sa hauteur "
             "initiale absolue. `xml_initial` reprend la pose du robot et la position de balle du XML. "
             "`10_seconds` prolonge la durée demandée à 10 secondes. Ces essais de sensibilité ne servent "
             "pas à modifier le réglage après la confirmation.", "",
             "| Variation | Survie complète | Survie moyenne | Meilleure série |", "|---|---|---:|---:|"]
    for phase in ("limits", "stress", "extended"):
        by_label = defaultdict(list)
        for row in groups[phase]:
            by_label[row["label"]].append(row)
        for label, cases in by_label.items():
            text.append(f"| `{label}` | {rate_text(cases)} | "
                        f"{statistics.mean(r['survival_s'] for r in cases):.3f} s | {max(r['best_streak'] for r in cases)} |")
    text += ["", "## Coût de calcul", "",
             "| Réglage | Planification moyenne | Facteur temps simulé / temps réel | Plans en retard | Pas avec buffer épuisé |",
             "|---|---:|---:|---:|---:|"]
    for label, cases in (("Initial", baseline), ("Sélectionné", confirmation)):
        text.append(f"| {label} | {statistics.mean(r['planning_ms'] for r in cases):.1f} ms | "
                    f"{statistics.mean(r['real_time_factor'] for r in cases):.3f} | "
                    f"{sum(r['late_plans'] for r in cases)} | {sum(r['exhausted_steps'] for r in cases)} |")
    failures = defaultdict(int)
    for row in rows:
        if row["failure"]:
            failures[row["failure"]] += 1
    text += ["", "La moyenne de planification inclut le premier calcul. Le facteur temps réel exclut "
             "la préparation du premier buffer et la fermeture du contrôleur. Un calcul supérieur à 40 ms "
             "peut être compatible avec l’exécution du buffer en parallèle. Cela ne certifie pas une commande "
             "sur robot réel, ni les mêmes performances avec le viewer ou l’enregistrement GIF. "
             "Un facteur temps réel moyen proche de 1 ne garantit pas non plus le respect de chaque échéance de 40 ms.", "",
             "## Causes des échecs sur l’ensemble des épisodes", "",
             "| Cause | Nombre |", "|---|---:|",
             f"| Balle sous le seuil de chute | {failures['ball_fell']} |",
             f"| Raquette au sol | {failures['paddle_ground_contact']} |",
             f"| Balle trop loin | {failures['ball_too_far']} |", "",
             "## Portée des résultats", "",
             "Les plages testées décrivent le comportement de ce contrôleur sur cette machine. "
             "Elles ne définissent pas de seuil universel à partir duquel le jonglage serait garanti. "
             "Une réussite à 6 secondes ne démontre pas une stabilité indéfinie. "
             "Les balayages de deux seeds par point restent exploratoires et demandent davantage de réplications "
             "avant de retenir une zone de fonctionnement.", "",
             "Le contrôleur utilise l’état exact du simulateur. La perception caméra, les délais de communication "
             "du robot réel, le bruit des capteurs et les erreurs de calibration ne sont pas évalués ici. "
             "Les masses, les contacts, les gains des servomoteurs et le pas physique n’ont pas été optimisés.", "",
             "## Données et reproduction", "",
             f"{len(rows)} épisodes mesurés. Les échecs physiques restent dans les résultats. "
             "Les erreurs logicielles arrêtent l’expérience et ne sont pas assimilées à des chutes.", "",
             "- [Tous les épisodes et leurs paramètres](cases.csv)",
             "- [Essais Optuna](trials.json)", "- [Protocole](protocol.json)", "- [Machine et empreintes des sources](metadata.json)",
             f"- Rapports détaillés, journaux et instantané des sources dans `{source.as_posix()}`.", "",
             "```bash", "python scripts/bounce_rl/mpc/optimize_mpc.py multi --output runs/mpc_search/nouvelle_etude --trials 32",
             "python scripts/bounce_rl/mpc/analyze_mpc.py summary --input runs/mpc_search/nouvelle_etude --output reports/mpc_nouvelle_etude",
             "```", "", "Une étude existante peut être reprise avec le même dossier. Pour une nouvelle réplication "
             "indépendante, utiliser un autre dossier. Le cache ne constitue pas un nouvel essai.", ""]
    (destination / "README.md").write_text("\n".join(text), encoding="utf-8")
    print(destination / "README.md")



ROOT = Path(__file__).resolve().parents[3]


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def average_ms(total_seconds, count):
    return 1000. * total_seconds / count if count else None


def report_timings(report):
    steps = report["steps"]
    actions = [step["action_seconds"] for step in steps if step.get("action_seconds") is not None]
    if report.get("control_mode") == "synchronous":
        plans = [step["planning_seconds"] for step in steps if step.get("planning_seconds") is not None]
    else:
        # A step repeats the most recent planning_seconds value while executing
        # its buffer. Only distinct received plans belong in the planning mean.
        plans = [plan["planning_seconds"] for plan in report.get("planning_records", [])
                 if plan.get("status") != "bootstrap"]
    return dict(decisions=len(steps), decision_wall_total_s=report["wall_time_s"],
                controller_actions=len(actions), controller_action_total_s=sum(actions),
                replans=len(plans), replanning_compute_total_s=sum(plans),
                mean_wall_ms_per_decision=average_ms(report["wall_time_s"], len(steps)),
                mean_controller_action_ms=average_ms(sum(actions), len(actions)),
                mean_replanning_compute_ms=average_ms(sum(plans), len(plans)),
                bootstrap_wall_ms=1000. * report.get("bootstrap_wall_time_s", 0.))


def aggregate(timings):
    decisions = sum(row["decisions"] for row in timings)
    actions = sum(row["controller_actions"] for row in timings)
    plans = sum(row["replans"] for row in timings)
    return dict(executed_decisions=decisions, controller_actions=actions, received_replans=plans,
                mean_wall_ms_per_decision=average_ms(sum(row["decision_wall_total_s"] for row in timings
                                                        if row["decisions"]), decisions),
                mean_controller_action_ms=average_ms(sum(row["controller_action_total_s"] for row in timings), actions),
                mean_replanning_compute_ms=average_ms(sum(row["replanning_compute_total_s"] for row in timings), plans))


def update(directory):
    directory = directory.resolve()
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    cases_path = directory / "cases.json"
    rows = json.loads(cases_path.read_text(encoding="utf-8")) if cases_path.exists() else []
    cache_path = directory / "decision_timing_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    values, enriched = {}, []
    for row in rows:
        path = directory / "episodes" / row["id"] / "report.json"
        if not path.exists():
            path = ROOT / row["report"].replace("\\", "/")
        info = path.stat()
        stamp = [info.st_size, info.st_mtime_ns]
        cached = cache.get(row["id"])
        if cached is None or cached["stamp"] != stamp:
            cached = dict(stamp=stamp, timings=report_timings(json.loads(path.read_text(encoding="utf-8"))))
            cache[row["id"]] = cached
        values[row["id"]] = cached["timings"]
        enriched.append({**row, **cached["timings"]})
    summary = {**status, **aggregate(list(values.values())),
               "timing_updated": datetime.now().isoformat(), "timing_configurations": len(values),
               "measurement_notes": [
                   "mean_wall_ms_per_decision = elapsed episode wall time / executed decisions. "
                   "Includes rendering, logging and intentional cadence sleeps. Excludes initial bootstrap and shutdown.",
                   "mean_controller_action_ms measures buffer retrieval/command submission only. "
                   "It excludes the parallel planning work and the environment step.",
                   "mean_replanning_compute_ms measures distinct received MPC replans, excluding bootstrap. "
                   "A replan produces multiple buffered decisions and is not one decision's latency.",
                   "Pure decision computation time excluding sleeps/environment overhead cannot be recovered "
                   "from the existing reports. No estimates are substituted for that missing measurement.",
                   "Overall means are weighted by the number of decisions, actions or replans, respectively."]}
    if status.get("best"):
        best_id = status["best"]["id"]
        summary["best"] = {**status["best"], **values.get(best_id, {})}
    summary["last_configuration"] = {"id": rows[-1]["id"], **values[rows[-1]["id"]]} if rows else None
    atomic_json(cache_path, cache)
    atomic_json(directory / "decision_timing.json", summary)
    if enriched:
        path = directory / "decision_timings.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(enriched[0]))
            writer.writeheader()
            writer.writerows(enriched)
        temporary.replace(path)
    return summary



def configure_timing(parser):
    parser.add_argument("--input", type=Path, required=True, help="Running or completed large MPC study folder.")
    parser.add_argument("--watch", type=float, default=0., help="Refresh every N seconds. Default: one update.")


def timing(args, parser):
    if not math.isfinite(args.watch) or args.watch < 0:
        parser.error("--watch must be finite and nonnegative.")
    while True:
        summary = update(args.input)
        if not args.watch:
            print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
            break
        print(f"{summary['configurations_completed']}/{summary['configurations_target']} "
              f"| mean decision wall time: {summary['mean_wall_ms_per_decision']} ms "
              f"| mean replan compute: {summary['mean_replanning_compute_ms']} ms", flush=True)
        if summary["state"] in ("complete", "failed", "interrupted"):
            break
        time.sleep(args.watch)


def configure_summary(parser):
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)


def summary(args, parser):
    render(args.input, args.output)


def configure_benchmark(parser):
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Archived reference mpc.py.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--execution", action="store_true", help="Also replay commands to compare rendering and logging.")
    parser.add_argument("--episodes", action="store_true", help="Also run one six-second async episode per alternative.")


def benchmark(args, parser):
    if args.samples < 1 or args.repeats < 1:
        parser.error("samples and repeats must be positive.")
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark as compare
    compare(args.report, args.baseline, args.output, args.samples, args.repeats)
    if args.execution:
        from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_execution
        benchmark_execution(args.report, args.output.with_name(args.output.stem + "_execution.json"), args.repeats)
    if args.episodes:
        from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_episodes
        benchmark_episodes(args.report, args.baseline, args.output.with_name(args.output.stem + "_episodes.json"))


def configure_vision_compare(parser):
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cameras", nargs="+", default=["overview_cam"])
    parser.add_argument("--sync", action="store_true", help="Use synchronous planning to remove asynchronous handoff scheduling.")


def vision_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_vision
    compare_vision(args.config, args.output, args.seconds, args.seed, args.sync, args.width, args.height, args.cameras)


def configure_robust_compare(parser):
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robust-config", type=Path)
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timing-report", type=Path, help="Prior stereo report for paired worker timings.")
    parser.add_argument("--reference-planner", type=Path, help="Archived mpc.py to check nominal compatibility.")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)


def robust_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    if args.timing_only and args.timing_report is None:
        parser.error("--timing-only requires --timing-report")
    if args.timing_report is not None:
        from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_robust
        benchmark_robust(args.config, args.timing_report, args.output / "planning_benchmark.json",
                args.samples, args.repeats, args.robust_config, args.reference_planner)
    if args.timing_only:
        return
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_robust
    compare_robust(args.config, args.output, args.seconds, args.seed, args.robust_config)


def trajectory_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_trajectory
    from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_trajectory
    if args.timing_only and args.timing_report is None:
        parser.error("--timing-only requires --timing-report")
    if not args.timing_only:
        compare_trajectory(args.config, args.output, args.seconds, args.seed, args.rendezvous_weight)
    if args.timing_report is not None:
        benchmark_trajectory(args.config, args.timing_report, args.output / "paired_timing.json",
                args.samples, args.repeats, args.rendezvous_weight)


def hybrid_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_hybrid
    if args.timing_only and args.timing_report is None:
        parser.error("--timing-only requires --timing-report")
    if not args.timing_only:
        compare_hybrid(args.config, args.output, args.seconds, args.seed, args.hybrid_config)
    if args.timing_report is not None:
        from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_hybrid
        benchmark_hybrid(args.timing_report, args.output / "paired_timing.json", args.samples,
                         args.repeats, args.hybrid_config)


def covariance_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_covariance
    if args.timing_only and args.timing_report is None:
        parser.error("--timing-only requires --timing-report")
    if not args.timing_only:
        compare_covariance(args.config, args.output, args.seconds, args.seed, args.risk_config, args.hybrid_config)
    if args.timing_report is not None:
        from so101_robotic_learning.bounce_rl.mpc.benchmark import benchmark_covariance
        benchmark_covariance(args.timing_report, args.output / "paired_timing.json",
                             args.samples, args.repeats, args.risk_config)


def calibration_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_camera_calibration
    compare_camera_calibration(args.config, args.camera_calibration, args.output, args.seconds,
                               args.seed, args.hybrid_config)


def camera_rate_compare(args, parser):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from so101_robotic_learning.bounce_rl.mpc.evaluation import compare_camera_rates
    compare_camera_rates(args.config, args.camera_calibration, args.output, args.seconds,
                         args.seed, args.hybrid_config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("summary", help="Export survival graphs and a Markdown report after validation.")
    configure_summary(command)
    command.set_defaults(handler=summary, command_parser=command)
    command = commands.add_parser("timing", help="Export decision timings, optionally watching a running study.")
    configure_timing(command)
    command.set_defaults(handler=timing, command_parser=command)
    command = commands.add_parser("benchmark", help="Compare planner optimizations on identical recorded states.")
    configure_benchmark(command)
    command.set_defaults(handler=benchmark, command_parser=command)
    command = commands.add_parser("vision-compare", help="Compare exact and RGB-estimated ball state in closed loop.")
    configure_vision_compare(command)
    command.set_defaults(handler=vision_compare, command_parser=command)
    command = commands.add_parser("robust-compare", help="Compare nominal and robust async MPC with stereo.")
    configure_robust_compare(command)
    command.set_defaults(handler=robust_compare, command_parser=command)
    command = commands.add_parser("trajectory-compare", help="Compare raw, ballistic history and interception cost.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seconds", type=float, default=6.)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--rendezvous-weight", type=float, default=500.)
    command.add_argument("--timing-report", type=Path)
    command.add_argument("--timing-only", action="store_true")
    command.add_argument("--samples", type=int, default=12)
    command.add_argument("--repeats", type=int, default=3)
    command.set_defaults(handler=trajectory_compare, command_parser=command)
    command = commands.add_parser("hybrid-compare", help="Compare ballistic history and hybrid state/covariance estimation with stereo.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seconds", type=float, default=10.)
    command.add_argument("--seed", type=int, default=84)
    command.add_argument("--hybrid-config", type=Path)
    command.add_argument("--timing-report", type=Path)
    command.add_argument("--timing-only", action="store_true")
    command.add_argument("--samples", type=int, default=12)
    command.add_argument("--repeats", type=int, default=3)
    command.set_defaults(handler=hybrid_compare, command_parser=command)
    command = commands.add_parser("covariance-compare", help="Compare nominal and covariance impact-margin costs using the hybrid observer.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seconds", type=float, default=10.)
    command.add_argument("--seed", type=int, default=84)
    command.add_argument("--risk-config", type=Path)
    command.add_argument("--hybrid-config", type=Path)
    command.add_argument("--timing-report", type=Path)
    command.add_argument("--timing-only", action="store_true")
    command.add_argument("--samples", type=int, default=12)
    command.add_argument("--repeats", type=int, default=3)
    command.set_defaults(handler=covariance_compare, command_parser=command)
    command = commands.add_parser("calibration-compare", help="Compare exact and checkerboard camera extrinsics in vision MPC.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--camera-calibration", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seconds", type=float, default=10.)
    command.add_argument("--seed", type=int, default=84)
    command.add_argument("--hybrid-config", type=Path)
    command.set_defaults(handler=calibration_compare, command_parser=command)
    command = commands.add_parser("camera-rate-compare", help="Compare 25/120 Hz stereo sampling at the configuration's native MPC control rate.")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--camera-calibration", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seconds", type=float, default=10.)
    command.add_argument("--seed", type=int, default=84)
    command.add_argument("--hybrid-config", type=Path)
    command.set_defaults(handler=camera_rate_compare, command_parser=command)
    args = parser.parse_args(argv)
    args.handler(args, args.command_parser)


if __name__ == "__main__":
    main()
