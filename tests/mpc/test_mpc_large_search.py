"""Large search runs a unique configuration only once, without physical test runs."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import optuna

from tests import PROJECT_ROOT


ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT / "scripts/bounce_rl/mpc"))
spec = importlib.util.spec_from_file_location("optimize_mpc", ROOT / "scripts/bounce_rl/mpc/optimize_mpc.py")
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


class MPCLargeSearchTests(unittest.TestCase):
    def test_signature_is_stable_across_json_export(self):
        settings = search.settings_from_params(search.anchors()[1], 4)
        self.assertEqual(search.signature(settings), search.signature(json.loads(json.dumps(settings))))

    def test_duplicate_configuration_is_pruned_without_a_second_episode(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), configurations=2, seed=42, threads=4, seconds=6.)
            runner = search.LargeSearch(args)
            runner.study = optuna.create_study(direction="maximize")
            params = search.anchors()[0]
            runner.study.enqueue_trial(params)
            runner.study.enqueue_trial(params)
            def episode(*_):
                row = dict(id="one_episode", survival_s=6., full_survival=True, valid_bounces=3)
                runner.experiment.rows.append(row)
                return row
            with patch.object(runner, "export"), patch.object(runner.experiment, "case", side_effect=episode) as call:
                runner.study.optimize(runner.objective, n_trials=2)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(len(runner.experiment.rows), 1)
            self.assertEqual(runner.study.trials[0].state, optuna.trial.TrialState.COMPLETE)
            self.assertEqual(runner.study.trials[1].state, optuna.trial.TrialState.PRUNED)

    def test_survival_outweighs_bounce_tiebreaker(self):
        short = dict(survival_s=1., full_survival=False, valid_bounces=10)
        longer = dict(survival_s=1.002, full_survival=False, valid_bounces=0)
        complete = dict(survival_s=6., full_survival=True, valid_bounces=0)
        failed_at_end = dict(survival_s=6., full_survival=False, valid_bounces=10)
        self.assertGreater(search.score(longer, 6.), search.score(short, 6.))
        self.assertGreater(search.score(complete, 6.), search.score(failed_at_end, 6.))


if __name__ == "__main__":
    unittest.main()
