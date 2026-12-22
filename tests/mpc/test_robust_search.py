"""Scenario selection shares uncertainties and preserves private physical state."""
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig, ShootingMPC
from so101_robotic_learning.bounce_rl.mpc.robust import (
    RobustSearchConfig, aggregate_costs, diverse_shortlist,
)
from so101_robotic_learning.bounce_rl.mpc import async_mpc
from so101_robotic_learning.bounce_rl.mpc.evaluation import robust_configurations as configurations
from tests import PROJECT_ROOT


class RobustSearchTests(unittest.TestCase):
    def make_planner(self):
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        config = MPCConfig(horizon=4, knots=2, population=8, elites=2, iterations=1, threads=1,
                           robust=RobustSearchConfig(shortlist=4))
        planner = ShootingMPC(model, config=config)
        self.addCleanup(planner.close)
        return model, data, planner

    def test_configuration_validation_and_json_roundtrip(self):
        for values in ({"shortlist": 2}, {"scenarios": 4}, {"position_std": [0, 0]},
                       {"velocity_std": [0, -.1, 0]}, {"risk_std_weight": -1},
                       {"failure_weight": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                RobustSearchConfig(**values)
        original = MPCConfig(robust={"shortlist": 4, "scenarios": 5})
        restored = MPCConfig(**json.loads(json.dumps(asdict(original))))
        self.assertIsInstance(restored.robust, RobustSearchConfig)
        self.assertEqual(restored.rollouts_per_iteration, 64 + 4 * 4)

    def test_matched_comparison_counts_bootstrap_and_replanning_work(self):
        base = {"mpc": {"population": 64, "iterations": 3},
                "async": {"replan_population": 32, "replan_iterations": 1}}
        variants = configurations(base, RobustSearchConfig(shortlist=8))
        self.assertNotIn("robust", base["mpc"])
        self.assertIsNone(variants["current_nominal"]["mpc"]["robust"])
        protected = MPCConfig(**variants["robust_two_stage"]["mpc"])
        matched = MPCConfig(**variants["nominal_matched_budget"]["mpc"])
        self.assertEqual(protected.rollouts_per_iteration * protected.iterations,
                         matched.rollouts_per_iteration * matched.iterations)
        self.assertEqual(variants["nominal_matched_budget"]["async"]["replan_population"], 64)

        variants = configurations(base, RobustSearchConfig())
        protected = MPCConfig(**variants["robust_population"]["mpc"])
        self.assertEqual(protected.rollouts_per_iteration, 320)
        self.assertEqual(variants["nominal_matched_budget"]["async"]["replan_population"], 160)

    def test_all_sequences_use_robust_scores_to_generate_the_next_population(self):
        _, data, planner = self.make_planner()
        planner.config = replace(planner.config, iterations=2,
                                 robust=RobustSearchConfig(risk_std_weight=0, failure_weight=0))
        planner.rng = Mock(wraps=planner.rng)
        commands_seen, rankings = [], []
        original_score = planner.robust_search.score

        def costs(states, commands):
            if len(commands) == 8:
                # The last candidate is worst nominally, but best over scenarios.
                return np.arange(8, dtype=float)
            self.assertEqual(len(commands), 8 * 4)
            result = np.full((8, 4), 100.)
            result[-1] = 0
            return result.ravel()

        def score(*args):
            commands_seen.append(args[2].copy())
            result = original_score(*args)
            rankings.append(result[0].copy())
            return result

        with patch.object(planner, "_cost", side_effect=costs), \
             patch.object(planner.robust_search, "score", side_effect=score):
            _, info = planner.plan(data)
        self.assertEqual(rankings[0][0], 7)
        self.assertEqual(set(rankings[0]), set(range(8)))
        knots = np.linspace(0, planner.config.horizon - 1, planner.config.knots).astype(int)
        expected = commands_seen[0][rankings[0][:planner.config.elites]][:, knots].mean(axis=0)
        np.testing.assert_array_equal(planner.rng.normal.call_args_list[1].args[0], expected)
        self.assertEqual(info["candidates"], 8 * 5 * 2)
        self.assertEqual(info["scenario_candidates"], 8 * 4 * 2)

    def test_risk_ranking_prefers_consistency_and_rejects_sampled_falls(self):
        costs = np.array([[0., 0., 50.], [8., 8., 8.]])
        failed = np.array([[False, False, True], [False, False, False]])
        scores = aggregate_costs(costs, failed, RobustSearchConfig())
        self.assertLess(scores[1], scores[0])
        nominal = aggregate_costs(costs, failed, RobustSearchConfig(risk_std_weight=0, failure_weight=0))
        np.testing.assert_array_equal(nominal, costs.mean(axis=1))

    def test_shortlist_retains_incumbent_nominal_winner_and_diversity(self):
        commands = np.array([0., .1, .10001, -1., 1., .100001]).reshape(6, 1, 1)
        indices = diverse_shortlist(commands, np.array([5, 0, 1, 2, 3, 4]), 4, [0], np.array([2.]))
        self.assertEqual(set(indices), {0, 1, 3, 4})

    def test_scenarios_are_propagated_before_handoff_without_mutating_input(self):
        model, data, planner = self.make_planner()
        before = {name: getattr(data, name).copy() for name in ("qpos", "qvel", "ctrl", "qacc_warmstart")}
        ensemble = planner.robust_search.prepare(data, planner.config.robust, np.tile(data.ctrl, (2, 1)))
        np.testing.assert_allclose(ensemble["states"][:, 0], .08, atol=1e-12)
        np.testing.assert_allclose(np.sum(ensemble["offsets"], axis=0), 0, atol=1e-15)
        self.assertEqual(ensemble["states"].shape[0], 4)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(data, name), value)

    def test_every_finalist_uses_the_same_scenarios_and_repeated_commands(self):
        _, data, planner = self.make_planner()
        original = planner._rollout
        calls = []
        def capture(data, initial, commands, warmstarts=None):
            if warmstarts is not None:
                groups = initial.reshape(4, 4, -1)
                for group in groups[1:]:
                    np.testing.assert_array_equal(group, groups[0])
                controls = commands.reshape(4, 4, planner.config.horizon, planner.model.nu)
                for group in controls:
                    for sequence in group[1:]:
                        np.testing.assert_array_equal(sequence, group[0])
                calls.append(len(commands))
            return original(data, initial, commands, warmstarts)
        with patch.object(planner, "_rollout", side_effect=capture):
            controls, info = planner.plan(data)
        self.assertEqual(calls, [16])
        self.assertEqual(info["candidates"], 8 + 4 * 4)
        self.assertEqual(info["robust_scenarios"], 5)
        self.assertTrue(np.isfinite(controls).all())
        self.assertTrue(np.all(np.abs(controls[0] - data.ctrl) <= planner.config.max_target_rate * planner.dt + 1e-8))

    def test_async_worker_applies_scenario_search_at_the_handoff(self):
        model, data, planner = self.make_planner()
        async_mpc._initialize_worker(model, 20, planner.config, planner.bounce_config, planner.config)
        self.addCleanup(async_mpc._close_worker)
        state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        plan, info = async_mpc._plan_in_worker(state, np.tile(data.ctrl, (2, 1)),
                                               np.tile(data.ctrl, (planner.config.horizon, 1)))
        self.assertAlmostEqual(plan.start_time, .08)
        self.assertEqual(info["scenario_candidates"], 16)
        self.assertGreater(info["uncertainty_preparation_seconds"], 0)
        self.assertEqual(data.time, 0)
