"""MPC plans on private MuJoCo data and returns bounded real motor actions."""
import unittest
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig, ShootingMPC, control_timing, retime_horizon

from tests import PROJECT_ROOT


ROOT = PROJECT_ROOT
XML = ROOT / "assets/mjcf/so101_new_calib copy.xml"


class MPCTests(unittest.TestCase):
    def test_exact_60hz_control_preserves_physical_horizon_and_supports_native_presets(self):
        physics_dt, substeps = control_timing(60)
        self.assertAlmostEqual(physics_dt * substeps, 1 / 60)
        self.assertEqual(substeps, 10)
        horizon, requested = retime_horizon(8, 25, 60)
        self.assertEqual(horizon, 19)
        self.assertAlmostEqual(requested, .32)
        self.assertLess(abs(horizon / 60 - requested), 1 / 120)
        self.assertEqual(retime_horizon(19, 60, 60)[0], 19)
        self.assertEqual(retime_horizon(15, 25, 60)[0], 36)
        self.assertEqual(retime_horizon(19, 60, 25)[0], 8)
        self.assertEqual(retime_horizon(8, 25, 60, seconds=.5)[0], 30)
        for action in (lambda: control_timing(62.5), lambda: control_timing(True),
                       lambda: retime_horizon(8, 25, 60, seconds=float("nan"))):
            with self.assertRaises(ValueError):
                action()
    def test_vectorized_interpolation_matches_numpy_at_knots_and_between_them(self):
        model, data, controller = self.make_controller()
        try:
            rng = np.random.default_rng(42)
            for horizon, count in ((4, 2), (8, 4), (15, 4), (8, 8)):
                controller.config = replace(controller.config, horizon=horizon, knots=count)
                knots = np.linspace(0, horizon - 1, count).astype(int)
                samples = rng.normal(size=(11, count, model.nu))
                expected = np.empty((11, horizon, model.nu))
                for i in range(11):
                    for j in range(model.nu):
                        expected[i, :, j] = np.interp(np.arange(horizon), knots, samples[i, :, j])
                np.testing.assert_array_equal(controller._commands(samples, knots), expected)
        finally:
            controller.close()

    def test_reused_rollout_buffers_match_fresh_outputs_after_command_changes(self):
        model, data, controller = self.make_controller()
        try:
            state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
            mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            original = state.copy()
            for population, offset in ((8, 0.), (8, .03), (12, -.02), (8, .01)):
                commands = np.tile(data.ctrl + offset, (population, controller.config.horizon, 1))
                expected, _ = controller.engine.rollout(
                    model, controller.worker_data, state[None],
                    np.repeat(commands, controller.frame_skip, axis=1),
                    initial_warmstart=data.qacc_warmstart[None])
                actual = controller._rollout(data, state, commands)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(state, original)
        finally:
            controller.close()

    def test_invalid_settings_are_rejected(self):
        for kwargs in ({"population": 1}, {"elites": 1}, {"iterations": 0}, {"knots": 1},
                       {"target_height": .1}, {"target_xy": (0, float("nan"))},
                       {"noise_std": 0}, {"max_target_rate": -1}, {"seed": -1},
                       {"upright_weight": 0}, {"lateral_velocity_weight": float("nan")},
                       {"interception_weight": -1}, {"return_weight": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MPCConfig(**kwargs)

    def make_controller(self):
        model = mujoco.MjModel.from_xml_path(str(XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        config = MPCConfig(horizon=4, knots=2, population=8, elites=2, iterations=1, threads=1)
        return model, data, ShootingMPC(model, config=config)

    def test_planning_preserves_live_state_and_bounds_first_command(self):
        model, data, controller = self.make_controller()
        data.ctrl[-1] = .7
        arrays = ("qpos", "qvel", "qacc_warmstart", "ctrl", "site_xpos", "geom_xpos")
        original = {key: getattr(data, key).copy() for key in arrays}
        try:
            action, info = controller.action(data)
            for key, snapshot in original.items():
                np.testing.assert_array_equal(getattr(data, key), snapshot)
            self.assertEqual(data.time, 0)
            self.assertEqual(action.shape, (model.nu,))
            self.assertTrue(np.isfinite(action).all())
            self.assertTrue((abs(action) <= 1).all())
            ctrl = .5 * (action + 1) * (controller.high - controller.low) + controller.low
            self.assertAlmostEqual(ctrl[-1], data.ctrl[-1], places=6)
            self.assertTrue((abs(ctrl - data.ctrl) <= controller.config.max_target_rate * controller.dt + 1e-6).all())
            self.assertEqual(info["candidates"], 8)
            self.assertTrue(np.isfinite(info["predicted_cost"]))
            # The output is a genuine actuator command, executed by the dynamics.
            data.ctrl[:] = ctrl
            for _ in range(20):
                mujoco.mj_step(model, data)
            self.assertAlmostEqual(data.time, .04)
            controller.reset()
            self.assertIsNone(controller.mean)
        finally:
            controller.close()
            controller.close()
        with self.assertRaises(RuntimeError):
            controller.action(data)

    def test_identical_seed_and_state_produce_identical_plans(self):
        model, data, first = self.make_controller()
        second = ShootingMPC(model, config=first.config)
        try:
            action_a, info_a = first.action(data)
            action_b, info_b = second.action(data)
            np.testing.assert_array_equal(action_a, action_b)
            self.assertEqual(info_a["predicted_cost"], info_b["predicted_cost"])
        finally:
            first.close()
            second.close()

    def test_cost_penalizes_lateral_launches(self):
        model, data, controller = self.make_controller()
        try:
            state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
            mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            states = np.tile(state, (2, controller.config.horizon * controller.frame_skip, 1))
            velocity = 1 + model.nq + controller.ball_dof
            states[:, :, velocity + 2] = 2.5  # Same upward flight in both predictions.
            states[1, :, velocity] = 1.  # Only the second launch drifts sideways.
            controls = np.tile(data.ctrl, (2, controller.config.horizon, 1))
            centered, drifting = controller._cost(states, controls)
            self.assertGreater(drifting - centered, controller.config.lateral_velocity_weight)
        finally:
            controller.close()


if __name__ == "__main__":
    unittest.main()
