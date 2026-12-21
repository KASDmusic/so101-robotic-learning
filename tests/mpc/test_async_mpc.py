"""Time alignment, nonblocking execution, expiry and process isolation."""
from concurrent.futures import Future
from pathlib import Path
from time import perf_counter
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.mpc.async_mpc import AsyncMPC, CommandPlan
from so101_robotic_learning.bounce_rl.mpc.mpc import MPCConfig

from tests import PROJECT_ROOT


XML = PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"


class AsyncMPCTests(unittest.TestCase):
    def test_command_buffer_uses_absolute_simulation_times(self):
        controls = np.array([[0.], [1.], [2.]])
        plan = CommandPlan(1., .04, controls)
        controls[:] = 99
        self.assertEqual(plan.at(1.)[0][0], 0.)
        self.assertEqual(plan.at(1.04)[0][0], 1.)
        self.assertFalse(plan.at(1.08)[1])
        self.assertTrue(plan.at(1.12)[1])
        np.testing.assert_array_equal(plan.tail(1.04, 5).ravel(), [1, 2, 2, 2, 2])
        with self.assertRaises(ValueError):
            plan.at(.99)
        with self.assertRaises(ValueError):
            CommandPlan(0, 0, [[0]])
        with self.assertRaises(ValueError):
            CommandPlan(0, .04, [[np.nan]])

    def test_async_process_prediction_and_executor_do_not_mutate_live_state(self):
        model = mujoco.MjModel.from_xml_path(str(XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cfg = MPCConfig(horizon=4, knots=2, population=8, elites=2, iterations=2, threads=1)
        controller = AsyncMPC(model, config=cfg, planning_lead=.08)
        try:
            snapshot = {name: getattr(data, name).copy() for name in
                        ("qpos", "qvel", "ctrl", "qacc_warmstart", "site_xpos")}
            controller.reset(data)
            self.assertEqual(controller.plan_records[0]["candidates"], 16)
            predicted, diagnostics = controller.pending.result(timeout=30)
            self.assertEqual(diagnostics["candidates"], 8)
            self.assertLess(controller.replan_config.noise_std, cfg.noise_std)
            self.assertAlmostEqual(predicted.start_time, .08)
            self.assertEqual(predicted.controls.shape, (4, model.nu))
            self.assertGreater(diagnostics["job_seconds"], 0)
            for name, value in snapshot.items():
                np.testing.assert_array_equal(getattr(data, name), value)
            self.assertEqual(data.time, 0.)

            old_plan = controller.plan
            controller.pending = Future()  # Deliberately never completes.
            with patch.object(controller, "_submit"):
                started = perf_counter()
                action, info = controller.action(data)
                self.assertLess(perf_counter() - started, .1)
                self.assertEqual(info["accepted_plans"], 1)
                self.assertFalse(info["buffer_exhausted"])
                self.assertTrue((abs(action) <= 1).all())

                data.time = .20
                _, info = controller.action(data)
                self.assertTrue(info["buffer_exhausted"])
                self.assertEqual(info["buffer_remaining_steps"], 0)

                # Ready future plans must wait until their handoff boundary.
                data.time = .20
                upcoming = CommandPlan(.28, .04, np.tile(data.ctrl + .1, (4, 1)))
                ready = Future()
                ready.set_result((upcoming, diagnostics))
                controller.pending = ready
                controller.action(data)
                self.assertIs(controller.plan, old_plan)
                self.assertIs(controller.scheduled, upcoming)
                data.time = .28
                action, info = controller.action(data)
                self.assertIs(controller.plan, upcoming)
                self.assertEqual(info["accepted_plans"], 2)
                ctrl = .5 * (action + 1) * (controller.high - controller.low) + controller.low
                np.testing.assert_allclose(ctrl, data.ctrl + .1, atol=1e-6)

                # A plan whose beginning was missed must never be replayed.
                late = Future()
                late.set_result((CommandPlan(.24, .04, upcoming.controls), diagnostics))
                controller.pending = late
                data.time = .32
                _, info = controller.action(data)
                self.assertIs(controller.plan, upcoming)
                self.assertEqual(info["late_plans"], 1)
                self.assertEqual(controller.plan_records[-1]["status"], "late")

            controller.pending = None
            data.time = 0.
            controller.reset(data)
            self.assertAlmostEqual(controller.plan.start_time, 0.)
            self.assertEqual(controller.late_plans, 0)
        finally:
            controller.close()
            controller.close()
        with self.assertRaises(RuntimeError):
            controller.action(data)


if __name__ == "__main__":
    unittest.main()
