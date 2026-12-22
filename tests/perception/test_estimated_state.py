"""Estimated MPC state must not leak the actual simulator ball state."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from so101_robotic_learning.bounce_rl.perception.monocular import (
    EstimatedBallState, ExternalBallSensor, TrackingLostError,
)
from tests import PROJECT_ROOT


class EstimatedStateTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "assets/mjcf/so101_new_calib copy.xml"))
        self.actual = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.actual)
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.joint = int(self.model.body_jntadr[body])

    def test_bridge_never_reads_ball_coordinates_from_robot_feedback(self):
        bridge = EstimatedBallState(self.model, self.joint)
        class RestrictedArray:
            def __init__(self, source, allowed):
                self.source, self.allowed = source, set(allowed)
            def __getitem__(self, indices):
                if not set(indices).issubset(self.allowed):
                    raise AssertionError("Privileged ball coordinates were read")
                return self.source[indices]
        feedback = SimpleNamespace(
            qpos=RestrictedArray(self.actual.qpos, bridge.robot_qpos),
            qvel=RestrictedArray(self.actual.qvel, bridge.robot_qvel), ctrl=self.actual.ctrl)
        state = bridge.update(feedback, [.4, .01, .7], [.2, -.1, -1.], .12)
        np.testing.assert_array_equal(state.qpos[bridge.ball_qpos:bridge.ball_qpos + 3], [.4, .01, .7])
        np.testing.assert_array_equal(state.qvel[bridge.ball_dof:bridge.ball_dof + 3], [.2, -.1, -1.])

    def test_poisoned_true_ball_and_warmstarts_do_not_change_planner_state(self):
        bridge = EstimatedBallState(self.model, self.joint)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        def capture():
            state = bridge.update(self.actual, [.4, 0, .7], [0, 0, -1], .2)
            result = np.empty(mujoco.mj_stateSize(self.model, spec))
            mujoco.mj_getState(self.model, state, result, spec)
            return result
        before = capture()
        self.actual.qpos[bridge.ball_qpos:bridge.ball_qpos + 7] = np.nan
        self.actual.qvel[bridge.ball_dof:bridge.ball_dof + 6] = np.nan
        self.actual.qacc_warmstart[:] = np.nan
        np.testing.assert_array_equal(capture(), before)
        self.assertTrue(np.isfinite(before).all())
        np.testing.assert_array_equal(bridge.data.qacc_warmstart, 0)

    def test_missing_detection_uses_prediction_then_stops_without_truth_fallback(self):
        class Renderer:
            def __init__(self, *args, **kwargs):
                pass
            def update_scene(self, *args, **kwargs):
                pass
            def render(self):
                return np.zeros((72, 128, 3), dtype=np.uint8)
            def close(self):
                pass
        with patch("mujoco.Renderer", Renderer):
            sensor = ExternalBallSensor(self.model, self.actual, width=128, height=72)
        self.addCleanup(sensor.close)
        # A camera scene with a timestamp only: ball qpos/qvel access would fail.
        scene = SimpleNamespace(time=0.)
        sensor.tracker.detect = lambda *_: dict(position=np.array([.4, 0, .7]), diameter=12.)
        first = sensor.capture(scene)
        np.testing.assert_array_equal(first.velocity, 0)
        sensor.tracker.detect = lambda *_: None
        scene.time = .04
        predicted = sensor.capture(scene)
        self.assertFalse(predicted.measured)
        np.testing.assert_allclose(predicted.position, first.position + .5 * .04 ** 2 * self.model.opt.gravity)
        scene.time = .2
        with self.assertRaises(TrackingLostError):
            sensor.capture(scene)
