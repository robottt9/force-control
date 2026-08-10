import unittest

import numpy as np

from rebot_force_control.controller import (
    CartesianHybridController,
    ControllerConfig,
    rotation_error_world,
)


def _inputs():
    return {
        "position": np.array([0.3, -0.1, 0.4]),
        "rotation": np.eye(3),
        "twist": np.zeros(6),
        "jacobian": np.eye(6),
        "q": np.zeros(6),
        "qvel": np.zeros(6),
        "bias_torque": np.zeros(6),
        "target_position": np.array([0.3, -0.1, 0.4]),
        "target_rotation": np.eye(3),
        "posture_target": np.zeros(6),
        "dt": 0.001,
        "force_mode": False,
        "target_normal_force": 0.0,
        "measured_normal_force": 0.0,
        "surface_coordinate": 0.34,
        "contact_normal": np.array([1.0, 0.0, 0.0]),
        "contact_radius": 0.018,
    }


class ControllerTest(unittest.TestCase):
    def test_rotation_error_is_zero_for_matching_frames(self):
        self.assertTrue(
            np.allclose(rotation_error_world(np.eye(3), np.eye(3)), 0.0)
        )

    def test_zero_error_returns_bias_torque(self):
        controller = CartesianHybridController()
        values = _inputs()
        values["bias_torque"] = np.arange(6, dtype=float) * 0.1
        torque, diagnostics = controller.compute(**values)
        self.assertTrue(np.allclose(torque, values["bias_torque"]))
        self.assertEqual(diagnostics["torque_saturated"], 0.0)

    def test_force_command_increases_when_measured_force_is_low(self):
        controller = CartesianHybridController()
        values = _inputs()
        values.update(force_mode=True, target_normal_force=8.0)
        _, low = controller.compute(**values)
        controller.reset()
        values["measured_normal_force"] = 7.0
        _, near = controller.compute(**values)
        self.assertGreater(low["normal_command"], near["normal_command"])

    def test_wall_force_points_along_positive_x(self):
        controller = CartesianHybridController()
        values = _inputs()
        values.update(force_mode=True, target_normal_force=5.0)
        torque, _ = controller.compute(**values)

        self.assertGreater(torque[0], 0.0)
        self.assertAlmostEqual(torque[1], 0.0)
        self.assertAlmostEqual(torque[2], 0.0)

    def test_joint_torque_is_limited(self):
        config = ControllerConfig(joint_torque_limits=np.ones(6))
        controller = CartesianHybridController(config)
        values = _inputs()
        values["target_position"] = np.array([2.0, -2.0, 2.0])
        torque, diagnostics = controller.compute(**values)
        self.assertLessEqual(float(np.max(np.abs(torque))), 1.0)
        self.assertEqual(diagnostics["torque_saturated"], 1.0)

    def test_invalid_limit_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "joint_torque_limits"):
            ControllerConfig(joint_torque_limits=np.ones(5))


if __name__ == "__main__":
    unittest.main()
