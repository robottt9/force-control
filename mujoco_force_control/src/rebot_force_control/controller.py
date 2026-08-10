"""Numerical core for hybrid Cartesian position/force control."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _vector(values, size: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def rotation_error_world(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the small-angle orientation error expressed in world coordinates."""
    target = np.asarray(target, dtype=float).reshape(3, 3)
    current = np.asarray(current, dtype=float).reshape(3, 3)
    relative = target @ current.T
    return 0.5 * np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=float,
    )


@dataclass
class ControllerConfig:
    translational_stiffness: np.ndarray = field(
        default_factory=lambda: np.array([420.0, 420.0, 320.0])
    )
    translational_damping: np.ndarray = field(
        default_factory=lambda: np.array([42.0, 42.0, 32.0])
    )
    rotational_stiffness: np.ndarray = field(
        default_factory=lambda: np.array([22.0, 22.0, 16.0])
    )
    rotational_damping: np.ndarray = field(
        default_factory=lambda: np.array([4.5, 4.5, 3.5])
    )
    force_kp: float = 0.15
    force_ki: float = 4.0
    force_integral_limit: float = 2.5
    force_command_limit: float = 22.0
    contact_damping: float = 40.0
    joint_torque_limits: np.ndarray = field(
        default_factory=lambda: np.array([22.0, 22.0, 22.0, 5.5, 5.5, 5.5])
    )
    nullspace_stiffness: float = 2.0
    nullspace_damping: float = 0.35
    jacobian_damping: float = 0.04
    max_penetration: float = 0.018
    penetration_stiffness: float = 1500.0

    def __post_init__(self) -> None:
        self.translational_stiffness = _vector(
            self.translational_stiffness, 3, "translational_stiffness"
        )
        self.translational_damping = _vector(
            self.translational_damping, 3, "translational_damping"
        )
        self.rotational_stiffness = _vector(
            self.rotational_stiffness, 3, "rotational_stiffness"
        )
        self.rotational_damping = _vector(
            self.rotational_damping, 3, "rotational_damping"
        )
        self.joint_torque_limits = _vector(
            self.joint_torque_limits, 6, "joint_torque_limits"
        )
        if np.any(self.joint_torque_limits <= 0.0):
            raise ValueError("joint_torque_limits must be positive")


class CartesianHybridController:
    """6D pose impedance with normal-axis force PI after contact."""

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self.force_integral = 0.0

    def reset(self) -> None:
        self.force_integral = 0.0

    def _normal_force_command(
        self,
        target_force: float,
        measured_force: float,
        normal_velocity: float,
        dt: float,
    ) -> float:
        error = float(target_force) - float(measured_force)
        self.force_integral += error * float(dt)
        limit = abs(float(self.config.force_integral_limit))
        self.force_integral = float(np.clip(self.force_integral, -limit, limit))

        command = (
            float(target_force)
            + float(self.config.force_kp) * error
            + float(self.config.force_ki) * self.force_integral
            - float(self.config.contact_damping) * normal_velocity
        )
        return float(np.clip(command, 0.0, self.config.force_command_limit))

    def compute(
        self,
        *,
        position: np.ndarray,
        rotation: np.ndarray,
        twist: np.ndarray,
        jacobian: np.ndarray,
        q: np.ndarray,
        qvel: np.ndarray,
        bias_torque: np.ndarray,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        posture_target: np.ndarray,
        dt: float,
        force_mode: bool,
        target_normal_force: float,
        measured_normal_force: float,
        surface_coordinate: float,
        contact_normal: np.ndarray,
        contact_radius: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
        cfg = self.config
        position = _vector(position, 3, "position")
        twist = _vector(twist, 6, "twist")
        q = _vector(q, 6, "q")
        qvel = _vector(qvel, 6, "qvel")
        bias_torque = _vector(bias_torque, 6, "bias_torque")
        target_position = _vector(target_position, 3, "target_position")
        posture_target = _vector(posture_target, 6, "posture_target")
        contact_normal = _vector(contact_normal, 3, "contact_normal")
        normal_norm = float(np.linalg.norm(contact_normal))
        if normal_norm < 1e-9:
            raise ValueError("contact_normal must be non-zero")
        contact_normal = contact_normal / normal_norm
        jacobian = np.asarray(jacobian, dtype=float).reshape(6, 6)

        linear_velocity = twist[:3]
        angular_velocity = twist[3:]
        position_error = target_position - position
        orientation_error = rotation_error_world(target_rotation, rotation)

        force_xyz = (
            cfg.translational_stiffness * position_error
            - cfg.translational_damping * linear_velocity
        )
        normal_command = 0.0
        if force_mode:
            normal_command = self._normal_force_command(
                target_normal_force,
                measured_normal_force,
                float(contact_normal @ linear_velocity),
                dt,
            )
            force_xyz += contact_normal * (
                normal_command - float(contact_normal @ force_xyz)
            )

            maximum_center_coordinate = (
                float(surface_coordinate)
                - float(contact_radius)
                + float(cfg.max_penetration)
            )
            center_coordinate = float(contact_normal @ position)
            if center_coordinate > maximum_center_coordinate:
                force_xyz -= contact_normal * (
                    cfg.penetration_stiffness
                    * (center_coordinate - maximum_center_coordinate)
                )

        moment_xyz = (
            cfg.rotational_stiffness * orientation_error
            - cfg.rotational_damping * angular_velocity
        )
        wrench = np.concatenate([force_xyz, moment_xyz])

        damping2 = float(cfg.jacobian_damping) ** 2
        task_inverse = np.linalg.solve(
            jacobian @ jacobian.T + damping2 * np.eye(6),
            jacobian,
        )
        nullspace = np.eye(6) - jacobian.T @ task_inverse
        posture_torque = (
            cfg.nullspace_stiffness * (posture_target - q)
            - cfg.nullspace_damping * qvel
        )
        raw_torque = bias_torque + jacobian.T @ wrench + nullspace @ posture_torque
        torque = np.clip(raw_torque, -cfg.joint_torque_limits, cfg.joint_torque_limits)

        diagnostics = {
            "position_error": position_error,
            "orientation_error": orientation_error,
            "wrench": wrench,
            "normal_command": normal_command,
            "raw_torque": raw_torque,
            "torque_saturated": float(np.any(np.abs(raw_torque) > cfg.joint_torque_limits)),
        }
        return torque, diagnostics
