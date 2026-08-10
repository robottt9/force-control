"""MuJoCo experiment harness for the reBot hybrid force controller."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from .controller import CartesianHybridController, ControllerConfig


@dataclass
class SimulationConfig:
    duration: float = 8.0
    hold_duration: float = 1.0
    approach_end: float = 2.8
    contact_start_time: float = 3.2
    force_step_time: float = 5.4
    first_force: float = 5.0
    second_force: float = 9.0
    force_ramp_duration: float = 0.55
    wall_clearance: float = 0.040
    precontact_gap: float = 0.0002
    contact_radius: float = 0.018
    realtime: bool = False

    def validate(self) -> None:
        if not (
            0.0
            <= self.hold_duration
            < self.approach_end
            < self.contact_start_time
            < self.duration
        ):
            raise ValueError(
                "phase times must satisfy hold < approach < contact < duration"
            )
        if not (self.contact_start_time < self.force_step_time < self.duration):
            raise ValueError("force_step_time must be inside the force phase")
        if min(self.first_force, self.second_force) < 0.0:
            raise ValueError("target forces must be non-negative")
        if self.force_ramp_duration <= 0.0:
            raise ValueError("force_ramp_duration must be positive")
        if self.contact_start_time + self.force_ramp_duration >= self.force_step_time:
            raise ValueError("the first force ramp must finish before force_step_time")


@dataclass
class SimulationResult:
    columns: list[str]
    samples: np.ndarray
    metrics: dict[str, float]
    model_path: Path
    wall_surface_x: float
    wall_position: np.ndarray
    final_data: mujoco.MjData


def _smoothstep(value: float) -> float:
    s = float(np.clip(value, 0.0, 1.0))
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _contact_normal_force(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_a: int,
    geom_b: int,
) -> float:
    total = 0.0
    wrench = np.zeros(6, dtype=float)
    for index in range(data.ncon):
        contact = data.contact[index]
        if {int(contact.geom1), int(contact.geom2)} != {int(geom_a), int(geom_b)}:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        total += max(0.0, float(wrench[0]))
    return total


def _metrics(samples: np.ndarray, columns: list[str], cfg: SimulationConfig) -> dict[str, float]:
    idx = {name: position for position, name in enumerate(columns)}
    time_values = samples[:, idx["time_s"]]
    target = samples[:, idx["force_target_n"]]
    measured = samples[:, idx["force_measured_n"]]
    contact = samples[:, idx["contact"]] > 0.5
    max_tau = samples[:, idx["max_abs_tau_nm"]]
    saturation = samples[:, idx["torque_saturated"]] > 0.5
    tangential_error = samples[:, idx["tangential_error_m"]]

    evaluation = (
        (
            (time_values >= cfg.contact_start_time + cfg.force_ramp_duration + 0.25)
            & (time_values < cfg.force_step_time - 0.1)
        )
        | (time_values >= cfg.force_step_time + cfg.force_ramp_duration + 0.3)
    )
    error = measured[evaluation] - target[evaluation]
    force_rmse = float(np.sqrt(np.mean(error**2))) if error.size else float("nan")
    force_mae = float(np.mean(np.abs(error))) if error.size else float("nan")

    second_stage = time_values >= cfg.force_step_time + cfg.force_ramp_duration
    second_values = measured[second_stage]
    overshoot = (
        float(max(0.0, np.max(second_values) - cfg.second_force))
        if second_values.size
        else float("nan")
    )
    first_contact = (
        (time_values >= cfg.contact_start_time)
        & (time_values < cfg.force_step_time)
    )
    first_contact_values = measured[first_contact]
    first_contact_peak = (
        float(np.max(first_contact_values))
        if first_contact_values.size
        else float("nan")
    )
    force_phase = time_values >= cfg.contact_start_time + cfg.force_ramp_duration
    contact_ratio = float(np.mean(contact[force_phase])) if np.any(force_phase) else 0.0

    return {
        "force_rmse_n": force_rmse,
        "force_mae_n": force_mae,
        "first_contact_peak_n": first_contact_peak,
        "second_step_overshoot_n": overshoot,
        "contact_ratio": contact_ratio,
        "max_joint_torque_nm": float(np.max(max_tau)),
        "torque_saturation_ratio": float(np.mean(saturation)),
        "max_tangential_tracking_error_mm": float(
            np.max(tangential_error) * 1000.0
        ),
    }


def run_simulation(
    model_path: str | Path,
    *,
    simulation_config: SimulationConfig | None = None,
    controller_config: ControllerConfig | None = None,
    viewer: bool = False,
    step_callback: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
) -> SimulationResult:
    cfg = simulation_config or SimulationConfig()
    cfg.validate()
    model_path = Path(model_path).resolve()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    ee_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ee_collision")
    wall_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "contact_wall")
    if min(key_id, site_id, ee_geom_id, wall_geom_id) < 0:
        raise ValueError("model is missing a required keyframe, site, or contact geom")

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    initial_q = data.qpos.copy()
    initial_position = data.site_xpos[site_id].copy()
    initial_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    contact_normal = np.array([1.0, 0.0, 0.0])
    wall_surface_x = float(initial_position[0] + cfg.wall_clearance)
    wall_position = np.array(
        [
            wall_surface_x + model.geom_size[wall_geom_id, 0],
            initial_position[1],
            model.geom_size[wall_geom_id, 2],
        ]
    )
    model.geom_pos[wall_geom_id] = wall_position
    mujoco.mj_forward(model, data)

    controller = CartesianHybridController(controller_config)
    dt = float(model.opt.timestep)
    jacp = np.zeros((3, model.nv), dtype=float)
    jacr = np.zeros((3, model.nv), dtype=float)

    columns = [
        "time_s",
        "phase",
        "ee_x_m",
        "ee_y_m",
        "ee_z_m",
        "target_x_m",
        "target_y_m",
        "target_z_m",
        "surface_x_m",
        "force_target_n",
        "force_measured_n",
        "normal_command_n",
        "max_abs_tau_nm",
        "tangential_error_m",
        "contact",
        "torque_saturated",
    ]
    records: list[list[float]] = []

    viewer_context = None
    if viewer:
        from mujoco import viewer as mujoco_viewer

        viewer_context = mujoco_viewer.launch_passive(model, data)

    wall_start = time.monotonic()
    try:
        while data.time < cfg.duration:
            now = float(data.time)
            position = data.site_xpos[site_id].copy()
            rotation = data.site_xmat[site_id].reshape(3, 3).copy()
            mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
            jacobian = np.vstack([jacp, jacr])
            twist = jacobian @ data.qvel
            measured_force = _contact_normal_force(
                model, data, ee_geom_id, wall_geom_id
            )

            target_position = initial_position.copy()
            force_mode = now >= cfg.contact_start_time
            precontact_x = (
                wall_surface_x - cfg.contact_radius - cfg.precontact_gap
            )
            if now < cfg.hold_duration:
                phase = 0.0
                force_target = 0.0
            elif now < cfg.approach_end:
                phase = 1.0
                progress = _smoothstep(
                    (now - cfg.hold_duration)
                    / (cfg.approach_end - cfg.hold_duration)
                )
                target_position[0] = (
                    (1.0 - progress) * initial_position[0]
                    + progress * precontact_x
                )
                force_target = 0.0
            elif now < cfg.contact_start_time:
                phase = 2.0
                target_position[0] = precontact_x
                force_target = 0.0
            else:
                phase = 3.0 if now < cfg.force_step_time else 4.0
                target_position[0] = wall_surface_x - cfg.contact_radius
                if now < cfg.contact_start_time + cfg.force_ramp_duration:
                    force_progress = _smoothstep(
                        (now - cfg.contact_start_time) / cfg.force_ramp_duration
                    )
                    force_target = cfg.first_force * force_progress
                elif now < cfg.force_step_time:
                    force_target = cfg.first_force
                else:
                    force_progress = _smoothstep(
                        (now - cfg.force_step_time) / cfg.force_ramp_duration
                    )
                    force_target = (
                        cfg.first_force
                        + (cfg.second_force - cfg.first_force) * force_progress
                    )

            torque, diagnostics = controller.compute(
                position=position,
                rotation=rotation,
                twist=twist,
                jacobian=jacobian,
                q=data.qpos,
                qvel=data.qvel,
                bias_torque=data.qfrc_bias,
                target_position=target_position,
                target_rotation=initial_rotation,
                posture_target=initial_q,
                dt=dt,
                force_mode=force_mode,
                target_normal_force=force_target,
                measured_normal_force=measured_force,
                surface_coordinate=wall_surface_x,
                contact_normal=contact_normal,
                contact_radius=cfg.contact_radius,
            )
            data.qfrc_applied[:] = torque

            tangential_error = float(
                np.linalg.norm(position[1:] - initial_position[1:])
            )
            records.append(
                [
                    now,
                    phase,
                    *position.tolist(),
                    *target_position.tolist(),
                    wall_surface_x,
                    force_target,
                    measured_force,
                    float(diagnostics["normal_command"]),
                    float(np.max(np.abs(torque))),
                    tangential_error,
                    float(measured_force > 0.05),
                    float(diagnostics["torque_saturated"]),
                ]
            )

            mujoco.mj_step(model, data)
            if step_callback is not None:
                step_callback(model, data)
            if viewer_context is not None and int(data.time / dt) % 10 == 0:
                viewer_context.sync()
            if cfg.realtime:
                delay = wall_start + data.time - time.monotonic()
                if delay > 0.0:
                    time.sleep(delay)
    finally:
        if viewer_context is not None:
            viewer_context.close()

    samples = np.asarray(records, dtype=float)
    return SimulationResult(
        columns=columns,
        samples=samples,
        metrics=_metrics(samples, columns, cfg),
        model_path=model_path,
        wall_surface_x=wall_surface_x,
        wall_position=wall_position,
        final_data=data,
    )


def save_result(
    result: SimulationResult,
    output_dir: str | Path,
    simulation_config: SimulationConfig,
    controller_config: ControllerConfig,
) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "force_control_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(result.columns)
        writer.writerows(result.samples)

    metrics_path = output / "metrics.json"
    payload = {
        "metrics": result.metrics,
        "simulation": asdict(simulation_config),
        "controller": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(controller_config).items()
        },
    }
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return csv_path, metrics_path
