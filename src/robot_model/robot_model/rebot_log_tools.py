"""Rebot 实物实验日志合并与多次实验统计工具。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pinocchio as pin


_PLANNING_FIELDS = (
    "q_step_norm",
    "pos_err_norm",
    "dq_speed_norm",
    "w_acc",
    "w_dec",
    "w_std",
    "Ek",
    "Ee",
)


def _load_structured_csv(path: str, skip_header: int = 0) -> np.ndarray:
    data = np.genfromtxt(
        path,
        delimiter=",",
        names=True,
        skip_header=skip_header,
        dtype=float,
        encoding="utf-8",
    )
    return np.atleast_1d(data)


def _require_fields(data: np.ndarray, fields: tuple[str, ...], label: str) -> None:
    names = set(data.dtype.names or ())
    missing = [field for field in fields if field not in names]
    if missing:
        raise ValueError(f"{label} 缺少字段：{missing}")


def _actual_kinetic_energy(
    model,
    actual_q: np.ndarray,
    actual_dq: np.ndarray,
) -> np.ndarray:
    data = model.createData()
    values = []
    for q, dq in zip(actual_q, actual_dq):
        mass_matrix = np.asarray(pin.crba(model, data, q), dtype=float)
        mass_matrix = 0.5 * (mass_matrix + mass_matrix.T)
        energy = 0.5 * float(dq @ (mass_matrix @ dq))
        values.append(max(energy, 0.0) if np.isfinite(energy) else 0.0)
    return np.asarray(values, dtype=float)


def merge_rebot_logs(
    planning_csv: str,
    feedback_csv: str,
    output_csv: str,
    urdf_path: str,
    ee_frame: str = "end_link",
    error_stiffness: float = 1000.0,
) -> str:
    """合并规划权重/能量与实物反馈，并补算实际 Ek、Ee。"""
    planning = _load_structured_csv(planning_csv, skip_header=1)
    feedback = _load_structured_csv(feedback_csv)
    _require_fields(planning, ("time",) + _PLANNING_FIELDS, "planning CSV")

    joint_fields = tuple(
        [f"actual_q{i}" for i in range(1, 7)]
        + [f"actual_dq{i}" for i in range(1, 7)]
    )
    _require_fields(
        feedback,
        ("time", "ee_error_norm") + joint_fields,
        "feedback CSV",
    )

    feedback_time = np.asarray(feedback["time"], dtype=float)
    planning_time = np.asarray(planning["time"], dtype=float)
    actual_q = np.column_stack([
        np.asarray(feedback[f"actual_q{i}"], dtype=float) for i in range(1, 7)
    ])
    actual_dq = np.column_stack([
        np.asarray(feedback[f"actual_dq{i}"], dtype=float) for i in range(1, 7)
    ])

    model = pin.buildModelFromUrdf(urdf_path)
    if model.nq != actual_q.shape[1]:
        raise ValueError(
            f"URDF 自由度为 {model.nq}，反馈关节数为 {actual_q.shape[1]}"
        )
    if int(model.getFrameId(ee_frame)) >= len(model.frames):
        raise ValueError(f"URDF 中不存在末端坐标系 {ee_frame}")

    interpolated = {}
    for field in _PLANNING_FIELDS:
        interpolated[field] = np.interp(
            feedback_time,
            planning_time,
            np.asarray(planning[field], dtype=float),
        )

    ek_actual = _actual_kinetic_energy(model, actual_q, actual_dq)
    position_error = np.asarray(feedback["ee_error_norm"], dtype=float)
    ee_actual = 0.5 * float(error_stiffness) * position_error ** 2

    source_names = list(feedback.dtype.names or ())
    columns = [np.asarray(feedback[name], dtype=float) for name in source_names]
    labels = list(source_names)

    planned_labels = {
        "q_step_norm": "q_step_norm_planned",
        "pos_err_norm": "pos_err_norm_planned",
        "dq_speed_norm": "dq_speed_norm_planned",
        "w_acc": "w_acc_planned",
        "w_dec": "w_dec_planned",
        "w_std": "w_std_planned",
        "Ek": "Ek_planned",
        "Ee": "Ee_planned",
    }
    for field in _PLANNING_FIELDS:
        labels.append(planned_labels[field])
        columns.append(interpolated[field])

    labels.extend(["Ek_actual", "Ee_actual"])
    columns.extend([ek_actual, ee_actual])
    output_data = np.column_stack(columns)

    output_path = os.path.abspath(output_csv)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savetxt(
        output_path,
        output_data,
        delimiter=",",
        header=",".join(labels),
        comments="",
    )
    print(
        f"[merge] 已生成 {output_path}；"
        f"Ek_actual_max={float(np.max(ek_actual)):.6e}，"
        f"Ee_actual_max={float(np.max(ee_actual)):.6e}"
    )
    return output_path


def _run_metrics(path: str) -> dict[str, float | str]:
    data = _load_structured_csv(path)
    _require_fields(data, ("time", "ee_error_norm"), "merged/feedback CSV")
    error = np.asarray(data["ee_error_norm"], dtype=float)
    actual_dq = np.column_stack([
        np.asarray(data[f"actual_dq{i}"], dtype=float) for i in range(1, 7)
    ])
    actual_ee_y = np.asarray(data["actual_ee_y"], dtype=float)
    metrics: dict[str, float | str] = {
        "run": Path(path).stem.replace("_merged", ""),
        "samples": float(error.size),
        "rmse_m": float(np.sqrt(np.mean(error ** 2))),
        "mean_error_m": float(np.mean(error)),
        "p95_error_m": float(np.quantile(error, 0.95)),
        "max_error_m": float(np.max(error)),
        "final_error_m": float(error[-1]),
        "feedback_hz": float((error.size - 1) / max(float(data["time"][-1] - data["time"][0]), 1e-9)),
        "actual_dq_peak_rad_s": float(np.max(np.abs(actual_dq))),
        "speed_spike_count": float(np.sum(np.any(np.abs(actual_dq) > 0.1, axis=1))),
        "actual_y_displacement_m": float(actual_ee_y[-1] - actual_ee_y[0]),
    }
    names = set(data.dtype.names or ())
    for field in (
        "w_acc_planned",
        "w_dec_planned",
        "w_std_planned",
        "Ek_planned",
        "Ee_planned",
        "Ek_actual",
        "Ee_actual",
    ):
        if field in names:
            values = np.asarray(data[field], dtype=float)
            metrics[f"{field}_mean"] = float(np.mean(values))
            metrics[f"{field}_max"] = float(np.max(values))
    return metrics


def summarize_rebot_logs(inputs: list[str], output_csv: str) -> str:
    """生成多次实物实验的逐次指标以及均值、样本标准差。"""
    rows = [_run_metrics(path) for path in inputs]
    field_names = list(rows[0].keys())
    numeric_fields = [field for field in field_names if field != "run"]
    mean_row: dict[str, float | str] = {"run": "mean"}
    std_row: dict[str, float | str] = {"run": "sample_std"}
    for field in numeric_fields:
        values = np.asarray([float(row[field]) for row in rows], dtype=float)
        mean_row[field] = float(np.mean(values))
        std_row[field] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    rows.extend([mean_row, std_row])

    output_path = os.path.abspath(output_csv)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as stream:
        stream.write(",".join(field_names) + "\n")
        for row in rows:
            values = []
            for field in field_names:
                value = row[field]
                values.append(str(value) if field == "run" else f"{float(value):.12e}")
            stream.write(",".join(values) + "\n")
    print(f"[summary] 已生成 {output_path}，包含 {len(inputs)} 次实验")
    return output_path


def main_merge() -> None:
    parser = argparse.ArgumentParser(description="合并 Rebot planning 与 feedback CSV")
    parser.add_argument("--planning", required=True)
    parser.add_argument("--feedback", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--ee-frame", default="end_link")
    args = parser.parse_args()
    merge_rebot_logs(
        args.planning,
        args.feedback,
        args.output,
        args.urdf,
        args.ee_frame,
    )


def main_summary() -> None:
    parser = argparse.ArgumentParser(description="汇总多次 Rebot 实物实验")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summarize_rebot_logs(args.inputs, args.output)

