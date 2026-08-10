"""Plot and render utilities for the force-control experiment."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rebot-force-mpl-cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mujoco
import numpy as np

from .simulation import SimulationConfig, SimulationResult


def _font_setup() -> None:
    cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_family = "DejaVu Sans"
    if cjk_font.exists():
        font_manager.fontManager.addfont(cjk_font)
        font_family = font_manager.FontProperties(fname=cjk_font).get_name()
    plt.rcParams["font.sans-serif"] = [
        font_family,
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_result(
    result: SimulationResult,
    cfg: SimulationConfig,
    output_path: str | Path,
) -> Path:
    _font_setup()
    values = result.samples
    idx = {name: position for position, name in enumerate(result.columns)}
    t = values[:, idx["time_s"]]

    fig, axes = plt.subplots(4, 1, figsize=(10.6, 9.0), sharex=True)
    fig.patch.set_facecolor("white")
    colors = {
        "measured": "#007f86",
        "target": "#d1493f",
        "position": "#234f76",
        "limit": "#6b747c",
    }

    axes[0].plot(t, values[:, idx["ee_x_m"]] * 1000.0, color=colors["position"], lw=1.7, label="末端 x")
    axes[0].plot(t, values[:, idx["target_x_m"]] * 1000.0, color=colors["target"], lw=1.3, ls="--", label="参考 x")
    contact_center = (values[:, idx["surface_x_m"]] - cfg.contact_radius) * 1000.0
    axes[0].plot(t, contact_center, color=colors["limit"], lw=1.0, ls=":", label="墙面接触位置（球心）")
    axes[0].set_ylabel("位置 / mm")
    axes[0].legend(loc="best", ncol=3)

    axes[1].plot(t, values[:, idx["force_measured_n"]], color=colors["measured"], lw=1.7, label="接触力")
    axes[1].plot(t, values[:, idx["force_target_n"]], color=colors["target"], lw=1.4, ls="--", label="目标力")
    axes[1].set_ylabel("法向力 / N")
    axes[1].legend(loc="best", ncol=2)

    axes[2].plot(t, values[:, idx["normal_command_n"]], color="#9a5b22", lw=1.5)
    axes[2].set_ylabel("法向指令 / N")

    axes[3].plot(t, values[:, idx["max_abs_tau_nm"]], color="#37474f", lw=1.5, label="最大关节力矩")
    axes[3].fill_between(t, 0.0, values[:, idx["contact"]], color="#6ca96b", alpha=0.17, label="接触状态")
    axes[3].set_ylabel("力矩 / N·m")
    axes[3].set_xlabel("时间 / s")
    axes[3].legend(loc="best", ncol=2)

    for axis in axes:
        axis.axvline(cfg.hold_duration, color="#8d979d", lw=0.8, ls=":")
        axis.axvline(cfg.approach_end, color="#8d979d", lw=0.8, ls=":")
        axis.axvline(cfg.contact_start_time, color="#8d979d", lw=0.8, ls=":")
        axis.axvline(cfg.force_step_time, color="#8d979d", lw=0.8, ls=":")
        axis.grid(True, color="#dce2e5", lw=0.65)
        axis.spines[["top", "right"]].set_visible(False)

    fig.suptitle("reBot Arm B601-DM：竖直墙面混合位置/力控制", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.02, 0.02, 0.99, 0.96))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_snapshot(result: SimulationResult, output_path: str | Path) -> Path:
    model = mujoco.MjModel.from_xml_path(str(result.model_path))
    data = mujoco.MjData(model)
    data.qpos[:] = result.final_data.qpos
    data.qvel[:] = result.final_data.qvel
    wall_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "contact_wall")
    model.geom_pos[wall_id] = result.wall_position
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=720, width=960)
    try:
        renderer.update_scene(data, camera="overview")
        image = renderer.render()
    finally:
        renderer.close()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output_path, image)
    return output_path
