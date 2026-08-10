"""Command-line entry point for the MuJoCo force-control demo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .controller import ControllerConfig
from .simulation import SimulationConfig, run_simulation, save_result


def _default_model() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "rebot_b601_force.xml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reBot hybrid position/force control against a vertical MuJoCo wall."
    )
    parser.add_argument("--model", type=Path, default=_default_model())
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--first-force", type=float, default=5.0)
    parser.add_argument("--second-force", type=float, default=9.0)
    parser.add_argument(
        "--ramp-duration",
        type=float,
        default=0.55,
        help="Duration of each smooth force transition in seconds",
    )
    parser.add_argument("--viewer", action="store_true", help="Open the interactive MuJoCo viewer")
    parser.add_argument("--realtime", action="store_true", help="Pace simulation to wall-clock time")
    parser.add_argument("--snapshot", action="store_true", help="Render a final RGB snapshot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim_cfg = SimulationConfig(
        duration=args.duration,
        first_force=args.first_force,
        second_force=args.second_force,
        force_ramp_duration=args.ramp_duration,
        realtime=args.realtime or args.viewer,
    )
    controller_cfg = ControllerConfig()
    result = run_simulation(
        args.model,
        simulation_config=sim_cfg,
        controller_config=controller_cfg,
        viewer=args.viewer,
    )
    csv_path, metrics_path = save_result(
        result, args.output, sim_cfg, controller_cfg
    )

    from .plotting import plot_result

    figure_path = plot_result(result, sim_cfg, args.output / "force_control_results.png")
    snapshot_path = None
    if args.snapshot:
        os.environ.setdefault("MUJOCO_GL", "egl")
        from .plotting import render_snapshot

        snapshot_path = render_snapshot(result, args.output / "simulation_snapshot.png")

    print(json.dumps(result.metrics, ensure_ascii=False, indent=2))
    print(f"CSV: {csv_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Figure: {figure_path}")
    if snapshot_path is not None:
        print(f"Snapshot: {snapshot_path}")


if __name__ == "__main__":
    main()
