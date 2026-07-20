"""Rebot 实物论文实验入口。

该 launch 只启动论文算法节点，不启动 Gazebo、controller_manager 或实物驱动。
运行本文件前必须单独启动 rebotarm_bringup，并确认真实关节状态正常。
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _launch_algorithm(context):
    package_share = FindPackageShare("robot_model").perform(context)
    arguments = [
        "--control", "rebot",
        "--urdf", os.path.join(package_share, "urdf", "rebot_dm.urdf"),
        "--ee-frame", "end_link",
        "--joint-names", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
        "--joint-state-topic", "/rebotarm/joint_states",
        "--joint-state-timeout", "8.0",
        "--require-joint-state",
        "--rebot-action", "/rebotarm/follow_joint_trajectory",
        "--trajectory", LaunchConfiguration("trajectory").perform(context),
        "--controller-name", LaunchConfiguration("controller_name").perform(context),
        "--line-offset",
        LaunchConfiguration("line_offset_x").perform(context),
        LaunchConfiguration("line_offset_y").perform(context),
        LaunchConfiguration("line_offset_z").perform(context),
        "--recovery-offset",
        LaunchConfiguration("recovery_offset_x").perform(context),
        LaunchConfiguration("recovery_offset_y").perform(context),
        LaunchConfiguration("recovery_offset_z").perform(context),
        "--circle-radius", LaunchConfiguration("circle_radius").perform(context),
        "--circle-axis", LaunchConfiguration("circle_axis").perform(context),
        "--t-line", LaunchConfiguration("t_line").perform(context),
        "--dt", LaunchConfiguration("dt").perform(context),
        "--dq-max", LaunchConfiguration("dq_max").perform(context),
        "--ek-ref", LaunchConfiguration("ek_ref").perform(context),
        "--ee-ref", LaunchConfiguration("ee_ref").perform(context),
        "--err-ref", LaunchConfiguration("err_ref").perform(context),
        "--acc-gain", LaunchConfiguration("acc_gain").perform(context),
        "--acc-kp-scale", LaunchConfiguration("acc_kp_scale").perform(context),
        "--acc-damping-scale",
        LaunchConfiguration("acc_damping_scale").perform(context),
        "--acc-dq-scale", LaunchConfiguration("acc_dq_scale").perform(context),
        "--dec-gain", LaunchConfiguration("dec_gain").perform(context),
        "--std-base", LaunchConfiguration("std_base").perform(context),
        "--std-near-gain", LaunchConfiguration("std_near_gain").perform(context),
        "--hardware-max-joint-speed",
        LaunchConfiguration("hardware_max_joint_speed").perform(context),
        "--hardware-max-joint-excursion",
        LaunchConfiguration("hardware_max_joint_excursion").perform(context),
        "--hardware-log-csv", LaunchConfiguration("hardware_log_csv").perform(context),
        "--log-csv", LaunchConfiguration("planning_log_csv").perform(context),
        "--rviz-frame", "base_link",
        "--rviz-topic", "/ee_line_traj",
        "--rviz-line-width", "0.004",
        "--rviz-publish-duration", "60.0",
    ]
    if _as_bool(LaunchConfiguration("execute_hardware").perform(context)):
        arguments.append("--execute-hardware")
    if _as_bool(LaunchConfiguration("publish_rviz").perform(context)):
        arguments.append("--publish-rviz")
    merged_log = LaunchConfiguration("hardware_merged_log_csv").perform(context)
    if merged_log.strip():
        arguments.extend(["--hardware-merged-log-csv", merged_log])

    return [
        Node(
            package="robot_model",
            executable="arm_control_test",
            name="arm_control_test_rebot",
            output="screen",
            arguments=arguments,
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "execute_hardware",
            default_value="false",
            description="false=只计算和检查；true=确认向真实机械臂发送轨迹",
        ),
        DeclareLaunchArgument("trajectory", default_value="line"),
        DeclareLaunchArgument("controller_name", default_value="fused"),
        DeclareLaunchArgument("line_offset_x", default_value="0.0"),
        DeclareLaunchArgument("line_offset_y", default_value="-0.020"),
        DeclareLaunchArgument("line_offset_z", default_value="0.0"),
        DeclareLaunchArgument("recovery_offset_x", default_value="0.0"),
        DeclareLaunchArgument("recovery_offset_y", default_value="-0.015"),
        DeclareLaunchArgument("recovery_offset_z", default_value="0.010"),
        DeclareLaunchArgument("circle_radius", default_value="0.005"),
        DeclareLaunchArgument("circle_axis", default_value="yz"),
        DeclareLaunchArgument("t_line", default_value="10.0"),
        DeclareLaunchArgument("dt", default_value="0.02"),
        DeclareLaunchArgument("dq_max", default_value="0.1"),
        DeclareLaunchArgument("ek_ref", default_value="1e-5"),
        DeclareLaunchArgument("ee_ref", default_value="1e-8"),
        DeclareLaunchArgument("err_ref", default_value="1e-4"),
        DeclareLaunchArgument("acc_gain", default_value="0.35"),
        DeclareLaunchArgument("acc_kp_scale", default_value="1.0"),
        DeclareLaunchArgument("acc_damping_scale", default_value="1.0"),
        DeclareLaunchArgument("acc_dq_scale", default_value="1.0"),
        DeclareLaunchArgument("dec_gain", default_value="1.20"),
        DeclareLaunchArgument("std_base", default_value="1.70"),
        DeclareLaunchArgument("std_near_gain", default_value="1.00"),
        DeclareLaunchArgument("hardware_max_joint_speed", default_value="0.1"),
        DeclareLaunchArgument("hardware_max_joint_excursion", default_value="0.35"),
        DeclareLaunchArgument(
            "planning_log_csv",
            default_value="rebot_hardware_results/line_20mm_fused_planning.csv",
        ),
        DeclareLaunchArgument(
            "hardware_log_csv",
            default_value="rebot_hardware_results/line_20mm_fused_feedback.csv",
        ),
        DeclareLaunchArgument(
            "hardware_merged_log_csv",
            default_value="",
            description="留空时根据 hardware_log_csv 自动生成 *_merged.csv",
        ),
        DeclareLaunchArgument("publish_rviz", default_value="true"),
        OpaqueFunction(function=_launch_algorithm),
    ])
