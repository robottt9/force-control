import os
import re

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_name = 'robot_model'
    urdf_name = 'rebot_dm.urdf'

    trajectory = LaunchConfiguration('trajectory')
    t_line = LaunchConfiguration('t_line')
    circle_radius = LaunchConfiguration('circle_radius')
    circle_axis = LaunchConfiguration('circle_axis')
    start_trajectory = LaunchConfiguration('start_trajectory')

    pkg_share_dir = FindPackageShare(package_name).find(package_name)
    urdf_path = os.path.join(pkg_share_dir, 'urdf', urdf_name)

    pkg_share_for_gazebo = os.pathsep + os.path.join(get_package_prefix(package_name), 'share')
    if 'GAZEBO_MODEL_PATH' in os.environ:
        os.environ['GAZEBO_MODEL_PATH'] += pkg_share_for_gazebo
    else:
        os.environ['GAZEBO_MODEL_PATH'] = '/usr/share/gazebo-11/models' + pkg_share_for_gazebo

    with open(urdf_path, 'r', encoding='utf-8') as f:
        robot_desc = f.read()

    # gazebo_ros2_control 在 Humble 下会把 robot_description 作为参数转发给
    # controller_manager；URDF 顶部的 XML 注释可能被 rcl 参数解析器误判，
    # 导致机械臂还没进入控制就退出。这里仅清理传参字符串，不改动源 URDF 文件。
    if robot_desc.startswith('<?xml'):
        robot_desc = robot_desc.split('?>', 1)[1] if '?>' in robot_desc else robot_desc
    robot_desc = re.sub(r'<!--.*?-->', '', robot_desc, flags=re.DOTALL)
    robot_desc = '\n'.join(line.strip() for line in robot_desc.splitlines() if line.strip())

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='both',
        parameters=[{'robot_description': robot_desc, 'use_sim_time': True}],
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('gazebo_ros'),
                'launch',
                'gazebo.launch.py',
            ])
        ]),
        launch_arguments={'verbose': 'false', 'pause': 'false'}.items(),
    )

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'rebot_dm'],
        output='screen',
    )

    # 使用 spawner 而不是 ros2 control load_controller：spawner 会等待
    # gazebo_ros2_control 的 controller_manager 就绪，避免控制器没加载成功时关节被重力拉塌。
    load_joint_state_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
        ],
        output='screen',
    )

    load_trajectory_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'arm_controller',
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
        ],
        output='screen',
    )

    load_joint_state_controller_handler = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_entity,
            on_exit=[load_joint_state_controller],
        )
    )

    load_trajectory_controller_handler = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=load_joint_state_controller,
            on_exit=[load_trajectory_controller],
        )
    )

    arm_control_node = Node(
        package='robot_model',
        executable='arm_control_test',
        name='draw_rebot_trajectory',
        output='screen',
        arguments=[
            '--control', 'ros2',
            '--urdf', urdf_path,
            '--ee-frame', 'end_link',
            '--joint-names', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6',
            '--trajectory', trajectory,
            '--line-offset', '0.0', '-0.04', '-0.03',
            '--circle-radius', circle_radius,
            '--circle-axis', circle_axis,
            '--t-line', t_line,
            '--dq-max', '1.2',
            '--joint-state-topic', '/joint_states',
            '--joint-state-timeout', '8.0',
            '--require-joint-state',
            '--rviz-frame', 'world',
            '--rviz-topic', '/ee_line_traj',
            '--rviz-line-width', '0.004',
            '--rviz-publish-duration', '60.0',
            '--publish-rviz',
        ],
    )

    start_trajectory_handler = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=load_trajectory_controller,
            on_exit=[arm_control_node],
        ),
        condition=IfCondition(start_trajectory),
    )

    rviz_config_path = os.path.join(pkg_share_dir, 'rviz', 'trajectory.rviz')
    if not os.path.exists(rviz_config_path):
        rviz_config_path = None

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_path] if rviz_config_path else [],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('trajectory', default_value='circle', description='line, circle, polyline or recovery'),
        DeclareLaunchArgument('t_line', default_value='10.0', description='trajectory duration in seconds'),
        DeclareLaunchArgument('circle_radius', default_value='0.025', description='circle trajectory radius in meters'),
        DeclareLaunchArgument('circle_axis', default_value='yz', description='circle plane: xy, xz or yz'),
        DeclareLaunchArgument('start_trajectory', default_value='true', description='true: run trajectory node; false: only show initial pose'),
        robot_state_publisher_node,
        gazebo,
        spawn_entity,
        load_joint_state_controller_handler,
        load_trajectory_controller_handler,
        start_trajectory_handler,
        rviz_node,
    ])
