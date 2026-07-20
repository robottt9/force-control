from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import numpy as np
import pinocchio as pin


def _quintic_pos(
    start_pos: np.ndarray, end_pos: np.ndarray, t: float, duration: float
) -> np.ndarray:
    """
    五次多项式点到点轨迹规划输出 ref_pos(t)。

    归一化时间 s=t/T，位置混合系数：
      h(s) = 10 s^3 - 15 s^4 + 6 s^5
    该形式满足边界条件：
      初末速度为 0、初末加速度为 0。
    """
    duration = max(float(duration), 1e-9)
    s = float(np.clip(float(t) / duration, 0.0, 1.0))
    h = 10.0 * (s ** 3) - 15.0 * (s ** 4) + 6.0 * (s ** 5)
    start = np.array(start_pos, dtype=float).reshape(3)
    end = np.array(end_pos, dtype=float).reshape(3)
    return (1.0 - h) * start + h * end


def _smooth_step(t: float, duration: float) -> float:
    """
    五次多项式平滑因子 h(s)。

    这个函数专门给曲线轨迹使用。它把实际时间 t 映射成 0~1 的
    平滑进度，满足起点和终点速度、加速度为 0。这样圆形轨迹和折线
    轨迹开始时不会突然跳变。
    """
    duration = max(float(duration), 1e-9)
    s = float(np.clip(float(t) / duration, 0.0, 1.0))
    return 10.0 * (s ** 3) - 15.0 * (s ** 4) + 6.0 * (s ** 5)


def _time_samples(steps: int, dt: float) -> np.ndarray:
    """
    生成离散控制时刻。

    主循环原来使用 t_now = (i + 1) * dt，这里保持同样规则，避免
    修改轨迹规划后改变原始实验的采样行为。
    """
    return np.array([(i + 1) * float(dt) for i in range(int(steps))], dtype=float)


def _plan_line_trajectory(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    times: np.ndarray,
    duration: float,
) -> np.ndarray:
    """
    直线轨迹规划。

    这是原始实验对应的轨迹：末端从 start_pos 沿直线运动到 end_pos。
    每一个采样时刻都用五次多项式插值计算参考位置，因此轨迹起止点
    速度和加速度为 0。
    """
    return np.asarray([
        _quintic_pos(start_pos, end_pos, t, duration)
        for t in np.array(times, dtype=float).reshape(-1)
    ], dtype=float).reshape(-1, 3)


def _circle_axes(axis: str) -> Tuple[int, int]:
    """
    返回圆形轨迹所在平面的两个坐标轴索引。

    xy -> x-y 平面，xz -> x-z 平面，yz -> y-z 平面。
    默认建议用 yz，因为通常不改变 x 方向时更不容易超出机械臂工作空间。
    """
    if axis == "xy":
        return 0, 1
    if axis == "xz":
        return 0, 2
    return 1, 2


def _plan_circle_trajectory(
    start_pos: np.ndarray,
    radius: float,
    times: np.ndarray,
    duration: float,
    axis: str = "yz",
) -> np.ndarray:
    """
    圆形轨迹规划。

    论文实验用途：
    - 用来回应“只有直线轨迹，实验场景单一”的评审意见；
    - 验证控制器面对连续曲线任务时的跟踪能力。

    规划方式：
    1. 以 start_pos 为圆轨迹的起点；
    2. 根据半径 radius 反推出圆心 center，使 t=0 时参考点正好等于 start_pos；
    3. 令角度 theta 从 0 平滑变化到 2pi，完成一圈圆形轨迹；
    4. 圆所在平面由 --circle-axis 控制，默认在 yz 平面。

    数学形式，以 yz 平面为例：
      y_d(t) = y_c + r cos(theta(t))
      z_d(t) = z_c + r sin(theta(t))
      theta(t) = 2 pi h(t/T)
    """
    start = np.array(start_pos, dtype=float).reshape(3)
    r = float(radius)
    i, j = _circle_axes(axis)

    center = start.copy()
    center[i] = start[i] - r

    path = []
    for t in np.array(times, dtype=float).reshape(-1):
        theta = 2.0 * np.pi * _smooth_step(float(t), duration)
        pos = center.copy()
        pos[i] = center[i] + r * np.cos(theta)
        pos[j] = center[j] + r * np.sin(theta)
        path.append(pos)
    return np.asarray(path, dtype=float).reshape(-1, 3)


def _plan_polyline_trajectory(
    start_pos: np.ndarray,
    offsets: np.ndarray,
    times: np.ndarray,
    duration: float,
) -> np.ndarray:
    """
    多段折线轨迹规划。

    论文实验用途：
    - 用来模拟“多阶段任务”：先向一个方向运动，再改变方向；
    - 观察连续融合权重在不同运动阶段之间是否平滑过渡。

    offsets 是相对初始点的路点偏移，例如：
      [0.0, 0.12, 0.0]
      [0.0, 0.12, -0.10]
      [0.0, 0.22, -0.10]

    实际路点为：
      start_pos
      start_pos + offsets[0]
      start_pos + offsets[1]
      start_pos + offsets[2]

    每一段内部仍然使用五次多项式插值，保证段内参考轨迹平滑。
    """
    start = np.array(start_pos, dtype=float).reshape(3)
    offsets2 = np.array(offsets, dtype=float).reshape(-1, 3)
    waypoints = np.vstack([start, start + offsets2])
    segment_count = max(1, waypoints.shape[0] - 1)
    total_duration = max(float(duration), 1e-9)
    segment_duration = total_duration / segment_count

    path = []
    for t in np.array(times, dtype=float).reshape(-1):
        progress = float(np.clip(float(t) / total_duration, 0.0, 1.0))
        if progress >= 1.0:
            path.append(waypoints[-1].copy())
            continue

        segment_float = progress * segment_count
        segment_idx = int(np.floor(segment_float))
        segment_idx = int(np.clip(segment_idx, 0, segment_count - 1))
        local_t = (segment_float - segment_idx) * segment_duration
        path.append(_quintic_pos(
            waypoints[segment_idx],
            waypoints[segment_idx + 1],
            local_t,
            segment_duration,
        ))

    return np.asarray(path, dtype=float).reshape(-1, 3)


def _plan_recovery_trajectory(
    start_pos: np.ndarray,
    recovery_offset: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """
    Ee 针对性误差恢复工况。

    论文实验用途：
    - 专门验证误差能量项 Ee 的作用；
    - 构造“初始动能较低、末端误差较大”的工况，让 Ee 的影响更容易被观察。

    规划方式：
    - 机械臂初始末端位置仍为 start_pos；
    - 参考点从仿真开始就设置为 start_pos + recovery_offset；
    - 参考点在整个实验过程中保持不变，控制器需要从初始偏差中收敛。

    这个工况不是为了验证复杂轨迹跟踪能力，而是为了观察较大误差出现时，
    使用 Ee 的完整融合控制是否比去掉 Ee 的版本恢复更快、残余误差更小。
    """
    target = (
        np.array(start_pos, dtype=float).reshape(3)
        + np.array(recovery_offset, dtype=float).reshape(3)
    )
    count = int(np.array(times, dtype=float).reshape(-1).shape[0])
    return np.tile(target.reshape(1, 3), (count, 1))


def _plan_reference_path(
    trajectory: str,
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    times: np.ndarray,
    duration: float,
    circle_radius: float,
    circle_axis: str,
    recovery_offset: np.ndarray,
) -> np.ndarray:
    """
    统一轨迹规划入口。

    主程序只调用这一个函数。你要切换实验轨迹时，不需要改代码内部，
    只需要改命令行参数：
      --trajectory line      直线轨迹
      --trajectory circle    圆形轨迹
      --trajectory polyline  多段折线轨迹
      --trajectory recovery  Ee 误差恢复工况
    """
    if trajectory == "recovery":
        return _plan_recovery_trajectory(
            start_pos=start_pos,
            recovery_offset=recovery_offset,
            times=times,
        )

    if trajectory == "circle":
        return _plan_circle_trajectory(
            start_pos=start_pos,
            radius=circle_radius,
            times=times,
            duration=duration,
            axis=circle_axis,
        )

    if trajectory == "polyline":
        # Rebot 机械臂尺寸小于原 7 轴论文模型，折线偏移采用较小幅值，
        # 避免默认工况接近工作空间边界。三段偏移形成一个带两个拐点的 Z 形轨迹。
        polyline_offsets = np.array([
            [0.0, -0.03, 0.0],
            [0.0, -0.03, -0.025],
            [0.0, -0.06, -0.025],
        ], dtype=float)
        return _plan_polyline_trajectory(
            start_pos=start_pos,
            offsets=polyline_offsets,
            times=times,
            duration=duration,
        )

    return _plan_line_trajectory(
        start_pos=start_pos,
        end_pos=end_pos,
        times=times,
        duration=duration,
    )


def _path_velocities(path: np.ndarray, dt: float) -> np.ndarray:
    """
    根据规划好的末端参考路径计算参考速度。

    为什么需要这个函数：
    - 原来的控制律只使用 kp * 位置误差，相当于“看到目标偏了再追”；
    - 圆形轨迹是持续运动目标，如果没有参考速度前馈，实际轨迹会天然滞后；
    - 加入 ref_vel 后，DLS 求解的任务空间速度变成：
        v_task = ref_vel + kp * (ref_pos - pos)
      这会明显改善圆轨迹跟踪误差。

    这里使用有限差分：
    - 中间点用中心差分；
    - 起点和终点用单边差分；
    - 如果只有一个点，则速度置零。
    """
    path2 = np.asarray(path, dtype=float).reshape(-1, 3)
    vel = np.zeros_like(path2)
    dt = max(float(dt), 1e-9)
    if path2.shape[0] <= 1:
        return vel
    vel[0] = (path2[1] - path2[0]) / dt
    vel[-1] = (path2[-1] - path2[-2]) / dt
    if path2.shape[0] > 2:
        vel[1:-1] = (path2[2:] - path2[:-2]) / (2.0 * dt)
    return vel


def _clip_q(model, q: np.ndarray) -> np.ndarray:
    """限制关节角度在限位内"""
    lo = np.array(model.lowerPositionLimit)
    hi = np.array(model.upperPositionLimit)
    finite = np.isfinite(lo) & np.isfinite(hi)
    q2 = q.copy()
    q2[finite] = np.clip(q2[finite], lo[finite] + 1e-6, hi[finite] - 1e-6)
    return q2


def _frame_id(model, name: str) -> int:
    """获取 frame ID"""
    fid = int(model.getFrameId(name))
    if fid >= len(model.frames):
        names = [f.name for f in model.frames]
        raise ValueError(f"找不到 frame `{name}`。可用：{names}")
    return fid


def _ee_pos(pin, model, data, q: np.ndarray, frame_id: int) -> np.ndarray:
    """正运动学：计算末端位置"""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return np.array(data.oMf[frame_id].translation).reshape(3)


def _ee_jacobian(pin, model, data, q: np.ndarray, frame_id: int) -> np.ndarray:
    """计算位置雅可比矩阵"""
    J6 = pin.computeFrameJacobian(
        model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )
    return np.array(J6[:3, :])


def _dls_step(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """执行一步阻尼最小二乘逆运动学"""
    pos = _ee_pos(pin, model, data, q, frame_id)
    err = (ref_pos.reshape(3) - pos).reshape(3)
    if ref_vel is None:
        task_vel = kp * err
    else:
        task_vel = np.array(ref_vel, dtype=float).reshape(3) + kp * err
    jac = _ee_jacobian(pin, model, data, q, frame_id)
    
    # DLS: dq = J^T (J J^T + λ^2 I)^-1 (ref_vel + kp * e)
    # ref_vel 是参考轨迹的速度前馈项，圆形/曲线轨迹尤其需要它。
    lhs = jac @ jac.T + (damping**2) * np.eye(3)
    dq = jac.T @ np.linalg.solve(lhs, task_vel)
    
    # 限幅
    dq_norm = float(np.linalg.norm(dq))
    if dq_norm > dq_max:
        dq = dq * (dq_max / dq_norm)

    return np.array(dq, dtype=float).reshape(-1), pos


def _step_state(
    pin, model, data, q: np.ndarray, dq: np.ndarray, dt: float, frame_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    """根据关节速度积分到下一步，并返回下一步真实末端位置。"""
    dq_vec = np.array(dq, dtype=float).reshape(-1)
    q_next = pin.integrate(model, q, dq_vec * float(dt))
    q_next = _clip_q(model, np.array(q_next).reshape(-1))
    pos_next = _ee_pos(pin, model, data, q_next, frame_id)
    return q_next, pos_next


def _pos_err_norm(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray
) -> float:
    """返回当前末端位置到期望末端位置的真实欧氏误差。"""
    pos = _ee_pos(pin, model, data, q, frame_id)
    err = np.array(ref_pos, dtype=float).reshape(3) - np.array(pos, dtype=float).reshape(3)
    return float(np.linalg.norm(err))


def _pub_markers(
    actual_path: np.ndarray, ref_path: np.ndarray, frame_id: str, topic: str,
    line_width: float, publish_duration_sec: float,
    ros_args: Optional[list[str]] = None
) -> bool:
    """在 RViz 中显示轨迹"""
    try:
        import rclpy
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
        from rclpy.node import Node
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker
    except Exception:
        return False

    class TrajPub(Node):
        pass

    rclpy.init(args=ros_args)
    node = TrajPub("arm_control_test")
    qos = QoSProfile(depth=1)
    qos.history = HistoryPolicy.KEEP_LAST
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
    qos.reliability = ReliabilityPolicy.RELIABLE
    pub = node.create_publisher(Marker, topic, qos)

    def mk_marker(marker_id: int, pts: np.ndarray, rgba: Tuple[float, float, float, float], ns: str) -> Marker:
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = node.get_clock().now().to_msg()
        m.ns = ns
        m.id = marker_id
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = float(line_width)
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]
        m.lifetime.sec = 0
        m.lifetime.nanosec = 0
        return m

    actual_marker = mk_marker(0, actual_path, rgba=(1.0, 0.2, 0.2, 1.0), ns="ee_actual")
    ref_marker = mk_marker(1, ref_path, rgba=(0.2, 1.0, 0.2, 1.0), ns="ee_desired")

    duration = max(float(publish_duration_sec), 0.1)
    print(f"[line] 发布轨迹到 {topic}，持续 {duration:.1f} s...")
    start_time = time.time()
    while (time.time() - start_time) < duration:
        actual_marker.header.stamp = node.get_clock().now().to_msg()
        ref_marker.header.stamp = node.get_clock().now().to_msg()
        pub.publish(actual_marker)
        pub.publish(ref_marker)
        rclpy.spin_once(node, timeout_sec=0.1)
        time.sleep(0.5)
    
    node.destroy_node()
    rclpy.shutdown()
    return True


def _pub_traj(
    joint_names: list[str], q_path: np.ndarray, dt: float,
    controller_topic: str, ros_args: Optional[list[str]] = None
) -> bool:
    """发布关节轨迹到控制器"""
    try:
        import rclpy
        from rclpy.node import Node
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
    except Exception:
        return False

    class TrajNode(Node):
        pass

    rclpy.init(args=ros_args)
    node = TrajNode("arm_control_test")
    pub = node.create_publisher(JointTrajectory, controller_topic, 10)

    msg = JointTrajectory()
    msg.joint_names = list(joint_names)
    for i in range(q_path.shape[0]):
        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in q_path[i, :]]
        t = float((i + 1) * dt)
        sec = int(t)
        nsec = int((t - sec) * 1e9)
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        msg.points.append(pt)

    for _ in range(5):
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.1)

    node.destroy_node()
    rclpy.shutdown()
    print(f"[line] 已发布关节轨迹：{q_path.shape[0]} 点")
    return True


def _validate_rebot_trajectory(
    model,
    q0: np.ndarray,
    q_path: np.ndarray,
    dt: float,
    max_joint_speed: float,
    max_start_delta: float,
    max_joint_excursion: float,
    joint_limit_margin: float,
    min_dt: float,
) -> dict[str, float]:
    """在真实机械臂接收轨迹前执行不可跳过的安全检查。"""
    q0_vec = np.asarray(q0, dtype=float).reshape(-1)
    path = np.asarray(q_path, dtype=float)
    if path.ndim != 2 or path.shape != (path.shape[0], model.nq):
        raise ValueError(
            f"实物轨迹维度错误：期望 N x {model.nq}，实际为 {path.shape}"
        )
    if path.shape[0] == 0:
        raise ValueError("实物轨迹为空，禁止发送")
    if q0_vec.shape[0] != model.nq:
        raise ValueError(f"初始关节状态需要 {model.nq} 维")
    if not np.all(np.isfinite(q0_vec)) or not np.all(np.isfinite(path)):
        raise ValueError("实物轨迹包含 NaN 或 Inf，禁止发送")

    sample_dt = float(dt)
    if sample_dt + 1e-12 < float(min_dt):
        raise ValueError(
            f"实物轨迹 dt={sample_dt:.4f}s 小于安全下限 {float(min_dt):.4f}s；"
            "Rebot Action 执行周期约为 0.02s"
        )

    full_path = np.vstack([q0_vec, path])
    per_joint_speed = np.abs(np.diff(full_path, axis=0)) / sample_dt
    peak_joint_speed = float(np.max(per_joint_speed))
    start_delta = float(np.max(np.abs(path[0] - q0_vec)))
    joint_excursion = float(np.max(np.abs(path - q0_vec.reshape(1, -1))))

    speed_limit = max(float(max_joint_speed), 1e-6)
    if peak_joint_speed > speed_limit + 1e-6:
        raise ValueError(
            f"轨迹关节速度峰值 {peak_joint_speed:.4f} rad/s 超过实物限制 "
            f"{speed_limit:.4f} rad/s"
        )
    if start_delta > float(max_start_delta) + 1e-9:
        raise ValueError(
            f"首个轨迹点与真实姿态相差 {start_delta:.4f} rad，超过允许值 "
            f"{float(max_start_delta):.4f} rad"
        )
    if joint_excursion > float(max_joint_excursion) + 1e-9:
        raise ValueError(
            f"单次实验最大关节位移 {joint_excursion:.4f} rad，超过允许值 "
            f"{float(max_joint_excursion):.4f} rad"
        )

    lower = np.asarray(model.lowerPositionLimit, dtype=float).reshape(-1)
    upper = np.asarray(model.upperPositionLimit, dtype=float).reshape(-1)
    margin = max(float(joint_limit_margin), 0.0)
    lower_safe = lower + margin
    upper_safe = upper - margin
    for joint_idx in range(model.nq):
        min_q = float(np.min(full_path[:, joint_idx]))
        max_q = float(np.max(full_path[:, joint_idx]))
        if min_q < lower_safe[joint_idx] - 1e-6:
            raise ValueError(
                f"joint{joint_idx + 1} 最小角度 {min_q:.4f} rad 低于安全下限 "
                f"{lower_safe[joint_idx]:.4f} rad"
            )
        if max_q > upper_safe[joint_idx] + 1e-6:
            raise ValueError(
                f"joint{joint_idx + 1} 最大角度 {max_q:.4f} rad 高于安全上限 "
                f"{upper_safe[joint_idx]:.4f} rad"
            )

    summary = {
        "point_count": float(path.shape[0]),
        "duration": float(path.shape[0] * sample_dt),
        "peak_joint_speed": peak_joint_speed,
        "start_delta": start_delta,
        "joint_excursion": joint_excursion,
    }
    print(
        "[rebot] 轨迹安全检查通过："
        f"{path.shape[0]} 点，{summary['duration']:.2f}s，"
        f"速度峰值 {peak_joint_speed:.4f} rad/s，"
        f"最大关节位移 {joint_excursion:.4f} rad"
    )
    return summary


def _print_rebot_weight_summary(
    w_acc: np.ndarray,
    w_dec: np.ndarray,
    w_std: np.ndarray,
    dt: float,
) -> None:
    """输出实物预演的权重参与程度，避免融合方法退化为单一控制器。"""
    weights = {
        "w_acc": np.asarray(w_acc, dtype=float).reshape(-1),
        "w_dec": np.asarray(w_dec, dtype=float).reshape(-1),
        "w_std": np.asarray(w_std, dtype=float).reshape(-1),
    }
    if any(values.size == 0 for values in weights.values()):
        print("[rebot] 权重日志为空，无法检查连续融合状态")
        return

    print("[rebot] 连续融合权重摘要：")
    for name, values in weights.items():
        print(
            f"  {name}: mean={float(np.mean(values)):.4f}, "
            f"min={float(np.min(values)):.4f}, max={float(np.max(values)):.4f}"
        )

    weight_matrix = np.column_stack([
        weights["w_acc"],
        weights["w_dec"],
        weights["w_std"],
    ])
    sum_error = float(np.max(np.abs(np.sum(weight_matrix, axis=1) - 1.0)))
    if weight_matrix.shape[0] > 1:
        max_rate = float(np.max(np.abs(np.diff(weight_matrix, axis=0))) / max(float(dt), 1e-9))
    else:
        max_rate = 0.0
    print(
        f"  归一化最大误差={sum_error:.3e}，最大权重变化率={max_rate:.4f} 1/s"
    )

    active_peak = max(
        float(np.max(weights["w_acc"])),
        float(np.max(weights["w_dec"])),
    )
    if active_peak < 0.01:
        print(
            "[rebot] 警告：加速/减速权重峰值均低于 1%，"
            "当前工况下连续融合基本退化为稳态控制器。"
        )


def _send_rebot_trajectory(
    joint_names: list[str],
    q0: np.ndarray,
    q_path: np.ndarray,
    dt: float,
    action_name: str,
    timeout_margin: float,
    ros_args: Optional[list[str]] = None,
) -> dict[str, np.ndarray]:
    """通过 FollowJointTrajectory Action 执行实物轨迹并采集反馈。"""
    try:
        import rclpy
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from trajectory_msgs.msg import JointTrajectoryPoint
    except Exception as exc:
        raise RuntimeError(f"无法加载 Rebot Action 依赖：{exc}") from exc

    expected_names = [f"joint{i}" for i in range(1, 7)]
    if list(joint_names) != expected_names:
        raise ValueError(
            f"Rebot 实物要求关节顺序严格为 {expected_names}，当前为 {joint_names}"
        )

    class RebotTrajectoryNode(Node):
        def __init__(self) -> None:
            super().__init__("arm_control_test_rebot")
            self.client = ActionClient(self, FollowJointTrajectory, action_name)
            self.start_time = 0.0
            self.feedback_time: list[float] = []
            self.desired_q: list[list[float]] = []
            self.actual_q: list[list[float]] = []
            self.desired_dq: list[list[float]] = []
            self.actual_dq: list[list[float]] = []

        def feedback_callback(self, feedback_msg) -> None:
            feedback = feedback_msg.feedback
            desired_q = list(feedback.desired.positions)
            actual_q = list(feedback.actual.positions)
            if len(desired_q) != len(joint_names) or len(actual_q) != len(joint_names):
                return
            desired_dq = list(feedback.desired.velocities)
            actual_dq = list(feedback.actual.velocities)
            if len(desired_dq) != len(joint_names):
                desired_dq = [0.0] * len(joint_names)
            if len(actual_dq) != len(joint_names):
                actual_dq = [0.0] * len(joint_names)
            self.feedback_time.append(max(0.0, time.monotonic() - self.start_time))
            self.desired_q.append([float(v) for v in desired_q])
            self.actual_q.append([float(v) for v in actual_q])
            self.desired_dq.append([float(v) for v in desired_dq])
            self.actual_dq.append([float(v) for v in actual_dq])

    rclpy.init(args=ros_args)
    node = RebotTrajectoryNode()
    goal_handle = None
    try:
        if not node.client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"Rebot Action 不可用：{action_name}")

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joint_names)

        initial_point = JointTrajectoryPoint()
        initial_point.positions = [float(v) for v in np.asarray(q0).reshape(-1)]
        initial_point.time_from_start = Duration(sec=0, nanosec=0)
        goal.trajectory.points.append(initial_point)

        for index, q_target in enumerate(np.asarray(q_path, dtype=float)):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in q_target]
            point.velocities = [0.0] * len(joint_names)
            point.accelerations = [0.0] * len(joint_names)
            point_time = float((index + 1) * dt)
            sec = int(point_time)
            nanosec = int(round((point_time - sec) * 1e9))
            if nanosec >= 1_000_000_000:
                sec += 1
                nanosec -= 1_000_000_000
            point.time_from_start = Duration(sec=sec, nanosec=nanosec)
            goal.trajectory.points.append(point)

        print(
            f"[rebot] 向 {action_name} 发送 {len(goal.trajectory.points)} 个轨迹点，"
            f"预计执行 {q_path.shape[0] * float(dt):.2f}s"
        )
        node.start_time = time.monotonic()
        send_future = node.client.send_goal_async(
            goal,
            feedback_callback=node.feedback_callback,
        )
        rclpy.spin_until_future_complete(node, send_future, timeout_sec=5.0)
        if not send_future.done():
            raise RuntimeError("发送 Rebot 轨迹目标超时")
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError("Rebot 驱动拒绝了轨迹目标")

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + q_path.shape[0] * float(dt) + max(
            float(timeout_margin), 1.0
        )
        while rclpy.ok() and not result_future.done():
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() > deadline:
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=2.0)
                raise RuntimeError("Rebot 实物轨迹执行超时，已请求取消并保持当前位置")

        wrapped_result = result_future.result()
        if wrapped_result is None:
            raise RuntimeError("Rebot Action 未返回执行结果")
        result = wrapped_result.result
        if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(
                f"Rebot 轨迹执行失败：code={result.error_code}, "
                f"message={result.error_string}"
            )
        print(f"[rebot] 实物轨迹执行成功：{result.error_string}")

        joint_count = len(joint_names)
        return {
            "time": np.asarray(node.feedback_time, dtype=float),
            "desired_q": np.asarray(node.desired_q, dtype=float).reshape(-1, joint_count),
            "actual_q": np.asarray(node.actual_q, dtype=float).reshape(-1, joint_count),
            "desired_dq": np.asarray(node.desired_dq, dtype=float).reshape(-1, joint_count),
            "actual_dq": np.asarray(node.actual_dq, dtype=float).reshape(-1, joint_count),
        }
    except KeyboardInterrupt as exc:
        if goal_handle is not None:
            print("[rebot] 收到用户中断，正在请求取消轨迹并保持当前位置...")
            try:
                cancel_future = goal_handle.cancel_goal_async()
                rclpy.spin_until_future_complete(node, cancel_future, timeout_sec=2.0)
            except Exception as cancel_exc:
                print(f"[rebot] 取消轨迹请求失败：{cancel_exc}")
        raise RuntimeError("用户中断了 Rebot 实物轨迹") from exc
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _save_rebot_feedback(
    csv_path: str,
    model,
    frame_id: int,
    feedback: dict[str, np.ndarray],
    start_pos: np.ndarray,
    ref_path: np.ndarray,
    dt: float,
) -> np.ndarray:
    """保存编码器反馈，并返回用于 RViz 显示的真实末端轨迹。"""
    time_values = np.asarray(feedback["time"], dtype=float).reshape(-1)
    desired_q = np.asarray(feedback["desired_q"], dtype=float).reshape(-1, model.nq)
    actual_q = np.asarray(feedback["actual_q"], dtype=float).reshape(-1, model.nq)
    desired_dq = np.asarray(feedback["desired_dq"], dtype=float).reshape(-1, model.nq)
    actual_dq = np.asarray(feedback["actual_dq"], dtype=float).reshape(-1, model.nq)
    if time_values.size == 0:
        print("[rebot] 未收到 Action Feedback，无法生成实物反馈 CSV")
        return np.empty((0, 3), dtype=float)

    desired_data = model.createData()
    actual_data = model.createData()
    desired_ee = np.asarray([
        _ee_pos(pin, model, desired_data, q, frame_id) for q in desired_q
    ], dtype=float).reshape(-1, 3)
    actual_ee = np.asarray([
        _ee_pos(pin, model, actual_data, q, frame_id) for q in actual_q
    ], dtype=float).reshape(-1, 3)

    reference_times = np.concatenate([
        np.array([0.0], dtype=float),
        _time_samples(len(ref_path), dt),
    ])
    reference_points = np.vstack([
        np.asarray(start_pos, dtype=float).reshape(1, 3),
        np.asarray(ref_path, dtype=float).reshape(-1, 3),
    ])
    sampled_reference = np.column_stack([
        np.interp(time_values, reference_times, reference_points[:, axis])
        for axis in range(3)
    ])
    joint_error = desired_q - actual_q
    ee_error = np.linalg.norm(sampled_reference - actual_ee, axis=1)

    columns = [time_values.reshape(-1, 1)]
    columns.extend([desired_q, actual_q, joint_error, desired_dq, actual_dq])
    columns.extend([sampled_reference, desired_ee, actual_ee, ee_error.reshape(-1, 1)])
    data = np.column_stack(columns)

    labels = ["time"]
    for prefix in ("desired_q", "actual_q", "joint_error", "desired_dq", "actual_dq"):
        labels.extend([f"{prefix}{index}" for index in range(1, model.nq + 1)])
    labels.extend([
        "reference_x", "reference_y", "reference_z",
        "desired_ee_x", "desired_ee_y", "desired_ee_z",
        "actual_ee_x", "actual_ee_y", "actual_ee_z",
        "ee_error_norm",
    ])

    out_path = os.path.abspath(csv_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savetxt(
        out_path,
        data,
        delimiter=",",
        header=",".join(labels),
        comments="",
    )
    print(
        f"[rebot] 实物反馈已写入 {out_path}；"
        f"末端 RMSE={float(np.sqrt(np.mean(ee_error ** 2))):.6f} m，"
        f"最大误差={float(np.max(ee_error)):.6f} m"
    )
    return actual_ee


def _pub_phase(
    ek_values: np.ndarray, ee_values: np.ndarray,
    ek_topic: str, ee_topic: str,
    ros_args: Optional[list[str]] = None
) -> bool:
    """发布阶段判据（Ek / Ee）到调试话题"""
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import Float64
    except Exception:
        return False

    class MetricNode(Node):
        pass

    rclpy.init(args=ros_args)
    node = MetricNode("arm_phase_metric_pub")
    pub_ek = node.create_publisher(Float64, ek_topic, 10)
    pub_ee = node.create_publisher(Float64, ee_topic, 10)

    n = min(int(ek_values.shape[0]), int(ee_values.shape[0]))
    for i in range(n):
        msg_ek = Float64()
        msg_ee = Float64()
        msg_ek.data = float(ek_values[i])
        msg_ee.data = float(ee_values[i])
        pub_ek.publish(msg_ek)
        pub_ee.publish(msg_ee)
        rclpy.spin_once(node, timeout_sec=0.0)

    # 末值额外发送几次，方便调试工具稳定收到
    if n > 0:
        msg_ek = Float64()
        msg_ee = Float64()
        msg_ek.data = float(ek_values[n - 1])
        msg_ee.data = float(ee_values[n - 1])
        for _ in range(5):
            pub_ek.publish(msg_ek)
            pub_ee.publish(msg_ee)
            rclpy.spin_once(node, timeout_sec=0.05)

    node.destroy_node()
    rclpy.shutdown()
    return True


def _save_log(
    csv_path: str,
    controller_name: str,
    time: np.ndarray,
    q_step: np.ndarray,
    pos_err: np.ndarray,
    dq_speed: np.ndarray,
    w_acc: np.ndarray,
    w_dec: np.ndarray,
    w_std: np.ndarray,
    ek: np.ndarray,
    ee: np.ndarray,
) -> bool:
    """仿真结束后将控制调试数据写入 CSV（numpy 一次性写盘）"""
    try:
        data = np.column_stack([
            np.array(time, dtype=float).reshape(-1),
            np.array(q_step, dtype=float).reshape(-1),
            np.array(pos_err, dtype=float).reshape(-1),
            np.array(dq_speed, dtype=float).reshape(-1),
            np.array(w_acc, dtype=float).reshape(-1),
            np.array(w_dec, dtype=float).reshape(-1),
            np.array(w_std, dtype=float).reshape(-1),
            np.array(ek, dtype=float).reshape(-1),
            np.array(ee, dtype=float).reshape(-1),
        ])
        out_path = os.path.abspath(csv_path)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savetxt(
            out_path,
            data,
            delimiter=",",
            header=(
                f"controller={controller_name}\n"
                "time,q_step_norm,pos_err_norm,dq_speed_norm,w_acc,w_dec,w_std,Ek,Ee"
            ),
            comments="",
        )
        print(f"[log] 控制日志已写入: {out_path}")
        return True
    except Exception as ex:
        print(f"[log] 写入 CSV 失败: {ex}")
        return False


def _read_joints(
    joint_names: list[str], joint_state_topic: str,
    timeout_sec: float, ros_args: Optional[list[str]] = None
) -> Optional[np.ndarray]:
    """从指定 JointState 话题读取关节位置。"""
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
    except Exception:
        return None

    topic = str(joint_state_topic or "/joint_states")

    class JSNode(Node):
        def __init__(self):
            super().__init__("arm_control_test_joint_reader")
            self._latest: Optional[JointState] = None
            self._sub = self.create_subscription(
                JointState,
                topic,
                self._cb,
                qos_profile_sensor_data,
            )
        def _cb(self, msg: JointState) -> None:
            self._latest = msg

    rclpy.init(args=ros_args)
    node = JSNode()
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        rclpy.spin_once(node, timeout_sec=0.1)
        msg = node._latest
        if msg is None:
            continue
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in name_to_idx for n in joint_names):
            q_out = np.array([float(msg.position[name_to_idx[n]]) for n in joint_names], dtype=float)
            node.destroy_node()
            rclpy.shutdown()
            return q_out

    node.destroy_node()
    rclpy.shutdown()
    return None


def _default_urdf() -> str:
    """获取默认 URDF 路径。当前论文仿真默认使用 Rebot DM 六轴机械臂。"""
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory("robot_model")
        path = os.path.join(share_dir, "urdf", "rebot_dm.urdf")
        if os.path.exists(path):
            return path
    except Exception:
        pass
    return "/home/standard/rebot_ws/src/robot_model/urdf/rebot_dm.urdf"


def _default_initial_q(model) -> np.ndarray:
    """返回默认初始关节角。

    为了让论文仿真与后续 Rebot 实物实验保持一致，默认初始位姿采用
    Rebot 上电零位，即 joint1~joint6 全部为 0。实物运行时仍应优先读取
    当前 /joint_states，而不是假设机械臂一定在零位。
    """
    q0 = np.array(pin.neutral(model), dtype=float).reshape(-1)
    return _clip_q(model, q0)


def _split_args(argv: list[str]) -> Tuple[list[str], list[str]]:
    """分离 ROS 参数和用户参数"""
    try:
        from rclpy.utilities import remove_ros_args
        return list(argv), list(remove_ros_args(argv))
    except Exception:
        return list(argv), list(argv)


def _default_log(controller_name: str) -> str:
    """根据控制器名称生成默认日志文件名，避免多组实验互相覆盖。"""
    safe_name = str(controller_name).replace(os.sep, "_")
    return f"control_metrics_{safe_name}.csv"


def _default_experiment_log(trajectory: str, controller_name: str) -> str:
    """根据轨迹类型和控制器名称生成更清楚的实验日志名。"""
    safe_traj = str(trajectory).replace(os.sep, "_")
    safe_ctrl = str(controller_name).replace(os.sep, "_")
    return f"control_metrics_{safe_traj}_{safe_ctrl}.csv"


def _validate_csv_output_path(path: str, label: str) -> None:
    """在机械臂运动前检查实验日志路径，避免执行完成后才写盘失败。"""
    if not str(path).strip():
        raise ValueError(f"{label}不能为空")

    out_path = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isdir(out_path):
        raise IsADirectoryError(
            f"{label}必须是 CSV 文件路径，当前路径是目录：{out_path}。"
            f"例如：{os.path.join(out_path, 'run1_feedback.csv')}"
        )
    if not out_path.lower().endswith(".csv"):
        raise ValueError(
            f"{label}必须以 .csv 结尾，当前路径为：{out_path}"
        )

    parent = os.path.dirname(out_path) or "."
    if os.path.exists(parent) and not os.path.isdir(parent):
        raise NotADirectoryError(
            f"{label}的父路径不是目录：{parent}"
        )


def _ctrl_key(name: str) -> str:
    """兼容旧控制器名称，并统一转换为短名称。"""
    aliases = {
        "default_controller": "default",
        "acc_controller": "acc",
        "dec_controller": "dec",
        "std_controller": "std",
        "fused_controller": "fused",
        "fused_no_ek_controller": "fused_no_ek",
        "fused_no_ee_controller": "fused_no_ee",
        "fused_fixed_controller": "fused_fixed",
        "fused_switch_controller": "fused_switch",
    }
    return aliases.get(name, name)


_WEIGHT_PARAMS = {
    "ek_ref": 0.03,
    "ee_ref": 0.0015,
    "err_ref": 0.003,
    "acc_gain": 0.35,
    "dec_gain": 1.20,
    "std_base": 1.70,
    "std_near_gain": 1.00,
}

# Rebot 实物专用归一化尺度。该组数值来自 20 mm / 10 s 实物工况的
# 预演能量分布，不改变原有离线仿真和 Gazebo 实验的默认参数。
_REBOT_WEIGHT_DEFAULTS = {
    "ek_ref": 1.0e-5,
    "ee_ref": 1.0e-8,
    "err_ref": 1.0e-4,
}

_CTRL_PARAMS = {
    "acc_kp_scale": 1.00,
    "acc_damping_scale": 1.00,
    "acc_dq_scale": 1.00,
    "dec_kp_scale": 0.75,
    "dec_damping_scale": 2.00,
    "dec_dq_scale": 0.75,
    "dec_output_scale": 0.75,
    "std_kp_scale": 1.00,
    "std_damping_scale": 1.00,
    "std_dq_scale": 1.00,
}


def _update_tuning_params(args: argparse.Namespace) -> None:
    """
    从命令行更新权重调度和阶段控制器参数。

    这些参数默认值与原实验一致；只有显式传参时才改变行为。
    这样做的目的，是让论文调参过程可以用脚本复现，而不是手工改代码。
    """
    for key in _WEIGHT_PARAMS:
        value = getattr(args, key, None)
        if value is not None:
            _WEIGHT_PARAMS[key] = float(value)

    for key in _CTRL_PARAMS:
        value = getattr(args, key, None)
        if value is not None:
            _CTRL_PARAMS[key] = float(value)


def _phase_energy(
    pin, model, data, q: np.ndarray, dq: np.ndarray, ref_pos: np.ndarray, frame_id: int
) -> Tuple[float, float]:
    """
    阶段判据计算：
    - Ek = 0.5 * dq^T M(q) dq（物理动能近似）
    - Ee = 0.5 * k_e * ||ref_pos - pos||^2（末端位置误差势能）
    """
    q2 = np.array(q, dtype=float).reshape(-1)
    dq2 = np.array(dq, dtype=float).reshape(-1)

    # 物理动能：Ek = 0.5 * dq^T M(q) dq，并做数值稳定保护
    M = np.array(pin.crba(model, data, q2), dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        M = np.eye(max(1, dq2.shape[0]), dtype=float)
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    M = 0.5 * (M + M.T)  # 抑制数值误差导致的非对称

    n = int(min(M.shape[0], dq2.shape[0]))
    if n <= 0:
        ek = 0.0
    else:
        M_use = M[:n, :n]
        dq_use = dq2[:n]
        M_use = M_use + 1e-9 * np.eye(n, dtype=float)  # 轻微正则化，避免奇异
        ek_raw = float(dq_use @ (M_use @ dq_use))
        if not np.isfinite(ek_raw):
            ek = 0.0
        else:
            ek = 0.5 * max(ek_raw, 0.0)

    pos = _ee_pos(pin, model, data, q2, frame_id)
    pos_err = np.array(ref_pos, dtype=float).reshape(3) - np.array(pos, dtype=float).reshape(3)
    k_e = 1000.0
    ee = 0.5 * k_e * float(np.dot(pos_err, pos_err))
    return ek, ee


def _phase_weights(
    ek: float, ee: float,
    pos_err: float,
    c0: float, c1: float,
) -> Tuple[float, float, float]:
    """
    基于广义能量状态构造连续融合权重。

    调整后的设计思想：
    - 加速权重 w_acc：误差能量较大、但当前动能不高时增加；
    - 减速权重 w_dec：当前动能较高时增加，用来抑制速度峰值和折线拐角冲击；
    - 稳态权重 w_std：始终保持较高基线，误差接近 0 时进一步增加。

    为什么不再直接令 w_acc 与 Ek 正相关：
    如果机械臂已经运动得很快，Ek 会变大。此时继续提高加速权重会导致
    折线轨迹附近速度峰值和加速度峰值过高。因此这里采用
    Ee_n * (1 - Ek_n) 作为加速判据，即“误差大但速度还不高”才加速。

    归一化指标：
      Ek_n = Ek / (Ek + Ek_ref)
      Ee_n = Ee / (Ee + Ee_ref)
      e_near = 1 / (1 + ||e|| / e_ref)

    原参数 c0、c1 保留在函数签名中，主要为了兼容旧命令行参数。
    """
    eps = 1e-12
    ek2 = max(float(ek), 0.0)
    ee2 = max(float(ee), 0.0)
    pos_err = max(float(pos_err), 0.0)

    # 这些常数来自离线对比实验调参。数量级与当前机械臂模型、
    # dt=0.01 s、t_line=10 s、kp=6.0 的默认实验设置匹配。
    # 通过命令行参数可以覆盖它们，用于可复现的参数扫描。
    ek_ref = float(_WEIGHT_PARAMS["ek_ref"])      # 动能归一化尺度
    ee_ref = float(_WEIGHT_PARAMS["ee_ref"])      # 误差能量归一化尺度
    err_ref = float(_WEIGHT_PARAMS["err_ref"])    # 末端误差尺度，单位 m

    acc_gain = float(_WEIGHT_PARAMS["acc_gain"])
    dec_gain = float(_WEIGHT_PARAMS["dec_gain"])
    std_base = float(_WEIGHT_PARAMS["std_base"])
    std_near_gain = float(_WEIGHT_PARAMS["std_near_gain"])

    ek_n = ek2 / (ek2 + ek_ref + eps)
    ee_n = ee2 / (ee2 + ee_ref + eps)
    e_near = 1.0 / (1.0 + pos_err / max(err_ref, eps))

    raw_acc = acc_gain * ee_n * (1.0 - ek_n)
    raw_dec = dec_gain * ek_n
    raw_std = std_base + std_near_gain * e_near

    # 数值保护：保持非负并归一化，确保和为 1
    raw = np.array([raw_acc, raw_dec, raw_std], dtype=float)
    raw = np.clip(raw, 0.0, None)
    s = float(np.sum(raw))
    if s <= 1e-12:
        return 0.0, 0.0, 1.0
    raw = raw / s
    return float(raw[0]), float(raw[1]), float(raw[2])


def _phase_weights_no_ek(
    ee: float,
    pos_err: float,
    c0: float,
    c1: float,
) -> Tuple[float, float, float]:
    """
    消融版本 1：去掉动能项 Ek。

    作用：
    - 保留误差能量 Ee 对加速权重的影响；
    - 不再根据动能大小提高减速权重。

    论文解释：
    如果该版本在折线或高速工况中速度峰值、加速度峰值明显上升，
    就能说明动能项 Ek 对抑制运动冲击是有贡献的。
    """
    return _phase_weights(
        ek=0.0,
        ee=ee,
        pos_err=pos_err,
        c0=c0,
        c1=c1,
    )


def _phase_weights_no_ee(
    ek: float,
    pos_err: float,
    c0: float,
    c1: float,
) -> Tuple[float, float, float]:
    """
    消融版本 2：去掉误差能量项 Ee。

    作用：
    - 保留动能 Ek 对减速权重的影响；
    - 不再根据末端误差能量提高加速权重。

    论文解释：
    如果该版本误差收敛变慢或 RMSE 增大，就能说明误差能量项 Ee
    对跟踪精度和误差响应有贡献。
    """
    return _phase_weights(
        ek=ek,
        ee=0.0,
        pos_err=pos_err,
        c0=c0,
        c1=c1,
    )


def _phase_weights_fixed() -> Tuple[float, float, float]:
    """
    消融版本 3：固定权重融合。

    作用：
    - 仍然融合 acc、dec、std 三个阶段控制器；
    - 但权重不随 Ek、Ee 或误差大小变化。

    论文解释：
    该版本用于区分“多控制器简单平均融合”和“基于能量状态连续调度”
    的差异。如果完整 fused 优于该版本，就能说明连续权重调度本身
    具有实验价值，而不只是多个控制器求平均。
    """
    return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0


def _phase_weights_discrete_switch(
    ek: float,
    ee: float,
    pos_err: float,
    c0: float,
    c1: float,
) -> Tuple[float, float, float]:
    """
    消融版本 4：离散切换控制。

    作用：
    - 仍然使用 Ek、Ee 和误差距离计算阶段判据；
    - 仍然使用 acc、dec、std 三个阶段控制器；
    - 但每个采样时刻只选择一个阶段，权重变成 one-hot。

    离散判据：
    - 若归一化动能 Ek_n 较高，说明当前运动速度状态较强，切换到减速阶段；
    - 若误差能量 Ee_n 或误差距离 e_n 较高，说明需要快速逼近参考轨迹，
      切换到加速阶段；
    - 其余情况切换到稳态阶段。

    论文解释：
    该版本用于突出“连续融合”的价值。它与完整 fused 使用相同的状态
    量和相同的阶段控制器，区别在于 fused 对三个阶段输出进行连续加权，
    fused_switch 则按阈值进行硬切换。如果硬切换带来更大的速度总变差、
    加速度峰值或权重突变，就能说明连续融合有助于减小阶段切换时的
    控制不连续。
    """
    eps = 1e-12
    ek_ref = float(_WEIGHT_PARAMS["ek_ref"])
    ee_ref = float(_WEIGHT_PARAMS["ee_ref"])
    err_ref = float(_WEIGHT_PARAMS["err_ref"])

    ek_n = max(float(ek), 0.0) / (max(float(ek), 0.0) + ek_ref + eps)
    ee_n = max(float(ee), 0.0) / (max(float(ee), 0.0) + ee_ref + eps)
    err_n = max(float(pos_err), 0.0) / (max(float(pos_err), 0.0) + err_ref + eps)

    # 阈值来自归一化状态量范围分析。减速优先级最高，避免高动能阶段
    # 仍然进入加速阶段；误差较大但动能不高时再进入加速阶段。
    if ek_n > 0.45:
        return 0.0, 1.0, 0.0
    if ee_n > 0.35 or err_n > 0.35:
        return 1.0, 0.0, 0.0
    return 0.0, 0.0, 1.0


def _select_phase_weights(
    controller_name: str,
    ek: float,
    ee: float,
    pos_err: float,
    c0: float,
    c1: float,
) -> Tuple[float, float, float]:
    """
    根据控制器名称选择完整权重或消融权重。

    注意：default、acc、dec、std 这类非融合控制器不会真正使用这里的
    权重结果，但仍然返回完整权重用于日志记录和调试。
    """
    ctrl = _ctrl_key(controller_name)
    if ctrl == "fused_no_ek":
        return _phase_weights_no_ek(ee, pos_err, c0, c1)
    if ctrl == "fused_no_ee":
        return _phase_weights_no_ee(ek, pos_err, c0, c1)
    if ctrl == "fused_fixed":
        return _phase_weights_fixed()
    if ctrl == "fused_switch":
        return _phase_weights_discrete_switch(ek, ee, pos_err, c0, c1)
    return _phase_weights(ek, ee, pos_err, c0, c1)



def _norm_weights(w_acc: float, w_dec: float, w_std: float) -> Tuple[float, float, float]:
    """对融合权重做数值保护并归一化"""
    w = np.array([w_acc, w_dec, w_std], dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    s = float(np.sum(w))
    if s <= 1e-12:
        return 0.0, 0.0, 1.0
    w = w / s
    return float(w[0]), float(w[1]), float(w[2])


def ctrl_fused(
    w_acc: float, w_dec: float, w_std: float,
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    连续权重融合控制：
    dq = w_acc * dq_acc + w_dec * dq_dec + w_std * dq_std

    注：控制输出为关节速度增量向量 dq。
    """
    w_acc2, w_dec2, w_std2 = _norm_weights(w_acc, w_dec, w_std)

    dq_acc, _ = ctrl_acc(
        pin, model, data, q, frame_id, ref_pos, dt, kp, damping, dq_max, ref_vel
    )
    dq_dec, _ = ctrl_dec(
        pin, model, data, q, frame_id, ref_pos, dt, kp, damping, dq_max, ref_vel
    )
    dq_std, _ = ctrl_std(
        pin, model, data, q, frame_id, ref_pos, dt, kp, damping, dq_max, ref_vel
    )

    dq_acc = np.array(dq_acc, dtype=float).reshape(-1)
    dq_dec = np.array(dq_dec, dtype=float).reshape(-1)
    dq_std = np.array(dq_std, dtype=float).reshape(-1)

    dq_fused = (
        w_acc2 * dq_acc
        + w_dec2 * dq_dec
        + w_std2 * dq_std
    )
    dq_fused = np.nan_to_num(dq_fused, nan=0.0, posinf=0.0, neginf=0.0)
    q_next, p_next = _step_state(
        pin, model, data, q, dq_fused, dt, frame_id
    )
    return q_next, p_next, (w_acc2, w_dec2, w_std2)


def ctrl_default(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    默认控制器（保留原有控制算法）。

    这里沿用原先的 DLS IK 步进，返回 dq 与当前位置 p。
    """
    return _dls_step(pin, model, data, q, frame_id, ref_pos, dt, kp, damping, dq_max, ref_vel)


def ctrl_acc(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加速阶段控制器（DLS IK）。

    目标：在误差较大且系统动能不高时略微提高响应速度。

    注意这里不再使用过强的加速参数。论文实验中发现，如果加速阶段
    增益过大，折线轨迹拐角处会带来较高的关节速度峰值和加速度峰值。
    """
    kp_acc = float(kp) * float(_CTRL_PARAMS["acc_kp_scale"])
    damping_acc = max(float(damping) * float(_CTRL_PARAMS["acc_damping_scale"]), 1e-6)
    dq_max_acc = max(float(dq_max) * float(_CTRL_PARAMS["acc_dq_scale"]), 1e-6)
    return _dls_step(
        pin, model, data, q, frame_id, ref_pos,
        dt, kp_acc, damping_acc, dq_max_acc, ref_vel
    )


def ctrl_dec(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    减速阶段控制器（DLS IK）。

    目标：抑制振动、平滑减速、降低控制峰值。
    """
    kp_dec = float(kp) * float(_CTRL_PARAMS["dec_kp_scale"])
    damping_dec = max(float(damping) * float(_CTRL_PARAMS["dec_damping_scale"]), 1e-6)
    dq_max_dec = max(float(dq_max) * float(_CTRL_PARAMS["dec_dq_scale"]), 1e-6)

    pos = _ee_pos(pin, model, data, q, frame_id)
    err = (ref_pos.reshape(3) - pos).reshape(3)
    if ref_vel is None:
        task_vel = kp_dec * err
    else:
        task_vel = np.array(ref_vel, dtype=float).reshape(3) + kp_dec * err
    jac = _ee_jacobian(pin, model, data, q, frame_id)

    # DLS IK 主结构保持不变
    lhs = jac @ jac.T + (damping_dec ** 2) * np.eye(3)
    dq = jac.T @ np.linalg.solve(lhs, task_vel)

    # 速度限幅（减速阶段更保守）
    dq_norm = float(np.linalg.norm(dq))
    if dq_norm > dq_max_dec:
        dq = dq * (dq_max_dec / dq_norm)

    # 额外衰减项，进一步平滑减速并压低峰值
    dq *= float(_CTRL_PARAMS["dec_output_scale"])

    return np.array(dq, dtype=float).reshape(-1), pos


def ctrl_std(
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    稳态阶段控制器（DLS IK）。

    目标：高精度、小残余振动、小力矩变化。
    """
    kp_std = float(kp) * float(_CTRL_PARAMS["std_kp_scale"])
    damping_std = max(float(damping) * float(_CTRL_PARAMS["std_damping_scale"]), 1e-6)
    dq_max_std = max(float(dq_max) * float(_CTRL_PARAMS["std_dq_scale"]), 1e-6)

    pos = _ee_pos(pin, model, data, q, frame_id)
    err = (ref_pos.reshape(3) - pos).reshape(3)
    if ref_vel is None:
        task_vel = kp_std * err
    else:
        task_vel = np.array(ref_vel, dtype=float).reshape(3) + kp_std * err
    jac = _ee_jacobian(pin, model, data, q, frame_id)

    # DLS IK 主结构
    lhs = jac @ jac.T + (damping_std ** 2) * np.eye(3)
    dq = jac.T @ np.linalg.solve(lhs, task_vel)

    # 先做硬限幅，保证上界安全
    dq_norm = float(np.linalg.norm(dq))
    if dq_norm > dq_max_std:
        dq = dq * (dq_max_std / dq_norm)

    # 再做平滑饱和，减小控制变化突变
    dq = dq_max_std * np.tanh(dq / max(dq_max_std, 1e-9))

    return np.array(dq, dtype=float).reshape(-1), pos


def run_controller(
    controller_name: str,
    w_acc: float, w_dec: float, w_std: float,
    pin, model, data, q: np.ndarray, frame_id: int, ref_pos: np.ndarray,
    dt: float, kp: float, damping: float, dq_max: float,
    ref_vel: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """按实验参数选择控制器，并返回下一步状态、末端位置和实际权重。"""
    ctrl = _ctrl_key(controller_name)
    if ctrl in {"fused", "fused_no_ek", "fused_no_ee", "fused_fixed", "fused_switch"}:
        return ctrl_fused(
            w_acc, w_dec, w_std,
            pin, model, data, q, frame_id, ref_pos,
            dt, kp, damping, dq_max, ref_vel
        )

    controller_map = {
        "default": (ctrl_default, (0.0, 0.0, 0.0)),
        "acc": (ctrl_acc, (1.0, 0.0, 0.0)),
        "dec": (ctrl_dec, (0.0, 1.0, 0.0)),
        "std": (ctrl_std, (0.0, 0.0, 1.0)),
    }
    if ctrl not in controller_map:
        raise ValueError(f"未知控制器：{controller_name}")

    ctrl_fn, fixed_weights = controller_map[ctrl]
    dq, _ = ctrl_fn(
        pin, model, data, q, frame_id, ref_pos,
        dt, kp, damping, dq_max, ref_vel
    )
    q_next, p_next = _step_state(
        pin, model, data, q, dq, dt, frame_id
    )
    return q_next, p_next, fixed_weights



def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pinocchio 机械臂轨迹跟踪实验")
    parser.add_argument("--urdf", type=str, default="", help="URDF 路径")
    parser.add_argument("--ee-frame", type=str, default="end_link", help="末端 frame 名称")
    parser.add_argument(
        "--trajectory",
        type=str,
        choices=["line", "circle", "polyline", "recovery"],
        default="line",
        help="轨迹规划类型：line=直线，circle=圆形，polyline=多段折线，recovery=Ee误差恢复",
    )
    parser.add_argument("--line-offset", type=float, nargs=3, default=[0.0, -0.04, -0.03],
                        help="直线终点相对当前末端位置的偏移 [m]")
    parser.add_argument("--circle-radius", type=float, default=0.025,
                        help="圆形轨迹半径 [m]")
    parser.add_argument("--circle-axis", type=str, choices=["xy", "xz", "yz"], default="yz",
                        help="圆形轨迹所在平面")
    parser.add_argument("--recovery-offset", type=float, nargs=3, default=[0.0, -0.03, 0.02],
                        help="Ee 误差恢复工况的初始参考偏移 [m]")
    parser.add_argument("--dt", type=float, default=0.01, help="控制步长 [s]")
    parser.add_argument("--t-line", type=float, default=10.0,
                        help="轨迹总时间 [s]，保留原参数名以兼容旧命令")
    parser.add_argument("--kp", type=float, default=6.0, help="位置误差比例增益")
    parser.add_argument("--damping", type=float, default=1e-2, help="阻尼系数")
    parser.add_argument("--dq-max", type=float, default=1.2, help="关节速度上限 [rad/s]")
    parser.add_argument(
        "--control",
        type=str,
        choices=["none", "ros2", "rebot"],
        default="none",
        help="控制模式：none=仅计算；ros2=发布 Gazebo 轨迹；rebot=Rebot 实物 Action",
    )
    parser.add_argument("--joint-names", type=str, nargs="+",
                        default=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                        help="关节名称，Rebot DM 默认使用 joint1~joint6")
    parser.add_argument("--initial-q", type=float, nargs="*", default=[],
                        help="离线仿真初始关节角；不填写时使用 Rebot 安全初始位姿")
    parser.add_argument("--controller-topic", type=str, default="/arm_controller/joint_trajectory",
                        help="控制器话题")
    parser.add_argument(
        "--rebot-action",
        type=str,
        default="/rebotarm/follow_joint_trajectory",
        help="Rebot 实物 FollowJointTrajectory Action 名称",
    )
    parser.add_argument(
        "--execute-hardware",
        action="store_true",
        help="确认向 Rebot 实物发送轨迹；未设置时只计算并执行安全检查",
    )
    parser.add_argument("--joint-state-topic", type=str, default="/joint_states",
                        help="关节状态话题；Gazebo 默认 /joint_states，实物 Rebot 通常为 /rebotarm/joint_states")
    parser.add_argument("--joint-state-timeout", type=float, default=5.0,
                        help="等待关节状态的超时时间 [s]")
    parser.add_argument("--require-joint-state", action="store_true",
                        help="ROS2 控制模式下必须读取当前关节状态；读取失败时停止，避免实物突然回默认姿态")
    parser.add_argument(
        "--hardware-max-joint-speed",
        type=float,
        default=0.1,
        help="实物发送前允许的单关节速度峰值 [rad/s]",
    )
    parser.add_argument(
        "--hardware-max-start-delta",
        type=float,
        default=0.02,
        help="实物首轨迹点相对真实姿态的最大变化 [rad]",
    )
    parser.add_argument(
        "--hardware-max-joint-excursion",
        type=float,
        default=0.35,
        help="单次实物实验允许的最大关节位移 [rad]",
    )
    parser.add_argument(
        "--hardware-joint-limit-margin",
        type=float,
        default=0.0,
        help="实物轨迹相对 URDF 关节限位保留的裕量 [rad]",
    )
    parser.add_argument(
        "--hardware-min-dt",
        type=float,
        default=0.02,
        help="实物 Action 允许的最小轨迹采样周期 [s]",
    )
    parser.add_argument(
        "--hardware-timeout-margin",
        type=float,
        default=10.0,
        help="实物轨迹预期时长之外的超时余量 [s]",
    )
    parser.add_argument(
        "--hardware-log-csv",
        type=str,
        default="",
        help="Rebot 编码器反馈 CSV；不填写时根据 --log-csv 自动生成",
    )
    parser.add_argument(
        "--hardware-merged-log-csv",
        type=str,
        default="",
        help="规划权重/能量与实物反馈合并 CSV；不填写时根据 feedback 文件名生成",
    )
    parser.add_argument("--rviz-frame", type=str, default="world", help="RViz frame_id")
    parser.add_argument("--rviz-topic", type=str, default="/ee_line_traj", help="RViz topic")
    parser.add_argument("--rviz-line-width", type=float, default=0.004, help="RViz 线宽 [m]")
    parser.add_argument("--rviz-publish-duration", type=float, default=60.0,
                        help="末端轨迹 marker 持续发布时间 [s]，避免 RViz 启动慢时错过轨迹")
    parser.add_argument("--publish-rviz", action="store_true", help="发布末端轨迹 marker 到 RViz")
    parser.add_argument("--debug-ek-topic", type=str, default="/debug/phase_ek", help="Ek 调试话题")
    parser.add_argument("--debug-ee-topic", type=str, default="/debug/phase_ee", help="Ee 调试话题")
    parser.add_argument("--weight-c", type=float, default=1e-4, help="稳态基线能量项 c")
    parser.add_argument("--ek-ref", type=float, default=None, help="权重调度 Ek 归一化尺度")
    parser.add_argument("--ee-ref", type=float, default=None, help="权重调度 Ee 归一化尺度")
    parser.add_argument("--err-ref", type=float, default=None, help="权重调度误差距离尺度 [m]")
    parser.add_argument("--acc-gain", type=float, default=None, help="加速权重增益")
    parser.add_argument("--dec-gain", type=float, default=None, help="减速权重增益")
    parser.add_argument("--std-base", type=float, default=None, help="稳态权重基线")
    parser.add_argument("--std-near-gain", type=float, default=None, help="接近稳态时的稳态权重增益")
    parser.add_argument("--acc-kp-scale", type=float, default=None, help="加速阶段 kp 缩放")
    parser.add_argument("--acc-damping-scale", type=float, default=None, help="加速阶段阻尼缩放")
    parser.add_argument("--acc-dq-scale", type=float, default=None, help="加速阶段关节速度上限缩放")
    parser.add_argument("--dec-kp-scale", type=float, default=None, help="减速阶段 kp 缩放")
    parser.add_argument("--dec-damping-scale", type=float, default=None, help="减速阶段阻尼缩放")
    parser.add_argument("--dec-dq-scale", type=float, default=None, help="减速阶段关节速度上限缩放")
    parser.add_argument("--dec-output-scale", type=float, default=None, help="减速阶段输出速度缩放")
    parser.add_argument("--std-kp-scale", type=float, default=None, help="稳态阶段 kp 缩放")
    parser.add_argument("--std-damping-scale", type=float, default=None, help="稳态阶段阻尼缩放")
    parser.add_argument("--std-dq-scale", type=float, default=None, help="稳态阶段关节速度上限缩放")
    parser.add_argument("--log-csv", type=str, default="", help="控制日志 CSV 输出路径")
    parser.add_argument(
        "--controller-name",
        type=str,
        choices=[
            "default",
            "acc",
            "dec",
            "std",
            "fused",
            "fused_no_ek",
            "fused_no_ee",
            "fused_fixed",
            "fused_switch",
            "default_controller",
            "acc_controller",
            "dec_controller",
            "std_controller",
            "fused_controller",
            "fused_no_ek_controller",
            "fused_no_ee_controller",
            "fused_fixed_controller",
            "fused_switch_controller",
        ],
        default="fused",
        help="实验控制器选择；fused_no_ek/fused_no_ee/fused_fixed/fused_switch 用于消融实验",
    )
    
    if argv is None:
        argv = sys.argv[1:]
    ros_args, user_args = _split_args(list(argv))
    args = parser.parse_args(user_args)
    if args.control == "rebot":
        for key, value in _REBOT_WEIGHT_DEFAULTS.items():
            if getattr(args, key, None) is None:
                setattr(args, key, value)
    _update_tuning_params(args)
    ctrl_name = _ctrl_key(args.controller_name)
    if not args.log_csv:
        args.log_csv = _default_experiment_log(args.trajectory, ctrl_name)
    if not args.hardware_log_csv:
        log_root, log_ext = os.path.splitext(args.log_csv)
        args.hardware_log_csv = f"{log_root}_hardware_feedback{log_ext or '.csv'}"
    if not args.hardware_merged_log_csv:
        feedback_root, feedback_ext = os.path.splitext(args.hardware_log_csv)
        if feedback_root.endswith("_feedback"):
            feedback_root = feedback_root[:-len("_feedback")]
        args.hardware_merged_log_csv = (
            f"{feedback_root}_merged{feedback_ext or '.csv'}"
        )

    _validate_csv_output_path(args.log_csv, "规划日志路径")
    if args.control == "rebot":
        _validate_csv_output_path(args.hardware_log_csv, "实物反馈日志路径")
        _validate_csv_output_path(args.hardware_merged_log_csv, "合并日志路径")

    if args.execute_hardware and args.control != "rebot":
        raise ValueError("--execute-hardware 只能与 --control rebot 一起使用")
    if args.control == "rebot" and args.initial_q:
        raise ValueError("Rebot 实物模式禁止使用 --initial-q，必须读取真实编码器状态")
    if args.control == "rebot":
        expected_joint_names = [f"joint{i}" for i in range(1, 7)]
        if list(args.joint_names) != expected_joint_names:
            raise ValueError(
                f"Rebot 实物关节顺序必须为 {expected_joint_names}"
            )
        if args.joint_state_topic == "/joint_states":
            args.joint_state_topic = "/rebotarm/joint_states"

    # 加载 URDF
    if not args.urdf:
        args.urdf = _default_urdf()
    if not os.path.exists(args.urdf):
        raise FileNotFoundError(f"URDF 不存在：{args.urdf}")

    model = pin.buildModelFromUrdf(args.urdf)
    data = model.createData()
    frame_id = _frame_id(model, args.ee_frame)

    # 获取初始关节角度。离线论文实验可以显式传 --initial-q；
    # ROS2/Gazebo/实物模式优先读取当前关节状态，并可用 --require-joint-state
    # 强制读不到就停止，避免真实机械臂突然追向默认零位。
    if args.initial_q:
        if len(args.initial_q) != model.nq:
            raise ValueError(f"--initial-q 需要 {model.nq} 个数值，当前给出 {len(args.initial_q)} 个")
        q0 = _clip_q(model, np.array(args.initial_q, dtype=float).reshape(-1))
    elif args.control in ("ros2", "rebot"):
        q0 = _read_joints(
            list(args.joint_names),
            args.joint_state_topic,
            args.joint_state_timeout,
            ros_args,
        )
        if q0 is None:
            msg = (
                f"无法从 {args.joint_state_topic} 读取关节状态。"
                "若连接实物，已停止以避免机械臂突然追向默认姿态；"
                "请确认关节状态话题、关节名和控制器已启动。"
            )
            if args.require_joint_state or args.control == "rebot":
                raise RuntimeError(msg)
            print(f"[line] {msg} 当前未启用 --require-joint-state，回退到 Rebot 零位初始姿态。")
            q0 = _default_initial_q(model)
    else:
        q0 = _default_initial_q(model)
    q = q0.copy()
    start_pos = _ee_pos(pin, model, data, q, frame_id)

    # 创建点到点终点
    end_pos = start_pos + np.array(args.line_offset, dtype=float).reshape(3)

    # 计算轨迹。这里先一次性规划完整参考路径 ref_path_plan，
    # 主循环只按索引取参考点。这样代码结构更像论文中的“轨迹规划模块”，
    # 而不是在控制循环里临时拼一个参考点。
    steps = max(1, int(round(args.t_line / args.dt)))
    time_plan = _time_samples(steps, args.dt)
    ref_path_plan = _plan_reference_path(
        trajectory=args.trajectory,
        start_pos=start_pos,
        end_pos=end_pos,
        times=time_plan,
        duration=args.t_line,
        circle_radius=args.circle_radius,
        circle_axis=args.circle_axis,
        recovery_offset=np.array(args.recovery_offset, dtype=float).reshape(3),
    )
    ref_vel_plan = _path_velocities(ref_path_plan, args.dt)
    q_path = []
    actual_path = []
    ref_path = []
    ek_log = []
    ee_log = []
    time_log = []
    q_step_log = []
    pos_err_log = []
    dq_log = []
    w_acc_log = []
    w_dec_log = []
    w_std_log = []

    for i in range(steps):
        t_now = float(time_plan[i])
        ref_pos = ref_path_plan[i]
        ref_vel = ref_vel_plan[i]
        q_prev = q.copy()
        dq_base, _ = ctrl_default(
            pin, model, data, q_prev, frame_id, ref_pos,
            args.dt, args.kp, args.damping, args.dq_max, ref_vel
        )
        ek, ee = _phase_energy(
            pin, model, data, q_prev, dq_base, ref_pos, frame_id
        )
        pos_err = _pos_err_norm(pin, model, data, q_prev, frame_id, ref_pos)
        w_acc, w_dec, w_std = _select_phase_weights(
            ctrl_name,
            ek,
            ee,
            pos_err,
            c0=args.weight_c,
            c1=0.1
        )
        q, pos, (w_acc, w_dec, w_std) = run_controller(
            ctrl_name,
            w_acc, w_dec, w_std,
            pin, model, data, q_prev, frame_id, ref_pos,
            args.dt, args.kp, args.damping, args.dq_max, ref_vel
        )
        # 仅记录标量，避免在实时循环中做磁盘 IO
        q_step = float(np.linalg.norm(np.array(q, dtype=float).reshape(-1) - q_prev))
        pos_err = float(np.linalg.norm(np.array(ref_pos, dtype=float).reshape(3) - np.array(pos, dtype=float).reshape(3)))
        dq_est = (np.array(q, dtype=float).reshape(-1) - q_prev) / max(float(args.dt), 1e-9)
        dq_norm = float(np.linalg.norm(dq_est))
        time_log.append(t_now)
        q_step_log.append(q_step)
        pos_err_log.append(pos_err)
        dq_log.append(dq_norm)
        w_acc_log.append(float(w_acc))
        w_dec_log.append(float(w_dec))
        w_std_log.append(float(w_std))

        ek_log.append(ek)
        ee_log.append(ee)
        q_path.append(q.copy())
        actual_path.append(pos)
        ref_path.append(ref_pos)

    q_path = np.asarray(q_path, dtype=float).reshape(-1, model.nq)
    actual_path = np.asarray(actual_path, dtype=float).reshape(-1, 3)
    ref_path = np.asarray(ref_path, dtype=float).reshape(-1, 3)
    ek_log = np.asarray(ek_log, dtype=float).reshape(-1)
    ee_log = np.asarray(ee_log, dtype=float).reshape(-1)

    time_log = np.asarray(time_log, dtype=float).reshape(-1)
    q_step_log = np.asarray(q_step_log, dtype=float).reshape(-1)
    pos_err_log = np.asarray(pos_err_log, dtype=float).reshape(-1)
    dq_log = np.asarray(dq_log, dtype=float).reshape(-1)
    w_acc_log = np.asarray(w_acc_log, dtype=float).reshape(-1)
    w_dec_log = np.asarray(w_dec_log, dtype=float).reshape(-1)
    w_std_log = np.asarray(w_std_log, dtype=float).reshape(-1)

    rviz_actual_path = actual_path

    # 发布到 Gazebo 的 ROS2 轨迹控制器。
    if args.control == "ros2":
        _pub_traj(
            list(args.joint_names), q_path, args.dt,
            args.controller_topic, ros_args
        )
        _pub_phase(
            ek_log, ee_log, args.debug_ek_topic, args.debug_ee_topic, ros_args
        )

    # Rebot 实物模式与 Gazebo 完全分离。默认只计算并检查；只有显式传入
    # --execute-hardware 才会把轨迹发送到真实机械臂。
    if args.control == "rebot":
        if ctrl_name in {
            "fused", "fused_no_ek", "fused_no_ee", "fused_fixed", "fused_switch"
        }:
            _print_rebot_weight_summary(
                w_acc=w_acc_log,
                w_dec=w_dec_log,
                w_std=w_std_log,
                dt=args.dt,
            )
        else:
            print(
                f"[rebot] 当前控制器为 {ctrl_name}，不使用连续融合权重。"
            )
        _validate_rebot_trajectory(
            model=model,
            q0=q0,
            q_path=q_path,
            dt=args.dt,
            max_joint_speed=args.hardware_max_joint_speed,
            max_start_delta=args.hardware_max_start_delta,
            max_joint_excursion=args.hardware_max_joint_excursion,
            joint_limit_margin=args.hardware_joint_limit_margin,
            min_dt=args.hardware_min_dt,
        )
        if not args.execute_hardware:
            print(
                "[rebot] 当前为实物预演模式：未发送任何运动命令。"
                "确认机械臂工作区域和轨迹检查结果后，再增加 --execute-hardware。"
            )
        else:
            feedback = _send_rebot_trajectory(
                joint_names=list(args.joint_names),
                q0=q0,
                q_path=q_path,
                dt=args.dt,
                action_name=args.rebot_action,
                timeout_margin=args.hardware_timeout_margin,
                ros_args=ros_args,
            )
            hardware_ee_path = _save_rebot_feedback(
                csv_path=args.hardware_log_csv,
                model=model,
                frame_id=frame_id,
                feedback=feedback,
                start_pos=start_pos,
                ref_path=ref_path,
                dt=args.dt,
            )
            if hardware_ee_path.shape[0] > 0:
                rviz_actual_path = hardware_ee_path

    # 离线论文实验默认只写 CSV；需要可视化时显式开启 RViz marker 发布
    if args.publish_rviz:
        _pub_markers(
            rviz_actual_path, ref_path, args.rviz_frame,
            args.rviz_topic, args.rviz_line_width,
            args.rviz_publish_duration,
            ros_args
        )

    _save_log(
        args.log_csv,
        ctrl_name,
        time_log,
        q_step_log,
        pos_err_log,
        dq_log,
        w_acc_log,
        w_dec_log,
        w_std_log,
        ek_log,
        ee_log,
    )

    if args.control == "rebot" and args.execute_hardware:
        try:
            from robot_model.rebot_log_tools import merge_rebot_logs

            merge_rebot_logs(
                planning_csv=args.log_csv,
                feedback_csv=args.hardware_log_csv,
                output_csv=args.hardware_merged_log_csv,
                urdf_path=args.urdf,
                ee_frame=args.ee_frame,
            )
        except Exception as exc:
            print(f"[merge] 自动生成实物合并日志失败：{exc}")


if __name__ == "__main__":
    main()
