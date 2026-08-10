# reBot Arm Control Lab

面向 reBot Arm B601-DM 的机械臂控制实验仓库。目前包含一个可独立复现的 MuJoCo 混合位置/力控制项目，以及原有 ROS 2 轨迹控制代码。

## MuJoCo 力控仿真

[![MuJoCo force control](mujoco_force_control/docs/simulation_snapshot.png)](mujoco_force_control/README.md)

末端先在自由空间执行六维笛卡尔位姿阻抗控制，接触竖直软墙后切换法向力 PI，墙面切向位置和姿态继续保持。演示包含 5 N 与 9 N 两个稳态目标、平滑力指令、关节力矩限幅、碰撞对测试、CSV 日志、自动指标和无界面渲染。

完整说明、控制方程和复现命令见 [mujoco_force_control/README.md](mujoco_force_control/README.md)。

> 当前结果来自 MuJoCo 仿真，不代表真实机械臂的力控精度。实机迁移需要完成力/力矩观测、通信周期、摩擦与时延补偿以及独立安全状态机验证。
