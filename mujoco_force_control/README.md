# reBot Arm MuJoCo 混合位置/力控制

基于 reBot Arm B601-DM 机械臂模型实现的 MuJoCo 竖直墙面力控仿真。项目覆盖从自由空间接近到稳定接触的完整闭环：机械臂沿 `+x` 方向接近软墙，接触后控制墙面法向力，同时保持 `y-z` 平面位置和末端姿态。

![reBot MuJoCo 接触场景](docs/simulation_snapshot.png)

## 实验结果

默认实验依次执行：

1. `0-1.0 s`：保持初始位姿；
2. `1.0-2.8 s`：五次多项式平滑接近竖直墙面；
3. `2.8-3.2 s`：停在预接触点，等待末端速度衰减；
4. `3.2-3.75 s`：法向力由 0 N 平滑过渡至 5 N；
5. `3.75-5.4 s`：保持 5 N；
6. `5.4-5.95 s`：法向力由 5 N 平滑过渡至 9 N；
7. `5.95-8.0 s`：保持 9 N。

![位置与力控制结果](docs/force_control_results.png)

本仓库固化结果由 `1 ms` 仿真步长的默认实验生成：

| 指标 | 结果 |
| --- | ---: |
| 稳态法向力 RMSE | 0.0120 N |
| 稳态法向力 MAE | 0.0074 N |
| 首次触墙峰值 | 5.0491 N |
| 第二次力过渡超调 | 0.0750 N |
| 稳态接触保持率 | 100% |
| 最大关节力矩 | 6.9427 N·m |
| 力矩饱和占比 | 0% |
| 最大墙面切向位置误差 | 0.3933 mm |

这些数值用于验证算法实现和实验可重复性。MuJoCo 中的接触力可直接读取，模型也没有真实系统的传感器噪声、结构柔性、摩擦误差和通信时延，因此不能把上述结果解释为实机性能。

## 控制方法

自由空间阶段采用笛卡尔阻抗：

```text
F_p = K_p (x_d - x) - K_d x_dot
M_o = K_o e_R - D_o omega
```

接触阶段使用法向力 PI，并保留速度阻尼：

```text
F_n = sat(F_d + K_fp(F_d - F_m) + K_fi integral(F_d - F_m) + D_f v_n)
```

控制器将墙面法向 `+x` 轴替换为 `F_n`，`y-z` 切向位置和三轴姿态仍由阻抗环控制。最终关节指令为：

```text
tau = h(q, q_dot) + J^T W + N tau_posture
```

其中 `h(q, q_dot)` 是 MuJoCo 计算的重力、科氏力和离心力补偿，`N` 是阻尼伪逆构造的零空间投影。输出按各关节力矩限制逐项裁剪，并记录饱和状态。

```mermaid
flowchart LR
    A[位姿与力目标] --> B[平滑指令生成]
    B --> C[位置/姿态阻抗]
    B --> D[法向力 PI]
    E[末端位姿与接触力] --> C
    E --> D
    C --> F[任务空间力旋量]
    D --> F
    F --> G[J 转置映射]
    H[动力学偏置补偿] --> I[力矩合成与限幅]
    G --> I
    I --> J[MuJoCo Rebot 模型]
    J --> E
```

墙体使用有限尺寸的竖直 box，近表面位于末端初始位置前方 `40 mm`。墙面接触参数模拟薄柔性垫；模型中只有 `ee_collision` 和 `contact_wall` 具备碰撞属性，集成测试会拒绝任何其他碰撞对。

## 从终端打开 MuJoCo

需要 Python 3.10 或更高版本。项目依赖 `mujoco`、`numpy` 和 `matplotlib`。

在终端中运行完整力控并打开 MuJoCo Viewer：

```bash
cd mujoco_force_control
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
rebot-force-demo --viewer --duration 120
```

如果当前环境已经装好依赖，可以直接运行：

```bash
cd /home/standard/exam/robot-arm-demo-publish/mujoco_force_control
./run_mujoco_viewer.sh
```

脚本默认运行 120 秒；例如 `./run_mujoco_viewer.sh 600` 会保持 Viewer 运行 10 分钟。等价的完整命令是：

```bash
PYTHONPATH=src python3 -m rebot_force_control --viewer --duration 120
```

只打开 MJCF 模型、不运行控制器：

```bash
cd /home/standard/exam/robot-arm-demo-publish/mujoco_force_control
python3 -m mujoco.viewer --mjcf=models/rebot_b601_force.xml
```

## 数据输出

无 Viewer 运行默认实验：

```bash
PYTHONPATH=src python3 -m rebot_force_control --output outputs/demo
```

默认输出位于 `outputs/demo/`：

- `force_control_log.csv`：1 kHz 全量时序数据；
- `metrics.json`：控制器配置、实验配置和评价指标；
- `force_control_results.png`：中文结果图。

无显示器环境下生成场景快照：

```bash
MUJOCO_GL=egl rebot-force-demo --snapshot
```

目标力和斜坡时间可以直接修改：

```bash
rebot-force-demo --first-force 4 --second-force 8 --ramp-duration 0.7
```

不安装项目也可以从源码运行：

```bash
PYTHONPATH=src python3 -m rebot_force_control --output outputs/demo
```

## 自动测试

测试使用 Python 标准库，无需额外测试框架：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

测试覆盖旋转误差、零误差偏置补偿、墙面力方向、关节力矩限幅、参数校验，以及实际 Rebot 模型的短时接触集成仿真。集成测试明确断言唯一碰撞对为末端接触球和竖直墙面。

## 目录结构

```text
mujoco_force_control/
├── models/rebot_b601_force.xml     # Rebot 动力学、网格与接触场景
├── run_mujoco_viewer.sh            # 终端一键启动交互式 Viewer
├── src/rebot_force_control/
│   ├── controller.py               # 混合位置/力控制器
│   ├── simulation.py               # 实验阶段、数据记录与指标
│   ├── plotting.py                 # 中文曲线与离屏渲染
│   └── cli.py                      # 命令行入口
├── tests/                          # 单元测试与接触集成测试
└── docs/                           # 固化的默认实验结果
```

## 向实机迁移

当前代码刻意停在仿真边界。接入真实 Rebot 前至少需要完成：

1. 使用六维力/力矩传感器，或经过标定的关节力矩观测器获得 `F_m`；
2. 对传感器零偏、工具重力和低通滤波进行独立验证；
3. 将 MuJoCo 的 `qfrc_bias` 替换为实机动力学前馈，并辨识摩擦；
4. 验证控制周期、通信时延、关节方向和力矩单位；
5. 增加独立的碰撞、超力、超速、通信丢失和急停状态机；
6. 从低目标力、低速度、软接触材料开始逐级放开实验范围。

在这些工作完成前，本项目只应作为控制算法仿真和接口设计依据，不应直接驱动真实机械臂。
