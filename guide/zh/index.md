# empQP 中文文档

在单片机控制、高频仿真或强化学习里，往往需要反复求解同一个带参数的优化问题，在线迭代求解常常来不及。**empQP** 的思路很简单：在离线阶段一次性把所有可能参数下的精确解算成一张分区查找表，运行时直接查表就能拿到最优解，耗时从毫秒级降到纳秒级。

它用纯 Rust 从头编写，没有外部运行时依赖。离线单核比 `ParametricDAQP` 快 **11 倍**、比 `PPOPT` 快 **249 倍**，生成的单片机 C 代码平均快 **5.8 倍**，在 RTX 4090 上最高接近每秒 **10 亿次**。

![离线求解速度对比：192 道标准题单核测试](../assets/figures/bench_survival_1t.svg)

## 从哪里开始

| 你想做什么 | 对应页面 |
|---|---|
| **安装并跑通第一个例子** | 直接看下方代码，或读 [使用指南](guide.md) |
| **查看完整测试成绩与对比图** | [性能测试与绘图](gallery-and-benchmarks.md) |
| **导出单片机 C 代码 / 接入 GPU 和 PyTorch** | [使用指南](guide.md#deployment) |
| **查询详细接口参数** | [英文 API 参考](../reference/python-api.md) |

## 安装与上手

```bash
pip install empqp                 # 核心求解器 + NumPy + 线性 MPC 建模
pip install "empqp[viz]"          # 2D / 3D 绘图
pip install "empqp[torch]"        # PyTorch 可微层
pip install "empqp[cuda]"         # NVIDIA GPU 加速（Linux / Windows）
```

```python
import numpy as np
import empqp

A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
Q, R = np.diag([4.0, 1.0]), np.array([[0.2]])
mpc = empqp.LinearMpc.from_state_space(
    A, B, Q=Q, R=R, N=4, P=empqp.dare(A, B, Q, R),
    u_min=-0.8, u_max=0.8, x_min=[-3.0, -1.5], x_max=[3.0, 1.5],
)
sol, stats = mpc.solve(threads=2, verify=True)

with sol:
    out = sol.eval(np.array([[2.0, -0.5], [0.0, 0.0]]))
    print(f"区域数: {sol.num_regions} | 验证通过: {stats.verify_passed} | 控制量 =", out.z[:, 0])
```

![显式线性 MPC 二维区域划分与三维控制曲面](../assets/figures/hero_mpc_2d_3d.svg)
