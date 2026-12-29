# empQP 中文指南

**empQP** 是一个纯 Rust 写的多参数 QP/LP（显式 MPC）求解与部署工具。

它的核心思路很简单：**在离线阶段把参数化优化问题提前算成一张精确的分段线性查表模型**，在线运行时直接查表就能拿到最优解，不再需要现场迭代求解——在 CPU 上百纳秒出结果，在单片机上只占几 KB Flash 且零动态内存，在 NVIDIA 显卡上最高接近每秒十亿次，也可以直接作为可微层放进 PyTorch。

![显式线性 MPC 二维区域划分与三维控制曲面](../assets/figures/hero_mpc_2d_3d.svg)

## 快速导航

| 你想做什么 | 推荐页面 | 常用入口 |
|---|---|---|
| **Python 建模与线性 MPC** | [建模、部署与排错](guide.md) | `pip install empqp`、`LinearMpc`、`sol.eval(theta)` |
| **导出单片机 C99 代码** | [部署到各平台](guide.md#deployment) | `sol.generate_c99(...)`、`empqp-cli codegen-c` |
| **GPU 批量求值 / PyTorch 可微层** | [部署到各平台](guide.md#deployment) | `pip install "empqp[torch,cuda]"`、`empqp.QpLayer` |
| **看可视化效果与性能测试** | [画廊与基准测试](gallery-and-benchmarks.md) · [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) | 206 道公开算例与复现脚本 |

## 安装与最小示例

```bash
pip install empqp                 # 核心求解器 + NumPy + 线性 MPC 建模（Python 3.10+）
pip install "empqp[viz]"          # 2D / 3D 矢量绘图（Matplotlib）
pip install "empqp[torch]"        # PyTorch 可微层 empqp.QpLayer
pip install "empqp[cuda]"         # NVIDIA GPU 加速（Linux / Windows x86_64）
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
    print(f"区域数: {sol.num_regions} | 验证通过: {stats.verify_passed} | u0* =", out.z[:, 0])
```

继续阅读：[建模、部署与排错](guide.md) · [画廊与基准测试](gallery-and-benchmarks.md) · [英文 API 参考](../reference/python-api.md)。
