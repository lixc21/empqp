# empQP 中文指南

**empQP** 是纯 Rust 编写、零外部运行时依赖的**多参数 QP/LP 与显式 MPC 高性能引擎**。离线阶段把参数化优化问题编译为经独立 KKT 认证的分段线性查找表，在线阶段实现纳秒级确定性控制——离线严格单核比现役基线快 **11×–249×**，嵌入式 C99 代码比 ParametricDAQP 快 **5.8×**（且 **0 B 静态 RAM**），NVIDIA 显卡批量吞吐高达 **9.65 亿次/秒**。

| 离线单核速度（`1T`） | 30 秒求解覆盖率（192 题） | 嵌入式 C99（`-O3`, `f32`） | 规模上限与在线部署 |
|---|---|---|---|
| 比 ParametricDAQP **快 11.3×**<br>比 PPOPT **快 249×**<br>*（**0.21 秒**即追平前者 30 秒解题数）* | **81.2%**（单核）/ **90.1%**（16 核）<br>对比 45.8%（PDAQP）与 14.6%（PPOPT）<br>PSD-QP & 纯 mpLP **100%** 全解 | 27–107 区仅 **3.7–11.4 ns**<br>比 PDAQP **快 2.0×–11.7×**<br>**0 B** 静态 RAM · 零 `malloc`/`libm` | **31.0 亿** 精确区域（零数值报错）<br>CPU 单核 **160 ns**（700 万次/秒）<br>RTX 4090 **9.65 亿次/秒** · PyTorch 可微层 |

![empQP vs ParametricDAQP 与 PPOPT：192 题单核离线生存曲线与嵌入式 C99 延迟对比](../assets/figures/benchmark_overview.svg)

## 快速导航

| 你想做什么 | 推荐页面 | 常用入口 |
|---|---|---|
| **Python 建模与线性 MPC** | [建模、部署与排错](guide.md) | `pip install empqp`、`LinearMpc`、`sol.eval(theta)` |
| **导出单片机 C99 代码** | [部署到各平台](guide.md#deployment) | `sol.generate_c99(...)`、`empqp-cli codegen-c` |
| **GPU 批量求值 / PyTorch 可微层** | [部署到各平台](guide.md#deployment) | `pip install "empqp[torch,cuda]"`、`empqp.QpLayer` |
| **看完整基准对比与矢量画廊** | [画廊与基准测试](gallery-and-benchmarks.md) · [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) | 206 道公开算例与复现脚本 |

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

![显式线性 MPC 二维区域划分与三维控制曲面](../assets/figures/hero_mpc_2d_3d.svg)

继续阅读：[建模、部署与排错](guide.md) · [画廊与基准测试](gallery-and-benchmarks.md) · [英文 API 参考](../reference/python-api.md)。
