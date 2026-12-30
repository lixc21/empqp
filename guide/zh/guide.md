# 使用指南

## 1. 问题形式与建模

empQP 求解带线性约束和参数边界的凸二次规划与线性规划：

$$
\begin{aligned}
z^*(\theta) = \arg\min_{z \in \mathbb{R}^n} \quad & \frac{1}{2} z^\top H z + (c + F \theta)^\top z \\
\text{s.t.} \quad & A z \le b + S \theta, \quad A_{\text{eq}} z = b_{\text{eq}} + S_{\text{eq}} \theta, \\
& lb_\theta \le \theta \le ub_\theta, \quad G_\theta \theta \le h_\theta.
\end{aligned}
$$

- 支持严格凸二次规划、半正定二次规划，以及纯线性规划（Python 传 `H=None` 即可）。解不唯一时自动取最小范数解。
- 做线性 MPC 时，直接用 `empqp.LinearMpc.from_state_space(...)` 和 `empqp.dare(A, B, Q, R)` 即可，不用自己手推浓缩矩阵，支持参考跟踪、控制增量限幅和状态约束。
- 常见建模注意点：目标二次项前自带 $\frac{1}{2}$；不等式右侧写作 $+S\theta$；参数上下界尽量给紧，变量和约束尽量缩放到 $O(1)$ 量级。

---

## 2. 按场景选择用法 { #deployment }

| 使用场景 | 推荐入口 | 说明 |
|---|---|---|
| **单片机 C99 控制代码** | `mpc.generate_c99(sol, prefix="ctrl", scalar="f32", auto_clip_u=True, out_dir="./gen_c")` | 生成独立 `.h`/`.c` 文件，不动态分配内存、不依赖数学库、不占静态内存。默认最快模式支持边界外推；需要严格越界检测可改用 `index="tondel"` 或 `"bvh"` 配合 `boundary="strict"`。 |
| **CPU 快速查表** | `sol.eval(theta)` 或 `sol.evaluator(prob, fallback=FallbackPolicy.ONLINE)` | 支持单点、多线程批量查询和解析梯度；开启在线兜底后，落入极窄跳过区域会自动补算精确解。 |
| **PyTorch 可微层 / GPU 批量计算** | `empqp.QpLayer(sol)` / `CudaParetoTable` | 有 NVIDIA 显卡时自动走 CUDA，内部自带精确解析梯度，可直接嵌入训练循环。 |
| **只算区域数或全局 Lipschitz 常数** | `prob.solve(sink_mode=SinkMode.LIPSCHITZ, max_mem_bytes=...)` | 不保存整张查找表，内存受限时自动分域计算，适合千万到数十亿区域的大问题。 |
| **维数太高、不适合全显式展开** | `prob.build_cert_tree(...)` / `sol.hybrid_evaluator(prob, top_k=128)` / `prob.online_solver()` | 用有界迭代树或只保留高频区域加在线求解，兼顾速度和内存。 |

嵌入式部署记住三条就够了：

1. 调用生成的 `<prefix>_eval` 时先看状态码再输出到执行器（`0` 正常、`1` 边界容差命中、`4` 越界外推；其余状态会把输出清零，此时应切到安全保护逻辑）。
2. 编译时用 `-O2` 或 `-O3`，**不要开 `-ffast-math`**，否则会破坏内置的异常值保护。
3. 常规 1–5 维控制器直接用单精度 `f32` 即可；如果高维问题条件数很差，改用双精度 `f64`，或者用混合精度 `scalar="f64", storage_scalar="f32"`（体积减半、精度更高）。

常用命令行示例：

```bash
# 求解并做独立精度验证
empqp-cli solve problem.mpqpbin --threads 4 --verify --out solution.empqpsol

# 导出单片机 C99 代码并自动用 gcc 严格编译检查
empqp-cli codegen-c solution.empqpsol --out-dir ./gen_c --prefix mpc_ctrl --u-indices 0 --scalar f32 --verify-cc

# 在限定内存下流式计算首步控制量的全局 Lipschitz 常数
empqp-cli solve mpc.mpqpbin --threads 4 --sink lipschitz --lip-rows 0 --max-mem 16GB
```

---

## 3. 常见返回状态与排查

| 状态 | 含义与处理建议 |
|---|---|
| `SOLVED` | 求解完成。建议打开 `verify=True` 独立检查无漏区、无重叠。若有极窄区域被跳过，可把 `radius` 调小（最低 `1e-10`），或在线上开启兜底求解。 |
| `INFEASIBLE` / `EMPTY_DOMAIN` | 参数范围内无可行解，或参数上下界相互矛盾。可先取一个具体参数点用 `prob.online_solver().solve(th0)` 核对约束符号。 |
| `NON_CONVEX` / `UNBOUNDED` | 目标函数非凸或无下界（线性规划常见原因是变量缺上下界）。 |
| `INVALID_INPUT` | 矩阵含 `NaN`/`Inf`、维度不匹配，或 `radius < 1e-10`。 |
| `TIME_LIMIT` / `MEMORY_LIMIT` / `REGION_LIMIT` | 达到时间、内存或区域数上限。可放宽预算，改用流式统计摸底，或切换到混合求值 / 认证树方案。 |
| `NUMERICAL_ERROR` | 数值条件过差，建议先把变量和约束系数缩放到 $O(1)$ 附近再求解。 |

需要查完整参数表与边界行为，请看英文参考文档：[Python API](../reference/python-api.md) · [CLI](../reference/cli.md) · [C99 FFI](../reference/c-api.md)。
