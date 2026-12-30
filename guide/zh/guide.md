# 建模、部署与排错

## 1. 问题形式与建模

empQP 求解带线性约束、参数有界的凸二次规划与线性规划：

$$
\begin{aligned}
z^*(\theta) = \arg\min_{z \in \mathbb{R}^n} \quad & \frac{1}{2} z^\top H z + (c + F \theta)^\top z \\
\text{s.t.} \quad & A z \le b + S \theta, \quad A_{\text{eq}} z = b_{\text{eq}} + S_{\text{eq}} \theta, \\
& lb_\theta \le \theta \le ub_\theta, \quad G_\theta \theta \le h_\theta.
\end{aligned}
$$

- **支持类型**：严格凸 QP（$H \succ 0$）、半正定 QP（$H \succeq 0$）和纯 LP（Python 传 `H=None`，C 传 `NULL`）。最优解不唯一时取最小欧氏范数解。
- **线性 MPC 建模**：直接用 `empqp.LinearMpc.from_state_space(...)` + `empqp.dare(A, B, Q, R)`，支持参考跟踪（`C_ref`）、控制增量限幅（`du_min/max`, `R_du`）与多面体约束，`to_problem()` 自动附带 $u_0^*$ 的输出映射。
  - **参数 $\theta$ 排列顺序**：固定为 `[x0, ref, u_prev]`（按需拼接，可用 `mpc.param_names` 核对或直接用 `mpc.pack_theta(...)`）；自定义 `A_theta` 的列须严格按此顺序。
  - **`C_ref` 与混合约束步次**：提供 `C_ref` 时，`Q` 和 `P` 维度须为输出维 `(n_y, n_y)`；提供 `G_u` 时混合约束 $G_x x_k + G_u u_k \le g_{\text{stage}}$ 从 $k=0$ 步生效，仅给 `G_x`（无 `G_u`）时从 $k=1$ 步生效。
- **建模检查清单**：
  - 目标二次项前自带 $\frac{1}{2}$，无 $\frac{1}{2}$ 的公式请先乘 `2.0`。
  - 不等式右侧为 $+S\theta$，注意符号；参数上下界 `lb_th`/`ub_th` 尽量写紧，变量和约束缩放到接近 $O(1)$。
  - Python 与 C 接口均按常规行优先传入；仅 Rust 底层 `MpqpRaw.ath` 为 `(p, k_th)` 转置存放。
  - 浓缩 MPC 省去了仅与 $x_0$ 相关的常数二次项，若需精确非负 Bellman 值函数曲面，请用未浓缩等式形式建模。

---

## 2. 按场景选择部署方案 { #deployment }

| 场景 | 推荐入口 | 特点与注意 |
|---|---|---|
| **单片机嵌入式 C99** | `mpc.generate_c99(sol, prefix="ctrl", scalar="f32", auto_clip_u=True, out_dir="./gen_c")` | 默认 `fast_bst`（内联/查表唯一律 BST，极速）；可选 `tondel`/`bvh`（支持 `boundary="strict"` 严格检洞）、`storage_scalar="f32"` 混合精度、`clip_prune_saturated=True` LP 认证剪枝、`single_header=True`。纯 C99 零 `malloc`/零 `libm`/0 B 静态 RAM。 |
| **CPU 精确查表** | `sol.eval(theta)` / `sol.evaluator(prob, fallback=FallbackPolicy.ONLINE)` | 支持单点、批量多线程与解析雅可比 `return_jacobian=True`。 |
| **PyTorch 可微层 / GPU** | `empqp.QpLayer(sol, device="auto")` / `CudaParetoTable` | 精确解析梯度 $F_r$；有 NVIDIA GPU 自动走 CUDA；`on_miss="nan"` 支持 RL 掩码损失无 `0*NaN` 梯度污染。 |
| **流式 Lipschitz / 超大规模** | `prob.solve(sink_mode=SinkMode.LIPSCHITZ, max_mem_bytes=...)` / `on_region` | 常数内存流式算 $L_2/L_F/L_1/L_\infty$ 与最坏点见证，超内存自动分域并在 `stderr` 实时输出 `max_L2`，超时/超内存仍保留已观测见证。 |
| **高维或区域过多（跳过全显式）** | `prob.build_cert_tree(target_max_iters=6)` / `sol.hybrid_evaluator(prob, top_k=128)` / `prob.online_solver()` | `CertTree` 无需全显式即可有界迭代在线求解（高维建议 `allow_oblique_splits=False`）；`Hybrid` 只保留 Top-$K$ 显式区域 + 轨迹热启动。 |

!!! warning "单片机部署与认证注意事项"
    - `fast_bst` 不做叶内半空间验证，在盒内不可行洞中也会返回 `OK` 并外推；安全关键固件请配合 `output_clip` 与物理边界保护，或改用 `tondel`/`bvh` + `boundary="strict"`。
    - `<prefix>_eval` 返回 `0 (OK)`、`1 (THIN)`、`4 (EXTRAPOLATED)` 为有效输出；负值、`2 (OUT_OF_DOMAIN)`、`3 (NOT_FOUND)` 时 `u_out` 会被清零，请先判状态码再驱动执行器。新默认 `fast_bst f32` 在切换面无宽松容差超限；若改用 `tondel`/`bvh` `f32` 且要求严格可行，遇到 `THIN (1)` 建议配合 `output_clip` 或切双精度/备用控制律。
    - **刚性高维分区的 `f32` 精度提示**：1D–5D 良态控制器可用纯 `scalar="f32"`；但存在极薄区域（$r_{\min} \lesssim 10^{-5}$）且大增益律（$\|F\|\cdot\text{scale} \sim 10^5$）的刚性高维 MPC 中，纯 `f32` 运算会放大舍入与 `THIN`（$10^{-5}$）容差误差，建议改用 `scalar="f64"` 或混合精度 `scalar="f64", storage_scalar="f32"`（Flash 减半、精度 $\sim 10^{-5}$），并始终开启 `output_clip`（`auto_clip_u=True`）。
    - **禁止 `-ffast-math` / `-Ofast`**：生成的 C99 代码依赖 IEEE-754 非有限值检查（`NaN`/`Inf` 故障关闭），请用 `-O2` 或 `-O3` 编译，勿开启 `-ffast-math`。
    - `.mpqpbin` 不保存 `output_map`，用 CLI 对保存的 MPC 文件算 $u_0^*$ Lipschitz 时请显式传 `--lip-rows 0`（多输入传 `0,1,...`）。
    - **mpLP / PSD-QP 的 Lipschitz 语义**：严格凸 mpQP 的解连续，报告的 `L2` 为精确全局 Lipschitz 常数；而 mpLP / PSD-QP 在切换边界上可能发生跳变，报告的 `L2` 仅表示各区域内部雅可比范数的最大值（不含跨边界跳变）。
    - **内存预算与区域上限**：流式 `--max-mem` 触发自动分域后需留出单个活动叶与递归栈余量（通常建议至少数 MiB，过紧会返回 `MEMORY_LIMIT` 但仍保留已观测最坏 `L2` 与见证点）；触发 `max_regions`（`REGION_LIMIT`）时不返回部分解表（`sol` 为 `None`）。

常用命令行速查：

```bash
# 离线求解并做独立校验
empqp-cli solve problem.mpqpbin --threads 4 --verify --out solution.empqpsol

# 流式计算 u0 全局 Lipschitz 常数（限内存自动分域）
empqp-cli solve mpc.mpqpbin --threads 4 --sink lipschitz --lip-rows 0 --max-mem 16GB

# 导出单片机 C99 代码并用严格编译选项检查（支持 --flag=value）
empqp-cli codegen-c solution.empqpsol --out-dir ./gen_c --prefix mpc_ctrl --u-indices 0 --scalar f32 --verify-cc

# 测试 CPU 查表速度或认证热启动树
empqp-cli eval-exact solution.empqpsol --prob problem.mpqpbin --queries 100000 --verify-kkt
empqp-cli eval-cert-tree problem.mpqpbin --max-iters 6 --max-mem-mb 32 --queries 10000 --verify-kkt
```

---

## 3. 常见状态码与排查

| 状态码（`SolveStatus`） | 含义与排查方向 |
|---|---|
| `SOLVED` (`0`) | 求解完成。建议打开 `verify=True` 独立复核无漏区、无重叠且 KKT $\le 10^{-9}$。若 `stats.n_thin_traversed > 0`，说明有半径小于 `radius`（默认 `1e-7`）的窄区被跳过：高增益问题可把 `radius` 调小（最低 `1e-10`），或运行时开 `Evaluator(prob, fallback=ONLINE)` 自动兜底。 |
| `INFEASIBLE` (`1`) | 参数范围内无可行解。先取单点用 `prob.online_solver().solve(th0)` 核对约束符号。 |
| `EMPTY_DOMAIN` (`2`) | 参数域为空。检查 `lb_th <= ub_th` 与 $G_\theta \theta \le h_\theta$ 是否矛盾。 |
| `NON_CONVEX` (`3`) | $H$ 在等式零空间上存在负特征值。 |
| `UNBOUNDED` (`4`) | 目标函数无下界（mpLP/PSD-QP 常见原因是缺少变量上下界）。 |
| `INVALID_INPUT` (`5`) | 矩阵含 `NaN`/`Inf`、维度不匹配或 `radius < 1e-7`。 |
| `TIME_LIMIT` / `REGION_LIMIT` / `MEMORY_LIMIT` (`6`–`8`) | 触及资源上限（CLI JSONL 对应 `TimeLimitReached` / `RegionLimitReached` / `MemoryLimitReached`）。`REGION_LIMIT` 不返回部分解表；`LIPSCHITZ` 模式会保留已观测最坏范数与见证点。可调大预算、用 `COUNT_ONLY`/`LIPSCHITZ` 流式摸底，或改用 `CertTree`/`HybridEvaluator`。 |
| `NUMERICAL_ERROR` (`9`) | 条件数超出容差（或开了 `strict_radius_cut=True` 遇跨阈值半径）。先把变量和约束缩放到 $O(1)$ 量级。 |

完整参数与返回字段请见英文参考：[Python API](../reference/python-api.md) · [CLI](../reference/cli.md) · [C99 FFI](../reference/c-api.md)。
