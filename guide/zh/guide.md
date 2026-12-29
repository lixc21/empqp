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

- **支持的问题类型**：严格凸 QP（$H \succ 0$）、半正定 QP（$H \succeq 0$）和纯 LP（Python 传 `H=None`，C 接口传 `NULL`）。解不唯一时，默认取欧氏范数最小的解。
- **线性 MPC 快捷建模**：不用自己手推展开矩阵，直接用 `empqp.LinearMpc.from_state_space(...)` 和 `empqp.dare(A, B, Q, R)` 即可，支持参考跟踪、控制增量限幅与多面体约束。
- **容易踩的几个坑**：
  - 二次项前自带 $\frac{1}{2}$；如果你的推导公式里没有 $\frac{1}{2}$，传入前把 $H$ 乘以 `2.0`。
  - 不等式右侧是 $+S\theta$，注意正负号。
  - 参数上下界 `lb_th` / `ub_th` 尽量写紧；变量和约束尽量缩放到同一数量级（约 $O(1)$）。
  - Python 和 C 接口的矩阵全部按正常行优先传入；只有直接用 Rust 底层结构体 `MpqpRaw` 时，`ath` 需要按 `(p, k_th)` 转置存放。

## 2. 部署到各平台 { #deployment }

| 使用场景 | 怎么调用 | 说明 |
|---|---|---|
| **CPU 查表** | `sol.eval(theta)` | 支持单点和批量查询；如果想给可行域外的点自动兜底，用 `sol.evaluator(problem=prob, fallback=FallbackPolicy.ONLINE)` |
| **单片机 C99** | `sol.generate_c99(prefix="ctrl", index="tondel", scalar="f32", u_indices=[0], out_dir="./gen_c")` | 生成独立的 `.h`/`.c` 文件：不申请堆内存、不依赖数学库、不占静态 RAM（所有查找表都在只读 Flash 里），可直接放进控制中断 |
| **GPU 与 PyTorch** | `with empqp.QpLayer(sol, device="auto") as layer: z = layer(theta)` | 当成普通 `torch.nn.Module` 使用，有 NVIDIA 显卡自动走 CUDA，反向传播用精确解析梯度；纯批量推理可用 `CudaParetoTable` 提速 |
| **超大规模或高维** | `empqp-cli solve --sink count` / `prob.online_solver()` | 只统计区域数而不把整张表留在内存里时用 `--sink count`；参数维度超过 15 或区域数多到装不下内存时，直接用 `prob.online_solver()` 在线求解，或用 `empqp-cli eval-cert-tree` 生成紧凑的在线热启动树 |

常用命令行示例：

```bash
# 离线求解并做独立验证
empqp-cli solve problem.mpqpbin --threads 4 --verify --out solution.empqpsol

# 导出单片机 C99 代码并用严格编译选项检查
empqp-cli codegen-c solution.empqpsol --out-dir ./gen_c --prefix mpc_ctrl --index tondel --scalar f32 --verify-cc

# 测试 CPU 查表速度并校验 KKT 精度
empqp-cli eval-exact solution.empqpsol --prob problem.mpqpbin --queries 100000 --verify-kkt
```

## 3. 常见状态码与排查

| 状态码（`SolveStatus`） | 是什么意思、怎么查 |
|---|---|
| `SOLVED` (`0`) | 求解完成。开发阶段建议打开 `verify=True` 做一遍独立检查。 |
| `INFEASIBLE` (`1`) | 参数范围内找不到可行解。先拿一个具体参数用 `prob.online_solver().solve(th0)` 验一下约束正负号。 |
| `EMPTY_DOMAIN` (`2`) | 参数范围本身是空的。检查 `lb_th <= ub_th` 以及 $G_\theta \theta \le h_\theta$ 是否互相矛盾。 |
| `NON_CONVEX` (`3`) | 目标函数不是凸的（$H$ 在等式约束的子空间上出现了负特征值）。 |
| `UNBOUNDED` (`4`) | 目标函数没有下界。纯 LP 或半正定 QP 经常是因为漏写了决策变量的上下界。 |
| `INVALID_INPUT` (`5`) | 输入矩阵含 `NaN`/`Inf`、维度对不上，或者把截止半径设到了 `1e-7` 以下。 |
| `TIME_LIMIT` / `REGION_LIMIT` / `MEMORY_LIMIT` (`6`–`8`) | 达到了你设定的时间、区域数或内存上限。可以放宽预算、先用 `--sink count` 摸底规模，或者直接改用在线求解。 |
| `NUMERICAL_ERROR` (`9`) | 问题数值病态超出双精度处理范围。先把变量、参数和约束缩放到接近 $O(1)$ 量级再试。 |

打开 `verify=True` 后，返回 `VerifyStatus.PASS (0)` 表示独立检查确认无漏区、无重叠，且 KKT 残差不超过 $10^{-9}$。完整状态码与接口参数见 [英文 Python API 文档](../reference/python-api.md#status-codes-and-troubleshooting)。
