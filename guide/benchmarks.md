# Benchmarks (`empqp-bench v1.0`)

- **Suite:** [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) — **206 problems**: 192 Core (15 also in Online) + 14 Frontier.
- **Cutoff:** `r_cut = 1e-7` for Core & Online; `r_cut = 1e-6` for Frontier (`#1` keeps its 64T `1e-7` baseline).
- **System:** EPYC 7742 (64C, 251 GiB), RTX 4090 (24 GiB, CUDA 12.5), Ubuntu 22.04 · `empQP v1.0.0` (Rust 1.100.1), `ParametricDAQP 0.7.0` (Julia 1.13.4), `PPOPT 1.6.12` (Python 3.11, GLPK + `quadprog`). Single-thread runs pinned to disjoint L3 cores.

![empqp-bench v1.0 overview: Core offline solve rate and Online CPU/GPU evaluation speed](assets/figures/benchmark_overview.svg)

## 1. Core Track (`192` Problems, `r_cut = 1e-7`, 30 s Limit)

| Solver & Configuration | Solved (`192`) | Rate | SGM (shift `1 s`) | Empty / Deadlocks | Strict `1T` Speedup (Shared) |
|---|---:|---:|---:|---:|---|
| **`empQP` (`16T, 30 s, --sink count`)** | **173 / 192** | **90.1%** | **0.81 s** | `0 / 0` | — *(count-only, 16T)* |
| **`empQP` (`1T, 30 s, --sink full`)** | **158 / 192** | **82.3%** | **1.79 s** | `0 / 0` | baseline (`1.0×`) |
| `ParametricDAQP 0.7.0` (`1T, 30 s`) | 88 / 192 | 45.8% | 8.60 s | `5 / 5` | **`12.4×`** (`88` shared; **`14.7×`** on $n_{\text{CR}} \ge 100$) |
| `PPOPT 1.6.12` (`1T, 30 s`) | 28 / 192 | 14.6% | 21.00 s | `0 / 0` *(1 err)* | **`256.6×`** (`28` shared; **`483.3×`** on $n_{\text{CR}} \ge 100$) |

*(SGM = shifted geometric mean, shift `1 s`; `n_cr` = critical region count.)*

- **Strictly convex mpQP (`152`):** `empQP` solves `119` (`1T`) / `133` (`16T`) vs. `81` (`ParametricDAQP`) and `26` (`PPOPT`).
- **PSD-QP + pure mpLP (`40`):** `empQP` solves `39/40` (`1T`) and **`40/40`** (`16T`), all verified (`0` gaps, max KKT `5.16e-10`) vs. `7/40` (`ParametricDAQP`) and `2/40` (`PPOPT`).
- **5-minute budget (`--timeout 300 --sink count`):** **`168/192` (`87.5%`, SGM `2.82 s`)** on `1T` and **`182/192` (`94.8%`)** on `16T`.

## 2. Online Track (`15` Problems, `online_manifest.json`)

All 15 instances pass independent 5-stage verification (`max_kkt <= 5.33e-10`).

### Embedded C99 (`mcu_flash`, `f32`, `u_indices=[0]`, `0 B` Static RAM)

Sizes report `.rodata` constant tables (`.text` depends on compiler/flags). Checked over 2,000 interior queries (`0` misses).

| Problem ID | `(p, n_cr)` | `tondel` `.rodata` / Stack / FLOPs | `bvh` `.rodata` / Stack / FLOPs | Max Error (`f32` / `f64`) |
|---|---:|---|---|---|
| `mpc_double_integrator_N05` | `(2, 27)` | **1.67 KB** / 400 B / **169** | 1.90 KB / 656 B / 551 | `3.29e-7` / `2.78e-16` |
| `mpc_bemporad_ex2_poly_N12` | `(2, 33)` | **2.13 KB** / 400 B / **145** | 2.19 KB / 656 B / 689 | `5.82e-6` / `4.00e-15` |
| `mpc_cessna_N08` | `(4, 77)` | **11.47 KB** / 400 B / **1,071** | 11.66 KB / 656 B / 6,109 | `6.18e-8` / `6.25e-17` |
| `mpc_buck_converter_N05` | `(3, 107)` | **13.98 KB** / 400 B / **718** | 11.97 KB / 656 B / 4,704 | `4.51e-7` / `6.66e-16` |
| `mpc_linearmpc_spring2` | `(4, 459)` | 165.18 KB / 400 B / **2,296** | **65.08 KB** / 656 B / 32,271 | `4.03e-6` / `6.25e-16` |

### CPU Single-Thread Lookup (`cpu_submicrosecond`, `1T`, 100k Queries, `--verify-kkt` @ `1e-9`)

| Problem ID | `(p, n, n_cr)` | Median Latency | Throughput (`1T`) | Index RAM | KKT Violations / `max_kkt` |
|---|---:|---:|---:|---:|---|
| `mpc_pendulum_wall_N08` | `(4, 10, 1,583)` | **160 ns** | **6.99 M QPs/s** *(7.09 max-speed)* | 1.44 MiB | `0` / `2.11e-13` |
| `mpc_linearmpc_crazyflie` | `(12, 8, 1,725)` | **240 ns** | **4.43 M QPs/s** | 4.46 MiB | `0` / `3.97e-15` |
| `portfolio_sector_n12_p04` | `(4, 12, 12,088)` | **190 ns** | **4.97 M QPs/s** | 8.30 MiB | `0` / `9.41e-14` |
| `dense_p05_n08_m40` | `(5, 8, 29,716)` | **220 ns** | **3.42 M QPs/s** | 13.19 MiB | `0` / `3.89e-13` |
| `mpc_lti_nx6_nu2_N04` | `(6, 8, 46,573)` | **1,720 ns** | **0.46 M QPs/s** *(0.55 max-speed)* | 17.62 MiB | `0` / `8.66e-12` |

### GPU Batch Throughput (`gpu_throughput`, RTX 4090, Batch `262,144`)

Checked with `--verify-cpu 2000 --verify-kkt` (`0` violations at tolerances `1e-4` legacy `f32`, `1e-5` `pareto-slim f32` I/O, `1e-7` `f64`).

| Problem ID | `(p, n, n_cr)` | Index Mode | Precision | Throughput | VRAM | Max CPU Diff |
|---|---:|---|---|---:|---:|---:|
| `mpc_microgrid_bess_N08` | `(3, 16, 157)` | `legacy` (flat) / `pareto-slim` | `f32` / `f64` | **964.7 M/s** / **549.4 M/s** | 0.06 / 0.21 MiB | `1.64e-7` / `0.0` |
| `dcopf_microgrid_n30_p08` | `(8, 30, 1,434)` | `legacy` (flat) / `pareto-slim` | `f32` / `f64` | **138.5 M/s** / **88.7 M/s** | 2.46 / 4.52 MiB | `1.16e-6` / `0.0` |
| `mpc_powernet_2area_N05` | `(8, 10, 4,699)` | `pareto-slim` / `legacy` (flat) | `f64` / `f64` | **10.7 M/s** / **37.6 M/s** | 7.69 / 9.66 MiB | `1.47e-8` / `1.72e-15` |
| `dcopf_grid60_n36_p10` | `(10, 36, 12,546)` | `legacy` (flat, $n > 32$) | `f32` / `f64` | **7.48 M/s** / **1.98 M/s** | 30.8 / 61.5 MiB | `6.11e-7` / `9.33e-15` |
| `hd_dcopf_p12_bus30_poly` | `(12, 20, 18,597)` | `pareto-slim` | `f32` I/O / `f64` | **29.8 M/s** / **29.4 M/s** | 31.38 MiB | `1.19e-7` / `1.50e-14` |

## 3. Frontier Track (`14` Problems, `32T × 30 min`, `r_cut = 1e-6`)

Count-only streaming (`--sink count --radius 1e-6 --threads 32 --timeout 1800 --max-mem 64G`, no full-table verification): **4 exact**, **10 lower bounds**, **0 open**, **0 numerical errors**.

| Problem ID | `(p, n, m, eq, k_th)` | Sym | Status | Regions / Lower Bound | Run Notes |
|---|---:|:---:|:---:|---:|---|
| `frontier_dense_poly_p08_n22_m140`\* | `(8, 22, 140, 0, 6)` | No | `exact` | **3,095,771,057** | 64T, `19,421 s`, `r_cut = 1e-7` |
| `frontier_powernet_4area_N20_sym` | `(16, 80, 200, 0, 0)` | Yes | `exact` | **42,968,497** | 32T, `353.0 s` (`max_kkt = 7.67e-10`) |
| `frontier_spring_chain_p08_N12_sym` | `(8, 24, 144, 0, 0)` | Yes | `exact` | **15,627,041** | 32T, `21.9 s` (`max_kkt = 9.59e-10`) |
| `frontier_microgrid_p10_N20_asym` | `(10, 64, 184, 0, 0)` | No | `exact` | **8,535,341** | 32T, `928.1 s` (`max_kkt = 5.00e-10`) |
| `frontier_spring_chain_p10_N15_sym` | `(10, 45, 190, 0, 0)` | Yes | `lower_bound` | **≥ 507,822,229** | 32T, `1,809 s` |
| `frontier_alloc_array28_n28_p08` | `(8, 28, 124, 0, 0)` | No | `lower_bound` | **≥ 271,091,808** | 32T, `1,809 s` |
| `frontier_manycon_m2000_n25_p10_asym` | `(10, 25, 2000, 0, 0)` | No | `lower_bound` | **≥ 164,659,252** | 32T, `1,808 s` |
| `frontier_powernet_4area_N30_asym` | `(16, 124, 564, 0, 0)` | No | `lower_bound` | **≥ 91,451,319** | 32T, `1,808 s` |
| `frontier_quadrotor_p12_N25_asym` | `(12, 103, 228, 0, 0)` | No | `lower_bound` | **≥ 84,125,491** | 32T, `1,806 s` |
| `frontier_dense_poly_p20_n20_m100` | `(20, 20, 100, 0, 6)` | No | `lower_bound` | **≥ 70,586,732** | 32T, `1,808 s` |
| `frontier_spring_chain_p12_N20_sym`† | `(12, 80, 280, 0, 0)` | Yes | `lower_bound` | **≥ 26,372,233** | 32T, `60 s` run (hit 64 GB cap at 30 min) |
| `frontier_multiobj_chem_n38_m420_p08`† | `(8, 38, 420, 4, 0)` | No | `lower_bound` | **≥ 3,485,557** | 32T, `60 s` run (hit 64 GB cap at 30 min) |
| `frontier_dense_eq_p15_n25_m150`† | `(15, 25, 150, 3, 0)` | No | `lower_bound` | **≥ 2,087,803** | 32T, `60 s` run (hit 64 GB cap at 30 min) |
| `frontier_portfolio_factor_n40_p10`† | `(10, 40, 140, 1, 0)` | No | `lower_bound` | **≥ 2,050,582** | 32T, `60 s` run (hit 64 GB cap at 30 min) |

*\*Solved earlier on `64T` (`19,421 s`, `r_cut = 1e-7`). †Hit the `64 GB` memory-split limit during the 30-minute run; lower bounds are from `60 s` runs on `32T` (`r_cut = 1e-6`).*

## 4. Reproduce These Results

```bash
git clone https://github.com/lixc21/empqp-bench.git && cd empqp-bench
sha256sum -c SHA256SUMS.txt

# 1. Core track (empQP 1T pinned via --cpu-list + 16T count-only)
python runners/run_empqp.py --cli /path/to/empqp-cli --track core --threads 1 --cpu-list 0 --timeout 30 --sink full --verify --out core_1t.jsonl
python runners/run_empqp.py --cli /path/to/empqp-cli --track core --threads 16 --timeout 30 --sink count --out core_16t.jsonl
python eval/metrics.py core_16t.jsonl core_1t.jsonl --labels empQP-16T,empQP-1T --timeout 30 --manifest manifest.json --profile

# 2. Competitor baselines (Julia ParametricDAQP / Python PPOPT)
python runners/run_competitors.py --help

# 3. Online track (MCU / CPU / GPU; pass --mode mcu or --mode cpu without GPU)
python runners/run_online_bench.py --cli /path/to/empqp-cli --out online_results.jsonl

# 4. Frontier track (streaming count, r_cut=1e-6, 32T x 1,800 s, 64 GiB cap)
python runners/run_empqp.py --cli /path/to/empqp-cli --track frontier --radius 1e-6 --threads 32 --timeout 1800 --max-mem 64G --sink count --out frontier_32t_1e6.jsonl
```
