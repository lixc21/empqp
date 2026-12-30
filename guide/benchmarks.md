# Benchmarks (`empqp-bench v1.0`)

!!! abstract "Headline Takeaways"
    - **11.3×–249× faster offline (`1T`):** Across all **192 Core problems** (30 s limit, strict single-core), `empQP` matches `ParametricDAQP`'s 30 s solve count (`88`) in **0.21 s** and `PPOPT`'s (`28`) in **4.5 ms**—winning **97.4%** (`152 / 156`) of all solvable instances with **0** empty solutions, **0** deadlocks, and **0** missed baseline problems.
    - **Solves what baselines cannot:** On **PSD-QP + pure mpLP** (`40` problems), `empQP` solves **37/40 (`1T`)** and **40/40 (`100%`, `16T`)**—all independently KKT-verified (`max_kkt <= 5.16e-10`)—where `ParametricDAQP` solves `7/40` (`0/20` mpLP) and `PPOPT` solves `2/40` (`0/20` mpLP).
    - **5.8× faster embedded C99 (`-O3`, `f32`):** `empQP FastBst` runs in **3.7–11.4 ns** on 27–107 regions (**2.0×–11.7× faster** than `ParametricDAQP`), uses **0 B static RAM** (vs. up to **100.3 KB** writable `.data` RAM in `ParametricDAQP`), and cuts 459-region footprint by **3.6×**.
    - **Scales to billions & ~1B QPs/s:** Streaming mode certifies up to **3.10 billion (`3.096 × 10⁹`)** exact regions on one machine (`0` numerical errors), CPU lookup runs at **160–240 ns**, and RTX 4090 batch kernels reach **965M QPs/s**.

- **Suite:** [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) — **206 problems**: 192 Core (15 also in Online) + 14 Frontier (`r_cut = 1e-7` for Core & Online; `r_cut = 1e-6` for Frontier except `#1`).
- **Systems:**
  - **Strict `1T` Core & Embedded C99 head-to-head:** Intel Xeon Platinum 8368Q (Ubuntu 22.04, pinned physical single cores, `OMP/OPENBLAS/MKL/JULIA_NUM_THREADS=1`) · `empQP v1.0.2`, `ParametricDAQP 0.7.0` (Julia 1.13.4, persistent JIT-warmed workers, 45 s deadlock watchdog), `PPOPT 1.6.12` (Python 3.11, GLPK + `quadprog`, `combinatorial`), `gcc 11.4 -std=c99 -O3`.
  - **Multi-core (`16T` / `32T` Frontier) & CPU/GPU Online:** AMD EPYC 7742 (64C, 251 GiB RAM) + NVIDIA RTX 4090 (24 GiB, CUDA 12.5), Ubuntu 22.04.

![empQP vs ParametricDAQP and PPOPT: 192-problem 1T offline survival curve and embedded C99 -O3 latency](assets/figures/benchmark_overview.svg)

---

## 1. Core Track (`192` Problems, `r_cut = 1e-7`, 30 s Limit)

### 1.1 Strict Single-Thread Head-to-Head (Xeon Platinum 8368Q)

| Solver (`1T`, 30 s) | Solved | Rate | SGM (`1 s`) | Empty / Deadlocks | empQP (`1T`) Speedup *(shared set)* |
|---|---:|---:|---:|:---:|---|
| **`empQP v1.0.2`** *(full table)* | **156 / 192** | **81.2%** | **1.92 s** | `0 / 0` | baseline (`1.0×`) |
| `ParametricDAQP 0.7.0` | 88 / 192 | 45.8% | 8.24 s | `5 / 5` | **empQP is 11.3× faster** *(13.0× on `n_cr ≥ 100`, 88 shared)* |
| `PPOPT 1.6.12` | 28 / 192 | 14.6% | 20.59 s | `0 / 0` | **empQP is 249× faster** *(420× on `n_cr ≥ 100`, 28 shared)* |

*How the two time columns relate:* **SGM (`1 s`)** is the MIPLIB shifted geometric mean across **all 192 problems** with unsolved runs capped at `30 s` (`exp(mean(log(t + 1))) - 1`). **Speedup** is the uncapped geometric-mean wall-time ratio `t_other / t_empQP` over the exact **jointly solved set** (`88` and `28` problems—`empQP` missed `0` problems solved by either baseline; P90 speedups reach **123×** vs. `ParametricDAQP` and **3,939×** vs. `PPOPT`).

- **Cross-CPU check (EPYC 7742, `1T`, 30 s):** `empQP` solved **`158 / 192` (`82.3%`, SGM `1.79 s`)** vs. `88 / 192` (`12.4×` faster, `14.7×` on `n_cr ≥ 100`) and `28 / 192` (`257×` faster, `483×` on `n_cr ≥ 100`).
- **Multi-core & 5-minute budget (EPYC 7742, `--sink count`):** `empQP (16T)` solves **`173 / 192` (`90.1%`, SGM `0.81 s`)** in 30 s, and **`182 / 192` (`94.8%`)** in 5 min (`168 / 192 = 87.5%` on `1T` in 5 min).

![Dolan-More performance profile, coverage by problem class and scale, and CPU/GPU online throughput](assets/figures/benchmark_deep_dive.svg)

### 1.2 Coverage by Mathematical Class & Category (`30 s` Limit)

| Subset | Total | `empQP (16T)` *(EPYC)* | `empQP (1T)` *(Xeon)* | `ParametricDAQP (1T)` | `PPOPT (1T)` |
|---|---:|---:|---:|---:|---:|
| **Strictly convex `mpQP`** ($H \succ 0$) | 152 | **133 (87.5%)** | **119 (78.3%)** | 81 (53.3%) | 26 (17.1%) |
| **Semidefinite `PSD-QP`** ($0 < \mathrm{rank}(H) < n$) | 20 | **20 (100.0%)** | **20 (100.0%)** | 7 (35.0%) | 2 (10.0%) |
| **Pure `mpLP`** ($H = 0$) | 20 | **20 (100.0%)** | **17 (85.0%)** | 0 (0.0%) | 0 (0.0%) |
| *Category: `classical_mpc`* | 46 | **46 (100.0%)** | **42 (91.3%)** | 24 (52.2%) | 8 (17.4%) |
| *Category: `engineering_qp`* | 29 | **20 (69.0%)** | **18 (62.1%)** | 11 (37.9%) | 4 (13.8%) |
| *Category: `general_dense`* | 38 | **31 (81.6%)** | **30 (79.0%)** | 26 (68.4%) | 5 (13.2%) |
| *Category: `psd_and_mplp`* | 40 | **40 (100.0%)** | **37 (92.5%)** | 7 (17.5%) | 2 (5.0%) |
| *Category: `large_scale`* | 23 | **20 (87.0%)** | **13 (56.5%)** | 4 (17.4%) | 0 (0.0%) |
| *Category: `numerical_stress`* | 16 | **16 (100.0%)** | **16 (100.0%)** | 16 (100.0%) | 9 (56.2%) |

All `40 / 40` `psd_and_mplp` solutions pass independent 5-stage verification (`0` gaps, `0` overlaps, worst original-coordinate KKT residual **`5.16e-10`**).

---

## 2. Online Track (`15` Problems, `online_manifest.json`)

All 15 instances pass independent 5-stage verification (`max_kkt <= 5.33e-10`).

### 2.1 Embedded C99 Head-to-Head: `empQP FastBst` vs. `ParametricDAQP` (`-O3`, `f32`, `u0*`)

Compiled into separate translation units with identical portable `gcc -std=c99 -O3` (no `-march=native`, no `-ffast-math`), timed over 11 interleaved trials × 1.02M verified interior evaluations (`4,096` feasible interior points per problem). Both solvers export single-output `u_0*` (`--u-indices 0` / `out_inds=[1]`) in `float32`.

| Problem ID | `(p, n_cr)` | `empQP FastBst` | `ParametricDAQP` | Speedup | `empQP` Flash / Static RAM | `PDAQP` Total *(Static RAM)*\* | Worst FLOPs | Max `|Δu0*|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mpc_double_integrator_N05` | `(2, 27)` | **3.74 ns** | 43.55 ns | **11.7×** | 2.61 KB / **0 B** | 0.86 KB *(0.68 KB)* | **21** | `1.19e-7` |
| `mpc_bemporad_ex2_poly_N12` | `(2, 33)` | **7.46 ns** | 27.36 ns | **3.7×** | 5.36 KB / **0 B** | 0.80 KB *(0.63 KB)* | **34** | `1.43e-6` |
| `mpc_cessna_N08` | `(4, 77)` | **11.41 ns** | 84.91 ns | **7.4×** | 5.89 KB / **0 B** | 3.32 KB *(3.06 KB)* | **69** | `2.98e-8` |
| `mpc_buck_converter_N05` | `(3, 107)` | **9.23 ns** | 92.21 ns | **10.0×** | 7.16 KB / **0 B** | 2.43 KB *(2.22 KB)* | **53** | `3.58e-7` |
| `mpc_linearmpc_spring2` | `(4, 459)` | **129.18 ns** | 263.69 ns | **2.0×** | **28.31 KB** / **0 B** | 100.51 KB *(100.25 KB)* | **167** | `3.81e-6` |

*\*`empQP` emits all lookup tables as `static const` in `.rodata` (**0 B** `.data + .bss` static RAM). `ParametricDAQP 0.7.0` omits `const` on generated arrays, placing its tables in writable `.data` static RAM (and on `mpc_linearmpc_spring2`, its tree expands to 12,923 nodes / depth 101 while missing 6 thin regions: 453 vs. 459). Geometric-mean C99 speedup across all 5 problems: **5.80×**.*

??? note "Strict-boundary C99 backends (`tondel` and `bvh`, `.rodata` / Stack / FLOPs, 2,000 verified queries, `0` misses)"
    | Problem ID | `(p, n_cr)` | `tondel` `.rodata` / Stack / FLOPs | `bvh` `.rodata` / Stack / FLOPs | Max Error (`f32` / `f64`) |
    |---|---:|---|---|---|
    | `mpc_double_integrator_N05` | `(2, 27)` | **1.67 KB** / 528 B / **169** | 1.90 KB / 656 B / 551 | `3.29e-7` / `2.78e-16` |
    | `mpc_bemporad_ex2_poly_N12` | `(2, 33)` | **2.13 KB** / 528 B / **145** | 2.19 KB / 656 B / 689 | `5.82e-6` / `4.00e-15` |
    | `mpc_cessna_N08` | `(4, 77)` | **11.47 KB** / 528 B / **1,071** | 11.66 KB / 656 B / 6,109 | `6.18e-8` / `6.25e-17` |
    | `mpc_buck_converter_N05` | `(3, 107)` | **13.98 KB** / 528 B / **718** | 11.97 KB / 656 B / 4,704 | `4.51e-7` / `6.66e-16` |
    | `mpc_linearmpc_spring2` | `(4, 459)` | 165.18 KB / 528 B / **2,296** | **65.08 KB** / 656 B / 32,271 | `4.03e-6` / `6.25e-16` |

### 2.2 CPU Single-Thread Lookup (`cpu_submicrosecond`, EPYC 7742, `1T`, 100k Queries)

Verified with `--verify-kkt` @ `1e-9` (`0` violations across all 5 problems):

| Problem ID | `(p, n, n_cr)` | Median Latency | Throughput (`1T`) | Index RAM | `max_kkt` |
|---|---:|---:|---:|---:|---:|
| `mpc_pendulum_wall_N08` | `(4, 10, 1,583)` | **160 ns** | **6.99 M QPs/s** *(7.09 max-speed)* | 1.44 MiB | `2.11e-13` |
| `mpc_linearmpc_crazyflie` | `(12, 8, 1,725)` | **240 ns** | **4.43 M QPs/s** | 4.46 MiB | `3.97e-15` |
| `portfolio_sector_n12_p04` | `(4, 12, 12,088)` | **190 ns** | **4.97 M QPs/s** | 8.30 MiB | `9.41e-14` |
| `dense_p05_n08_m40` | `(5, 8, 29,716)` | **220 ns** | **3.42 M QPs/s** | 13.19 MiB | `3.89e-13` |
| `mpc_lti_nx6_nu2_N04` | `(6, 8, 46,573)` | **1,720 ns** | **0.46 M QPs/s** *(0.55 max-speed)* | 17.62 MiB | `8.66e-12` |

### 2.3 GPU Batch Throughput (`gpu_throughput`, RTX 4090, Batch `262,144`)

Verified with `--verify-cpu 2000 --verify-kkt` (`0` violations):

| Problem ID | `(p, n, n_cr)` | Mode (`f32` / `f64`) | Throughput (`f32` / `f64`) | VRAM | Max CPU Diff |
|---|---:|---|---:|---:|---:|
| `mpc_microgrid_bess_N08` | `(3, 16, 157)` | `legacy` / `pareto-slim` | **964.7 M/s** / **549.4 M/s** | 0.06 / 0.21 MiB | `1.64e-7` / `0.0` |
| `dcopf_microgrid_n30_p08` | `(8, 30, 1,434)` | `legacy` / `pareto-slim` | **138.5 M/s** / **88.7 M/s** | 2.46 / 4.52 MiB | `1.16e-6` / `0.0` |
| `mpc_powernet_2area_N05` | `(8, 10, 4,699)` | `pareto-slim` / `legacy` (`f64`) | **10.7 M/s** / **37.6 M/s** | 7.69 / 9.66 MiB | `1.47e-8` / `1.72e-15` |
| `dcopf_grid60_n36_p10` | `(10, 36, 12,546)` | `legacy` (`n > 32`) | **7.48 M/s** / **1.98 M/s** | 30.8 / 61.5 MiB | `6.11e-7` / `9.33e-15` |
| `hd_dcopf_p12_bus30_poly` | `(12, 20, 18,597)` | `pareto-slim` | **29.8 M/s** / **29.4 M/s** | 31.38 MiB | `1.19e-7` / `1.50e-14` |

---

## 3. Frontier Track (`14` Problems, `32T × 30 min`, `r_cut = 1e-6`)

Count-only streaming on EPYC 7742 (`--sink count --radius 1e-6 --threads 32 --timeout 1800 --max-mem 64G`): **4 exact** (up to **3.10 billion** regions), **10 lower bounds**, **0 open**, **0 numerical errors**.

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

---

## 4. Reproduce These Results

```bash
git clone https://github.com/lixc21/empqp-bench.git && cd empqp-bench
sha256sum -c SHA256SUMS.txt

# 1. Core track (empQP 1T pinned via --cpu-list + 16T count-only)
python runners/run_empqp.py --cli /path/to/empqp-cli --track core --threads 1 --cpu-list 0 --timeout 30 --sink full --out core_1t.jsonl
python runners/run_empqp.py --cli /path/to/empqp-cli --track core --threads 16 --timeout 30 --sink count --out core_16t.jsonl

# 2. Competitor baselines (Julia ParametricDAQP / Python PPOPT) and Dolan-More profile
python runners/run_competitors.py --solver pdaqp --timeout 30 --cpu-list 0 --out pdaqp_1t.jsonl
python runners/run_competitors.py --solver ppopt --timeout 30 --cpu-list 0 --out ppopt_1t.jsonl
python eval/metrics.py core_1t.jsonl pdaqp_1t.jsonl ppopt_1t.jsonl \
  --labels empQP-1T,ParametricDAQP,PPOPT --timeout 30 --manifest manifest.json --profile

# 3. Online track (MCU / CPU / GPU; pass --mode mcu or --mode cpu without GPU)
python runners/run_online_bench.py --cli /path/to/empqp-cli --out online_results.jsonl

# 4. Frontier track (streaming count, r_cut=1e-6, 32T x 1,800 s, 64 GiB cap)
python runners/run_empqp.py --cli /path/to/empqp-cli --track frontier --radius 1e-6 --threads 32 --timeout 1800 --max-mem 64G --sink count --out frontier_32t_1e6.jsonl
```
