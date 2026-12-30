# Benchmarks

We tested empQP on [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench), a public suite of 206 parametric optimization problems ranging from textbook controllers to billion-region industrial models.

Three results stand out:

- **Offline solving is an order of magnitude faster.** On a single core, empQP runs **11× faster** than ParametricDAQP and **249× faster** than PPOPT, solving as many problems in **0.21 seconds** as ParametricDAQP solves in **30 seconds**.
- **Generated C99 controllers run 5.8× faster.** On five embedded MPC benchmarks, empQP's C99 code beats ParametricDAQP on every problem (**2× to 12× faster**) while using **zero static RAM**.
- **It handles problems other explicit solvers cannot.** empQP solves semidefinite QPs and pure linear programs cleanly, scales to **3.1 billion** exact regions without running out of memory, and evaluates nearly **1 billion queries/s** on an RTX 4090.

---

## 1. Offline Solving

All three solvers were pinned to a single core with a 30-second limit per problem across the 192 standard benchmark problems.

![Offline solve speed on 192 benchmark problems (1 core)](assets/figures/bench_survival_1t.svg)

| Solver (1 core, 30 s limit) | Solved | Avg. Time\* | Speed vs. empQP | Failures |
|---|---:|---:|---:|---|
| **empQP** | **156 / 192 (81%)** | **1.92 s** | **Baseline** | None |
| ParametricDAQP 0.7.0 | 88 / 192 (46%) | 8.24 s | 11.3× slower | 5 empty, 5 hung |
| PPOPT 1.6.12 | 28 / 192 (15%) | 20.59 s | 249× slower | None |

*\*Average time is the shifted geometric mean (shift = 1 s) across all 192 problems, with timeouts counted as 30 s. Relative speed compares solve times on problems both solvers finished (empQP solved every problem that either baseline solved). Using 16 cores, empQP solves **173 / 192 (90%)** in 30 seconds and **182 / 192 (95%)** in 5 minutes.*

Existing explicit solvers mainly target small, strictly convex QPs. The gap widens sharply on semidefinite QPs, pure linear programs, and larger problems:

![Solve rate by problem type in 30 seconds](assets/figures/bench_by_type.svg)

All 40 semidefinite QP and linear program solutions pass independent verification with no missing regions and optimality residual below `5.2e-10`.

---

## 2. Generated C99 Controllers

Both empQP and ParametricDAQP can export standalone C code for microcontrollers. We exported single-precision controllers for the first control input on five embedded MPC problems and compiled both with the same `gcc -O3` flags.

![Generated C99 controller speed vs ParametricDAQP](assets/figures/bench_c99_speed.svg)

| Problem | Regions | empQP | ParametricDAQP | Speedup | empQP Flash / Static RAM |
|---|---:|---:|---:|---:|---:|
| Double Integrator | 27 | **3.7 ns** | 43.6 ns | **11.7×** | 2.6 KB / 0 B |
| Bemporad Ex. 2 | 33 | **7.5 ns** | 27.4 ns | **3.7×** | 5.4 KB / 0 B |
| Cessna Aircraft | 77 | **11.4 ns** | 84.9 ns | **7.4×** | 5.9 KB / 0 B |
| Buck Converter | 107 | **9.2 ns** | 92.2 ns | **10.0×** | 7.2 KB / 0 B |
| 2-Mass Spring | 459 | **129 ns** | 264 ns | **2.0×** | 28.3 KB / 0 B |

Outputs agree within `3.8e-6` across all verified test points. empQP keeps every lookup table in read-only Flash (`0 B` static RAM), whereas ParametricDAQP places its generated arrays in writable RAM—reaching **100.5 KB** on the 459-region spring problem (3.6× larger than empQP).

??? note "Strict boundary-checking C99 modes (`tondel` and `bvh`)"
    If your firmware needs explicit out-of-domain or infeasible-hole detection rather than extrapolation, use `index="tondel"` or `index="bvh"` with `boundary="strict"`:

    | Problem | Regions | `tondel` Flash / Stack / FLOPs | `bvh` Flash / Stack / FLOPs |
    |---|---:|---|---|
    | Double Integrator | 27 | **1.7 KB** / 528 B / **169** | 1.9 KB / 656 B / 551 |
    | Bemporad Ex. 2 | 33 | **2.1 KB** / 528 B / **145** | 2.2 KB / 656 B / 689 |
    | Cessna Aircraft | 77 | **11.5 KB** / 528 B / **1,071** | 11.7 KB / 656 B / 6,109 |
    | Buck Converter | 107 | **14.0 KB** / 528 B / **718** | 12.0 KB / 656 B / 4,704 |
    | 2-Mass Spring | 459 | 165.2 KB / 528 B / **2,296** | **65.1 KB** / 656 B / 32,271 |

---

## 3. CPU and GPU Online Speed

For larger tables that live in desktop or server memory, empQP evaluates exact solutions in hundreds of nanoseconds on a single CPU core and scales to hundreds of millions of queries per second on an NVIDIA GPU.

![Online lookup speed on CPU and RTX 4090 GPU](assets/figures/bench_online_speed.svg)

| Problem | Dim | Regions | Platform | Speed | Memory |
|---|---:|---:|---|---:|---:|
| Pendulum MPC | 4D | 1,583 | CPU (1 core) | **160 ns** (7.0M / s) | 1.4 MiB |
| Crazyflie Quadrotor | 12D | 1,725 | CPU (1 core) | **240 ns** (4.4M / s) | 4.5 MiB |
| Sector Portfolio | 4D | 12,088 | CPU (1 core) | **190 ns** (5.0M / s) | 8.3 MiB |
| Dense 5D QP | 5D | 29,716 | CPU (1 core) | **220 ns** (3.4M / s) | 13.2 MiB |
| Microgrid MPC | 3D | 157 | RTX 4090 GPU | **965M / s** (float32) | 0.2 MiB |
| Power Grid | 8D | 1,434 | RTX 4090 GPU | **138M / s** (float32) | 4.5 MiB |
| 12D Power Flow | 12D | 18,597 | RTX 4090 GPU | **29.4M / s** (float64) | 31.4 MiB |

All online benchmarks were checked against exact optimality with zero violations.

---

## 4. Scaling to Billions of Regions

Explicit partitions in high dimensions can contain tens of millions or billions of regions—far too large to hold in RAM. empQP's streaming mode explores the space in bounded memory (for counting regions or computing global Lipschitz bounds) without storing the table.

On the 14 extreme-scale Frontier problems (32 cores, 30-minute limit, 64 GiB memory cap), empQP completed all 14 runs with **zero numerical errors**, finding exact region counts on 4 problems and verified lower bounds on the other 10:

| Problem | Dim | Status | Regions | Time |
|---|---:|---|---:|---:|
| Dense 8D Polytope\* | 8D | Exact | **3,095,771,057** | 5.4 hours |
| 4-Area Power Network | 16D | Exact | **42,968,497** | 5.9 min |
| 8D Spring Chain | 8D | Exact | **15,627,041** | 22 s |
| 10D Microgrid MPC | 10D | Exact | **8,535,341** | 15.5 min |
| 10 remaining Frontier problems | 8D–20D | Lower bound | **2.1M – 508M+** | 1–30 min |

*\*Solved with 64 cores. Full per-problem breakdown is available in [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench).*

---

## 5. Reproduce

Single-core offline and C99 runs were measured on an Intel Xeon Platinum 8368Q (Ubuntu 22.04, `gcc 11.4`, Julia `1.13.4`, Python `3.11`). Multi-core, CPU, and GPU runs were measured on an AMD EPYC 7742 with an NVIDIA RTX 4090.

```bash
git clone https://github.com/lixc21/empqp-bench.git && cd empqp-bench
sha256sum -c SHA256SUMS.txt

python runners/run_empqp.py --cli /path/to/empqp-cli --track core --threads 1 --cpu-list 0 --timeout 30 --sink full --out core_1t.jsonl
python runners/run_competitors.py --solver pdaqp --timeout 30 --cpu-list 0 --out pdaqp_1t.jsonl
python runners/run_competitors.py --solver ppopt --timeout 30 --cpu-list 0 --out ppopt_1t.jsonl
python eval/metrics.py core_1t.jsonl pdaqp_1t.jsonl ppopt_1t.jsonl --labels empQP,ParametricDAQP,PPOPT --timeout 30 --manifest manifest.json
```
