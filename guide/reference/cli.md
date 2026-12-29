# CLI Reference (`empqp-cli`)

`empqp-cli` is a standalone binary for solving `.mpqpbin` problems, running benchmarks, verifying `.empqpsol` files, generating embedded C99 controllers, and evaluating on CPU or NVIDIA GPU. All subcommands emit JSONL on `stdout` and support `-h`/`--help` and `-V`/`--version`.

### Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (solved, verified, or passed all checks) |
| `1` | Non-`Solved` status (`solve`/`bench`), `verify` failure, KKT/parity mismatch, or CUDA unavailable |
| `2` | Invalid arguments, file I/O error, or `--verify` failure inside `solve`/`bench` |

---

## Subcommands

### `solve` — Solve a Single `.mpqpbin` Problem

```bash
empqp-cli solve <file.mpqpbin> [--threads 1] [--timeout 60] [--radius 1e-7] [--verify] [--out sol.empqpsol]
```

| Option | Default | Description |
|---|---|---|
| `--radius <R>` | `1e-7` | Minimum normalized Chebyshev radius ($\ge 10^{-7}$). |
| `--timeout <SECS>` | `60` | Wall-clock time limit in seconds (`0` = unlimited). |
| `--threads <N>` | `1` | Worker threads (`0` = auto up to 64). |
| `--max-mem <SIZE>` | unlimited | Memory cap (`B`/`K`/`KB`/`KiB`/`M`/`MB`/`MiB`/`G`/`GB`/`GiB`, 1024-based, case-insensitive, e.g. `16GB` or `16G`); triggers domain decomposition with `--sink count`. |
| `--max-regions <N>` | unlimited | Stop cleanly after `N` regions (`0` = unlimited). |
| `--sink <KIND>` | `full` | `full` (materialize table), `count` (streaming count without storing the full table), `boundary` (stores region geometry), or `lipschitz`. |
| `--duals`, `--value-fn` | off | Also store active dual laws or quadratic value functions (`--sink full` only). |
| `--no-laws` | off | Store geometry only (`--sink full`, incompatible with `--verify`). |
| `--verify` | off | Run independent verification after solving (`--sink full` only). |
| `--out <PATH>` | none | Save `.empqpsol` when `Solved` (`--sink full` only). |
| `--summary` | off | Print a short human-readable summary to `stderr`. |

<details>
<summary>Advanced solve flags</summary>

- `--decomp-budget <N>` (`0` = auto): force domain decomposition when a leaf reaches `N` visited active sets.

</details>

---

### `bench` — Batch Solve a Directory or File List

```bash
empqp-cli bench (--files f1,f2 | --dir <dir>) [--threads 1] [--timeout 30] [--verify] [--out out.jsonl]
```

Accepts all `solve` options (default `--timeout 30`) and streams JSONL records to `--out`.

---

### `verify` — Independent Verification

```bash
empqp-cli verify <file.mpqpbin> <sol.empqpsol> [--timeout <secs>] [--threads 1]
```

Checks structure, Chebyshev geometry, original-coordinate KKT optimality ($\le 10^{-9}$), pairwise overlaps, and domain coverage.

---

### `codegen-c` — Generate Embedded C99 Controller

```bash
empqp-cli codegen-c <sol.empqpsol> --out-dir <dir> [--prefix empqp_ctrl] [--index bvh|tondel] [--scalar f64|f32] [--u-indices 0,1] [--verify-cc]
```

| Option | Default | Description |
|---|---|---|
| `--out-dir <DIR>` | *(required)* | Output directory for `<prefix>.h` and `<prefix>.c`. |
| `--prefix <NAME>` | `empqp_ctrl` | C symbol namespace prefix. |
| `--index <MODE>` | `bvh` | `bvh` (bounding-box tree; CLI default for general partitions) or `tondel` (decision tree; Python `sol.generate_c99` default for compact small/medium MPCs). |
| `--scalar <TYPE>` | `f64` | `f64` (`double`) or `f32` (`float`). |
| `--u-indices <LIST>` | all `n` | Comma-separated 0-based output indices to emit (e.g. `0` for $u_0^*$). |
| `--verify-cc` | off | Compile-check generated files with strict C99 warning flags. |

<details>
<summary>Advanced decision-tree options</summary>

- `--ohdd-dual <N>` (default `0`): maximum alternate dual-branch leaves for `tondel` (`0` = zero backtracking).
- `--ohdd-dag`: merge isomorphic subtrees into a DAG for smaller Flash footprint.

</details>

---

### `eval-exact` — Benchmark CPU Explicit Lookup

```bash
empqp-cli eval-exact <sol.empqpsol> [--prob prob.mpqpbin] [--mode pareto-slim|max-speed|tondel|ultra-slim] [--queries 10000] [--threads 1] [--verify-kkt]
```

- `--queries-file <path.f64>`: raw little-endian `f64` query vectors (`N * p` doubles).
- `--verify-kkt` (requires `--prob`): verify every query to original-coordinate KKT residual $\le 10^{-9}$.
- `--certify-wcet <N>`: offline spatial branch-and-bound bound on worst-case query work (`N` splits).

<details>
<summary>Advanced CPU lookup options</summary>

- `--amac`: enable batched software prefetching across 12 queries in flight.

</details>

---

### `eval-cert-tree` & `eval-hybrid` — Large-Partition CPU Runtimes

```bash
# Certified shallow active-set tree directly from .mpqpbin (no offline enumeration required)
empqp-cli eval-cert-tree <prob.mpqpbin> [--max-iters 6] [--max-mem-mb 32] [--queries 10000] [--verify-kkt]

# Semi-explicit Top-K regions + online fallback
empqp-cli eval-hybrid <prob.mpqpbin> <sol.empqpsol> [--top-k 4096] [--fallback online|explicit|nearest] [--queries 10000]
```

Additional `eval-cert-tree` caps: `--max-leaves`, `--max-depth`, `--no-oblique`. Additional `eval-hybrid` options: `--ranking cross-exact|cross-0lp|cheb-exact|stored`, `--precision fast53|adaptive|exact`.

---

### `cuda-bench` — NVIDIA GPU Batch Evaluation

*(Requires `empqp-cli` built with `--features cuda`.)*

```bash
empqp-cli cuda-bench <sol.empqpsol> [--prob <prob.mpqpbin>] [--mode legacy|pareto-slim] [--precision f32|mixed|f64] [--batch 65536] [--iters 5] [--io-f32] [--warm-start] [--jacobian] [--verify-cpu 0] [--verify-kkt]
```

- `--mode`: `legacy` (default flat-table `CudaExplicitTable`, supports `--precision f32|mixed|f64` and $n > 32$) or `pareto-slim` (`CudaParetoTable`, $p \le 32, n \le 32$). Defaults: `--batch 65536 --iters 5 --verify-cpu 0`.
- `--verify-kkt` tolerances: `1e-4` (`legacy f32`), `1e-5` (`pareto-slim --io-f32`), and `1e-7` (`f64`).
- `--device <ID>`, `--streams 1|4`, `--threads <T>` (host index build threads), `--queries-file <path.f64>`, `--out <out.jsonl>`.

<details>
<summary>Advanced CUDA tuning & cross-solver audit</summary>

- `cuda-bench` tuning: `--tile <K>`, `--hot-k <K>`, `--l3-k <K>`, `--kdop-k <K>`, `--bvh-u8`, `--tuned`.
- `fair-audit`: `empqp-cli fair-audit <file.mpqpbin> <sol.empqpsol> [<ext.empqpsol|ext.json>] [--tier-b] [--out out.jsonl]` compares an external solver's regions against empQP's certified regions.

</details>

---

## Environment Variables

| Variable | Effect |
|---|---|
| `EMPQP_FORCE_SCALAR=1` | Disable SIMD dispatch and run pure scalar kernels (for differential testing). |
| `EMPQP_CPU_TIER` | Force SIMD tier (`avx512`, `avx2`, `neon`, `scalar`). |
| `EMPQP_CUDA_STATIC_CUDART=1` | Build-time flag to statically link `cudart_static` into `empqp-cuda`. |
| `EMPQP_CUDA_ARCH` | Override target CUDA compute architectures at build time. |
