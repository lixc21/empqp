# CLI Reference (`empqp-cli`)

`empqp-cli` is a standalone binary for solving `.mpqpbin` files, running benchmarks, verifying `.empqpsol` tables, exporting embedded C99 controllers, and evaluating on CPU or NVIDIA GPU.

- **Syntax:** All subcommands emit JSONL on `stdout`, accept both `--flag value` and `--flag=value`, and support `-h`/`--help` and `-V`/`--version` (CLI/package `1.0.1`; C ABI `v1.1` / `0x00010001`).

### Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (`Solved`, `verify` / `fair-audit` `Pass`, or evaluation completed cleanly) |
| `1` | Non-`Solved` status (`solve`/`bench`, incl. `LoadError` in `bench`), `verify` / `fair-audit` failure or `Unknown`, KKT mismatch, or CUDA unavailable |
| `2` | Invalid arguments, file I/O or dimension error, or `--verify` failure on a `Solved` result inside `solve`/`bench` |

*(In `solve --verify` and `bench --verify`, verification is skipped when the solve status is not `Solved`, exiting `1` rather than `2`.)*

---

## Subcommands

### `solve` — Solve a Single `.mpqpbin` Problem

```bash
empqp-cli solve <file.mpqpbin> [--threads 1] [--timeout 60] [--radius 1e-7] [--verify] [--out sol.empqpsol]
```

| Option | Default | Description |
|---|---|---|
| `--radius <R>` | `1e-7` | Minimum normalized Chebyshev radius (`>= 1e-10`; lower for narrow high-gain regions). |
| `--timeout <SECS>` | `60` | Wall-clock limit in seconds (`0` = unlimited). |
| `--threads <N>` | `1` | Worker threads (`0` = auto up to 64). |
| `--max-mem <SIZE>` | unlimited | Memory cap (`B`/`KB`/`MB`/`GB`/`KiB`/`MiB`/`GiB`, 1024-based); auto-splits with `--sink count` and `--sink lipschitz` (allow headroom for one active leaf; too-tight caps return `MemoryLimitReached` while keeping observed Lipschitz witnesses). |
| `--max-regions <N>` | unlimited | Stop cleanly after `N` regions (`0` = unlimited; `RegionLimitReached` skips writing `.empqpsol`). |
| `--sink <KIND>` | `full` | `full`, `count`, `boundary` (geometry only), or `lipschitz` (constant-memory `L2`/`Fro`/`L1`/`Linf` + worst witness; prints live `max_L2` on `stderr`; for discontinuous mpLP/PSD-QP, reports max per-region Jacobian norm). |
| `--lip-rows <LIST>` | all `n` | 0-based primal row indices for `--sink lipschitz` (e.g. `0` for $u_0^*$; `.mpqpbin` does not store `output_map`). |
| `--strict-radius-cut` | off | Fail closed (`NumericalError`) when a certified radius interval straddles `--radius`. |
| `--duals`, `--value-fn`, `--no-laws` | off | Optional auxiliary outputs or geometry-only storage (`--sink full` only). |
| `--verify` / `--out <PATH>` / `--summary` | off | Independent verification, `.empqpsol` save (`--sink full`), or human-readable `stderr` summary. |

<details>
<summary>Advanced solve flags</summary>

- `--decomp-budget <N>` (`0` = auto): force domain decomposition when a leaf reaches `N` visited active sets.

</details>

---

### `bench` — Batch Solve a Directory or File List

```bash
empqp-cli bench (--files f1,f2 | --dir <dir>) [--threads 1] [--timeout 30] [--verify] [--out out.jsonl]
```

Accepts all `solve` flags (default `--timeout 30`) and streams one JSONL record per problem.

---

### `verify` & `fair-audit` — Independent Verification

```bash
empqp-cli verify <file.mpqpbin> <sol.empqpsol> [--timeout <secs>] [--threads 1]
empqp-cli fair-audit <file.mpqpbin> <sol.empqpsol> [<ext.empqpsol|ext.json>] [--tier-b] [--out out.jsonl]
```

- **`verify`:** Audits structure, Chebyshev geometry, original-coordinate KKT ($\le 10^{-9}$), pairwise overlaps, and domain coverage up to `sol.min_norm_radius`.
- **`fair-audit`:** Compares an external solver table against empQP's certified witnesses (omitting the 3rd arg self-audits `sol.empqpsol`). `--tier-b` safely skips Tier-B sampling on PSD-QP/mpLP problems (`"n_laws_gt_1e6": null`).

---

### `codegen-c` — Generate Embedded C99 Controller

```bash
empqp-cli codegen-c <sol.empqpsol> --out-dir <dir> [--prefix empqp_ctrl] \
  [--index fast-bst|tondel|bvh] [--boundary auto|strict|extrapolate|clamp] \
  [--scalar f64|f32] [--storage-scalar f64|f32] [--u-indices 0,1] \
  [--clip-min v0,...] [--clip-max v0,...] [--clip-prune] [--single-header] [--verify-cc]
```

| Option | Default | Description |
|---|---|---|
| `--out-dir <DIR>` / `--prefix <NAME>` | *(req.)* / `empqp_ctrl` | Output directory and C identifier namespace. |
| `--index <MODE>` | `fast-bst` | `fast-bst` (default: fastest unique-law BST with `_eval_fast`), `tondel` (OHDD), or `bvh`. |
| `--boundary <POLICY>` | `auto` | `auto` (`extrapolate` for `fast-bst`, `strict` for `tondel`/`bvh`), `strict` (not supported by `fast-bst`), `extrapolate`, or `clamp` (axis box `[lb_th, ub_th]`). |
| `--scalar` / `--storage-scalar` | `f64` / same | Compute precision (`f64`/`f32`) and optional Flash table precision (`f32` for mixed precision). |
| `--u-indices <LIST>` | all `n` | 0-based primal output indices to emit (e.g. `0` for $u_0^*$). |
| `--clip-min`, `--clip-max`, `--clip-prune` | none / off | Per-output clip bounds (`±inf` allowed) and LP-verified saturated-region pruning (`fast-bst`). |
| `--single-header` | off | Self-contained `<prefix>.h` (`#define <UPPER>_IMPLEMENTATION`) + 5-line `<prefix>.c` wrapper. |
| `--verify-cc` | off | Compile-check generated C99 with strict warnings (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wfloat-equal -Werror`). |

<details>
<summary>Advanced codegen flags & firmware safety notes</summary>

- **Tuning:** `--law-dedup-tol <TOL>` (`1e-9`), `--inline-limit <N>` (`128`; `0` = table loop), `--fast-bst-max-nodes <N>` (`500000`), `--ohdd-dual <N>` (`0`), `--ohdd-dag` (default off; post-build bottom-up DAG folding is already on by default — top-down `--ohdd-dag` disables Stage-4 path-cut clipping and can enlarge Flash on oblique MPC).
- **Return codes & compiler flags:** `<prefix>_eval` codes `0 (OK)`, `1 (THIN)`, and `4 (EXTRAPOLATED)` carry valid outputs (on `tondel`/`bvh` `f32`, `THIN` indicates the `1e-5` facet band — pair with `--clip-min`/`--clip-max` or an `f64` fallback if strict `< 1e-6` feasibility is needed); negative codes (`EMPQP_CG_ERR_NULL = -1`), `2 (OUT_OF_DOMAIN)`, and `3 (NOT_FOUND)` zero-fill `u_out`. Do **not** compile generated C99 with `-ffast-math` or `-Ofast` (use `-O2` or `-O3`).
- **`fast-bst` & `f32` details:** `_locate` / `region_id_out` returns the canonical representative region ID of the deduplicated law when `--u-indices` merges regions; inline mode `flash_bytes_total` is calibrated for `-Os` `.text` (table mode reports exact `.rodata` tables excluding the small fixed `.text` kernel); `--clip-prune` is all-or-nothing LP certification. On stiff high-gain/thin-sliver partitions (e.g. 6D+ MPC with $\|F\| \sim 10^5$ and $r_{\min} \sim 10^{-7}$), prefer `--scalar f64` or mixed `--scalar f64 --storage-scalar f32` with `--clip-min`/`--clip-max` rather than pure `--scalar f32`.
- **`--single-header` wrapper:** If your build uses `GLOB *.c` and you define `<UPPER>_IMPLEMENTATION` in your own file, omit the generated `<prefix>.c` wrapper to avoid duplicate symbols.

</details>

---

### `eval-exact`, `eval-cert-tree` & `eval-hybrid` — CPU Runtimes

```bash
# Exact explicit lookup benchmark
empqp-cli eval-exact <sol.empqpsol> [--prob prob.mpqpbin] [--mode pareto-slim|max-speed|tondel|ultra-slim] \
  [--queries 10000 | --queries-file q.f64] [--threads 1] [--verify-kkt] [--certify-wcet 16] [--amac]

# Certified active-set warm-start tree (directly from .mpqpbin)
empqp-cli eval-cert-tree <prob.mpqpbin> [--max-iters 6] [--max-mem-mb 32] [--max-leaves N] \
  [--max-depth D] [--no-oblique] [--queries 10000] [--verify-kkt]

# Semi-explicit Top-K regions + fallback
empqp-cli eval-hybrid <prob.mpqpbin> <sol.empqpsol> [--top-k 4096] \
  [--ranking cross-exact|cross-0lp|cross-zero-lp|cheb-exact|exact-cheb|stored|stored-radius] \
  [--fallback online|explicit|nearest] [--precision fast53|adaptive|exact] [--queries 10000]
```

- `--queries-file <path.f64>` reads raw little-endian `f64` vectors (`N * p` doubles).
- `eval-hybrid` JSONL reports `explicit_hits`, `nearest_hits`, `warm_starts`, `cold_fallbacks`, `misses`, and emits `"max_kkt": null` whenever KKT verification is not executed (`--fallback explicit` / `nearest`, or 100% explicit hits).

---

### `cuda-bench` — NVIDIA GPU Batch Evaluation

*(Requires `empqp-cli` built with `--features cuda`.)*

```bash
empqp-cli cuda-bench <sol.empqpsol> [--prob <prob.mpqpbin>] [--mode legacy|pareto-slim] \
  [--precision f32|mixed|f64] [--batch 65536] [--iters 5] [--io-f32] [--warm-start] \
  [--jacobian] [--verify-cpu 0] [--verify-kkt] [--device 0] [--streams 1|4]
```

<details>
<summary>CUDA modes, KKT tolerances & tuning flags</summary>

- `--mode`: `legacy` (`CudaExplicitTable`, supports $n > 32$ and `f32|mixed|f64`) or `pareto-slim` (`CudaParetoTable`, $p \le 32, n \le 32$).
- `--verify-kkt` tolerances: `1e-4` (`legacy f32`), `1e-5` (`pareto-slim --io-f32`), `1e-7` (`f64`).
- Extra flags: `--threads <T>` (host index build), `--queries-file <path.f64>`, `--out <out.jsonl>`, `--tile`, `--hot-k`, `--l3-k`, `--kdop-k`, `--bvh-u8`, `--tuned`.

</details>

---

## Environment Variables

| Variable | Effect |
|---|---|
| `EMPQP_FORCE_SCALAR=1` | Disable SIMD dispatch and run pure scalar kernels (differential testing). |
| `EMPQP_CPU_TIER` | Force SIMD tier (`avx512`, `avx2`, `neon`, `scalar`). |
| `EMPQP_CUDA_STATIC_CUDART=1` | Build-time flag to statically link `cudart_static` into `empqp-cuda`. |
| `EMPQP_CUDA_ARCH` | Override target CUDA compute architectures at build time. |
