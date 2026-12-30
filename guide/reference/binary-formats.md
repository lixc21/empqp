# Binary Formats (`.mpqpbin` & `.empqpsol`)

empQP uses two compact, little-endian IEEE-754 binary formats with IEEE 802.3 CRC32 checksums:

- **`.mpqpbin`** stores an mpQP/mpLP problem (identical to the [`empqp-bench v1.0`](https://github.com/lixc21/empqp-bench) benchmark format; optional runtime `output_map` projections are not part of `.mpqpbin` v1 and live in `.empqpsol`).
- **`.empqpsol`** stores an explicit critical-region partition.

Both formats are read and written across Rust, C99, Python, CLI, embedded C99 codegen, and CUDA. Loaders validate headers, bounds, monotonicity, finiteness, and IEEE 802.3 CRC32 (when stored `crc32 != 0`) before solving.

---

## 1. `.mpqpbin` Version 1 (Problem Format)

All integers are little-endian unsigned; all floats are little-endian IEEE-754 `f64`.

### 64-Byte Header

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| `0` | 8 | `[u8; 8]` | `magic` | `b"MPQPBIN\0"` |
| `8` | 4 | `u32` | `version` | `1` |
| `12` | 4 | `u32` | `flags` | Bit `0` (`0x01`, row-major) required; bits `1..4` (`0x02` strict convex, `0x04` point-symmetric, `0x08` polyhedral $\Theta$, `0x10` equalities) optional; bits `5..31` must be zero |
| `16` | 4 | `u32` | `n` | Decision variables ($n \ge 1$) |
| `20` | 4 | `u32` | `m` | Total constraints ($m_{\text{ineq}} + m_{\text{eq}}$) |
| `24` | 4 | `u32` | `p` | Parameters ($p \ge 1$) |
| `28` | 4 | `u32` | `k_th` | Parameter polytope rows |
| `32` | 4 | `u32` | `n_eq` | Equality rows among the $m$ constraints ($n_{\text{eq}} \le m$) |
| `36` | 4 | `u32` | `meta_len` | Trailing UTF-8 JSON metadata byte length (`0` if absent) |
| `40` | 4 | `u32` | `crc32` | IEEE 802.3 CRC32 over `[64 .. EOF]` (`0` disables check) |
| `44` | 4 | `u32` | `header_size` | `64` |
| `48` | 8 | `u64` | `payload_bytes` | Byte length of numerical payload (8-byte aligned) |
| `56` | 8 | `[u8; 8]` | `reserved` | Zero bytes |

### Payload Order (Starts at Byte 64)

1. `h` (`n * n` `f64`), `f` (`n` `f64`), `f_th` (`n * p` `f64`)
2. `a` (`m * n` `f64`), `b` (`m` `f64`), `b_th` (`m * p` `f64`)
3. `thmin` (`p` `f64`), `thmax` (`p` `f64`)
4. `ath` (`p * k_th` `f64`, stored **transposed** as $(p, k_\theta)$ row-major, i.e. $A_\theta^\top \theta \le b_\theta$) and `bth` (`k_th` `f64`) when `k_th > 0`
5. `eq` (`n_eq` `u32`, 0-based strictly ascending equality indices `< m`, padded to 8-byte alignment) when `n_eq > 0`
6. `meta_json` (`meta_len` UTF-8 bytes)

---

## 2. `.empqpsol` Version 1 (Solution Format)

Stores an `ExplicitSolution` in Structure-of-Arrays + Compressed Sparse Row (CSR) layout.

### 80-Byte Header

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| `0` | 8 | `[u8; 8]` | `magic` | `b"EMPSOL10"` |
| `8` | 4 | `u32` | `version` | `1` |
| `12` | 4 | `u32` | `header_size` | `80` |
| `16` | 1 | `u8` | `status` | `SolveStatus` (`0` = `Solved`, …, `9` = `NumericalError`) |
| `17` | 1 | `u8` | `problem_class` | `0` = strict QP, `1` = PSD QP, `2` = LP, … |
| `18` | 2 | `u16` | `sol_flags` | `bit 0` primal laws, `bit 1` duals, `bit 2` value fn, `bit 3` output map |
| `20` | 4 | `u32` | `n` | Decision dimension |
| `24` | 4 | `u32` | `m` | Constraint count |
| `28` | 4 | `u32` | `p` | Parameter dimension |
| `32` | 4 | `u32` | `ny` | Output projection dimension (`0` if `bit 3` unset) |
| `36` | 8 | `u64` | `n_regions` | Number of critical regions |
| `44` | 8 | `u64` | `n_halfspaces` | Total stored halfspaces |
| `52` | 8 | `f64` | `min_norm_radius` | Normalized Chebyshev cutoff radius ($\ge 10^{-10}$; default $10^{-7}$) |
| `60` | 8 | `u64` | `payload_len` | Payload byte length starting at byte `80` |
| `68` | 4 | `u32` | `crc32` | IEEE 802.3 CRC32 over `[0..68] + [72..80] + [80..EOF]` |
| `72` | 8 | `[u8; 8]` | `reserved` | Zero bytes |

### Payload Order (Starts at Byte 80)

1. `theta_center` (`p` `f64`), `theta_scale` (`p` `f64`)
2. `region_halfspace_offsets` (`n_regions + 1` `u64`), `a_reg` (`n_halfspaces * p` `f64`), `b_reg` (`n_halfspaces` `f64`)
3. `cheb_centers` (`n_regions * p` `f64`), `cheb_radii_norm` (`n_regions` `f64`), `region_flags` (`n_regions` `u32`)
4. `n_active_total` (`u64`), `active_offsets` (`n_regions + 1` `u64`), `active_indices` (`n_active_total` `u32`)
5. Optional sections gated by `sol_flags`: primal laws (`f_z`, `g_z`), duals (`dual_offsets`, `dual_indices`, `dual_f`, `dual_g`), value function (`val_q`, `val_c`, `val_d`), output map (`out_f`, `out_g`), and `NumericalError` reason string when `status == 9`.
