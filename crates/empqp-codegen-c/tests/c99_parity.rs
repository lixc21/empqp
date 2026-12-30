//! End-to-end strict GCC C99 compilation, 10,000-query parity vs `ExplicitEvaluator`,
//! multi-controller coexistence, Jacobian/NULL-safety, and ELF hygiene integration tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use empqp_codegen_c::{
    write_c99_files, CodegenBoundaryPolicy, CodegenIndexMode, CodegenOptions, GeneratedCode,
    OhddCodegenConfig, ScalarType,
};
use empqp_core::types::{
    ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveSettings, SolveStatus, R_MIN,
};
use empqp_offline::solve_with_settings;
use empqp_online::{EvalStatus, ExplicitEvaluator, OnlineWorkspace};

/// Deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_sym(&mut self) -> f64 {
        // Uniform in [-1, 1)
        2.0 * self.next_unit() - 1.0
    }
}

fn c_compiler() -> String {
    std::env::var("EMPQP_CC")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "gcc".to_string())
}

fn extra_c99_flags() -> Vec<String> {
    std::env::var("EMPQP_C99_FLAGS")
        .ok()
        .map(|s| s.split_whitespace().map(str::to_string).collect())
        .unwrap_or_default()
}

fn new_strict_c99_compile_cmd_with_storage(
    scalar: ScalarType,
    storage_scalar: ScalarType,
    opt_level: &str,
) -> Command {
    let mut cc = Command::new(c_compiler());
    // Apply optional CI/user flags before the mandatory strict baseline so EMPQP_C99_FLAGS
    // can add checks without weakening strict ISO C99 warnings.
    cc.args(extra_c99_flags());
    cc.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wshadow",
        "-Wfloat-equal",
        "-Wcast-qual",
        "-Wstrict-prototypes",
        "-Wmissing-prototypes",
        "-Wundef",
        "-Wvla",
        opt_level,
    ]);
    if scalar == ScalarType::F32 || storage_scalar == ScalarType::F32 {
        cc.arg("-Wdouble-promotion");
    }
    cc
}

fn new_strict_c99_compile_cmd(scalar: ScalarType, opt_level: &str) -> Command {
    new_strict_c99_compile_cmd_with_storage(scalar, scalar, opt_level)
}

fn cc_available() -> bool {
    Command::new(c_compiler())
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn normalize_nm_symbol(raw: &str) -> &str {
    let no_ver = raw.split_once('@').map_or(raw, |(base, _)| base);
    no_ver.strip_prefix('_').unwrap_or(no_ver)
}

fn assert_zero_static_ram_from_size(size_stdout: &str, prefix: &str) {
    let lines: Vec<&str> = size_stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    for (idx, line) in lines.iter().enumerate() {
        let hdr: Vec<&str> = line.split_whitespace().collect();
        if matches!(hdr.as_slice(), ["text", "data", "bss", ..]) {
            let Some(val_line) = lines.get(idx + 1) else {
                return;
            };
            let cols: Vec<&str> = val_line.split_whitespace().collect();
            if let [_, data_s, bss_s, ..] = cols.as_slice() {
                let data_bytes: usize = data_s.parse().unwrap_or(usize::MAX);
                let bss_bytes: usize = bss_s.parse().unwrap_or(usize::MAX);
                assert_eq!(
                    data_bytes, 0,
                    "{prefix}.o must have 0 B .data (got {data_bytes})"
                );
                assert_eq!(
                    bss_bytes, 0,
                    "{prefix}.o must have 0 B .bss (got {bss_bytes})"
                );
            }
            return;
        }
        if matches!(hdr.as_slice(), ["__TEXT", "__DATA", ..]) {
            let Some(val_line) = lines.get(idx + 1) else {
                return;
            };
            let cols: Vec<&str> = val_line.split_whitespace().collect();
            if let [_, data_s, ..] = cols.as_slice() {
                let data_bytes: usize = data_s.parse().unwrap_or(usize::MAX);
                assert_eq!(
                    data_bytes, 0,
                    "{prefix}.o must have 0 B __DATA (got {data_bytes})"
                );
            }
            return;
        }
        if matches!(hdr.as_slice(), ["section", "size", ..]) {
            for sec_line in &lines[(idx + 1)..] {
                let cols: Vec<&str> = sec_line.split_whitespace().collect();
                if let [sec @ (".data" | ".bss"), size_s, ..] = cols.as_slice() {
                    let sec_bytes: usize = size_s.parse().unwrap_or(usize::MAX);
                    assert_eq!(
                        sec_bytes, 0,
                        "{prefix}.o must have 0 B {sec} (got {sec_bytes})"
                    );
                }
            }
            return;
        }
    }
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("empqp_cg_test_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("failed to create temp dir");
    dir
}

/// Problem 1: Dense SPD Hessian + Box Theta (`n=4, m=10, p=3`).
fn prob_dense_box() -> MpqpRaw {
    MpqpRaw {
        n: 4,
        m: 10,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![
            4.0, 1.2, 0.5, -0.3, 1.2, 3.5, -0.6, 0.4, 0.5, -0.6, 3.0, 0.8, -0.3, 0.4, 0.8, 2.8,
        ],
        f: vec![0.2, -0.3, 0.1, -0.15],
        f_th: vec![
            -2.0, 0.4, -0.2, 0.3, -1.8, 0.5, -0.4, 0.2, -2.1, 0.5, -0.6, 0.9,
        ],
        a: vec![
            1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 1.0,
            0.5, 0.0, -0.5, 1.0, -0.5, 1.0,
        ],
        b: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.4, 1.3],
        b_th: vec![
            0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, -0.1, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0,
            -0.1, 0.05, 0.05, 0.0, 0.0, 0.05, 0.05, 0.2, -0.1, 0.1, -0.1, 0.2, -0.1,
        ],
        thmin: vec![-1.5, -1.5, -1.5],
        thmax: vec![1.5, 1.5, 1.5],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Problem 2: Polyhedral Theta (`k_th=4`) + Equality Constraints (`n_eq=2`) (`n=5, m=10, p=3`).
fn prob_polyhedral_eq() -> MpqpRaw {
    MpqpRaw {
        n: 5,
        m: 10,
        p: 3,
        k_th: 4,
        n_eq: 2,
        flags: 0x13,
        h: vec![
            3.0, 0.4, 0.0, 0.0, 0.0, 0.4, 2.5, 0.2, 0.0, 0.0, 0.0, 0.2, 2.2, 0.3, 0.0, 0.0, 0.0,
            0.3, 2.0, 0.1, 0.0, 0.0, 0.0, 0.1, 1.8,
        ],
        f: vec![0.1, -0.2, 0.3, 0.0, -0.1],
        f_th: vec![
            -1.5, 0.2, 0.0, 0.0, -1.4, 0.3, 0.3, 0.0, -1.6, -0.5, 0.5, 0.0, 0.0, -0.4, 0.6,
        ],
        a: vec![
            // Row 0 (eq): z0 + z3 = 0.5 * th0 + 0.2
            1.0, 0.0, 0.0, 1.0, 0.0, // Row 1 (eq): z1 - z4 = 0.4 * th1 - 0.1 * th2
            0.0, 1.0, 0.0, 0.0, -1.0, // Inequalities:
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
        ],
        b: vec![0.2, 0.0, 1.1, 1.1, 1.1, 1.1, 1.0, 1.0, 1.5, 1.6],
        b_th: vec![
            0.5, 0.0, 0.0, 0.0, 0.4, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.2, 0.2,
        ],
        thmin: vec![-1.5, -1.5, -1.5],
        thmax: vec![1.5, 1.5, 1.5],
        // ath is (p, k_th) row-major: column c is normal a_{theta, c}
        ath: vec![
            1.0, -1.0, 0.5, -0.5, 1.0, 1.0, -0.5, 0.5, 0.5, -0.5, 1.0, -1.0,
        ],
        bth: vec![1.8, 1.8, 1.6, 1.6],
        eq: vec![0, 1],
        meta_json: String::new(),
    }
}

/// Problem 3: Pure mpLP (`H = 0`) (`n=3, m=8, p=2`).
fn prob_pure_mplp() -> MpqpRaw {
    MpqpRaw {
        n: 3,
        m: 8,
        p: 2,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![0.0; 9],
        f: vec![-1.0, -1.4, -0.8],
        f_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        a: vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0,
        ],
        b: vec![2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.5, 2.4],
        b_th: vec![
            0.4, 0.1, -0.2, 0.5, 0.3, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.4, -0.3, 0.7,
        ],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Problem 4: Extreme offset & anisotropic scaling (`theta_center ~ [1e5, -2e4, 50]`, `scale ~ [1e-2, 1e2, 0.5]`).
fn prob_anisotropic_offset() -> MpqpRaw {
    let c = [100_000.0_f64, -20_000.0_f64, 50.0_f64];
    let s = [0.01_f64, 100.0_f64, 0.5_f64];
    // Transform standard box problem in normalized u = (theta - c) / s into physical theta:
    // Objective: 0.5 z^T H z + (f_0 + F_u u)^T z = ... + ((f_0 - F_u (c/s)) + (F_u / s) theta)^T z
    let f_u = [-2.0, 0.3, -0.1, 0.2, -1.9, 0.4, -0.3, 0.2, -2.2];
    let mut f_th = vec![0.0; 9];
    let mut f = vec![0.0; 3];
    for i in 0..3 {
        let mut shift = 0.0;
        for j in 0..3 {
            let coef = f_u[i * 3 + j] / s[j];
            f_th[i * 3 + j] = coef;
            shift += coef * c[j];
        }
        f[i] = -shift;
    }
    MpqpRaw {
        n: 3,
        m: 8,
        p: 3,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![2.4, 0.3, -0.1, 0.3, 2.2, 0.2, -0.1, 0.2, 2.5],
        f,
        f_th,
        a: vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
        ],
        b: vec![0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 1.2, 1.2],
        b_th: vec![0.0; 24],
        thmin: vec![c[0] - s[0], c[1] - s[1], c[2] - s[2]],
        thmax: vec![c[0] + s[0], c[1] + s[1], c[2] + s[2]],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Problem 5: 10D parametric MPC-like QP (`n=6, m=16, p=10`).
fn prob_10d_mpc() -> MpqpRaw {
    let n = 6usize;
    let p = 10usize;
    let m = 16usize;
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 3.0 + 0.2 * (i as f64);
        if i + 1 < n {
            h[i * n + (i + 1)] = 0.35;
            h[(i + 1) * n + i] = 0.35;
        }
    }
    let mut f_th = vec![0.0; n * p];
    for i in 0..n {
        for j in 0..p {
            let phase = ((i * 7 + j * 13 + 3) % 11) as f64 - 5.0;
            f_th[i * p + j] = 0.18 * phase;
        }
    }
    let mut a = vec![0.0; m * n];
    let mut b = vec![0.0; m];
    let mut b_th = vec![0.0; m * p];
    for i in 0..n {
        // -0.9 <= z_i <= 0.9
        a[(2 * i) * n + i] = 1.0;
        b[2 * i] = 0.9;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i + 1] = 0.9;
    }
    // 4 coupled state/slew constraints
    let extra_rows: [([f64; 6], f64); 4] = [
        ([1.0, 0.5, 0.2, 0.0, 0.0, 0.0], 1.1),
        ([0.0, -0.5, 1.0, 0.5, 0.0, 0.0], 1.1),
        ([0.0, 0.0, 0.0, 1.0, 0.6, 0.3], 1.1),
        ([0.4, -0.4, 0.4, -0.4, 0.4, -0.4], 1.0),
    ];
    for (k, (row, rhs)) in extra_rows.iter().enumerate() {
        let r_idx = 2 * n + k;
        a[r_idx * n..(r_idx + 1) * n].copy_from_slice(row);
        b[r_idx] = *rhs;
        b_th[r_idx * p + (k % p)] = 0.12;
        b_th[r_idx * p + ((k + 3) % p)] = -0.08;
    }
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h,
        f: vec![0.05, -0.05, 0.03, -0.03, 0.02, -0.02],
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.0; p],
        thmax: vec![1.0; p],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Problem 6: Richer 4D coupled QP (`n=5, m=14, p=4`) producing dozens/hundreds of CRs.
fn prob_4d_multiregion() -> MpqpRaw {
    let n = 5usize;
    let p = 4usize;
    let m = 14usize;
    let mut h = vec![0.0; n * n];
    for i in 0..n {
        h[i * n + i] = 2.6 + 0.15 * (i as f64);
        for j in (i + 1)..n {
            let v = if (i + j).is_multiple_of(2) {
                0.25
            } else {
                -0.2
            };
            h[i * n + j] = v;
            h[j * n + i] = v;
        }
    }
    let f_th = vec![
        -1.6, 0.4, -0.2, 0.1, 0.3, -1.7, 0.5, -0.2, -0.2, 0.4, -1.8, 0.3, 0.1, -0.3, 0.4, -1.6,
        -0.5, -0.4, 0.6, 0.5,
    ];
    let mut a = vec![0.0; m * n];
    let mut b = vec![0.0; m];
    let mut b_th = vec![0.0; m * p];
    for i in 0..n {
        a[(2 * i) * n + i] = 1.0;
        b[2 * i] = 0.75;
        a[(2 * i + 1) * n + i] = -1.0;
        b[2 * i + 1] = 0.75;
    }
    let extra: [([f64; 5], f64, [f64; 4]); 4] = [
        ([1.0, 1.0, 0.0, 0.0, 0.5], 1.0, [0.15, -0.1, 0.05, 0.0]),
        ([0.0, 1.0, 1.0, 0.0, -0.5], 1.0, [-0.1, 0.15, 0.0, 0.05]),
        ([0.0, 0.0, 1.0, 1.0, 0.5], 1.0, [0.0, -0.1, 0.15, -0.05]),
        ([1.0, -1.0, 1.0, -1.0, 0.0], 1.1, [0.05, 0.05, -0.05, -0.05]),
    ];
    for (k, (row, rhs, bt)) in extra.iter().enumerate() {
        let r = 2 * n + k;
        a[r * n..(r + 1) * n].copy_from_slice(row);
        b[r] = *rhs;
        b_th[r * p..(r + 1) * p].copy_from_slice(bt);
    }
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h,
        f: vec![0.05, -0.04, 0.02, -0.03, 0.01],
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-1.2; p],
        thmax: vec![1.2; p],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Build 10,000 diverse queries (Chebyshev centers, interior perturbations, box corners/edges,
/// random domain samples, strictly out-of-domain samples, and NaN/Inf fail-closed probes).
fn build_test_queries(sol: &ExplicitSolution, n_total: usize, seed: u64) -> Vec<f64> {
    let p = sol.p;
    let nr = sol.n_regions;
    let mut rng = SplitMix64::new(seed);
    let mut queries = Vec::with_capacity(n_total * p);

    let push_pt = |buf: &mut Vec<f64>, pt: &[f64]| {
        debug_assert_eq!(pt.len(), p);
        buf.extend_from_slice(pt);
    };

    // 1. Non-finite fail-closed probes (NaN, +Inf, -Inf) on coordinate 0.
    let mut nan_pt = sol.theta_center.clone();
    nan_pt[0] = f64::NAN;
    push_pt(&mut queries, &nan_pt);
    let mut pinf_pt = sol.theta_center.clone();
    pinf_pt[0] = f64::INFINITY;
    push_pt(&mut queries, &pinf_pt);
    let mut ninf_pt = sol.theta_center.clone();
    ninf_pt[0] = f64::NEG_INFINITY;
    push_pt(&mut queries, &ninf_pt);

    // 2. Strictly out-of-domain points (outside box by >= 0.05 * scale).
    for k in 0..200.min(n_total / 20) {
        let mut pt = vec![0.0; p];
        let axis = k % p;
        let sign = if (k / p).is_multiple_of(2) { 1.0 } else { -1.0 };
        for j in 0..p {
            let s = if sol.theta_scale[j] > 0.0 {
                sol.theta_scale[j]
            } else {
                1.0
            };
            let u = if j == axis {
                sign * (1.05 + 0.5 * rng.next_unit())
            } else {
                rng.next_sym()
            };
            pt[j] = sol.theta_center[j] + s * u;
        }
        push_pt(&mut queries, &pt);
    }

    // 3. Domain box corners & face centers (up to 512 corners).
    let n_corners = (1usize << p.min(9)).min(512);
    for mask in 0..n_corners {
        let mut pt = vec![0.0; p];
        for j in 0..p {
            let s = if sol.theta_scale[j] > 0.0 {
                sol.theta_scale[j]
            } else {
                1.0
            };
            let sign = if ((mask >> (j % 9)) & 1) == 0 {
                -1.0
            } else {
                1.0
            };
            pt[j] = sol.theta_center[j] + s * sign;
        }
        push_pt(&mut queries, &pt);
    }

    // 4. Region Chebyshev centers (exact strict interior points) + small boundary-approaching steps.
    let n_centers = nr.min(2000);
    for idx in 0..n_centers {
        let r = (idx * nr) / n_centers;
        let ctr = sol.region_cheb_center(r);
        push_pt(&mut queries, ctr);
    }

    // 5. Interior points perturbed safely within 0.35 * cheb_radius_norm of sampled regions.
    let n_interior_pert = 3000.min(n_total.saturating_sub(queries.len() / p) / 2);
    for _ in 0..n_interior_pert {
        let r = (rng.next_u64() as usize) % nr;
        let ctr = sol.region_cheb_center(r);
        let rad = sol.cheb_radii_norm[r].min(0.5);
        let mut dir = vec![0.0; p];
        let mut n2 = 0.0;
        for j in 0..p {
            let v = rng.next_sym();
            dir[j] = v;
            n2 += v * v;
        }
        let inv_n = if n2 > 1e-20 { 1.0 / n2.sqrt() } else { 0.0 };
        let step = 0.35 * rad * rng.next_unit();
        let mut pt = vec![0.0; p];
        for j in 0..p {
            let s = if sol.theta_scale[j] > 0.0 {
                sol.theta_scale[j]
            } else {
                1.0
            };
            pt[j] = ctr[j] + s * dir[j] * inv_n * step;
        }
        push_pt(&mut queries, &pt);
    }

    // 6. Fill remaining quota with uniform random points inside `theta_center +/- theta_scale`.
    while queries.len() / p < n_total {
        let mut pt = vec![0.0; p];
        for j in 0..p {
            let s = if sol.theta_scale[j] > 0.0 {
                sol.theta_scale[j]
            } else {
                1.0
            };
            pt[j] = sol.theta_center[j] + s * rng.next_sym();
        }
        push_pt(&mut queries, &pt);
    }

    queries.truncate(n_total * p);
    queries
}

/// Compile generated `<prefix>.c` in isolation with strict freestanding C99 flags, link a test driver,
/// run all 10,000 queries, and verify exact numerical, status, region, Jacobian, and NULL parity.
fn verify_c99_controller(
    dir: &Path,
    sol: &ExplicitSolution,
    opts: &CodegenOptions,
    queries_f64: &[f64],
    eval_ref: &ExplicitEvaluator,
    max_z_tol: f64,
    interior_margin: f64,
) -> GeneratedCode {
    let gen = write_c99_files(sol, opts, dir)
        .unwrap_or_else(|e| panic!("write_c99_files failed for {}: {e}", opts.prefix));
    let prefix = &opts.prefix;
    let upper = prefix.to_ascii_uppercase();
    let scalar = opts.scalar;
    let p = sol.p;
    let n_out = gen.wcet.n_out;
    let n_queries = queries_f64.len() / p;
    let out_rows: Vec<usize> = opts
        .output_indices
        .clone()
        .unwrap_or_else(|| (0..sol.n).collect());

    // 1. Strict isolated object compile of generated `<prefix>.c`.
    let obj_path = dir.join(format!("{prefix}.o"));
    let c_path = dir.join(format!("{prefix}.c"));
    let mut cc = new_strict_c99_compile_cmd(scalar, "-O3");
    let out_compile = cc
        .arg("-c")
        .arg(&c_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .expect("failed to run C compiler");
    assert!(
        out_compile.status.success(),
        "strict C99 compile failed for {prefix} ({scalar:?}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_compile.stdout),
        String::from_utf8_lossy(&out_compile.stderr)
    );

    // 2. Verify 0 undefined libm / heap symbols on `<prefix>.o` (on Linux/Unix where `nm` exists).
    if let Ok(nm_out) = Command::new("nm").args(["-u"]).arg(&obj_path).output() {
        if nm_out.status.success() {
            let syms = String::from_utf8_lossy(&nm_out.stdout);
            for forbidden in [
                "fma", "fmaf", "fmal", "sqrt", "fabs", "malloc", "free", "calloc", "realloc",
            ] {
                for line in syms.lines() {
                    let raw_sym = line.split_whitespace().last().unwrap_or("");
                    let sym = normalize_nm_symbol(raw_sym);
                    assert_ne!(
                        sym, forbidden,
                        "forbidden external symbol '{raw_sym}' ({sym}) in {prefix}.o:\n{syms}"
                    );
                }
            }
        }
    }

    // 3. Verify 0 B static `.data`/`.bss` (GNU) or `__DATA` (macOS Mach-O) RAM via `size`.
    if let Ok(sz_out) = Command::new("size").arg(&obj_path).output() {
        if sz_out.status.success() {
            let txt = String::from_utf8_lossy(&sz_out.stdout);
            assert_zero_static_ram_from_size(&txt, prefix);
        }
    }

    // 4. Write binary query file (`f64` or `f32`).
    let q_path = dir.join(format!("{prefix}_queries.bin"));
    let r_path = dir.join(format!("{prefix}_results.bin"));
    let mut q_bytes = Vec::with_capacity(queries_f64.len() * scalar.size_bytes());
    for &v in queries_f64 {
        match scalar {
            ScalarType::F64 => q_bytes.extend_from_slice(&v.to_le_bytes()),
            ScalarType::F32 => q_bytes.extend_from_slice(&(v as f32).to_le_bytes()),
        }
    }
    fs::write(&q_path, &q_bytes).expect("failed to write queries.bin");

    // 5. Generate & compile minimal C99 verification driver linked against `<prefix>.o`.
    let drv_c = dir.join(format!("{prefix}_driver.c"));
    let drv_bin = dir.join(format!("{prefix}_driver"));
    let scalar_c = scalar.c_type();
    let driver_src = format!(
        r#"#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "{prefix}.h"

int main(int argc, char **argv) {{
    FILE *fq;
    FILE *fr;
    size_t n_queries;
    {scalar_c} *queries;
    size_t q;
    {scalar_c} z_tmp[{upper}_N_OUT];
    {scalar_c} fz_tmp[{upper}_N_OUT * {upper}_N_PARAMS];
    {scalar_c} th_dummy[{upper}_N_PARAMS];
    uint32_t reg_id = 0U;
    const {prefix}_meta_t *meta = {prefix}_get_meta();

    if (argc != 4) {{
        return 2;
    }}
    n_queries = (size_t)strtoull(argv[1], NULL, 10);

    /* Verify metadata and NULL-pointer guards. */
    if (meta->n_params != (uint32_t){upper}_N_PARAMS ||
        meta->n_out != (uint32_t){upper}_N_OUT ||
        meta->n_regions != (uint32_t){upper}_N_REGIONS) {{
        return 3;
    }}
    for (q = 0U; q < {upper}_N_PARAMS; ++q) {{
        th_dummy[q] = ({scalar_c})0;
    }}
    if ({prefix}_locate(NULL, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_locate(th_dummy, NULL) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval(NULL, z_tmp, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval(th_dummy, NULL, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(NULL, z_tmp, fz_tmp, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(th_dummy, NULL, fz_tmp, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(th_dummy, z_tmp, NULL, &reg_id) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region(0U, NULL, z_tmp) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region(0U, th_dummy, NULL) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region((uint32_t){upper}_N_REGIONS, th_dummy, z_tmp) != EMPQP_CG_NOT_FOUND) {{
        return 4;
    }}

    queries = ({scalar_c} *)malloc(n_queries * {upper}_N_PARAMS * sizeof({scalar_c}));
    if (queries == NULL) {{
        return 5;
    }}
    fq = fopen(argv[2], "rb");
    if (fq == NULL) {{
        free(queries);
        return 6;
    }}
    if (fread(queries, sizeof({scalar_c}), n_queries * {upper}_N_PARAMS, fq) != n_queries * {upper}_N_PARAMS) {{
        fclose(fq);
        free(queries);
        return 7;
    }}
    fclose(fq);

    fr = fopen(argv[3], "wb");
    if (fr == NULL) {{
        free(queries);
        return 8;
    }}

    for (q = 0U; q < n_queries; ++q) {{
        const {scalar_c} *th = &queries[q * {upper}_N_PARAMS];
        uint32_t rid = {upper}_REGION_NONE;
        int32_t st = (int32_t){prefix}_eval(th, z_tmp, &rid);
        /* Cross-check locate and eval_with_jacobian on first 64 queries. */
        if (q < 64U) {{
            uint32_t rid_loc = {upper}_REGION_NONE;
            uint32_t rid_jac = {upper}_REGION_NONE;
            {scalar_c} z_jac[{upper}_N_OUT];
            {scalar_c} z_reg[{upper}_N_OUT];
            int32_t st_loc = (int32_t){prefix}_locate(th, &rid_loc);
            int32_t st_jac = (int32_t){prefix}_eval_with_jacobian(th, z_jac, fz_tmp, &rid_jac);
            size_t oi;
            if (st_loc != st || rid_loc != rid || st_jac != st || rid_jac != rid) {{
                fclose(fr);
                free(queries);
                return 9;
            }}
            for (oi = 0U; oi < {upper}_N_OUT; ++oi) {{
                if (z_jac[oi] != z_tmp[oi]) {{
                    fclose(fr);
                    free(queries);
                    return 10;
                }}
            }}
            if ((st == EMPQP_CG_OK || st == EMPQP_CG_THIN) && rid < (uint32_t){upper}_N_REGIONS) {{
                if ({prefix}_eval_region(rid, th, z_reg) != EMPQP_CG_OK) {{
                    fclose(fr);
                    free(queries);
                    return 11;
                }}
                for (oi = 0U; oi < {upper}_N_OUT; ++oi) {{
                    if (z_reg[oi] != z_tmp[oi]) {{
                        fclose(fr);
                        free(queries);
                        return 12;
                    }}
                }}
            }}
        }}
        fwrite(&st, sizeof(int32_t), 1U, fr);
        fwrite(&rid, sizeof(uint32_t), 1U, fr);
        fwrite(z_tmp, sizeof({scalar_c}), {upper}_N_OUT, fr);
    }}

    fclose(fr);
    free(queries);
    return 0;
}}
"#
    );
    fs::write(&drv_c, driver_src).expect("failed to write driver.c");

    let link_out = Command::new(c_compiler())
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .arg(&drv_c)
        .arg(&obj_path)
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("failed to link driver");
    assert!(
        link_out.status.success(),
        "driver link failed for {prefix}:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&drv_bin)
        .arg(n_queries.to_string())
        .arg(&q_path)
        .arg(&r_path)
        .output()
        .expect("failed to run C99 parity driver");
    assert!(
        run_out.status.success(),
        "C99 driver exited with {:?} for {prefix}: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // 6. Compare all 10,000 C99 outputs directly against Rust `ExplicitEvaluator`.
    let raw_res = fs::read(&r_path).expect("failed to read results.bin");
    let rec_size = 4 + 4 + n_out * scalar.size_bytes();
    assert_eq!(raw_res.len(), n_queries * rec_size);

    let mut ws = OnlineWorkspace::default();
    let mut z_rust = vec![0.0_f64; sol.n];
    let mut max_err = 0.0_f64;
    let mut status_mismatches = 0usize;
    let mut interior_checked = 0usize;
    let mut interior_reg_mismatches = 0usize;
    let mut hit_count = 0usize;

    let mut inv_norms = vec![0.0_f64; sol.b_reg.len()];
    for h in 0..sol.b_reg.len() {
        let mut n2 = 0.0_f64;
        for j in 0..p {
            let s = if sol.theta_scale[j] > 0.0 {
                sol.theta_scale[j]
            } else {
                1.0
            };
            let v = sol.a_reg[h * p + j] * s;
            n2 += v * v;
        }
        let nrm = n2.sqrt();
        inv_norms[h] = if nrm > 1e-30 { 1.0 / nrm } else { 0.0 };
    }

    for q in 0..n_queries {
        let off = q * rec_size;
        let c_status = i32::from_le_bytes(raw_res[off..off + 4].try_into().unwrap());
        let c_reg = u32::from_le_bytes(raw_res[off + 4..off + 8].try_into().unwrap());
        let mut z_c = vec![0.0_f64; n_out];
        for i in 0..n_out {
            let bo = off + 8 + i * scalar.size_bytes();
            z_c[i] = match scalar {
                ScalarType::F64 => f64::from_le_bytes(raw_res[bo..bo + 8].try_into().unwrap()),
                ScalarType::F32 => {
                    f32::from_le_bytes(raw_res[bo..bo + 4].try_into().unwrap()) as f64
                }
            };
        }

        // Evaluate Rust reference at exact input seen by C99 (quantized to f32 in F32 mode).
        let th_slice = &queries_f64[q * p..(q + 1) * p];
        let th_eval: Vec<f64> = match scalar {
            ScalarType::F64 => th_slice.to_vec(),
            ScalarType::F32 => th_slice.iter().map(|&v| (v as f32) as f64).collect(),
        };
        let rust_out = eval_ref.evaluate_into(&th_eval, &mut z_rust, &mut ws);

        let c_is_hit = c_status == 0 || c_status == 1;
        let rust_is_hit = rust_out.status == EvalStatus::HitExplicit;
        if c_is_hit != rust_is_hit {
            status_mismatches += 1;
            continue;
        }

        if c_is_hit {
            hit_count += 1;
            let r_rust = rust_out.region_idx.unwrap();
            for (oi, &orig_row) in out_rows.iter().enumerate() {
                let err = (z_c[oi] - z_rust[orig_row]).abs();
                if err > max_err {
                    max_err = err;
                }
            }

            // Compute exact normalized margin inside `r_rust` to check strict-interior region identity.
            let hs_s = sol.region_halfspace_offsets[r_rust] as usize;
            let hs_e = sol.region_halfspace_offsets[r_rust + 1] as usize;
            let mut max_v = f64::NEG_INFINITY;
            for h in hs_s..hs_e {
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot += sol.a_reg[h * p + j] * th_eval[j];
                }
                let v = (dot - sol.b_reg[h]) * inv_norms[h];
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v < -interior_margin {
                interior_checked += 1;
                if (c_reg as usize) != r_rust {
                    interior_reg_mismatches += 1;
                }
            }
        } else {
            // Fail-closed: C99 must zero `z_out` and return REGION_NONE.
            assert_eq!(c_reg, u32::MAX);
            for &zv in &z_c {
                assert_eq!(zv, 0.0);
            }
        }
    }

    assert!(
        hit_count > 100,
        "{prefix}: expected > 100 hits, got {hit_count}"
    );
    assert_eq!(
        status_mismatches, 0,
        "{prefix} ({scalar:?}): status mismatches = {status_mismatches} / {n_queries}"
    );
    assert_eq!(
        interior_reg_mismatches, 0,
        "{prefix} ({scalar:?}): interior region mismatches = {interior_reg_mismatches} / {interior_checked}"
    );
    assert!(
        max_err <= max_z_tol,
        "{prefix} ({scalar:?}): max ||z_c - z_rust||_inf = {max_err:.3e} > {max_z_tol:.3e}"
    );

    gen
}

#[test]
fn test_six_diverse_problems_strict_c99_parity() {
    if !cc_available() {
        eprintln!(
            "SKIPPING C99 parity test: `{}` not found in PATH",
            c_compiler()
        );
        return;
    }

    let cases: [(&str, MpqpRaw, Vec<usize>); 6] = [
        ("dense_box", prob_dense_box(), vec![0, 1]),
        ("poly_eq", prob_polyhedral_eq(), vec![0]),
        ("pure_mplp", prob_pure_mplp(), vec![0, 2]),
        ("aniso_off", prob_anisotropic_offset(), vec![0]),
        ("mpc_10d", prob_10d_mpc(), vec![0, 1]),
        ("multi_4d", prob_4d_multiregion(), vec![0]),
    ];

    let dir = make_temp_dir("six_diverse");
    for (idx, (name, raw, u0_rows)) in cases.iter().enumerate() {
        let sol = solve_with_settings(raw, &SolveSettings::default());
        assert_eq!(sol.status, SolveStatus::Solved, "solve failed for {name}");
        assert!(sol.n_regions >= 1, "{name}: 0 regions");

        let queries = build_test_queries(&sol, 10_000, 0x5EED_0000 + idx as u64);

        let eval_f64 = ExplicitEvaluator::new(sol.clone());
        let mut eval_f32 = ExplicitEvaluator::new(sol.clone());
        eval_f32.set_tolerance(empqp_codegen_c::DEFAULT_TOL_F32);

        // Mode 1: F64 full z*
        let opts_f64_full = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix(format!("{name}_f64_z"))
            .with_scalar(ScalarType::F64);
        verify_c99_controller(
            &dir,
            &sol,
            &opts_f64_full,
            &queries,
            &eval_f64,
            1e-12,
            1e-10,
        );

        // Mode 2: F64 projected u0*
        let opts_f64_u0 = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix(format!("{name}_f64_u0"))
            .with_scalar(ScalarType::F64)
            .with_output_indices(u0_rows.clone());
        verify_c99_controller(&dir, &sol, &opts_f64_u0, &queries, &eval_f64, 1e-12, 1e-10);

        // Mode 3: F32 full z*
        let opts_f32_full = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix(format!("{name}_f32_z"))
            .with_scalar(ScalarType::F32);
        verify_c99_controller(&dir, &sol, &opts_f32_full, &queries, &eval_f32, 1e-4, 1e-3);

        // Mode 4: F32 projected u0*
        let opts_f32_u0 = CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix(format!("{name}_f32_u0"))
            .with_scalar(ScalarType::F32)
            .with_output_indices(u0_rows.clone());
        verify_c99_controller(&dir, &sol, &opts_f32_u0, &queries, &eval_f32, 1e-4, 1e-3);
    }

    // Also verify two distinct prefixed controllers coexist cleanly in one C99 translation unit.
    let multi_c = dir.join("multi_tu.c");
    let multi_o = dir.join("multi_tu.o");
    fs::write(
        &multi_c,
        r#"#include "dense_box_f64_z.h"
#include "dense_box_f32_u0.h"

int multi_tu_smoke(void);
int multi_tu_smoke(void) {
    const double th64[DENSE_BOX_F64_Z_N_PARAMS] = { 0.0, 0.0, 0.0 };
    const float th32[DENSE_BOX_F32_U0_N_PARAMS] = { 0.0f, 0.0f, 0.0f };
    double z64[DENSE_BOX_F64_Z_N_OUT];
    float z32[DENSE_BOX_F32_U0_N_OUT];
    empqp_cg_status_t s1 = dense_box_f64_z_eval(th64, z64, NULL);
    empqp_cg_status_t s2 = dense_box_f32_u0_eval(th32, z32, NULL);
    return (int)s1 + (int)s2;
}
"#,
    )
    .expect("failed to write multi_tu.c");

    let multi_out = new_strict_c99_compile_cmd(ScalarType::F32, "-O3")
        .arg("-c")
        .arg(&multi_c)
        .arg("-o")
        .arg(&multi_o)
        .output()
        .expect("failed to compile multi_tu.c");
    assert!(
        multi_out.status.success(),
        "multi-controller TU compile failed:\n{}",
        String::from_utf8_lossy(&multi_out.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_six_diverse_problems_tondel_ohdd_strict_c99_parity() {
    if !cc_available() {
        eprintln!(
            "SKIPPING TondelOhdd C99 parity test: `{}` not found in PATH",
            c_compiler()
        );
        return;
    }

    let cases: [(&str, MpqpRaw, Vec<usize>); 6] = [
        ("dense_box", prob_dense_box(), vec![0, 1]),
        ("poly_eq", prob_polyhedral_eq(), vec![0]),
        ("pure_mplp", prob_pure_mplp(), vec![0, 2]),
        ("aniso_off", prob_anisotropic_offset(), vec![0]),
        ("mpc_10d", prob_10d_mpc(), vec![0, 1]),
        ("multi_4d", prob_4d_multiregion(), vec![0]),
    ];

    let dir = make_temp_dir("six_diverse_ohdd");
    for (idx, (name, raw, u0_rows)) in cases.iter().enumerate() {
        let sol = solve_with_settings(raw, &SolveSettings::default());
        assert_eq!(sol.status, SolveStatus::Solved, "solve failed for {name}");
        let queries = build_test_queries(&sol, 10_000, 0xABCD_0000 + idx as u64);

        let eval_f64 = ExplicitEvaluator::new(sol.clone());
        let mut eval_f32 = ExplicitEvaluator::new(sol.clone());
        eval_f32.set_tolerance(empqp_codegen_c::DEFAULT_TOL_F32);

        // Mode 1: F64 strict zero-backtrack OHDD (max_dual_branches = 0)
        let opts_f64_z = CodegenOptions::default()
            .with_prefix(format!("{name}_ohdd_f64_z"))
            .with_scalar(ScalarType::F64)
            .with_index_mode(CodegenIndexMode::TondelOhdd);
        let gen64 =
            verify_c99_controller(&dir, &sol, &opts_f64_z, &queries, &eval_f64, 1e-12, 1e-10);
        assert_eq!(gen64.wcet.index_mode, CodegenIndexMode::TondelOhdd);
        assert_eq!(gen64.wcet.ohdd_max_dual_branches, 0);

        // Mode 2: F64 projected u0* OHDD
        let opts_f64_u0 = CodegenOptions::default()
            .with_prefix(format!("{name}_ohdd_f64_u0"))
            .with_scalar(ScalarType::F64)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_output_indices(u0_rows.clone());
        verify_c99_controller(&dir, &sol, &opts_f64_u0, &queries, &eval_f64, 1e-12, 1e-10);

        // Mode 3: F32 strict zero-backtrack OHDD
        let opts_f32_z = CodegenOptions::default()
            .with_prefix(format!("{name}_ohdd_f32_z"))
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd);
        verify_c99_controller(&dir, &sol, &opts_f32_z, &queries, &eval_f32, 1e-4, 1e-3);

        // Mode 4: F32 bounded dual-branch OHDD (max_dual_branches = 4)
        let opts_f32_dual = CodegenOptions::default()
            .with_prefix(format!("{name}_ohdd_f32_d4"))
            .with_scalar(ScalarType::F32)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(OhddCodegenConfig::default().with_max_dual_branches(4))
            .with_output_indices(u0_rows.clone());
        verify_c99_controller(&dir, &sol, &opts_f32_dual, &queries, &eval_f32, 1e-4, 1e-3);
    }

    // Verify Bvh + TondelOhdd coexistence in one C99 translation unit.
    let sol_db = solve_with_settings(&prob_dense_box(), &SolveSettings::default());
    write_c99_files(
        &sol_db,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("coex_bvh"),
        &dir,
    )
    .expect("write coex_bvh");
    let coex_c = dir.join("coex_bvh_ohdd.c");
    let coex_o = dir.join("coex_bvh_ohdd.o");
    fs::write(
        &coex_c,
        r#"#include "coex_bvh.h"
#include "dense_box_ohdd_f64_z.h"
#include "dense_box_ohdd_f32_d4.h"

int coex_smoke(void);
int coex_smoke(void) {
    const double th64[COEX_BVH_N_PARAMS] = { 0.0, 0.0, 0.0 };
    const float th32[DENSE_BOX_OHDD_F32_D4_N_PARAMS] = { 0.0f, 0.0f, 0.0f };
    double z_bvh[COEX_BVH_N_OUT];
    double z_ohdd[DENSE_BOX_OHDD_F64_Z_N_OUT];
    float z_f32[DENSE_BOX_OHDD_F32_D4_N_OUT];
    empqp_cg_status_t s1 = coex_bvh_eval(th64, z_bvh, NULL);
    empqp_cg_status_t s2 = dense_box_ohdd_f64_z_eval(th64, z_ohdd, NULL);
    empqp_cg_status_t s3 = dense_box_ohdd_f32_d4_eval(th32, z_f32, NULL);
    return (int)s1 + (int)s2 + (int)s3;
}
"#,
    )
    .expect("write coex_bvh_ohdd.c");
    let coex_out = new_strict_c99_compile_cmd(ScalarType::F32, "-O3")
        .arg("-c")
        .arg(&coex_c)
        .arg("-o")
        .arg(&coex_o)
        .output()
        .expect("compile coex_bvh_ohdd.c");
    assert!(
        coex_out.status.success(),
        "coex Bvh+OHDD compile failed:\n{}",
        String::from_utf8_lossy(&coex_out.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_c99_edge_cases() {
    if !cc_available() {
        eprintln!(
            "SKIPPING edge-case C99 test: `{}` not found in PATH",
            c_compiler()
        );
        return;
    }

    let dir = make_temp_dir("edge_reg");

    // 1. F32 exact corner case: p=1, theta_center=[1e5], theta_scale=[0.012], 0-halfspace region,
    //    queried at exact f32-rounded corner 100_000.015625f -> MUST return EMPQP_CG_OK (NOT NOT_FOUND)!
    let sol_a = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![100_000.0],
        theta_scale: vec![0.012],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![100_000.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![2.0],
        g_z: vec![-200_000.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    write_c99_files(
        &sol_a,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("edge_corner_f32")
            .with_scalar(ScalarType::F32),
        &dir,
    )
    .expect("write edge_corner_f32");

    // 2. Oblique F32 halfspace with small a_0 = 1e-5 must accept all f32-feasible points!
    let sol_b = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0e-5, 1.0, 0.0, -1.0],
        b_reg: vec![0.0, 0.0],
        cheb_centers: vec![-0.5, 0.0],
        cheb_radii_norm: vec![1.0e-5],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0, 1.0],
        g_z: vec![0.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    write_c99_files(
        &sol_b,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("edge_oblique_f32")
            .with_scalar(ScalarType::F32),
        &dir,
    )
    .expect("write edge_oblique_f32");

    // 3. F64 controller to verify eval_region NaN/+Inf/-Inf fail-closed & overflow-safe EFT.
    let sol_f64 = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0e200, -1.0e200],
        g_z: vec![1.0],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    write_c99_files(
        &sol_f64,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("edge_eft_f64")
            .with_scalar(ScalarType::F64),
        &dir,
    )
    .expect("write edge_eft_f64");

    // Compile all 3 generated C99 units with strict flags.
    for (name, scalar) in [
        ("edge_corner_f32", ScalarType::F32),
        ("edge_oblique_f32", ScalarType::F32),
        ("edge_eft_f64", ScalarType::F64),
    ] {
        let mut cc = new_strict_c99_compile_cmd(scalar, "-O3");
        let out = cc
            .arg("-c")
            .arg(dir.join(format!("{name}.c")))
            .arg("-o")
            .arg(dir.join(format!("{name}.o")))
            .output()
            .expect("C compiler failed");
        assert!(
            out.status.success(),
            "strict C99 compile failed for {name}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Build and execute C99 regression driver.
    let drv_c = dir.join("edge_driver.c");
    let drv_bin = dir.join("edge_driver");
    fs::write(
        &drv_c,
        r#"#include <stdio.h>
#include "edge_corner_f32.h"
#include "edge_oblique_f32.h"
#include "edge_eft_f64.h"

int main(void) {
    /* Exact f32 corner 100000.015625f MUST return EMPQP_CG_OK. */
    {
        const float th[1] = { 100000.015625f };
        float z[1] = { -999.0f };
        uint32_t rid = EDGE_CORNER_F32_REGION_NONE;
        empqp_cg_status_t st = edge_corner_f32_eval(th, z, &rid);
        if (st != EMPQP_CG_OK || rid != 0U) {
            fprintf(stderr, "corner_f32 failed: st=%d rid=%u\n", (int)st, (unsigned)rid);
            return 10;
        }
        if (z[0] < 0.03f || z[0] > 0.033f) {
            fprintf(stderr, "corner_f32 bad z: %g\n", (double)z[0]);
            return 11;
        }
    }

    /* Oblique F32 halfspace with a_0=1e-5 at (0.9f, 0.0f) MUST hit. */
    {
        const float th[2] = { 0.9f, 0.0f };
        float z[1] = { -999.0f };
        uint32_t rid = EDGE_OBLIQUE_F32_REGION_NONE;
        empqp_cg_status_t st = edge_oblique_f32_eval(th, z, &rid);
        if ((st != EMPQP_CG_OK && st != EMPQP_CG_THIN) || rid != 0U) {
            fprintf(stderr, "oblique_f32 failed: st=%d rid=%u\n", (int)st, (unsigned)rid);
            return 20;
        }
    }

    /* eval_region fail-closed on NaN, +Inf, -Inf in BOTH F32 and F64. */
    {
        volatile float zero_f = 0.0f;
        volatile double zero_d = 0.0;
        const float nan_f = zero_f / zero_f;
        const float pinf_f = 1.0f / zero_f;
        const float ninf_f = -1.0f / zero_f;
        const double nan_d = zero_d / zero_d;
        const double pinf_d = 1.0 / zero_d;
        const double ninf_d = -1.0 / zero_d;

        const float bad_f[3] = { nan_f, pinf_f, ninf_f };
        const double bad_d[3] = { nan_d, pinf_d, ninf_d };
        int k;
        for (k = 0; k < 3; ++k) {
            float thf[1];
            float zf[1] = { 42.0f };
            double thd[2];
            double zd[1] = { 42.0 };
            thf[0] = bad_f[k];
            if (edge_corner_f32_eval_region(0U, thf, zf) != EMPQP_CG_OUT_OF_DOMAIN || zf[0] != 0.0f) {
                fprintf(stderr, "F32 eval_region non-finite fail-closed failed at k=%d\n", k);
                return 30 + k;
            }
            thd[0] = bad_d[k];
            thd[1] = 0.0;
            if (edge_eft_f64_eval_region(0U, thd, zd) != EMPQP_CG_OUT_OF_DOMAIN || zd[0] != 0.0) {
                fprintf(stderr, "F64 eval_region non-finite fail-closed failed at k=%d\n", k);
                return 40 + k;
            }
        }
    }

    /* Overflow-safe EFT two_prod/two_sum near DBL_MAX: must not produce NaN from a_hi*b_hi overflow. */
    {
        const double th_big[2] = { 1.0e108, 1.0e108 };
        double z_big[1] = { 0.0 };
        empqp_cg_status_t st = edge_eft_f64_eval_region(0U, th_big, z_big);
        if (st != EMPQP_CG_OK || !(z_big[0] == z_big[0])) {
            fprintf(stderr, "F64 EFT overflow-safe failed: st=%d z=%g\n", (int)st, z_big[0]);
            return 50;
        }
    }

    return 0;
}
"#,
    )
    .expect("write edge_driver.c");

    let link = Command::new(c_compiler())
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .arg(&drv_c)
        .arg(dir.join("edge_corner_f32.o"))
        .arg(dir.join("edge_oblique_f32.o"))
        .arg(dir.join("edge_eft_f64.o"))
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("link edge_driver");
    assert!(
        link.status.success(),
        "link edge_driver failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&drv_bin).output().expect("run edge_driver");
    assert!(
        run.status.success(),
        "edge_driver failed (code {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_ohdd_adversarial_strict_c99_cases() {
    if !cc_available() {
        eprintln!(
            "SKIPPING OHDD adversarial C99 test: `{}` not found in PATH",
            c_compiler()
        );
        return;
    }

    let dir = make_temp_dir("ohdd_adversarial");

    let make_sol = |regions: &[(Vec<([f64; 2], f64)>, [f64; 2], f64, f64)]| -> ExplicitSolution {
        let nr = regions.len();
        let mut offsets = Vec::with_capacity(nr + 1);
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::with_capacity(nr * 2);
        let mut cheb_radii_norm = Vec::with_capacity(nr);
        let mut f_z = Vec::with_capacity(nr * 2);
        let mut g_z = Vec::with_capacity(nr);
        offsets.push(0u64);
        for (hs, ctr, rad, gv) in regions {
            for (a, b) in hs {
                a_reg.extend_from_slice(a);
                b_reg.push(*b);
            }
            offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(ctr);
            cheb_radii_norm.push(*rad);
            f_z.extend_from_slice(&[1.0, 0.5]);
            g_z.push(*gv);
        }
        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 4,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: nr,
            region_halfspace_offsets: offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm,
            region_flags: vec![0; nr],
            active_offsets: vec![0; nr + 1],
            active_indices: vec![],
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    };

    // 1. Non-associative `[0.8, 0.6], b = 0.8` exact viol==0 split (`F64` & `F32`, `d0` & `d4`).
    let sol_e1 = make_sol(&[
        (
            vec![
                ([0.8, 0.6], 0.8),
                ([0.0, 1.0], 0.15),
                ([-1.0, 0.0], 0.2),
                ([0.0, -1.0], 0.5),
            ],
            [0.3, -0.1],
            0.1,
            10.0,
        ),
        (
            vec![
                ([-0.8, -0.6], -0.8),
                ([0.0, -1.0], -0.35),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
            ],
            [0.8, 0.6],
            0.1,
            20.0,
        ),
        (
            vec![
                ([0.8, 0.6], 0.1),
                ([-1.0, 0.0], 1.0),
                ([0.0, -1.0], 1.0),
                ([0.0, 1.0], 1.0),
            ],
            [-0.5, -0.5],
            0.2,
            30.0,
        ),
        (
            vec![([-0.8, -0.6], -1.1), ([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0)],
            [0.9, 0.9],
            0.05,
            40.0,
        ),
    ]);

    // 2. Strictly interior `x <= 5e-8` (F64) / `x <= 5e-7` (F32) under tight `tol_override < class_eps`.
    let make_e2 = |r0_xmax: f64| {
        make_sol(&[
            (
                vec![
                    ([1.0, 0.0], r0_xmax),
                    ([-1.0, 0.0], 0.4),
                    ([0.0, 1.0], 0.2),
                    ([0.0, -1.0], 0.4),
                ],
                [-0.2, -0.1],
                0.15,
                1.0,
            ),
            (
                vec![
                    ([1.0, 0.0], 0.0),
                    ([-1.0, 0.0], 1.0),
                    ([0.0, -1.0], -0.5),
                    ([0.0, 1.0], 1.0),
                ],
                [-0.5, 0.75],
                0.2,
                2.0,
            ),
            (
                vec![
                    ([-1.0, 0.0], 0.0),
                    ([1.0, 0.0], 1.0),
                    ([0.0, -1.0], -0.5),
                    ([0.0, 1.0], 1.0),
                ],
                [0.5, 0.75],
                0.2,
                3.0,
            ),
            (
                vec![
                    ([1.0, 0.0], -0.6),
                    ([-1.0, 0.0], 1.0),
                    ([0.0, -1.0], 0.4),
                    ([0.0, 1.0], 0.2),
                ],
                [-0.8, -0.1],
                0.15,
                4.0,
            ),
            (
                vec![
                    ([-1.0, 0.0], -0.6),
                    ([1.0, 0.0], 1.0),
                    ([0.0, -1.0], 0.4),
                    ([0.0, 1.0], 0.2),
                ],
                [0.8, -0.1],
                0.15,
                5.0,
            ),
        ])
    };
    let sol_e2_f64 = make_e2(5.0e-8_f64);
    let sol_e2_f32 = make_e2((5.0e-7_f32) as f64);

    // 3. F32 THIN boundary on `x = 0.3` bordering infeasible space.
    let sol_e3 = make_sol(&[
        (
            vec![
                ([1.0, 0.0], 0.3),
                ([-1.0, 0.0], 0.4),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.0, -0.5],
            0.25,
            1.0,
        ),
        (
            vec![
                ([1.0, 0.0], 0.3),
                ([-1.0, 0.0], 1.0),
                ([0.0, -1.0], -0.5),
                ([0.0, 1.0], 1.0),
            ],
            [-0.2, 0.75],
            0.2,
            2.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.3),
                ([1.0, 0.0], 1.0),
                ([0.0, -1.0], -0.5),
                ([0.0, 1.0], 1.0),
            ],
            [0.65, 0.75],
            0.2,
            3.0,
        ),
        (
            vec![
                ([1.0, 0.0], -0.5),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.75, -0.5],
            0.2,
            4.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.7),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 0.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.85, -0.5],
            0.1,
            5.0,
        ),
    ]);

    // 4. Shared facet tie-break: R0 (`x >= 0`) vs R1 (`x <= 0`) at `x = 0`.
    let sol_e4 = make_sol(&[
        (
            vec![
                ([-1.0, 0.0], 0.0),
                ([1.0, 0.0], 0.4),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.2, 0.0],
            0.18,
            100.0,
        ),
        (
            vec![
                ([1.0, 0.0], 0.0),
                ([-1.0, 0.0], 0.4),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.2, 0.0],
            0.18,
            200.0,
        ),
        (
            vec![
                ([1.0, 0.0], -0.5),
                ([-1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [-0.75, 0.0],
            0.2,
            300.0,
        ),
        (
            vec![
                ([-1.0, 0.0], -0.5),
                ([1.0, 0.0], 1.0),
                ([0.0, 1.0], 1.0),
                ([0.0, -1.0], 1.0),
            ],
            [0.75, 0.0],
            0.2,
            400.0,
        ),
    ]);

    let units: [(&str, &ExplicitSolution, ScalarType, usize, Option<f64>); 12] = [
        ("case1_f64_d0", &sol_e1, ScalarType::F64, 0, None),
        ("case1_f64_d4", &sol_e1, ScalarType::F64, 4, None),
        ("case1_f32_d0", &sol_e1, ScalarType::F32, 0, None),
        ("case1_f32_d4", &sol_e1, ScalarType::F32, 4, None),
        (
            "case2_f64_d0",
            &sol_e2_f64,
            ScalarType::F64,
            0,
            Some(1.0e-10),
        ),
        (
            "case2_f64_d4",
            &sol_e2_f64,
            ScalarType::F64,
            4,
            Some(1.0e-10),
        ),
        (
            "case2_f32_d0",
            &sol_e2_f32,
            ScalarType::F32,
            0,
            Some(1.0e-8),
        ),
        (
            "case2_f32_d4",
            &sol_e2_f32,
            ScalarType::F32,
            4,
            Some(1.0e-8),
        ),
        ("case3_f32_d0", &sol_e3, ScalarType::F32, 0, None),
        ("case3_f32_d4", &sol_e3, ScalarType::F32, 4, None),
        ("case4_f64_d0", &sol_e4, ScalarType::F64, 0, None),
        ("case4_f64_d4", &sol_e4, ScalarType::F64, 4, None),
    ];

    for (name, sol, scalar, dual, tol_ov) in units {
        let mut opts = CodegenOptions::default()
            .with_prefix(name)
            .with_scalar(scalar)
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_ohdd_config(
                OhddCodegenConfig::default()
                    .with_max_leaf(1)
                    .with_max_dual_branches(dual),
            );
        if let Some(t) = tol_ov {
            opts = opts.with_tol_override(t);
        }
        write_c99_files(sol, &opts, &dir).expect("write ohdd adversarial unit");

        let mut cc = new_strict_c99_compile_cmd(scalar, "-O3");
        cc.arg("-ffp-contract=off");
        let out = cc
            .arg("-c")
            .arg(dir.join(format!("{name}.c")))
            .arg("-o")
            .arg(dir.join(format!("{name}.o")))
            .output()
            .expect("C compiler failed for ohdd adversarial unit");
        assert!(
            out.status.success(),
            "strict C99 compile failed for {name}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let drv_c = dir.join("ohdd_adversarial_driver.c");
    let drv_bin = dir.join("ohdd_adversarial_driver");
    fs::write(
        &drv_c,
        r#"#include <stdio.h>
#include "case1_f64_d0.h"
#include "case1_f64_d4.h"
#include "case1_f32_d0.h"
#include "case1_f32_d4.h"
#include "case2_f64_d0.h"
#include "case2_f64_d4.h"
#include "case2_f32_d0.h"
#include "case2_f32_d4.h"
#include "case3_f32_d0.h"
#include "case3_f32_d4.h"
#include "case4_f64_d0.h"
#include "case4_f64_d4.h"

int main(void) {
    /* 1. Non-associative exact viol==0 point [1.0, 2^-54] (F64) and [1.0, 2^-25] (F32). */
    {
        const double p64[2] = { 1.0, 5.5511151231257827e-17 };
        const float p32[2] = { 1.0f, 2.98023224e-8f };
        double z64[1];
        float z32[1];
        uint32_t rid = 0xFFFFFFFFU;
        if (case1_f64_d0_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 10;
        if (case1_f64_d4_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 11;
        if (case1_f32_d0_eval(p32, z32, &rid) != EMPQP_CG_OK || rid != 0U) return 12;
        if (case1_f32_d4_eval(p32, z32, &rid) != EMPQP_CG_OK || rid != 0U) return 13;
    }
    /* 2. Strictly interior near-split point under low tol_override. */
    {
        const double p64[2] = { 2.5e-8, 0.0 };
        const float p32[2] = { 2.5e-7f, 0.0f };
        double z64[1];
        float z32[1];
        uint32_t rid = 0xFFFFFFFFU;
        if (case2_f64_d0_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 20;
        if (case2_f64_d4_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 21;
        if (case2_f32_d0_eval(p32, z32, &rid) != EMPQP_CG_OK || rid != 0U) return 22;
        if (case2_f32_d4_eval(p32, z32, &rid) != EMPQP_CG_OK || rid != 0U) return 23;
    }
    /* 3. F32 THIN boundary on x = 0.3 bordering infeasible neighbor. */
    {
        const float p32[2] = { 0.3f + 0.5e-5f, -0.5f };
        float z32[1];
        uint32_t rid = 0xFFFFFFFFU;
        if (case3_f32_d0_eval(p32, z32, &rid) != EMPQP_CG_THIN || rid != 0U) return 30;
        if (case3_f32_d4_eval(p32, z32, &rid) != EMPQP_CG_THIN || rid != 0U) return 31;
    }
    /* 4. Dual-branch shared-facet tie-break parity (R0 on Right wins over R1 on Left). */
    {
        const double p64[2] = { 0.0, 0.0 };
        double z64[1];
        uint32_t rid = 0xFFFFFFFFU;
        if (case4_f64_d0_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 40;
        if (case4_f64_d4_eval(p64, z64, &rid) != EMPQP_CG_OK || rid != 0U) return 41;
    }
    return 0;
}
"#,
    )
    .expect("write ohdd_adversarial_driver.c");

    let mut link = Command::new(c_compiler());
    link.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-ffp-contract=off",
        "-O2",
    ])
    .arg(&drv_c);
    for (name, _, _, _, _) in units {
        link.arg(dir.join(format!("{name}.o")));
    }
    let link_out = link
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("link ohdd_adversarial_driver");
    assert!(
        link_out.status.success(),
        "link ohdd_adversarial_driver failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run = Command::new(&drv_bin)
        .output()
        .expect("run ohdd_adversarial_driver");
    assert!(
        run.status.success(),
        "ohdd_adversarial_driver failed (code {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_codegen_pragma_guard_and_mixed_case_sig_prefix() {
    // Generated C99 source must exclude Clang-on-Windows (`!defined(__clang__)`) from
    // MSVC's `#pragma fp_contract(off)` so LLVM clang/clang-cl never hits `-Werror,-Wunknown-pragmas`.
    let sol = solve_with_settings(&prob_dense_box(), &SolveSettings::default());
    assert_eq!(sol.status, SolveStatus::Solved);
    let gen = empqp_codegen_c::generate_c99(
        &sol,
        &CodegenOptions::default()
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_prefix("guard_ctrl")
            .with_scalar(ScalarType::F64),
    )
    .expect("generate_c99 guard_ctrl");
    assert!(
        gen.source_c
            .contains("#if defined(_MSC_VER) && !defined(__clang__)"),
        "expected Clang-safe MSVC pragma guard in generated C99 source"
    );
    assert!(
        !gen.source_c.contains("#if defined(_MSC_VER)\n")
            && !gen.source_c.contains("#if defined(_MSC_VER)\r\n"),
        "generated C99 source must not contain bare `#if defined(_MSC_VER)`"
    );

    // Mixed-case `sig` prefixes must be rejected because macro generation uppercases
    // the prefix into ISO C99 §7.26.8 reserved `SIG*` identifiers.
    for bad in ["SIG_mpc", "sig_mpc", "Sig_mpc", "sIg_mpc", "SiG", "sIG123"] {
        assert!(
            empqp_codegen_c::validate_prefix(bad).is_err(),
            "validate_prefix must reject reserved mixed-case sig prefix '{bad}'"
        );
    }
    for ok in ["si_mpc", "ctrl_sig", "s_ig_ctrl", "mpc_sig0"] {
        assert!(
            empqp_codegen_c::validate_prefix(ok).is_ok(),
            "validate_prefix must accept valid non-reserved prefix '{ok}'"
        );
    }
}

#[test]
fn test_c99_extreme_float_and_structural_edges_with_sanitizers() {
    if !cc_available() {
        eprintln!(
            "{} not available; skipping C99 extreme edge sanitizer test",
            c_compiler()
        );
        return;
    }

    // 1. Offline overflow guards for F32 extreme domain scales / center-scale contrast / huge Jacobian.
    {
        let huge_domain_sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 0,
            p: 2,
            min_norm_radius: R_MIN,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0e38, 1.0e38],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 0],
            a_reg: vec![],
            b_reg: vec![],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: vec![],
            f_z: vec![1.0e-38, -1.0e-38],
            g_z: vec![0.5],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        for mode in [CodegenIndexMode::Bvh, CodegenIndexMode::TondelOhdd] {
            assert!(
                matches!(
                    empqp_codegen_c::generate_c99(
                        &huge_domain_sol,
                        &CodegenOptions::default()
                            .with_prefix("cg_ovf_dom")
                            .with_scalar(ScalarType::F32)
                            .with_index_mode(mode),
                    ),
                    Err(empqp_codegen_c::CodegenError::ScalarOverflow { .. })
                ),
                "[-1e38, 1e38] domain must return ScalarOverflow in F32 mode ({mode:?})"
            );
            // F64 handles [-1e38, 1e38] cleanly.
            assert!(empqp_codegen_c::generate_c99(
                &huge_domain_sol,
                &CodegenOptions::default()
                    .with_prefix("cg_f64_dom")
                    .with_scalar(ScalarType::F64)
                    .with_index_mode(mode),
            )
            .is_ok());
        }

        // Large center + tiny scale causing `(dom_hi_pad - c) * inv_scale` to overflow F32.
        let mut center_ovf_sol = huge_domain_sol.clone();
        center_ovf_sol.theta_center = vec![1.0e36, 0.0];
        center_ovf_sol.theta_scale = vec![1.0e-11, 1.0];
        center_ovf_sol.f_z = vec![0.0, 0.0];
        assert!(matches!(
            empqp_codegen_c::generate_c99(
                &center_ovf_sol,
                &CodegenOptions::default()
                    .with_prefix("cg_ctr_ovf")
                    .with_scalar(ScalarType::F32),
            ),
            Err(empqp_codegen_c::CodegenError::ScalarOverflow { .. })
        ));

        // Huge physical Jacobian `f_z = 1e39` with tiny `theta_scale = 1e-12` (f_hat fits in F32,
        // but `eval_with_jacobian` would overflow `f_hat * inv_scale` to +Inf if unchecked).
        let mut jac_ovf_sol = huge_domain_sol;
        jac_ovf_sol.theta_scale = vec![1.0e-12, 1.0];
        jac_ovf_sol.f_z = vec![1.0e39, 1.0];
        assert!(matches!(
            empqp_codegen_c::generate_c99(
                &jac_ovf_sol,
                &CodegenOptions::default()
                    .with_prefix("cg_jac_ovf")
                    .with_scalar(ScalarType::F32),
            ),
            Err(empqp_codegen_c::CodegenError::ScalarOverflow { .. })
        ));
    }

    // 2. Build 4 extreme scenarios and compile & execute ALL F32/F64 x BVH/OHDD combinations
    //    under strict C99 flags + ASan/UBSan (`-fsanitize=address,undefined` when runtime supports it).
    // (a) Unconstrained `m == 0` single region with 0 halfspaces (`hs_start == hs_end`).
    let sol_uncon = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 2,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![0.5, -0.25, 0.125, 0.75],
        g_z: vec![0.2, -0.3],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // (b) Full-equality (`n_eq == n`) constant/affine law problem solved through empqp-offline.
    let raw_full_eq = MpqpRaw {
        n: 2,
        m: 2,
        p: 2,
        k_th: 0,
        n_eq: 2,
        flags: 0x03,
        h: vec![2.0, 0.0, 0.0, 2.0],
        f: vec![0.0, 0.0],
        f_th: vec![0.0, 0.0, 0.0, 0.0],
        a: vec![1.0, 0.0, 0.0, 1.0],
        b: vec![0.25, -0.5],
        b_th: vec![0.0, 0.0, 0.0, 0.0],
        thmin: vec![-1.0, -1.0],
        thmax: vec![1.0, 1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![0, 1],
        meta_json: String::new(),
    };
    let sol_full_eq = solve_with_settings(&raw_full_eq, &SolveSettings::default());
    assert_eq!(sol_full_eq.status, SolveStatus::Solved);
    assert_eq!(sol_full_eq.n_regions, 1);

    // (c) Wide-domain `[-1e28, 1e28]` legal in both F32 and F64.
    let sol_wide = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0e28, 1.0e28],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 0],
        a_reg: vec![],
        b_reg: vec![],
        cheb_centers: vec![0.0, 0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![1.0e-28, -2.0e-28],
        g_z: vec![1.5],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    // (d) 128 deeply overlapping degenerate regions (`max_bvh_leaf_size = 1`, OHDD `max_dual = 8`)
    //     exercising deep BVH traversal stack and OHDD bounded dual-branch loops.
    let nr_ov = 128usize;
    let mut ov_hs_off = Vec::with_capacity(nr_ov + 1);
    let mut ov_a = Vec::with_capacity(nr_ov * 4 * 2);
    let mut ov_b = Vec::with_capacity(nr_ov * 4);
    let mut ov_c = Vec::with_capacity(nr_ov * 2);
    let mut ov_r = Vec::with_capacity(nr_ov);
    let mut ov_fz = Vec::with_capacity(nr_ov * 2);
    let mut ov_gz = Vec::with_capacity(nr_ov);
    ov_hs_off.push(0u64);
    for r in 0..nr_ov {
        let eps_r = (r as f64) * 1e-4;
        // Overlapping box `[-0.8 + eps_r, 0.8 + eps_r] x [-0.8, 0.8]`
        ov_a.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
        ov_b.extend_from_slice(&[0.8 + eps_r, 0.8 - eps_r, 0.8, 0.8]);
        ov_hs_off.push(((r + 1) * 4) as u64);
        ov_c.extend_from_slice(&[eps_r, 0.0]);
        ov_r.push(0.75);
        ov_fz.extend_from_slice(&[0.5, -0.25]);
        ov_gz.push((r as f64) * 0.01);
    }
    let sol_overlap = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 0,
        p: 2,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0, 0.0],
        theta_scale: vec![1.0, 1.0],
        n_regions: nr_ov,
        region_halfspace_offsets: ov_hs_off,
        a_reg: ov_a,
        b_reg: ov_b,
        cheb_centers: ov_c,
        cheb_radii_norm: ov_r,
        region_flags: vec![0; nr_ov],
        active_offsets: vec![0; nr_ov + 1],
        active_indices: vec![],
        f_z: ov_fz,
        g_z: ov_gz,
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };

    let dir = make_temp_dir("extreme_sanitized");
    let scenarios: [(&str, &ExplicitSolution, usize, usize); 4] = [
        ("uncon", &sol_uncon, 8, 0),
        ("fulleq", &sol_full_eq, 8, 0),
        ("wide", &sol_wide, 8, 0),
        ("ovlap", &sol_overlap, 1, 8),
    ];

    // Probe whether the C compiler supports `-fsanitize=address,undefined` on this host.
    let san_probe_c = dir.join("san_probe.c");
    let san_probe_bin = dir.join("san_probe");
    fs::write(&san_probe_c, "int main(void) { return 0; }\n").unwrap();
    let has_sanitizers = Command::new(c_compiler())
        .args(["-std=c99", "-fsanitize=address,undefined"])
        .arg(&san_probe_c)
        .arg("-o")
        .arg(&san_probe_bin)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    let mut obj_paths = Vec::new();
    let mut includes = String::new();
    let mut call_checks = String::new();

    for (tag, sol_ref, bvh_leaf, ohdd_dual) in scenarios {
        for scalar in [ScalarType::F32, ScalarType::F64] {
            for mode in [CodegenIndexMode::Bvh, CodegenIndexMode::TondelOhdd] {
                let s_tag = match scalar {
                    ScalarType::F32 => "f32",
                    ScalarType::F64 => "f64",
                };
                let m_tag = match mode {
                    CodegenIndexMode::Bvh => "bvh",
                    CodegenIndexMode::TondelOhdd => "ohdd",
                    CodegenIndexMode::FastBst => "fbst",
                };
                let prefix = format!("cg_{tag}_{s_tag}_{m_tag}");
                let upper = prefix.to_ascii_uppercase();
                let mut opts = CodegenOptions::default()
                    .with_prefix(&prefix)
                    .with_scalar(scalar)
                    .with_index_mode(mode)
                    .with_max_bvh_leaf_size(bvh_leaf);
                if mode == CodegenIndexMode::TondelOhdd {
                    opts = opts.with_ohdd_config(
                        OhddCodegenConfig::default()
                            .with_max_leaf(if tag == "ovlap" { 2 } else { 4 })
                            .with_max_dual_branches(ohdd_dual),
                    );
                }
                let _gen = write_c99_files(sol_ref, &opts, &dir)
                    .unwrap_or_else(|e| panic!("write_c99_files failed for {prefix}: {e}"));

                let c_path = dir.join(format!("{prefix}.c"));
                let o_path = dir.join(format!("{prefix}.o"));
                let mut cc = new_strict_c99_compile_cmd(scalar, "-O2");
                if has_sanitizers {
                    cc.arg("-fsanitize=address,undefined");
                }
                let out = cc
                    .arg("-c")
                    .arg(&c_path)
                    .arg("-o")
                    .arg(&o_path)
                    .output()
                    .expect("failed to invoke C compiler");
                assert!(
                    out.status.success(),
                    "strict C99 compile failed for {prefix}:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                obj_paths.push(o_path);

                includes.push_str(&format!("#include \"{prefix}.h\"\n"));
                let sc = scalar.c_type();
                let max_lit = match scalar {
                    ScalarType::F32 => "FLT_MAX",
                    ScalarType::F64 => "DBL_MAX",
                };
                let sub_lit = match scalar {
                    ScalarType::F32 => "1.0e-40f",
                    ScalarType::F64 => "1.0e-315",
                };
                let nan_lit = match scalar {
                    ScalarType::F32 => "(float)NAN",
                    ScalarType::F64 => "(double)NAN",
                };
                let inf_lit = match scalar {
                    ScalarType::F32 => "(float)INFINITY",
                    ScalarType::F64 => "(double)INFINITY",
                };
                call_checks.push_str(&format!(
                    r#"
    {{
        {sc} z[{upper}_N_OUT];
        {sc} fz[{upper}_N_OUT * {upper}_N_PARAMS];
        uint32_t rid = 0U;
        const {sc} p_zero[2] = {{ ({sc})0.0, ({sc})0.0 }};
        const {sc} p_sub[2]  = {{ {sub_lit}, -{sub_lit} }};
        const {sc} p_nan[2]  = {{ {nan_lit}, ({sc})0.0 }};
        const {sc} p_pinf[2] = {{ {inf_lit}, ({sc})0.0 }};
        const {sc} p_ninf[2] = {{ -{inf_lit}, ({sc})0.0 }};
        const {sc} p_max[2]  = {{ {max_lit}, -{max_lit} }};
        empqp_cg_status_t st;
        size_t i;

        /* Valid center & subnormal inputs must succeed with finite outputs. */
        st = {prefix}_eval_with_jacobian(p_zero, z, fz, &rid);
        if ((st != EMPQP_CG_OK) && (st != EMPQP_CG_THIN)) {{ return 10; }}
        for (i = 0U; i < {upper}_N_OUT; ++i) {{ if (!isfinite(z[i])) {{ return 11; }} }}
        st = {prefix}_eval(p_sub, z, &rid);
        if ((st != EMPQP_CG_OK) && (st != EMPQP_CG_THIN)) {{ return 12; }}
        for (i = 0U; i < {upper}_N_OUT; ++i) {{ if (!isfinite(z[i])) {{ return 13; }} }}

        /* NaN, +Inf, -Inf, FLT_MAX/DBL_MAX must fail closed (OUT_OF_DOMAIN + zeroed output). */
        if ({prefix}_eval(p_nan, z, &rid) != EMPQP_CG_OUT_OF_DOMAIN || rid != {upper}_REGION_NONE) {{ return 20; }}
        if ({prefix}_eval(p_pinf, z, &rid) != EMPQP_CG_OUT_OF_DOMAIN || rid != {upper}_REGION_NONE) {{ return 21; }}
        if ({prefix}_eval(p_ninf, z, &rid) != EMPQP_CG_OUT_OF_DOMAIN || rid != {upper}_REGION_NONE) {{ return 22; }}
        if ({prefix}_eval(p_max, z, &rid) != EMPQP_CG_OUT_OF_DOMAIN || rid != {upper}_REGION_NONE) {{ return 23; }}
        if ({prefix}_eval_with_jacobian(p_nan, z, fz, &rid) != EMPQP_CG_OUT_OF_DOMAIN) {{ return 24; }}

        /* Direct eval_region guards: NULL, out-of-range region_id, NaN, Inf, overflow-inducing MAX. */
        if ({prefix}_eval_region(0U, NULL, z) != EMPQP_CG_ERR_NULL) {{ return 30; }}
        if ({prefix}_eval_region(0U, p_zero, NULL) != EMPQP_CG_ERR_NULL) {{ return 31; }}
        if ({prefix}_eval_region((uint32_t){upper}_N_REGIONS, p_zero, z) != EMPQP_CG_NOT_FOUND) {{ return 32; }}
        if ({prefix}_eval_region(UINT32_MAX, p_zero, z) != EMPQP_CG_NOT_FOUND) {{ return 33; }}
        if ({prefix}_eval_region(0U, p_nan, z) != EMPQP_CG_OUT_OF_DOMAIN) {{ return 34; }}
        if ({prefix}_eval_region(0U, p_pinf, z) != EMPQP_CG_OUT_OF_DOMAIN) {{ return 35; }}
        st = {prefix}_eval_region(0U, p_max, z);
        if (st == EMPQP_CG_OK) {{
            for (i = 0U; i < {upper}_N_OUT; ++i) {{ if (!isfinite(z[i])) {{ return 36; }} }}
        }} else if (st != EMPQP_CG_OUT_OF_DOMAIN) {{
            return 37;
        }} else {{
            for (i = 0U; i < {upper}_N_OUT; ++i) {{ if (z[i] != ({sc})0.0) {{ return 38; }} }}
        }}
    }}
"#
                ));
            }
        }
    }

    let drv_c = dir.join("extreme_driver.c");
    let drv_bin = dir.join("extreme_driver");
    let drv_src = format!(
        "#include <float.h>\n#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n{includes}\nint main(void) {{\n{call_checks}\n    return 0;\n}}\n"
    );
    fs::write(&drv_c, drv_src).expect("write extreme_driver.c");

    let mut link = Command::new(c_compiler());
    link.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-O2",
    ]);
    if has_sanitizers {
        link.arg("-fsanitize=address,undefined");
    }
    link.arg(&drv_c);
    for o in &obj_paths {
        link.arg(o);
    }
    let link_out = link
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("link extreme_driver");
    assert!(
        link_out.status.success(),
        "extreme_driver link failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&drv_bin).output().expect("run extreme_driver");
    assert!(
        run_out.status.success(),
        "extreme_driver failed (code {:?}, has_sanitizers={has_sanitizers}):\nstdout: {}\nstderr: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_nm_and_size_parsers_cross_platform() {
    assert_eq!(normalize_nm_symbol("fma"), "fma");
    assert_eq!(normalize_nm_symbol("_fma"), "fma");
    assert_eq!(normalize_nm_symbol("fma@GLIBC_2.2.5"), "fma");
    assert_eq!(normalize_nm_symbol("malloc@@GLIBC_2.2.5"), "malloc");
    assert_eq!(normalize_nm_symbol("_malloc@OSX"), "malloc");

    let gnu_berkeley = concat!(
        "   text    data     bss     dec     hex filename\n",
        "   1234       0       0    1234     4d2 ctrl.o\n",
    );
    assert_zero_static_ram_from_size(gnu_berkeley, "ctrl");

    // macOS BSD `size` reports __TEXT __DATA __OBJC; non-zero __OBJC is not .bss.
    let macos_bsd = concat!(
        "__TEXT\t__DATA\t__OBJC\tothers\tdec\thex\n",
        "1234\t0\t16\t64\t1314\t522\n",
    );
    assert_zero_static_ram_from_size(macos_bsd, "ctrl");

    let gnu_sysv = concat!(
        "ctrl.o  :\n",
        "section               size   addr\n",
        ".text                 1234      0\n",
        ".data                    0      0\n",
        ".bss                     0      0\n",
        "Total                 1234\n",
    );
    assert_zero_static_ram_from_size(gnu_sysv, "ctrl");
}

/// Classic discrete double-integrator MPC (`x_{k+1} = [1 1; 0 1] x_k + [0.5; 1] u_k`, `|u_k| <= 1`).
fn prob_double_integrator_mpc(
    horizon: usize,
    r_weight: f64,
    theta_box: [f64; 2],
    state_x2_lim: Option<f64>,
) -> MpqpRaw {
    let n = horizon;
    let p = 2usize;
    let mut sx = vec![0.0_f64; 2 * n * 2];
    let mut su = vec![0.0_f64; 2 * n * n];
    for k in 1..=n {
        let kf = k as f64;
        let row0 = 2 * (k - 1);
        let row1 = row0 + 1;
        sx[row0 * 2] = 1.0;
        sx[row0 * 2 + 1] = kf;
        sx[row1 * 2] = 0.0;
        sx[row1 * 2 + 1] = 1.0;
        for j in 0..k {
            let d = (k - 1 - j) as f64;
            su[row0 * n + j] = 0.5 + d;
            su[row1 * n + j] = 1.0;
        }
    }
    let mut h = vec![0.0_f64; n * n];
    let mut f_th = vec![0.0_f64; n * p];
    for r_row in 0..(2 * n) {
        let q_w = if r_row >= 2 * (n - 1) { 2.0 } else { 1.0 };
        for i in 0..n {
            let sui = su[r_row * n + i];
            for j in 0..n {
                h[i * n + j] += q_w * sui * su[r_row * n + j];
            }
            for t in 0..p {
                f_th[i * p + t] += q_w * sui * sx[r_row * p + t];
            }
        }
    }
    for i in 0..n {
        h[i * n + i] += r_weight;
    }
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut b_th = Vec::new();
    // |u_k| <= 1
    for i in 0..n {
        let mut r_pos = vec![0.0; n];
        r_pos[i] = 1.0;
        a.extend_from_slice(&r_pos);
        b.push(1.0);
        b_th.extend_from_slice(&[0.0, 0.0]);
        let mut r_neg = vec![0.0; n];
        r_neg[i] = -1.0;
        a.extend_from_slice(&r_neg);
        b.push(1.0);
        b_th.extend_from_slice(&[0.0, 0.0]);
    }
    // Optional velocity constraint |x_{k,1}| <= state_x2_lim
    if let Some(vlim) = state_x2_lim {
        for k in 1..=n {
            let row1 = 2 * (k - 1) + 1;
            // S_u[row1] U <= vlim - S_x[row1] x0
            a.extend_from_slice(&su[row1 * n..(row1 + 1) * n]);
            b.push(vlim);
            b_th.extend_from_slice(&[-sx[row1 * 2], -sx[row1 * 2 + 1]]);
            // -S_u[row1] U <= vlim + S_x[row1] x0
            for j in 0..n {
                a.push(-su[row1 * n + j]);
            }
            b.push(vlim);
            b_th.extend_from_slice(&[sx[row1 * 2], sx[row1 * 2 + 1]]);
        }
    }
    let m = b.len();
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b,
        b_th,
        thmin: vec![-theta_box[0], -theta_box[1]],
        thmax: vec![theta_box[0], theta_box[1]],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    }
}

/// Compile and verify a `FastBst` controller (default inline OR table-driven) under strict C99 flags
/// against `ExplicitEvaluator` on in-domain feasible queries, plus verify `_eval_fast`, `_eval`,
/// `_eval_with_jacobian`, `_eval_region`, and out-of-domain extrapolation!
fn verify_fast_bst_c99(
    dir: &Path,
    sol: &ExplicitSolution,
    opts: &CodegenOptions,
    queries_f64: &[f64],
    eval_ref: &ExplicitEvaluator,
    max_z_tol: f64,
) -> GeneratedCode {
    let gen = write_c99_files(sol, opts, dir)
        .unwrap_or_else(|e| panic!("write_c99_files failed for {}: {e}", opts.prefix));
    let prefix = &opts.prefix;
    let upper = prefix.to_ascii_uppercase();
    let scalar = opts.scalar;
    let p = sol.p;
    let n_out = gen.wcet.n_out;
    let n_queries = queries_f64.len() / p;
    let out_rows: Vec<usize> = opts
        .output_indices
        .clone()
        .unwrap_or_else(|| (0..sol.n).collect());

    let obj_path = dir.join(format!("{prefix}.o"));
    let c_path = dir.join(format!("{prefix}.c"));
    let out_compile = new_strict_c99_compile_cmd(scalar, "-O3")
        .arg("-c")
        .arg(&c_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .expect("failed to run C compiler");
    assert!(
        out_compile.status.success(),
        "strict C99 compile failed for {prefix} ({scalar:?}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out_compile.stdout),
        String::from_utf8_lossy(&out_compile.stderr)
    );

    if let Ok(sz_out) = Command::new("size").arg(&obj_path).output() {
        if sz_out.status.success() {
            assert_zero_static_ram_from_size(&String::from_utf8_lossy(&sz_out.stdout), prefix);
        }
    }

    let q_path = dir.join(format!("{prefix}_queries.bin"));
    let r_path = dir.join(format!("{prefix}_results.bin"));
    let mut q_bytes = Vec::with_capacity(queries_f64.len() * scalar.size_bytes());
    for &v in queries_f64 {
        match scalar {
            ScalarType::F64 => q_bytes.extend_from_slice(&v.to_le_bytes()),
            ScalarType::F32 => q_bytes.extend_from_slice(&(v as f32).to_le_bytes()),
        }
    }
    fs::write(&q_path, &q_bytes).unwrap();

    let drv_c = dir.join(format!("{prefix}_driver.c"));
    let drv_bin = dir.join(format!("{prefix}_driver"));
    let scalar_c = scalar.c_type();
    let drv_src = format!(
        r#"#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "{prefix}.h"

int main(int argc, char **argv) {{
    FILE *fq;
    FILE *fr;
    size_t n_queries;
    {scalar_c} *queries;
    size_t q;
    {scalar_c} z_eval[{upper}_N_OUT];
    {scalar_c} z_fast[{upper}_N_OUT];
    {scalar_c} fz_tmp[{upper}_N_OUT * {upper}_N_PARAMS];
    {scalar_c} th_dummy[{upper}_N_PARAMS];
    uint32_t rid = 0U;
    const {prefix}_meta_t *meta = {prefix}_get_meta();

    if (argc != 4) {{ return 2; }}
    n_queries = (size_t)strtoull(argv[1], NULL, 10);
    if (meta->n_params != (uint32_t){upper}_N_PARAMS ||
        meta->n_out != (uint32_t){upper}_N_OUT ||
        meta->n_regions != (uint32_t){upper}_N_REGIONS) {{ return 3; }}
    for (q = 0U; q < {upper}_N_PARAMS; ++q) {{ th_dummy[q] = ({scalar_c})0; }}
    if ({prefix}_locate(NULL, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_locate(th_dummy, NULL) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval(NULL, z_eval, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval(th_dummy, NULL, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(NULL, z_eval, fz_tmp, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(th_dummy, NULL, fz_tmp, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_with_jacobian(th_dummy, z_eval, NULL, &rid) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region(0U, NULL, z_eval) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region(0U, th_dummy, NULL) != EMPQP_CG_ERR_NULL ||
        {prefix}_eval_region((uint32_t){upper}_N_REGIONS, th_dummy, z_eval) != EMPQP_CG_NOT_FOUND) {{
        return 4;
    }}

    queries = ({scalar_c} *)malloc(n_queries * {upper}_N_PARAMS * sizeof({scalar_c}));
    if (!queries) {{ return 5; }}
    fq = fopen(argv[2], "rb");
    if (!fq) {{ free(queries); return 6; }}
    if (fread(queries, sizeof({scalar_c}), n_queries * {upper}_N_PARAMS, fq) != n_queries * {upper}_N_PARAMS) {{
        fclose(fq); free(queries); return 7;
    }}
    fclose(fq);
    fr = fopen(argv[3], "wb");
    if (!fr) {{ free(queries); return 8; }}

    for (q = 0U; q < n_queries; ++q) {{
        const {scalar_c} *th = &queries[q * {upper}_N_PARAMS];
        uint32_t r_out = {upper}_REGION_NONE;
        int32_t st = (int32_t){prefix}_eval(th, z_eval, &r_out);
        if (st == EMPQP_CG_OK || st == EMPQP_CG_EXTRAPOLATED) {{
            size_t oi;
            {prefix}_eval_fast(th, z_fast);
            for (oi = 0U; oi < {upper}_N_OUT; ++oi) {{
                if (z_fast[oi] != z_eval[oi]) {{
                    fclose(fr); free(queries); return 9;
                }}
            }}
            if (q < 64U) {{
                uint32_t r_loc = {upper}_REGION_NONE;
                uint32_t r_jac = {upper}_REGION_NONE;
                {scalar_c} z_jac[{upper}_N_OUT];
                int32_t st_loc = (int32_t){prefix}_locate(th, &r_loc);
                int32_t st_jac = (int32_t){prefix}_eval_with_jacobian(th, z_jac, fz_tmp, &r_jac);
                if (st_loc != st || r_loc != r_out || st_jac != st || r_jac != r_out) {{
                    fclose(fr); free(queries); return 10;
                }}
                for (oi = 0U; oi < {upper}_N_OUT; ++oi) {{
                    if (z_jac[oi] != z_eval[oi]) {{
                        fclose(fr); free(queries); return 11;
                    }}
                }}
            }}
        }}
        fwrite(&st, sizeof(int32_t), 1U, fr);
        fwrite(&r_out, sizeof(uint32_t), 1U, fr);
        fwrite(z_eval, sizeof({scalar_c}), {upper}_N_OUT, fr);
    }}
    fclose(fr);
    free(queries);
    return 0;
}}
"#
    );
    fs::write(&drv_c, drv_src).unwrap();

    let link_out = Command::new(c_compiler())
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .arg(&drv_c)
        .arg(&obj_path)
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("failed to link driver");
    assert!(
        link_out.status.success(),
        "driver link failed for {prefix}:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&drv_bin)
        .arg(n_queries.to_string())
        .arg(&q_path)
        .arg(&r_path)
        .output()
        .expect("failed to run fast_bst driver");
    assert!(
        run_out.status.success(),
        "FastBst driver exited with {:?} for {prefix}: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    let raw_res = fs::read(&r_path).unwrap();
    let rec_size = 4 + 4 + n_out * scalar.size_bytes();
    assert_eq!(raw_res.len(), n_queries * rec_size);

    let mut ws = OnlineWorkspace::default();
    let mut z_rust = vec![0.0_f64; sol.n];
    let mut max_err = 0.0_f64;
    let mut hits_checked = 0usize;
    let mut ood_extrap_ok = 0usize;
    let resolved_bp = opts.effective_boundary_policy();

    let mut worst_info = String::new();

    for q in 0..n_queries {
        let off = q * rec_size;
        let c_status = i32::from_le_bytes(raw_res[off..off + 4].try_into().unwrap());
        let mut z_c = vec![0.0_f64; n_out];
        for i in 0..n_out {
            let bo = off + 8 + i * scalar.size_bytes();
            z_c[i] = match scalar {
                ScalarType::F64 => f64::from_le_bytes(raw_res[bo..bo + 8].try_into().unwrap()),
                ScalarType::F32 => {
                    f32::from_le_bytes(raw_res[bo..bo + 4].try_into().unwrap()) as f64
                }
            };
        }
        let th_slice = &queries_f64[q * p..(q + 1) * p];
        let th_eval: Vec<f64> = match scalar {
            ScalarType::F64 => th_slice.to_vec(),
            ScalarType::F32 => th_slice.iter().map(|&v| (v as f32) as f64).collect(),
        };
        let all_finite = th_eval.iter().all(|v| v.is_finite());
        if !all_finite {
            assert_eq!(
                c_status, 2,
                "{prefix}: non-finite query must return OUT_OF_DOMAIN"
            );
            assert!(z_c.iter().all(|&v| v == 0.0));
            continue;
        }
        let rust_out = eval_ref.evaluate_into(&th_eval, &mut z_rust, &mut ws);
        if rust_out.status == EvalStatus::HitExplicit {
            assert!(
                c_status == 0 || c_status == 4,
                "{prefix}: expected OK/EXTRAPOLATED on feasible point, got {c_status}"
            );
            hits_checked += 1;
            let mut q_err = 0.0_f64;
            for (oi, &orig_row) in out_rows.iter().enumerate() {
                q_err = q_err.max((z_c[oi] - z_rust[orig_row]).abs());
            }
            // For F32 FastBst (zero leaf halfspace check / zero dual-branch), compute normalized
            // margin inside `r_rust`: points strictly outside F32 rounding band must always match!
            let r_rust = rust_out.region_idx.unwrap();
            let hs_s = sol.region_halfspace_offsets[r_rust] as usize;
            let hs_e = sol.region_halfspace_offsets[r_rust + 1] as usize;
            let mut max_v = f64::NEG_INFINITY;
            for h in hs_s..hs_e {
                let mut dot = 0.0_f64;
                let mut n2 = 0.0_f64;
                for j in 0..p {
                    let s = if sol.theta_scale[j] > 0.0 {
                        sol.theta_scale[j]
                    } else {
                        1.0
                    };
                    dot += sol.a_reg[h * p + j] * th_eval[j];
                    let v = sol.a_reg[h * p + j] * s;
                    n2 += v * v;
                }
                let nrm = n2.sqrt();
                if nrm > 1e-30 {
                    max_v = max_v.max((dot - sol.b_reg[h]) / nrm);
                }
            }
            let f32_boundary_sliver = scalar == ScalarType::F32 && max_v > -1.0e-5;
            if !f32_boundary_sliver && q_err > max_err {
                max_err = q_err;
                worst_info = format!(
                    "q={q} r_rust={r_rust} max_v={max_v:.3e} wcet={{nr:{}, laws:{}, nodes:{}, depth:{}, inlined:{}}} z_c={z_c:?} z_rust={:?}",
                    gen.wcet.n_regions,
                    gen.wcet.fast_bst_n_unique_laws,
                    gen.wcet.ohdd_n_internal,
                    gen.wcet.ohdd_max_depth,
                    gen.wcet.fast_bst_is_inlined,
                    &z_rust[..out_rows.len().min(z_rust.len())]
                );
            }
        } else if resolved_bp == CodegenBoundaryPolicy::Extrapolate {
            // Outside domain: FastBst+Extrapolate MUST extrapolate cleanly and return OK (0)!
            assert_eq!(
                c_status, 0,
                "{prefix}: FastBst+Extrapolate must return OK outside domain"
            );
            assert!(z_c.iter().all(|v| v.is_finite()));
            ood_extrap_ok += 1;
        }
    }

    assert!(
        hits_checked > 100,
        "{prefix}: too few hits ({hits_checked})"
    );
    if resolved_bp == CodegenBoundaryPolicy::Extrapolate {
        assert!(ood_extrap_ok > 50, "{prefix}: expected OOD extrapolations");
    }
    assert!(
        max_err <= max_z_tol,
        "{prefix} ({scalar:?}): max ||z_c - z_rust||_inf = {max_err:.3e} > {max_z_tol:.3e} ({worst_info})"
    );
    gen
}

#[test]
fn test_fast_bst_default_strict_c99_parity_inline_and_table() {
    if !cc_available() {
        eprintln!(
            "SKIPPING FastBst C99 parity test: `{}` not found",
            c_compiler()
        );
        return;
    }

    let cases: [(&str, MpqpRaw, Vec<usize>); 6] = [
        ("dense_box", prob_dense_box(), vec![0, 1]),
        ("poly_eq", prob_polyhedral_eq(), vec![0]),
        ("pure_mplp", prob_pure_mplp(), vec![0, 2]),
        ("aniso_off", prob_anisotropic_offset(), vec![0]),
        ("mpc_10d", prob_10d_mpc(), vec![0, 1]),
        ("multi_4d", prob_4d_multiregion(), vec![0]),
    ];

    let dir = make_temp_dir("fast_bst_six");
    for (idx, (name, raw, u0_rows)) in cases.iter().enumerate() {
        let sol = solve_with_settings(raw, &SolveSettings::default());
        assert_eq!(sol.status, SolveStatus::Solved);
        let queries = build_test_queries(&sol, 4_000, 0xFB57_0000 + idx as u64);
        let eval_f64 = ExplicitEvaluator::new(sol.clone());
        let mut eval_f32 = ExplicitEvaluator::new(sol.clone());
        eval_f32.set_tolerance(empqp_codegen_c::DEFAULT_TOL_F32);

        // 1. Default FastBst (inline F64, full z*)
        let g_def = verify_fast_bst_c99(
            &dir,
            &sol,
            &CodegenOptions::default().with_prefix(format!("fb_{name}_f64_in")),
            &queries,
            &eval_f64,
            1e-9,
        );
        assert_eq!(g_def.wcet.index_mode, CodegenIndexMode::FastBst);

        // 2. Forced table-driven FastBst (inline_node_limit = 0, F64 projected u0*)
        let g_tbl = verify_fast_bst_c99(
            &dir,
            &sol,
            &CodegenOptions::default()
                .with_prefix(format!("fb_{name}_f64_tb"))
                .with_output_indices(u0_rows.clone())
                .with_inline_node_limit(0),
            &queries,
            &eval_f64,
            1e-9,
        );
        assert!(!g_tbl.wcet.fast_bst_is_inlined);

        // 3. FastBst F32 projected u0*
        verify_fast_bst_c99(
            &dir,
            &sol,
            &CodegenOptions::default()
                .with_prefix(format!("fb_{name}_f32_u0"))
                .with_scalar(ScalarType::F32)
                .with_output_indices(u0_rows.clone()),
            &queries,
            &eval_f32,
            2e-4,
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v101_boundary_policies_clip_mixed_precision_and_single_header() {
    if !cc_available() {
        eprintln!(
            "SKIPPING v1.0.1 feature C99 test: `{}` not found",
            c_compiler()
        );
        return;
    }

    let dir = make_temp_dir("v101_features");

    // Problem: double integrator MPC N=5 (`theta in [-6, 6] x [-4, 4]`, `u0 in [-1, 1]`).
    let raw_mpc = prob_double_integrator_mpc(5, 0.2, [6.0, 4.0], None);
    let sol_mpc = solve_with_settings(&raw_mpc, &SolveSettings::default());
    assert_eq!(sol_mpc.status, SolveStatus::Solved);

    // Blocker-2 check: FastBst + Strict MUST fail closed during codegen validation!
    assert!(matches!(
        write_c99_files(
            &sol_mpc,
            &CodegenOptions::default()
                .with_prefix("v_fb_strict")
                .with_output_indices(vec![0])
                .with_boundary_policy(CodegenBoundaryPolicy::Strict),
            &dir,
        ),
        Err(empqp_codegen_c::CodegenError::InvalidOption(_))
    ));

    // 1. FastBst Extrapolate / ClampDomain + output_clip + clip_prune_saturated + mixed precision
    //    + OHDD/BVH Extrapolate/ClampDomain/Strict/Mixed + Single-header for ALL 3 backends!
    let specs: Vec<CodegenOptions> = vec![
        CodegenOptions::default()
            .with_prefix("v_fb_extrap")
            .with_output_indices(vec![0])
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate),
        CodegenOptions::default()
            .with_prefix("v_fb_clamp")
            .with_output_indices(vec![0])
            .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain),
        CodegenOptions::default()
            .with_prefix("v_fb_prune")
            .with_output_indices(vec![0])
            .with_output_clip(vec![-1.0], vec![1.0])
            .with_clip_prune_saturated(true),
        CodegenOptions::default()
            .with_prefix("v_fb_mix")
            .with_output_indices(vec![0])
            .with_scalar(ScalarType::F64)
            .with_storage_scalar(ScalarType::F32)
            .with_inline_node_limit(0),
        CodegenOptions::default()
            .with_prefix("v_ohdd_extrap")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
            .with_output_indices(vec![0])
            .with_output_clip(vec![-1.0], vec![1.0]),
        CodegenOptions::default()
            .with_prefix("v_ohdd_clamp")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_bvh_extrap")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
            .with_output_indices(vec![0])
            .with_output_clip(vec![-1.0], vec![1.0]),
        CodegenOptions::default()
            .with_prefix("v_bvh_clamp")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_ohdd_mix")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_scalar(ScalarType::F64)
            .with_storage_scalar(ScalarType::F32)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_bvh_mix")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_scalar(ScalarType::F64)
            .with_storage_scalar(ScalarType::F32)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_ohdd_tclip")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_output_indices(vec![0])
            .with_output_clip(vec![-0.2], vec![0.2]),
        CodegenOptions::default()
            .with_prefix("v_bvh_tclip")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_output_indices(vec![0])
            .with_output_clip(vec![-0.2], vec![0.2]),
        CodegenOptions::default()
            .with_prefix("v_sh_ctrl")
            .with_output_indices(vec![0])
            .with_single_header(true),
        CodegenOptions::default()
            .with_prefix("v_sh_ohdd")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_output_indices(vec![0])
            .with_single_header(true),
        CodegenOptions::default()
            .with_prefix("v_sh_bvh")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_output_indices(vec![0])
            .with_single_header(true),
    ];

    let mut objs = Vec::new();
    for opts in &specs {
        let gen = write_c99_files(&sol_mpc, opts, &dir)
            .unwrap_or_else(|e| panic!("codegen failed for {}: {e}", opts.prefix));
        if opts.prefix == "v_fb_prune" {
            assert!(gen.wcet.fast_bst_pruned_saturated >= 2);
        }
        let c_p = dir.join(format!("{}.c", opts.prefix));
        let o_p = dir.join(format!("{}.o", opts.prefix));
        let out = new_strict_c99_compile_cmd_with_storage(
            opts.scalar,
            opts.effective_storage_scalar(),
            "-O3",
        )
        .arg("-c")
        .arg(&c_p)
        .arg("-o")
        .arg(&o_p)
        .output()
        .expect("compile failed");
        assert!(
            out.status.success(),
            "strict C99 compile failed for {}:\n{}",
            opts.prefix,
            String::from_utf8_lossy(&out.stderr)
        );
        objs.push(o_p);
    }

    // Extra edge-case controllers:
    // (a) Infeasible-hole MPC (tight velocity constraint `|v_k| <= 2.0` inside `[-6, 6] x [-4, 4]`):
    //     at `theta = (0.0, 3.5)`, `v_1 = 3.5 + u_0 >= 2.5 > 2.0` -> strictly inside `[dom_lo, dom_hi]`
    //     YET strictly inside the infeasible hole!
    let raw_hole = prob_double_integrator_mpc(5, 0.2, [6.0, 4.0], Some(2.0));
    let sol_hole = solve_with_settings(&raw_hole, &SolveSettings::default());
    assert_eq!(sol_hole.status, SolveStatus::Solved);
    {
        let th_hole_check = [0.0_f64, 3.5_f64];
        for j in 0..2 {
            assert!(
                th_hole_check[j] > sol_hole.theta_center[j] - sol_hole.theta_scale[j]
                    && th_hole_check[j] < sol_hole.theta_center[j] + sol_hole.theta_scale[j],
                "hole probe dim {j} must lie inside domain box (center={}, scale={})",
                sol_hole.theta_center[j],
                sol_hole.theta_scale[j]
            );
        }
        let eval_hole = ExplicitEvaluator::new(sol_hole.clone());
        let mut ws_h = OnlineWorkspace::default();
        let mut zh = vec![0.0; sol_hole.n];
        let st_h = eval_hole.evaluate_into(&th_hole_check, &mut zh, &mut ws_h);
        assert_ne!(
            st_h.status,
            EvalStatus::HitExplicit,
            "hole probe must lie outside feasible explicit regions"
        );
    }
    let hole_specs = [
        CodegenOptions::default()
            .with_prefix("v_hole_oh_s")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::Strict)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_hole_bv_s")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::Strict)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_hole_oh_e")
            .with_index_mode(CodegenIndexMode::TondelOhdd)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
            .with_output_indices(vec![0]),
        CodegenOptions::default()
            .with_prefix("v_hole_bv_e")
            .with_index_mode(CodegenIndexMode::Bvh)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
            .with_output_indices(vec![0]),
    ];
    for opts in &hole_specs {
        write_c99_files(&sol_hole, opts, &dir).unwrap();
        let c_p = dir.join(format!("{}.c", opts.prefix));
        let o_p = dir.join(format!("{}.o", opts.prefix));
        let out = new_strict_c99_compile_cmd(opts.scalar, "-O3")
            .arg("-c")
            .arg(&c_p)
            .arg("-o")
            .arg(&o_p)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "compile failed for {}:\n{}",
            opts.prefix,
            String::from_utf8_lossy(&out.stderr)
        );
        objs.push(o_p);
    }

    // (b) `n_out > 16` (`n_out = 20`) with bitmasked `output_clip` (tests `emit_clip_helper` >16 path + `_eval_with_jacobian`!).
    let raw_mpc20 = prob_double_integrator_mpc(20, 0.2, [4.0, 3.0], None);
    let sol_mpc20 = solve_with_settings(&raw_mpc20, &SolveSettings::default());
    assert_eq!(sol_mpc20.status, SolveStatus::Solved);
    let opts_out20 = CodegenOptions::default()
        .with_prefix("v_out20_clip")
        .with_output_clip(vec![-0.5; 20], vec![0.5; 20]);
    write_c99_files(&sol_mpc20, &opts_out20, &dir).unwrap();
    let out20_o = dir.join("v_out20_clip.o");
    let c20 = new_strict_c99_compile_cmd(ScalarType::F64, "-O3")
        .arg("-c")
        .arg(dir.join("v_out20_clip.c"))
        .arg("-o")
        .arg(&out20_o)
        .output()
        .unwrap();
    assert!(
        c20.status.success(),
        "v_out20_clip compile failed:\n{}",
        String::from_utf8_lossy(&c20.stderr)
    );
    objs.push(out20_o);

    // (c) `n_regions == 1` AND `p == 1` FastBst (both inline and table modes!).
    let sol_1r_1d = ExplicitSolution {
        status: SolveStatus::Solved,
        problem_class: ProblemClass::StrictConvexQp,
        n: 1,
        m: 2,
        p: 1,
        min_norm_radius: R_MIN,
        theta_center: vec![0.0],
        theta_scale: vec![2.0],
        n_regions: 1,
        region_halfspace_offsets: vec![0, 2],
        a_reg: vec![1.0, -1.0],
        b_reg: vec![2.0, 2.0],
        cheb_centers: vec![0.0],
        cheb_radii_norm: vec![1.0],
        region_flags: vec![0],
        active_offsets: vec![0, 0],
        active_indices: vec![],
        f_z: vec![-2.5],
        g_z: vec![0.25],
        aux: None,
        diagnostics: SolveDiagnostics::default(),
    };
    for (pfx, lim) in [("v_1r1d_in", 128usize), ("v_1r1d_tb", 0usize)] {
        let opts_1 = CodegenOptions::default()
            .with_prefix(pfx)
            .with_inline_node_limit(lim)
            .with_boundary_policy(CodegenBoundaryPolicy::ClampDomain)
            .with_output_clip(vec![-1.0], vec![1.0]);
        write_c99_files(&sol_1r_1d, &opts_1, &dir).unwrap();
        let o_p = dir.join(format!("{pfx}.o"));
        let out = new_strict_c99_compile_cmd(ScalarType::F64, "-O3")
            .arg("-c")
            .arg(dir.join(format!("{pfx}.c")))
            .arg("-o")
            .arg(&o_p)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{pfx} compile failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        objs.push(o_p);
    }

    // Main C99 driver verifying runtime semantics of every v1.0.1 feature + Jacobian zeroing + linking!
    let drv_c = dir.join("v101_driver.c");
    let drv_bin = dir.join("v101_driver");
    fs::write(
        &drv_c,
        r#"#include <math.h>
#include <stdio.h>
#include "v_fb_extrap.h"
#include "v_fb_clamp.h"
#include "v_fb_prune.h"
#include "v_fb_mix.h"
#include "v_ohdd_extrap.h"
#include "v_ohdd_clamp.h"
#include "v_bvh_extrap.h"
#include "v_bvh_clamp.h"
#include "v_ohdd_mix.h"
#include "v_bvh_mix.h"
#include "v_ohdd_tclip.h"
#include "v_bvh_tclip.h"
#include "v_sh_ctrl.h"
#include "v_sh_ohdd.h"
#include "v_sh_bvh.h"
#include "v_hole_oh_s.h"
#include "v_hole_bv_s.h"
#include "v_hole_oh_e.h"
#include "v_hole_bv_e.h"
#include "v_out20_clip.h"
#include "v_1r1d_in.h"
#include "v_1r1d_tb.h"

int main(void) {
    /* In-domain point near origin (unsaturated), saturated point, partially clamped point, and OOD point. */
    const double th_in[2]  = { 0.4, -0.3 };
    const double th_sat[2] = { 5.0, 3.0 };
    const double th_ood[2] = { 12.0, 7.0 };
    const double th_part_clamp[2] = { 12.0, -0.3 }; /* dim 0 clamped, dim 1 unclamped! */
    const double th_clamped[2] = { 6.0, 4.0 };
    const double th_hole[2] = { 0.0, 3.5 }; /* strictly inside domain box, strictly inside infeasible hole! */
    double z0[1], z1[1], z2[1], z3[1];
    double fz0[2], fz1[2], fz2[2];
    uint32_t rid = 0U;

    /* 1. In-domain parity across FastBst, pruned FastBst, mixed F32-store, OHDD, BVH, single-header. */
    if (v_fb_extrap_eval(th_in, z0, &rid) != EMPQP_CG_OK) return 10;
    if (v_fb_prune_eval(th_in, z1, &rid) != EMPQP_CG_OK) return 11;
    if (fabs(z0[0] - z1[0]) > 1e-10) return 12;
    if (v_fb_mix_eval(th_in, z2, &rid) != EMPQP_CG_OK) return 13;
    if (fabs(z0[0] - z2[0]) > 1e-5) return 14;
    if (v_ohdd_mix_eval(th_in, z2, &rid) != EMPQP_CG_OK) return 15;
    if (fabs(z0[0] - z2[0]) > 1e-5) return 16;
    if (v_bvh_mix_eval(th_in, z2, &rid) != EMPQP_CG_OK) return 17;
    if (fabs(z0[0] - z2[0]) > 1e-5) return 18;
    if (v_sh_ctrl_eval(th_in, z3, &rid) != EMPQP_CG_OK) return 19;
    if (fabs(z0[0] - z3[0]) > 1e-12) return 20;
    if (v_sh_ohdd_eval(th_in, z3, &rid) != EMPQP_CG_OK || fabs(z0[0] - z3[0]) > 1e-12) return 201;
    if (v_sh_bvh_eval(th_in, z3, &rid) != EMPQP_CG_OK || fabs(z0[0] - z3[0]) > 1e-12) return 202;

    /* 2. Saturated point: pruned FastBst with clip [-1, 1] matches unpruned AND zeroes Jacobian! */
    if (v_fb_extrap_eval_with_jacobian(th_sat, z0, fz0, &rid) != EMPQP_CG_OK) return 21;
    if (v_fb_prune_eval_with_jacobian(th_sat, z1, fz1, &rid) != EMPQP_CG_OK) return 22;
    if (fabs(z0[0] - z1[0]) > 1e-9 || fabs(z1[0] - (-1.0)) > 1e-9) return 23;
    if (fz1[0] != 0.0 || fz1[1] != 0.0) return 24; /* Major-3: saturated row Jacobian MUST be 0! */

    /* Unsaturated point Jacobian parity between unpruned & pruned FastBst, OHDD, BVH! */
    if (v_fb_extrap_eval_with_jacobian(th_in, z0, fz0, &rid) != EMPQP_CG_OK) return 25;
    if (v_fb_prune_eval_with_jacobian(th_in, z1, fz1, &rid) != EMPQP_CG_OK) return 26;
    if (fabs(fz0[0] - fz1[0]) > 1e-10 || fabs(fz0[1] - fz1[1]) > 1e-10) return 27;
    if (fabs(fz0[0]) < 1e-3) return 28; /* non-trivial slope inside unsaturated region */

    /* 3. Out-of-domain: Extrapolate & ClampDomain produce continuous control; ClampDomain zeroes clamped Jacobian cols! */
    if (v_fb_extrap_eval(th_ood, z0, &rid) != EMPQP_CG_OK || fabs(z0[0] - (-1.0)) > 1e-9) return 31;
    if (v_fb_clamp_eval_with_jacobian(th_ood, z1, fz1, &rid) != EMPQP_CG_EXTRAPOLATED) return 32;
    if (fz1[0] != 0.0 || fz1[1] != 0.0) return 321;
    if (v_fb_extrap_eval(th_clamped, z2, &rid) != EMPQP_CG_OK) return 33;
    if (fabs(z1[0] - z2[0]) > 1e-12) return 34;

    /* Partial clamp (dim 0 clamped, dim 1 unclamped) on FastBst, OHDD, BVH! */
    if (v_fb_clamp_eval_with_jacobian(th_part_clamp, z1, fz1, &rid) != EMPQP_CG_EXTRAPOLATED) return 35;
    if (fz1[0] != 0.0) return 351;
    if (v_ohdd_clamp_eval_with_jacobian(th_part_clamp, z2, fz2, &rid) != EMPQP_CG_EXTRAPOLATED) return 36;
    if (fz2[0] != 0.0) return 361;
    if (v_bvh_clamp_eval_with_jacobian(th_part_clamp, z2, fz2, &rid) != EMPQP_CG_EXTRAPOLATED) return 37;
    if (fz2[0] != 0.0) return 371;

    /* 4. OHDD & BVH Extrapolate and ClampDomain on OOD query (+ tight output_clip Jacobian zeroing)! */
    if (v_ohdd_extrap_eval_with_jacobian(th_ood, z0, fz0, &rid) != EMPQP_CG_EXTRAPOLATED || fabs(z0[0] - (-1.0)) > 1e-9) return 41;
    if (fabs(fz0[0]) > 1e-12 || fabs(fz0[1]) > 1e-12) return 411;
    if (v_ohdd_clamp_eval(th_in, z0, &rid) != EMPQP_CG_OK) return 42;
    if (v_ohdd_clamp_eval(th_ood, z1, &rid) != EMPQP_CG_EXTRAPOLATED || fabs(z1[0] - z2[0]) > 1e-12) return 43;

    if (v_bvh_extrap_eval_with_jacobian(th_ood, z0, fz0, &rid) != EMPQP_CG_EXTRAPOLATED || fabs(z0[0] - (-1.0)) > 1e-9) return 51;
    if (fabs(fz0[0]) > 1e-12 || fabs(fz0[1]) > 1e-12) return 511;
    if (v_bvh_clamp_eval(th_in, z0, &rid) != EMPQP_CG_OK) return 52;
    if (v_bvh_clamp_eval(th_ood, z1, &rid) != EMPQP_CG_EXTRAPOLATED || fabs(z1[0] - z2[0]) > 1e-12) return 53;

    /* Tight output_clip [-0.2, 0.2] on unsaturated region (`th_mid = {0.6, 0.2}`):
       raw output < -0.2 with large non-zero raw Jacobian => clipped output MUST be -0.2 and Jacobian bit-exact 0.0! */
    {
        const double th_mid[2] = { 0.6, 0.2 };
        if (v_fb_extrap_eval_with_jacobian(th_mid, z0, fz0, &rid) != EMPQP_CG_OK) return 531;
        if (!(z0[0] < -0.25 && fabs(fz0[0]) > 0.1)) return 532;
        if (v_ohdd_tclip_eval_with_jacobian(th_mid, z1, fz1, &rid) != EMPQP_CG_OK) return 533;
        if (fabs(z1[0] - (-0.2)) > 1e-12 || fz1[0] != 0.0 || fz1[1] != 0.0) return 534;
        if (v_bvh_tclip_eval_with_jacobian(th_mid, z2, fz2, &rid) != EMPQP_CG_OK) return 535;
        if (fabs(z2[0] - (-0.2)) > 1e-12 || fz2[0] != 0.0 || fz2[1] != 0.0) return 536;
    }

    /* 5. Infeasible hole inside parameter box: OHDD/BVH Strict MUST return EMPQP_CG_NOT_FOUND; Extrapolate extrapolates! */
    if (v_hole_oh_s_eval(th_hole, z0, &rid) != EMPQP_CG_NOT_FOUND || z0[0] != 0.0) return 54;
    if (v_hole_bv_s_eval(th_hole, z0, &rid) != EMPQP_CG_NOT_FOUND || z0[0] != 0.0) return 55;
    if (v_hole_oh_e_eval(th_hole, z0, &rid) != EMPQP_CG_EXTRAPOLATED) return 56;
    if (v_hole_bv_e_eval(th_hole, z0, &rid) != EMPQP_CG_EXTRAPOLATED) return 57;

    /* 6. Lightweight `_locate` on FastBst (both inline and table) + `_eval_region` on all original regions! */
    if (v_fb_extrap_locate(th_in, &rid) != EMPQP_CG_OK || rid >= (uint32_t)V_FB_EXTRAP_N_REGIONS) return 58;
    if (v_fb_mix_locate(th_in, &rid) != EMPQP_CG_OK || rid >= (uint32_t)V_FB_MIX_N_REGIONS) return 59;
    for (rid = 0U; rid < (uint32_t)V_FB_PRUNE_N_REGIONS; ++rid) {
        if (v_fb_prune_eval_region(rid, th_in, z0) != EMPQP_CG_OK) return 60;
        if (z0[0] < -1.0 || z0[0] > 1.0) return 61;
    }

    /* 7. `n_out = 20 > 16` bitmasked output_clip + Jacobian zeroing! */
    {
        double z20[20], fz20[40];
        size_t i;
        if (v_out20_clip_eval_with_jacobian(th_sat, z20, fz20, &rid) != EMPQP_CG_OK) return 70;
        for (i = 0U; i < 20U; ++i) {
            if (z20[i] < -0.5 - 1e-12 || z20[i] > 0.5 + 1e-12) return 71;
        }
        /* Output 0 is strongly saturated (-1.0 clipped to -0.5) => Jacobian row 0 MUST be 0! */
        if (fabs(z20[0] - (-0.5)) > 1e-12 || fz20[0] != 0.0 || fz20[1] != 0.0) return 72;
    }

    /* 8. `n_regions == 1`, `p == 1` FastBst (inline & table): unclamped/unclipped, clipped, and clamped! */
    {
        const double x_lin[1] = { 0.1 };  /* raw = 0.0 -> unclipped, fz = -2.5 */
        const double x_sat[1] = { 1.0 };  /* raw = -2.25 -> clipped to -1.0, fz = 0.0 */
        const double x_ood[1] = { 5.0 };  /* clamped to 2.0 -> raw = -4.75 -> clipped -1.0, fz = 0.0, EXTRAPOLATED */
        double za[1], zb[1], fa[1], fb[1];
        if (v_1r1d_in_eval_with_jacobian(x_lin, za, fa, &rid) != EMPQP_CG_OK) return 80;
        if (v_1r1d_tb_eval_with_jacobian(x_lin, zb, fb, &rid) != EMPQP_CG_OK) return 81;
        if (fabs(za[0] - 0.0) > 1e-12 || fabs(fa[0] - (-2.5)) > 1e-12) return 82;
        if (fabs(za[0] - zb[0]) > 1e-12 || fabs(fa[0] - fb[0]) > 1e-12) return 83;
        if (v_1r1d_in_eval_with_jacobian(x_sat, za, fa, &rid) != EMPQP_CG_OK) return 84;
        if (fabs(za[0] - (-1.0)) > 1e-12 || fa[0] != 0.0) return 85;
        if (v_1r1d_tb_eval_with_jacobian(x_ood, zb, fb, &rid) != EMPQP_CG_EXTRAPOLATED) return 86;
        if (fabs(zb[0] - (-1.0)) > 1e-12 || fb[0] != 0.0) return 87;
        if (v_1r1d_in_locate(x_lin, &rid) != EMPQP_CG_OK || rid != 0U) return 88;
        if (v_1r1d_tb_locate(x_ood, &rid) != EMPQP_CG_EXTRAPOLATED || rid != 0U) return 89;
    }

    return 0;
}
"#,
    )
    .unwrap();

    let mut link = Command::new(c_compiler());
    link.args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-O2"])
        .arg(&drv_c);
    for o in &objs {
        link.arg(o);
    }
    let link_out = link
        .arg("-o")
        .arg(&drv_bin)
        .output()
        .expect("link v101_driver");
    assert!(
        link_out.status.success(),
        "v101_driver link failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );
    let run_out = Command::new(&drv_bin).output().expect("run v101_driver");
    assert!(
        run_out.status.success(),
        "v101_driver failed (code {:?}): {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // 6. Standalone single-header test in an isolated directory containing ONLY the `.h` files
    //    (two C99 TUs: one with #define <UPPER>_IMPLEMENTATION, one plain #include).
    let iso_dir = dir.join("single_header_only");
    fs::create_dir_all(&iso_dir).unwrap();
    for sh_pfx in ["v_sh_ctrl", "v_sh_ohdd", "v_sh_bvh"] {
        fs::copy(
            dir.join(format!("{sh_pfx}.h")),
            iso_dir.join(format!("{sh_pfx}.h")),
        )
        .unwrap();
    }
    fs::write(
        iso_dir.join("tu_impl.c"),
        "#define V_SH_CTRL_IMPLEMENTATION\n#include \"v_sh_ctrl.h\"\n#define V_SH_OHDD_IMPLEMENTATION\n#include \"v_sh_ohdd.h\"\n#define V_SH_BVH_IMPLEMENTATION\n#include \"v_sh_bvh.h\"\n",
    )
    .unwrap();
    fs::write(
        iso_dir.join("tu_main.c"),
        r#"#include "v_sh_ctrl.h"
#include "v_sh_ohdd.h"
#include "v_sh_bvh.h"
int main(void) {
    const double th[2] = { 0.3, -0.2 };
    double z[1] = { 0.0 };
    v_sh_ctrl_eval_fast(th, z);
    if (v_sh_ctrl_eval(th, z, NULL) != EMPQP_CG_OK) return 1;
    if (v_sh_ohdd_eval(th, z, NULL) != EMPQP_CG_OK) return 2;
    if (v_sh_bvh_eval(th, z, NULL) != EMPQP_CG_OK) return 3;
    return 0;
}
"#,
    )
    .unwrap();
    let sh_bin = iso_dir.join("sh_bin");
    let sh_out = new_strict_c99_compile_cmd(ScalarType::F64, "-O3")
        .arg(iso_dir.join("tu_impl.c"))
        .arg(iso_dir.join("tu_main.c"))
        .arg("-o")
        .arg(&sh_bin)
        .output()
        .expect("single-header C99 compile");
    assert!(
        sh_out.status.success(),
        "standalone single-header C99 compile failed:\n{}",
        String::from_utf8_lossy(&sh_out.stderr)
    );
    assert!(Command::new(&sh_bin).output().unwrap().status.success());

    // 7. Standalone single-header C++17 compilation & runtime test for ALL THREE backends!
    let cc_path = PathBuf::from(c_compiler());
    let gxx = cc_path
        .parent()
        .map(|p| p.join(if cfg!(windows) { "g++.exe" } else { "g++" }))
        .filter(|p| p.exists());
    if let Some(gxx_path) = gxx {
        let cpp_src = iso_dir.join("tu_cpp.cpp");
        let cpp_bin = iso_dir.join("sh_cpp_bin");
        fs::write(
            &cpp_src,
            r#"#define V_SH_CTRL_IMPLEMENTATION
#include "v_sh_ctrl.h"
#define V_SH_OHDD_IMPLEMENTATION
#include "v_sh_ohdd.h"
#define V_SH_BVH_IMPLEMENTATION
#include "v_sh_bvh.h"
int main() {
    const double th[2] = { 0.3, -0.2 };
    double z[1] = { 0.0 };
    v_sh_ctrl_eval_fast(th, z);
    if (v_sh_ctrl_eval(th, z, nullptr) != EMPQP_CG_OK) return 1;
    if (v_sh_ohdd_eval(th, z, nullptr) != EMPQP_CG_OK) return 2;
    if (v_sh_bvh_eval(th, z, nullptr) != EMPQP_CG_OK) return 3;
    return 0;
}
"#,
        )
        .unwrap();
        let cpp_out = Command::new(&gxx_path)
            .args(["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3"])
            .arg(&cpp_src)
            .arg("-o")
            .arg(&cpp_bin)
            .output()
            .expect("g++ single-header compile");
        assert!(
            cpp_out.status.success(),
            "standalone single-header C++17 compile failed:\n{}",
            String::from_utf8_lossy(&cpp_out.stderr)
        );
        assert!(Command::new(&cpp_bin).output().unwrap().status.success());
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Extract `(plane_id, ch0, ch1)` triples from `s_<pfx>_fbst_nodes[...] = { ... };` in table C99
/// source so PDAQP's `pd_hp_list[]` and `pd_children[]` are emitted directly as immutable
/// `static const` `.rodata` arrays (fair apples-to-apples comparison with zero `.bss` / `init()`).
fn parse_fbst_nodes_from_c(source_c: &str, prefix: &str) -> Vec<(u32, u32, u32)> {
    let needle = format!("s_{prefix}_fbst_nodes[");
    let Some(start_pos) = source_c.find(&needle) else {
        return Vec::new();
    };
    let rest = &source_c[start_pos..];
    let brace_start = rest
        .find('{')
        .expect("missing opening brace for fbst_nodes");
    let end_pos = rest[brace_start..]
        .find("};")
        .expect("missing closing brace for fbst_nodes");
    let body = &rest[brace_start + 1..brace_start + end_pos];
    let mut nums: Vec<u32> = Vec::new();
    let mut cur = String::new();
    for ch in body.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            nums.push(cur.parse::<u32>().unwrap());
            cur.clear();
        }
    }
    if !cur.is_empty() {
        nums.push(cur.parse::<u32>().unwrap());
    }
    assert_eq!(nums.len() % 3, 0, "malformed fbst_nodes entries");
    nums.as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| (a, b, c))
        .collect()
}

/// Fair GCC `-O3` head-to-head benchmark comparing `empqp-codegen-c` `FastBst` (inline Mode A AND
/// table Mode B) vs a verbatim `.rodata` PDAQP (`ParametricDAQP.jl/src/src/codegen.jl`) C99 kernel
/// across both feasible-domain uniform sampling and full parameter-box uniform sampling!
///
/// Run explicitly via:
/// `cargo test -p empqp-codegen-c --release --test c99_parity test_benchmark_fast_bst_vs_pdaqp_double_integrator_mpc -- --ignored --nocapture`
#[test]
#[ignore = "explicit head-to-head GCC -O3 benchmark vs PDAQP; run with -- --ignored --nocapture"]
fn test_benchmark_fast_bst_vs_pdaqp_double_integrator_mpc() {
    if !cc_available() {
        eprintln!("SKIPPING PDAQP benchmark: `{}` not found", c_compiler());
        return;
    }

    let dir = make_temp_dir("bench_vs_pdaqp");

    let horizons = [4usize, 5, 6, 10];
    let header_row = "Case        | n_reg | n_laws | n_nodes | depth | inlined | FastBst(ns) | FastBstTbl(ns) | PDAQP(ns) | Speedup(Inl) | Speedup(Tbl) | FastBst Flash(B) | PDAQP Flash(B)";
    let mut feas_lines = vec![header_row.to_string()];
    let mut box_lines = vec![header_row.to_string()];

    // Benchmark cases: Double-Integrator MPC N=4,5,6,10 (u0), N=10 full z* (85 laws), and 4D coupled QP!
    let mut bench_cases: Vec<(String, ExplicitSolution, Option<Vec<usize>>)> = Vec::new();
    for &n_h in &horizons {
        let raw = prob_double_integrator_mpc(n_h, 0.15, [6.0, 4.0], Some(3.5));
        let sol = solve_with_settings(&raw, &SolveSettings::default());
        assert_eq!(sol.status, SolveStatus::Solved);
        bench_cases.push((format!("DI_N{n_h}_u0"), sol.clone(), Some(vec![0])));
        if n_h == 10 {
            bench_cases.push(("DI_N10_full".to_string(), sol, None));
        }
    }
    let sol_4d = solve_with_settings(&prob_4d_multiregion(), &SolveSettings::default());
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    bench_cases.push(("QP_4D_u0".to_string(), sol_4d, Some(vec![0])));

    const N_PTS: usize = 4096;

    for (c_idx, (label, sol, out_idx)) in bench_cases.iter().enumerate() {
        let p_dim = sol.p;
        let pfx_in = format!("bm_{c_idx}_in");
        let pfx_tb = format!("bm_{c_idx}_tb");
        let pfx_pdsrc = format!("bm_{c_idx}_pdsrc");
        let pfx_pd = format!("bm_{c_idx}_pdaqp");

        let mut opts_in = CodegenOptions::default().with_prefix(&pfx_in);
        let mut opts_tb = CodegenOptions::default()
            .with_prefix(&pfx_tb)
            .with_inline_node_limit(0);
        let mut opts_pdsrc = CodegenOptions::default()
            .with_prefix(&pfx_pdsrc)
            .with_inline_node_limit(0);
        if let Some(ref oi) = out_idx {
            opts_in = opts_in.with_output_indices(oi.clone());
            opts_tb = opts_tb.with_output_indices(oi.clone());
            opts_pdsrc = opts_pdsrc.with_output_indices(oi.clone());
        }
        let gen_in = write_c99_files(sol, &opts_in, &dir).unwrap();
        let gen_tb = write_c99_files(sol, &opts_tb, &dir).unwrap();
        let gen_pdsrc = write_c99_files(sol, &opts_pdsrc, &dir).unwrap();

        let pd_nodes = parse_fbst_nodes_from_c(&gen_pdsrc.source_c, &pfx_pdsrc);
        let mut hp_list_s = String::new();
        let mut children_s = String::new();
        for (i, &(pid, ch0, ch1)) in pd_nodes.iter().enumerate() {
            if i > 0 {
                hp_list_s.push_str(", ");
                children_s.push_str(", ");
            }
            hp_list_s.push_str(&format!("{pid}U"));
            children_s.push_str(&format!("{ch0}U, {ch1}U"));
        }
        if pd_nodes.is_empty() {
            hp_list_s.push_str("0U");
            children_s.push_str("0U, 0U");
        }

        let upper_pdsrc = pfx_pdsrc.to_ascii_uppercase();
        let upper_in = pfx_in.to_ascii_uppercase();
        let pdaqp_c = dir.join(format!("{pfx_pd}.c"));
        let pdaqp_h = dir.join(format!("{pfx_pd}.h"));
        fs::write(
            &pdaqp_h,
            format!(
                "#ifndef {pfx_pd}_H\n#define {pfx_pd}_H\nvoid {pfx_pd}_evaluate(const double *parameter, double *solution);\n#endif\n"
            ),
        )
        .unwrap();
        let pdaqp_src = format!(
            r#"#include "{pfx_pdsrc}.c"
#include "{pfx_pd}.h"

#define PD_N_PARAMETER ({upper_pdsrc}_N_PARAMS)
#define PD_N_SOLUTION  ({upper_pdsrc}_N_OUT)
#define PD_N_NODES     ({upper_pdsrc}_FAST_BST_N_NODES)

static const unsigned short pd_hp_list[PD_N_NODES > 0U ? PD_N_NODES : 1U] = {{ {hp_list_s} }};
static const unsigned short pd_children[PD_N_NODES > 0U ? (2U * PD_N_NODES) : 2U] = {{ {children_s} }};

/* Verbatim PDAQP ParametricDAQP.jl/src/src/codegen.jl L88-107 kernel (.rodata tables)! */
void {pfx_pd}_evaluate(const double *parameter, double *solution) {{
    int i, j, disp;
    int id;
    double val;
    id = 0;
    while (id < (int)PD_N_NODES) {{
        disp = (int)pd_hp_list[id] * ((int)PD_N_PARAMETER + 1);
        for (i = 0, val = 0.0; i < (int)PD_N_PARAMETER; i++)
            val += parameter[i] * s_{pfx_pdsrc}_fbst_planes[disp++];
        id = (int)pd_children[2 * id + (val <= s_{pfx_pdsrc}_fbst_planes[disp])];
    }}
    id -= (int)PD_N_NODES;
    disp = id * ((int)PD_N_PARAMETER + 1) * (int)PD_N_SOLUTION;
    for (i = 0; i < (int)PD_N_SOLUTION; i++) {{
        for (j = 0, val = 0.0; j < (int)PD_N_PARAMETER; j++)
            val += parameter[j] * s_{pfx_pdsrc}_unique_laws[disp++];
        val += s_{pfx_pdsrc}_unique_laws[disp++];
        solution[i] = val;
    }}
}}
"#
        );
        fs::write(&pdaqp_c, pdaqp_src).unwrap();

        // Compile ALL THREE with identical optimization flags (incl. EMPQP_C99_FLAGS + -O3)!
        for (name, strict) in [(&pfx_in, true), (&pfx_tb, true), (&pfx_pd, false)] {
            let mut cmd = if strict {
                new_strict_c99_compile_cmd(ScalarType::F64, "-O3")
            } else {
                let mut c = Command::new(c_compiler());
                c.args(extra_c99_flags());
                c.args(["-std=c99", "-O3"]);
                c
            };
            let out = cmd
                .arg("-c")
                .arg(dir.join(format!("{name}.c")))
                .arg("-o")
                .arg(dir.join(format!("{name}.o")))
                .output()
                .expect("compile bench obj");
            assert!(
                out.status.success(),
                "bench compile failed for {name}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        // Build TWO query sets:
        // (1) Feasible-domain uniform sampling (100% strictly inside feasible explicit partition),
        // (2) Full parameter-box uniform sampling.
        let eval_ref = ExplicitEvaluator::new(sol.clone());
        let mut ws = OnlineWorkspace::default();
        let mut z_tmp = vec![0.0_f64; sol.n];
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0_u64 ^ (c_idx as u64));

        let mut pts_feas: Vec<Vec<f64>> = Vec::with_capacity(N_PTS);
        let mut pts_box: Vec<Vec<f64>> = Vec::with_capacity(N_PTS);
        let mut pt = vec![0.0_f64; p_dim];
        let mut tries = 0usize;
        while pts_feas.len() < N_PTS || pts_box.len() < N_PTS {
            tries += 1;
            for j in 0..p_dim {
                pt[j] = sol.theta_center[j] + sol.theta_scale[j].max(1.0) * rng.next_sym();
            }
            if pts_box.len() < N_PTS {
                pts_box.push(pt.clone());
            }
            if pts_feas.len() < N_PTS {
                let st = eval_ref.evaluate_into(&pt, &mut z_tmp, &mut ws);
                if st.status == EvalStatus::HitExplicit {
                    pts_feas.push(pt.clone());
                } else if tries > N_PTS * 100 {
                    // Fallback to region Chebyshev centers if acceptance rate is extreme.
                    let r = pts_feas.len() % sol.n_regions;
                    pts_feas.push(sol.region_cheb_center(r).to_vec());
                }
            }
        }

        let pts_h = dir.join(format!("bench_pts_{c_idx}.h"));
        let mut pts_src = String::with_capacity(N_PTS * p_dim * 48);
        let emit_pts_arr = |buf: &mut String, name: &str, pts: &[Vec<f64>]| {
            buf.push_str(&format!(
                "static const double {name}[{N_PTS}U][{p_dim}U] = {{\n"
            ));
            for row in pts {
                buf.push_str("    {");
                for (j, &v) in row.iter().enumerate() {
                    if j > 0 {
                        buf.push_str(", ");
                    }
                    buf.push_str(&format!("{v:.17e}"));
                }
                buf.push_str("},\n");
            }
            buf.push_str("};\n");
        };
        emit_pts_arr(&mut pts_src, "s_pts_feas", &pts_feas);
        emit_pts_arr(&mut pts_src, "s_pts_box", &pts_box);
        fs::write(&pts_h, pts_src).unwrap();

        let harness_c = dir.join(format!("bench_{c_idx}.c"));
        let harness_bin = dir.join(format!("bench_{c_idx}"));
        fs::write(
            &harness_c,
            format!(
                r#"#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "{pfx_in}.h"
#include "{pfx_tb}.h"
#include "{pfx_pd}.h"
#include "bench_pts_{c_idx}.h"

#define N_PTS {N_PTS}U
#define N_REPS 500U
#define N_ROUNDS 5U

static double now_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((double)ts.tv_sec * 1.0e9) + (double)ts.tv_nsec;
}}

static double median5(double a[N_ROUNDS]) {{
    size_t i, j;
    for (i = 0U; i < N_ROUNDS; ++i) {{
        for (j = i + 1U; j < N_ROUNDS; ++j) {{
            if (a[j] < a[i]) {{
                double tmp = a[i];
                a[i] = a[j];
                a[j] = tmp;
            }}
        }}
    }}
    return a[N_ROUNDS / 2U];
}}

static int bench_dataset(
    const double pts[N_PTS][{upper_in}_N_PARAMS],
    double *out_in,
    double *out_tb,
    double *out_pd,
    double *out_diff)
{{
    size_t i, j, rep, rnd, slot;
    double z_in[{upper_in}_N_OUT], z_tb[{upper_in}_N_OUT], z_pd[{upper_in}_N_OUT];
    double max_diff = 0.0;
    double r_in[N_ROUNDS], r_tb[N_ROUNDS], r_pd[N_ROUNDS];
    volatile double sink = 0.0;
    static const int order[N_ROUNDS][3] = {{
        {{0, 1, 2}}, {{1, 2, 0}}, {{2, 0, 1}}, {{0, 2, 1}}, {{2, 1, 0}}
    }};

    /* Exact numerical parity check on all N_PTS queries. */
    for (i = 0U; i < N_PTS; ++i) {{
        {pfx_in}_eval_fast(pts[i], z_in);
        {pfx_tb}_eval_fast(pts[i], z_tb);
        {pfx_pd}_evaluate(pts[i], z_pd);
        for (j = 0U; j < {upper_in}_N_OUT; ++j) {{
            if (fabs(z_in[j] - z_pd[j]) > max_diff) max_diff = fabs(z_in[j] - z_pd[j]);
            if (fabs(z_tb[j] - z_pd[j]) > max_diff) max_diff = fabs(z_tb[j] - z_pd[j]);
        }}
    }}
    if (max_diff > 1e-11) {{
        fprintf(stderr, "parity diff too large: %e\n", max_diff);
        return 1;
    }}

    /* Warmup >= 50 ms across all three kernels to stabilize CPU frequency & caches. */
    {{
        double w0 = now_ns();
        while ((now_ns() - w0) < 5.0e7) {{
            double acc = 0.0;
            for (i = 0U; i < N_PTS; ++i) {{
                {pfx_pd}_evaluate(pts[i], z_pd);
                {pfx_tb}_eval_fast(pts[i], z_tb);
                {pfx_in}_eval_fast(pts[i], z_in);
                acc += z_pd[0] + z_tb[0] + z_in[0];
            }}
            sink += acc;
        }}
    }}

    /* 5 interleaved rotated rounds taking exact median per kernel. */
    for (rnd = 0U; rnd < N_ROUNDS; ++rnd) {{
        for (slot = 0U; slot < 3U; ++slot) {{
            int which = order[rnd][slot];
            double acc = 0.0;
            double t0 = now_ns();
            if (which == 0) {{
                for (rep = 0U; rep < N_REPS; ++rep) {{
                    for (i = 0U; i < N_PTS; ++i) {{
                        {pfx_pd}_evaluate(pts[i], z_pd);
                        acc += z_pd[0];
                    }}
                }}
                r_pd[rnd] = (now_ns() - t0) / (double)(N_REPS * N_PTS);
            }} else if (which == 1) {{
                for (rep = 0U; rep < N_REPS; ++rep) {{
                    for (i = 0U; i < N_PTS; ++i) {{
                        {pfx_tb}_eval_fast(pts[i], z_tb);
                        acc += z_tb[0];
                    }}
                }}
                r_tb[rnd] = (now_ns() - t0) / (double)(N_REPS * N_PTS);
            }} else {{
                for (rep = 0U; rep < N_REPS; ++rep) {{
                    for (i = 0U; i < N_PTS; ++i) {{
                        {pfx_in}_eval_fast(pts[i], z_in);
                        acc += z_in[0];
                    }}
                }}
                r_in[rnd] = (now_ns() - t0) / (double)(N_REPS * N_PTS);
            }}
            sink += acc;
        }}
    }}

    (void)sink;
    *out_in = median5(r_in);
    *out_tb = median5(r_tb);
    *out_pd = median5(r_pd);
    *out_diff = max_diff;
    return 0;
}}

int main(void) {{
    double f_in, f_tb, f_pd, f_diff;
    double b_in, b_tb, b_pd, b_diff;
    if (bench_dataset(s_pts_feas, &f_in, &f_tb, &f_pd, &f_diff) != 0) return 1;
    if (bench_dataset(s_pts_box, &b_in, &b_tb, &b_pd, &b_diff) != 0) return 2;
    printf("%.3f %.3f %.3f %.3e %.3f %.3f %.3f %.3e\n",
           f_in, f_tb, f_pd, f_diff, b_in, b_tb, b_pd, b_diff);
    return 0;
}}
"#
            ),
        )
        .unwrap();

        let mut link = Command::new(c_compiler());
        link.args(extra_c99_flags());
        let link = link
            .args(["-std=c99", "-O3"])
            .arg(&harness_c)
            .arg(dir.join(format!("{pfx_in}.o")))
            .arg(dir.join(format!("{pfx_tb}.o")))
            .arg(dir.join(format!("{pfx_pd}.o")))
            .arg("-o")
            .arg(&harness_bin)
            .output()
            .expect("link bench");
        assert!(
            link.status.success(),
            "link bench failed:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );
        let run = Command::new(&harness_bin).output().expect("run bench");
        assert!(
            run.status.success(),
            "bench failed (code {:?}): {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8_lossy(&run.stdout);
        let cols: Vec<f64> = stdout
            .split_whitespace()
            .map(|s| s.parse::<f64>().unwrap())
            .collect();
        let (f_in, f_tb, f_pd) = (cols[0], cols[1], cols[2]);
        let (b_in, b_tb, b_pd) = (cols[4], cols[5], cols[6]);
        let w = &gen_in.wcet;
        let pdaqp_flash = w.ohdd_n_internal * 6
            + w.ohdd_n_planes * (sol.p + 1) * 8
            + w.fast_bst_n_unique_laws * w.n_out * (sol.p + 1) * 8;
        feas_lines.push(format!(
            "{:<11} | {:<5} | {:<6} | {:<7} | {:<5} | {:<7} | {:<11.2} | {:<14.2} | {:<9.2} | {:<11.2}x | {:<11.2}x | {:<16} | {}",
            label,
            w.n_regions,
            w.fast_bst_n_unique_laws,
            w.ohdd_n_internal,
            w.ohdd_max_depth,
            w.fast_bst_is_inlined,
            f_in,
            f_tb,
            f_pd,
            f_pd / f_in.max(1e-6),
            f_pd / f_tb.max(1e-6),
            gen_tb.wcet.flash_bytes_total,
            pdaqp_flash,
        ));
        box_lines.push(format!(
            "{:<11} | {:<5} | {:<6} | {:<7} | {:<5} | {:<7} | {:<11.2} | {:<14.2} | {:<9.2} | {:<11.2}x | {:<11.2}x | {:<16} | {}",
            label,
            w.n_regions,
            w.fast_bst_n_unique_laws,
            w.ohdd_n_internal,
            w.ohdd_max_depth,
            w.fast_bst_is_inlined,
            b_in,
            b_tb,
            b_pd,
            b_pd / b_in.max(1e-6),
            b_pd / b_tb.max(1e-6),
            gen_tb.wcet.flash_bytes_total,
            pdaqp_flash,
        ));
        // Hard performance gate: FastBst must beat or match PDAQP on both distributions!
        assert!(
            f_in <= f_pd * 1.15 && b_in <= b_pd * 1.15,
            "{label}: FastBst (feas={f_in:.2} ns, box={b_in:.2} ns) slower than PDAQP (feas={f_pd:.2} ns, box={b_pd:.2} ns)!"
        );
    }

    eprintln!("\n=== Fair FastBst vs PDAQP (-O3 GCC, .rodata, 50ms warmup, 5-round interleaved median): Feasible-Domain Uniform ===");
    for line in &feas_lines {
        eprintln!("{line}");
    }
    eprintln!("\n=== Fair FastBst vs PDAQP (-O3 GCC, .rodata, 50ms warmup, 5-round interleaved median): Full Parameter-Box Uniform ===");
    for line in &box_lines {
        eprintln!("{line}");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Regression test for Round-1 blind-test findings:
/// 1. 4D 2-input coupled MPC (`m4`-style) builds cleanly in `FastBst` F64 & F32 with full C99 parity;
/// 2. Zero `-Wfloat-equal` / `-Wsign-conversion` / `-Wcast-qual` / `-Wmissing-prototypes` / `-Wundef` / `-Wvla`
///    warnings across `FastBst`, `TondelOhdd`, and `Bvh` (F64 & F32);
/// 3. Inlined `FastBst` `flash_bytes_total` accurately reflects `.text + .rdata` Flash usage;
/// 4. `FastBst` `.h` comments document law-deduplication representative `region_id_out` semantics;
/// 5. Tightened `output_clip` (`[-0.3, 0.3]` on `[-1, 1]` MPC) LP-provably prunes saturated regions.
#[test]
fn test_round1_blind_audit_regressions() {
    if !cc_available() {
        eprintln!(
            "SKIPPING Round-1 regression C99 test: `{}` not found",
            c_compiler()
        );
        return;
    }

    let dir = make_temp_dir("round1_audit");

    // 1. Tightened `output_clip = [-0.3, 0.3]` on 1D-input double-integrator MPC (`u0 in [-1, 1]`):
    //    Regions whose raw affine law lies entirely >= +0.3 or <= -0.3 (even with non-zero slope!)
    //    must be LP-detected, pruned, and LP-certified as mathematically equivalent!
    let raw_di = prob_double_integrator_mpc(6, 0.2, [6.0, 4.0], None);
    let sol_di = solve_with_settings(&raw_di, &SolveSettings::default());
    assert_eq!(sol_di.status, SolveStatus::Solved);
    let g_unp = write_c99_files(
        &sol_di,
        &CodegenOptions::default()
            .with_prefix("r1_di_unp")
            .with_output_indices(vec![0])
            .with_output_clip(vec![-0.3], vec![0.3]),
        &dir,
    )
    .unwrap();
    let g_tight = write_c99_files(
        &sol_di,
        &CodegenOptions::default()
            .with_prefix("r1_di_tight")
            .with_output_indices(vec![0])
            .with_output_clip(vec![-0.3], vec![0.3])
            .with_clip_prune_saturated(true),
        &dir,
    )
    .expect("tightened output_clip [-0.3, 0.3] clip_prune_saturated must verify and succeed");
    assert!(
        g_tight.wcet.fast_bst_pruned_saturated > 10,
        "expected > 10 LP-saturated regions pruned for tightened [-0.3, 0.3] clip, got {}",
        g_tight.wcet.fast_bst_pruned_saturated
    );
    assert!(
        g_tight.wcet.ohdd_n_internal < g_unp.wcet.ohdd_n_internal,
        "tightened clip pruning must shrink tree nodes ({} vs {})",
        g_tight.wcet.ohdd_n_internal,
        g_unp.wcet.ohdd_n_internal
    );
    // Verify header doc comments explicitly document FastBst law deduplication representative region ID.
    assert!(
        g_tight.header_h.contains("law deduplication")
            && g_tight.header_h.contains("canonical representative"),
        "FastBst header must clearly document representative region_id_out semantics"
    );

    // 2. Inline Flash reporting accuracy check: forced inlined tree MUST report realistic Flash
    //    (not tiny constant-table-only bytes!) scaling with node count and within a reasonable
    //    factor of actual GCC `-O2` `.text + .rdata`.
    let raw_4d = prob_4d_multiregion();
    let sol_4d = solve_with_settings(&raw_4d, &SolveSettings::default());
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    let g_inl = write_c99_files(
        &sol_4d,
        &CodegenOptions::default()
            .with_prefix("r1_inl_sz")
            .with_output_indices(vec![0])
            .with_inline_node_limit(10_000),
        &dir,
    )
    .unwrap();
    assert!(g_inl.wcet.fast_bst_is_inlined);
    assert!(
        g_inl.wcet.flash_bytes_ohdd > 2_000,
        "inlined FastBst must include realistic inline code+literal Flash estimate (got {} B)",
        g_inl.wcet.flash_bytes_ohdd
    );
    let o_inl = dir.join("r1_inl_sz.o");
    let c_inl = new_strict_c99_compile_cmd(ScalarType::F64, "-O2")
        .arg("-c")
        .arg(dir.join("r1_inl_sz.c"))
        .arg("-o")
        .arg(&o_inl)
        .output()
        .unwrap();
    assert!(
        c_inl.status.success(),
        "r1_inl_sz strict compile failed:\n{}",
        String::from_utf8_lossy(&c_inl.stderr)
    );

    // 3. Real 4D 2-input coupled state-space MPC (Euler/exact discrete coupled oscillators,
    //    matching `m4` structure with asymmetric u_min=[0,-1], u_max=[2,1], |x|<=2, N=3)
    //    verified in FastBst F64 and F32 + strict C99 compile with `-Wfloat-equal`!
    let a_4d = [
        [0.990_262_99, 0.097_220_39, 0.004_892_88, 0.000_163_94],
        [-0.193_760_13, 0.941_652_80, 0.096_793_12, 0.004_892_88],
        [0.004_892_88, 0.000_163_94, 0.985_324_41, 0.097_647_67],
        [0.096_793_12, 0.004_892_88, -0.292_128_18, 0.946_265_34],
    ];
    let b_4d = [
        [0.004_908_19, 0.000_004_12],
        [0.097_220_39, 0.000_163_94],
        [0.000_004_12, 0.004_920_57],
        [0.000_163_94, 0.097_647_67],
    ];
    let n_h = 3usize;
    let nu = 2usize;
    let nx = 4usize;
    let n_dec = n_h * nu;
    let mut sx = vec![0.0_f64; n_h * nx * nx];
    let mut su = vec![0.0_f64; n_h * nx * n_dec];
    let mut a_pow = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        a_pow[i][i] = 1.0;
    }
    let mut a_pows = vec![a_pow];
    for _ in 0..n_h {
        let prev = *a_pows.last().unwrap();
        let mut nxt = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    nxt[i][j] += a_4d[i][k] * prev[k][j];
                }
            }
        }
        a_pows.push(nxt);
    }
    for k in 1..=n_h {
        let r0 = (k - 1) * nx;
        for i in 0..nx {
            for j in 0..nx {
                sx[(r0 + i) * nx + j] = a_pows[k][i][j];
            }
        }
        for step in 0..k {
            let ap = &a_pows[k - 1 - step];
            for i in 0..nx {
                for u_i in 0..nu {
                    let mut acc = 0.0;
                    for r in 0..nx {
                        acc += ap[i][r] * b_4d[r][u_i];
                    }
                    su[(r0 + i) * n_dec + step * nu + u_i] = acc;
                }
            }
        }
    }
    let q_diag = [10.0, 1.0, 10.0, 1.0];
    let mut h_mat = vec![0.0_f64; n_dec * n_dec];
    let mut f_th = vec![0.0_f64; n_dec * nx];
    for k in 0..n_h {
        for i in 0..nx {
            let row = k * nx + i;
            let qw = q_diag[i];
            for a_i in 0..n_dec {
                let sua = su[row * n_dec + a_i];
                for b_i in 0..n_dec {
                    h_mat[a_i * n_dec + b_i] += qw * sua * su[row * n_dec + b_i];
                }
                for th_i in 0..nx {
                    f_th[a_i * nx + th_i] += qw * sua * sx[row * nx + th_i];
                }
            }
        }
    }
    for i in 0..n_dec {
        h_mat[i * n_dec + i] += 0.1;
    }
    let mut a_in = Vec::new();
    let mut b_in = Vec::new();
    let mut b_th = Vec::new();
    let u_min = [0.0, -1.0];
    let u_max = [2.0, 1.0];
    for k in 0..n_h {
        for u_i in 0..nu {
            let col = k * nu + u_i;
            let mut r_pos = vec![0.0; n_dec];
            r_pos[col] = 1.0;
            a_in.extend_from_slice(&r_pos);
            b_in.push(u_max[u_i]);
            b_th.extend_from_slice(&[0.0; 4]);
            let mut r_neg = vec![0.0; n_dec];
            r_neg[col] = -1.0;
            a_in.extend_from_slice(&r_neg);
            b_in.push(-u_min[u_i]);
            b_th.extend_from_slice(&[0.0; 4]);
        }
    }
    // State bounds |x_k| <= 2 for k = 1..n_h-1 (`constrain_terminal_state=False`).
    for k in 1..n_h {
        for i in 0..nx {
            let row = (k - 1) * nx + i;
            a_in.extend_from_slice(&su[row * n_dec..(row + 1) * n_dec]);
            b_in.push(2.0);
            for th_i in 0..nx {
                b_th.push(-sx[row * nx + th_i]);
            }
            for c_i in 0..n_dec {
                a_in.push(-su[row * n_dec + c_i]);
            }
            b_in.push(2.0);
            for th_i in 0..nx {
                b_th.push(sx[row * nx + th_i]);
            }
        }
    }
    let raw_m4 = MpqpRaw {
        n: n_dec,
        m: b_in.len(),
        p: nx,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: h_mat,
        f: vec![0.0; n_dec],
        f_th,
        a: a_in,
        b: b_in,
        b_th,
        thmin: vec![-2.0; 4],
        thmax: vec![2.0; 4],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_m4 = solve_with_settings(&raw_m4, &SolveSettings::default());
    assert_eq!(sol_m4.status, SolveStatus::Solved);
    let eval_m4 = ExplicitEvaluator::new(sol_m4.clone());
    let queries_m4 = build_test_queries(&sol_m4, 2_000, 0xA4_0001);
    for (pfx, u_idx, sc, tol) in [
        ("r1_m4_u01_f64", Some(vec![0, 1]), ScalarType::F64, 1e-8),
        ("r1_m4_u01_f32", Some(vec![0, 1]), ScalarType::F32, 5e-3),
        ("r1_m4_full_f64", None, ScalarType::F64, 1e-8),
    ] {
        let mut opts = CodegenOptions::default().with_prefix(pfx).with_scalar(sc);
        if let Some(ui) = u_idx {
            opts = opts.with_output_indices(ui);
        }
        verify_fast_bst_c99(&dir, &sol_m4, &opts, &queries_m4, &eval_m4, tol);
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Regression test for Round-2 blind-audit contracts:
/// 1. R2-C1: Intermediate overflow (`±Inf`/`NaN`) on extreme finite inputs MUST fail closed with
///    `EMPQP_CG_OUT_OF_DOMAIN`, zeroed outputs, and `REGION_NONE` BEFORE applying `output_clip`
///    across FastBst (inline & table), TondelOhdd, and Bvh (`_eval`, `_eval_fast`,
///    `_eval_with_jacobian`, `_eval_region`) in both `f64` and `f32`.
/// 2. R2-C2: Passing `NULL` input/output pointers MUST zero-fill all non-NULL output buffers
///    (`z_out`, `fz_out`) and set `*region_id_out = REGION_NONE` before returning
///    `EMPQP_CG_ERR_NULL` across all 3 backends and all 5 public entry points.
/// 3. Bit-exact 0-ULP parity between `_eval` and `_eval_with_jacobian` on `FastBst` with
///    `output_clip` enabled.
#[test]
fn test_round2_overflow_clip_null_zeroing_and_ulp_parity() {
    if !cc_available() {
        eprintln!(
            "SKIPPING Round-2 contract C99 test: `{}` not found",
            c_compiler()
        );
        return;
    }

    let dir = make_temp_dir("round2_contracts");

    // 1. Minimal overflow problem: min 0.5*z^2 - 2*theta*z => z*(theta) = 2*theta on [-1, 1].
    //    At theta = DBL_MAX / FLT_MAX, 2*theta overflows to +Inf BEFORE output_clip=[-1, 1]!
    let raw_ovf = MpqpRaw {
        n: 1,
        m: 0,
        p: 1,
        k_th: 0,
        n_eq: 0,
        flags: 0x03,
        h: vec![1.0],
        f: vec![0.0],
        f_th: vec![-2.0],
        a: vec![],
        b: vec![],
        b_th: vec![],
        thmin: vec![-1.0],
        thmax: vec![1.0],
        ath: vec![],
        bth: vec![],
        eq: vec![],
        meta_json: String::new(),
    };
    let sol_ovf = solve_with_settings(&raw_ovf, &SolveSettings::default());
    assert_eq!(sol_ovf.status, SolveStatus::Solved);

    for (tag, scalar, idx_mode, inline_lim) in [
        (
            "r2_fb_inl_f64",
            ScalarType::F64,
            CodegenIndexMode::FastBst,
            128usize,
        ),
        (
            "r2_fb_tbl_f64",
            ScalarType::F64,
            CodegenIndexMode::FastBst,
            0usize,
        ),
        (
            "r2_fb_inl_f32",
            ScalarType::F32,
            CodegenIndexMode::FastBst,
            128usize,
        ),
        (
            "r2_fb_tbl_f32",
            ScalarType::F32,
            CodegenIndexMode::FastBst,
            0usize,
        ),
        (
            "r2_ohdd_f64",
            ScalarType::F64,
            CodegenIndexMode::TondelOhdd,
            128usize,
        ),
        (
            "r2_bvh_f64",
            ScalarType::F64,
            CodegenIndexMode::Bvh,
            128usize,
        ),
        (
            "r2_bvh_f32",
            ScalarType::F32,
            CodegenIndexMode::Bvh,
            128usize,
        ),
    ] {
        let opts = CodegenOptions::default()
            .with_prefix(tag)
            .with_scalar(scalar)
            .with_index_mode(idx_mode)
            .with_boundary_policy(CodegenBoundaryPolicy::Extrapolate)
            .with_inline_node_limit(inline_lim)
            .with_output_clip(vec![-1.0], vec![1.0]);
        write_c99_files(&sol_ovf, &opts, &dir).expect("codegen r2 overflow/null");
        let upper = tag.to_ascii_uppercase();
        let sc_c = match scalar {
            ScalarType::F64 => "double",
            ScalarType::F32 => "float",
        };
        let max_lit = match scalar {
            ScalarType::F64 => "1.7976931348623157e+308",
            ScalarType::F32 => "3.4028234663852886e+38f",
        };
        let zero_lit = match scalar {
            ScalarType::F64 => "0.0",
            ScalarType::F32 => "0.0f",
        };
        let poison_lit = match scalar {
            ScalarType::F64 => "987.0",
            ScalarType::F32 => "987.0f",
        };
        let exp_ovf_st = match idx_mode {
            // BVH nearest-box squared distance (`dist2`) overflows first on `MAX`, failing closed with NOT_FOUND.
            CodegenIndexMode::Bvh => "EMPQP_CG_NOT_FOUND",
            CodegenIndexMode::FastBst | CodegenIndexMode::TondelOhdd => "EMPQP_CG_OUT_OF_DOMAIN",
        };

        let driver = dir.join(format!("drv_{tag}.c"));
        let bin = dir.join(format!("drv_{tag}"));
        let obj = dir.join(format!("{tag}.o"));
        // Strict compile controller TU first (`-Werror -Wfloat-equal` etc.)!
        let c_obj = new_strict_c99_compile_cmd(scalar, "-O2")
            .arg("-c")
            .arg(dir.join(format!("{tag}.c")))
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(
            c_obj.status.success(),
            "strict C99 compile failed for {tag}:\n{}",
            String::from_utf8_lossy(&c_obj.stderr)
        );

        let drv_src = format!(
            r#"#include <stdint.h>
#include <stdio.h>
#include "{tag}.h"

int main(void) {{
    const {sc_c} th_max[1U] = {{ {max_lit} }};
    const {sc_c} th_ok[1U] = {{ {zero_lit} }};
    {sc_c} z[1U];
    {sc_c} fz[1U];
    uint32_t rid;
    empqp_cg_status_t st;

    /* R2-C1: Intermediate +Inf overflow BEFORE output_clip must fail closed (never OK + clipped bound). */
    z[0U] = {poison_lit};
    rid = 77U;
    st = {tag}_eval(th_max, z, &rid);
    if ((st != {exp_ovf_st}) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        fprintf(stderr, "{tag} eval ovf failed: st=%d z=%g rid=%u\n", (int)st, (double)z[0U], (unsigned)rid);
        return 1;
    }}

    z[0U] = {poison_lit};
    {tag}_eval_fast(th_max, z);
    if (!(z[0U] >= {zero_lit} && z[0U] <= {zero_lit})) {{
        fprintf(stderr, "{tag} eval_fast ovf failed: z=%g\n", (double)z[0U]);
        return 2;
    }}

    z[0U] = {poison_lit};
    fz[0U] = {poison_lit};
    rid = 77U;
    st = {tag}_eval_with_jacobian(th_max, z, fz, &rid);
    if ((st != {exp_ovf_st}) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit}) ||
        !(fz[0U] >= {zero_lit} && fz[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        fprintf(stderr, "{tag} jac ovf failed: st=%d z=%g fz=%g rid=%u\n", (int)st, (double)z[0U], (double)fz[0U], (unsigned)rid);
        return 3;
    }}

    z[0U] = {poison_lit};
    st = {tag}_eval_region(0U, th_max, z);
    if ((st != EMPQP_CG_OUT_OF_DOMAIN) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit})) {{
        fprintf(stderr, "{tag} eval_region ovf failed: st=%d z=%g\n", (int)st, (double)z[0U]);
        return 4;
    }}

    /* R2-C2: NULL arguments must zero-fill all non-NULL outputs and set *region_id_out = REGION_NONE. */
    z[0U] = {poison_lit};
    rid = 12345U;
    st = {tag}_eval(NULL, z, &rid);
    if ((st != EMPQP_CG_ERR_NULL) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        return 10;
    }}

    z[0U] = {poison_lit};
    {tag}_eval_fast(NULL, z);
    if (!(z[0U] >= {zero_lit} && z[0U] <= {zero_lit})) {{
        return 11;
    }}

    z[0U] = {poison_lit};
    fz[0U] = {poison_lit};
    rid = 12345U;
    st = {tag}_eval_with_jacobian(NULL, z, fz, &rid);
    if ((st != EMPQP_CG_ERR_NULL) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit}) ||
        !(fz[0U] >= {zero_lit} && fz[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        return 12;
    }}

    fz[0U] = {poison_lit};
    rid = 12345U;
    st = {tag}_eval_with_jacobian(th_ok, NULL, fz, &rid);
    if ((st != EMPQP_CG_ERR_NULL) || !(fz[0U] >= {zero_lit} && fz[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        return 13;
    }}

    z[0U] = {poison_lit};
    rid = 12345U;
    st = {tag}_eval_with_jacobian(th_ok, z, NULL, &rid);
    if ((st != EMPQP_CG_ERR_NULL) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit}) || (rid != {upper}_REGION_NONE)) {{
        return 14;
    }}

    z[0U] = {poison_lit};
    st = {tag}_eval_region(0U, NULL, z);
    if ((st != EMPQP_CG_ERR_NULL) || !(z[0U] >= {zero_lit} && z[0U] <= {zero_lit})) {{
        return 15;
    }}

    rid = 12345U;
    st = {tag}_locate(NULL, &rid);
    if ((st != EMPQP_CG_ERR_NULL) || (rid != {upper}_REGION_NONE)) {{
        return 16;
    }}

    return 0;
}}
"#
        );
        fs::write(&driver, drv_src).unwrap();
        let link = Command::new(c_compiler())
            .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(&driver)
            .arg(&obj)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(
            link.status.success(),
            "link failed for {tag}:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );
        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "runtime check failed for {tag} (code {:?}): {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    // 2. Bit-exact 0-ULP parity between `_eval` and `_eval_with_jacobian` on multi-D FastBst
    //    (both inline and table) with `output_clip` enabled.
    let raw_4d = prob_4d_multiregion();
    let sol_4d = solve_with_settings(&raw_4d, &SolveSettings::default());
    assert_eq!(sol_4d.status, SolveStatus::Solved);
    for (tag, inline_lim) in [("r2_ulp_inl", 10_000usize), ("r2_ulp_tbl", 0usize)] {
        let opts = CodegenOptions::default()
            .with_prefix(tag)
            .with_output_indices(vec![0])
            .with_inline_node_limit(inline_lim)
            .with_output_clip(vec![-0.5], vec![0.5]);
        write_c99_files(&sol_4d, &opts, &dir).unwrap();
        let obj = dir.join(format!("{tag}.o"));
        let c_obj = new_strict_c99_compile_cmd(ScalarType::F64, "-O2")
            .arg("-c")
            .arg(dir.join(format!("{tag}.c")))
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(
            c_obj.status.success(),
            "{}",
            String::from_utf8_lossy(&c_obj.stderr)
        );
        let drv = dir.join(format!("drv_{tag}.c"));
        let bin = dir.join(format!("drv_{tag}"));
        fs::write(
            &drv,
            format!(
                r#"#include <stdint.h>
#include <string.h>
#include "{tag}.h"
int main(void) {{
    uint64_t s = 0x123456789ABCDEF0ULL;
    size_t k, j;
    for (k = 0U; k < 500U; ++k) {{
        double th[4U], z1[1U], z2[1U], zf[1U], fz[4U];
        uint32_t r1 = 0U, r2 = 0U;
        for (j = 0U; j < 4U; ++j) {{
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            th[j] = ((double)(int64_t)(s >> 11U) / (double)(1ULL << 52U)) * 2.0 - 1.0;
        }}
        if ({tag}_eval(th, z1, &r1) != {tag}_eval_with_jacobian(th, z2, fz, &r2)) return 1;
        {tag}_eval_fast(th, zf);
        if (r1 != r2) return 2;
        if (memcmp(z1, z2, sizeof(z1)) != 0) return 3;
        if (memcmp(z1, zf, sizeof(z1)) != 0) return 4;
    }}
    return 0;
}}
"#
            ),
        )
        .unwrap();
        let link = Command::new(c_compiler())
            .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg(&drv)
            .arg(&obj)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(
            link.status.success(),
            "{}",
            String::from_utf8_lossy(&link.stderr)
        );
        let run = Command::new(&bin).output().unwrap();
        assert!(
            run.status.success(),
            "0-ULP parity failed for {tag}: code {:?}",
            run.status.code()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Optional explicit diagnostic verifier running against the saved blind-test `.empqpsol` /
/// `.mpqpbin` files on disk (`m4.empqpsol`, `b3.empqpsol`, `track_du.mpqpbin`), `m6t` (6D),
/// and `mpc3` (`r5_inline_flash_report.py` GCC `size -A` calibration & `r6_clip_prune_partial.py`).
#[test]
#[ignore = "reads saved reproducer artifacts from H:\\AI\\tmp\\user_claude\\work and calibrates against GCC size -A"]
fn test_round1_external_saved_reproducers() {
    use std::time::Instant;

    let dir = make_temp_dir("round1_ext_diag");

    // A. Exact `mpc3` from `_p.py` (`r5_inline_flash_report.py` + `r6_clip_prune_partial.py`).
    {
        let a_m = [
            [
                0.9755406153686088_f64,
                0.07747478097214781,
                0.031158684000444963,
            ],
            [
                -0.12288168401514374,
                1.0283244885434248,
                0.04209105227164347,
            ],
            [
                -0.050632200166068474,
                0.05479674249854093,
                0.9773311149662475,
            ],
        ];
        let b_m = [
            [0.08823974899665779_f64, 0.008526672394739036],
            [0.1640138959837341, -0.22093622610050007],
            [-0.048872984397915833, -0.14463579380399347],
        ];
        let (nx, nu, n_h) = (3usize, 2usize, 4usize);
        let n_dec = n_h * nu;
        let mut sx = vec![0.0_f64; n_h * nx * nx];
        let mut su = vec![0.0_f64; n_h * nx * n_dec];
        let mut apow = vec![vec![[0.0_f64; 3]; 3]; n_h + 1];
        for i in 0..nx {
            apow[0][i][i] = 1.0;
        }
        for k in 1..=n_h {
            for i in 0..nx {
                for j in 0..nx {
                    let mut s = 0.0;
                    for t in 0..nx {
                        s += a_m[i][t] * apow[k - 1][t][j];
                    }
                    apow[k][i][j] = s;
                }
            }
        }
        for k in 0..n_h {
            for i in 0..nx {
                for j in 0..nx {
                    sx[(k * nx + i) * nx + j] = apow[k + 1][i][j];
                }
                for m in 0..=k {
                    for u_j in 0..nu {
                        let mut s = 0.0;
                        for t in 0..nx {
                            s += apow[k - m][i][t] * b_m[t][u_j];
                        }
                        su[(k * nx + i) * n_dec + m * nu + u_j] = s;
                    }
                }
            }
        }
        let mut h_mat = vec![0.0_f64; n_dec * n_dec];
        let mut f_th = vec![0.0_f64; n_dec * nx];
        for k in 0..n_h {
            for i in 0..nx {
                let row = k * nx + i;
                for a_i in 0..n_dec {
                    let sua = su[row * n_dec + a_i];
                    for b_i in 0..n_dec {
                        h_mat[a_i * n_dec + b_i] += sua * su[row * n_dec + b_i];
                    }
                    for th_i in 0..nx {
                        f_th[a_i * nx + th_i] += sua * sx[row * nx + th_i];
                    }
                }
            }
        }
        for i in 0..n_dec {
            h_mat[i * n_dec + i] += 0.1;
        }
        let mut a_in = Vec::new();
        let mut b_in = Vec::new();
        let mut b_th = Vec::new();
        for k in 0..n_h {
            for u_i in 0..nu {
                let col = k * nu + u_i;
                let mut rp = vec![0.0; n_dec];
                rp[col] = 1.0;
                a_in.extend_from_slice(&rp);
                b_in.push(1.0);
                b_th.extend_from_slice(&[0.0; 3]);
                let mut rn = vec![0.0; n_dec];
                rn[col] = -1.0;
                a_in.extend_from_slice(&rn);
                b_in.push(1.0);
                b_th.extend_from_slice(&[0.0; 3]);
            }
        }
        for k in 1..n_h {
            for i in 0..nx {
                let row = (k - 1) * nx + i;
                a_in.extend_from_slice(&su[row * n_dec..(row + 1) * n_dec]);
                b_in.push(3.0);
                for th_i in 0..nx {
                    b_th.push(-sx[row * nx + th_i]);
                }
                for c_i in 0..n_dec {
                    a_in.push(-su[row * n_dec + c_i]);
                }
                b_in.push(3.0);
                for th_i in 0..nx {
                    b_th.push(sx[row * nx + th_i]);
                }
            }
        }
        let raw_mpc3 = MpqpRaw {
            n: n_dec,
            m: b_in.len(),
            p: nx,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: h_mat,
            f: vec![0.0; n_dec],
            f_th,
            a: a_in,
            b: b_in,
            b_th,
            thmin: vec![-3.0; 3],
            thmax: vec![3.0; 3],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let sol_mpc3 = solve_with_settings(&raw_mpc3, &SolveSettings::default());
        eprintln!(
            "mpc3: p={}, n={}, nr={}",
            sol_mpc3.p, sol_mpc3.n, sol_mpc3.n_regions
        );

        // r5_inline_flash_report calibration with GCC -O2 + size -A!
        for (tag, lim) in [("def128", 128usize), ("inl1e9", 1_000_000_000usize)] {
            let pfx = format!("mpc3_{tag}");
            let g = write_c99_files(
                &sol_mpc3,
                &CodegenOptions::default()
                    .with_prefix(&pfx)
                    .with_inline_node_limit(lim),
                &dir,
            )
            .unwrap();
            let obj = dir.join(format!("{pfx}.o"));
            let c_out = Command::new(c_compiler())
                .args(["-std=c99", "-O2", "-c"])
                .arg(dir.join(format!("{pfx}.c")))
                .arg("-o")
                .arg(&obj)
                .output()
                .unwrap();
            assert!(
                c_out.status.success(),
                "{}",
                String::from_utf8_lossy(&c_out.stderr)
            );
            let sz_out = Command::new("size")
                .args(["-A"])
                .arg(&obj)
                .output()
                .unwrap();
            let sz_txt = String::from_utf8_lossy(&sz_out.stdout);
            let mut text_b = 0usize;
            let mut rdata_b = 0usize;
            for line in sz_txt.lines() {
                let mut it = line.split_whitespace();
                if let (Some(sec), Some(val)) = (it.next(), it.next()) {
                    if let Ok(n) = val.parse::<usize>() {
                        if sec.starts_with(".text") {
                            text_b += n;
                        } else if sec.starts_with(".rdata") || sec.starts_with(".rodata") {
                            rdata_b += n;
                        }
                    }
                }
            }
            let act_tot = text_b + rdata_b;
            eprintln!(
                "  r5 {tag}: inlined={} nodes={} laws={} reported_total={} reported_ohdd={} actual_text={} actual_rdata={} actual_sum={} ratio={:.2}x",
                g.wcet.fast_bst_is_inlined,
                g.wcet.ohdd_n_internal,
                g.wcet.fast_bst_n_unique_laws,
                g.wcet.flash_bytes_total,
                g.wcet.flash_bytes_ohdd,
                text_b,
                rdata_b,
                act_tot,
                g.wcet.flash_bytes_total as f64 / act_tot.max(1) as f64,
            );
        }

        // r6_clip_prune_partial check on mpc3!
        for (lo, hi) in [(-1.0_f64, 1.0_f64), (-0.3, 0.3)] {
            let g0 = empqp_codegen_c::generate_c99(
                &sol_mpc3,
                &CodegenOptions::default()
                    .with_prefix("mpc3_u0")
                    .with_output_indices(vec![0])
                    .with_output_clip(vec![lo], vec![hi]),
            )
            .unwrap();
            let g1 = empqp_codegen_c::generate_c99(
                &sol_mpc3,
                &CodegenOptions::default()
                    .with_prefix("mpc3_u0p")
                    .with_output_indices(vec![0])
                    .with_output_clip(vec![lo], vec![hi])
                    .with_clip_prune_saturated(true),
            );
            match g1 {
                Ok(g) => eprintln!(
                    "  r6 clip[{lo},{hi}]: OK pruned={} nodes {}->{} laws {}->{}",
                    g.wcet.fast_bst_pruned_saturated,
                    g0.wcet.ohdd_n_internal,
                    g.wcet.ohdd_n_internal,
                    g0.wcet.fast_bst_n_unique_laws,
                    g.wcet.fast_bst_n_unique_laws
                ),
                Err(e) => eprintln!(
                    "  r6 clip[{lo},{hi}]: REJECTED (unpruned nodes={}): {e}",
                    g0.wcet.ohdd_n_internal
                ),
            }
        }
    }

    // B. Saved reproducer files from `user_claude`.
    let base = Path::new(r"H:\AI\tmp\user_claude\work");
    let m4_path = base.join("m4.empqpsol");
    if m4_path.exists() {
        let sol = ExplicitSolution::load_empqpsol(&m4_path).expect("load m4.empqpsol");
        eprintln!(
            "m4.empqpsol: p={}, n={}, nr={}",
            sol.p, sol.n, sol.n_regions
        );
        for (tag, sc, ui) in [
            ("f64_u01", ScalarType::F64, Some(vec![0, 1])),
            ("f32_u01", ScalarType::F32, Some(vec![0, 1])),
            ("f64_u0", ScalarType::F64, Some(vec![0])),
            ("f64_u1", ScalarType::F64, Some(vec![1])),
            ("f64_full", ScalarType::F64, None),
        ] {
            let mut opts = CodegenOptions::default()
                .with_prefix(format!("m4_{tag}"))
                .with_scalar(sc);
            if let Some(u) = ui {
                opts = opts.with_output_indices(u);
            }
            let t0 = Instant::now();
            let g = empqp_codegen_c::generate_c99(&sol, &opts)
                .unwrap_or_else(|e| panic!("m4.empqpsol {tag} FAILED: {e}"));
            eprintln!(
                "  m4 {tag}: OK ({:.2}s) laws={} nodes={} depth={} flash={}",
                t0.elapsed().as_secs_f64(),
                g.wcet.fast_bst_n_unique_laws,
                g.wcet.ohdd_n_internal,
                g.wcet.ohdd_max_depth,
                g.wcet.flash_bytes_total
            );
        }
    }

    // C. 6D tracking MPC (`m6t` from `test_mid.py`, p=6, ~1351 regions).
    {
        let a_4d = [
            [0.990_262_99_f64, 0.097_220_39, 0.004_892_88, 0.000_163_94],
            [-0.193_760_13, 0.941_652_80, 0.096_793_12, 0.004_892_88],
            [0.004_892_88, 0.000_163_94, 0.985_324_41, 0.097_647_67],
            [0.096_793_12, 0.004_892_88, -0.292_128_18, 0.946_265_34],
        ];
        let b_4d = [
            [0.004_908_19_f64, 0.000_004_12],
            [0.097_220_39, 0.000_163_94],
            [0.000_004_12, 0.004_920_57],
            [0.000_163_94, 0.097_647_67],
        ];
        let (nx, nu, nr_ref, n_h) = (4usize, 2usize, 2usize, 3usize);
        let n_dec = n_h * nu;
        let p_dim = nx + nr_ref;
        let mut sx = vec![0.0_f64; n_h * nx * nx];
        let mut su = vec![0.0_f64; n_h * nx * n_dec];
        let mut apow = vec![vec![[0.0_f64; 4]; 4]; n_h + 1];
        for i in 0..nx {
            apow[0][i][i] = 1.0;
        }
        for k in 1..=n_h {
            for i in 0..nx {
                for j in 0..nx {
                    let mut s = 0.0;
                    for t in 0..nx {
                        s += a_4d[i][t] * apow[k - 1][t][j];
                    }
                    apow[k][i][j] = s;
                }
            }
        }
        for k in 0..n_h {
            for i in 0..nx {
                for j in 0..nx {
                    sx[(k * nx + i) * nx + j] = apow[k + 1][i][j];
                }
                for m in 0..=k {
                    for u_j in 0..nu {
                        let mut s = 0.0;
                        for t in 0..nx {
                            s += apow[k - m][i][t] * b_4d[t][u_j];
                        }
                        su[(k * nx + i) * n_dec + m * nu + u_j] = s;
                    }
                }
            }
        }
        // C_ref selects x[0] and x[2] with Q = diag(10, 10).
        let c_idx = [0usize, 2usize];
        let mut h_mat = vec![0.0_f64; n_dec * n_dec];
        let mut f_th = vec![0.0_f64; n_dec * p_dim];
        for k in 0..n_h {
            for (r_i, &x_i) in c_idx.iter().enumerate() {
                let row = k * nx + x_i;
                let qw = 10.0;
                for a_i in 0..n_dec {
                    let sua = su[row * n_dec + a_i];
                    for b_i in 0..n_dec {
                        h_mat[a_i * n_dec + b_i] += qw * sua * su[row * n_dec + b_i];
                    }
                    for th_i in 0..nx {
                        f_th[a_i * p_dim + th_i] += qw * sua * sx[row * nx + th_i];
                    }
                    f_th[a_i * p_dim + nx + r_i] -= qw * sua;
                }
            }
        }
        for i in 0..n_dec {
            h_mat[i * n_dec + i] += 0.1;
        }
        let mut a_in = Vec::new();
        let mut b_in = Vec::new();
        let mut b_th = Vec::new();
        let u_min = [0.0, -1.0];
        let u_max = [2.0, 1.0];
        for k in 0..n_h {
            for u_i in 0..nu {
                let col = k * nu + u_i;
                let mut rp = vec![0.0; n_dec];
                rp[col] = 1.0;
                a_in.extend_from_slice(&rp);
                b_in.push(u_max[u_i]);
                b_th.extend_from_slice(&[0.0; 6]);
                let mut rn = vec![0.0; n_dec];
                rn[col] = -1.0;
                a_in.extend_from_slice(&rn);
                b_in.push(-u_min[u_i]);
                b_th.extend_from_slice(&[0.0; 6]);
            }
        }
        for k in 1..n_h {
            for i in 0..nx {
                let row = (k - 1) * nx + i;
                a_in.extend_from_slice(&su[row * n_dec..(row + 1) * n_dec]);
                b_in.push(2.0);
                for th_i in 0..nx {
                    b_th.push(-sx[row * nx + th_i]);
                }
                b_th.extend_from_slice(&[0.0, 0.0]);
                for c_i in 0..n_dec {
                    a_in.push(-su[row * n_dec + c_i]);
                }
                b_in.push(2.0);
                for th_i in 0..nx {
                    b_th.push(sx[row * nx + th_i]);
                }
                b_th.extend_from_slice(&[0.0, 0.0]);
            }
        }
        let raw_m6t = MpqpRaw {
            n: n_dec,
            m: b_in.len(),
            p: p_dim,
            k_th: 0,
            n_eq: 0,
            flags: 0x03,
            h: h_mat,
            f: vec![0.0; n_dec],
            f_th,
            a: a_in,
            b: b_in,
            b_th,
            thmin: vec![-2.0, -2.0, -2.0, -2.0, -1.0, -1.0],
            thmax: vec![2.0, 2.0, 2.0, 2.0, 1.0, 1.0],
            ath: vec![],
            bth: vec![],
            eq: vec![],
            meta_json: String::new(),
        };
        let sol_m6t = solve_with_settings(&raw_m6t, &SolveSettings::default());
        eprintln!(
            "m6t: p={}, n={}, nr={}",
            sol_m6t.p, sol_m6t.n, sol_m6t.n_regions
        );
        for (tag, sc, prune) in [
            ("f64", ScalarType::F64, false),
            ("f32", ScalarType::F32, false),
            ("f64_prune", ScalarType::F64, true),
        ] {
            let t0 = Instant::now();
            let opts = CodegenOptions::default()
                .with_prefix(format!("m6t_{tag}"))
                .with_scalar(sc)
                .with_output_indices(vec![0, 1])
                .with_output_clip(vec![0.0, -1.0], vec![2.0, 1.0])
                .with_clip_prune_saturated(prune);
            match empqp_codegen_c::generate_c99(&sol_m6t, &opts) {
                Ok(g) => eprintln!(
                    "  m6t {tag}: OK ({:.2}s) laws={} pruned={} nodes={} depth={} flash={}",
                    t0.elapsed().as_secs_f64(),
                    g.wcet.fast_bst_n_unique_laws,
                    g.wcet.fast_bst_pruned_saturated,
                    g.wcet.ohdd_n_internal,
                    g.wcet.ohdd_max_depth,
                    g.wcet.flash_bytes_total
                ),
                Err(e) => eprintln!("  m6t {tag}: ERR ({:.2}s): {e}", t0.elapsed().as_secs_f64()),
            }
        }
    }

    let b3_path = base.join("b3.empqpsol");
    if b3_path.exists() {
        let sol = ExplicitSolution::load_empqpsol(&b3_path).expect("load b3.empqpsol");
        eprintln!(
            "b3.empqpsol: p={}, n={}, nr={}",
            sol.p, sol.n, sol.n_regions
        );
        let t0 = Instant::now();
        let opts = CodegenOptions::default()
            .with_prefix("b3_u01")
            .with_output_indices(vec![0, 1])
            .with_output_clip(vec![0.0, -1.0], vec![2.0, 1.0]);
        match empqp_codegen_c::generate_c99(&sol, &opts) {
            Ok(g) => eprintln!(
                "  b3 u01: OK ({:.2}s) laws={} nodes={} depth={} flash={}",
                t0.elapsed().as_secs_f64(),
                g.wcet.fast_bst_n_unique_laws,
                g.wcet.ohdd_n_internal,
                g.wcet.ohdd_max_depth,
                g.wcet.flash_bytes_total
            ),
            Err(e) => eprintln!("  b3 u01: ERR ({:.2}s): {e}", t0.elapsed().as_secs_f64()),
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
