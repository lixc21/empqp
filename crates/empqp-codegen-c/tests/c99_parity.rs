//! End-to-end strict GCC C99 compilation, 10,000-query parity vs `ExplicitEvaluator`,
//! multi-controller coexistence, Jacobian/NULL-safety, and ELF hygiene integration tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use empqp_codegen_c::{
    write_c99_files, CodegenIndexMode, CodegenOptions, GeneratedCode, OhddCodegenConfig, ScalarType,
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

fn new_strict_c99_compile_cmd(scalar: ScalarType, opt_level: &str) -> Command {
    let mut cc = Command::new(c_compiler());
    // Apply optional CI/user flags before the mandatory strict baseline so EMPQP_C99_FLAGS
    // can add checks without weakening -std=c99 -Wall -Wextra -Werror -Wpedantic.
    cc.args(extra_c99_flags());
    cc.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-Wconversion",
        "-Wshadow",
        "-Wstrict-prototypes",
        opt_level,
    ]);
    if scalar == ScalarType::F32 {
        cc.arg("-Wdouble-promotion");
    }
    cc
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
    let gen = write_c99_files(sol, opts, dir).expect("write_c99_files failed");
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
            .with_prefix(format!("{name}_f64_u0"))
            .with_scalar(ScalarType::F64)
            .with_output_indices(u0_rows.clone());
        verify_c99_controller(&dir, &sol, &opts_f64_u0, &queries, &eval_f64, 1e-12, 1e-10);

        // Mode 3: F32 full z*
        let opts_f32_full = CodegenOptions::default()
            .with_prefix(format!("{name}_f32_z"))
            .with_scalar(ScalarType::F32);
        verify_c99_controller(&dir, &sol, &opts_f32_full, &queries, &eval_f32, 1e-4, 1e-3);

        // Mode 4: F32 projected u0*
        let opts_f32_u0 = CodegenOptions::default()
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
        &CodegenOptions::default().with_prefix("coex_bvh"),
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
