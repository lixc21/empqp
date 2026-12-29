//! Synthetic throughput benchmark for `empQP` (no external data files required).
//!
//! Generates three condensed linear MPC test problems (2D double integrator,
//! 4D 2-mass spring chain, and 6D 3-mass spring chain), solves each offline,
//! benchmarks 200k-query single-thread and multi-thread online evaluation
//! throughput (MQ/s), and checks original-coordinate KKT residuals.
//!
//! Note: This is a self-contained synthetic throughput benchmark; for the
//! published benchmark suite see `empqp-bench`.
//!
//! Run with:
//! ```bash
//! cargo run --release -p empqp-offline --example bench_synthetic
//! ```

use std::time::Instant;

use empqp_core::linalg::verify_kkt_orig_ws;
use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
use empqp_offline::solve_with_settings;
use empqp_online::{
    ExactSearchIndex, IndexBuildConfig, IndexMode, OnlineSolver, OnlineStatus, OnlineWorkspace,
};

const N_QUERIES: usize = 200_000;
const KKT_AUDIT_SAMPLES: usize = 2_000;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct BenchCase {
    name: &'static str,
    seed: u64,
    raw: MpqpRaw,
}

fn mat_mul(a: &[f64], b: &[f64], rows_a: usize, inner: usize, cols_b: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows_a * cols_b];
    for i in 0..rows_a {
        for k in 0..inner {
            let aik = a[i * inner + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..cols_b {
                out[i * cols_b + j] += aik * b[k * cols_b + j];
            }
        }
    }
    out
}

/// Zero-order-hold discretization via 18-term Taylor series for `(A_c, B_c)` with step `dt`.
fn discretize_zoh(ac: &[f64], bc: &[f64], nx: usize, nu: usize, dt: f64) -> (Vec<f64>, Vec<f64>) {
    let ac_dt: Vec<f64> = ac.iter().map(|&v| v * dt).collect();
    let mut term = vec![0.0f64; nx * nx];
    let mut ad = vec![0.0f64; nx * nx];
    let mut psi = vec![0.0f64; nx * nx];
    for i in 0..nx {
        term[i * nx + i] = 1.0;
        ad[i * nx + i] = 1.0;
        psi[i * nx + i] = dt;
    }
    for k in 1..=18usize {
        let next = mat_mul(&term, &ac_dt, nx, nx, nx);
        let inv_k = 1.0 / (k as f64);
        let psi_scale = dt / ((k + 1) as f64);
        for idx in 0..(nx * nx) {
            let v = next[idx] * inv_k;
            term[idx] = v;
            ad[idx] += v;
            psi[idx] += v * psi_scale;
        }
    }
    let bd = mat_mul(&psi, bc, nx, nx, nu);
    (ad, bd)
}

/// Condense a discrete-time linear MPC problem `x_{k+1} = A_d x_k + B_d u_k` over `horizon` steps
/// with input box bounds `|u_k| <= u_max` and slew-rate bounds `|u_k - u_{k-1}| <= du_max`.
fn build_condensed_mpc(
    ad: &[f64],
    bd: &[f64],
    nx: usize,
    nu: usize,
    horizon: usize,
    q_diag: &[f64],
    p_diag: &[f64],
    r_diag: &[f64],
    u_max: f64,
    du_max: f64,
    thmin: Vec<f64>,
    thmax: Vec<f64>,
) -> MpqpRaw {
    let p = nx;
    let n = horizon * nu;

    let mut a_pow = Vec::with_capacity(horizon + 1);
    let mut eye = vec![0.0f64; nx * nx];
    for i in 0..nx {
        eye[i * nx + i] = 1.0;
    }
    a_pow.push(eye);
    for _ in 0..horizon {
        let next = mat_mul(a_pow.last().expect("non-empty"), ad, nx, nx, nx);
        a_pow.push(next);
    }

    let mut h = vec![0.0f64; n * n];
    let mut f_th = vec![0.0f64; n * p];
    let mut gamma_k = vec![0.0f64; nx * n];

    for k in 0..horizon {
        let phi_k = &a_pow[k + 1];
        gamma_k.fill(0.0);
        for j in 0..=k {
            let blk = mat_mul(&a_pow[k - j], bd, nx, nx, nu);
            for r in 0..nx {
                for u in 0..nu {
                    gamma_k[r * n + j * nu + u] = blk[r * nu + u];
                }
            }
        }
        let w_k = if k + 1 == horizon { p_diag } else { q_diag };
        for r in 0..nx {
            let w = w_k[r];
            let g_row = &gamma_k[r * n..(r + 1) * n];
            let p_row = &phi_k[r * p..(r + 1) * p];
            for i in 0..n {
                let gi = g_row[i];
                if gi == 0.0 {
                    continue;
                }
                let wg = w * gi;
                for j in 0..n {
                    h[i * n + j] += wg * g_row[j];
                }
                for d in 0..p {
                    f_th[i * p + d] += wg * p_row[d];
                }
            }
        }
    }

    for k in 0..horizon {
        for u in 0..nu {
            let idx = k * nu + u;
            h[idx * n + idx] += r_diag[u];
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (h[i * n + j] + h[j * n + i]);
            h[i * n + j] = sym;
            h[j * n + i] = sym;
        }
    }

    let mut a = Vec::new();
    let mut b = Vec::new();
    for i in 0..n {
        let mut row_pos = vec![0.0f64; n];
        row_pos[i] = 1.0;
        a.extend_from_slice(&row_pos);
        b.push(u_max);

        let mut row_neg = vec![0.0f64; n];
        row_neg[i] = -1.0;
        a.extend_from_slice(&row_neg);
        b.push(u_max);
    }
    for k in 1..horizon {
        for u in 0..nu {
            let cur = k * nu + u;
            let prev = (k - 1) * nu + u;

            let mut row_up = vec![0.0f64; n];
            row_up[cur] = 1.0;
            row_up[prev] = -1.0;
            a.extend_from_slice(&row_up);
            b.push(du_max);

            let mut row_dn = vec![0.0f64; n];
            row_dn[cur] = -1.0;
            row_dn[prev] = 1.0;
            a.extend_from_slice(&row_dn);
            b.push(du_max);
        }
    }

    let m = b.len();
    MpqpRaw {
        n,
        m,
        p,
        k_th: 0,
        n_eq: 0,
        flags: 1,
        h,
        f: vec![0.0; n],
        f_th,
        a,
        b,
        b_th: vec![0.0; m * p],
        thmin,
        thmax,
        ath: Vec::new(),
        bth: Vec::new(),
        eq: Vec::new(),
        meta_json: String::new(),
    }
}

fn build_spring_mass_chain(n_masses: usize, dt: f64) -> (Vec<f64>, Vec<f64>) {
    let nx = 2 * n_masses;
    let nu = n_masses;
    let mut ac = vec![0.0f64; nx * nx];
    let mut bc = vec![0.0f64; nx * nu];
    let damping = 0.25;

    for i in 0..n_masses {
        // dq_i / dt = v_i
        ac[i * nx + (n_masses + i)] = 1.0;
        // dv_i / dt = spring coupling - damping * v_i + u_i
        let v_row = n_masses + i;
        let k_left = if i == 0 { 1.0 } else { 1.0 + 0.2 * (i as f64) };
        let k_right = if i + 1 < n_masses {
            1.0 + 0.2 * ((i + 1) as f64)
        } else {
            0.0
        };
        ac[v_row * nx + i] = -(k_left + k_right);
        if i > 0 {
            ac[v_row * nx + (i - 1)] = k_left;
        }
        if i + 1 < n_masses {
            ac[v_row * nx + (i + 1)] = k_right;
        }
        ac[v_row * nx + v_row] = -damping;
        bc[v_row * nu + i] = 1.0;
    }
    discretize_zoh(&ac, &bc, nx, nu, dt)
}

fn build_synthetic_suite() -> Vec<BenchCase> {
    // 1. Small: 2D double integrator MPC (p=2, n=5, m=18).
    let di_ad = vec![1.0, 0.5, 0.0, 1.0];
    let di_bd = vec![0.125, 0.5];
    let case_small = BenchCase {
        name: "double_integrator_2d",
        seed: 0xB34C_0001_0000_0002,
        raw: build_condensed_mpc(
            &di_ad,
            &di_bd,
            2,
            1,
            5,
            &[2.0, 0.5],
            &[5.0, 2.0],
            &[0.2],
            1.0,
            0.75,
            vec![-4.0, -2.5],
            vec![4.0, 2.5],
        ),
    };

    // 2. Medium: 4D 2-mass coupled spring chain MPC (p=4, n=6, m=20).
    let (sm4_ad, sm4_bd) = build_spring_mass_chain(2, 0.35);
    let case_medium = BenchCase {
        name: "spring_mass_chain_4d",
        seed: 0xB34C_0002_0000_0004,
        raw: build_condensed_mpc(
            &sm4_ad,
            &sm4_bd,
            4,
            2,
            3,
            &[2.5, 2.5, 0.8, 0.8],
            &[5.0, 5.0, 1.5, 1.5],
            &[0.25, 0.25],
            0.8,
            0.6,
            vec![-1.8; 4],
            vec![1.8; 4],
        ),
    };

    // 3. Larger: 6D 3-mass coupled spring chain MPC (p=6, n=6, m=18).
    let (sm6_ad, sm6_bd) = build_spring_mass_chain(3, 0.35);
    let case_large = BenchCase {
        name: "spring_mass_chain_6d",
        seed: 0xB34C_0003_0000_0006,
        raw: build_condensed_mpc(
            &sm6_ad,
            &sm6_bd,
            6,
            3,
            2,
            &[3.0, 3.0, 3.0, 1.0, 1.0, 1.0],
            &[6.0, 6.0, 6.0, 2.0, 2.0, 2.0],
            &[0.15, 0.15, 0.15],
            0.75,
            0.65,
            vec![-1.5; 6],
            vec![1.5; 6],
        ),
    };

    vec![case_small, case_medium, case_large]
}

fn sample_uniform_box(raw: &MpqpRaw, n_queries: usize, seed: u64) -> Vec<f64> {
    let p = raw.p;
    let mut rng = SplitMix64(seed);
    let mut out = Vec::with_capacity(n_queries * p);
    for _ in 0..n_queries {
        for j in 0..p {
            let lo = raw.thmin[j];
            let hi = raw.thmax[j];
            out.push(lo + (hi - lo) * rng.next_unit());
        }
    }
    out
}

fn main() {
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(1);
    let suite = build_synthetic_suite();

    println!(
        "=== empQP Synthetic mpQP Benchmark ({} queries/case, MT={n_threads} threads, KKT audit={KKT_AUDIT_SAMPLES}) ===",
        N_QUERIES
    );
    println!("benchmark                (p,n,m)    n_cr   solve_ms   index_ms   ram_kib   1T_MQ/s   MT_MQ/s    max_kkt");
    println!("{}", "-".repeat(103));

    for case in &suite {
        let name = case.name;
        let raw = &case.raw;
        let (n, m, p) = (raw.n, raw.m, raw.p);

        // 1. Offline explicit solve.
        let settings = SolveSettings {
            threads: n_threads,
            ..SolveSettings::default()
        };
        let t_solve = Instant::now();
        let sol = solve_with_settings(raw, &settings);
        let solve_ms = t_solve.elapsed().as_secs_f64() * 1.0e3;
        assert_eq!(sol.status, SolveStatus::Solved, "{name}: solve failed");
        assert!(sol.n_regions > 0, "{name}: zero regions");

        // 2. Build compact online lookup index.
        let mut idx_cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        idx_cfg.threads = n_threads;
        let t_idx = Instant::now();
        let index = ExactSearchIndex::build(&sol, Some(raw), &idx_cfg)
            .unwrap_or_else(|e| panic!("{name}: index build failed: {e}"));
        let idx_ms = t_idx.elapsed().as_secs_f64() * 1.0e3;
        let mem = index.memory_report();

        // 3. Deterministic query generation + warmup.
        let queries = sample_uniform_box(raw, N_QUERIES, case.seed);
        let mut z_out = vec![0.0f64; N_QUERIES * n];
        let mut regions = vec![u32::MAX; N_QUERIES];
        let warm_n = 4_096usize.min(N_QUERIES);
        index.eval_batch_amac(&queries[..warm_n * p], &mut z_out[..warm_n * n], None);

        // 4. Single-thread batch throughput.
        let t_1t = Instant::now();
        index.eval_batch_amac(&queries, &mut z_out, Some(&mut regions));
        let dt_1t = t_1t.elapsed().as_secs_f64();
        let mqps_1t = (N_QUERIES as f64) / (dt_1t * 1.0e6);

        // 5. Multi-thread batch throughput.
        let t_mt = Instant::now();
        index.eval_batch_parallel(&queries, &mut z_out, Some(&mut regions), n_threads);
        let dt_mt = t_mt.elapsed().as_secs_f64();
        let mqps_mt = (N_QUERIES as f64) / (dt_mt * 1.0e6);

        let misses = regions.iter().filter(|&&r| r == u32::MAX).count();
        assert_eq!(misses, 0, "{name}: explicit misses={misses}");

        // 6. Strided KKT residual check against OnlineSolver + verify_kkt_orig_ws.
        let online = OnlineSolver::from_raw(raw).expect("OnlineSolver::from_raw");
        let mut online_ws = OnlineWorkspace::new(n, m);
        let mut kkt_ws = vec![0.0f64; m + 2 * n];
        let stride = (N_QUERIES / KKT_AUDIT_SAMPLES).max(1);
        let mut max_kkt = 0.0f64;
        let mut max_z_diff = 0.0f64;
        for q in (0..N_QUERIES).step_by(stride).take(KKT_AUDIT_SAMPLES) {
            let th = &queries[q * p..(q + 1) * p];
            let z_eval = &z_out[q * n..(q + 1) * n];
            let (st, _, _, _) = online.solve_at_warm_noalloc(th, None, &mut online_ws);
            assert_eq!(st, OnlineStatus::Optimal, "{name}: ref failed q={q}");
            let kkt = verify_kkt_orig_ws(raw, th, z_eval, &online_ws.lambda, &mut kkt_ws);
            let kkt_res = kkt.max_scaled;
            assert!(
                kkt_res.is_finite() && kkt_res <= 1e-9,
                "{name} q={q}: KKT residual {kkt_res:e} > 1e-9"
            );
            max_kkt = max_kkt.max(kkt_res);
            for i in 0..n {
                max_z_diff = max_z_diff.max((z_eval[i] - online_ws.z[i]).abs());
            }
        }
        assert!(
            max_z_diff <= 1e-9,
            "{name}: max primal diff {max_z_diff:e} > 1e-9"
        );

        let dims = format!("({p},{n},{m})");
        let n_cr = sol.n_regions;
        let ram_kib = mem.total_bytes as f64 / 1024.0;
        println!(
            "{name:<22} {dims:>9} {n_cr:>7} {solve_ms:>10.2} {idx_ms:>10.2} {ram_kib:>9.1} {mqps_1t:>9.2} {mqps_mt:>9.2} {:>10.2e}",
            max_kkt
        );
    }
}
