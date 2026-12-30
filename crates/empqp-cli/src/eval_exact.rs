//! Exact search index benchmark & zero-trust KKT verifier (`eval-exact`) plus shared
//! in-domain query sampling and original-coordinate KKT verification helpers.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_dot, two_sum};
use empqp_core::linalg::verify_kkt_orig_ws;
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::types::{ExplicitSolution, MpqpRaw};
use empqp_online::index::preprocess::{SchurQpCore, INDEX_KKT_CERT_TOL};
use empqp_online::index::CertifiedStaticWcet;
use empqp_online::{
    ExactSearchIndex, IndexBuildConfig, IndexHitTier, IndexMemoryReport, IndexMode, OnlineSolver,
    OnlineStatus, OnlineWorkspace, StaticWcetBounds,
};

use crate::{
    file_id, fmt_f64, has_help_flag, in_raw_domain, json_escape, next_arg, normalize_cli_args,
    parse_usize, resolve_cli_threads, SplitMix64, USAGE,
};

/// Default number of synthetic in-domain queries for `eval-exact` when `--queries-file` is absent.
pub(crate) const DEFAULT_EVAL_EXACT_QUERIES: usize = 10_000;

/// Worker stack size for multi-threaded `eval-exact` throughput runs (`4 MiB`).
const EVAL_EXACT_WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn parse_index_mode(val: &str, flag: &str) -> Result<IndexMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "pareto-slim" | "pareto_slim" | "pareto" => Ok(IndexMode::ParetoSlim),
        "max-speed" | "max_speed" => Ok(IndexMode::MaxSpeed),
        "tondel" | "tondel-ohdd" | "tondel_ohdd" | "ohdd" => Ok(IndexMode::TondelOhdd),
        "ultra-slim" | "ultra_slim" => Ok(IndexMode::UltraSlim),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected pareto-slim|max-speed|tondel|ultra-slim)"
        )),
    }
}

pub(crate) fn index_mode_as_str(mode: IndexMode) -> &'static str {
    match mode {
        IndexMode::ParetoSlim => "pareto-slim",
        IndexMode::MaxSpeed => "max-speed",
        IndexMode::TondelOhdd => "tondel",
        IndexMode::UltraSlim => "ultra-slim",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EvalExactCliArgs {
    pub sol_path: PathBuf,
    pub prob_path: Option<PathBuf>,
    pub mode: IndexMode,
    pub queries: Option<usize>,
    pub queries_file: Option<PathBuf>,
    pub threads: usize,
    pub amac: bool,
    pub verify_kkt: bool,
    pub certify_wcet: Option<usize>,
    pub out_path: Option<PathBuf>,
}

pub(crate) fn parse_eval_exact_args(args: &[String]) -> Result<EvalExactCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let mut sol_path: Option<PathBuf> = None;
    let mut prob_path: Option<PathBuf> = None;
    let mut mode = IndexMode::ParetoSlim;
    let mut queries: Option<usize> = None;
    let mut queries_file: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut amac = false;
    let mut verify_kkt = false;
    let mut certify_wcet: Option<usize> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prob" => {
                prob_path = Some(PathBuf::from(next_arg(args, &mut i, "--prob")?));
            }
            "--mode" => {
                mode = parse_index_mode(&next_arg(args, &mut i, "--mode")?, "--mode")?;
            }
            "--queries" | "--n-queries" => {
                let flag = args[i].clone();
                let n = parse_usize(&next_arg(args, &mut i, &flag)?, &flag)?;
                if n == 0 {
                    return Err(format!("{flag} must be >= 1"));
                }
                queries = Some(n);
            }
            "--queries-file" | "--thetas" => {
                let flag = args[i].clone();
                queries_file = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?;
            }
            "--amac" => amac = true,
            "--verify-kkt" => verify_kkt = true,
            "--certify-wcet" => {
                certify_wcet = Some(parse_usize(
                    &next_arg(args, &mut i, "--certify-wcet")?,
                    "--certify-wcet",
                )?);
            }
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => {
                if sol_path.is_some() {
                    return Err(format!("unexpected argument: {a}"));
                }
                sol_path = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let sol_path = sol_path.ok_or_else(|| format!("missing <sol.empsol>\n{USAGE}"))?;
    if verify_kkt && prob_path.is_none() {
        return Err("--verify-kkt requires --prob <prob.mpqpbin>".to_string());
    }
    Ok(EvalExactCliArgs {
        sol_path,
        prob_path,
        mode,
        queries,
        queries_file,
        threads,
        amac,
        verify_kkt,
        certify_wcet,
        out_path,
    })
}

/// Checked `count * dim` element count for an `f64` buffer, rejecting both element-count and
/// address-space (`isize::MAX`) byte-size overflows cleanly.
pub(crate) fn checked_f64_len(count: usize, dim: usize, label: &str) -> Result<usize, String> {
    let elems = count
        .checked_mul(dim)
        .ok_or_else(|| format!("{label} overflow ({count} * {dim})"))?;
    let bytes = elems
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| format!("{label} byte size overflow ({elems} * 8)"))?;
    if bytes > isize::MAX as usize {
        return Err(format!("{label} byte size ({bytes}) exceeds address space"));
    }
    Ok(elems)
}

/// Fallible heap reservation for user-controlled buffer sizes (returns `Err` instead of aborting
/// the process on out-of-memory).
pub(crate) fn try_vec_with_capacity<T>(cap: usize, label: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).map_err(|_| {
        let bytes = cap.saturating_mul(std::mem::size_of::<T>());
        format!("{label}: unable to allocate {bytes} bytes ({cap} elements)")
    })?;
    Ok(v)
}

/// Fallible filled-vector allocation for user-controlled buffer sizes.
pub(crate) fn try_vec_filled<T: Copy>(len: usize, val: T, label: &str) -> Result<Vec<T>, String> {
    let mut v = try_vec_with_capacity::<T>(len, label)?;
    v.resize(len, val);
    Ok(v)
}

/// Upper bound on total concurrent `ExactSearchIndex` workspace bytes (`1 GiB`), rejecting forged
/// unbacked header dimensions (e.g. `n = u32::MAX` or `m = u32::MAX` in a 120 B `.empqpsol`)
/// immediately without touching physical memory even on high-RAM hosts with overcommit enabled.
const MAX_INDEX_WORKSPACE_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

/// Fallible preflight probe covering `copies` concurrent `ExactSearchIndex` workspaces
/// (`ru: f64[m_pad]`, `ru_f: f32[m_pad]`, `act: u32[m.max(32)]`, `best_z: f64[n]`, and
/// `q_hat`/`q_f32`/`dq_scaled`: `(16 + 4) * p` bytes) plus `extra_bytes` of simultaneously live
/// caller buffers before invoking `make_workspace()`.
pub(crate) fn probe_index_workspace_alloc(
    n: usize,
    m: usize,
    p: usize,
    copies: usize,
    extra_bytes: usize,
    label: &str,
) -> Result<(), String> {
    let m_pad = m
        .checked_add(7)
        .map(|v| (v & !7).max(8))
        .ok_or_else(|| format!("{label}: m ({m}) overflows workspace alignment"))?;
    let ru_bytes = m_pad
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<f32>())
        .ok_or_else(|| format!("{label}: m ({m}) overflows ru buffer size"))?;
    let act_bytes = m
        .max(32)
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| format!("{label}: m ({m}) overflows active-set buffer size"))?;
    let z_bytes = n
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| format!("{label}: n ({n}) overflows primal scratch size"))?;
    let p_bytes = p
        .checked_mul(2 * std::mem::size_of::<f64>() + std::mem::size_of::<f32>())
        .ok_or_else(|| format!("{label}: p ({p}) overflows query scratch size"))?;
    let per_ws = ru_bytes
        .checked_add(act_bytes)
        .and_then(|v| v.checked_add(z_bytes))
        .and_then(|v| v.checked_add(p_bytes))
        .ok_or_else(|| format!("{label}: per-workspace byte size overflow"))?;
    let ws_total = per_ws
        .checked_mul(copies.max(1))
        .ok_or_else(|| format!("{label}: total workspace byte size overflow"))?;
    if ws_total > MAX_INDEX_WORKSPACE_TOTAL_BYTES {
        return Err(format!(
            "{label}: workspace footprint ({ws_total} bytes for n={n}, m={m}, p={p}, copies={}) exceeds safety limit ({MAX_INDEX_WORKSPACE_TOTAL_BYTES} bytes)",
            copies.max(1)
        ));
    }
    let peak_bytes = ws_total
        .checked_add(extra_bytes)
        .ok_or_else(|| format!("{label}: peak allocation byte size overflow"))?;
    let probe = try_vec_with_capacity::<u8>(peak_bytes, label)?;
    drop(probe);
    Ok(())
}

/// Generate deterministic in-domain uniform i.i.d. query vectors (`n_queries * p` f64 values).
///
/// Uses `sol.theta_center` and `sol.theta_scale` (or `[raw.thmin, raw.thmax]` when `raw` is
/// supplied), rejection-sampling inside `A_th theta <= b_th` with a bounded per-query budget when
/// `raw` has `k_th > 0`, falling back cleanly to interior region perturbations on ultra-thin
/// parameter polytopes.
pub(crate) fn sample_in_domain_queries(
    sol: &ExplicitSolution,
    raw_opt: Option<&MpqpRaw>,
    n_queries: usize,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let p = sol.p;
    let nr = sol.n_regions;
    let total_elems = checked_f64_len(n_queries, p, "n_queries * p")?;
    let mut rng = SplitMix64::new(seed);
    let mut out = try_vec_with_capacity::<f64>(total_elems, "in-domain queries")?;
    let mut pt = vec![0.0f64; p];

    const REJECT_BUDGET: usize = 64;
    let has_poly = raw_opt.is_some_and(|r| r.k_th > 0);

    for q in 0..n_queries {
        let mut found = false;
        let max_trials = if has_poly { REJECT_BUDGET } else { 1 };
        for _ in 0..max_trials {
            if let Some(raw) = raw_opt {
                for j in 0..p {
                    let lo = raw.thmin[j];
                    let hi = raw.thmax[j];
                    pt[j] = lo + (hi - lo) * rng.next_unit();
                }
                if !has_poly || in_raw_domain(raw, &pt) {
                    found = true;
                    break;
                }
            } else {
                for j in 0..p {
                    let c = sol.theta_center.get(j).copied().unwrap_or(0.0);
                    let s = sol.theta_scale.get(j).copied().unwrap_or(1.0);
                    pt[j] = c + s * rng.next_sym();
                }
                found = true;
                break;
            }
        }

        if !found {
            if nr > 0 {
                let r = (rng.next_u64() as usize).wrapping_add(q) % nr;
                let ctr = sol.region_cheb_center(r);
                let rad = sol.cheb_radii_norm[r].clamp(0.0, 0.5);
                let mut n2 = 0.0f64;
                for j in 0..p {
                    let v = rng.next_sym();
                    pt[j] = v;
                    n2 = fmadd(v, v, n2);
                }
                let inv_n = if n2 > 1e-20 { 1.0 / n2.sqrt() } else { 0.0 };
                let step = 0.35 * rad * rng.next_unit();
                for j in 0..p {
                    let s = sol.theta_scale.get(j).copied().unwrap_or(1.0);
                    pt[j] = fmadd(s * pt[j] * inv_n, step, ctr[j]);
                }
                if let Some(raw) = raw_opt {
                    if !in_raw_domain(raw, &pt) {
                        pt.copy_from_slice(ctr);
                    }
                }
            } else {
                return Err(
                    "failed to sample in-domain query: empty solution (n_regions == 0) with restrictive polyhedral parameter constraints"
                        .to_string(),
                );
            }
        }
        out.extend_from_slice(&pt);
    }
    Ok(out)
}

/// Load raw little-endian `f64` query vectors (`n_q * p * 8` bytes) from disk.
pub(crate) fn load_queries_file_f64(
    path: &Path,
    p: usize,
    max_queries: Option<usize>,
) -> Result<Vec<f64>, String> {
    if p == 0 {
        return Err("cannot load queries file for p = 0".to_string());
    }
    if max_queries == Some(0) {
        return Err("--queries must be >= 1".to_string());
    }
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let stride = p
        .checked_mul(8)
        .ok_or_else(|| "query vector byte stride overflow".to_string())?;
    if bytes.is_empty() || bytes.len() % stride != 0 {
        return Err(format!(
            "{}: file size {} bytes is not a positive multiple of p*8 ({stride})",
            path.display(),
            bytes.len()
        ));
    }
    let file_nq = bytes.len() / stride;
    let n_q = match max_queries {
        Some(req) if req > file_nq => {
            return Err(format!(
                "--queries {req} exceeds query count {file_nq} in {}",
                path.display()
            ));
        }
        Some(req) => req,
        None => file_nq,
    };
    let n_elems = checked_f64_len(n_q, p, "n_q * p")?;
    let n_bytes = n_elems
        .checked_mul(8)
        .ok_or_else(|| "query buffer byte size overflow".to_string())?;
    let mut out = try_vec_with_capacity::<f64>(n_elems, "queries file")?;
    for (idx, &arr) in bytes[..n_bytes].as_chunks::<8>().0.iter().enumerate() {
        let v = f64::from_le_bytes(arr);
        if !v.is_finite() {
            let q = idx / p;
            let coord = idx % p;
            return Err(format!(
                "{}: non-finite query coordinate ({v}) at query {q}, coord {coord}",
                path.display()
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Zero-trust original-coordinate KKT verification summary over a batch of evaluated queries.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct BatchKktReport {
    pub kkt_errors: usize,
    pub max_kkt_res: f64,
    pub checked_hits: usize,
    pub infeasible_misses: usize,
    pub ood_misses: usize,
}

pub(crate) fn solve_nonneg_dual_lp(
    raw: &MpqpRaw,
    is_eq: &[bool],
    rows: &[usize],
    rhs: &[f64],
    s_d: f64,
) -> Option<Vec<f64>> {
    let (n, k) = (raw.n, rows.len());
    if k == 0 {
        return Some(Vec::new());
    }
    let d = k + 1;
    let mut c = vec![0.0f64; d];
    c[k] = 1.0;
    let mut lp_a = Vec::with_capacity(2 * n * d);
    let mut lp_b = Vec::with_capacity(2 * n);
    for j in 0..n {
        for &sgn in &[1.0f64, -1.0] {
            for &r_idx in rows {
                lp_a.push(sgn * raw.a[r_idx * n + j]);
            }
            lp_a.push(-1.0);
            lp_b.push(sgn * rhs[j]);
        }
    }
    let big = (1e8 * s_d).min(1e12);
    let lb: Vec<f64> = (0..d)
        .map(|idx| {
            if idx < k && is_eq[rows[idx]] {
                -big
            } else {
                0.0
            }
        })
        .collect();
    let ub = vec![big; d];
    let mut lp = DualSimplexLp::with_box_bounds(d, &c, &lp_a, &lp_b, &lb, &ub);
    let cert = lp.solve();
    (cert.status == LpStatus::Optimal && cert.x.iter().all(|v| v.is_finite()))
        .then(|| cert.x[0..k].to_vec())
}

pub(crate) fn compute_point_scales_and_residuals(
    raw: &MpqpRaw,
    theta: &[f64],
    z: &[f64],
    primal_res: &mut [f64],
    neg_grad: &mut [f64],
    h_row: &mut [f64],
) -> (f64, f64) {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let mut rhs_inf = 0.0f64;
    for i in 0..m {
        let (az_hi, az_lo) = eft_dot(&raw.a[i * n..(i + 1) * n], z);
        let (bt_hi, bt_lo) = eft_dot(&raw.b_th[i * p..(i + 1) * p], theta);
        let (b_hi, b_lo) = two_sum(raw.b[i], bt_hi);
        let rhs_i = b_hi + (b_lo + bt_lo);
        rhs_inf = rhs_inf.max(rhs_i.abs());
        let (s1, e1) = two_sum(-raw.b[i], -bt_hi);
        let (s2, e2) = two_sum(s1, az_hi);
        primal_res[i] = s2 + (e1 + e2 - bt_lo + az_lo);
    }
    let s_p = 1.0 + rhs_inf;

    let mut h_inf = 0.0f64;
    let mut lin_inf = 0.0f64;
    for i in 0..n {
        let mut row_s = 0.0f64;
        for j in 0..n {
            let hij = raw.h_sym(i, j);
            h_row[j] = hij;
            row_s += hij.abs();
        }
        h_inf = h_inf.max(row_s);
        let (hz_hi, hz_lo) = eft_dot(h_row, z);
        let (ft_hi, ft_lo) = eft_dot(&raw.f_th[i * p..(i + 1) * p], theta);
        let (c_hi, c_lo) = two_sum(raw.f[i], ft_hi);
        lin_inf = lin_inf.max((c_hi + (c_lo + ft_lo)).abs());
        let (s2, e2) = two_sum(c_hi, hz_hi);
        neg_grad[i] = -(s2 + (c_lo + e2 + ft_lo + hz_lo));
    }
    let s_d = 1.0 + h_inf + lin_inf;
    (s_p, s_d)
}

/// Verify a single evaluated `(theta, z, region_opt)` against `raw` using zero-trust
/// `empqp_core::linalg::verify_kkt_orig_ws`.
#[allow(clippy::too_many_arguments)]
fn verify_single_query_kkt(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    qp_core: Option<&SchurQpCore>,
    is_eq: &[bool],
    theta: &[f64],
    z: &[f64],
    region_u32: u32,
    kkt_tol: f64,
    tier: CpuTier,
    ru_buf: &mut [f64],
    lam_w: &mut Vec<f64>,
    lam_full: &mut [f64],
    z_tmp: &mut [f64],
    kkt_ws: &mut [f64],
    act_buf: &mut Vec<u32>,
    primal_res: &mut [f64],
    neg_grad: &mut [f64],
    h_row: &mut [f64],
    tight_rows: &mut Vec<usize>,
    online_opt: &mut Option<(OnlineSolver, OnlineWorkspace)>,
    report: &mut BatchKktReport,
) {
    let (n, m) = (raw.n, raw.m);
    if region_u32 == u32::MAX {
        if !in_raw_domain(raw, theta) {
            report.ood_misses += 1;
            return;
        }
        if online_opt.is_none() {
            if let Ok(solver) = OnlineSolver::from_raw(raw) {
                let ws = OnlineWorkspace::new(n, m);
                *online_opt = Some((solver, ws));
            }
        }
        if let Some((solver, ws)) = online_opt.as_mut() {
            let (st, _, _, _) = solver.solve_at_warm_noalloc(theta, None, ws);
            if st == OnlineStatus::Infeasible {
                report.infeasible_misses += 1;
                return;
            }
        }
        report.kkt_errors += 1;
        report.max_kkt_res = f64::INFINITY;
        return;
    }

    report.checked_hits += 1;
    let r = region_u32 as usize;
    if r >= sol.n_regions || !z.iter().all(|v| v.is_finite()) {
        report.kkt_errors += 1;
        report.max_kkt_res = f64::INFINITY;
        return;
    }

    act_buf.clear();
    for &c in sol.region_active_set(r) {
        let ci = c as usize;
        if ci < m && !is_eq[ci] {
            act_buf.push(c);
        }
    }

    let mut best_res = f64::INFINITY;

    // Path A: Fast Schur/saddle dual reconstruction (strict convex QPs), ALWAYS audited by
    // zero-trust `verify_kkt_orig_ws` on the *evaluated* `z` (never replacing `z`).
    if let Some(qp) = qp_core {
        let k = act_buf.len();
        lam_w.resize(k, 0.0);
        let mut vl = [0u64; 2];
        let mut vs = [0u64; 2];
        qp.compute_ru(theta, ru_buf, None, &mut vl, &mut vs, tier);
        if k == 0 || qp.solve_ldlt_f64(act_buf, ru_buf, lam_w).is_ok() {
            for lv in lam_w.iter_mut() {
                if *lv < 0.0 {
                    *lv = 0.0;
                }
            }
            qp.fill_full_lambda_from_schur(theta, act_buf, lam_w, lam_full);
            let kr = verify_kkt_orig_ws(raw, theta, z, lam_full, kkt_ws);
            if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                best_res = kr.max_scaled;
            }
            if best_res <= kkt_tol {
                report.max_kkt_res = report.max_kkt_res.max(best_res);
                return;
            }
        }

        if qp.solve_saddle_exact(theta, act_buf, z_tmp, None, Some(lam_full)) {
            for i in 0..m {
                if !is_eq[i] && lam_full[i] < 0.0 {
                    lam_full[i] = 0.0;
                }
            }
            let kr = verify_kkt_orig_ws(raw, theta, z, lam_full, kkt_ws);
            if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                best_res = kr.max_scaled;
            }
            if best_res <= kkt_tol {
                report.max_kkt_res = report.max_kkt_res.max(best_res);
                return;
            }
        }
    }

    // Path B: General zero-trust dual cone LP over declared active set, then tight constraints at
    // `(theta, z)`. Handles dual degeneracy, boundary ties, LPs, PSD-QPs, and FP32 I/O cleanly.
    let (s_p, s_d) = compute_point_scales_and_residuals(raw, theta, z, primal_res, neg_grad, h_row);

    let mut try_dual_lp_rows = |rows: &[usize], best: &mut f64| -> bool {
        if rows.is_empty() {
            lam_full.fill(0.0);
            let kr = verify_kkt_orig_ws(raw, theta, z, lam_full, kkt_ws);
            if kr.max_scaled.is_finite() && kr.max_scaled < *best {
                *best = kr.max_scaled;
            }
            return *best <= kkt_tol;
        }
        if let Some(y) = solve_nonneg_dual_lp(raw, is_eq, rows, neg_grad, s_d) {
            lam_full.fill(0.0);
            for (ci, &r_idx) in rows.iter().enumerate() {
                let v = if !is_eq[r_idx] && y[ci] < 0.0 {
                    0.0
                } else {
                    y[ci]
                };
                lam_full[r_idx] = v;
            }
            let kr = verify_kkt_orig_ws(raw, theta, z, lam_full, kkt_ws);
            if kr.max_scaled.is_finite() && kr.max_scaled < *best {
                *best = kr.max_scaled;
            }
        }
        *best <= kkt_tol
    };

    // 1) Declared active set + equalities first (avoids near-tight inactive constraints).
    tight_rows.clear();
    for &e in &raw.eq {
        if (e as usize) < m {
            tight_rows.push(e as usize);
        }
    }
    for &c in act_buf.iter() {
        tight_rows.push(c as usize);
    }
    tight_rows.sort_unstable();
    tight_rows.dedup();
    let mut certified = try_dual_lp_rows(tight_rows, &mut best_res);

    // 2) Strictly tight constraints at `z`, then widened tight constraints for boundary/F32 cases.
    if !certified {
        for mult in [2.0 * kkt_tol, (1e-6f64).max(10.0 * kkt_tol)] {
            let tight_tol = mult * s_p;
            tight_rows.clear();
            for i in 0..m {
                if is_eq[i] || primal_res[i].abs() <= tight_tol {
                    tight_rows.push(i);
                }
            }
            if try_dual_lp_rows(tight_rows, &mut best_res) {
                certified = true;
                break;
            }
        }
    }

    if certified {
        report.max_kkt_res = report.max_kkt_res.max(best_res);
    } else {
        report.kkt_errors += 1;
        report.max_kkt_res = report.max_kkt_res.max(best_res);
    }
}

/// Run zero-trust original-coordinate KKT verification across a full evaluated batch.
pub(crate) fn verify_batch_kkt_orig(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    qp_core: Option<&SchurQpCore>,
    thetas: &[f64],
    z_all: &[f64],
    regions: &[u32],
    kkt_tol: f64,
) -> BatchKktReport {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let n_q = regions.len();
    let mut report = BatchKktReport::default();
    if n_q == 0 || n == 0 || p == 0 {
        return report;
    }
    let mut is_eq = vec![false; m];
    for &e in &raw.eq {
        if (e as usize) < m {
            is_eq[e as usize] = true;
        }
    }

    let tier = CpuTier::active();
    let m_pad = qp_core.map_or((m + 3) & !3, |q| q.m_pad);
    let mut ru_buf = vec![0.0f64; m_pad.max(4)];
    let mut lam_w = Vec::with_capacity(n + 4);
    let mut lam_full = vec![0.0f64; m];
    let mut z_tmp = vec![0.0f64; n];
    let mut kkt_ws = vec![0.0f64; m + 2 * n];
    let mut act_buf = Vec::with_capacity(n + 4);
    let mut primal_res = vec![0.0f64; m];
    let mut neg_grad = vec![0.0f64; n];
    let mut h_row = vec![0.0f64; n];
    let mut tight_rows = Vec::with_capacity(m.min(n + 8));
    let mut online_opt: Option<(OnlineSolver, OnlineWorkspace)> = None;

    for q in 0..n_q {
        verify_single_query_kkt(
            raw,
            sol,
            qp_core,
            &is_eq,
            &thetas[q * p..(q + 1) * p],
            &z_all[q * n..(q + 1) * n],
            regions[q],
            kkt_tol,
            tier,
            &mut ru_buf,
            &mut lam_w,
            &mut lam_full,
            &mut z_tmp,
            &mut kkt_ws,
            &mut act_buf,
            &mut primal_res,
            &mut neg_grad,
            &mut h_row,
            &mut tight_rows,
            &mut online_opt,
            &mut report,
        );
    }
    report
}

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct TierCounts {
    pub tier1_hot: usize,
    pub tier1_cold_or_nbr: usize,
    pub tier2_bvh: usize,
    pub ohdd: usize,
    pub miss: usize,
}

#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct LatencyStatsNs {
    pub mean_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub p999_ns: f64,
    pub max_ns: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_eval_exact_jsonl(
    id: &str,
    mode: IndexMode,
    n_queries: usize,
    eff_threads: usize,
    amac: bool,
    verify_kkt: bool,
    build_s: f64,
    mem: &IndexMemoryReport,
    wcet: &StaticWcetBounds,
    lat: &LatencyStatsNs,
    amac_mean_ns: Option<f64>,
    wall_ms: f64,
    mqps: f64,
    tiers: &TierCounts,
    kkt: Option<&BatchKktReport>,
    cert_wcet: Option<(f64, &CertifiedStaticWcet)>,
) -> String {
    let amac_str = amac_mean_ns.map_or_else(|| "null".to_string(), fmt_f64);
    let (kkt_err_str, max_kkt_str) = match kkt {
        Some(rep) => (rep.kkt_errors.to_string(), fmt_f64(rep.max_kkt_res)),
        None => ("null".to_string(), "null".to_string()),
    };
    let cert_fields = match cert_wcet {
        Some((cert_s, c)) => format!(
            ",\"cert_s\":{},\"cert_splits_done\":{},\"cert_active_cells\":{},\"cert_max_supernode_hops\":{},\"cert_max_t1_cands\":{},\"cert_max_bvh_nodes\":{},\"cert_max_bvh_leaves\":{},\"cert_max_bvh_cands\":{},\"cert_max_exact_hrep_survivors\":{},\"cert_max_ohdd_depth\":{},\"cert_max_ohdd_leaf_regions\":{},\"cert_max_total_flops\":{},\"cert_witness_bvh_nodes\":{},\"cert_witness_bvh_leaves\":{},\"cert_witness_bvh_cands\":{},\"cert_witness_hrep_survivors\":{}",
            fmt_f64(cert_s),
            c.splits_done,
            c.active_cells,
            c.cert_max_supernode_hops,
            c.cert_max_t1_cands,
            c.cert_max_bvh_nodes,
            c.cert_max_bvh_leaves,
            c.cert_max_bvh_cands,
            c.cert_max_exact_hrep_survivors,
            c.cert_max_ohdd_depth,
            c.cert_max_ohdd_leaf_regions,
            c.cert_max_total_flops,
            c.witness_bvh_nodes,
            c.witness_bvh_leaves,
            c.witness_bvh_cands,
            c.witness_hrep_survivors,
        ),
        None => ",\"cert_s\":null,\"cert_splits_done\":null,\"cert_active_cells\":null,\"cert_max_supernode_hops\":null,\"cert_max_t1_cands\":null,\"cert_max_bvh_nodes\":null,\"cert_max_bvh_leaves\":null,\"cert_max_bvh_cands\":null,\"cert_max_exact_hrep_survivors\":null,\"cert_max_ohdd_depth\":null,\"cert_max_ohdd_leaf_regions\":null,\"cert_max_total_flops\":null,\"cert_witness_bvh_nodes\":null,\"cert_witness_bvh_leaves\":null,\"cert_witness_bvh_cands\":null,\"cert_witness_hrep_survivors\":null".to_string(),
    };
    format!(
        "{{\"id\":{},\"mode\":{},\"n_regions\":{},\"n\":{},\"m\":{},\"p\":{},\"queries\":{},\"threads\":{},\"amac\":{},\"verify_kkt\":{},\"build_s\":{},\"total_bytes\":{},\"bytes_per_region\":{},\"super_tree_bytes\":{},\"hot_hrep_bytes\":{},\"hot_law_bytes\":{},\"cold_hrep_i8_bytes\":{},\"bvh_bytes\":{},\"ohdd_bytes\":{},\"active_sets_bytes\":{},\"qp_core_bytes\":{},\"exact_hrep_fallback_bytes\":{},\"super_tree_max_depth\":{},\"bvh_max_depth\":{},\"bvh_leaf_size\":{},\"ohdd_max_depth\":{},\"ohdd_max_leaf_size\":{},\"ohdd_worst_case_dot_flops\":{},\"max_active_set_size\":{},\"hot_regions\":{},\"l3_hot_regions\":{},\"cold_regions\":{},\"mean_ns\":{},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"p999_ns\":{},\"max_ns\":{},\"amac_mean_ns\":{},\"wall_ms\":{},\"mqps\":{},\"tier1_hot\":{},\"tier1_cold_or_nbr\":{},\"tier2_bvh\":{},\"ohdd\":{},\"miss\":{},\"kkt_errors\":{},\"max_kkt_res\":{}{cert_fields}}}",
        json_escape(id),
        json_escape(index_mode_as_str(mode)),
        wcet.n_regions,
        wcet.n,
        wcet.m,
        wcet.p,
        n_queries,
        eff_threads,
        amac,
        verify_kkt,
        fmt_f64(build_s),
        mem.total_bytes,
        fmt_f64(mem.bytes_per_region),
        mem.super_tree_bytes,
        mem.hot_hrep_bytes,
        mem.hot_law_bytes,
        mem.cold_hrep_i8_bytes,
        mem.bvh_bytes,
        mem.ohdd_bytes,
        mem.active_sets_bytes,
        mem.qp_core_bytes,
        mem.exact_hrep_fallback_bytes,
        wcet.super_tree_max_depth,
        wcet.bvh_max_depth,
        wcet.bvh_leaf_size,
        wcet.ohdd_max_depth,
        wcet.ohdd_max_leaf_size,
        wcet.ohdd_worst_case_dot_flops,
        wcet.max_active_set_size,
        wcet.hot_regions,
        wcet.l3_hot_regions,
        wcet.cold_regions,
        fmt_f64(lat.mean_ns),
        fmt_f64(lat.p50_ns),
        fmt_f64(lat.p95_ns),
        fmt_f64(lat.p99_ns),
        fmt_f64(lat.p999_ns),
        fmt_f64(lat.max_ns),
        amac_str,
        fmt_f64(wall_ms),
        fmt_f64(mqps),
        tiers.tier1_hot,
        tiers.tier1_cold_or_nbr,
        tiers.tier2_bvh,
        tiers.ohdd,
        tiers.miss,
        kkt_err_str,
        max_kkt_str,
    )
}

fn run_multithreaded_throughput(
    index: &ExactSearchIndex,
    queries: &[f64],
    n_q: usize,
    eff_threads: usize,
    use_amac: bool,
) -> Result<(f64, f64), String> {
    let (n, p) = (index.domain().n, index.domain().p);
    let n_workers = eff_threads.min(n_q).max(1);
    let chunk_q = n_q.div_ceil(n_workers);
    let z_len = checked_f64_len(n_q, n, "n_q * n")?;
    let mut z_mt = try_vec_filled(z_len, 0.0f64, "eval-exact multithreaded z output")?;

    let mut slices: Vec<(&[f64], &mut [f64])> = Vec::with_capacity(n_workers);
    let mut rem_z = z_mt.as_mut_slice();
    let mut q0 = 0usize;
    while q0 < n_q {
        let take = chunk_q.min(n_q - q0);
        let th_slice = &queries[q0 * p..(q0 + take) * p];
        let (zh, zt) = rem_z.split_at_mut(take * n);
        slices.push((th_slice, zh));
        rem_z = zt;
        q0 += take;
    }

    let t0 = Instant::now();
    std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::with_capacity(slices.len());
        for (th_chunk, z_chunk) in slices {
            let h = std::thread::Builder::new()
                .stack_size(EVAL_EXACT_WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    if use_amac {
                        index.eval_batch_amac(th_chunk, z_chunk, None);
                    } else {
                        let mut ws = index.make_workspace();
                        let count = th_chunk.len() / p;
                        for i in 0..count {
                            let _ = index.eval_into(
                                &th_chunk[i * p..(i + 1) * p],
                                &mut z_chunk[i * n..(i + 1) * n],
                                &mut ws,
                            );
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn eval-exact worker thread: {e}"))?;
            handles.push(h);
        }
        for h in handles {
            h.join()
                .map_err(|_| "eval-exact worker thread panicked".to_string())?;
        }
        Ok(())
    })?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1.0e3;
    let mqps = if wall_ms > 0.0 {
        (n_q as f64) / (wall_ms * 1.0e3)
    } else {
        0.0
    };
    Ok((wall_ms, mqps))
}

pub(crate) fn cmd_eval_exact(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_eval_exact_args(args)?;
    let sol = ExplicitSolution::load_empqpsol(&parsed.sol_path)?;
    let raw_opt = match &parsed.prob_path {
        Some(p) => {
            let raw = MpqpRaw::load_mpqpbin(p)?;
            if raw.n != sol.n || raw.m != sol.m || raw.p != sol.p {
                return Err(format!(
                    "dimension mismatch between prob ({},{},{}) and sol ({},{},{})",
                    raw.n, raw.m, raw.p, sol.n, sol.m, sol.p
                ));
            }
            Some(raw)
        }
        None => None,
    };

    let eff_threads = resolve_cli_threads(parsed.threads);
    let mut cfg = IndexBuildConfig::for_mode(parsed.mode);
    cfg.threads = eff_threads;

    let t_build = Instant::now();
    let index = ExactSearchIndex::build(&sol, raw_opt.as_ref(), &cfg)?;
    let build_s = t_build.elapsed().as_secs_f64();

    let mem = index.memory_report();
    let wcet = index.wcet_bounds();
    let (n, p) = (sol.n, sol.p);

    let queries = match &parsed.queries_file {
        Some(qpath) => load_queries_file_f64(qpath, p, parsed.queries)?,
        None => {
            let n_q = parsed.queries.unwrap_or(DEFAULT_EVAL_EXACT_QUERIES);
            sample_in_domain_queries(&sol, raw_opt.as_ref(), n_q, 0xE7A1_E0AC_7123_4567)?
        }
    };
    let n_q = queries.len() / p;
    if n_q == 0 {
        return Err("query set is empty".to_string());
    }
    let z_len = checked_f64_len(n_q, n, "n_q * n")?;

    // Guard against forged huge `sol.n`/`sol.m`/`sol.p` or huge `--queries` triggering an
    // infallible workspace/output abort across main, AMAC, and multi-threaded workers.
    let ws_copies = if eff_threads > 1 {
        eff_threads
            .checked_add(if parsed.amac { eff_threads } else { 1 })
            .ok_or_else(|| "eval-exact workspace copy count overflow".to_string())?
    } else if parsed.amac {
        2
    } else {
        1
    };
    let z_buf_bytes = z_len
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| "eval-exact z output byte size overflow".to_string())?;
    let z_tmp_bytes = n
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| "eval-exact z scratch byte size overflow".to_string())?;
    let reg_bytes = n_q
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "eval-exact region buffer byte size overflow".to_string())?;
    let lat_bytes = n_q
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| "eval-exact latency buffer byte size overflow".to_string())?;
    let live_z_copies = 1usize + usize::from(parsed.amac) + usize::from(eff_threads > 1);
    let live_reg_copies = 1usize + usize::from(parsed.amac);
    let extra_bytes = z_buf_bytes
        .checked_mul(live_z_copies)
        .and_then(|v| v.checked_add(z_tmp_bytes))
        .and_then(|v| v.checked_add(reg_bytes.checked_mul(live_reg_copies)?))
        .and_then(|v| v.checked_add(lat_bytes))
        .ok_or_else(|| "eval-exact peak buffer byte size overflow".to_string())?;
    probe_index_workspace_alloc(
        n,
        sol.m,
        p,
        ws_copies,
        extra_bytes,
        "eval-exact index workspace",
    )?;

    let mut ws = index.make_workspace();
    let mut z_tmp = try_vec_filled(n, 0.0f64, "eval-exact z scratch")?;

    // Warmup before timing.
    let warm_n = n_q.min(256);
    for q in 0..warm_n {
        let _ = index.eval_into(&queries[q * p..(q + 1) * p], &mut z_tmp, &mut ws);
    }

    // Single-thread Pass 1: unbiased total wall time (`mean_ns`), tier hits, and output capture.
    let mut z_single = try_vec_filled(z_len, 0.0f64, "eval-exact z output")?;
    let mut reg_single = try_vec_filled(n_q, u32::MAX, "eval-exact region output")?;
    let mut tiers = TierCounts::default();
    let t_st = Instant::now();
    for q in 0..n_q {
        let th = &queries[q * p..(q + 1) * p];
        let res = index.eval_into(th, &mut z_single[q * n..(q + 1) * n], &mut ws);
        reg_single[q] = res.region_idx.map_or(u32::MAX, |r| r as u32);
        match res.tier {
            IndexHitTier::Tier1Hot => tiers.tier1_hot += 1,
            IndexHitTier::Tier1ColdOrNeighbor => tiers.tier1_cold_or_nbr += 1,
            IndexHitTier::Tier2Bvh => tiers.tier2_bvh += 1,
            IndexHitTier::TondelOhdd => tiers.ohdd += 1,
            IndexHitTier::Miss => tiers.miss += 1,
        }
    }
    let st_ns = t_st.elapsed().as_nanos() as f64;
    let st_wall_ms = st_ns * 1.0e-6;
    let mean_ns = st_ns / (n_q as f64);

    // Single-thread Pass 2: per-query latency percentiles (`p50`, `p95`, `p99`, `p999`, `max`).
    let mut latencies_ns = try_vec_with_capacity::<u64>(n_q, "eval-exact latencies")?;
    for q in 0..n_q {
        let th = &queries[q * p..(q + 1) * p];
        let t0 = Instant::now();
        let _ = index.eval_into(th, &mut z_tmp, &mut ws);
        let dt_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        latencies_ns.push(dt_ns);
    }
    latencies_ns.sort_unstable();
    let last_idx = latencies_ns.len() - 1;
    let lat = LatencyStatsNs {
        mean_ns,
        p50_ns: latencies_ns[(last_idx * 50) / 100] as f64,
        p95_ns: latencies_ns[(last_idx * 95) / 100] as f64,
        p99_ns: latencies_ns[(last_idx * 99) / 100] as f64,
        p999_ns: latencies_ns[(last_idx * 999) / 1000] as f64,
        max_ns: latencies_ns[last_idx] as f64,
    };

    // Optional 12-way AMAC batched evaluation.
    let mut z_amac_opt: Option<(Vec<f64>, Vec<u32>)> = None;
    let mut amac_wall_ms = st_wall_ms;
    let amac_mean_ns = if parsed.amac {
        let warm_z_len = checked_f64_len(warm_n, n, "warm_n * n")?;
        let warm_p_len = checked_f64_len(warm_n, p, "warm_n * p")?;
        let mut z_warm = try_vec_filled(warm_z_len, 0.0f64, "eval-exact amac warmup")?;
        index.eval_batch_amac(&queries[..warm_p_len], &mut z_warm, None);

        let mut z_amac = try_vec_filled(z_len, 0.0f64, "eval-exact amac z output")?;
        let mut reg_amac = try_vec_filled(n_q, u32::MAX, "eval-exact amac region output")?;
        let t_am = Instant::now();
        index.eval_batch_amac(&queries, &mut z_amac, Some(&mut reg_amac));
        let am_ns = t_am.elapsed().as_nanos() as f64;
        amac_wall_ms = am_ns * 1.0e-6;
        z_amac_opt = Some((z_amac, reg_amac));
        Some(am_ns / (n_q as f64))
    } else {
        None
    };

    // Throughput pass: multi-threaded `std::thread::scope` (`4 MiB` stacks) when `threads > 1`.
    let (wall_ms, mqps) = if eff_threads > 1 {
        run_multithreaded_throughput(&index, &queries, n_q, eff_threads, parsed.amac)?
    } else {
        let w = if parsed.amac {
            amac_wall_ms
        } else {
            st_wall_ms
        };
        let m_qps = if w > 0.0 {
            (n_q as f64) / (w * 1.0e3)
        } else {
            0.0
        };
        (w, m_qps)
    };

    // Optional zero-trust original-coordinate KKT verification (`empqp_core::linalg::verify_kkt_orig`).
    let kkt_report = if parsed.verify_kkt {
        let raw = raw_opt
            .as_ref()
            .ok_or_else(|| "--verify-kkt requires --prob <prob.mpqpbin>".to_string())?;
        let mut rep = verify_batch_kkt_orig(
            raw,
            &sol,
            index.qp_core(),
            &queries,
            &z_single,
            &reg_single,
            INDEX_KKT_CERT_TOL,
        );
        // When `--amac` was also requested, verify any AMAC output that differs from single-thread.
        if let Some((ref z_am, ref reg_am)) = z_amac_opt {
            let mut diff_thetas = Vec::new();
            let mut diff_z = Vec::new();
            let mut diff_regs = Vec::new();
            for q in 0..n_q {
                let z0 = &z_single[q * n..(q + 1) * n];
                let z1 = &z_am[q * n..(q + 1) * n];
                let mut same = reg_am[q] == reg_single[q];
                if same {
                    for i in 0..n {
                        if !z1[i].is_finite() || (z1[i] - z0[i]).abs() > 1e-13 {
                            same = false;
                            break;
                        }
                    }
                }
                if !same {
                    diff_thetas.extend_from_slice(&queries[q * p..(q + 1) * p]);
                    diff_z.extend_from_slice(z1);
                    diff_regs.push(reg_am[q]);
                }
            }
            if !diff_regs.is_empty() {
                let am_rep = verify_batch_kkt_orig(
                    raw,
                    &sol,
                    index.qp_core(),
                    &diff_thetas,
                    &diff_z,
                    &diff_regs,
                    INDEX_KKT_CERT_TOL,
                );
                rep.kkt_errors += am_rep.kkt_errors;
                rep.max_kkt_res = rep.max_kkt_res.max(am_rep.max_kkt_res);
            }
        }
        Some(rep)
    } else {
        None
    };

    // Optional offline spatial Branch-and-Bound static WCET certification (runs after timing).
    let cert_wcet = parsed.certify_wcet.map(|max_splits| {
        let t_cert = Instant::now();
        let cert = index.certify_static_wcet(max_splits);
        let cert_s = t_cert.elapsed().as_secs_f64();
        (cert_s, cert)
    });

    let id = file_id(&parsed.sol_path);
    let line = format_eval_exact_jsonl(
        &id,
        parsed.mode,
        n_q,
        eff_threads,
        parsed.amac,
        parsed.verify_kkt,
        build_s,
        &mem,
        &wcet,
        &lat,
        amac_mean_ns,
        wall_ms,
        mqps,
        &tiers,
        kkt_report.as_ref(),
        cert_wcet.as_ref().map(|(s, c)| (*s, c)),
    );
    println!("{line}");

    if let Some(ref out) = parsed.out_path {
        if let Some(par) = out.parent().filter(|par| !par.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?;
        }
        let mut f = File::create(out).map_err(|e| format!("{}: {e}", out.display()))?;
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
    }

    if let Some(ref rep) = kkt_report {
        if rep.kkt_errors > 0 {
            eprintln!(
                "KKT VERIFY FAIL [{id}]: mode={} kkt_errors={} max_kkt_res={}",
                index_mode_as_str(parsed.mode),
                rep.kkt_errors,
                fmt_f64(rep.max_kkt_res),
            );
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}
