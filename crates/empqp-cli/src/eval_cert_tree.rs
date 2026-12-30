//! Certified shallow hybrid active-set tree benchmark & verifier (`eval-cert-tree`).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::linalg::verify_kkt_orig_ws;
use empqp_core::types::MpqpRaw;
use empqp_online::cert_tree::{
    find_polytope_center, CertWorkspace, CertifiedActiveSetTree, CertifiedLeaf, DaqpQueryStats,
    HybridTreeBuildReport, HybridTreeConfig, ParamPolytope,
};
use empqp_online::index::preprocess::SchurQpCore;

use crate::eval_exact::{compute_point_scales_and_residuals, solve_nonneg_dual_lp};
use crate::{
    checked_f64_len, file_id, fmt_f64, has_help_flag, json_escape, load_queries_file_f64, next_arg,
    normalize_cli_args, parse_usize, resolve_cli_threads, try_vec_filled, try_vec_with_capacity,
    write_jsonl_line, LatencyStatsNs, SplitMix64, USAGE,
};

/// Default number of synthetic in-domain queries for `eval-cert-tree` when `--queries-file` is
/// absent.
pub(crate) const DEFAULT_EVAL_CERT_TREE_QUERIES: usize = 10_000;

/// Original-space scaled KKT acceptance threshold matching `CertifiedActiveSetTree::eval_with_ws`.
const CERT_TREE_KKT_TOL: f64 = 1e-9;

/// Number of single-thread warmup evaluations run before latency/throughput timing.
const WARMUP_QUERIES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EvalCertTreeCliArgs {
    pub prob_path: PathBuf,
    pub max_iters: u32,
    pub max_leaves: usize,
    pub max_depth: u32,
    pub max_memory_bytes: usize,
    pub allow_oblique: bool,
    pub queries: Option<usize>,
    pub queries_file: Option<PathBuf>,
    pub threads: usize,
    pub verify_kkt: bool,
    pub out_path: Option<PathBuf>,
}

fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("invalid integer for {flag}: {val}"))
}

fn parse_mem_mb_to_bytes(val: &str, flag: &str) -> Result<usize, String> {
    let trimmed = val.trim();
    if let Ok(mb_u) = trimmed.parse::<usize>() {
        if mb_u == 0 {
            return Err(format!("{flag} must be > 0"));
        }
        return mb_u
            .checked_mul(1024 * 1024)
            .ok_or_else(|| format!("memory size overflow for {flag}: {val}"));
    }
    let mb_f = trimmed
        .parse::<f64>()
        .map_err(|_| format!("invalid megabyte value for {flag}: {val}"))?;
    if !mb_f.is_finite() || mb_f <= 0.0 {
        return Err(format!("{flag} must be a finite value > 0, got {val}"));
    }
    let bytes_f = (mb_f * 1_048_576.0).round();
    let max_bytes = usize::MAX as f64;
    if !bytes_f.is_finite() || !(1.0..max_bytes).contains(&bytes_f) {
        return Err(format!("memory size overflow for {flag}: {val}"));
    }
    Ok(bytes_f as usize)
}

pub(crate) fn parse_eval_cert_tree_args(args: &[String]) -> Result<EvalCertTreeCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let defaults = HybridTreeConfig::default();
    let mut prob_path: Option<PathBuf> = None;
    let mut max_iters = defaults.target_max_iters;
    let mut max_leaves = defaults.max_leaves;
    let mut max_depth = defaults.max_depth;
    let mut max_memory_bytes = defaults.max_memory_bytes;
    let mut allow_oblique = defaults.allow_oblique_splits;
    let mut queries: Option<usize> = None;
    let mut queries_file: Option<PathBuf> = None;
    let mut threads: usize = 1;
    let mut verify_kkt = false;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-iters" => {
                max_iters = parse_u32(&next_arg(args, &mut i, "--max-iters")?, "--max-iters")?;
            }
            "--max-leaves" => {
                max_leaves = parse_usize(&next_arg(args, &mut i, "--max-leaves")?, "--max-leaves")?;
                if max_leaves == 0 {
                    return Err("--max-leaves must be >= 1".to_string());
                }
            }
            "--max-depth" => {
                max_depth = parse_u32(&next_arg(args, &mut i, "--max-depth")?, "--max-depth")?;
            }
            "--max-mem-mb" => {
                max_memory_bytes = parse_mem_mb_to_bytes(
                    &next_arg(args, &mut i, "--max-mem-mb")?,
                    "--max-mem-mb",
                )?;
            }
            "--no-oblique" => allow_oblique = false,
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
            "--verify-kkt" => verify_kkt = true,
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => {
                if prob_path.is_some() {
                    return Err(format!("unexpected argument: {a}"));
                }
                prob_path = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let prob_path = prob_path.ok_or_else(|| format!("missing <prob.mpqpbin>\n{USAGE}"))?;
    Ok(EvalCertTreeCliArgs {
        prob_path,
        max_iters,
        max_leaves,
        max_depth,
        max_memory_bytes,
        allow_oblique,
        queries,
        queries_file,
        threads,
        verify_kkt,
        out_path,
    })
}

/// Advance a single hit-and-run step inside `poly` starting from `cur`, updating `cur` and
/// writing the new point into `pt_out` when strictly inside `poly`.
fn sample_polytope_hit_and_run(
    poly: &ParamPolytope,
    cur: &mut [f64],
    step_idx: usize,
    rng: &mut SplitMix64,
    dir: &mut [f64],
    pt_out: &mut [f64],
) -> bool {
    let p = poly.p;
    let mut n2 = 0.0f64;
    for j in 0..p {
        let v = rng.next_sym();
        dir[j] = v;
        n2 = fmadd(v, v, n2);
    }
    if !(n2.is_finite() && n2 > 1e-24) {
        dir.fill(0.0);
        dir[step_idx % p] = 1.0;
    } else {
        let inv_n = 1.0 / n2.sqrt();
        for dj in dir.iter_mut() {
            *dj *= inv_n;
        }
    }

    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;
    for j in 0..p {
        let dj = dir[j];
        if dj > 1e-15 {
            t_max = t_max.min((poly.hi[j] - cur[j]) / dj);
            t_min = t_min.max((poly.lo[j] - cur[j]) / dj);
        } else if dj < -1e-15 {
            t_max = t_max.min((poly.lo[j] - cur[j]) / dj);
            t_min = t_min.max((poly.hi[j] - cur[j]) / dj);
        }
    }
    for c in 0..poly.b_rhs.len() {
        let row = &poly.a_rows[c * p..(c + 1) * p];
        let mut ax = 0.0f64;
        let mut ad = 0.0f64;
        for j in 0..p {
            ax = fmadd(row[j], cur[j], ax);
            ad = fmadd(row[j], dir[j], ad);
        }
        let slack = poly.b_rhs[c] - ax;
        if ad > 1e-15 {
            t_max = t_max.min(slack / ad);
        } else if ad < -1e-15 {
            t_min = t_min.max(slack / ad);
        }
    }

    if !(t_min.is_finite() && t_max.is_finite() && t_min <= t_max) {
        return false;
    }
    let lo_t = if t_min < 0.0 { t_min * 0.999_999 } else { 0.0 };
    let hi_t = if t_max > 0.0 { t_max * 0.999_999 } else { 0.0 };
    let u = rng.next_unit();
    let t = (1.0 - u) * lo_t + u * hi_t;
    for j in 0..p {
        pt_out[j] = fmadd(t, dir[j], cur[j]).clamp(poly.lo[j], poly.hi[j]);
    }
    if poly.contains_point(pt_out, 0.0) {
        cur.copy_from_slice(pt_out);
        true
    } else {
        false
    }
}

/// Deterministically sample `n_queries` valid parameter vectors inside the original problem
/// domain `[thmin, thmax] cap { A_th^T theta <= b_th }`.
fn sample_in_raw_domain_queries(
    raw: &MpqpRaw,
    n_queries: usize,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let p = raw.p;
    let total_elems = checked_f64_len(n_queries, p, "n_queries * p")?;
    let poly = ParamPolytope::from_raw(raw)?;
    let has_cuts = !poly.b_rhs.is_empty();

    let mut rng = SplitMix64::new(seed);
    let mut out = try_vec_with_capacity::<f64>(total_elems, "eval-cert-tree queries")?;
    let mut pt = vec![0.0f64; p];
    let mut dir = vec![0.0f64; p];
    let mut cert_ws: Option<CertWorkspace> = None;
    let mut hr_state: Option<(Vec<f64>, Vec<f64>)> = None;

    const REJECT_BUDGET: usize = 64;

    for q in 0..n_queries {
        let mut found = false;
        let max_trials = if has_cuts { REJECT_BUDGET } else { 1 };
        for _ in 0..max_trials {
            for j in 0..p {
                let lo = poly.lo[j];
                let hi = poly.hi[j];
                let u = rng.next_unit();
                pt[j] = ((1.0 - u) * lo + u * hi).clamp(lo, hi);
            }
            if !has_cuts || poly.contains_point(&pt, 0.0) {
                found = true;
                break;
            }
        }

        if !found {
            if hr_state.is_none() {
                let ws = cert_ws.get_or_insert_with(CertWorkspace::new);
                let (center, _rad) = find_polytope_center(&poly, ws).ok_or_else(|| {
                    "failed to sample in-domain query: empty or infeasible parameter domain"
                        .to_string()
                })?;
                let cur = center.clone();
                hr_state = Some((center, cur));
            }
            let (center, cur) = hr_state.as_mut().expect("hit-and-run state initialized");
            if !sample_polytope_hit_and_run(&poly, cur, q, &mut rng, &mut dir, &mut pt) {
                pt.copy_from_slice(center);
            }
        }
        out.extend_from_slice(&pt);
    }
    Ok(out)
}

#[derive(Copy, Clone, Debug, Default)]
struct CertTreeRunStats {
    actual_mean_iters: f64,
    actual_max_iters: u32,
    actual_max_flops: u64,
    fallback_count: usize,
    infeasible_count: usize,
    cert_violations: usize,
}

#[derive(Clone, Debug, Default)]
struct CertTreeKktReport {
    kkt_errors: usize,
    n_infeasible: usize,
    max_kkt_res: f64,
    first_error: Option<String>,
}

/// Independent zero-trust original-space KKT verification run completely outside timing loops:
/// recovers original-space dual multipliers for each saved primal vector `z_all[q]` and audits
/// `empqp_core::linalg::verify_kkt_orig_ws(raw, th_q, z_q, &lam_full, &mut kkt_ws) <= 1e-9`
/// without trusting any fast-accept telemetry from `eval_with_ws` and without modifying `z_all`.
fn verify_cert_tree_batch_kkt(
    raw: &MpqpRaw,
    qp: &SchurQpCore,
    queries: &[f64],
    z_all: &[f64],
    ok_all: &[bool],
    used_fallback_all: &[bool],
) -> CertTreeKktReport {
    let (n, m, p) = (raw.n, raw.m, raw.p);
    let n_q = ok_all.len();
    let mut rep = CertTreeKktReport::default();
    if n_q == 0 || n == 0 || p == 0 {
        return rep;
    }

    let mut is_eq = vec![false; m];
    for &e in &raw.eq {
        if (e as usize) < m {
            is_eq[e as usize] = true;
        }
    }

    let tier = CpuTier::active();
    let mut ru_buf = vec![0.0f64; qp.m_pad.max(4)];
    let mut lam_w = Vec::with_capacity(n + 4);
    let mut lam_full = vec![0.0f64; m];
    let mut z_tmp = vec![0.0f64; n];
    let mut kkt_ws = vec![0.0f64; m + 2 * n];
    let mut act_u32 = Vec::with_capacity(n + 8);
    let mut primal_res = vec![0.0f64; m];
    let mut neg_grad = vec![0.0f64; n];
    let mut h_row = vec![0.0f64; n];
    let mut tight_rows = Vec::with_capacity(m.min(n + 8));

    let mut infeas_oracle: Option<empqp_online::OnlineSolver> = None;
    for q in 0..n_q {
        let th_q = &queries[q * p..(q + 1) * p];
        let z_q = &z_all[q * n..(q + 1) * n];
        let z_finite = z_q.iter().all(|v| v.is_finite());
        let ok = ok_all[q];
        let used_fb = used_fallback_all[q];
        if !ok && !used_fb {
            // Deterministic 106-bit EFT Farkas-certified primal-infeasible query.
            rep.n_infeasible += 1;
            continue;
        }
        if !ok && used_fb {
            // Independently verify uncertified-leaf fallback infeasibility (zero-trust).
            if infeas_oracle.is_none() {
                infeas_oracle = empqp_online::OnlineSolver::from_raw(raw).ok();
            }
            if let Some(ref oracle) = infeas_oracle {
                if oracle.solve_at(th_q).status == empqp_online::OnlineStatus::Infeasible {
                    rep.n_infeasible += 1;
                    continue;
                }
            }
        }
        if !ok || !z_finite {
            rep.kkt_errors += 1;
            rep.max_kkt_res = f64::INFINITY;
            if rep.first_error.is_none() {
                rep.first_error = Some(format!(
                    "q={q} ok={ok} used_fallback={used_fb} z_finite={z_finite}"
                ));
            }
            continue;
        }

        let (s_p, s_d) = compute_point_scales_and_residuals(
            raw,
            th_q,
            z_q,
            &mut primal_res,
            &mut neg_grad,
            &mut h_row,
        );

        let mut best_res = f64::INFINITY;
        let mut certified = false;

        // Path A: Fast Schur LDLT & exact saddle dual reconstruction over tight inequalities,
        // ALWAYS audited on the *evaluated* `z_q` by zero-trust 106-bit EFT `verify_kkt_orig_ws`.
        let tight_fast = 1e-8 * s_p;
        act_u32.clear();
        for i in 0..m {
            if !is_eq[i] && primal_res[i].abs() <= tight_fast {
                act_u32.push(i as u32);
            }
        }
        let k = act_u32.len();
        if k <= n.saturating_sub(qp.n_eq) {
            lam_w.resize(k, 0.0);
            let mut ldlt_ok = k == 0;
            if !ldlt_ok {
                let mut vl = [0u64; 2];
                let mut vs = [0u64; 2];
                qp.compute_ru(th_q, &mut ru_buf, None, &mut vl, &mut vs, tier);
                ldlt_ok = qp.solve_ldlt_f64(&act_u32, &ru_buf, &mut lam_w).is_ok();
            }
            if ldlt_ok {
                for lv in lam_w.iter_mut() {
                    if *lv < 0.0 {
                        *lv = 0.0;
                    }
                }
                qp.fill_full_lambda_from_schur(th_q, &act_u32, &lam_w, &mut lam_full);
                let kr = verify_kkt_orig_ws(raw, th_q, z_q, &lam_full, &mut kkt_ws);
                if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                    best_res = kr.max_scaled;
                }
                if best_res <= CERT_TREE_KKT_TOL {
                    certified = true;
                }
            }
            if !certified
                && qp.solve_saddle_exact(th_q, &act_u32, &mut z_tmp, None, Some(&mut lam_full))
            {
                for i in 0..m {
                    if !is_eq[i] && lam_full[i] < 0.0 {
                        lam_full[i] = 0.0;
                    }
                }
                let kr = verify_kkt_orig_ws(raw, th_q, z_q, &lam_full, &mut kkt_ws);
                if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                    best_res = kr.max_scaled;
                }
                if best_res <= CERT_TREE_KKT_TOL {
                    certified = true;
                }
            }
        }

        // Path B: General zero-trust dual cone LP over tight constraints (handles primal
        // degeneracy `#tight > n`, near-tight inactive rows, and ill-conditioned corners).
        if !certified {
            for mult in [2.0 * CERT_TREE_KKT_TOL, 1e-6] {
                let tight_tol = mult * s_p;
                tight_rows.clear();
                for i in 0..m {
                    if is_eq[i] || primal_res[i].abs() <= tight_tol {
                        tight_rows.push(i);
                    }
                }
                if tight_rows.is_empty() {
                    lam_full.fill(0.0);
                    let kr = verify_kkt_orig_ws(raw, th_q, z_q, &lam_full, &mut kkt_ws);
                    if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                        best_res = kr.max_scaled;
                    }
                } else if let Some(y) =
                    solve_nonneg_dual_lp(raw, &is_eq, &tight_rows, &neg_grad, s_d)
                {
                    lam_full.fill(0.0);
                    for (ci, &r_idx) in tight_rows.iter().enumerate() {
                        lam_full[r_idx] = if !is_eq[r_idx] && y[ci] < 0.0 {
                            0.0
                        } else {
                            y[ci]
                        };
                    }
                    let kr = verify_kkt_orig_ws(raw, th_q, z_q, &lam_full, &mut kkt_ws);
                    if kr.max_scaled.is_finite() && kr.max_scaled < best_res {
                        best_res = kr.max_scaled;
                    }
                }
                if best_res <= CERT_TREE_KKT_TOL {
                    certified = true;
                    break;
                }
            }
        }

        if certified {
            if rep.max_kkt_res.is_finite() && best_res > rep.max_kkt_res {
                rep.max_kkt_res = best_res;
            }
        } else {
            rep.kkt_errors += 1;
            if !best_res.is_finite() {
                rep.max_kkt_res = f64::INFINITY;
            } else if rep.max_kkt_res.is_finite() && best_res > rep.max_kkt_res {
                rep.max_kkt_res = best_res;
            }
            if rep.first_error.is_none() {
                rep.first_error = Some(format!("q={q} ok={ok} kkt_res={}", fmt_f64(best_res),));
            }
        }
    }
    rep
}

#[allow(clippy::too_many_arguments)]
fn format_eval_cert_tree_jsonl(
    id: &str,
    raw: &MpqpRaw,
    build_s: f64,
    n_nodes: usize,
    report: &HybridTreeBuildReport,
    n_queries: usize,
    eff_threads: usize,
    lat: &LatencyStatsNs,
    wall_ms: f64,
    mqps: f64,
    run_stats: &CertTreeRunStats,
    kkt: Option<&CertTreeKktReport>,
) -> String {
    let ram_mib = (report.memory_bytes as f64) / (1024.0 * 1024.0);
    let uncertified_leaves = report.total_leaves.saturating_sub(report.certified_leaves);
    let (kkt_err_str, max_kkt_str) = match kkt {
        Some(rep) => (rep.kkt_errors.to_string(), fmt_f64(rep.max_kkt_res)),
        None => ("null".to_string(), "null".to_string()),
    };
    let n_infeasible = kkt
        .map(|rep| rep.n_infeasible)
        .unwrap_or(run_stats.infeasible_count);
    format!(
        "{{\"id\":{},\"n\":{},\"m\":{},\"p\":{},\"n_eq\":{},\"build_s\":{},\"n_nodes\":{},\"n_leaves\":{},\"n_unique_factors\":{},\"tree_max_depth\":{},\"total_bytes\":{},\"ram_mib\":{},\"certified_leaves\":{},\"uncertified_leaves\":{},\"all_certified\":{},\"certified_max_iters\":{},\"certified_max_flops\":{},\"queries\":{},\"threads\":{},\"mean_ns\":{},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"p999_ns\":{},\"max_ns\":{},\"wall_ms\":{},\"mqps\":{},\"actual_mean_iters\":{},\"actual_max_iters\":{},\"actual_max_flops\":{},\"fallback_count\":{},\"infeasible_count\":{},\"cert_violations\":{},\"kkt_errors\":{},\"max_kkt_res\":{}}}",
        json_escape(id),
        raw.n,
        raw.m,
        raw.p,
        raw.n_eq,
        fmt_f64(build_s),
        n_nodes,
        report.total_leaves,
        report.unique_factors,
        report.max_depth,
        report.memory_bytes,
        fmt_f64(ram_mib),
        report.certified_leaves,
        uncertified_leaves,
        report.all_certified,
        report.certified_max_iters,
        report.certified_max_flops,
        n_queries,
        eff_threads,
        fmt_f64(lat.mean_ns),
        fmt_f64(lat.p50_ns),
        fmt_f64(lat.p95_ns),
        fmt_f64(lat.p99_ns),
        fmt_f64(lat.p999_ns),
        fmt_f64(lat.max_ns),
        fmt_f64(wall_ms),
        fmt_f64(mqps),
        fmt_f64(run_stats.actual_mean_iters),
        run_stats.actual_max_iters,
        run_stats.actual_max_flops,
        run_stats.fallback_count,
        n_infeasible,
        run_stats.cert_violations,
        kkt_err_str,
        max_kkt_str,
    )
}

pub(crate) fn cmd_eval_cert_tree(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_eval_cert_tree_args(args)?;
    let raw = MpqpRaw::load_mpqpbin(&parsed.prob_path)?;

    let eff_threads = resolve_cli_threads(parsed.threads);
    let cfg = HybridTreeConfig {
        target_max_iters: parsed.max_iters,
        max_leaves: parsed.max_leaves,
        max_depth: parsed.max_depth,
        max_memory_bytes: parsed.max_memory_bytes,
        allow_oblique_splits: parsed.allow_oblique,
        n_threads: eff_threads,
        ..HybridTreeConfig::default()
    };

    let t_build = Instant::now();
    let tree = CertifiedActiveSetTree::build(&raw, cfg)?;
    let build_s = t_build.elapsed().as_secs_f64();

    let (n, p) = (raw.n, raw.p);
    let queries = match &parsed.queries_file {
        Some(qpath) => load_queries_file_f64(qpath, p, parsed.queries)?,
        None => {
            let n_q = parsed.queries.unwrap_or(DEFAULT_EVAL_CERT_TREE_QUERIES);
            sample_in_raw_domain_queries(&raw, n_q, 0xCE47_74EE_2026_1221)?
        }
    };
    let n_q = queries.len() / p;
    if n_q == 0 {
        return Err("query set is empty".to_string());
    }
    let z_len = checked_f64_len(n_q, n, "n_q * n")?;

    let mut ws = tree.make_workspace();
    let mut z_tmp = vec![0.0f64; n];

    // Warmup before timing.
    for w in 0..WARMUP_QUERIES {
        let q = w % n_q;
        let th = &queries[q * p..(q + 1) * p];
        let _ = tree.eval_with_ws(th, &mut z_tmp, &mut ws);
    }

    // Single-thread Pass 1: unbiased total wall time (`mean_ns`), runtime telemetry, strict
    // certified-leaf bound auditing, and solution capture for optional `--verify-kkt`.
    let mut z_all = try_vec_filled(z_len, 0.0f64, "eval-cert-tree z output")?;
    let mut ok_all = try_vec_filled(n_q, false, "eval-cert-tree ok flags")?;
    let mut used_fallback_all = try_vec_filled(n_q, false, "eval-cert-tree fallback flags")?;
    let mut total_iters: u64 = 0;
    let mut actual_max_iters: u32 = 0;
    let mut actual_max_flops: u64 = 0;
    let mut fallback_count: usize = 0;
    let mut infeasible_count: usize = 0;
    let mut cert_violations: usize = 0;
    let mut first_violation: Option<(usize, bool, DaqpQueryStats, CertifiedLeaf)> = None;

    let leaves = &tree.tree().leaves;
    let t_st = Instant::now();
    for q in 0..n_q {
        let th = &queries[q * p..(q + 1) * p];
        let (ok, stats) = tree.eval_with_ws(th, &mut z_all[q * n..(q + 1) * n], &mut ws);
        ok_all[q] = ok;
        used_fallback_all[q] = stats.used_fallback;
        total_iters += u64::from(stats.iters);
        if stats.iters > actual_max_iters {
            actual_max_iters = stats.iters;
        }
        if stats.actual_flops > actual_max_flops {
            actual_max_flops = stats.actual_flops;
        }
        if stats.used_fallback {
            fallback_count += 1;
            if !ok && stats.kkt_res == 0.0 {
                infeasible_count += 1;
            }
        } else if !ok {
            infeasible_count += 1;
        }
        if let Some(&lf) = leaves.get(stats.leaf_id as usize) {
            // Aligned with `CertifiedActiveSetTree::eval_chunk`: every failure/fallback path sets
            // `used_fallback = true`; the sole `(!ok && !used_fallback)` outcome is deterministic
            // 106-bit EFT Farkas-certified `PrimalInfeasible`, which still honors iter/FLOP bounds.
            if stats.certified_leaf
                && lf.certified
                && (stats.used_fallback
                    || stats.iters > lf.certified_max_iters
                    || stats.actual_flops > lf.certified_max_flops)
            {
                cert_violations += 1;
                if first_violation.is_none() {
                    first_violation = Some((q, ok, stats, lf));
                }
            }
        }
    }
    let st_ns = t_st.elapsed().as_nanos() as f64;
    let st_wall_ms = st_ns * 1.0e-6;
    let mean_ns = st_ns / (n_q as f64);
    let run_stats = CertTreeRunStats {
        actual_mean_iters: (total_iters as f64) / (n_q as f64),
        actual_max_iters,
        actual_max_flops,
        fallback_count,
        infeasible_count,
        cert_violations,
    };

    // Single-thread Pass 2: per-query latency percentiles (`p50`, `p95`, `p99`, `p999`, `max`).
    let mut latencies_ns = try_vec_with_capacity::<u64>(n_q, "eval-cert-tree latencies")?;
    for q in 0..n_q {
        let th = &queries[q * p..(q + 1) * p];
        let t0 = Instant::now();
        let _ = tree.eval_with_ws(th, &mut z_tmp, &mut ws);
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
        p999_ns: latencies_ns[last_idx.saturating_mul(999) / 1000] as f64,
        max_ns: latencies_ns[last_idx] as f64,
    };

    // Throughput pass: multi-threaded `eval_batch_parallel` when `threads > 1`.
    let (wall_ms, mqps) = if eff_threads > 1 {
        let mut z_mt = try_vec_filled(z_len, 0.0f64, "eval-cert-tree multithreaded z output")?;
        let t_mt = Instant::now();
        let _summary = tree.eval_batch_parallel(&queries, n_q, &mut z_mt, eff_threads);
        let w_ms = t_mt.elapsed().as_secs_f64() * 1.0e3;
        let m_qps = if w_ms > 0.0 {
            (n_q as f64) / (w_ms * 1.0e3)
        } else {
            0.0
        };
        (w_ms, m_qps)
    } else {
        let m_qps = if st_wall_ms > 0.0 {
            (n_q as f64) / (st_wall_ms * 1.0e3)
        } else {
            0.0
        };
        (st_wall_ms, m_qps)
    };

    // Optional zero-trust original-space KKT verification (`<= 1e-9`) outside all timing loops.
    let kkt_report = parsed.verify_kkt.then(|| {
        verify_cert_tree_batch_kkt(
            &raw,
            tree.qp_core(),
            &queries,
            &z_all,
            &ok_all,
            &used_fallback_all,
        )
    });

    let id = file_id(&parsed.prob_path);
    let line = format_eval_cert_tree_jsonl(
        &id,
        &raw,
        build_s,
        tree.tree().nodes.len(),
        tree.report(),
        n_q,
        eff_threads,
        &lat,
        wall_ms,
        mqps,
        &run_stats,
        kkt_report.as_ref(),
    );
    write_jsonl_line(&line, parsed.out_path.as_deref())?;

    let mut failed = false;
    if run_stats.cert_violations > 0 {
        failed = true;
        if let Some((q, ok, stats, leaf)) = first_violation {
            eprintln!(
                "CERT VIOLATION [{id}]: cert_violations={} first=(q={q} leaf={} ok={ok} used_fallback={} iters={}/{} flops={}/{} kkt_res={})",
                run_stats.cert_violations,
                stats.leaf_id,
                stats.used_fallback,
                stats.iters,
                leaf.certified_max_iters,
                stats.actual_flops,
                leaf.certified_max_flops,
                fmt_f64(stats.kkt_res),
            );
        }
    }
    if let Some(ref rep) = kkt_report {
        if rep.kkt_errors > 0 {
            failed = true;
            let detail = rep.first_error.as_deref().unwrap_or("none");
            eprintln!(
                "KKT VERIFY FAIL [{id}]: kkt_errors={} max_kkt_res={} first=({detail})",
                rep.kkt_errors,
                fmt_f64(rep.max_kkt_res),
            );
        }
    }
    if failed {
        return Ok(ExitCode::from(1));
    }
    Ok(ExitCode::SUCCESS)
}
