//! Command-line driver for explicit mpQP/mpLP solving, batch benchmarking, independent verification,
//! cross-solver fair auditing, C99 code generation, exact/hybrid CPU evaluation, and CUDA
//! acceleration benchmarking (`empqp-cli`).
//!
//! # Architectural Role
//! Provides a zero-external-dependency executable wrapping `empqp-core`, `empqp-offline`,
//! `empqp-verify`, `empqp-online`, `empqp-codegen-c`, and `empqp-cuda` with deterministic JSONL
//! telemetry output, `.mpqpbin` / `.empqpsol` (alias `.empsol`) binary I/O, external JSON table
//! parsing, and end-to-end wall-clock timeout budget forwarding.
//!
//! # Key Types
//! - `JsonCursor`: Zero-dependency recursive-descent JSON reader with full UTF-8 preservation and
//!   nesting-depth protection, parsing external solver tables into [`ExternalTable`] /
//!   [`ExternalRegion`] for `fair-audit`.
//!
//! # Subcommands
//! - `solve`: Solves a single `.mpqpbin` problem (full or streaming sink), optionally saves
//!   `.empqpsol`/`.empsol` on `Solved`, runs [`verify_with_remaining_budget`], and prints JSONL.
//! - `bench`: Streams per-problem JSONL solve and verification records across benchmark suites,
//!   returning exit code `0` on full pass, `1` on load/solve failures, and `2` on verify failures.
//! - `verify`: Executes standalone independent [`verify_solution_with_config`].
//! - `fair-audit`: Runs [`audit_external_tier_a`], optional [`compute_tier_b_distinct_laws`] when
//!   `--tier-b` is requested, and [`build_fair_audit_row`].
//! - `codegen-c`: Generates zero-dependency C99 embedded controllers (`fast-bst`, `tondel` OHDD,
//!   or `bvh`) with static WCET reports and optional strict C99 compiler verification (`--verify-cc`).
//! - `eval-exact`: Benchmarks [`ExactSearchIndex`] across index modes with optional AMAC batching,
//!   independent original-coordinate KKT verification, and offline static WCET certification.
//! - `eval-cert-tree`: Builds and benchmarks [`empqp_online::CertifiedActiveSetTree`] with
//!   certified iteration/FLOP bounds, latency percentiles, parallel throughput, and KKT auditing.
//! - `eval-hybrid`: Benchmarks semi-explicit Top-$K$ hybrid/explicit/nearest evaluation with
//!   configurable ranking, precision, fallback policy, query files, and multi-threaded throughput.
//! - `cuda-bench`: Benchmarks GPU batch evaluation (`legacy` and `pareto-slim`) with optional KKT
//!   and CPU-parity verification.

#![forbid(unsafe_code)]

mod eval_cert_tree;
mod eval_exact;
#[cfg(test)]
mod tests;

pub(crate) use eval_cert_tree::*;
pub(crate) use eval_exact::*;

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use empqp_codegen_c::{
    write_c99_files, CodegenBoundaryPolicy, CodegenIndexMode, CodegenOptions, OhddCodegenConfig,
    ScalarType, WcetReport, DEFAULT_FAST_BST_MAX_NODES, DEFAULT_INLINE_NODE_LIMIT,
    DEFAULT_LAW_DEDUP_TOL, DEFAULT_PREFIX, OHDD_MAX_DUAL_BRANCHES_LIMIT,
};
use empqp_core::types::{
    ExplicitSolution, FallbackPolicy, MpqpRaw, OutputOptions, ResourceLimits, SolveDiagnostics,
    SolveSettings, SolveStatus, R_MIN, R_MIN_FLOOR,
};
#[cfg(any(feature = "cuda", test))]
use empqp_cuda::REGION_NONE;
use empqp_cuda::{
    device_info, CudaError, CudaExplicitTable, CudaKernelPath, CudaParetoTable, CudaPrecision,
    PackedCudaTable,
};
#[cfg(feature = "cuda")]
use empqp_cuda::{DeviceBuffer, PinnedHostBuffer};
use empqp_offline::{
    solve_with_settings_prof, solve_with_sink_prof, BoundaryOnlySink, CountOnlySink, LipschitzSink,
    PhaseBucket, PhaseStats,
};
use empqp_online::index::kdop_bvh::{BvhLeafFilter, BvhQuant};
#[cfg(feature = "cuda")]
use empqp_online::index::preprocess::INDEX_KKT_CERT_TOL;
use empqp_online::{
    estimate_explicit_solution_bytes, truncate_top_k_solution_with_ranking, EvalPrecision,
    EvalStatus, ExactSearchIndex, ExplicitEvaluator, HybridEvaluator, HybridPath, HybridStats,
    IndexBuildConfig, IndexMode, OnlineWorkspace, TopKRanking,
};
use empqp_verify::{
    audit_external_tier_a, build_fair_audit_row, compute_tier_b_distinct_laws,
    verify_solution_with_config, AuditStatus, ExternalRegion, ExternalTable, FairAuditRow,
    VerifyConfig, VerifyReport,
};

pub(crate) const USAGE: &str = concat!(
    "empqp-cli ",
    env!("CARGO_PKG_VERSION"),
    "\n\
  empqp-cli solve       <file.mpqpbin> [--radius 1e-7] [--strict-radius-cut] [--timeout 60] [--threads 1]\n\
                        [--max-mem <BYTES|KB|MB|GB>] [--max-regions <N>] [--decomp-budget <N>]\n\
                        [--sink <full|count|boundary|lipschitz>] [--lip-rows 0,1,...]\n\
                        [--no-laws] [--duals] [--value-fn] [--verify] [--summary] [--out|--output sol.empqpsol]\n\
  empqp-cli bench       (--files f1,f2 | --dir <dir> | --all-suite <root> [--groups g1,g2])\n\
                        [--radius 1e-7] [--strict-radius-cut] [--timeout 30] [--threads 1]\n\
                        [--max-mem <BYTES|KB|MB|GB>] [--max-regions <N>] [--decomp-budget <N>]\n\
                        [--sink <full|count|boundary|lipschitz>] [--lip-rows 0,1,...] [--no-laws] [--duals] [--value-fn]\n\
                        [--verify] [--summary] [--out|--output out.jsonl]\n\
  empqp-cli verify      <file.mpqpbin> <sol.empqpsol> [--timeout <secs>] [--threads 1]\n\
  empqp-cli fair-audit  <file.mpqpbin> <sol.empqpsol> [<ext.empqpsol|ext.json>] [--tier-b] [--out|--output out.jsonl]\n\
  empqp-cli codegen-c   <sol.empqpsol> --out-dir <dir> [--prefix <name>] [--scalar|--precision f64|f32]\n\
                        [--storage-scalar f64|f32] [--index fast-bst|tondel|bvh]\n\
                        [--boundary auto|strict|extrapolate|clamp] [--ohdd-dual <N>] [--ohdd-dag]\n\
                        [--u-indices 0,1,...] [--clip-min v0,v1,...] [--clip-max v0,v1,...] [--clip-prune]\n\
                        [--law-dedup-tol <f64>] [--inline-limit <N>] [--fast-bst-max-nodes <N>]\n\
                        [--single-header] [--verify-cc]\n\
  empqp-cli eval-exact  <sol.empqpsol> [--prob <prob.mpqpbin>] [--mode pareto-slim|max-speed|tondel|ultra-slim]\n\
                        [--queries|--n-queries <N>] [--queries-file|--thetas <path.f64>] [--threads <T>] [--amac]\n\
                        [--verify-kkt] [--certify-wcet <N>] [--out|--output out.jsonl]\n\
  empqp-cli eval-cert-tree <prob.mpqpbin> [--max-iters <K>] [--max-leaves <N>] [--max-depth <D>]\n\
                        [--max-mem-mb <MB>] [--no-oblique] [--queries|--n-queries <N>]\n\
                        [--queries-file|--thetas <path.f64>] [--threads <T>] [--verify-kkt] [--out|--output out.jsonl]\n\
  empqp-cli eval-hybrid <prob.mpqpbin> <sol.empqpsol> [--top-k <K>] [--ranking cross-exact|cross-0lp|cross-zero-lp|cheb-exact|exact-cheb|stored|stored-radius]\n\
                        [--queries|--n-queries <N>] [--thetas|--queries-file <path.f64>] [--fallback online|explicit|nearest]\n\
                        [--precision fast53|adaptive|exact] [--threads <T>] [--out|--output out.jsonl]\n\
  empqp-cli cuda-bench  <sol.empqpsol> [--prob <prob.mpqpbin>] [--mode legacy|pareto-slim] [--precision f32|mixed|f64]\n\
                        [--batch|--n-queries|--queries <N>] [--queries-file|--thetas <path.f64>] [--tile <K>] [--iters <N>]\n\
                        [--threads <T>] [--device <id>] [--streams 1|4] [--io-f32] [--warm-start] [--jacobian]\n\
                        [--hot-k <K>] [--l3-k <K>] [--kdop-k <K>] [--bvh-u8] [--tuned] [--verify-kkt] [--verify-cpu <N>] [--out|--output out.jsonl]\n\
  Notes:\n\
    -h, --help             Supported globally and on every subcommand.\n\
    -V, --version          Print the empqp-cli version.\n\
    .empqpsol / .empsol    Both extensions denote the identical binary ExplicitSolution format.\n\
    --threads <N>          0 = auto (available_parallelism clamped to [1, 64]).\n\
    --max-mem <SIZE>       0 = unlimited; suffixes B/K/KB/KiB/M/MB/MiB/G/GB/GiB (1024-based, case-insensitive).\n\
    --max-regions <N>      0 = unlimited.\n\
    --decomp-budget <N>    0 = auto; >0 = force domain-decomposition leaf visited budget.\n\
    --strict-radius-cut    Fail closed on ambiguous r_cut intervals (restores v1.0.0 strict mode).\n\
    --sink <KIND>          full (default) | count | boundary | lipschitz.\n\
    --lip-rows <i0,...>    Unique primal row subset for --sink lipschitz (e.g. u0 rows).\n\
    --index <MODE>         codegen-c index backend: fast-bst (default) | tondel | bvh.\n\
    --boundary <POLICY>    codegen-c boundary policy: auto (default) | strict | extrapolate | clamp.\n\
    --storage-scalar <T>   codegen-c Flash table storage precision: f64|f32 (mixed f64 compute + f32 storage).\n\
    --clip-min/--clip-max  codegen-c output clip bounds (comma-separated floats; supports -inf/+inf).\n\
    FastBst-only flags     --clip-prune, --law-dedup-tol <f64>, --inline-limit <N> (0 = table loop), --fast-bst-max-nodes <N>.\n\
    --certify-wcet <N>     eval-exact offline spatial B&B static WCET certifier (N = max splits; 0 = root bound)."
);

pub(crate) fn has_help_flag(args: &[String]) -> bool {
    args.iter().any(|a| matches!(a.as_str(), "-h" | "--help"))
}

/// Expand `--key=value` tokens into `["--key", "value"]` prior to subcommand parsing,
/// stopping expansion after a standalone `--` separator and leaving positional args untouched.
pub(crate) fn normalize_cli_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut passthrough = false;
    for arg in args {
        if passthrough {
            out.push(arg.clone());
            continue;
        }
        if arg == "--" {
            passthrough = true;
            out.push(arg.clone());
            continue;
        }
        if arg.starts_with("--") {
            if let Some((key, val)) = arg.split_once('=') {
                if key.len() > 2 {
                    out.push(key.to_string());
                    out.push(val.to_string());
                    continue;
                }
            }
        }
        out.push(arg.clone());
    }
    out
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        "null".to_string()
    } else if v == 0.0 {
        "0.0".to_string()
    } else if v.abs() < 1e-3 || v.abs() >= 1e6 {
        format!("{v:.6e}")
    } else {
        format!("{v:.6}")
    }
}

pub(crate) fn file_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

pub(crate) fn collect_mpqpbin(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut visited = HashSet::new();
    collect_mpqpbin_visited(dir, out, &mut visited)
}

fn collect_mpqpbin_visited(
    dir: &Path,
    out: &mut Vec<PathBuf>,
    visited: &mut HashSet<PathBuf>,
) -> Result<(), String> {
    let canon = fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !visited.insert(canon) {
        return Ok(());
    }
    let (mut dirs, mut files) = (Vec::new(), Vec::new());
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let p = entry.path();
        if p.is_dir() {
            dirs.push(p);
        } else if p.extension().and_then(|e| e.to_str()) == Some("mpqpbin") {
            files.push(p);
        }
    }
    files.sort();
    dirs.sort();
    out.extend(files);
    for d in dirs {
        collect_mpqpbin_visited(&d, out, visited)?;
    }
    Ok(())
}

fn collect_suite(root: &Path, groups: &[String]) -> Result<Vec<PathBuf>, String> {
    let base = if root.join("bin").is_dir() {
        root.join("bin")
    } else {
        root.to_path_buf()
    };
    let mut out = Vec::new();
    if groups.is_empty() {
        collect_mpqpbin(&base, &mut out)?;
    } else {
        for g in groups {
            let gdir = base.join(g);
            if !gdir.is_dir() {
                return Err(format!("suite group not found: {}", gdir.display()));
            }
            collect_mpqpbin(&gdir, &mut out)?;
        }
    }
    out.sort();
    Ok(out)
}

/// Resolve CLI `--threads <N>` consistently across `solve`, `bench`, and `verify`:
/// `0` auto-detects `available_parallelism()`, clamped to `[1, 64]`.
#[inline]
pub(crate) fn resolve_cli_threads(threads: usize) -> usize {
    if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64)
    } else {
        threads.clamp(1, 64)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SinkKind {
    Full,
    Count,
    Boundary,
    Lipschitz,
}

impl SinkKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Count => "count",
            Self::Boundary => "boundary",
            Self::Lipschitz => "lipschitz",
        }
    }
}

pub(crate) fn parse_sink_kind(val: &str, flag: &str) -> Result<SinkKind, String> {
    match val.to_ascii_lowercase().as_str() {
        "full" => Ok(SinkKind::Full),
        "count" => Ok(SinkKind::Count),
        "boundary" => Ok(SinkKind::Boundary),
        "lipschitz" => Ok(SinkKind::Lipschitz),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected full|count|boundary|lipschitz)"
        )),
    }
}

pub(crate) fn parse_mem_bytes(val: &str, flag: &str) -> Result<Option<usize>, String> {
    let s = val.trim();
    if s.is_empty() {
        return Err(format!("invalid memory size for {flag}: {val}"));
    }
    let split = s
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(s.len());
    if split == 0 {
        return Err(format!("invalid memory size for {flag}: {val}"));
    }
    let (num_str, unit_str) = s.split_at(split);
    let num = num_str
        .parse::<usize>()
        .map_err(|_| format!("invalid or overflowing memory size for {flag}: {val}"))?;
    let mult: usize = match unit_str.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024usize * 1024,
        "g" | "gb" | "gib" => 1024usize * 1024 * 1024,
        _ => return Err(format!("unknown memory unit for {flag}: {val}")),
    };
    let bytes = num
        .checked_mul(mult)
        .ok_or_else(|| format!("memory size overflow for {flag}: {val}"))?;
    Ok((bytes > 0).then_some(bytes))
}

pub(crate) fn parse_max_regions(val: &str, flag: &str) -> Result<Option<usize>, String> {
    let n = parse_usize(val, flag)?;
    Ok((n > 0).then_some(n))
}

fn validate_cli_options(
    sink: SinkKind,
    has_lip_rows: bool,
    do_verify: bool,
    has_solve_out: bool,
    no_laws: bool,
    compute_duals: bool,
    compute_value_fn: bool,
) -> Result<(), String> {
    if has_lip_rows && sink != SinkKind::Lipschitz {
        return Err(format!(
            "--lip-rows is only supported with --sink lipschitz (got --sink {})",
            sink.as_str()
        ));
    }
    if sink != SinkKind::Full {
        if do_verify {
            return Err(format!(
                "--verify is only supported with --sink full (got --sink {})",
                sink.as_str()
            ));
        }
        if has_solve_out {
            return Err(format!(
                "--out/--output for solve is only supported with --sink full (got --sink {})",
                sink.as_str()
            ));
        }
        if compute_duals || compute_value_fn {
            return Err(format!(
                "--duals/--value-fn are only supported with --sink full (got --sink {})",
                sink.as_str()
            ));
        }
    }
    if no_laws {
        if do_verify {
            return Err("--no-laws cannot be combined with --verify".to_string());
        }
        if compute_duals || compute_value_fn {
            return Err("--no-laws cannot be combined with --duals or --value-fn".to_string());
        }
        if sink == SinkKind::Lipschitz {
            return Err("--no-laws cannot be combined with --sink lipschitz".to_string());
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn build_settings(radius: f64, timeout: Option<f64>, threads: usize) -> SolveSettings {
    build_settings_full(
        radius,
        timeout,
        threads,
        None,
        None,
        0,
        false,
        SinkKind::Full,
        false,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_settings_full(
    radius: f64,
    timeout: Option<f64>,
    threads: usize,
    max_regions: Option<usize>,
    max_memory_bytes: Option<usize>,
    decomp_budget: usize,
    strict_radius_cut: bool,
    sink: SinkKind,
    no_laws: bool,
    compute_duals: bool,
    compute_value_fn: bool,
) -> SolveSettings {
    let compute_primal_laws = match sink {
        SinkKind::Full => !no_laws,
        SinkKind::Count | SinkKind::Boundary => false,
        SinkKind::Lipschitz => true,
    };
    SolveSettings {
        min_norm_radius: radius,
        threads: resolve_cli_threads(threads),
        limits: ResourceLimits {
            max_regions,
            max_time_secs: timeout,
            max_memory_bytes,
        },
        output: OutputOptions {
            compute_primal_laws,
            compute_duals,
            compute_value_fn,
            output_map: None,
        },
        decomp_budget,
        strict_radius_cut,
    }
}

#[derive(Clone, Debug)]
pub(crate) enum SinkSummary {
    Count {
        total_halfspaces: usize,
        min_radius_norm: f64,
        max_radius_norm: f64,
    },
    Boundary {
        total_halfspaces: usize,
        sink_bytes: usize,
    },
    Lipschitz {
        max_spectral_norm: f64,
        max_frobenius_norm: f64,
        max_l1_norm: f64,
        max_linf_norm: f64,
        worst_region_idx: Option<usize>,
        worst_cheb_center: Vec<f64>,
        worst_active_set: Vec<u32>,
    },
}

fn run_streaming_sink(
    raw: &MpqpRaw,
    settings: &SolveSettings,
    sink_kind: SinkKind,
    lip_rows: Option<&[usize]>,
) -> Result<
    (
        SolveStatus,
        usize,
        SolveDiagnostics,
        PhaseStats,
        f64,
        SinkSummary,
    ),
    String,
> {
    match sink_kind {
        SinkKind::Count => {
            let mut sink = CountOnlySink::new();
            let (status, _class, diag, pstats, prep_s) =
                solve_with_sink_prof(raw, settings, &mut sink);
            let summary = SinkSummary::Count {
                total_halfspaces: sink.total_halfspaces,
                min_radius_norm: sink.min_radius_norm,
                max_radius_norm: sink.max_radius_norm,
            };
            Ok((status, sink.n_regions, diag, pstats, prep_s, summary))
        }
        SinkKind::Boundary => {
            let mut sink = BoundaryOnlySink::new(raw.p, settings.limits.max_memory_bytes);
            let (status, _class, diag, pstats, prep_s) =
                solve_with_sink_prof(raw, settings, &mut sink);
            let summary = SinkSummary::Boundary {
                total_halfspaces: sink.b_reg.len(),
                sink_bytes: sink.current_bytes(),
            };
            Ok((status, sink.n_regions, diag, pstats, prep_s, summary))
        }
        SinkKind::Lipschitz => {
            let mut sink = match lip_rows {
                Some(rows) => LipschitzSink::try_with_row_indices(raw.n, raw.p, rows.to_vec())?,
                None => LipschitzSink::new(raw.n, raw.p),
            };
            let (status, _class, diag, pstats, prep_s) =
                solve_with_sink_prof(raw, settings, &mut sink);
            let summary = SinkSummary::Lipschitz {
                max_spectral_norm: sink.max_spectral_norm,
                max_frobenius_norm: sink.max_frobenius_norm,
                max_l1_norm: sink.max_l1_norm,
                max_linf_norm: sink.max_linf_norm,
                worst_region_idx: sink.worst_region_idx,
                worst_cheb_center: sink.worst_cheb_center_orig,
                worst_active_set: sink.worst_active_set,
            };
            Ok((status, sink.n_regions, diag, pstats, prep_s, summary))
        }
        SinkKind::Full => unreachable!("run_streaming_sink called with SinkKind::Full"),
    }
}

/// Run `verify_solution_with_config` forwarding the remaining `--timeout` budget
/// `rem = (tot - wall_s).max(0.0)` and worker thread count `threads`.
pub(crate) fn verify_with_remaining_budget(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    timeout: Option<f64>,
    wall_s: f64,
    threads: usize,
) -> VerifyReport {
    let cfg = VerifyConfig {
        max_time_secs: timeout.map(|tot| (tot - wall_s).max(0.0)),
        threads,
        ..VerifyConfig::default()
    };
    verify_solution_with_config(raw, sol, &cfg)
}

pub(crate) fn format_jsonl(
    id: &str,
    sol: &ExplicitSolution,
    pstats: &PhaseStats,
    wall_s: f64,
    prep_s: f64,
    verify: Option<&VerifyReport>,
) -> String {
    let d = &sol.diagnostics;
    let solve_s = (wall_s - prep_s).max(0.0);
    let prof_lp = pstats.calls[PhaseBucket::ChkLp as usize];
    let n_lp = if prof_lp > 0 {
        prof_lp
    } else {
        d.n_lp_calls as u64
    };
    let (max_kkt, vp) = match verify {
        Some(rep) => {
            let mk = if rep.max_kkt_err.is_nan() || d.max_kkt_residual.is_nan() {
                f64::NAN
            } else {
                rep.max_kkt_err.max(d.max_kkt_residual)
            };
            (mk, if rep.passed { "true" } else { "false" })
        }
        None => (d.max_kkt_residual, "null"),
    };
    format!(
        "{{\"id\":{},\"status\":{},\"n_cr\":{},\"wall_s\":{},\"prep_s\":{},\"solve_s\":{},\"n_checked\":{},\"n_lp\":{},\"n_qr\":{},\"n_eft_ir\":{},\"n_thin\":{},\"n_ambig_kept\":{},\"n_ambig_thin\":{},\"inward_probes\":{},\"max_kkt\":{},\"verify_pass\":{},\"prof_str\":{}}}",
        json_escape(id),
        json_escape(&sol.status.to_string()),
        sol.n_regions,
        fmt_f64(wall_s),
        fmt_f64(prep_s),
        fmt_f64(solve_s),
        d.n_candidates_checked,
        n_lp,
        d.n_qr_protected,
        d.n_eft_ir_calls,
        d.n_thin_traversed,
        d.n_ambiguous_radius_kept,
        d.n_ambiguous_radius_thin,
        d.inward_probes,
        fmt_f64(max_kkt),
        vp,
        json_escape(&pstats.format_compact()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_sink_jsonl(
    id: &str,
    status: &SolveStatus,
    n_regions: usize,
    diag: &SolveDiagnostics,
    pstats: &PhaseStats,
    wall_s: f64,
    prep_s: f64,
    summary: &SinkSummary,
) -> String {
    let solve_s = (wall_s - prep_s).max(0.0);
    let prof_lp = pstats.calls[PhaseBucket::ChkLp as usize];
    let n_lp = if prof_lp > 0 {
        prof_lp
    } else {
        diag.n_lp_calls as u64
    };
    let extra = match summary {
        SinkSummary::Count {
            total_halfspaces,
            min_radius_norm,
            max_radius_norm,
        } => format!(
            ",\"sink\":\"count\",\"total_halfspaces\":{total_halfspaces},\"min_radius_norm\":{},\"max_radius_norm\":{}",
            fmt_f64(*min_radius_norm),
            fmt_f64(*max_radius_norm),
        ),
        SinkSummary::Boundary {
            total_halfspaces,
            sink_bytes,
        } => format!(
            ",\"sink\":\"boundary\",\"total_halfspaces\":{total_halfspaces},\"sink_bytes\":{sink_bytes}"
        ),
        SinkSummary::Lipschitz {
            max_spectral_norm,
            max_frobenius_norm,
            max_l1_norm,
            max_linf_norm,
            worst_region_idx,
            worst_cheb_center,
            worst_active_set,
        } => {
            let worst =
                worst_region_idx.map_or_else(|| "null".to_string(), |idx| idx.to_string());
            let has_witness = !worst_cheb_center.is_empty() || !worst_active_set.is_empty();
            let cheb_json = if worst_cheb_center.is_empty() {
                "null".to_string()
            } else {
                let vals: Vec<String> = worst_cheb_center.iter().map(|&v| fmt_f64(v)).collect();
                format!("[{}]", vals.join(","))
            };
            let active_json = if !has_witness {
                "null".to_string()
            } else {
                let vals: Vec<String> = worst_active_set.iter().map(|v| v.to_string()).collect();
                format!("[{}]", vals.join(","))
            };
            format!(
                ",\"sink\":\"lipschitz\",\"max_spectral_norm\":{},\"max_frobenius_norm\":{},\"max_l1_norm\":{},\"max_linf_norm\":{},\"worst_region_idx\":{worst},\"worst_cheb_center\":{cheb_json},\"worst_active_set\":{active_json}",
                fmt_f64(*max_spectral_norm),
                fmt_f64(*max_frobenius_norm),
                fmt_f64(*max_l1_norm),
                fmt_f64(*max_linf_norm),
            )
        }
    };
    format!(
        "{{\"id\":{},\"status\":{},\"n_cr\":{},\"wall_s\":{},\"prep_s\":{},\"solve_s\":{},\"n_checked\":{},\"n_lp\":{},\"n_qr\":{},\"n_eft_ir\":{},\"n_thin\":{},\"n_ambig_kept\":{},\"n_ambig_thin\":{},\"inward_probes\":{},\"max_kkt\":{},\"verify_pass\":null,\"prof_str\":{}{extra}}}",
        json_escape(id),
        json_escape(&status.to_string()),
        n_regions,
        fmt_f64(wall_s),
        fmt_f64(prep_s),
        fmt_f64(solve_s),
        diag.n_candidates_checked,
        n_lp,
        diag.n_qr_protected,
        diag.n_eft_ir_calls,
        diag.n_thin_traversed,
        diag.n_ambiguous_radius_kept,
        diag.n_ambiguous_radius_thin,
        diag.inward_probes,
        fmt_f64(diag.max_kkt_residual),
        json_escape(&pstats.format_compact()),
    )
}

pub(crate) fn format_solve_summary_full(
    id: &str,
    sol: &ExplicitSolution,
    wall_s: f64,
    prep_s: f64,
    eff_threads: usize,
    verify: Option<&VerifyReport>,
) -> String {
    let solve_s = (wall_s - prep_s).max(0.0);
    let verify_str = match verify {
        Some(rep) if rep.passed => "pass",
        Some(_) => "fail",
        None => "off",
    };
    let max_kkt = match verify {
        Some(rep) => {
            if rep.max_kkt_err.is_nan() || sol.diagnostics.max_kkt_residual.is_nan() {
                f64::NAN
            } else {
                rep.max_kkt_err.max(sol.diagnostics.max_kkt_residual)
            }
        }
        None => sol.diagnostics.max_kkt_residual,
    };
    let has_duals = sol.aux.as_ref().is_some_and(|a| a.has_duals);
    let has_val = sol.aux.as_ref().is_some_and(|a| a.has_value_fn);
    format!(
        "summary [{id}]: status={} sink=full n_cr={} halfspaces={} wall={wall_s:.4}s (prep={prep_s:.4}s solve={solve_s:.4}s) max_kkt={} threads={eff_threads} laws={} duals={has_duals} value_fn={has_val} verify={verify_str}",
        sol.status,
        sol.n_regions,
        sol.n_halfspaces(),
        fmt_f64(max_kkt),
        sol.has_primal_laws(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn format_solve_summary_sink(
    id: &str,
    status: &SolveStatus,
    n_regions: usize,
    diag: &SolveDiagnostics,
    wall_s: f64,
    prep_s: f64,
    eff_threads: usize,
    summary: &SinkSummary,
) -> String {
    let solve_s = (wall_s - prep_s).max(0.0);
    let detail = match summary {
        SinkSummary::Count {
            total_halfspaces,
            min_radius_norm,
            max_radius_norm,
        } => format!(
            "sink=count halfspaces={total_halfspaces} r_norm=[{}, {}]",
            fmt_f64(*min_radius_norm),
            fmt_f64(*max_radius_norm),
        ),
        SinkSummary::Boundary {
            total_halfspaces,
            sink_bytes,
        } => format!("sink=boundary halfspaces={total_halfspaces} sink_bytes={sink_bytes}"),
        SinkSummary::Lipschitz {
            max_spectral_norm,
            max_frobenius_norm,
            max_l1_norm,
            max_linf_norm,
            worst_region_idx,
            worst_cheb_center,
            worst_active_set,
        } => {
            let worst = worst_region_idx.map_or_else(|| "none".to_string(), |idx| idx.to_string());
            let has_witness = !worst_cheb_center.is_empty() || !worst_active_set.is_empty();
            let cheb_str = if worst_cheb_center.is_empty() {
                "none".to_string()
            } else {
                let vals: Vec<String> = worst_cheb_center.iter().map(|&v| fmt_f64(v)).collect();
                format!("[{}]", vals.join(","))
            };
            let active_str = if !has_witness {
                "none".to_string()
            } else {
                let vals: Vec<String> = worst_active_set.iter().map(|v| v.to_string()).collect();
                format!("[{}]", vals.join(","))
            };
            format!(
                "sink=lipschitz max_spectral={} max_frobenius={} max_l1={} max_linf={} worst_region={worst} worst_cheb_center={cheb_str} worst_active_set={active_str}",
                fmt_f64(*max_spectral_norm),
                fmt_f64(*max_frobenius_norm),
                fmt_f64(*max_l1_norm),
                fmt_f64(*max_linf_norm),
            )
        }
    };
    format!(
        "summary [{id}]: status={status} {detail} n_cr={n_regions} wall={wall_s:.4}s (prep={prep_s:.4}s solve={solve_s:.4}s) max_kkt={} threads={eff_threads}",
        fmt_f64(diag.max_kkt_residual),
    )
}

pub(crate) fn format_fair_audit_jsonl(row: &FairAuditRow) -> String {
    let n_laws = row
        .n_laws_gt_1e6
        .map_or_else(|| "null".to_string(), |v| v.to_string());
    format!(
        "{{\"id\":{},\"n_emp_ge_1e7\":{},\"n_emp_gt_1e6\":{},\"n_laws_gt_1e6\":{},\"n_ext\":{},\"missed_tier_a_gt_1e6\":{},\"missed_upper_bound_gt_1e6\":{},\"strict_status\":\"{:?}\",\"relaxed_status\":\"{:?}\",\"runtime_s\":{}}}",
        json_escape(&row.problem_name), row.n_emp_ge_1e7, row.n_emp_gt_1e6, n_laws, row.n_ext,
        row.missed_tier_a_gt_1e6, row.missed_upper_bound_gt_1e6, row.strict_status, row.relaxed_status, fmt_f64(row.runtime_secs),
    )
}

fn log_verify_fail(id: &str, rep: &VerifyReport, max_reasons: usize) {
    let first = rep
        .fail_reasons
        .first()
        .map(|s| s.as_str())
        .unwrap_or("none");
    eprintln!(
        "VERIFY FAIL [{id}]: status={:?} struct={} kkt={} inter={} hrep={} ovlp={} gaps={} unres={} max_kkt={:.3e} first={first}",
        rep.status, rep.structural_errors, rep.kkt_failures, rep.interior_failures,
        rep.hrep_mismatches, rep.overlap_errors, rep.true_gaps, rep.unresolved_gaps, rep.max_kkt_err
    );
    for r in rep
        .fail_reasons
        .iter()
        .skip(1)
        .take(max_reasons.saturating_sub(1))
    {
        eprintln!("  reason: {r}");
    }
}

pub(crate) fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub(crate) fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    val.parse::<f64>()
        .map_err(|_| format!("invalid float for {flag}: {val}"))
}

/// Maximum supported positive `--timeout` value (`1e12` seconds, ~31,700 years).
pub(crate) const MAX_TIMEOUT_SECS: f64 = 1.0e12;

pub(crate) fn parse_timeout(val: &str, flag: &str) -> Result<Option<f64>, String> {
    let v = parse_f64(val, flag)?;
    if !v.is_finite() {
        return Err(format!("non-finite float for {flag}: {val}"));
    }
    if v < 0.0 {
        return Err(format!(
            "negative timeout for {flag}: {val} (use 0 for unlimited)"
        ));
    }
    if v == 0.0 {
        return Ok(None);
    }
    if v > MAX_TIMEOUT_SECS {
        return Err(format!(
            "timeout for {flag} ({val}) exceeds maximum supported {MAX_TIMEOUT_SECS:.0e} s"
        ));
    }
    let dur = Duration::try_from_secs_f64(v)
        .map_err(|_| format!("timeout duration overflow for {flag}: {val}"))?;
    if Instant::now().checked_add(dur).is_none() {
        return Err(format!("timeout deadline overflow for {flag}: {val}"));
    }
    Ok(Some(v))
}

pub(crate) fn parse_radius(val: &str, flag: &str) -> Result<f64, String> {
    let v = parse_f64(val, flag)?;
    if !v.is_finite() {
        return Err(format!("non-finite float for {flag}: {val}"));
    }
    if v < R_MIN_FLOOR {
        return Err(format!(
            "radius for {flag} ({val}) must be >= R_MIN_FLOOR ({R_MIN_FLOOR:.3e})"
        ));
    }
    Ok(v)
}

pub(crate) fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer for {flag}: {val}"))
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SolveCliArgs {
    pub input: PathBuf,
    pub radius: f64,
    pub strict_radius_cut: bool,
    pub timeout: Option<f64>,
    pub threads: usize,
    pub max_mem: Option<usize>,
    pub max_regions: Option<usize>,
    pub decomp_budget: usize,
    pub sink: SinkKind,
    pub lip_rows: Option<Vec<usize>>,
    pub no_laws: bool,
    pub compute_duals: bool,
    pub compute_value_fn: bool,
    pub do_verify: bool,
    pub summary: bool,
    pub out_path: Option<PathBuf>,
}

pub(crate) fn parse_solve_args(args: &[String]) -> Result<SolveCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let (mut input, mut radius, mut strict_radius_cut, mut timeout, mut threads) =
        (None, R_MIN, false, Some(60.0), 1usize);
    let (mut max_mem, mut max_regions, mut decomp_budget, mut sink, mut lip_rows) =
        (None, None, 0usize, SinkKind::Full, None);
    let (mut no_laws, mut compute_duals, mut compute_value_fn) = (false, false, false);
    let (mut do_verify, mut summary, mut out_path) = (false, false, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--radius" => radius = parse_radius(&next_arg(args, &mut i, "--radius")?, "--radius")?,
            "--strict-radius-cut" => strict_radius_cut = true,
            "--timeout" => {
                timeout = parse_timeout(&next_arg(args, &mut i, "--timeout")?, "--timeout")?;
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?
            }
            "--max-mem" => {
                max_mem = parse_mem_bytes(&next_arg(args, &mut i, "--max-mem")?, "--max-mem")?;
            }
            "--max-regions" => {
                max_regions =
                    parse_max_regions(&next_arg(args, &mut i, "--max-regions")?, "--max-regions")?;
            }
            "--decomp-budget" => {
                decomp_budget = parse_usize(
                    &next_arg(args, &mut i, "--decomp-budget")?,
                    "--decomp-budget",
                )?;
            }
            "--sink" => sink = parse_sink_kind(&next_arg(args, &mut i, "--sink")?, "--sink")?,
            "--lip-rows" => {
                lip_rows = Some(parse_u_indices(
                    &next_arg(args, &mut i, "--lip-rows")?,
                    "--lip-rows",
                )?);
            }
            "--no-laws" => no_laws = true,
            "--duals" => compute_duals = true,
            "--value-fn" => compute_value_fn = true,
            "--verify" => do_verify = true,
            "--summary" => summary = true,
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => {
                if input.is_some() {
                    return Err(format!("unexpected argument: {a}"));
                }
                input = Some(PathBuf::from(a));
            }
        }
        i += 1;
    }

    let path = input.ok_or_else(|| format!("missing <file.mpqpbin>\n{USAGE}"))?;
    validate_cli_options(
        sink,
        lip_rows.is_some(),
        do_verify,
        out_path.is_some(),
        no_laws,
        compute_duals,
        compute_value_fn,
    )?;
    Ok(SolveCliArgs {
        input: path,
        radius,
        strict_radius_cut,
        timeout,
        threads,
        max_mem,
        max_regions,
        decomp_budget,
        sink,
        lip_rows,
        no_laws,
        compute_duals,
        compute_value_fn,
        do_verify,
        summary,
        out_path,
    })
}

pub(crate) fn cmd_solve(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_solve_args(args)?;
    let raw = MpqpRaw::load_mpqpbin(&parsed.input)?;
    let eff_threads = resolve_cli_threads(parsed.threads);
    let settings = build_settings_full(
        parsed.radius,
        parsed.timeout,
        eff_threads,
        parsed.max_regions,
        parsed.max_mem,
        parsed.decomp_budget,
        parsed.strict_radius_cut,
        parsed.sink,
        parsed.no_laws,
        parsed.compute_duals,
        parsed.compute_value_fn,
    );
    let id = file_id(&parsed.input);

    if parsed.sink == SinkKind::Full {
        let t0 = Instant::now();
        let (sol, pstats, prep_s) = solve_with_settings_prof(&raw, &settings);
        let wall_s = t0.elapsed().as_secs_f64();

        if let Some(ref out) = parsed.out_path {
            if sol.status == SolveStatus::Solved {
                if let Some(par) = out.parent().filter(|par| !par.as_os_str().is_empty()) {
                    fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?;
                }
                sol.save_empqpsol(out)?;
            }
        }
        let verify_rep = (parsed.do_verify && sol.status == SolveStatus::Solved)
            .then(|| verify_with_remaining_budget(&raw, &sol, parsed.timeout, wall_s, eff_threads));
        println!(
            "{}",
            format_jsonl(&id, &sol, &pstats, wall_s, prep_s, verify_rep.as_ref())
        );
        if parsed.summary {
            eprintln!(
                "{}",
                format_solve_summary_full(
                    &id,
                    &sol,
                    wall_s,
                    prep_s,
                    eff_threads,
                    verify_rep.as_ref()
                )
            );
        }

        if let Some(ref rep) = verify_rep {
            if !rep.passed {
                log_verify_fail(&id, rep, 5);
                return Ok(ExitCode::from(2));
            }
        }
        Ok(if sol.status == SolveStatus::Solved {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        })
    } else {
        let t0 = Instant::now();
        let (status, n_regions, diag, pstats, prep_s, sink_summary) =
            run_streaming_sink(&raw, &settings, parsed.sink, parsed.lip_rows.as_deref())?;
        let wall_s = t0.elapsed().as_secs_f64();
        println!(
            "{}",
            format_sink_jsonl(
                &id,
                &status,
                n_regions,
                &diag,
                &pstats,
                wall_s,
                prep_s,
                &sink_summary
            )
        );
        if parsed.summary {
            eprintln!(
                "{}",
                format_solve_summary_sink(
                    &id,
                    &status,
                    n_regions,
                    &diag,
                    wall_s,
                    prep_s,
                    eff_threads,
                    &sink_summary
                )
            );
        }
        Ok(if status == SolveStatus::Solved {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BenchCliArgs {
    pub files: Vec<PathBuf>,
    pub dir_opt: Option<PathBuf>,
    pub suite_opt: Option<PathBuf>,
    pub groups: Vec<String>,
    pub radius: f64,
    pub strict_radius_cut: bool,
    pub timeout: Option<f64>,
    pub threads: usize,
    pub max_mem: Option<usize>,
    pub max_regions: Option<usize>,
    pub decomp_budget: usize,
    pub sink: SinkKind,
    pub lip_rows: Option<Vec<usize>>,
    pub no_laws: bool,
    pub compute_duals: bool,
    pub compute_value_fn: bool,
    pub do_verify: bool,
    pub summary: bool,
    pub out_path: Option<PathBuf>,
}

pub(crate) fn parse_bench_args(args: &[String]) -> Result<BenchCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let (mut files, mut dir_opt, mut suite_opt) = (Vec::new(), None, None);
    let (mut groups, mut radius, mut strict_radius_cut, mut timeout, mut threads) =
        (Vec::new(), R_MIN, false, Some(30.0), 1usize);
    let (mut max_mem, mut max_regions, mut decomp_budget, mut sink, mut lip_rows) =
        (None, None, 0usize, SinkKind::Full, None);
    let (mut no_laws, mut compute_duals, mut compute_value_fn) = (false, false, false);
    let (mut do_verify, mut summary, mut out_path) = (false, false, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--files" => {
                for s in next_arg(args, &mut i, "--files")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                {
                    files.push(PathBuf::from(s.trim()));
                }
            }
            "--dir" => dir_opt = Some(PathBuf::from(next_arg(args, &mut i, "--dir")?)),
            "--all-suite" => {
                suite_opt = Some(PathBuf::from(next_arg(args, &mut i, "--all-suite")?))
            }
            "--groups" => {
                for s in next_arg(args, &mut i, "--groups")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                {
                    groups.push(s.trim().to_string());
                }
            }
            "--radius" => radius = parse_radius(&next_arg(args, &mut i, "--radius")?, "--radius")?,
            "--strict-radius-cut" => strict_radius_cut = true,
            "--timeout" => {
                timeout = parse_timeout(&next_arg(args, &mut i, "--timeout")?, "--timeout")?;
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?
            }
            "--max-mem" => {
                max_mem = parse_mem_bytes(&next_arg(args, &mut i, "--max-mem")?, "--max-mem")?;
            }
            "--max-regions" => {
                max_regions =
                    parse_max_regions(&next_arg(args, &mut i, "--max-regions")?, "--max-regions")?;
            }
            "--decomp-budget" => {
                decomp_budget = parse_usize(
                    &next_arg(args, &mut i, "--decomp-budget")?,
                    "--decomp-budget",
                )?;
            }
            "--sink" => sink = parse_sink_kind(&next_arg(args, &mut i, "--sink")?, "--sink")?,
            "--lip-rows" => {
                lip_rows = Some(parse_u_indices(
                    &next_arg(args, &mut i, "--lip-rows")?,
                    "--lip-rows",
                )?);
            }
            "--no-laws" => no_laws = true,
            "--duals" => compute_duals = true,
            "--value-fn" => compute_value_fn = true,
            "--verify" => do_verify = true,
            "--summary" => summary = true,
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a => return Err(format!("unknown flag: {a}")),
        }
        i += 1;
    }
    validate_cli_options(
        sink,
        lip_rows.is_some(),
        do_verify,
        false,
        no_laws,
        compute_duals,
        compute_value_fn,
    )?;
    Ok(BenchCliArgs {
        files,
        dir_opt,
        suite_opt,
        groups,
        radius,
        strict_radius_cut,
        timeout,
        threads,
        max_mem,
        max_regions,
        decomp_budget,
        sink,
        lip_rows,
        no_laws,
        compute_duals,
        compute_value_fn,
        do_verify,
        summary,
        out_path,
    })
}

pub(crate) fn cmd_bench(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_bench_args(args)?;
    let mut files = parsed.files;
    if let Some(ref d) = parsed.dir_opt {
        collect_mpqpbin(d, &mut files)?;
    }
    if let Some(ref s) = parsed.suite_opt {
        files.extend(collect_suite(s, &parsed.groups)?);
    }
    if files.is_empty() {
        return Err(format!("no input files specified\n{USAGE}"));
    }

    let mut writer: Option<BufWriter<File>> = match parsed.out_path {
        Some(ref p) => {
            if let Some(par) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
                fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?;
            }
            Some(BufWriter::new(
                File::create(p).map_err(|e| format!("{}: {e}", p.display()))?,
            ))
        }
        None => None,
    };

    let eff_threads = resolve_cli_threads(parsed.threads);
    let settings = build_settings_full(
        parsed.radius,
        parsed.timeout,
        eff_threads,
        parsed.max_regions,
        parsed.max_mem,
        parsed.decomp_budget,
        parsed.strict_radius_cut,
        parsed.sink,
        parsed.no_laws,
        parsed.compute_duals,
        parsed.compute_value_fn,
    );
    let do_verify = parsed.do_verify;
    let timeout = parsed.timeout;
    let mut stdout = io::stdout().lock();
    let (mut n_solved, mut n_load_err, mut n_solve_fail, mut n_vpass, mut n_vfail) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut total_cr, mut total_wall_s, mut worst_kkt) = (0usize, 0.0f64, 0.0f64);

    for path in &files {
        let id = file_id(path);
        let line = match MpqpRaw::load_mpqpbin(path) {
            Err(err) => {
                n_load_err += 1;
                eprintln!("LOAD ERROR [{id}]: {err}");
                let extra = if parsed.sink == SinkKind::Full {
                    String::new()
                } else {
                    format!(",\"sink\":{}", json_escape(parsed.sink.as_str()))
                };
                format!(
                    "{{\"id\":{},\"status\":\"LoadError\",\"n_cr\":0,\"wall_s\":0.0,\"prep_s\":0.0,\"solve_s\":0.0,\"n_checked\":0,\"n_lp\":0,\"n_qr\":0,\"n_eft_ir\":0,\"n_thin\":0,\"n_ambig_kept\":0,\"n_ambig_thin\":0,\"inward_probes\":0,\"max_kkt\":0.0,\"verify_pass\":null,\"prof_str\":\"\"{extra}}}",
                    json_escape(&id),
                )
            }
            Ok(raw) => {
                if parsed.sink == SinkKind::Full {
                    let t0 = Instant::now();
                    let (sol, pstats, prep_s) = solve_with_settings_prof(&raw, &settings);
                    let wall_s = t0.elapsed().as_secs_f64();
                    total_wall_s += wall_s;
                    total_cr = total_cr.saturating_add(sol.n_regions);
                    if sol.status == SolveStatus::Solved {
                        n_solved += 1;
                    } else {
                        n_solve_fail += 1;
                    }
                    let verify_rep = (do_verify && sol.status == SolveStatus::Solved).then(|| {
                        let rep =
                            verify_with_remaining_budget(&raw, &sol, timeout, wall_s, eff_threads);
                        if rep.passed {
                            n_vpass += 1;
                        } else {
                            n_vfail += 1;
                            log_verify_fail(&id, &rep, 1);
                        }
                        rep
                    });
                    let row_kkt = match verify_rep.as_ref() {
                        Some(rep) => {
                            if rep.max_kkt_err.is_nan() || sol.diagnostics.max_kkt_residual.is_nan()
                            {
                                f64::NAN
                            } else {
                                rep.max_kkt_err.max(sol.diagnostics.max_kkt_residual)
                            }
                        }
                        None => sol.diagnostics.max_kkt_residual,
                    };
                    worst_kkt = if worst_kkt.is_nan() || row_kkt.is_nan() {
                        f64::NAN
                    } else {
                        worst_kkt.max(row_kkt)
                    };
                    format_jsonl(&id, &sol, &pstats, wall_s, prep_s, verify_rep.as_ref())
                } else {
                    let t0 = Instant::now();
                    match run_streaming_sink(
                        &raw,
                        &settings,
                        parsed.sink,
                        parsed.lip_rows.as_deref(),
                    ) {
                        Ok((status, n_regions, diag, pstats, prep_s, sink_summary)) => {
                            let wall_s = t0.elapsed().as_secs_f64();
                            total_wall_s += wall_s;
                            total_cr = total_cr.saturating_add(n_regions);
                            if status == SolveStatus::Solved {
                                n_solved += 1;
                            } else {
                                n_solve_fail += 1;
                            }
                            worst_kkt = if worst_kkt.is_nan() || diag.max_kkt_residual.is_nan() {
                                f64::NAN
                            } else {
                                worst_kkt.max(diag.max_kkt_residual)
                            };
                            format_sink_jsonl(
                                &id,
                                &status,
                                n_regions,
                                &diag,
                                &pstats,
                                wall_s,
                                prep_s,
                                &sink_summary,
                            )
                        }
                        Err(err) => {
                            n_solve_fail += 1;
                            eprintln!("SINK ERROR [{id}]: {err}");
                            let extra = format!(",\"sink\":{}", json_escape(parsed.sink.as_str()));
                            format!(
                                "{{\"id\":{},\"status\":\"InvalidInput\",\"n_cr\":0,\"wall_s\":0.0,\"prep_s\":0.0,\"solve_s\":0.0,\"n_checked\":0,\"n_lp\":0,\"n_qr\":0,\"n_eft_ir\":0,\"n_thin\":0,\"n_ambig_kept\":0,\"n_ambig_thin\":0,\"inward_probes\":0,\"max_kkt\":0.0,\"verify_pass\":null,\"prof_str\":\"\"{extra}}}",
                                json_escape(&id),
                            )
                        }
                    }
                }
            }
        };
        writeln!(stdout, "{line}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        if let Some(ref mut w) = writer {
            writeln!(w, "{line}").map_err(|e| e.to_string())?;
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    if parsed.summary {
        let avg_wall = total_wall_s / (files.len() as f64);
        eprintln!(
            "bench summary: sink={} total={} solved={} load_err={n_load_err} solve_fail={n_solve_fail} total_cr={} total_wall={total_wall_s:.4}s avg_wall={avg_wall:.4}s worst_kkt={} verify_pass={n_vpass} verify_fail={n_vfail}",
            parsed.sink.as_str(),
            files.len(),
            n_solved,
            total_cr,
            fmt_f64(worst_kkt),
        );
    }
    eprintln!(
        "bench complete: total={} solved={} load_err={n_load_err} solve_fail={n_solve_fail} verify_pass={} verify_fail={}",
        files.len(),
        n_solved,
        n_vpass,
        n_vfail
    );
    Ok(if n_vfail > 0 {
        ExitCode::from(2)
    } else if n_load_err > 0 || n_solve_fail > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VerifyCliArgs {
    pub raw_path: String,
    pub sol_path: String,
    pub timeout: Option<f64>,
    pub threads: usize,
}

pub(crate) fn parse_verify_args(args: &[String]) -> Result<VerifyCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let (mut pos_args, mut timeout, mut threads) = (Vec::new(), None, 1usize);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--timeout" => {
                timeout = parse_timeout(&next_arg(args, &mut i, "--timeout")?, "--timeout")?;
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?;
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => pos_args.push(a.to_string()),
        }
        i += 1;
    }
    if pos_args.len() != 2 {
        return Err(format!("expected <file.mpqpbin> <sol.empqpsol>\n{USAGE}"));
    }
    Ok(VerifyCliArgs {
        raw_path: pos_args.remove(0),
        sol_path: pos_args.remove(0),
        timeout,
        threads,
    })
}

pub(crate) fn cmd_verify(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_verify_args(args)?;
    let raw = MpqpRaw::load_mpqpbin(&parsed.raw_path)?;
    let sol = ExplicitSolution::load_empqpsol(&parsed.sol_path)?;
    let cfg = VerifyConfig {
        max_time_secs: parsed.timeout,
        threads: resolve_cli_threads(parsed.threads),
        ..VerifyConfig::default()
    };
    let rep = verify_solution_with_config(&raw, &sol, &cfg);
    println!(
        "{{\"id\":{},\"passed\":{},\"status\":\"{:?}\",\"n_cr\":{},\"max_kkt\":{},\"structural_errors\":{},\"kkt_failures\":{},\"interior_failures\":{},\"hrep_mismatches\":{},\"overlap_errors\":{},\"true_gaps\":{},\"unresolved_gaps\":{},\"elapsed_s\":{}}}",
        json_escape(&file_id(Path::new(&parsed.raw_path))), rep.passed, rep.status, sol.n_regions,
        fmt_f64(rep.max_kkt_err), rep.structural_errors, rep.kkt_failures, rep.interior_failures,
        rep.hrep_mismatches, rep.overlap_errors, rep.true_gaps, rep.unresolved_gaps, fmt_f64(rep.elapsed_secs),
    );
    for reason in &rep.fail_reasons {
        eprintln!("  reason: {reason}");
    }
    Ok(if rep.passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn external_table_from_solution(sol: &ExplicitSolution) -> Result<ExternalTable, String> {
    if sol.n_regions > 0 && !sol.has_primal_laws() {
        return Err(
            "cannot build external table from a --no-laws .empqpsol without primal control laws"
                .to_string(),
        );
    }
    let (n, p) = (sol.n, sol.p);
    let np = n
        .checked_mul(p)
        .ok_or_else(|| format!("external table n*p overflow ({n} * {p})"))?;
    let _total_law_elems = sol.n_regions.checked_mul(np).ok_or_else(|| {
        format!(
            "external table n_regions*n*p overflow ({} * {np})",
            sol.n_regions
        )
    })?;
    let mut regions =
        try_vec_with_capacity::<ExternalRegion>(sol.n_regions, "fair-audit external regions")?;
    for r in 0..sol.n_regions {
        let (a_orig, b_orig) = sol.region_halfspaces(r);
        let mut a_vec = try_vec_with_capacity::<f64>(a_orig.len(), "fair-audit region a_orig")?;
        a_vec.extend_from_slice(a_orig);
        let mut b_vec = try_vec_with_capacity::<f64>(b_orig.len(), "fair-audit region b_orig")?;
        b_vec.extend_from_slice(b_orig);
        let (f, g) = sol
            .region_law(r)
            .ok_or_else(|| format!("external solution missing primal law for region {r}"))?;
        let mut f_vec = try_vec_with_capacity::<f64>(f.len(), "fair-audit region f_z")?;
        f_vec.extend_from_slice(f);
        let mut g_vec = try_vec_with_capacity::<f64>(g.len(), "fair-audit region g_z")?;
        g_vec.extend_from_slice(g);
        regions.push(ExternalRegion {
            a_orig: a_vec,
            b_orig: b_vec,
            f_z: f_vec,
            g_z: g_vec,
        });
    }
    let mut tab = ExternalTable::new(n, p, regions);
    tab.thmin = Some(
        (0..p)
            .map(|j| sol.theta_center[j] - sol.theta_scale[j])
            .collect(),
    );
    tab.thmax = Some(
        (0..p)
            .map(|j| sol.theta_center[j] + sol.theta_scale[j])
            .collect(),
    );
    Ok(tab)
}

/// Maximum JSON container nesting depth permitted by [`JsonCursor`] (guards against stack overflow).
const MAX_JSON_DEPTH: usize = 64;

/// Zero-dependency recursive-descent JSON reader for `ExternalTable`.
pub(crate) struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    pub(crate) fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    pub(crate) fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", b as char, self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("incomplete \\uXXXX escape".to_string());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid hex in \\u escape".to_string())?;
        let code = u32::from_str_radix(hex, 16)
            .map_err(|_| "invalid hex digits in \\u escape".to_string())?;
        self.pos += 4;
        Ok(code)
    }

    pub(crate) fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut seg_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' || b == b'\\' {
                if self.pos > seg_start {
                    let seg = std::str::from_utf8(&self.bytes[seg_start..self.pos])
                        .map_err(|_| "invalid UTF-8 sequence in JSON string".to_string())?;
                    out.push_str(seg);
                }
                self.pos += 1;
                if b == b'"' {
                    return Ok(out);
                }
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                } else {
                                    return Err("invalid low surrogate in \\u escape".to_string());
                                }
                            } else {
                                return Err("unpaired high surrogate in \\u escape".to_string());
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low surrogate in \\u escape".to_string());
                        } else if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
                seg_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated JSON string".to_string())
    }

    pub(crate) fn parse_number_str(&mut self) -> Result<&'a str, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected JSON number at byte {start}"));
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())
    }

    fn parse_f64(&mut self) -> Result<f64, String> {
        let s = self.parse_number_str()?;
        let v = s
            .parse::<f64>()
            .map_err(|_| format!("invalid JSON float '{s}'"))?;
        if !v.is_finite() {
            return Err(format!("non-finite JSON float '{s}'"));
        }
        Ok(v)
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        let s = self.parse_number_str()?;
        s.parse::<usize>()
            .map_err(|_| format!("invalid JSON usize '{s}'"))
    }

    fn parse_f64_array(&mut self) -> Result<Vec<f64>, String> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_f64()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(format!("expected ',' or ']' in array at byte {}", self.pos)),
            }
        }
    }

    pub(crate) fn skip_value(&mut self) -> Result<(), String> {
        self.skip_value_depth(0)
    }

    fn skip_value_depth(&mut self, depth: usize) -> Result<(), String> {
        if depth >= MAX_JSON_DEPTH {
            return Err(format!(
                "JSON nesting depth limit ({MAX_JSON_DEPTH}) exceeded at byte {}",
                self.pos
            ));
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("malformed object at byte {}", self.pos)),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value_depth(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("malformed array at byte {}", self.pos)),
                    }
                }
            }
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(())
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(())
            }
            Some(_) => {
                let _ = self.parse_f64()?;
                Ok(())
            }
            None => Err("unexpected EOF in JSON".to_string()),
        }
    }
}

fn parse_external_region_json(cur: &mut JsonCursor<'_>) -> Result<ExternalRegion, String> {
    cur.expect_byte(b'{')?;
    let (mut a_orig, mut b_orig, mut f_z, mut g_z) = (None, None, None, None);
    if cur.peek() == Some(b'}') {
        cur.pos += 1;
    } else {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match key.as_str() {
                "a_orig" => a_orig = Some(cur.parse_f64_array()?),
                "b_orig" => b_orig = Some(cur.parse_f64_array()?),
                "f_z" => f_z = Some(cur.parse_f64_array()?),
                "g_z" => g_z = Some(cur.parse_f64_array()?),
                _ => cur.skip_value()?,
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    cur.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in ExternalRegion at {}",
                        cur.pos
                    ))
                }
            }
        }
    }
    Ok(ExternalRegion {
        a_orig: a_orig.ok_or_else(|| "ExternalRegion missing 'a_orig'".to_string())?,
        b_orig: b_orig.ok_or_else(|| "ExternalRegion missing 'b_orig'".to_string())?,
        f_z: f_z.ok_or_else(|| "ExternalRegion missing 'f_z'".to_string())?,
        g_z: g_z.ok_or_else(|| "ExternalRegion missing 'g_z'".to_string())?,
    })
}

pub(crate) fn parse_external_table_json(src: &str) -> Result<ExternalTable, String> {
    let mut cur = JsonCursor::new(src);
    cur.expect_byte(b'{')?;
    let (mut n, mut p, mut n_eq) = (None, None, None);
    let (mut thmin, mut thmax, mut regions) = (None, None, None);

    if cur.peek() == Some(b'}') {
        cur.pos += 1;
    } else {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match key.as_str() {
                "n" => n = Some(cur.parse_usize()?),
                "p" => p = Some(cur.parse_usize()?),
                "thmin" => {
                    if cur.peek() == Some(b'n') {
                        cur.skip_value()?;
                    } else {
                        thmin = Some(cur.parse_f64_array()?);
                    }
                }
                "thmax" => {
                    if cur.peek() == Some(b'n') {
                        cur.skip_value()?;
                    } else {
                        thmax = Some(cur.parse_f64_array()?);
                    }
                }
                "n_eq" => {
                    if cur.peek() == Some(b'n') {
                        cur.skip_value()?;
                    } else {
                        n_eq = Some(cur.parse_usize()?);
                    }
                }
                "regions" => {
                    cur.expect_byte(b'[')?;
                    let mut regs = Vec::new();
                    if cur.peek() == Some(b']') {
                        cur.pos += 1;
                    } else {
                        loop {
                            regs.push(parse_external_region_json(&mut cur)?);
                            match cur.peek() {
                                Some(b',') => cur.pos += 1,
                                Some(b']') => {
                                    cur.pos += 1;
                                    break;
                                }
                                _ => {
                                    return Err(format!(
                                        "expected ',' or ']' in regions array at {}",
                                        cur.pos
                                    ))
                                }
                            }
                        }
                    }
                    regions = Some(regs);
                }
                _ => cur.skip_value()?,
            }
            match cur.peek() {
                Some(b',') => cur.pos += 1,
                Some(b'}') => {
                    cur.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in ExternalTable at {}",
                        cur.pos
                    ))
                }
            }
        }
    }
    if cur.peek().is_some() {
        return Err(format!(
            "trailing bytes after ExternalTable JSON at {}",
            cur.pos
        ));
    }

    let mut tab = ExternalTable::new(
        n.ok_or_else(|| "ExternalTable JSON missing 'n'".to_string())?,
        p.ok_or_else(|| "ExternalTable JSON missing 'p'".to_string())?,
        regions.ok_or_else(|| "ExternalTable JSON missing 'regions'".to_string())?,
    );
    tab.thmin = thmin;
    tab.thmax = thmax;
    tab.n_eq = n_eq;
    Ok(tab)
}

fn load_external_table(
    path: &Path,
    expected_dims: (usize, usize),
) -> Result<ExternalTable, String> {
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let tab = parse_external_table_json(&text)?;
        if (tab.n, tab.p) != expected_dims {
            return Err(format!(
                "external table dimension mismatch: expected (n={}, p={}), got (n={}, p={})",
                expected_dims.0, expected_dims.1, tab.n, tab.p
            ));
        }
        Ok(tab)
    } else {
        let ext_sol = ExplicitSolution::load_empqpsol(path)?;
        if (ext_sol.n, ext_sol.p) != expected_dims {
            return Err(format!(
                "external solution dimension mismatch: expected (n={}, p={}), got (n={}, p={})",
                expected_dims.0, expected_dims.1, ext_sol.n, ext_sol.p
            ));
        }
        external_table_from_solution(&ext_sol)
    }
}

pub(crate) fn cmd_fair_audit(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let (mut pos_args, mut want_tier_b, mut out_path) = (Vec::new(), false, None);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier-b" => want_tier_b = true,
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => pos_args.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if pos_args.len() < 2 || pos_args.len() > 3 {
        return Err(format!(
            "expected <file.mpqpbin> <sol.empqpsol> [<ext.empqpsol|ext.json>]\n{USAGE}"
        ));
    }

    let raw = MpqpRaw::load_mpqpbin(&pos_args[0])?;
    let sol = ExplicitSolution::load_empqpsol(&pos_args[1])?;
    if (sol.n, sol.p) != (raw.n, raw.p) {
        return Err(format!(
            "solution dimension mismatch: expected (n={}, p={}), got (n={}, p={})",
            raw.n, raw.p, sol.n, sol.p
        ));
    }
    if sol.n_regions > 0 && !sol.has_primal_laws() {
        return Err(
            "fair-audit requires materialized primal laws in <sol.empqpsol> (cannot audit a --no-laws solution)"
                .to_string(),
        );
    }
    let ext_table = if pos_args.len() == 3 {
        load_external_table(&pos_args[2], (raw.n, raw.p))?
    } else {
        let mut self_tab = external_table_from_solution(&sol)?;
        self_tab.n_eq = Some(raw.n_eq);
        self_tab
    };

    let t0 = Instant::now();
    let tier_a = audit_external_tier_a(&raw, &sol, &ext_table);
    let tier_b = if want_tier_b {
        match compute_tier_b_distinct_laws(&raw, &sol) {
            Ok(tb) => Some(tb),
            Err(reason) => {
                eprintln!("warning: skipping --tier-b: {reason}");
                None
            }
        }
    } else {
        None
    };
    let elapsed_s = t0.elapsed().as_secs_f64();

    let id = file_id(&pos_args[0]);
    let row = build_fair_audit_row(
        &id,
        &tier_a,
        tier_b.as_ref(),
        ext_table.regions.len(),
        elapsed_s,
    );
    let line = format_fair_audit_jsonl(&row);
    println!("{line}");

    if let Some(ref p) = out_path {
        if let Some(par) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?;
        }
        let mut f = File::create(p).map_err(|e| format!("{}: {e}", p.display()))?;
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
    }
    for note in &tier_a.notes {
        eprintln!("  note: {note}");
    }
    for miss in tier_a.misses.iter().take(5) {
        eprintln!(
            "  miss [r={} {:?}]: {}",
            miss.region_idx, miss.kind, miss.detail
        );
    }
    Ok(match row.strict_status {
        AuditStatus::Pass => ExitCode::SUCCESS,
        AuditStatus::Fail | AuditStatus::Unknown => ExitCode::from(1),
    })
}

/// Deterministic zero-dependency SplitMix64 PRNG for CLI evaluation benchmarks.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub(crate) fn next_sym(&mut self) -> f64 {
        2.0 * self.next_unit() - 1.0
    }
}

pub(crate) fn parse_scalar_type(val: &str, flag: &str) -> Result<ScalarType, String> {
    match val.to_ascii_lowercase().as_str() {
        "f64" | "double" => Ok(ScalarType::F64),
        "f32" | "float" => Ok(ScalarType::F32),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected f64|f32)"
        )),
    }
}

fn scalar_type_as_str(scalar: ScalarType) -> &'static str {
    match scalar {
        ScalarType::F64 => "f64",
        ScalarType::F32 => "f32",
    }
}

pub(crate) fn parse_codegen_index_mode(val: &str, flag: &str) -> Result<CodegenIndexMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "fast-bst" | "fast_bst" | "fastbst" | "fast" => Ok(CodegenIndexMode::FastBst),
        "tondel" | "tondel-ohdd" | "tondel_ohdd" | "ohdd" => Ok(CodegenIndexMode::TondelOhdd),
        "bvh" => Ok(CodegenIndexMode::Bvh),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected fast-bst|tondel|bvh)"
        )),
    }
}

fn codegen_index_mode_as_str(mode: CodegenIndexMode) -> &'static str {
    match mode {
        CodegenIndexMode::FastBst => "fast-bst",
        CodegenIndexMode::Bvh => "bvh",
        CodegenIndexMode::TondelOhdd => "tondel",
    }
}

pub(crate) fn parse_codegen_boundary_policy(
    val: &str,
    flag: &str,
) -> Result<CodegenBoundaryPolicy, String> {
    match val.to_ascii_lowercase().as_str() {
        "auto" => Ok(CodegenBoundaryPolicy::Auto),
        "strict" => Ok(CodegenBoundaryPolicy::Strict),
        "extrapolate" => Ok(CodegenBoundaryPolicy::Extrapolate),
        "clamp" | "clamp-domain" | "clamp_domain" => Ok(CodegenBoundaryPolicy::ClampDomain),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected auto|strict|extrapolate|clamp)"
        )),
    }
}

fn codegen_boundary_policy_as_str(policy: CodegenBoundaryPolicy) -> &'static str {
    match policy {
        CodegenBoundaryPolicy::Auto => "auto",
        CodegenBoundaryPolicy::Strict => "strict",
        CodegenBoundaryPolicy::Extrapolate => "extrapolate",
        CodegenBoundaryPolicy::ClampDomain => "clamp",
    }
}

pub(crate) fn parse_u_indices(val: &str, flag: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tok in val.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            return Err(format!("empty index in {flag}: {val}"));
        }
        let idx = parse_usize(trimmed, flag)?;
        if !seen.insert(idx) {
            return Err(format!("duplicate index {idx} in {flag}: {val}"));
        }
        out.push(idx);
    }
    if out.is_empty() {
        return Err(format!("empty index list for {flag}"));
    }
    Ok(out)
}

pub(crate) fn parse_clip_bounds(val: &str, flag: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in val.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            return Err(format!("empty bound in {flag}: {val}"));
        }
        let v = parse_f64(trimmed, flag)?;
        if v.is_nan() {
            return Err(format!("NaN is not allowed for {flag}: {val}"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!("empty bound list for {flag}"));
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CodegenCCliArgs {
    pub sol_path: PathBuf,
    pub out_dir: PathBuf,
    pub prefix: String,
    pub scalar: ScalarType,
    pub storage_scalar: Option<ScalarType>,
    pub index_mode: CodegenIndexMode,
    pub boundary_policy: CodegenBoundaryPolicy,
    pub ohdd_dual: usize,
    pub ohdd_dag: bool,
    pub u_indices: Option<Vec<usize>>,
    pub clip_min: Option<Vec<f64>>,
    pub clip_max: Option<Vec<f64>>,
    pub clip_prune: bool,
    pub law_dedup_tol: f64,
    pub inline_limit: usize,
    pub fast_bst_max_nodes: usize,
    pub single_header: bool,
    pub verify_cc: bool,
}

pub(crate) fn parse_codegen_c_args(args: &[String]) -> Result<CodegenCCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let mut sol_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut prefix = DEFAULT_PREFIX.to_string();
    let mut scalar = ScalarType::F64;
    let mut storage_scalar: Option<ScalarType> = None;
    let mut index_mode = CodegenIndexMode::FastBst;
    let mut boundary_policy = CodegenBoundaryPolicy::Auto;
    let mut ohdd_dual: usize = 0;
    let mut ohdd_dual_set = false;
    let mut ohdd_dag = false;
    let mut u_indices: Option<Vec<usize>> = None;
    let mut clip_min: Option<Vec<f64>> = None;
    let mut clip_max: Option<Vec<f64>> = None;
    let mut clip_prune = false;
    let mut law_dedup_tol = DEFAULT_LAW_DEDUP_TOL;
    let mut law_dedup_tol_set = false;
    let mut inline_limit = DEFAULT_INLINE_NODE_LIMIT;
    let mut inline_limit_set = false;
    let mut fast_bst_max_nodes = DEFAULT_FAST_BST_MAX_NODES;
    let mut fast_bst_max_nodes_set = false;
    let mut single_header = false;
    let mut verify_cc = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out-dir")?)),
            "--prefix" => prefix = next_arg(args, &mut i, "--prefix")?,
            "--scalar" | "--precision" => {
                let flag = args[i].clone();
                scalar = parse_scalar_type(&next_arg(args, &mut i, &flag)?, &flag)?;
            }
            "--storage-scalar" => {
                storage_scalar = Some(parse_scalar_type(
                    &next_arg(args, &mut i, "--storage-scalar")?,
                    "--storage-scalar",
                )?);
            }
            "--index" => {
                index_mode =
                    parse_codegen_index_mode(&next_arg(args, &mut i, "--index")?, "--index")?;
            }
            "--boundary" => {
                boundary_policy = parse_codegen_boundary_policy(
                    &next_arg(args, &mut i, "--boundary")?,
                    "--boundary",
                )?;
            }
            "--ohdd-dual" => {
                ohdd_dual = parse_usize(&next_arg(args, &mut i, "--ohdd-dual")?, "--ohdd-dual")?;
                ohdd_dual_set = true;
                if ohdd_dual > OHDD_MAX_DUAL_BRANCHES_LIMIT {
                    return Err(format!(
                        "--ohdd-dual ({ohdd_dual}) exceeds limit {OHDD_MAX_DUAL_BRANCHES_LIMIT}"
                    ));
                }
            }
            "--ohdd-dag" => ohdd_dag = true,
            "--u-indices" => {
                u_indices = Some(parse_u_indices(
                    &next_arg(args, &mut i, "--u-indices")?,
                    "--u-indices",
                )?);
            }
            "--clip-min" => {
                clip_min = Some(parse_clip_bounds(
                    &next_arg(args, &mut i, "--clip-min")?,
                    "--clip-min",
                )?);
            }
            "--clip-max" => {
                clip_max = Some(parse_clip_bounds(
                    &next_arg(args, &mut i, "--clip-max")?,
                    "--clip-max",
                )?);
            }
            "--clip-prune" => clip_prune = true,
            "--law-dedup-tol" => {
                let raw = next_arg(args, &mut i, "--law-dedup-tol")?;
                let v = parse_f64(&raw, "--law-dedup-tol")?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "--law-dedup-tol must be finite and non-negative (got {raw})"
                    ));
                }
                law_dedup_tol = if v == 0.0 { 0.0 } else { v };
                law_dedup_tol_set = true;
            }
            "--inline-limit" => {
                inline_limit =
                    parse_usize(&next_arg(args, &mut i, "--inline-limit")?, "--inline-limit")?;
                inline_limit_set = true;
            }
            "--fast-bst-max-nodes" => {
                fast_bst_max_nodes = parse_usize(
                    &next_arg(args, &mut i, "--fast-bst-max-nodes")?,
                    "--fast-bst-max-nodes",
                )?;
                if fast_bst_max_nodes == 0 {
                    return Err("--fast-bst-max-nodes must be >= 1".to_string());
                }
                fast_bst_max_nodes_set = true;
            }
            "--single-header" => single_header = true,
            "--verify-cc" => verify_cc = true,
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
    let sol_path = sol_path.ok_or_else(|| format!("missing <sol.empqpsol>\n{USAGE}"))?;
    let out_dir = out_dir.ok_or_else(|| format!("missing required --out-dir <dir>\n{USAGE}"))?;
    if (ohdd_dual_set || ohdd_dag) && index_mode != CodegenIndexMode::TondelOhdd {
        return Err("--ohdd-dual / --ohdd-dag require --index tondel".to_string());
    }
    if (law_dedup_tol_set || inline_limit_set || fast_bst_max_nodes_set)
        && index_mode != CodegenIndexMode::FastBst
    {
        return Err(
            "--law-dedup-tol / --inline-limit / --fast-bst-max-nodes require --index fast-bst"
                .to_string(),
        );
    }
    Ok(CodegenCCliArgs {
        sol_path,
        out_dir,
        prefix,
        scalar,
        storage_scalar,
        index_mode,
        boundary_policy,
        ohdd_dual,
        ohdd_dag,
        u_indices,
        clip_min,
        clip_max,
        clip_prune,
        law_dedup_tol,
        inline_limit,
        fast_bst_max_nodes,
        single_header,
        verify_cc,
    })
}

fn cc_compiler_stem(cc: &str) -> String {
    let fname = cc.rsplit(['/', '\\']).next().unwrap_or(cc);
    let lower = fname.to_ascii_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_string()
}

fn resolve_msvc_source_path(c_path: &Path) -> PathBuf {
    let raw = c_path.to_string_lossy();
    let needs_resolve =
        raw.starts_with(['-', '/']) || (c_path.is_relative() && raw.starts_with('\\'));
    if !needs_resolve {
        return c_path.to_path_buf();
    }
    if let Ok(canon) = fs::canonicalize(c_path) {
        let s = canon.to_string_lossy();
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            let b = stripped.as_bytes();
            if b.len() >= 3
                && b[0].is_ascii_alphabetic()
                && b[1] == b':'
                && (b[2] == b'\\' || b[2] == b'/')
            {
                return PathBuf::from(stripped);
            }
        }
        return canon;
    }
    if let Ok(cwd) = env::current_dir() {
        return cwd.join(c_path);
    }
    if raw.starts_with('-') && !c_path.has_root() {
        Path::new(".").join(c_path)
    } else {
        c_path.to_path_buf()
    }
}

pub(crate) fn build_verify_cc_args(
    cc: &str,
    c_path: &Path,
    scalar: ScalarType,
    storage_scalar: Option<ScalarType>,
) -> Vec<std::ffi::OsString> {
    let base = cc_compiler_stem(cc);
    if base == "cl" || base == "clang-cl" {
        let resolved = resolve_msvc_source_path(c_path);
        let mut tc_arg = std::ffi::OsString::from("/Tc");
        tc_arg.push(resolved.as_os_str());
        vec![
            "/nologo".into(),
            "/W4".into(),
            "/WX".into(),
            "/Zs".into(),
            tc_arg,
        ]
    } else {
        let mut args: Vec<std::ffi::OsString> = vec![
            "-std=c99".into(),
            "-Wall".into(),
            "-Wextra".into(),
            "-Werror".into(),
            "-Wpedantic".into(),
            "-Wconversion".into(),
            "-Wshadow".into(),
            "-Wfloat-equal".into(),
            "-Wstrict-prototypes".into(),
            "-fsyntax-only".into(),
        ];
        if scalar == ScalarType::F32 || storage_scalar == Some(ScalarType::F32) {
            args.push("-Wdouble-promotion".into());
        }
        let safe_path = if !c_path.has_root() && c_path.to_string_lossy().starts_with(['-', '@']) {
            Path::new(".").join(c_path)
        } else {
            c_path.to_path_buf()
        };
        args.push(safe_path.into_os_string());
        args
    }
}

fn verify_generated_c99(
    c_path: &Path,
    scalar: ScalarType,
    storage_scalar: Option<ScalarType>,
) -> Result<String, String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(cc_env) = env::var("CC") {
        let t = cc_env.trim();
        if !t.is_empty() {
            candidates.push(t.to_string());
        }
    }
    for name in ["gcc", "clang", "cc", "cl", "clang-cl"] {
        if !candidates.iter().any(|c| c == name) {
            candidates.push(name.to_string());
        }
    }

    for cc in &candidates {
        let mut cmd = Command::new(cc);
        cmd.args(build_verify_cc_args(cc, c_path, scalar, storage_scalar));
        match cmd.output() {
            Ok(out) => {
                if out.status.success() {
                    return Ok(cc.clone());
                }
                let stderr = String::from_utf8_lossy(&out.stderr);
                let stdout = String::from_utf8_lossy(&out.stdout);
                return Err(format!(
                    "--verify-cc failed with compiler '{cc}': {}{}",
                    stderr.trim(),
                    if stdout.trim().is_empty() {
                        String::new()
                    } else {
                        format!(" {}", stdout.trim())
                    }
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("--verify-cc failed to launch '{cc}': {e}")),
        }
    }
    Err(format!(
        "--verify-cc could not find a C compiler (tried: {})",
        candidates.join(", ")
    ))
}

pub(crate) fn format_codegen_c_jsonl(
    id: &str,
    opts: &CodegenOptions,
    header_path: &Path,
    source_path: &Path,
    wcet: &WcetReport,
    wall_s: f64,
) -> String {
    let scalar_str = scalar_type_as_str(opts.scalar);
    let storage_scalar_str = scalar_type_as_str(opts.effective_storage_scalar());
    let boundary_str =
        codegen_boundary_policy_as_str(opts.boundary_policy.resolve(wcet.index_mode));
    format!(
        "{{\"id\":{},\"prefix\":{},\"scalar\":{},\"storage_scalar\":{},\"index_mode\":{},\"boundary_policy\":{},\"single_header\":{},\"header\":{},\"source\":{},\"n_regions\":{},\"n_bvh_nodes\":{},\"n_halfspaces\":{},\"n_out\":{},\"max_bvh_depth\":{},\"flash_bytes_total\":{},\"flash_bytes_bvh\":{},\"flash_bytes_ohdd\":{},\"flash_bytes_halfspaces\":{},\"flash_bytes_laws\":{},\"stack_bytes_est\":{},\"ohdd_max_depth\":{},\"ohdd_n_internal\":{},\"ohdd_n_leaves\":{},\"ohdd_n_planes\":{},\"ohdd_max_leaf_regions\":{},\"ohdd_max_leaf_halfspaces\":{},\"ohdd_max_dual_branches\":{},\"ohdd_dag_merges\":{},\"fast_bst_n_unique_laws\":{},\"fast_bst_is_inlined\":{},\"fast_bst_pruned_saturated\":{},\"worst_case_halfspace_dots\":{},\"worst_case_flops\":{},\"wall_s\":{}}}",
        json_escape(id),
        json_escape(&opts.prefix),
        json_escape(scalar_str),
        json_escape(storage_scalar_str),
        json_escape(codegen_index_mode_as_str(wcet.index_mode)),
        json_escape(boundary_str),
        opts.single_header,
        json_escape(&header_path.display().to_string()),
        json_escape(&source_path.display().to_string()),
        wcet.n_regions,
        wcet.n_bvh_nodes,
        wcet.n_halfspaces,
        wcet.n_out,
        wcet.max_bvh_depth,
        wcet.flash_bytes_total,
        wcet.flash_bytes_bvh,
        wcet.flash_bytes_ohdd,
        wcet.flash_bytes_halfspaces,
        wcet.flash_bytes_laws,
        wcet.stack_bytes_est,
        wcet.ohdd_max_depth,
        wcet.ohdd_n_internal,
        wcet.ohdd_n_leaves,
        wcet.ohdd_n_planes,
        wcet.ohdd_max_leaf_regions,
        wcet.ohdd_max_leaf_halfspaces,
        wcet.ohdd_max_dual_branches,
        wcet.ohdd_dag_merges,
        wcet.fast_bst_n_unique_laws,
        wcet.fast_bst_is_inlined,
        wcet.fast_bst_pruned_saturated,
        wcet.worst_case_halfspace_dots,
        wcet.worst_case_flops,
        fmt_f64(wall_s),
    )
}

pub(crate) fn cmd_codegen_c(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_codegen_c_args(args)?;
    let mut opts = CodegenOptions::default()
        .with_prefix(parsed.prefix.clone())
        .with_scalar(parsed.scalar)
        .with_index_mode(parsed.index_mode)
        .with_boundary_policy(parsed.boundary_policy)
        .with_clip_prune_saturated(parsed.clip_prune)
        .with_law_dedup_tol(parsed.law_dedup_tol)
        .with_inline_node_limit(parsed.inline_limit)
        .with_fast_bst_max_nodes(parsed.fast_bst_max_nodes)
        .with_single_header(parsed.single_header);
    if let Some(st) = parsed.storage_scalar {
        opts = opts.with_storage_scalar(st);
    }
    if parsed.index_mode == CodegenIndexMode::TondelOhdd {
        opts = opts.with_ohdd_config(
            OhddCodegenConfig::default()
                .with_max_dual_branches(parsed.ohdd_dual)
                .with_enable_dag(parsed.ohdd_dag),
        );
    }
    if let Some(indices) = parsed.u_indices {
        opts = opts.with_output_indices(indices);
    }
    if let Some(mins) = parsed.clip_min {
        opts = opts.with_output_clip_min(mins);
    }
    if let Some(maxs) = parsed.clip_max {
        opts = opts.with_output_clip_max(maxs);
    }
    opts.validate().map_err(|e| e.to_string())?;
    let sol = ExplicitSolution::load_empqpsol(&parsed.sol_path)?;
    let t0 = Instant::now();
    let gen = write_c99_files(&sol, &opts, &parsed.out_dir).map_err(|e| e.to_string())?;
    let wall_s = t0.elapsed().as_secs_f64();

    let h_path = parsed.out_dir.join(format!("{}.h", parsed.prefix));
    let c_path = parsed.out_dir.join(format!("{}.c", parsed.prefix));
    let cc_used = if parsed.verify_cc {
        Some(verify_generated_c99(
            &c_path,
            parsed.scalar,
            parsed.storage_scalar,
        )?)
    } else {
        None
    };
    let id = file_id(&parsed.sol_path);
    let mut line = format_codegen_c_jsonl(&id, &opts, &h_path, &c_path, &gen.wcet, wall_s);
    if let Some(cc) = cc_used {
        if line.ends_with('}') {
            line.pop();
            line.push_str(&format!(
                ",\"verify_cc\":true,\"cc\":{}}}",
                json_escape(&cc)
            ));
        }
    }
    println!("{line}");
    Ok(ExitCode::SUCCESS)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HybridFallbackMode {
    Online,
    ExplicitOnly,
    NearestRegion,
}

impl HybridFallbackMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Online => "online",
            Self::ExplicitOnly => "explicit",
            Self::NearestRegion => "nearest",
        }
    }
}

pub(crate) fn parse_hybrid_fallback_mode(
    val: &str,
    flag: &str,
) -> Result<HybridFallbackMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "online" | "hybrid" | "warm" => Ok(HybridFallbackMode::Online),
        "explicit" | "explicit-only" | "explicit_only" | "none" => {
            Ok(HybridFallbackMode::ExplicitOnly)
        }
        "nearest" | "nearest-region" | "nearest_region" => Ok(HybridFallbackMode::NearestRegion),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected online|explicit|nearest)"
        )),
    }
}

pub(crate) fn parse_eval_precision(val: &str, flag: &str) -> Result<EvalPrecision, String> {
    match val.to_ascii_lowercase().as_str() {
        "fast53" | "fast" => Ok(EvalPrecision::Fast53),
        "adaptive" | "adaptive-eft106" | "adaptive_eft106" => Ok(EvalPrecision::AdaptiveEft106),
        "exact" | "exact-eft106" | "exact_eft106" | "eft106" => Ok(EvalPrecision::ExactEft106),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected fast53|adaptive|exact)"
        )),
    }
}

fn eval_precision_as_str(p: EvalPrecision) -> &'static str {
    match p {
        EvalPrecision::Fast53 => "fast53",
        EvalPrecision::AdaptiveEft106 => "adaptive",
        EvalPrecision::ExactEft106 => "exact",
    }
}

pub(crate) fn parse_top_k_ranking(val: &str, flag: &str) -> Result<TopKRanking, String> {
    match val.to_ascii_lowercase().as_str() {
        "cross-exact" => Ok(TopKRanking::CrossPolytopeExact),
        "cross-0lp" | "cross-zero-lp" => Ok(TopKRanking::CrossPolytopeZeroLp),
        "cheb-exact" | "exact-cheb" => Ok(TopKRanking::ExactChebyshevRadius),
        "stored" | "stored-radius" => Ok(TopKRanking::StoredRadius),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected cross-exact|cross-0lp|cross-zero-lp|cheb-exact|exact-cheb|stored|stored-radius)"
        )),
    }
}

fn ranking_as_str(r: TopKRanking) -> &'static str {
    match r {
        TopKRanking::CrossPolytopeExact => "cross-exact",
        TopKRanking::CrossPolytopeZeroLp => "cross-0lp",
        TopKRanking::ExactChebyshevRadius => "cheb-exact",
        TopKRanking::StoredRadius => "stored",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EvalHybridCliArgs {
    pub raw_path: PathBuf,
    pub sol_path: PathBuf,
    pub top_k: Option<usize>,
    pub ranking: TopKRanking,
    pub queries: usize,
    pub queries_explicit: bool,
    pub queries_file: Option<PathBuf>,
    pub fallback: HybridFallbackMode,
    pub precision: EvalPrecision,
    pub threads: usize,
    pub out_path: Option<PathBuf>,
}

pub(crate) fn parse_eval_hybrid_args(args: &[String]) -> Result<EvalHybridCliArgs, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let mut pos_args: Vec<PathBuf> = Vec::new();
    let mut top_k: Option<usize> = None;
    let mut ranking = TopKRanking::CrossPolytopeExact;
    let mut queries: usize = 2000;
    let mut queries_explicit = false;
    let mut queries_file: Option<PathBuf> = None;
    let mut fallback = HybridFallbackMode::Online;
    let mut precision = EvalPrecision::AdaptiveEft106;
    let mut threads: usize = 1;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--top-k" => {
                top_k = Some(parse_usize(&next_arg(args, &mut i, "--top-k")?, "--top-k")?);
            }
            "--ranking" => {
                ranking = parse_top_k_ranking(&next_arg(args, &mut i, "--ranking")?, "--ranking")?;
            }
            "--queries" | "--n-queries" => {
                let flag = args[i].clone();
                queries = parse_usize(&next_arg(args, &mut i, &flag)?, &flag)?;
                if queries == 0 {
                    return Err(format!("{flag} must be >= 1"));
                }
                queries_explicit = true;
            }
            "--thetas" | "--queries-file" => {
                let flag = args[i].clone();
                queries_file = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            "--fallback" => {
                fallback = parse_hybrid_fallback_mode(
                    &next_arg(args, &mut i, "--fallback")?,
                    "--fallback",
                )?;
            }
            "--precision" => {
                precision =
                    parse_eval_precision(&next_arg(args, &mut i, "--precision")?, "--precision")?;
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?;
            }
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            a if a.starts_with('-') => return Err(format!("unknown flag: {a}")),
            a => pos_args.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if pos_args.len() != 2 {
        return Err(format!("expected <prob.mpqpbin> <sol.empqpsol>\n{USAGE}"));
    }
    Ok(EvalHybridCliArgs {
        raw_path: pos_args.remove(0),
        sol_path: pos_args.remove(0),
        top_k,
        ranking,
        queries,
        queries_explicit,
        queries_file,
        fallback,
        precision,
        threads,
        out_path,
    })
}

pub(crate) fn in_raw_domain(raw: &MpqpRaw, theta: &[f64]) -> bool {
    let p = raw.p;
    for j in 0..p {
        let t = theta[j];
        if !t.is_finite() || t < raw.thmin[j] || t > raw.thmax[j] {
            return false;
        }
    }
    let k_th = raw.k_th;
    for c in 0..k_th {
        let mut dot = 0.0f64;
        for (j, &tj) in theta.iter().enumerate() {
            dot += raw.ath[j * k_th + c] * tj;
        }
        if dot > raw.bth[c] + 1e-12 {
            return false;
        }
    }
    true
}

pub(crate) fn write_jsonl_line(line: &str, out_path: Option<&Path>) -> Result<(), String> {
    println!("{line}");
    if let Some(p) = out_path {
        if let Some(par) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?;
        }
        let mut f = File::create(p).map_err(|e| format!("{}: {e}", p.display()))?;
        writeln!(f, "{line}").map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

pub(crate) fn cmd_eval_hybrid(args: &[String]) -> Result<ExitCode, String> {
    if has_help_flag(args) {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = parse_eval_hybrid_args(args)?;
    let raw = MpqpRaw::load_mpqpbin(&parsed.raw_path)?;
    let sol = ExplicitSolution::load_empqpsol(&parsed.sol_path)?;
    if raw.n != sol.n || raw.m != sol.m || raw.p != sol.p {
        return Err(format!(
            "dimension mismatch between prob ({},{},{}) and sol ({},{},{})",
            raw.n, raw.m, raw.p, sol.n, sol.m, sol.p
        ));
    }
    let top_k = parsed.top_k.unwrap_or_else(|| sol.n_regions.min(256));
    let eff_threads = resolve_cli_threads(parsed.threads);
    let p = raw.p;
    let n = raw.n;

    let queries = match &parsed.queries_file {
        Some(qpath) => {
            let cap = parsed.queries_explicit.then_some(parsed.queries);
            load_queries_file_f64(qpath, p, cap)?
        }
        None => sample_in_domain_queries(&sol, Some(&raw), parsed.queries, 0x5EED_CAFE_1234_5678)?,
    };
    let n_q = queries.len() / p;
    if n_q == 0 {
        return Err("query set is empty".to_string());
    }

    let full_bytes = estimate_explicit_solution_bytes(&sol);
    let ref_eval = sol
        .has_primal_laws()
        .then(|| ExplicitEvaluator::try_new(sol.clone()).ok())
        .flatten();
    let mut ref_ws = OnlineWorkspace::new(n, raw.m);
    let mut z_ref = vec![0.0f64; n];

    let mut paths = try_vec_with_capacity::<HybridPath>(n_q, "eval-hybrid paths")?;
    let mut iters = try_vec_with_capacity::<u32>(n_q, "eval-hybrid iters")?;
    let mut latencies_ns = try_vec_with_capacity::<u64>(n_q, "eval-hybrid latencies")?;
    let mut max_err = 0.0f64;
    let mut max_kkt: Option<f64> = None;

    let (
        build_s,
        top_k_regions,
        hybrid_total_bytes,
        hybrid_explicit_bytes,
        hybrid_bsp_bytes,
        hybrid_nn_bytes,
        batch_wall_ms,
        explicit_misses,
        nearest_hits,
    ) = match parsed.fallback {
        HybridFallbackMode::Online => {
            let t_build = Instant::now();
            let hybrid = HybridEvaluator::from_top_k_solution_with_ranking(
                &sol,
                &raw,
                top_k,
                parsed.ranking,
            )?
            .with_precision(parsed.precision);
            let build_s = t_build.elapsed().as_secs_f64();
            let mem = hybrid.memory_report();

            let mut hyb_ws = hybrid.new_workspace();
            let mut z_hyb = vec![0.0f64; n];

            let _ = hybrid.eval_single_into(&queries[..p], &mut z_hyb, &mut hyb_ws);

            for q in 0..n_q {
                let th = &queries[q * p..(q + 1) * p];
                let t0 = Instant::now();
                let out = hybrid.eval_single_into(th, &mut z_hyb, &mut hyb_ws);
                let dt_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                latencies_ns.push(dt_ns);
                paths.push(out.path);
                iters.push(out.iterations.min(u32::MAX as usize) as u32);
                if matches!(out.path, HybridPath::WarmStart | HybridPath::ColdFallback) {
                    max_kkt = Some(match max_kkt {
                        None => out.kkt_residual,
                        Some(cur) if cur.is_nan() || out.kkt_residual.is_nan() => f64::NAN,
                        Some(cur) => cur.max(out.kkt_residual),
                    });
                }
                if let Some(ref ev) = ref_eval {
                    if matches!(
                        out.path,
                        HybridPath::ExplicitHit | HybridPath::WarmStart | HybridPath::ColdFallback
                    ) {
                        let ref_out = ev.evaluate_into(th, &mut z_ref, &mut ref_ws);
                        if ref_out.status == EvalStatus::HitExplicit {
                            for i in 0..n {
                                let e = (z_hyb[i] - z_ref[i]).abs();
                                if e > max_err {
                                    max_err = e;
                                }
                            }
                        }
                    }
                }
            }

            let wall_ms = if eff_threads > 1 {
                let z_len = checked_f64_len(n_q, n, "n_q * n")?;
                let mut z_mt = try_vec_filled(z_len, 0.0f64, "eval-hybrid multithreaded z")?;
                let mut p_mt = try_vec_filled(
                    n_q,
                    HybridPath::OutOfDomain,
                    "eval-hybrid multithreaded paths",
                )?;
                let mut s_mt = try_vec_filled(
                    n_q,
                    EvalStatus::OutOfDomain,
                    "eval-hybrid multithreaded status",
                )?;
                let t_mt = Instant::now();
                hybrid.eval_batch_parallel_into(
                    &queries,
                    &mut z_mt,
                    &mut p_mt,
                    &mut s_mt,
                    None,
                    None,
                    eff_threads,
                );
                t_mt.elapsed().as_secs_f64() * 1.0e3
            } else {
                let total_ns: u128 = latencies_ns.iter().map(|&v| v as u128).sum();
                (total_ns as f64) * 1.0e-6
            };

            (
                build_s,
                mem.top_k_regions,
                mem.total_table_bytes,
                mem.explicit_solution_bytes,
                mem.bsp_index_bytes,
                mem.nn_hint_bytes,
                wall_ms,
                0usize,
                0usize,
            )
        }
        HybridFallbackMode::ExplicitOnly | HybridFallbackMode::NearestRegion => {
            let t_build = Instant::now();
            let (top_sol, _) = truncate_top_k_solution_with_ranking(&sol, top_k, parsed.ranking)?;
            let top_k_regions = top_sol.n_regions;
            let explicit_bytes = estimate_explicit_solution_bytes(&top_sol);
            let (fb_pol, snap_tol) = if parsed.fallback == HybridFallbackMode::NearestRegion {
                (FallbackPolicy::NearestRegion, f64::INFINITY)
            } else {
                (FallbackPolicy::ExplicitOnly, 0.0)
            };
            // Pass `online = None` so ExplicitOnly / NearestRegion NEVER invoke the cold online QP solver!
            let ev = ExplicitEvaluator::try_with_config(
                top_sol,
                fb_pol,
                None,
                1e-7,
                snap_tol,
                IndexBuildConfig::default(),
            )?
            .with_precision(parsed.precision);
            let build_s = t_build.elapsed().as_secs_f64();
            let idx_mem = ev.memory_report();

            let mut ws = OnlineWorkspace::new(n, raw.m);
            let mut z_cur = vec![0.0f64; n];
            let _ = ev.evaluate_into(&queries[..p], &mut z_cur, &mut ws);

            let mut misses = 0usize;
            let mut nearest_hits = 0usize;
            for q in 0..n_q {
                let th = &queries[q * p..(q + 1) * p];
                let t0 = Instant::now();
                // Enforce the full parameter domain (`[thmin, thmax]` and `G_th * theta <= h_th`)
                // before explicit / nearest-region lookup (since `online = None` omits `G_th`).
                if !in_raw_domain(&raw, th) {
                    let dt_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    latencies_ns.push(dt_ns);
                    iters.push(0);
                    paths.push(HybridPath::OutOfDomain);
                    continue;
                }
                let out = ev.evaluate_into(th, &mut z_cur, &mut ws);
                let dt_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                latencies_ns.push(dt_ns);
                iters.push(0);
                let path = match out.status {
                    EvalStatus::HitExplicit => HybridPath::ExplicitHit,
                    EvalStatus::HitNearestRegion => {
                        nearest_hits += 1;
                        HybridPath::OutOfDomain
                    }
                    EvalStatus::HitOnlineFallback => HybridPath::ColdFallback,
                    EvalStatus::OutOfDomain => {
                        misses += 1;
                        HybridPath::OutOfDomain
                    }
                    EvalStatus::Infeasible => HybridPath::Infeasible,
                    EvalStatus::NumericalError => HybridPath::NumericalError,
                };
                paths.push(path);
                if let Some(ref ref_ev) = ref_eval {
                    if matches!(
                        out.status,
                        EvalStatus::HitExplicit | EvalStatus::HitNearestRegion
                    ) {
                        let ref_out = ref_ev.evaluate_into(th, &mut z_ref, &mut ref_ws);
                        if ref_out.status == EvalStatus::HitExplicit {
                            for i in 0..n {
                                let e = (z_cur[i] - z_ref[i]).abs();
                                if e > max_err {
                                    max_err = e;
                                }
                            }
                        }
                    }
                }
            }

            let wall_ms = if eff_threads > 1 {
                let z_len = checked_f64_len(n_q, n, "n_q * n")?;
                let mut z_mt = try_vec_filled(z_len, 0.0f64, "eval-hybrid multithreaded z")?;
                let mut s_mt = try_vec_filled(
                    n_q,
                    EvalStatus::OutOfDomain,
                    "eval-hybrid multithreaded status",
                )?;
                let t_mt = Instant::now();
                ev.evaluate_batch_parallel_into(&queries, &mut z_mt, &mut s_mt, None, eff_threads);
                t_mt.elapsed().as_secs_f64() * 1.0e3
            } else {
                let total_ns: u128 = latencies_ns.iter().map(|&v| v as u128).sum();
                (total_ns as f64) * 1.0e-6
            };

            (
                build_s,
                top_k_regions,
                explicit_bytes.saturating_add(idx_mem.total_bytes),
                explicit_bytes,
                idx_mem.total_bytes,
                0usize,
                wall_ms,
                misses,
                nearest_hits,
            )
        }
    };

    let ram_saving_pct = if full_bytes > 0 {
        (1.0 - (hybrid_total_bytes as f64) / (full_bytes as f64)) * 100.0
    } else {
        0.0
    };
    let explicit_ram_saving_pct = if full_bytes > 0 {
        (1.0 - (hybrid_explicit_bytes as f64) / (full_bytes as f64)) * 100.0
    } else {
        0.0
    };

    let stats = HybridStats::from_paths(&paths, &iters);
    let total_ns: u128 = latencies_ns.iter().map(|&v| v as u128).sum();
    let mean_us = (total_ns as f64) / (n_q as f64) / 1000.0;
    latencies_ns.sort_unstable();
    let last_idx = latencies_ns.len() - 1;
    let p50_us = (latencies_ns[(last_idx * 50) / 100] as f64) / 1000.0;
    let p99_idx = (last_idx * 99) / 100;
    let p99_us = (latencies_ns[p99_idx] as f64) / 1000.0;
    let max_us = (*latencies_ns.last().unwrap_or(&0) as f64) / 1000.0;
    let qps_per_sec = if batch_wall_ms > 0.0 {
        (n_q as f64) / (batch_wall_ms * 1.0e-3)
    } else {
        0.0
    };

    let denom = stats.total.max(1) as f64;
    let hit_rate = (stats.explicit_hits as f64) / denom;
    let warm_rate = (stats.warm_starts as f64) / denom;
    let cold_rate = (stats.cold_fallbacks as f64) / denom;
    let reported_infeasible = stats.infeasible;
    let reported_out_of_domain = stats
        .out_of_domain
        .saturating_sub(explicit_misses.saturating_add(nearest_hits));

    let id = file_id(&parsed.raw_path);
    let line = format!(
        "{{\"id\":{},\"n_regions_full\":{},\"top_k\":{},\"ranking\":{},\"fallback\":{},\"precision\":{},\"threads\":{},\"queries\":{},\"build_s\":{},\"full_bytes\":{},\"hybrid_total_bytes\":{},\"hybrid_explicit_bytes\":{},\"hybrid_bsp_bytes\":{},\"hybrid_nn_bytes\":{},\"ram_saving_pct\":{},\"explicit_ram_saving_pct\":{},\"hit_rate\":{},\"warm_rate\":{},\"cold_rate\":{},\"explicit_hits\":{},\"nearest_hits\":{},\"warm_starts\":{},\"cold_fallbacks\":{},\"misses\":{},\"infeasible\":{},\"out_of_domain\":{},\"numerical_errors\":{},\"mean_us\":{},\"p50_us\":{},\"p99_us\":{},\"max_us\":{},\"wall_ms\":{},\"qps_per_sec\":{},\"max_err\":{},\"max_kkt\":{}}}",
        json_escape(&id),
        sol.n_regions,
        top_k_regions,
        json_escape(ranking_as_str(parsed.ranking)),
        json_escape(parsed.fallback.as_str()),
        json_escape(eval_precision_as_str(parsed.precision)),
        eff_threads,
        n_q,
        fmt_f64(build_s),
        full_bytes,
        hybrid_total_bytes,
        hybrid_explicit_bytes,
        hybrid_bsp_bytes,
        hybrid_nn_bytes,
        fmt_f64(ram_saving_pct),
        fmt_f64(explicit_ram_saving_pct),
        fmt_f64(hit_rate),
        fmt_f64(warm_rate),
        fmt_f64(cold_rate),
        stats.explicit_hits,
        nearest_hits,
        stats.warm_starts,
        stats.cold_fallbacks,
        explicit_misses,
        reported_infeasible,
        reported_out_of_domain,
        stats.numerical_errors,
        fmt_f64(mean_us),
        fmt_f64(p50_us),
        fmt_f64(p99_us),
        fmt_f64(max_us),
        fmt_f64(batch_wall_ms),
        fmt_f64(qps_per_sec),
        fmt_f64(max_err),
        fmt_f64(max_kkt.unwrap_or(f64::NAN)),
    );
    write_jsonl_line(&line, parsed.out_path.as_deref())?;
    Ok(if stats.numerical_errors == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CudaBenchMode {
    Legacy,
    ParetoSlim,
}

pub(crate) fn parse_cuda_bench_mode(val: &str, flag: &str) -> Result<CudaBenchMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "legacy" => Ok(CudaBenchMode::Legacy),
        "pareto-slim" | "pareto_slim" | "pareto" => Ok(CudaBenchMode::ParetoSlim),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected legacy|pareto-slim)"
        )),
    }
}

pub(crate) fn parse_cuda_precision(val: &str, flag: &str) -> Result<CudaPrecision, String> {
    match val.to_ascii_lowercase().as_str() {
        "f32" | "float" => Ok(CudaPrecision::F32),
        "mixed" | "mixed-f32-f64" | "mixed_f32_f64" | "mixedf32f64" => {
            Ok(CudaPrecision::MixedF32F64)
        }
        "f64" | "double" => Ok(CudaPrecision::F64),
        _ => Err(format!(
            "invalid value for {flag}: {val} (expected f32|mixed|f64)"
        )),
    }
}

fn cuda_precision_as_str(p: CudaPrecision) -> &'static str {
    match p {
        CudaPrecision::F32 => "f32",
        CudaPrecision::MixedF32F64 => "mixed",
        CudaPrecision::F64 => "f64",
    }
}

fn cuda_kernel_path_as_str(kp: CudaKernelPath) -> &'static str {
    match kp {
        CudaKernelPath::SharedMemoryResident => "SharedMemoryResident",
        CudaKernelPath::GlobalL2FlatBvh => "GlobalL2FlatBvh",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CudaBenchCliArgs {
    pub sol_path: PathBuf,
    pub prob_path: Option<PathBuf>,
    pub mode: CudaBenchMode,
    pub precision: CudaPrecision,
    pub batch: usize,
    pub streams: usize,
    pub io_f32: bool,
    pub jacobian: bool,
    pub verify_kkt: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CudaBenchCliArgsFull {
    base: CudaBenchCliArgs,
    batch_explicit: bool,
    precision_explicit: bool,
    queries_file: Option<PathBuf>,
    tile: usize,
    iters: usize,
    threads: usize,
    device: i32,
    verify_cpu: usize,
    out_path: Option<PathBuf>,
    warm_start: bool,
    hot_k: Option<usize>,
    l3_k: Option<usize>,
    kdop_k: Option<usize>,
    bvh_u8: bool,
    tuned: bool,
    show_help: bool,
}

/// Upper bound on `cuda-bench --iters`, rejecting absurd iteration counts deterministically
/// even on platforms with virtual-memory overcommit (e.g., macOS ARM64) before probing allocation.
pub(crate) const MAX_CUDA_BENCH_ITERS: usize = 10_000_000;

fn parse_cuda_bench_args_full(args: &[String]) -> Result<CudaBenchCliArgsFull, String> {
    let norm = normalize_cli_args(args);
    let args = norm.as_slice();
    let mut sol_path: Option<PathBuf> = None;
    let mut prob_path: Option<PathBuf> = None;
    let mut mode = CudaBenchMode::Legacy;
    let mut precision = CudaPrecision::MixedF32F64;
    let mut precision_explicit = false;
    let mut batch: usize = 65_536;
    let mut batch_explicit = false;
    let mut streams: usize = 4;
    let mut io_f32 = false;
    let mut jacobian = false;
    let mut verify_kkt = false;
    let mut queries_file: Option<PathBuf> = None;
    let mut tile: usize = 1;
    let mut iters: usize = 5;
    let mut threads: usize = 0;
    let mut device: i32 = 0;
    let mut verify_cpu: usize = 0;
    let mut out_path: Option<PathBuf> = None;
    let mut warm_start = false;
    let mut hot_k: Option<usize> = None;
    let mut l3_k: Option<usize> = None;
    let mut kdop_k: Option<usize> = None;
    let mut bvh_u8 = false;
    let mut tuned = false;
    let mut show_help = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                show_help = true;
            }
            "--prob" => {
                prob_path = Some(PathBuf::from(next_arg(args, &mut i, "--prob")?));
            }
            "--mode" => {
                mode = parse_cuda_bench_mode(&next_arg(args, &mut i, "--mode")?, "--mode")?;
            }
            "--precision" => {
                precision =
                    parse_cuda_precision(&next_arg(args, &mut i, "--precision")?, "--precision")?;
                precision_explicit = true;
            }
            "--batch" | "--n-queries" | "--queries" => {
                let flag = args[i].clone();
                batch = parse_usize(&next_arg(args, &mut i, &flag)?, &flag)?;
                if batch == 0 {
                    return Err(format!("{flag} must be >= 1"));
                }
                batch_explicit = true;
            }
            "--queries-file" | "--thetas" => {
                let flag = args[i].clone();
                queries_file = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            "--tile" => {
                tile = parse_usize(&next_arg(args, &mut i, "--tile")?, "--tile")?;
                if tile == 0 {
                    return Err("--tile must be >= 1".to_string());
                }
            }
            "--iters" => {
                iters = parse_usize(&next_arg(args, &mut i, "--iters")?, "--iters")?;
                if iters == 0 || iters > MAX_CUDA_BENCH_ITERS {
                    return Err(format!(
                        "--iters must be in 1..={MAX_CUDA_BENCH_ITERS}, got {iters}"
                    ));
                }
            }
            "--threads" => {
                threads = parse_usize(&next_arg(args, &mut i, "--threads")?, "--threads")?;
            }
            "--device" => {
                let raw = next_arg(args, &mut i, "--device")?;
                let dev: i32 = raw
                    .parse()
                    .map_err(|_| format!("invalid integer for --device: {raw}"))?;
                if dev < 0 {
                    return Err(format!("--device must be >= 0, got {dev}"));
                }
                device = dev;
            }
            "--verify-cpu" => {
                verify_cpu = parse_usize(&next_arg(args, &mut i, "--verify-cpu")?, "--verify-cpu")?;
            }
            "--out" | "--output" => {
                let flag = args[i].clone();
                out_path = Some(PathBuf::from(next_arg(args, &mut i, &flag)?));
            }
            "--streams" => {
                streams = parse_usize(&next_arg(args, &mut i, "--streams")?, "--streams")?;
                if streams != 1 && streams != 4 {
                    return Err(format!(
                        "invalid value for --streams: {streams} (expected 1|4)"
                    ));
                }
            }
            "--hot-k" => {
                hot_k = Some(parse_usize(&next_arg(args, &mut i, "--hot-k")?, "--hot-k")?);
            }
            "--l3-k" => {
                l3_k = Some(parse_usize(&next_arg(args, &mut i, "--l3-k")?, "--l3-k")?);
            }
            "--kdop-k" => {
                let k = parse_usize(&next_arg(args, &mut i, "--kdop-k")?, "--kdop-k")?;
                if k == 0 {
                    return Err("--kdop-k must be >= 1".to_string());
                }
                kdop_k = Some(k);
            }
            "--bvh-u8" => bvh_u8 = true,
            "--tuned" | "--pareto-tuned" => tuned = true,
            "--io-f32" => io_f32 = true,
            "--warm-start" => warm_start = true,
            "--jacobian" => jacobian = true,
            "--verify-kkt" => verify_kkt = true,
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
    if show_help {
        return Ok(CudaBenchCliArgsFull {
            base: CudaBenchCliArgs {
                sol_path: sol_path.unwrap_or_default(),
                prob_path,
                mode,
                precision,
                batch,
                streams,
                io_f32,
                jacobian,
                verify_kkt,
            },
            batch_explicit,
            precision_explicit,
            queries_file,
            tile,
            iters,
            threads,
            device,
            verify_cpu,
            out_path,
            warm_start,
            hot_k,
            l3_k,
            kdop_k,
            bvh_u8,
            tuned,
            show_help: true,
        });
    }
    let sol_path = sol_path.ok_or_else(|| format!("missing <sol.empsol>\n{USAGE}"))?;
    if verify_kkt && prob_path.is_none() {
        return Err("--verify-kkt requires --prob <prob.mpqpbin>".to_string());
    }
    if io_f32 && mode != CudaBenchMode::ParetoSlim {
        return Err("--io-f32 is only supported with --mode pareto-slim".to_string());
    }
    if io_f32 && streams != 4 {
        return Err("--io-f32 requires --streams 4".to_string());
    }
    if warm_start && mode != CudaBenchMode::ParetoSlim {
        return Err("--warm-start is only supported with --mode pareto-slim".to_string());
    }
    if (hot_k.is_some() || l3_k.is_some() || kdop_k.is_some() || bvh_u8 || tuned)
        && mode != CudaBenchMode::ParetoSlim
    {
        return Err(
            "--hot-k/--l3-k/--kdop-k/--bvh-u8/--tuned are only supported with --mode pareto-slim"
                .to_string(),
        );
    }
    Ok(CudaBenchCliArgsFull {
        base: CudaBenchCliArgs {
            sol_path,
            prob_path,
            mode,
            precision,
            batch,
            streams,
            io_f32,
            jacobian,
            verify_kkt,
        },
        batch_explicit,
        precision_explicit,
        queries_file,
        tile,
        iters,
        threads,
        device,
        verify_cpu,
        out_path,
        warm_start,
        hot_k,
        l3_k,
        kdop_k,
        bvh_u8,
        tuned,
        show_help: false,
    })
}

#[cfg(test)]
pub(crate) fn parse_cuda_bench_args(args: &[String]) -> Result<CudaBenchCliArgs, String> {
    parse_cuda_bench_args_full(args).map(|f| f.base)
}

fn write_cuda_bench_line(line: &str, out_path: Option<&Path>) -> Result<(), String> {
    println!("{line}");
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
            }
        }
        let mut f = File::create(p).map_err(|e| format!("{}: {e}", p.display()))?;
        writeln!(f, "{line}").map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

fn load_or_sample_cuda_queries(
    sol: &ExplicitSolution,
    raw_opt: Option<&MpqpRaw>,
    parsed: &CudaBenchCliArgsFull,
    use_domain_sampler: bool,
) -> Result<(Vec<f64>, usize), String> {
    if let Some(ref qpath) = parsed.queries_file {
        let cap = if parsed.batch_explicit && parsed.tile == 1 {
            Some(parsed.base.batch)
        } else {
            None
        };
        let base = load_queries_file_f64(qpath, sol.p, cap)?;
        let base_nq = base.len() / sol.p;
        if base_nq == 0 {
            return Err(format!(
                "queries file {} contains 0 queries",
                qpath.display()
            ));
        }
        let target_nq = if parsed.tile > 1 {
            base_nq
                .checked_mul(parsed.tile)
                .ok_or_else(|| "queries tile * file_queries overflow".to_string())?
        } else if parsed.batch_explicit && parsed.base.batch > base_nq {
            parsed.base.batch
        } else {
            base_nq
        };
        if target_nq == base_nq {
            Ok((base, base_nq))
        } else {
            let total_elems = checked_f64_len(target_nq, sol.p, "tiled queries * p")?;
            let mut out = try_vec_with_capacity::<f64>(total_elems, "tiled cuda queries")?;
            let full_reps = target_nq / base_nq;
            let rem = target_nq % base_nq;
            for _ in 0..full_reps {
                out.extend_from_slice(&base);
            }
            if rem > 0 {
                out.extend_from_slice(&base[..rem * sol.p]);
            }
            Ok((out, target_nq))
        }
    } else if use_domain_sampler || raw_opt.is_some() {
        let target_nq = parsed
            .base
            .batch
            .checked_mul(parsed.tile)
            .ok_or_else(|| "batch * tile overflow".to_string())?;
        let q = sample_in_domain_queries(sol, raw_opt, target_nq, 0xC0DA_BEEF_9876_5432)?;
        Ok((q, target_nq))
    } else {
        let target_nq = parsed
            .base
            .batch
            .checked_mul(parsed.tile)
            .ok_or_else(|| "batch * tile overflow".to_string())?;
        let q = sample_cuda_queries(sol, target_nq, 0xC0DA_BEEF_9876_5432)?;
        Ok((q, target_nq))
    }
}

fn sample_cuda_queries(
    sol: &ExplicitSolution,
    batch: usize,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let p = sol.p;
    let nr = sol.n_regions;
    let total_elems = checked_f64_len(batch, p, "batch * p")?;
    let mut rng = SplitMix64::new(seed);
    let mut out = try_vec_with_capacity::<f64>(total_elems, "cuda queries")?;
    for q in 0..batch {
        if nr > 0 && (q & 1) == 0 {
            let r = (rng.next_u64() as usize) % nr;
            let ctr = sol.region_cheb_center(r);
            let rad = sol.cheb_radii_norm[r].clamp(0.0, 0.25);
            for j in 0..p {
                let s = sol.theta_scale.get(j).copied().unwrap_or(1.0);
                out.push(ctr[j] + s * rad * 0.25 * rng.next_sym());
            }
        } else {
            for j in 0..p {
                let c = sol.theta_center.get(j).copied().unwrap_or(0.0);
                let s = sol.theta_scale.get(j).copied().unwrap_or(1.0);
                out.push(c + s * rng.next_sym());
            }
        }
    }
    Ok(out)
}

pub(crate) fn compute_slice_max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let mut max_d = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let d = (va - vb).abs();
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn compute_warm_max_diff(
    cold_z: &[f64],
    cold_regs: &[u32],
    warm_z: &[f64],
    warm_regs: &[u32],
    n: usize,
) -> f64 {
    if cold_regs.len() != warm_regs.len()
        || cold_z.len() != warm_z.len()
        || cold_z.len() != cold_regs.len().saturating_mul(n)
    {
        return f64::INFINITY;
    }
    let mut wdiff = 0.0f64;
    for q in 0..cold_regs.len() {
        if (cold_regs[q] == REGION_NONE) != (warm_regs[q] == REGION_NONE) {
            return f64::INFINITY;
        }
        let base = q * n;
        for i in 0..n {
            let d = (warm_z[base + i] - cold_z[base + i]).abs();
            if !d.is_finite() {
                return f64::INFINITY;
            }
            if d > wdiff {
                wdiff = d;
            }
        }
    }
    wdiff
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn evaluate_cuda_pareto_gate(
    kkt_rep: Option<BatchKktReport>,
    warm_kkt_rep: Option<BatchKktReport>,
    warm_max_diff: Option<f64>,
    warm_diff_tol: f64,
    cpu_mismatches: usize,
) -> (&'static str, bool) {
    let kkt_failed = kkt_rep.is_some_and(|r| r.kkt_errors > 0);
    let warm_kkt_failed = warm_kkt_rep.is_some_and(|r| r.kkt_errors > 0);
    let warm_diff_failed = warm_max_diff.is_some_and(|d| !d.is_finite() || d > warm_diff_tol);
    let cpu_failed = cpu_mismatches > 0;
    if kkt_failed || warm_kkt_failed {
        ("KktFail", true)
    } else if warm_diff_failed {
        ("WarmDiffFail", true)
    } else if cpu_failed {
        ("CpuMismatch", true)
    } else {
        ("Ok", false)
    }
}

#[cfg(feature = "cuda")]
fn run_cuda_pareto_bench_gpu(
    id: &str,
    sol: &ExplicitSolution,
    raw_opt: Option<&MpqpRaw>,
    index: &ExactSearchIndex,
    table: &CudaParetoTable,
    parsed: &CudaBenchCliArgsFull,
    build_s: f64,
    eff_threads: usize,
) -> Result<ExitCode, String> {
    let bench_iters = parsed.iters.max(1);
    let dev_name = device_info(parsed.device)
        .map(|d| d.name)
        .unwrap_or_else(|_| "unknown".to_string());
    let (queries_f64, batch) = load_or_sample_cuda_queries(sol, raw_opt, parsed, true)?;
    let n = sol.n;
    let p = sol.p;
    let batch_n = checked_f64_len(batch, n, "batch * n")?;
    let batch_np = if parsed.base.jacobian {
        checked_f64_len(batch_n, p, "batch * n * p")?
    } else {
        0usize
    };
    let mem_rep = table.memory_report();
    let use_f32_io = parsed.base.io_f32
        || (parsed.precision_explicit && parsed.base.precision == CudaPrecision::F32);
    let prec_label = if use_f32_io { "f32-io-f64-cert" } else { "f64" };

    // 1) GPU-resident zero-PCIe device evaluation (median timing over `bench_iters`).
    let mut cold_timings = try_vec_with_capacity::<empqp_cuda::CudaParetoTiming>(
        bench_iters,
        "cuda-bench pareto cold timings",
    )?;
    let (dev_z_f64, dev_regs, warm_stats) = if use_f32_io {
        let queries_f32: Vec<f32> = queries_f64.iter().map(|&v| v as f32).collect();
        let d_theta = DeviceBuffer::<f32>::from_slice(&queries_f32).map_err(|e| e.to_string())?;
        let mut d_z = DeviceBuffer::<f32>::alloc(batch_n).map_err(|e| e.to_string())?;
        let mut d_reg = DeviceBuffer::<u32>::alloc(batch).map_err(|e| e.to_string())?;
        let mut d_jac = if parsed.base.jacobian {
            Some(DeviceBuffer::<f32>::alloc(batch_np).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let _ = table
            .eval_batch_device_warm_f32(
                &d_theta,
                batch,
                None,
                &mut d_z,
                Some(&mut d_reg),
                d_jac.as_mut(),
                false,
            )
            .map_err(|e| e.to_string())?;
        for _ in 0..bench_iters {
            let t = table
                .eval_batch_device_warm_f32(
                    &d_theta,
                    batch,
                    None,
                    &mut d_z,
                    None,
                    d_jac.as_mut(),
                    true,
                )
                .map_err(|e| e.to_string())?;
            cold_timings.push(t);
        }
        let cold_z32 = d_z.to_vec().map_err(|e| e.to_string())?;
        let cold_regs = d_reg.to_vec().map_err(|e| e.to_string())?;
        let z_as_f64: Vec<f64> = cold_z32.into_iter().map(|v| v as f64).collect();
        let warm_s = if parsed.warm_start {
            let mut prev = try_vec_filled(batch, REGION_NONE, "cuda-bench warm prev regions")?;
            if batch > 1 {
                prev[1..].copy_from_slice(&cold_regs[..batch - 1]);
            }
            let d_prev = DeviceBuffer::<u32>::from_slice(&prev).map_err(|e| e.to_string())?;
            let _ = table
                .eval_batch_device_warm_f32(
                    &d_theta,
                    batch,
                    Some(&d_prev),
                    &mut d_z,
                    Some(&mut d_reg),
                    d_jac.as_mut(),
                    false,
                )
                .map_err(|e| e.to_string())?;
            let mut w_timings = try_vec_with_capacity::<empqp_cuda::CudaParetoTiming>(
                bench_iters,
                "cuda-bench pareto warm timings",
            )?;
            for _ in 0..bench_iters {
                let wt = table
                    .eval_batch_device_warm_f32(
                        &d_theta,
                        batch,
                        Some(&d_prev),
                        &mut d_z,
                        None,
                        d_jac.as_mut(),
                        true,
                    )
                    .map_err(|e| e.to_string())?;
                w_timings.push(wt);
            }
            w_timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let w_med = w_timings[w_timings.len() / 2];
            let wz32 = d_z.to_vec().map_err(|e| e.to_string())?;
            let wregs = d_reg.to_vec().map_err(|e| e.to_string())?;
            let wz_f64: Vec<f64> = wz32.into_iter().map(|v| v as f64).collect();
            let wdiff = compute_warm_max_diff(&z_as_f64, &cold_regs, &wz_f64, &wregs, n);
            Some((w_med, wdiff, wz_f64, wregs))
        } else {
            None
        };
        (z_as_f64, cold_regs, warm_s)
    } else {
        let d_theta = DeviceBuffer::<f64>::from_slice(&queries_f64).map_err(|e| e.to_string())?;
        let mut d_z = DeviceBuffer::<f64>::alloc(batch_n).map_err(|e| e.to_string())?;
        let mut d_reg = DeviceBuffer::<u32>::alloc(batch).map_err(|e| e.to_string())?;
        let mut d_jac = if parsed.base.jacobian {
            Some(DeviceBuffer::<f64>::alloc(batch_np).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let _ = table
            .eval_batch_device_warm_f64(
                &d_theta,
                batch,
                None,
                &mut d_z,
                Some(&mut d_reg),
                d_jac.as_mut(),
                false,
            )
            .map_err(|e| e.to_string())?;
        for _ in 0..bench_iters {
            let t = table
                .eval_batch_device_warm_f64(
                    &d_theta,
                    batch,
                    None,
                    &mut d_z,
                    None,
                    d_jac.as_mut(),
                    true,
                )
                .map_err(|e| e.to_string())?;
            cold_timings.push(t);
        }
        let cold_z = d_z.to_vec().map_err(|e| e.to_string())?;
        let cold_regs = d_reg.to_vec().map_err(|e| e.to_string())?;
        let warm_s = if parsed.warm_start {
            let mut prev = try_vec_filled(batch, REGION_NONE, "cuda-bench warm prev regions")?;
            if batch > 1 {
                prev[1..].copy_from_slice(&cold_regs[..batch - 1]);
            }
            let d_prev = DeviceBuffer::<u32>::from_slice(&prev).map_err(|e| e.to_string())?;
            let _ = table
                .eval_batch_device_warm_f64(
                    &d_theta,
                    batch,
                    Some(&d_prev),
                    &mut d_z,
                    Some(&mut d_reg),
                    d_jac.as_mut(),
                    false,
                )
                .map_err(|e| e.to_string())?;
            let mut w_timings = try_vec_with_capacity::<empqp_cuda::CudaParetoTiming>(
                bench_iters,
                "cuda-bench pareto warm timings",
            )?;
            for _ in 0..bench_iters {
                let wt = table
                    .eval_batch_device_warm_f64(
                        &d_theta,
                        batch,
                        Some(&d_prev),
                        &mut d_z,
                        None,
                        d_jac.as_mut(),
                        true,
                    )
                    .map_err(|e| e.to_string())?;
                w_timings.push(wt);
            }
            w_timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let w_med = w_timings[w_timings.len() / 2];
            let wz = d_z.to_vec().map_err(|e| e.to_string())?;
            let wregs = d_reg.to_vec().map_err(|e| e.to_string())?;
            let wdiff = compute_warm_max_diff(&cold_z, &cold_regs, &wz, &wregs, n);
            Some((w_med, wdiff, wz, wregs))
        } else {
            None
        };
        (cold_z, cold_regs, warm_s)
    };

    cold_timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
    let med_t = cold_timings[cold_timings.len() / 2];
    let gpu_ms = med_t.total_ms;
    let gpu_mqps = if gpu_ms > 0.0 {
        (batch as f64) / (gpu_ms * 1.0e3)
    } else {
        0.0
    };
    let retries = med_t.n_p2_retry;

    // 2) Optional 4-stream pinned async host-to-device-to-host evaluation (`--streams 4`, median).
    let (pcie_timing, verify_thetas, verify_z, verify_regs, kkt_tol) = if parsed.base.streams == 4 {
        if use_f32_io {
            let queries_f32: Vec<f32> = queries_f64.iter().map(|&v| v as f32).collect();
            let p_th =
                PinnedHostBuffer::<f32>::from_slice(&queries_f32).map_err(|e| e.to_string())?;
            let mut p_z =
                PinnedHostBuffer::<f32>::alloc_zeroed(batch_n).map_err(|e| e.to_string())?;
            let mut p_reg =
                PinnedHostBuffer::<u32>::alloc_zeroed(batch).map_err(|e| e.to_string())?;
            let mut p_st =
                PinnedHostBuffer::<u8>::alloc_zeroed(batch).map_err(|e| e.to_string())?;
            let mut p_jac = if parsed.base.jacobian {
                Some(PinnedHostBuffer::<f32>::alloc_zeroed(batch_np).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let _ = table
                .eval_batch_pinned_warm_f32_io_into(
                    &p_th,
                    None,
                    &mut p_z,
                    Some(&mut p_reg),
                    Some(&mut p_st),
                    p_jac.as_mut(),
                )
                .map_err(|e| e.to_string())?;
            let mut p_timings = try_vec_with_capacity::<empqp_cuda::CudaTiming>(
                bench_iters,
                "cuda-bench pareto pinned f32 timings",
            )?;
            for _ in 0..bench_iters {
                let t = table
                    .eval_batch_pinned_warm_f32_io_into(
                        &p_th,
                        None,
                        &mut p_z,
                        Some(&mut p_reg),
                        Some(&mut p_st),
                        p_jac.as_mut(),
                    )
                    .map_err(|e| e.to_string())?;
                p_timings.push(t);
            }
            p_timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let timing = p_timings[p_timings.len() / 2];
            let th_v: Vec<f64> = queries_f32.iter().map(|&v| v as f64).collect();
            let z_v: Vec<f64> = p_z.as_slice().iter().map(|&v| v as f64).collect();
            let reg_v = p_reg.as_slice().to_vec();
            (Some(timing), th_v, z_v, reg_v, 1.0e-5)
        } else {
            let p_th =
                PinnedHostBuffer::<f64>::from_slice(&queries_f64).map_err(|e| e.to_string())?;
            let mut p_z =
                PinnedHostBuffer::<f64>::alloc_zeroed(batch_n).map_err(|e| e.to_string())?;
            let mut p_reg =
                PinnedHostBuffer::<u32>::alloc_zeroed(batch).map_err(|e| e.to_string())?;
            let mut p_st =
                PinnedHostBuffer::<u8>::alloc_zeroed(batch).map_err(|e| e.to_string())?;
            let mut p_jac = if parsed.base.jacobian {
                Some(PinnedHostBuffer::<f64>::alloc_zeroed(batch_np).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let _ = table
                .eval_batch_pinned_warm_f64_into(
                    &p_th,
                    None,
                    &mut p_z,
                    Some(&mut p_reg),
                    Some(&mut p_st),
                    p_jac.as_mut(),
                )
                .map_err(|e| e.to_string())?;
            let mut p_timings = try_vec_with_capacity::<empqp_cuda::CudaTiming>(
                bench_iters,
                "cuda-bench pareto pinned f64 timings",
            )?;
            for _ in 0..bench_iters {
                let t = table
                    .eval_batch_pinned_warm_f64_into(
                        &p_th,
                        None,
                        &mut p_z,
                        Some(&mut p_reg),
                        Some(&mut p_st),
                        p_jac.as_mut(),
                    )
                    .map_err(|e| e.to_string())?;
                p_timings.push(t);
            }
            p_timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
            let timing = p_timings[p_timings.len() / 2];
            let z_v = p_z.as_slice().to_vec();
            let reg_v = p_reg.as_slice().to_vec();
            (Some(timing), queries_f64, z_v, reg_v, INDEX_KKT_CERT_TOL)
        }
    } else if use_f32_io {
        let th_v: Vec<f64> = queries_f64.iter().map(|&v| (v as f32) as f64).collect();
        (None, th_v, dev_z_f64, dev_regs, 1.0e-5)
    } else {
        (None, queries_f64, dev_z_f64, dev_regs, INDEX_KKT_CERT_TOL)
    };

    let hits = verify_regs.iter().filter(|&&r| r != REGION_NONE).count();
    let hit_rate = (hits as f64) / (batch.max(1) as f64);

    let kkt_rep = if parsed.base.verify_kkt {
        let raw =
            raw_opt.ok_or_else(|| "--verify-kkt requires --prob <prob.mpqpbin>".to_string())?;
        Some(verify_batch_kkt_orig(
            raw,
            sol,
            index.qp_core(),
            &verify_thetas,
            &verify_z,
            &verify_regs,
            kkt_tol,
        ))
    } else {
        None
    };

    let warm_diff_tol = if use_f32_io { 1.0e-4 } else { 1.0e-8 };
    let warm_kkt_rep = if parsed.base.verify_kkt {
        if let Some((_, _, ref wz_f64, ref wregs)) = warm_stats {
            let raw =
                raw_opt.ok_or_else(|| "--verify-kkt requires --prob <prob.mpqpbin>".to_string())?;
            Some(verify_batch_kkt_orig(
                raw,
                sol,
                index.qp_core(),
                &verify_thetas,
                wz_f64,
                wregs,
                kkt_tol,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let cpu_rep = if parsed.verify_cpu > 0 {
        let n_chk = parsed.verify_cpu.min(batch);
        let cpu_tol = if use_f32_io { 1.0e-4 } else { 1.0e-8 };
        let z_cpu_bytes = n
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "cuda-bench verify-cpu z byte size overflow".to_string())?;
        probe_index_workspace_alloc(
            n,
            sol.m,
            p,
            1,
            z_cpu_bytes,
            "cuda-bench verify-cpu workspace",
        )?;
        let mut ws = index.make_workspace();
        let mut z_cpu = try_vec_filled(n, 0.0f64, "cuda-bench verify-cpu z")?;
        let mut max_diff = 0.0f64;
        let mut mismatches = 0usize;
        for q in 0..n_chk {
            let th = &verify_thetas[q * p..(q + 1) * p];
            let res = index.eval_into(th, &mut z_cpu, &mut ws);
            let gpu_hit = verify_regs[q] != REGION_NONE;
            let cpu_hit = res.region_idx.is_some();
            if gpu_hit != cpu_hit {
                mismatches += 1;
            } else if gpu_hit {
                let d = compute_slice_max_abs_diff(&verify_z[q * n..(q + 1) * n], &z_cpu[..n]);
                if !d.is_finite() {
                    max_diff = f64::INFINITY;
                } else if max_diff.is_finite() && d > max_diff {
                    max_diff = d;
                }
                if !d.is_finite() || d > cpu_tol {
                    mismatches += 1;
                }
            }
        }
        Some((n_chk, max_diff, mismatches))
    } else {
        None
    };

    let (status_str, _) = evaluate_cuda_pareto_gate(
        kkt_rep,
        warm_kkt_rep,
        warm_stats.as_ref().map(|(_, d, _, _)| *d),
        warm_diff_tol,
        cpu_rep.map_or(0, |(_, _, mm)| mm),
    );

    let (pcie_ms_s, pcie_mqps_s, h2d_ms_s, d2h_ms_s) = match pcie_timing {
        Some(t) => (
            fmt_f64(t.total_ms),
            fmt_f64(t.qps_per_sec * 1.0e-6),
            fmt_f64(t.h2d_ms),
            fmt_f64(t.d2h_ms),
        ),
        None => (
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
        ),
    };
    let (max_kkt_s, kkt_err_s) = match kkt_rep {
        Some(rep) => (fmt_f64(rep.max_kkt_res), rep.kkt_errors.to_string()),
        None => ("null".to_string(), "null".to_string()),
    };
    let cpu_extra = match cpu_rep {
        Some((n_chk, max_d, mm)) => format!(
            ",\"verify_cpu_n\":{n_chk},\"max_cpu_diff\":{},\"cpu_mismatches\":{mm}",
            fmt_f64(max_d)
        ),
        None => String::new(),
    };
    let warm_extra = match warm_stats.as_ref() {
        Some((wt, w_diff, _, _)) => {
            let w_ms = wt.total_ms;
            let w_mqps = if w_ms > 0.0 {
                (batch as f64) / (w_ms * 1.0e3)
            } else {
                0.0
            };
            let w_hits = wt.n_warm_hits;
            let w_rate = (w_hits as f64) / (batch.max(1) as f64);
            let (w_max_kkt_s, w_kkt_err_s) = match warm_kkt_rep {
                Some(rep) => (fmt_f64(rep.max_kkt_res), rep.kkt_errors.to_string()),
                None => ("null".to_string(), "null".to_string()),
            };
            format!(
                ",\"warm_gpu_ms\":{},\"warm_gpu_mqps\":{},\"warm_hits\":{w_hits},\"warm_hit_rate\":{},\"warm_max_diff\":{},\"warm_route_ms\":{},\"warm_sort_ms\":{},\"warm_leaf8_hot_ms\":{},\"warm_extra_nbr_esc_ms\":{},\"warm_p2_trav_ms\":{},\"warm_p2_cert_ms\":{},\"warm_p2_retry_ms\":{},\"warm_n_miss1\":{},\"warm_n_esc\":{},\"warm_n_p2_miss\":{},\"warm_retries\":{},\"warm_max_kkt\":{w_max_kkt_s},\"warm_kkt_errors\":{w_kkt_err_s}",
                fmt_f64(w_ms),
                fmt_f64(w_mqps),
                fmt_f64(w_rate),
                fmt_f64(*w_diff),
                fmt_f64(wt.route_ms),
                fmt_f64(wt.sort_ms),
                fmt_f64(wt.leaf8_hot_ms),
                fmt_f64(wt.extra_nbr_esc_ms),
                fmt_f64(wt.p2_trav_ms),
                fmt_f64(wt.p2_cert_ms),
                fmt_f64(wt.p2_retry_ms),
                wt.n_miss1,
                wt.n_esc,
                wt.n_p2_miss,
                wt.n_p2_retry,
            )
        }
        None => String::new(),
    };

    let line = format!(
        "{{\"id\":{},\"mode\":\"pareto-slim\",\"status\":{},\"cuda_available\":true,\"device_id\":{},\"device\":{},\"precision\":{},\"threads\":{},\"n_regions\":{},\"batch\":{},\"streams\":{},\"io_f32\":{},\"jacobian\":{},\"build_s\":{},\"hits\":{},\"hit_rate\":{},\"vram_bytes\":{},\"tree_bytes\":{},\"hot_hrep_bytes\":{},\"hot_law_bytes\":{},\"bvh_bytes\":{},\"cold_i8_bytes\":{},\"active_sets_bytes\":{},\"qp_core_bytes\":{},\"exact_hrep_bytes\":{},\"gpu_ms\":{},\"gpu_mqps\":{},\"pcie_ms\":{},\"pcie_mqps\":{},\"h2d_ms\":{},\"d2h_ms\":{},\"route_ms\":{},\"sort_ms\":{},\"leaf8_hot_ms\":{},\"extra_nbr_esc_ms\":{},\"p2_trav_ms\":{},\"p2_cert_ms\":{},\"p2_retry_ms\":{},\"n_miss1\":{},\"n_esc\":{},\"n_p2_miss\":{},\"retries\":{},\"max_kkt\":{},\"kkt_errors\":{}{cpu_extra}{warm_extra}}}",
        json_escape(id),
        json_escape(status_str),
        parsed.device,
        json_escape(&dev_name),
        json_escape(prec_label),
        eff_threads,
        table.n_regions(),
        batch,
        parsed.base.streams,
        use_f32_io,
        parsed.base.jacobian,
        fmt_f64(build_s),
        hits,
        fmt_f64(hit_rate),
        table.vram_bytes(),
        mem_rep.tree_bytes,
        mem_rep.hot_hrep_bytes,
        mem_rep.hot_law_bytes,
        mem_rep.bvh_bytes,
        mem_rep.cold_i8_bytes,
        mem_rep.active_sets_bytes,
        mem_rep.qp_core_bytes,
        mem_rep.exact_hrep_bytes,
        fmt_f64(gpu_ms),
        fmt_f64(gpu_mqps),
        pcie_ms_s,
        pcie_mqps_s,
        h2d_ms_s,
        d2h_ms_s,
        fmt_f64(med_t.route_ms),
        fmt_f64(med_t.sort_ms),
        fmt_f64(med_t.leaf8_hot_ms),
        fmt_f64(med_t.extra_nbr_esc_ms),
        fmt_f64(med_t.p2_trav_ms),
        fmt_f64(med_t.p2_cert_ms),
        fmt_f64(med_t.p2_retry_ms),
        med_t.n_miss1,
        med_t.n_esc,
        med_t.n_p2_miss,
        retries,
        max_kkt_s,
        kkt_err_s,
    );
    write_cuda_bench_line(&line, parsed.out_path.as_deref())?;

    if let Some(rep) = kkt_rep {
        if rep.kkt_errors > 0 {
            eprintln!(
                "CUDA KKT VERIFY FAIL [{id}]: mode=pareto-slim kkt_errors={} max_kkt={}",
                rep.kkt_errors,
                fmt_f64(rep.max_kkt_res),
            );
            return Ok(ExitCode::from(1));
        }
    }
    if let Some(rep) = warm_kkt_rep {
        if rep.kkt_errors > 0 {
            eprintln!(
                "CUDA WARM KKT VERIFY FAIL [{id}]: mode=pareto-slim warm_kkt_errors={} warm_max_kkt={}",
                rep.kkt_errors,
                fmt_f64(rep.max_kkt_res),
            );
            return Ok(ExitCode::from(1));
        }
    }
    if let Some((_, w_diff, _, _)) = warm_stats.as_ref() {
        if !w_diff.is_finite() || *w_diff > warm_diff_tol {
            eprintln!(
                "CUDA WARM PARITY FAIL [{id}]: mode=pareto-slim warm_max_diff={} tol={}",
                fmt_f64(*w_diff),
                fmt_f64(warm_diff_tol),
            );
            return Ok(ExitCode::from(1));
        }
    }
    if let Some((n_chk, max_d, mm)) = cpu_rep {
        if mm > 0 {
            eprintln!(
                "CUDA CPU PARITY FAIL [{id}]: mode=pareto-slim mismatches={mm}/{n_chk} max_cpu_diff={}",
                fmt_f64(max_d),
            );
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(not(feature = "cuda"))]
fn run_cuda_pareto_bench_gpu(
    _id: &str,
    _sol: &ExplicitSolution,
    _raw_opt: Option<&MpqpRaw>,
    _index: &ExactSearchIndex,
    _table: &CudaParetoTable,
    _parsed: &CudaBenchCliArgsFull,
    _build_s: f64,
    _eff_threads: usize,
) -> Result<ExitCode, String> {
    Err(CudaError::NotBuiltWithCuda.to_string())
}

fn cmd_cuda_bench_pareto_slim(
    id: &str,
    sol: &ExplicitSolution,
    raw_opt: Option<&MpqpRaw>,
    parsed: &CudaBenchCliArgsFull,
) -> Result<ExitCode, String> {
    let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
    let eff_threads = resolve_cli_threads(parsed.threads);
    cfg.threads = eff_threads;
    let nr = sol.n_regions;
    if parsed.tuned {
        // Large-scale Pareto-Slim preset for multi-stream GPU evaluation
        if nr >= 1_000_000 {
            cfg.hot_k = Some(196_608.min(nr));
            cfg.hot_l3_k = Some(16_384.min(nr));
        } else if nr >= 200_000 {
            cfg.kdop_k = 32;
            cfg.bvh_quant = Some(BvhQuant::U8Cw);
            cfg.bvh_leaf_filter = Some(BvhLeafFilter::U8Local);
            cfg.hot_k = Some(49_152.min(nr));
        }
    }
    if let Some(hk) = parsed.hot_k {
        cfg.hot_k = Some(hk.min(nr));
    }
    if let Some(lk) = parsed.l3_k {
        cfg.hot_l3_k = Some(lk.min(nr));
    }
    if let Some(kk) = parsed.kdop_k {
        cfg.kdop_k = kk;
    }
    if parsed.bvh_u8 {
        cfg.bvh_quant = Some(BvhQuant::U8Cw);
        cfg.bvh_leaf_filter = Some(BvhLeafFilter::U8Local);
    }
    let t_build = Instant::now();
    let index = ExactSearchIndex::build(sol, raw_opt, &cfg)?;
    let build_s = t_build.elapsed().as_secs_f64();
    let packed = PackedCudaTable::from_index(&index)?;
    let mem_rep = packed.memory_report();
    let use_f32_io = parsed.base.io_f32
        || (parsed.precision_explicit && parsed.base.precision == CudaPrecision::F32);

    let table = match CudaParetoTable::from_packed_on_device(&packed, parsed.device) {
        Ok(t) => t,
        Err(CudaError::NotBuiltWithCuda) => {
            let line = format!(
                "{{\"id\":{},\"mode\":\"pareto-slim\",\"status\":\"NotBuiltWithCuda\",\"cuda_available\":false,\"device_id\":{},\"threads\":{},\"n_regions\":{},\"batch\":{},\"streams\":{},\"io_f32\":{},\"jacobian\":{},\"build_s\":{},\"packed_vram_bytes\":{},\"message\":\"empqp-cuda was built without --features cuda\"}}",
                json_escape(id),
                parsed.device,
                eff_threads,
                sol.n_regions,
                parsed.base.batch,
                parsed.base.streams,
                use_f32_io,
                parsed.base.jacobian,
                fmt_f64(build_s),
                mem_rep.total_vram_bytes,
            );
            write_cuda_bench_line(&line, parsed.out_path.as_deref())?;
            eprintln!("NotBuiltWithCuda: empqp-cli was built without --features cuda; rebuild with --features cuda to run GPU benchmarks");
            return Ok(ExitCode::from(1));
        }
        Err(err) => return Err(err.to_string()),
    };

    run_cuda_pareto_bench_gpu(
        id,
        sol,
        raw_opt,
        &index,
        &table,
        parsed,
        build_s,
        eff_threads,
    )
}

pub(crate) fn cmd_cuda_bench(args: &[String]) -> Result<ExitCode, String> {
    let parsed = parse_cuda_bench_args_full(args)?;
    if parsed.show_help {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let iters_cap = parsed
        .iters
        .max(1)
        .checked_mul(2)
        .ok_or_else(|| format!("cuda-bench --iters overflow ({})", parsed.iters))?;
    let _iters_probe =
        try_vec_with_capacity::<empqp_cuda::CudaParetoTiming>(iters_cap, "cuda-bench --iters")?;
    drop(_iters_probe);
    let sol = ExplicitSolution::load_empqpsol(&parsed.base.sol_path)?;
    let raw_opt = match &parsed.base.prob_path {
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
    let id = file_id(&parsed.base.sol_path);

    if parsed.base.mode == CudaBenchMode::ParetoSlim {
        return cmd_cuda_bench_pareto_slim(&id, &sol, raw_opt.as_ref(), &parsed);
    }

    let prec_str = cuda_precision_as_str(parsed.base.precision);
    let eff_tol = parsed.base.precision.default_tol();

    let table = match CudaExplicitTable::from_solution_on_device(
        &sol,
        parsed.base.precision,
        eff_tol,
        parsed.device,
    ) {
        Ok(t) => t,
        Err(CudaError::NotBuiltWithCuda) => {
            let line = format!(
                "{{\"id\":{},\"status\":\"NotBuiltWithCuda\",\"cuda_available\":false,\"device_id\":{},\"precision\":{},\"batch\":{},\"jacobian\":{},\"message\":\"empqp-cuda was built without --features cuda\"}}",
                json_escape(&id),
                parsed.device,
                json_escape(prec_str),
                parsed.base.batch,
                parsed.base.jacobian,
            );
            write_cuda_bench_line(&line, parsed.out_path.as_deref())?;
            eprintln!("NotBuiltWithCuda: empqp-cli was built without --features cuda; rebuild with --features cuda to run GPU benchmarks");
            return Ok(ExitCode::from(1));
        }
        Err(err) => return Err(err.to_string()),
    };

    let dev_name = device_info(parsed.device)
        .map(|d| d.name)
        .unwrap_or_else(|_| "unknown".to_string());
    let (queries_f64, batch) = load_or_sample_cuda_queries(&sol, raw_opt.as_ref(), &parsed, false)?;
    let bench_iters = parsed.iters.max(1);

    let (hits, timing, kkt_rep, verify_thetas, verify_z, verify_status) =
        match parsed.base.precision {
            CudaPrecision::F32 => {
                let queries_f32: Vec<f32> = queries_f64.iter().map(|&v| v as f32).collect();
                let warm = if parsed.base.jacobian {
                    table.eval_batch_with_jacobian_f32(&queries_f32)
                } else {
                    table.eval_batch_host_f32(&queries_f32)
                }
                .map_err(|e| e.to_string())?;
                let hits = warm
                    .status
                    .iter()
                    .filter(|&&s| s == EvalStatus::HitExplicit)
                    .count();
                let mut timings = try_vec_with_capacity::<empqp_cuda::CudaTiming>(
                    bench_iters,
                    "cuda-bench legacy f32 timings",
                )?;
                for _ in 0..bench_iters {
                    let res = if parsed.base.jacobian {
                        table.eval_batch_with_jacobian_f32(&queries_f32)
                    } else {
                        table.eval_batch_host_f32(&queries_f32)
                    }
                    .map_err(|e| e.to_string())?;
                    timings.push(res.timing);
                }
                timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
                let med = timings[timings.len() / 2];
                let th_v: Vec<f64> = queries_f32.iter().map(|&v| v as f64).collect();
                let z_v: Vec<f64> = warm.z.iter().map(|&v| v as f64).collect();
                let kkt = if parsed.base.verify_kkt {
                    let raw = raw_opt
                        .as_ref()
                        .ok_or_else(|| "--verify-kkt requires --prob <prob.mpqpbin>".to_string())?;
                    Some(verify_batch_kkt_orig(
                        raw,
                        &sol,
                        None,
                        &th_v,
                        &z_v,
                        &warm.regions,
                        1.0e-4,
                    ))
                } else {
                    None
                };
                (hits, med, kkt, th_v, z_v, warm.status)
            }
            CudaPrecision::F64 | CudaPrecision::MixedF32F64 => {
                let warm = if parsed.base.jacobian {
                    table.eval_batch_with_jacobian_f64(&queries_f64)
                } else {
                    table.eval_batch_host_f64(&queries_f64)
                }
                .map_err(|e| e.to_string())?;
                let hits = warm
                    .status
                    .iter()
                    .filter(|&&s| s == EvalStatus::HitExplicit)
                    .count();
                let mut timings = try_vec_with_capacity::<empqp_cuda::CudaTiming>(
                    bench_iters,
                    "cuda-bench legacy f64 timings",
                )?;
                for _ in 0..bench_iters {
                    let res = if parsed.base.jacobian {
                        table.eval_batch_with_jacobian_f64(&queries_f64)
                    } else {
                        table.eval_batch_host_f64(&queries_f64)
                    }
                    .map_err(|e| e.to_string())?;
                    timings.push(res.timing);
                }
                timings.sort_by(|a, b| a.total_ms.total_cmp(&b.total_ms));
                let med = timings[timings.len() / 2];
                let kkt = if parsed.base.verify_kkt {
                    let raw = raw_opt
                        .as_ref()
                        .ok_or_else(|| "--verify-kkt requires --prob <prob.mpqpbin>".to_string())?;
                    Some(verify_batch_kkt_orig(
                        raw,
                        &sol,
                        None,
                        &queries_f64,
                        &warm.z,
                        &warm.regions,
                        1.0e-7,
                    ))
                } else {
                    None
                };
                (hits, med, kkt, queries_f64, warm.z, warm.status)
            }
        };

    let cpu_rep = if parsed.verify_cpu > 0 {
        let n_chk = parsed.verify_cpu.min(batch);
        let cpu_tol = if parsed.base.precision == CudaPrecision::F32 {
            1.0e-3
        } else {
            1.0e-6
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.threads = resolve_cli_threads(parsed.threads);
        let idx = ExactSearchIndex::build(&sol, raw_opt.as_ref(), &cfg)?;
        let z_cpu_bytes = sol
            .n
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| "cuda-bench verify-cpu z byte size overflow".to_string())?;
        probe_index_workspace_alloc(
            sol.n,
            sol.m,
            sol.p,
            1,
            z_cpu_bytes,
            "cuda-bench verify-cpu workspace",
        )?;
        let mut ws = idx.make_workspace();
        let mut z_cpu = try_vec_filled(sol.n, 0.0f64, "cuda-bench verify-cpu z")?;
        let mut max_diff = 0.0f64;
        let mut mismatches = 0usize;
        for q in 0..n_chk {
            let th = &verify_thetas[q * sol.p..(q + 1) * sol.p];
            let cpu_res = idx.eval_into(th, &mut z_cpu, &mut ws);
            let gpu_hit = verify_status[q] == EvalStatus::HitExplicit;
            let cpu_hit = cpu_res.region_idx.is_some();
            if gpu_hit != cpu_hit {
                mismatches += 1;
            } else if gpu_hit {
                let d = compute_slice_max_abs_diff(
                    &verify_z[q * sol.n..(q + 1) * sol.n],
                    &z_cpu[..sol.n],
                );
                if !d.is_finite() {
                    max_diff = f64::INFINITY;
                } else if max_diff.is_finite() && d > max_diff {
                    max_diff = d;
                }
                if !d.is_finite() || d > cpu_tol {
                    mismatches += 1;
                }
            }
        }
        Some((n_chk, max_diff, mismatches))
    } else {
        None
    };

    let kkt_failed = kkt_rep.is_some_and(|r| r.kkt_errors > 0);
    let cpu_failed = cpu_rep.is_some_and(|(_, _, mm)| mm > 0);
    let status_str = if kkt_failed {
        "KktFail"
    } else if cpu_failed {
        "CpuMismatch"
    } else {
        "Ok"
    };

    let hit_rate = (hits as f64) / (batch.max(1) as f64);
    let kkt_extra = match kkt_rep {
        Some(rep) => format!(
            ",\"max_kkt\":{},\"kkt_errors\":{}",
            fmt_f64(rep.max_kkt_res),
            rep.kkt_errors
        ),
        None => String::new(),
    };
    let cpu_extra = match cpu_rep {
        Some((n_chk, max_d, mm)) => format!(
            ",\"verify_cpu_n\":{n_chk},\"max_cpu_diff\":{},\"cpu_mismatches\":{mm}",
            fmt_f64(max_d)
        ),
        None => String::new(),
    };
    let line = format!(
        "{{\"id\":{},\"status\":{},\"cuda_available\":true,\"device_id\":{},\"device\":{},\"precision\":{},\"kernel_path\":{},\"n_regions\":{},\"batch\":{},\"jacobian\":{},\"hits\":{},\"hit_rate\":{},\"vram_bytes\":{},\"smem_bytes\":{},\"h2d_ms\":{},\"kernel_ms\":{},\"d2h_ms\":{},\"total_ms\":{},\"kernel_qps_per_sec\":{},\"qps_per_sec\":{}{kkt_extra}{cpu_extra}}}",
        json_escape(&id),
        json_escape(status_str),
        parsed.device,
        json_escape(&dev_name),
        json_escape(prec_str),
        json_escape(cuda_kernel_path_as_str(table.kernel_path())),
        table.n_regions(),
        batch,
        parsed.base.jacobian,
        hits,
        fmt_f64(hit_rate),
        table.vram_bytes(),
        table.smem_bytes(),
        fmt_f64(timing.h2d_ms),
        fmt_f64(timing.kernel_ms),
        fmt_f64(timing.d2h_ms),
        fmt_f64(timing.total_ms),
        fmt_f64(timing.kernel_qps_per_sec),
        fmt_f64(timing.qps_per_sec),
    );
    write_cuda_bench_line(&line, parsed.out_path.as_deref())?;
    if let Some(rep) = kkt_rep {
        if rep.kkt_errors > 0 {
            eprintln!(
                "CUDA KKT VERIFY FAIL [{id}]: mode=legacy precision={prec_str} kkt_errors={} max_kkt={}",
                rep.kkt_errors,
                fmt_f64(rep.max_kkt_res),
            );
            return Ok(ExitCode::from(1));
        }
    }
    if let Some((n_chk, max_d, mm)) = cpu_rep {
        if mm > 0 {
            eprintln!(
                "CUDA CPU PARITY FAIL [{id}]: mode=legacy precision={prec_str} mismatches={mm}/{n_chk} max_cpu_diff={}",
                fmt_f64(max_d),
            );
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("empqp-cli {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let res = match args[0].as_str() {
        "solve" => cmd_solve(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "fair-audit" => cmd_fair_audit(&args[1..]),
        "codegen-c" => cmd_codegen_c(&args[1..]),
        "eval-exact" => cmd_eval_exact(&args[1..]),
        "eval-cert-tree" => cmd_eval_cert_tree(&args[1..]),
        "eval-hybrid" => cmd_eval_hybrid(&args[1..]),
        "cuda-bench" => cmd_cuda_bench(&args[1..]),
        other => Err(format!("unknown subcommand: {other}\n{USAGE}")),
    };
    match res {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod cuda_bench_cli_tests {
    use super::*;

    #[test]
    fn parse_cuda_bench_extended_flags() {
        let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|v| (*v).to_string()).collect() };
        let full = parse_cuda_bench_args_full(&s(&[
            "sol.empsol",
            "--prob",
            "prob.mpqpbin",
            "--mode",
            "pareto-slim",
            "--precision",
            "f32",
            "--queries-file",
            "q.f64",
            "--n-queries",
            "4096",
            "--tile",
            "10",
            "--iters",
            "7",
            "--threads",
            "8",
            "--device",
            "1",
            "--verify-cpu",
            "256",
            "--warm-start",
            "--jacobian",
            "--hot-k",
            "49152",
            "--l3-k",
            "8192",
            "--kdop-k",
            "32",
            "--bvh-u8",
            "--tuned",
            "--out",
            "out.jsonl",
        ]))
        .expect("parse extended");
        assert_eq!(full.base.batch, 4096);
        assert!(full.batch_explicit);
        assert!(full.precision_explicit);
        assert_eq!(full.base.precision, CudaPrecision::F32);
        assert_eq!(full.queries_file, Some(PathBuf::from("q.f64")));
        assert_eq!(full.tile, 10);
        assert_eq!(full.iters, 7);
        assert_eq!(full.threads, 8);
        assert_eq!(full.device, 1);
        assert_eq!(full.verify_cpu, 256);
        assert!(full.warm_start);
        assert!(full.base.jacobian);
        assert_eq!(full.hot_k, Some(49152));
        assert_eq!(full.l3_k, Some(8192));
        assert_eq!(full.kdop_k, Some(32));
        assert!(full.bvh_u8);
        assert!(full.tuned);
        assert_eq!(full.out_path, Some(PathBuf::from("out.jsonl")));

        // Negative device, 0 or oversized tile/iters, and pareto-only flags on legacy rejected
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--device", "-1"])).is_err());
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--tile", "0"])).is_err());
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--iters", "0"])).is_err());
        assert!(parse_cuda_bench_args_full(&s(&[
            "sol.empsol",
            "--iters",
            &(MAX_CUDA_BENCH_ITERS + 1).to_string()
        ]))
        .is_err());
        assert_eq!(
            parse_cuda_bench_args_full(&s(&[
                "sol.empsol",
                "--iters",
                &MAX_CUDA_BENCH_ITERS.to_string()
            ]))
            .unwrap()
            .iters,
            MAX_CUDA_BENCH_ITERS
        );
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--warm-start"])).is_err());
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--tuned"])).is_err());
        assert!(parse_cuda_bench_args_full(&s(&["sol.empsol", "--bvh-u8"])).is_err());
        // --queries alias works
        let q = parse_cuda_bench_args_full(&s(&["sol.empsol", "--queries", "128"])).unwrap();
        assert_eq!(q.base.batch, 128);
        assert!(q.batch_explicit);
        // --thetas alias works
        let t = parse_cuda_bench_args_full(&s(&["sol.empsol", "--thetas", "q2.f64"])).unwrap();
        assert_eq!(t.queries_file, Some(PathBuf::from("q2.f64")));
        // --help accepted
        let h = parse_cuda_bench_args_full(&s(&["--help"])).unwrap();
        assert!(h.show_help);
    }
}

#[cfg(test)]
mod eval_cert_tree_cli_tests {
    use empqp_online::HybridTreeConfig;

    use super::*;

    #[test]
    fn parse_eval_cert_tree_flags_and_validation() {
        let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|v| (*v).to_string()).collect() };

        let def_cfg = HybridTreeConfig::default();
        let basic = parse_eval_cert_tree_args(&s(&["prob.mpqpbin"])).expect("parse defaults");
        assert_eq!(basic.prob_path, PathBuf::from("prob.mpqpbin"));
        assert_eq!(basic.max_iters, def_cfg.target_max_iters);
        assert_eq!(basic.max_leaves, def_cfg.max_leaves);
        assert_eq!(basic.max_depth, def_cfg.max_depth);
        assert_eq!(basic.max_memory_bytes, def_cfg.max_memory_bytes);
        assert!(basic.allow_oblique);
        assert_eq!(basic.queries, None);
        assert_eq!(basic.queries_file, None);
        assert_eq!(basic.threads, 1);
        assert!(!basic.verify_kkt);
        assert_eq!(basic.out_path, None);

        let full = parse_eval_cert_tree_args(&s(&[
            "prob.mpqpbin",
            "--max-iters",
            "8",
            "--max-leaves",
            "4096",
            "--max-depth",
            "12",
            "--max-mem-mb",
            "16",
            "--no-oblique",
            "--n-queries",
            "2048",
            "--thetas",
            "q.f64",
            "--threads",
            "16",
            "--verify-kkt",
            "--output",
            "out.jsonl",
        ]))
        .expect("parse full");
        assert_eq!(full.max_iters, 8);
        assert_eq!(full.max_leaves, 4096);
        assert_eq!(full.max_depth, 12);
        assert_eq!(full.max_memory_bytes, 16 * 1024 * 1024);
        assert!(!full.allow_oblique);
        assert_eq!(full.queries, Some(2048));
        assert_eq!(full.queries_file, Some(PathBuf::from("q.f64")));
        assert_eq!(full.threads, 16);
        assert!(full.verify_kkt);
        assert_eq!(full.out_path, Some(PathBuf::from("out.jsonl")));

        let aliases = parse_eval_cert_tree_args(&s(&[
            "p2.mpqpbin",
            "--max-iters",
            "0",
            "--max-depth",
            "0",
            "--max-mem-mb",
            "0.5",
            "--queries",
            "512",
            "--queries-file",
            "q2.f64",
            "--threads",
            "0",
            "--out",
            "r2.jsonl",
        ]))
        .expect("parse aliases");
        assert_eq!(aliases.max_iters, 0);
        assert_eq!(aliases.max_depth, 0);
        assert_eq!(aliases.max_memory_bytes, 512 * 1024);
        assert_eq!(aliases.queries, Some(512));
        assert_eq!(aliases.queries_file, Some(PathBuf::from("q2.f64")));
        assert_eq!(aliases.threads, 0);
        assert_eq!(aliases.out_path, Some(PathBuf::from("r2.jsonl")));

        assert!(parse_eval_cert_tree_args(&s(&[])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "b.mpqpbin"])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "--max-leaves", "0"])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "--max-mem-mb", "0"])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "--max-mem-mb", "-4"])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "--queries", "0"])).is_err());
        assert!(parse_eval_cert_tree_args(&s(&["a.mpqpbin", "--unknown"])).is_err());
    }
}
