//! Certified Shallow Hybrid Active-Set Tree (`CertifiedActiveSetTree`) FFI entry points.
//!
//! # Architectural Boundary
//! Exposes [`empqp_online::CertifiedActiveSetTree`] (pre-factored deduplicated `LDL^T` leaves,
//! stack-allocated DAQP online refinement, sound offline iteration/FLOP complexity certification,
//! and zero-trust KKT verification) behind a thread-safe, panic-safe, zero-padding C99 ABI.

use std::cell::RefCell;
use std::mem::size_of;
use std::ptr;

use empqp_online::{
    BatchEvalSummary, CertEvalWorkspace, CertifiedActiveSetTree, DaqpQueryStats,
    HybridTreeBuildReport, HybridTreeConfig,
};

use crate::error::{
    check_all_finite, check_no_overlap, check_non_null, check_non_null_mut, check_opt_aligned,
    check_ptrs_disjoint, check_rw_disjoint, checked_byte_len, checked_mul_len, err_arg, ffi_guard,
    ffi_guard_void, slice_from_raw, slice_from_raw_mut,
};
use crate::types::EmpqpProblem;

/// Opaque handle owning a [`CertifiedActiveSetTree`].
pub struct EmpqpCertTree {
    pub(crate) inner: CertifiedActiveSetTree,
}

/// Build configuration for `empqp_cert_tree_new` (mirrors [`HybridTreeConfig`]).
///
/// Layout: 48 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EmpqpCertTreeConfig {
    /// Hard cap on total leaves (`0` => default `32_768`).
    pub max_leaves: u64,
    /// Soft memory cap in bytes (`0` => default `48 MiB`).
    pub max_memory_bytes: u64,
    /// Maximum DFS states explored per leaf certification attempt (`0` => default `2_048`).
    pub max_cert_states_per_leaf: u64,
    /// Target worst-case DAQP iterations per certified leaf (default `6`).
    pub target_max_iters: u32,
    /// Maximum binary partition depth (default `16`).
    pub max_depth: u32,
    /// Enable oblique hyperplane splits (`0` = axis-only, `1` = allow oblique, default `1`).
    pub allow_oblique_splits: u32,
    /// Worker thread count for parallel build (`0` = auto, clamped to `[1, 64]`).
    pub n_threads: u32,
    /// Reserved for future flags; must be `0`.
    pub reserved_flags: u32,
    /// Explicit padding; must be `0`.
    pub _pad: u32,
}

impl Default for EmpqpCertTreeConfig {
    fn default() -> Self {
        let d = HybridTreeConfig::default();
        Self {
            max_leaves: d.max_leaves as u64,
            max_memory_bytes: d.max_memory_bytes as u64,
            max_cert_states_per_leaf: d.max_cert_states_per_leaf as u64,
            target_max_iters: d.target_max_iters,
            max_depth: d.max_depth,
            allow_oblique_splits: u32::from(d.allow_oblique_splits),
            n_threads: d.n_threads as u32,
            reserved_flags: 0,
            _pad: 0,
        }
    }
}

/// Build and certification summary mirrored from [`HybridTreeBuildReport`].
///
/// Layout: 72 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EmpqpCertTreeReport {
    pub certified_leaves: u64,
    pub total_leaves: u64,
    pub unique_factors: u64,
    pub certified_max_flops: u64,
    pub tree_traversal_flops: u64,
    pub memory_bytes: u64,
    pub build_secs: f64,
    pub max_depth: u32,
    pub certified_max_iters: u32,
    pub certified_max_k: u32,
    pub all_certified: i32,
}

impl From<&HybridTreeBuildReport> for EmpqpCertTreeReport {
    fn from(r: &HybridTreeBuildReport) -> Self {
        Self {
            certified_leaves: r.certified_leaves as u64,
            total_leaves: r.total_leaves as u64,
            unique_factors: r.unique_factors as u64,
            certified_max_flops: r.certified_max_flops,
            tree_traversal_flops: r.tree_traversal_flops,
            memory_bytes: r.memory_bytes as u64,
            build_secs: r.build_secs,
            max_depth: r.max_depth,
            certified_max_iters: r.certified_max_iters,
            certified_max_k: u32::from(r.certified_max_k),
            all_certified: i32::from(r.all_certified),
        }
    }
}

/// Per-query execution telemetry mirrored from [`DaqpQueryStats`] plus `ok` verdict.
///
/// Layout: 48 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EmpqpCertQueryStats {
    pub actual_flops: u64,
    pub kkt_res: f64,
    pub iters: u32,
    pub adds: u32,
    pub drops: u32,
    pub exchanges: u32,
    pub leaf_id: u32,
    pub used_fallback: i32,
    pub certified_leaf: i32,
    pub ok: i32,
}

impl EmpqpCertQueryStats {
    #[inline]
    fn from_pair(ok: bool, s: DaqpQueryStats) -> Self {
        Self {
            actual_flops: s.actual_flops,
            kkt_res: s.kkt_res,
            iters: s.iters,
            adds: s.adds,
            drops: s.drops,
            exchanges: s.exchanges,
            leaf_id: s.leaf_id,
            used_fallback: i32::from(s.used_fallback),
            certified_leaf: i32::from(s.certified_leaf),
            ok: i32::from(ok),
        }
    }
}

/// Aggregated batch evaluation telemetry mirrored from [`BatchEvalSummary`].
///
/// Layout: 64 bytes, 8-byte aligned, zero implicit padding.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EmpqpCertBatchSummary {
    pub n_queries: u64,
    pub n_ok: u64,
    pub n_fallbacks: u64,
    pub n_certified_leaf_hits: u64,
    pub max_actual_flops: u64,
    pub budget_violations: u64,
    pub max_kkt_res: f64,
    pub max_iters: u32,
    pub _pad: u32,
}

impl From<BatchEvalSummary> for EmpqpCertBatchSummary {
    fn from(s: BatchEvalSummary) -> Self {
        Self {
            n_queries: s.n_queries as u64,
            n_ok: s.n_ok as u64,
            n_fallbacks: s.n_fallbacks as u64,
            n_certified_leaf_hits: s.n_certified_leaf_hits as u64,
            max_actual_flops: s.max_actual_flops,
            budget_violations: s.budget_violations as u64,
            max_kkt_res: s.max_kkt_res,
            max_iters: s.max_iters,
            _pad: 0,
        }
    }
}

thread_local! {
    static TLS_CERT_WORKSPACE: RefCell<Option<CertEvalWorkspace>> = const { RefCell::new(None) };
}

fn with_tls_cert_workspace<R>(
    n: usize,
    m: usize,
    f: impl FnOnce(&mut CertEvalWorkspace) -> R,
) -> R {
    let mut f_opt = Some(f);
    match TLS_CERT_WORKSPACE.try_with(|cell| {
        let func = f_opt.take().unwrap();
        if let Ok(mut slot) = cell.try_borrow_mut() {
            let ws = slot.get_or_insert_with(|| CertEvalWorkspace::new(n, m));
            func(ws)
        } else {
            let mut tmp = CertEvalWorkspace::new(n, m);
            func(&mut tmp)
        }
    }) {
        Ok(res) => res,
        Err(_) => {
            let func = f_opt.take().unwrap();
            let mut tmp = CertEvalWorkspace::new(n, m);
            func(&mut tmp)
        }
    }
}

/// Return default-initialized [`EmpqpCertTreeConfig`].
#[no_mangle]
pub extern "C" fn empqp_cert_tree_config_default() -> EmpqpCertTreeConfig {
    EmpqpCertTreeConfig::default()
}

/// Build and certify an [`EmpqpCertTree`] from a strictly convex [`EmpqpProblem`].
///
/// Passing `cfg_opt == NULL` uses [`empqp_cert_tree_config_default()`].
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_new(
    prob: *const EmpqpProblem,
    cfg_opt: *const EmpqpCertTreeConfig,
    out_tree: *mut *mut EmpqpCertTree,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(prob, 1, out_tree, 1, "prob", "out_tree")?;
        check_no_overlap(cfg_opt, 1, out_tree, 1, "cfg_opt", "out_tree")?;
        unsafe {
            *check_non_null_mut(out_tree, "out_tree")? = ptr::null_mut();
        }

        let prob_ref = unsafe { check_non_null(prob, "prob")? };
        let cfg = if cfg_opt.is_null() {
            EmpqpCertTreeConfig::default()
        } else {
            *unsafe { check_non_null(cfg_opt, "cfg_opt")? }
        };

        if cfg.reserved_flags != 0 || cfg._pad != 0 {
            return Err(err_arg(
                "invalid EmpqpCertTreeConfig reserved_flags/_pad (both must be 0)",
            ));
        }
        if cfg.target_max_iters > 10_000 {
            return Err(err_arg(format!(
                "invalid target_max_iters {} (must be <= 10000)",
                cfg.target_max_iters
            )));
        }
        if cfg.max_depth > 64 {
            return Err(err_arg(format!(
                "invalid max_depth {} (must be <= 64)",
                cfg.max_depth
            )));
        }
        let allow_oblique = match cfg.allow_oblique_splits {
            0 => false,
            1 => true,
            v => {
                return Err(err_arg(format!(
                    "allow_oblique_splits must be 0 or 1, got {v}"
                )))
            }
        };

        let defaults = HybridTreeConfig::default();
        let max_leaves = if cfg.max_leaves == 0 {
            defaults.max_leaves
        } else {
            usize::try_from(cfg.max_leaves).map_err(|_| err_arg("max_leaves exceeds usize"))?
        };
        let max_memory_bytes = if cfg.max_memory_bytes == 0 {
            defaults.max_memory_bytes
        } else {
            usize::try_from(cfg.max_memory_bytes)
                .map_err(|_| err_arg("max_memory_bytes exceeds usize"))?
        };
        let max_cert_states_per_leaf = if cfg.max_cert_states_per_leaf == 0 {
            defaults.max_cert_states_per_leaf
        } else {
            usize::try_from(cfg.max_cert_states_per_leaf)
                .map_err(|_| err_arg("max_cert_states_per_leaf exceeds usize"))?
        };
        let n_threads = if cfg.n_threads == 0 {
            0
        } else {
            (cfg.n_threads as usize).clamp(1, 64)
        };

        let hcfg = HybridTreeConfig {
            target_max_iters: cfg.target_max_iters,
            max_depth: cfg.max_depth,
            max_leaves,
            max_memory_bytes,
            max_cert_states_per_leaf,
            allow_oblique_splits: allow_oblique,
            n_threads,
        };

        let tree = CertifiedActiveSetTree::build(&prob_ref.raw, hcfg).map_err(err_arg)?;
        let out_slot = unsafe { check_non_null_mut(out_tree, "out_tree")? };
        *out_slot = Box::into_raw(Box::new(EmpqpCertTree { inner: tree }));
        Ok(())
    })
}

/// Query `(n, m, p)` dimensions of an [`EmpqpCertTree`]. Each output pointer is optional.
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_dims(
    tree: *const EmpqpCertTree,
    n_out: *mut usize,
    m_out: *mut usize,
    p_out: *mut usize,
) -> i32 {
    ffi_guard(|| {
        let tree_ref = unsafe { check_non_null(tree, "tree")? };
        check_opt_aligned(n_out, "n_out")?;
        check_opt_aligned(m_out, "m_out")?;
        check_opt_aligned(p_out, "p_out")?;
        let su = size_of::<usize>();
        check_ptrs_disjoint(&[
            (tree.cast::<u8>(), size_of::<EmpqpCertTree>(), "tree"),
            (n_out.cast::<u8>(), su, "n_out"),
            (m_out.cast::<u8>(), su, "m_out"),
            (p_out.cast::<u8>(), su, "p_out"),
        ])?;
        let raw = &tree_ref.inner.qp_core().raw;
        if !n_out.is_null() {
            unsafe { *n_out = raw.n };
        }
        if !m_out.is_null() {
            unsafe { *m_out = raw.m };
        }
        if !p_out.is_null() {
            unsafe { *p_out = raw.p };
        }
        Ok(())
    })
}

/// Copy build & certification telemetry from `tree` into `report_out`.
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_report(
    tree: *const EmpqpCertTree,
    report_out: *mut EmpqpCertTreeReport,
) -> i32 {
    ffi_guard(|| {
        check_no_overlap(tree, 1, report_out, 1, "tree", "report_out")?;
        let tree_ref = unsafe { check_non_null(tree, "tree")? };
        let rep_slot = unsafe { check_non_null_mut(report_out, "report_out")? };
        *rep_slot = EmpqpCertTreeReport::from(tree_ref.inner.report());
        Ok(())
    })
}

/// Evaluate a single parameter vector `theta` (`[p]`) into `z_out` (`[n]`).
///
/// Thread-safe across concurrent callers sharing the same `const EmpqpCertTree*`.
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_eval_single_f64(
    tree: *const EmpqpCertTree,
    theta: *const f64,
    z_out: *mut f64,
    ok_out_opt: *mut i32,
    stats_out_opt: *mut EmpqpCertQueryStats,
) -> i32 {
    ffi_guard(|| {
        let tree_ref = unsafe { check_non_null(tree, "tree")? };
        let raw = &tree_ref.inner.qp_core().raw;
        let (n, m, p) = (raw.n, raw.m, raw.p);

        check_rw_disjoint(
            &[
                (tree.cast::<u8>(), size_of::<EmpqpCertTree>(), "tree"),
                (
                    theta.cast::<u8>(),
                    checked_byte_len::<f64>(p, "theta")?,
                    "theta",
                ),
            ],
            &[
                (
                    z_out.cast::<u8>(),
                    checked_byte_len::<f64>(n, "z_out")?,
                    "z_out",
                ),
                (ok_out_opt.cast::<u8>(), size_of::<i32>(), "ok_out_opt"),
                (
                    stats_out_opt.cast::<u8>(),
                    size_of::<EmpqpCertQueryStats>(),
                    "stats_out_opt",
                ),
            ],
        )?;

        let th_slice = unsafe { slice_from_raw(theta, p, "theta")? };
        check_all_finite(th_slice, "theta")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, n, "z_out")? };
        let ok_slot = if ok_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(ok_out_opt, "ok_out_opt")? })
        };
        let stats_slot = if stats_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(stats_out_opt, "stats_out_opt")? })
        };

        let (ok, stats) = with_tls_cert_workspace(n, m, |ws| {
            tree_ref.inner.eval_with_ws(th_slice, z_slice, ws)
        });

        if let Some(slot) = ok_slot {
            *slot = i32::from(ok);
        }
        if let Some(slot) = stats_slot {
            *slot = EmpqpCertQueryStats::from_pair(ok, stats);
        }
        Ok(())
    })
}

/// Evaluate a row-major batch `thetas_row_major` (`[n_batch * p]`) into `z_out` (`[n_batch * n]`)
/// with optional `std::thread::scope` parallelism (`threads == 0` auto-detects cores).
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_eval_batch_f64(
    tree: *const EmpqpCertTree,
    thetas_row_major: *const f64,
    n_batch: usize,
    threads: u32,
    z_out: *mut f64,
    summary_out_opt: *mut EmpqpCertBatchSummary,
) -> i32 {
    ffi_guard(|| {
        let tree_ref = unsafe { check_non_null(tree, "tree")? };
        if !summary_out_opt.is_null() {
            check_no_overlap(tree, 1, summary_out_opt, 1, "tree", "summary_out_opt")?;
        }
        if n_batch == 0 {
            if !summary_out_opt.is_null() {
                *unsafe { check_non_null_mut(summary_out_opt, "summary_out_opt")? } =
                    EmpqpCertBatchSummary::default();
            }
            return Ok(());
        }

        let raw = &tree_ref.inner.qp_core().raw;
        let (n, p) = (raw.n, raw.p);
        let th_len = checked_mul_len(n_batch, p, "n_batch * p")?;
        let z_len = checked_mul_len(n_batch, n, "n_batch * n")?;

        check_rw_disjoint(
            &[
                (tree.cast::<u8>(), size_of::<EmpqpCertTree>(), "tree"),
                (
                    thetas_row_major.cast::<u8>(),
                    checked_byte_len::<f64>(th_len, "thetas_row_major")?,
                    "thetas_row_major",
                ),
            ],
            &[
                (
                    z_out.cast::<u8>(),
                    checked_byte_len::<f64>(z_len, "z_out")?,
                    "z_out",
                ),
                (
                    summary_out_opt.cast::<u8>(),
                    size_of::<EmpqpCertBatchSummary>(),
                    "summary_out_opt",
                ),
            ],
        )?;

        let thetas = unsafe { slice_from_raw(thetas_row_major, th_len, "thetas_row_major")? };
        check_all_finite(thetas, "thetas_row_major")?;
        let z_slice = unsafe { slice_from_raw_mut(z_out, z_len, "z_out")? };
        let summary_slot = if summary_out_opt.is_null() {
            None
        } else {
            Some(unsafe { check_non_null_mut(summary_out_opt, "summary_out_opt")? })
        };

        let eff_threads = if threads == 0 {
            0
        } else {
            (threads as usize).clamp(1, 64)
        };
        let summary = tree_ref
            .inner
            .eval_batch_parallel(thetas, n_batch, z_slice, eff_threads);
        if let Some(slot) = summary_slot {
            *slot = EmpqpCertBatchSummary::from(summary);
        }
        Ok(())
    })
}

/// Free an [`EmpqpCertTree`] handle. Passing `NULL` is a safe no-op.
#[no_mangle]
pub unsafe extern "C" fn empqp_cert_tree_free(tree: *mut EmpqpCertTree) {
    ffi_guard_void(|| {
        if !tree.is_null() {
            drop(unsafe { Box::from_raw(tree) });
        }
    });
}
