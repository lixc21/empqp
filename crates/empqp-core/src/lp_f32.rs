//! Mixed-precision `f32` Dual Simplex Chebyshev ball LP engine with `f64` primal-dual certification.
//!
//! # Architectural Boundary
//! Solves normalized Chebyshev ball linear programs
//! `max r  s.t.  a_i^T theta + ||a_i||_2 r <= b_i,  theta in [-1, 1]^p`
//! for arbitrary `p >= 1` using a unified variable-major Tile-of-8 `f32` Dual Simplex engine
//! (`bt_var[j * stride + k] = (B^{-1})_{k, j}`, `stride = align_up(p + 1, 8)`, last row = `y_b`)
//! backed by a single unified `f64` primal-dual certifier (`cert_below_from_y_f64`,
//! `compute_r_lower_64_pair`, `BasisPolishScratch`, and `polish_cheb_basis_f64`).
//! No uncertified `f32` number ever crosses the solver boundary: any basis that fails `f64`
//! residual refinement, LU refactorization, or 6-step `f64` polish falls back transparently to
//! `solve_chebyshev_ball_lp_with_cert`.

use std::cell::RefCell;
use std::time::Instant;

use crate::cheb_lp::{
    classify_cheb_row_f64, compute_r_lower_64_pair, eval_basis_r_upper_ws,
    has_trailing_unit_box_rows, polish_cheb_basis_f64, solve_cheb_1d_f64_with_cert,
    solve_chebyshev_ball_lp_with_cert_deadline, BasisPolishScratch, BoxScreen, CenterVec,
    ChebLpResult, ChebStatus, PolishBasisOut, RowClass, PACKED_CHEB_BASIS_MAX_D,
    WARM_BASIS_INVALID,
};
#[cfg(target_arch = "x86_64")]
use crate::cpu::CpuTier;
use crate::cpu::{fmadd, fmadd_f32, AlignedVec};
use crate::simd::{price_max_f32, HalfspaceSoA};

pub(crate) const FAST_MAX_ROWS: usize = 64;
pub(crate) const FAST_BOX_MAX_P: usize = 32;
pub(crate) const FAST_LD: usize = 64;
const STACK_CERT_MAX_D: usize = 32;

/// Reason the `f32` Dual Simplex loop exited.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum SimplexStopReason {
    EarlyNeg,
    EarlyFeas,
    OptimalOrLimit,
}

/// Reusable variable-major Tile-of-8 `f32` Dual Simplex state (`bt_var[j * stride + k] = (B^{-1})_{k, j}`).
/// Row `p` (`j = d - 1`) of `bt_var` is `y_b[0..d] = B^{-1} e_p`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChebDualSimplexState {
    pub(crate) p: usize,
    pub(crate) d: usize,
    pub(crate) stride: usize,
    pub(crate) basis: Vec<usize>,
    pub(crate) bt_var: AlignedVec<f32>,
    pub(crate) x: AlignedVec<f32>,
    pub(crate) u_buf: AlignedVec<f32>,
    pub(crate) lu_f32: Vec<f32>,
    pub(crate) perm_f32: Vec<usize>,
    pub(crate) sol_f32: Vec<f32>,
    pub(crate) b_vec_f32: Vec<f32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) in_basis_real: u64,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) skipped_real: u64,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) in_basis_box: u64,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) skipped_box: u64,
    pub(crate) best_obj: f32,
    pub(crate) pivots_since_refact: usize,
    pub(crate) stall_count: usize,
    pub(crate) iters: usize,
    pub(crate) refact_retried: bool,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) first_origin: bool,
}

impl ChebDualSimplexState {
    #[inline]
    pub(crate) fn prepare_dim(&mut self, p: usize) {
        let (d, stride) = (p + 1, (p + 8) & !7);
        (self.p, self.d, self.stride) = (p, d, stride);
        if self.basis.len() < d {
            self.basis.resize(d, 0);
        }
        if self.bt_var.len() < d * stride {
            self.bt_var.resize(d * stride, 0.0);
        }
        if self.x.len() < stride {
            self.x.resize(stride, 0.0);
        }
        if self.u_buf.len() < stride {
            self.u_buf.resize(stride, 0.0);
        }
    }

    /// Initialize explicit `HalfspaceSoA<f32>` unit-box corner basis for arbitrary `p >= 1`.
    #[inline]
    pub(crate) fn init_unit_box_soa(
        &mut self,
        soa: &mut HalfspaceSoA<f32>,
        p: usize,
        init_basis: &[usize],
    ) {
        self.prepare_dim(p);
        let (d, stride) = (self.d, self.stride);
        for k in 0..d {
            let r = init_basis[k];
            self.basis[k] = r;
            soa.active_mask[r] = 0;
        }
        self.bt_var[..d * stride].fill(0.0);
        self.bt_var[0] = 0.5;
        self.bt_var[1] = -0.5;
        self.bt_var[p * stride] = 0.5;
        self.bt_var[p * stride + 1] = 0.5;
        for j in 1..p {
            let off = j * stride;
            self.bt_var[off] = -0.5;
            self.bt_var[off + 1] = -0.5;
            self.bt_var[off + j + 1] = 1.0;
        }
        self.x[..stride].fill(0.0);
        for j in 0..d {
            let (off, mut s) = (j * stride, 0.0f32);
            for k in 0..d {
                let bk = soa.b[self.basis[k]];
                if bk != 0.0 {
                    s = fmadd_f32(self.bt_var[off + k], bk, s);
                }
            }
            self.x[j] = s;
        }
        self.in_basis_real = 0;
        self.skipped_real = 0;
        self.in_basis_box = 0;
        self.skipped_box = 0;
        self.best_obj = self.x[p];
        self.pivots_since_refact = 0;
        self.stall_count = 0;
        self.iters = 0;
        self.refact_retried = false;
        self.first_origin = false;
    }

    #[inline]
    pub(crate) fn y_b(&self) -> &[f32] {
        let off = self.p * self.stride;
        &self.bt_var[off..off + self.d]
    }
}

/// Reusable scratch buffers for zero-allocation `f32` Chebyshev LP solves.
#[derive(Clone, Debug, Default)]
pub struct ChebLpScratch {
    pub(crate) soa: HalfspaceSoA<f32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fast_a_cols: AlignedVec<f32>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fast_b: AlignedVec<f32>,
    pub(crate) kept_indices: Vec<usize>,
    pub(crate) kept_norms: Vec<f64>,
    pub(crate) kept_errs_norm: Vec<f64>,
    pub(crate) skipped: Vec<usize>,
    pub(crate) pos_box_tmp: Vec<usize>,
    pub(crate) neg_box_tmp: Vec<usize>,
    pub(crate) init_basis_tmp: Vec<usize>,
    pub(crate) simplex: ChebDualSimplexState,
    pub(crate) polish: BasisPolishScratch,
    /// Sparse Farkas certificate `(caller_row_idx, dual_weight)` populated on `Infeasible` exits.
    pub cert_rows: Vec<(u32, f64)>,
    /// Cumulative count of Chebyshev LP solves dispatched on this workspace.
    pub n_lp_calls: usize,
    /// Optional wall-clock deadline propagated to `f64` Dual Simplex fallback solves.
    pub(crate) deadline: Option<Instant>,
}

impl ChebLpScratch {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    #[inline]
    pub fn with_capacity(_max_rows: usize, _max_p: usize) -> Self {
        Self::new()
    }

    #[inline(always)]
    pub fn clear_cert(&mut self) {
        self.cert_rows.clear();
    }

    #[inline(always)]
    pub fn cert_slice(&self) -> &[(u32, f64)] {
        &self.cert_rows
    }

    /// Number of `f32` Dual Simplex pivots executed during the most recent LP solve.
    #[inline(always)]
    pub fn last_simplex_iters(&self) -> usize {
        self.simplex.iters
    }

    #[inline(always)]
    pub fn set_cert_single(&mut self, orig_row: usize, weight: f64) {
        self.cert_rows.clear();
        if weight.is_finite() && weight > 0.0 {
            self.cert_rows.push((orig_row as u32, weight));
        }
    }

    #[inline(always)]
    pub fn set_cert_from_basis(&mut self, basis: &[usize], y_unit: &[f64], n_kept: usize) {
        write_cert_from_basis(
            &mut self.cert_rows,
            basis,
            y_unit,
            &self.kept_indices,
            &self.kept_norms,
            n_kept,
        );
    }

    #[inline(always)]
    fn set_cert_from_simplex(&mut self, y_unit: &[f64], n_kept: usize) {
        let d = self.simplex.d;
        write_cert_from_basis(
            &mut self.cert_rows,
            &self.simplex.basis[..d],
            y_unit,
            &self.kept_indices,
            &self.kept_norms,
            n_kept,
        );
    }
}

#[inline(always)]
pub(crate) fn write_cert_from_basis(
    cert_rows: &mut Vec<(u32, f64)>,
    basis: &[usize],
    y_unit: &[f64],
    kept_indices: &[usize],
    kept_norms: &[f64],
    n_kept: usize,
) {
    cert_rows.clear();
    for bi in 0..basis.len().min(y_unit.len()) {
        let (br, yv) = (basis[bi], y_unit[bi]);
        if br < n_kept && yv.is_finite() && yv > 0.0 {
            let w = yv / kept_norms[br];
            if w.is_finite() && w > 0.0 {
                cert_rows.push((kept_indices[br] as u32, w));
            }
        }
    }
}

thread_local! {
    static TLS_CHEB_SCRATCH: RefCell<ChebLpScratch> = RefCell::new(ChebLpScratch::new());
}

/// Thread-local convenience wrapper around [`solve_chebyshev_ball_lp_fast`].
#[inline]
pub fn solve_chebyshev_ball_lp_f32(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    r_cut: f64,
) -> ChebLpResult {
    TLS_CHEB_SCRATCH.with(|cell| {
        solve_chebyshev_ball_lp_fast(
            &mut cell.borrow_mut(),
            a_rows,
            b_rhs,
            row_err_norm,
            q,
            p,
            include_unit_box,
            r_cut,
        )
    })
}

/// Solve the normalized Chebyshev ball LP reusing `scratch` with default options.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_fast(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    r_cut: f64,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_fast_opts(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        include_unit_box,
        false,
        false,
        r_cut,
    )
}

/// Solve the normalized Chebyshev ball LP with caller hints (`unit_rows`, `allow_lb`, `r_cut`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_fast_opts(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_fast_inner(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        include_unit_box,
        false,
        unit_rows,
        allow_lb,
        r_cut,
        None,
    )
}

/// Solve the normalized Chebyshev ball LP with caller hints and optional warm-start basis I/O
/// (`warm_basis_io` has length `p + 1`: valid caller row indices on input, overwritten with
/// terminal caller row indices on certified simplex exit or `WARM_BASIS_INVALID` on early/cold exit).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_fast_opts_warm(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
    warm_basis_io: Option<&mut [u32]>,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_fast_inner(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        include_unit_box,
        false,
        unit_rows,
        allow_lb,
        r_cut,
        warm_basis_io,
    )
}

/// Solve the normalized Chebyshev ball LP when `a_rows[(q - 2*p)*p..q*p]` are known trailing unit-box rows.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_fast_trailing_box(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_fast_inner(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        false,
        true,
        unit_rows,
        allow_lb,
        r_cut,
        None,
    )
}

/// Solve the normalized Chebyshev ball LP with known trailing unit-box rows and optional warm-start basis I/O.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_fast_trailing_box_warm(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
    warm_basis_io: Option<&mut [u32]>,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_fast_inner(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        false,
        true,
        unit_rows,
        allow_lb,
        r_cut,
        warm_basis_io,
    )
}

#[inline]
fn write_normalized_f32_row(
    soa: &mut HalfspaceSoA<f32>,
    row: &[f64],
    b_val: f64,
    inv_n: f64,
    p: usize,
    idx_pos: usize,
) -> Option<(usize, usize, f64)> {
    let q_pad = soa.q_pad;
    let (mut nnz, mut last_j, mut last_v) = (0usize, 0usize, 0.0f64);
    for j in 0..p {
        let vj = row[j] * inv_n;
        let vf = vj as f32;
        if !vf.is_finite() {
            return None;
        }
        soa.a_cols[j * q_pad + idx_pos] = vf;
        if vj != 0.0 {
            nnz += 1;
            last_j = j;
            last_v = vj;
        }
    }
    let bf = (b_val * inv_n) as f32;
    if !bf.is_finite() {
        return None;
    }
    soa.a_cols[p * q_pad + idx_pos] = 1.0;
    soa.b[idx_pos] = bf;
    soa.norm_inv[idx_pos] = 1.0;
    soa.src_idx[idx_pos] = idx_pos as u32;
    soa.active_mask[idx_pos] = 1;
    Some((nnz, last_j, last_v))
}

#[allow(clippy::too_many_arguments)]
fn solve_chebyshev_ball_lp_fast_inner(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    known_trailing_unit_box: bool,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
    mut warm_basis_io: Option<&mut [u32]>,
) -> ChebLpResult {
    assert_eq!(a_rows.len(), q * p);
    assert_eq!(b_rhs.len(), q);
    if let Some(errs) = row_err_norm {
        assert_eq!(errs.len(), q);
    }
    scratch.clear_cert();
    scratch.n_lp_calls += 1;
    if p == 1 {
        invalidate_warm_basis_io(&mut warm_basis_io);
        return solve_cheb_1d_f64_with_cert(
            a_rows,
            b_rhs,
            row_err_norm,
            q,
            include_unit_box,
            true,
            Some(&mut scratch.cert_rows),
        );
    }

    let (q_eff, eff_unit_box) = if include_unit_box {
        (q, true)
    } else if known_trailing_unit_box && q >= 2 * p {
        debug_assert!(has_trailing_unit_box_rows(
            a_rows,
            b_rhs,
            row_err_norm,
            q,
            p
        ));
        (q - 2 * p, true)
    } else if has_trailing_unit_box_rows(a_rows, b_rhs, row_err_norm, q, p) {
        (q - 2 * p, true)
    } else {
        (q, false)
    };

    let d = p + 1;
    let total_cap = q_eff + if eff_unit_box { 2 * p } else { 0 };
    let fallback_f64 = |sc: &mut ChebLpScratch, wb: &mut Option<&mut [u32]>| {
        invalidate_warm_basis_io(wb);
        solve_chebyshev_ball_lp_with_cert_deadline(
            a_rows,
            b_rhs,
            row_err_norm,
            q,
            p,
            include_unit_box,
            Some(&mut sc.cert_rows),
            Some(r_cut),
            sc.deadline,
        )
    };
    if p == 0 || total_cap < d {
        return fallback_f64(scratch, &mut warm_basis_io);
    }

    let (a_eff, b_eff, err_eff) = (
        &a_rows[..q_eff * p],
        &b_rhs[..q_eff],
        row_err_norm.map(|e| &e[..q_eff]),
    );

    // Fast path 1 (AVX2): Single-pass SIMD load + implicit-box Tile-of-8 Simplex + Stage-1 cert (`2 <= p <= 32, q_eff <= 64`).
    #[cfg(target_arch = "x86_64")]
    if eff_unit_box
        && q_eff <= FAST_MAX_ROWS
        && (2..=FAST_BOX_MAX_P).contains(&p)
        && CpuTier::active() >= CpuTier::Avx2Fma
    {
        match unsafe {
            crate::lp_f32_avx2::solve_cheb_unit_box_fast_avx2(
                scratch,
                a_eff,
                b_eff,
                err_eff,
                q_eff,
                p,
                q,
                include_unit_box,
                unit_rows,
                allow_lb,
                r_cut,
                warm_basis_io.as_deref_mut(),
            )
        } {
            crate::lp_f32_avx2::FastBoxAvx2Out::Terminal(res) => return res,
            crate::lp_f32_avx2::FastBoxAvx2Out::NeedStage2 { n_kept } => {
                let ctx = CertCtx {
                    a_rows: a_eff,
                    b_rhs: b_eff,
                    n_kept,
                    q_eff,
                    p,
                    include_unit_box: true,
                    orig_include_unit_box: include_unit_box,
                    all_unit_norms: false,
                    allow_lb,
                    r_cut,
                };
                if let Some(res) = certify_simplex_stage2_3(&ctx, scratch) {
                    if let Some(io) = warm_basis_io {
                        export_internal_basis_to_caller(
                            &scratch.simplex.basis[..d],
                            &scratch.kept_indices,
                            n_kept,
                            q_eff,
                            p,
                            true,
                            io,
                        );
                    }
                    return res;
                }
                return fallback_f64(scratch, &mut warm_basis_io);
            }
            crate::lp_f32_avx2::FastBoxAvx2Out::Fallback => {
                return fallback_f64(scratch, &mut warm_basis_io)
            }
        }
    }

    // General row screening + `HalfspaceSoA<f32>` load (arbitrary `p >= 2`, arbitrary `q_eff`).
    scratch.soa.prepare_warm(total_cap, d);
    scratch.kept_indices.clear();
    scratch.kept_norms.clear();
    scratch.kept_errs_norm.clear();
    scratch.pos_box_tmp.clear();
    scratch.pos_box_tmp.resize(p, usize::MAX);
    scratch.neg_box_tmp.clear();
    scratch.neg_box_tmp.resize(p, usize::MAX);

    let (mut max_err, mut all_unit_norms) = (0.0f64, true);
    let box_screen = if eff_unit_box {
        BoxScreen::InfeasAndRedundant
    } else {
        BoxScreen::None
    };
    for i in 0..q_eff {
        let (row, b_val, err_opt) = (&a_eff[i * p..(i + 1) * p], b_eff[i], err_eff.map(|e| e[i]));
        let norm = match classify_cheb_row_f64(row, b_val, err_opt, i, q, p, unit_rows, box_screen)
        {
            RowClass::Keep { norm } => norm,
            RowClass::Redundant => continue,
            RowClass::Terminal { res, cert_weight } => {
                invalidate_warm_basis_io(&mut warm_basis_io);
                if res.status == ChebStatus::Infeasible {
                    scratch.set_cert_single(i, cert_weight);
                }
                return res;
            }
        };
        if norm != 1.0 {
            all_unit_norms = false;
        }
        let (idx_pos, inv_n, ei_pos) = (
            scratch.kept_indices.len(),
            1.0 / norm,
            err_opt.map_or(0.0, |e| e.max(0.0)),
        );
        let Some((nnz, last_j, last_v)) =
            write_normalized_f32_row(&mut scratch.soa, row, b_val, inv_n, p, idx_pos)
        else {
            return fallback_f64(scratch, &mut warm_basis_io);
        };
        max_err = max_err.max(ei_pos);
        scratch.kept_indices.push(i);
        scratch.kept_norms.push(norm);
        scratch.kept_errs_norm.push(ei_pos);
        if !eff_unit_box && nnz == 1 && (b_val * inv_n - 1.0).abs() <= 1e-6 {
            if (last_v - 1.0).abs() <= 1e-14 && scratch.pos_box_tmp[last_j] == usize::MAX {
                scratch.pos_box_tmp[last_j] = idx_pos;
            } else if (last_v + 1.0).abs() <= 1e-14 && scratch.neg_box_tmp[last_j] == usize::MAX {
                scratch.neg_box_tmp[last_j] = idx_pos;
            }
        }
    }

    let n_kept = scratch.kept_indices.len();
    let early_stop_r = -((2.0 * max_err) as f32 + 2e-6_f32);
    let feas_stop_r = if allow_lb {
        ((r_cut.max(1e-7) + 2.0 * max_err) as f32) + 5e-5_f32
    } else {
        f32::INFINITY
    };
    let ctx = CertCtx {
        a_rows: a_eff,
        b_rhs: b_eff,
        n_kept,
        q_eff,
        p,
        include_unit_box: eff_unit_box,
        orig_include_unit_box: include_unit_box,
        all_unit_norms,
        allow_lb,
        r_cut,
    };

    // Fast path 2 (AVX2): Post-prune `n_kept <= 64`, `2 <= p <= 32`, implicit unit box.
    #[cfg(target_arch = "x86_64")]
    if eff_unit_box
        && n_kept <= FAST_MAX_ROWS
        && (2..=FAST_BOX_MAX_P).contains(&p)
        && CpuTier::active() >= CpuTier::Avx2Fma
    {
        let mut mapped_warm = [0usize; PACKED_CHEB_BASIS_MAX_D];
        let warm_in_opt = if n_kept > 0 {
            match warm_basis_io.as_deref() {
                Some(io)
                    if io.len() == d
                        && io[0] != WARM_BASIS_INVALID
                        && map_warm_basis_to_internal(
                            &scratch.kept_indices,
                            n_kept,
                            q_eff,
                            p,
                            true,
                            io,
                            &mut mapped_warm[..d],
                        ) =>
                {
                    Some(&mapped_warm[..d])
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(stop) = unsafe {
            crate::lp_f32_avx2::solve_from_kept_soa_avx2(
                scratch,
                n_kept,
                p,
                early_stop_r,
                feas_stop_r,
                warm_in_opt,
            )
        } {
            if let Some(res) = certify_simplex_full(&ctx, scratch, stop) {
                if let Some(io) = warm_basis_io {
                    export_internal_basis_to_caller(
                        &scratch.simplex.basis[..d],
                        &scratch.kept_indices,
                        n_kept,
                        q_eff,
                        p,
                        true,
                        io,
                    );
                }
                return res;
            }
            if let Some((ne, nf)) = relax_early_bounds(stop, early_stop_r, feas_stop_r) {
                if let Some(stop2) = unsafe {
                    crate::lp_f32_avx2::resume_box_simplex_avx2(scratch, n_kept, p, ne, nf)
                } {
                    if let Some(res2) = certify_simplex_full(&ctx, scratch, stop2) {
                        if let Some(io) = warm_basis_io {
                            export_internal_basis_to_caller(
                                &scratch.simplex.basis[..d],
                                &scratch.kept_indices,
                                n_kept,
                                q_eff,
                                p,
                                true,
                                io,
                            );
                        }
                        return res2;
                    }
                }
            }
        }
        return fallback_f64(scratch, &mut warm_basis_io);
    }

    // General path (`n_kept > 64`, non-box, `p > 32`, or scalar tier): variable-major SoA engine.
    match solve_cheb_f32_soa(
        &ctx,
        scratch,
        early_stop_r,
        feas_stop_r,
        warm_basis_io.as_deref_mut(),
    ) {
        Some(res) => res,
        None => fallback_f64(scratch, &mut warm_basis_io),
    }
}

fn solve_cheb_f32_soa(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    early_stop_r: f32,
    feas_stop_r: f32,
    warm_basis_io: Option<&mut [u32]>,
) -> Option<ChebLpResult> {
    let (n_kept, q_eff, p, eff_unit_box) = (ctx.n_kept, ctx.q_eff, ctx.p, ctx.include_unit_box);
    let d = p + 1;
    let total_rows = n_kept + if eff_unit_box { 2 * p } else { 0 };
    if total_rows < d {
        return None;
    }
    scratch.soa.q = total_rows;
    let q_pad = scratch.soa.q_pad;
    if eff_unit_box {
        for k in 0..p {
            scratch.soa.a_cols[k * q_pad + n_kept..k * q_pad + total_rows].fill(0.0);
        }
        for j in 0..p {
            let (r_pos, r_neg) = (n_kept + 2 * j, n_kept + 2 * j + 1);
            scratch.soa.a_cols[j * q_pad + r_pos] = 1.0;
            scratch.soa.a_cols[j * q_pad + r_neg] = -1.0;
            for r in [r_pos, r_neg] {
                scratch.soa.a_cols[p * q_pad + r] = 1.0;
                scratch.soa.b[r] = 1.0;
                scratch.soa.norm_inv[r] = 1.0;
                scratch.soa.src_idx[r] = r as u32;
                scratch.soa.active_mask[r] = 1;
            }
            scratch.pos_box_tmp[j] = r_pos;
            scratch.neg_box_tmp[j] = r_neg;
        }
    }
    scratch.soa.seal_tail();
    scratch.soa.debug_assert_padding_invariants();
    if scratch.pos_box_tmp.contains(&usize::MAX) || scratch.neg_box_tmp.contains(&usize::MAX) {
        return None;
    }

    let mut warm_ok = false;
    if let Some(io) = warm_basis_io.as_deref() {
        if io.len() == d && io[0] != WARM_BASIS_INVALID {
            scratch.init_basis_tmp.resize(d, 0);
            if map_warm_basis_to_internal(
                &scratch.kept_indices,
                n_kept,
                q_eff,
                p,
                eff_unit_box,
                io,
                &mut scratch.init_basis_tmp[..d],
            ) {
                warm_ok = try_init_warm_basis_soa_f32::<ScalarCertOps>(
                    &mut scratch.soa,
                    p,
                    &scratch.pos_box_tmp,
                    &scratch.neg_box_tmp,
                    &scratch.init_basis_tmp[..d],
                    &mut scratch.simplex,
                );
            }
        }
    }
    if !warm_ok {
        scratch.init_basis_tmp.clear();
        scratch.init_basis_tmp.push(scratch.pos_box_tmp[0]);
        scratch.init_basis_tmp.push(scratch.neg_box_tmp[0]);
        scratch
            .init_basis_tmp
            .extend_from_slice(&scratch.pos_box_tmp[1..p]);
        scratch
            .simplex
            .init_unit_box_soa(&mut scratch.soa, p, &scratch.init_basis_tmp);
    }

    let eff_early = if warm_ok && scratch.simplex.x[p] < -1e-4_f32 && early_stop_r < -1e-4_f32 {
        -1e-4_f32
    } else {
        early_stop_r
    };
    let res = solve_and_certify_soa(ctx, scratch, eff_early, feas_stop_r)?;
    if let Some(io) = warm_basis_io {
        export_internal_basis_to_caller(
            &scratch.simplex.basis[..d],
            &scratch.kept_indices,
            n_kept,
            q_eff,
            p,
            eff_unit_box,
            io,
        );
    }
    Some(res)
}

#[inline]
fn relax_early_bounds(
    stop: SimplexStopReason,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<(f32, f32)> {
    match stop {
        SimplexStopReason::EarlyNeg => Some((f32::NEG_INFINITY, feas_stop_r)),
        SimplexStopReason::EarlyFeas => Some((early_stop_r, f32::INFINITY)),
        SimplexStopReason::OptimalOrLimit => None,
    }
}

fn solve_and_certify_soa(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<ChebLpResult> {
    let stop = run_cheb_dual_simplex_soa(scratch, early_stop_r, feas_stop_r)?;
    if let Some(res) = certify_simplex_full(ctx, scratch, stop) {
        return Some(res);
    }
    let (ne, nf) = relax_early_bounds(stop, early_stop_r, feas_stop_r)?;
    let stop2 = run_cheb_dual_simplex_soa(scratch, ne, nf)?;
    certify_simplex_full(ctx, scratch, stop2)
}

// ---------------------------------------------------------------------------
// Unified `f64` Primal-Dual Certifier (Single Source of Truth for AVX2 & Scalar)
// ---------------------------------------------------------------------------

/// Immutable problem context shared across Stage-0/1/2/3 `f64` certification.
#[derive(Copy, Clone)]
pub(crate) struct CertCtx<'a> {
    pub(crate) a_rows: &'a [f64],
    pub(crate) b_rhs: &'a [f64],
    pub(crate) n_kept: usize,
    pub(crate) q_eff: usize,
    pub(crate) p: usize,
    pub(crate) include_unit_box: bool,
    pub(crate) orig_include_unit_box: bool,
    pub(crate) all_unit_norms: bool,
    pub(crate) allow_lb: bool,
    pub(crate) r_cut: f64,
}

impl<'a> CertCtx<'a> {
    #[inline(always)]
    fn eval_r_lower_exact(&self, scratch: &ChebLpScratch, center: &[f64]) -> (f64, f64) {
        compute_r_lower_64_pair(
            self.a_rows,
            self.b_rhs,
            &scratch.kept_indices,
            &scratch.kept_norms,
            &scratch.kept_errs_norm,
            self.p,
            self.include_unit_box,
            center,
            self.r_cut,
            true,
        )
    }

    #[inline(always)]
    fn eval_r_upper_simplex(&self, scratch: &mut ChebLpScratch, y: &[f64]) -> (f64, f64) {
        let d = self.p + 1;
        eval_basis_r_upper_ws(
            &mut scratch.polish,
            self.a_rows,
            self.b_rhs,
            &scratch.kept_indices,
            &scratch.kept_norms,
            &scratch.kept_errs_norm,
            self.n_kept,
            self.p,
            self.include_unit_box,
            &scratch.simplex.basis[..d],
            y,
        )
    }

    #[inline(always)]
    fn try_accept(
        &self,
        r_lower: f64,
        r_nom_lo: f64,
        r_upper: f64,
        sum_err: f64,
        center: &[f64],
        basis: &[usize],
        kept_indices: &[usize],
        iterations: usize,
    ) -> Option<ChebLpResult> {
        if !r_lower.is_finite() || !r_nom_lo.is_finite() {
            return None;
        }
        let r_nom_ub = (r_upper - sum_err).max(r_nom_lo);
        let eps_target = 1e-9_f64.min(1e-2 * self.r_cut.max(0.0));
        let sub_cut_ok = if self.r_cut > 0.0 {
            r_upper < self.r_cut - eps_target
        } else {
            r_upper <= 1e-11
        };
        let cert_zero_or_sub = r_lower <= 0.0
            && sub_cut_ok
            && ((r_nom_ub - r_nom_lo.min(0.0)) <= 1e-11
                || (self.r_cut > 0.0 && r_upper <= 1e-9 && r_nom_ub >= 0.0));
        let cert_thin = r_lower > 0.0 && r_upper < self.r_cut - eps_target;
        let cert_lb =
            self.allow_lb && r_lower >= self.r_cut.max(1e-7) + eps_target && r_nom_lo >= 0.0;
        let cert_region = r_lower >= self.r_cut + eps_target
            && r_upper.is_finite()
            && r_nom_lo >= 0.0
            && (r_nom_ub - r_nom_lo) <= 5e-7 * (1.0 + r_nom_lo.abs());
        let cert_exact_opt = r_upper.is_finite() && (r_nom_ub - r_nom_lo) <= 1e-11;
        if !(cert_zero_or_sub || cert_thin || cert_lb || cert_region || cert_exact_opt) {
            return None;
        }
        let out_center = if cert_zero_or_sub && self.r_cut > 0.0 {
            CenterVec::new()
        } else {
            CenterVec::from_slice(center)
        };
        let in_cut_gray = self.r_cut > 0.0
            && r_lower < self.r_cut + eps_target
            && r_upper >= self.r_cut - eps_target;
        let in_zero_gray = r_lower <= 0.0 && r_upper > 1e-9;
        let radius_out = if cert_lb && !r_upper.is_finite() {
            r_nom_lo
        } else {
            r_nom_lo.min(r_upper)
        };
        let active_rows = if (in_cut_gray || in_zero_gray)
            && !self.orig_include_unit_box
            && (r_upper - radius_out) > 1e-8
        {
            let mut ar = Vec::with_capacity(basis.len());
            for &br in basis {
                ar.push(if br < self.n_kept {
                    kept_indices[br]
                } else {
                    self.q_eff + (br - self.n_kept)
                });
            }
            ar
        } else {
            Vec::new()
        };
        Some(ChebLpResult {
            status: ChebStatus::Optimal,
            center: out_center,
            radius: radius_out,
            r_lower_64: r_lower,
            r_upper_64: r_upper.min(f64::INFINITY),
            dual_y: Vec::new(),
            active_rows,
            iterations,
        })
    }
}

/// Backend hooks for unified Stage-0/1 certification and `f32` LU refactorization without closures.
///
/// # Safety
/// Hardware-FMA / AVX2 implementations may only be instantiated inside a caller annotated with
/// the matching `#[target_feature]`.
pub(crate) unsafe trait CertOps {
    const HAS_FAST_UNIT_AOS: bool;
    fn fma32(a: f32, b: f32, c: f32) -> f32;
    fn fma64(a: f64, b: f64, c: f64) -> f64;
    fn factor_and_invert_bt_var_raw(st: &mut ChebDualSimplexState) -> bool;
    fn try_repair_1step_box(
        st: &mut ChebDualSimplexState,
        slot: usize,
        n_kept_implicit: usize,
        pos_box: &[usize],
        neg_box: &[usize],
        soa_b: Option<&[f32]>,
    ) -> bool;
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_r_lower_unit_fast(
        a_rows: &[f64],
        b_rhs: &[f64],
        kept_indices: &[usize],
        kept_errs_norm: &[f64],
        n_kept: usize,
        p: usize,
        center: &[f64],
        early_abort_neg: bool,
    ) -> (f64, f64);

    #[inline(always)]
    unsafe fn bt_var_dual_add(
        bt_var: &[f32],
        stride: usize,
        d: usize,
        ry: &[f64],
        y_out: &mut [f64],
    ) {
        for j in 0..d {
            let (rj, off) = (*ry.get_unchecked(j), j * stride);
            for col in 0..d {
                let yc = y_out.get_unchecked_mut(col);
                *yc = Self::fma64(*bt_var.get_unchecked(off + col) as f64, rj, *yc);
            }
        }
    }

    #[inline(always)]
    unsafe fn bt_var_primal_add(
        bt_var: &[f32],
        stride: usize,
        d: usize,
        rx: &[f64],
        x_in: &[f64],
        x_out: &mut [f64],
    ) {
        for j in 0..d {
            let (off, mut s) = (j * stride, *x_in.get_unchecked(j));
            for col in 0..d {
                s = Self::fma64(
                    *bt_var.get_unchecked(off + col) as f64,
                    *rx.get_unchecked(col),
                    s,
                );
            }
            *x_out.get_unchecked_mut(j) = s;
        }
    }
}

pub(crate) struct ScalarCertOps;

unsafe impl CertOps for ScalarCertOps {
    const HAS_FAST_UNIT_AOS: bool = false;
    #[inline(always)]
    fn fma32(a: f32, b: f32, c: f32) -> f32 {
        fmadd_f32(a, b, c)
    }
    #[inline(always)]
    fn fma64(a: f64, b: f64, c: f64) -> f64 {
        fmadd(a, b, c)
    }
    #[inline(always)]
    fn factor_and_invert_bt_var_raw(st: &mut ChebDualSimplexState) -> bool {
        factor_and_invert_bt_var_raw_scalar(st)
    }
    #[inline(always)]
    fn try_repair_1step_box(
        st: &mut ChebDualSimplexState,
        slot: usize,
        n_kept_implicit: usize,
        pos_box: &[usize],
        neg_box: &[usize],
        soa_b: Option<&[f32]>,
    ) -> bool {
        try_repair_1step_box_scalar(st, slot, n_kept_implicit, pos_box, neg_box, soa_b)
    }
    #[inline(always)]
    unsafe fn eval_r_lower_unit_fast(
        _: &[f64],
        _: &[f64],
        _: &[usize],
        _: &[f64],
        _: usize,
        _: usize,
        _: &[f64],
        _: bool,
    ) -> (f64, f64) {
        (f64::NEG_INFINITY, f64::NEG_INFINITY)
    }
}

#[inline(always)]
fn clamp_norm_y_slice(raw_y: &[f64], out_y: &mut [f64], d: usize) -> bool {
    let mut s_y = 0.0f64;
    for k in 0..d {
        let v = raw_y[k];
        if !v.is_finite() || v < -5e-3 {
            return false;
        }
        let vp = v.max(0.0);
        out_y[k] = vp;
        s_y += vp;
    }
    if !s_y.is_finite() || !(s_y > 1e-6) || (s_y - 1.0).abs() > 0.1 {
        return false;
    }
    let inv_s = 1.0 / s_y;
    for k in 0..d {
        out_y[k] *= inv_s;
    }
    true
}

/// Fast weak-duality upper bound for unit-norm rows + implicit unit box (`p <= CAP_P`, fail-closed).
/// Uses runtime `p` and `d = p + 1` in error bounds (never `CAP_P`).
#[inline(always)]
unsafe fn eval_r_upper_unit_box_fast<O: CertOps, const CAP_P: usize>(
    ctx: &CertCtx<'_>,
    scratch: &ChebLpScratch,
    y_pos: &[f64],
) -> (f64, f64) {
    let (p, d, n_kept) = (ctx.p, ctx.p + 1, ctx.n_kept);
    let (mut s_y, mut sum_yb, mut abs_yb, mut sum_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut g, mut g_abs) = ([0.0f64; CAP_P], [0.0f64; CAP_P]);
    let (a_ptr, b_ptr) = (ctx.a_rows.as_ptr(), ctx.b_rhs.as_ptr());
    let (bas_ptr, ki_ptr, ke_ptr) = (
        scratch.simplex.basis.as_ptr(),
        scratch.kept_indices.as_ptr(),
        scratch.kept_errs_norm.as_ptr(),
    );

    for k in 0..d {
        let yk = *y_pos.get_unchecked(k);
        if !yk.is_finite() {
            return (f64::INFINITY, 0.0);
        }
        if yk <= 0.0 {
            continue;
        }
        s_y += yk;
        let r_idx = *bas_ptr.add(k);
        if r_idx < n_kept {
            let orig_i = *ki_ptr.add(r_idx);
            let rp = a_ptr.add(orig_i * p);
            let (bk, ek) = (*b_ptr.add(orig_i), *ke_ptr.add(r_idx));
            sum_yb = O::fma64(yk, bk, sum_yb);
            abs_yb = O::fma64(yk, bk.abs(), abs_yb);
            sum_err = O::fma64(yk, ek, sum_err);
            for j in 0..p {
                let a_kj = *rp.add(j);
                let gj = g.get_unchecked_mut(j);
                *gj = O::fma64(yk, a_kj, *gj);
                let gaj = g_abs.get_unchecked_mut(j);
                *gaj = O::fma64(yk, a_kj.abs(), *gaj);
            }
        } else {
            let (box_off, dim) = (r_idx - n_kept, (r_idx - n_kept) >> 1);
            if dim >= p {
                return (f64::INFINITY, 0.0);
            }
            sum_yb += yk;
            abs_yb += yk;
            *g.get_unchecked_mut(dim) += if (box_off & 1) == 0 { yk } else { -yk };
            *g_abs.get_unchecked_mut(dim) += yk;
        }
    }
    if !s_y.is_finite() || s_y <= 1e-15 {
        return (f64::INFINITY, 0.0);
    }
    let (inv_s, mut g_l1, mut g_abs_sum) = (1.0 / s_y, 0.0f64, 0.0f64);
    for j in 0..p {
        g_l1 += (*g.get_unchecked(j)).abs();
        g_abs_sum += *g_abs.get_unchecked(j);
    }
    if !(sum_yb.is_finite()
        && abs_yb.is_finite()
        && sum_err.is_finite()
        && g_l1.is_finite()
        && g_abs_sum.is_finite())
    {
        return (f64::INFINITY, 0.0);
    }
    let (yb_n, g_l1_n, sum_err_n) = (sum_yb * inv_s, g_l1 * inv_s, sum_err * inv_s);
    let mag_n = (abs_yb + g_l1 + g_abs_sum + sum_err) * inv_s + 1.0;
    let raw_up = yb_n + g_l1_n + sum_err_n + ((p + 2 * d + 16) as f64) * 1.15e-16 * mag_n + 1e-300;
    let r_up = raw_up + ((d + 4) as f64) * 1.15e-16 * raw_up.abs();
    if mag_n.is_finite() && r_up.is_finite() && sum_err_n.is_finite() {
        (r_up, sum_err_n)
    } else {
        (f64::INFINITY, 0.0)
    }
}

#[inline(always)]
unsafe fn refine_dual_step_bt_var<O: CertOps>(
    ctx: &CertCtx<'_>,
    scratch: &ChebLpScratch,
    y_in: &[f64],
    ry: &mut [f64],
    y_out: &mut [f64],
) -> bool {
    let (p, d, n_kept, stride) = (ctx.p, ctx.p + 1, ctx.n_kept, scratch.simplex.stride);
    let (a_ptr, bas_ptr, ki_ptr, kn_ptr) = (
        ctx.a_rows.as_ptr(),
        scratch.simplex.basis.as_ptr(),
        scratch.kept_indices.as_ptr(),
        scratch.kept_norms.as_ptr(),
    );
    for j in 0..p {
        *ry.get_unchecked_mut(j) = 0.0;
    }
    *ry.get_unchecked_mut(p) = 1.0;
    for col in 0..d {
        let yc = *y_in.get_unchecked(col);
        *ry.get_unchecked_mut(p) = O::fma64(-1.0, yc, *ry.get_unchecked(p));
        let r_idx = *bas_ptr.add(col);
        if r_idx < n_kept {
            let orig_i = *ki_ptr.add(r_idx);
            let scale = if ctx.all_unit_norms {
                yc
            } else {
                yc / *kn_ptr.add(r_idx)
            };
            let rp = a_ptr.add(orig_i * p);
            for j in 0..p {
                let rj = ry.get_unchecked_mut(j);
                *rj = O::fma64(-*rp.add(j), scale, *rj);
            }
        } else if ctx.include_unit_box {
            let (box_off, dim) = (r_idx - n_kept, (r_idx - n_kept) >> 1);
            if dim >= p {
                return false;
            }
            *ry.get_unchecked_mut(dim) += if (box_off & 1) == 0 { -yc } else { yc };
        } else {
            return false;
        }
    }
    y_out[..d].copy_from_slice(&y_in[..d]);
    O::bt_var_dual_add(&scratch.simplex.bt_var, stride, d, ry, y_out);
    true
}

#[inline(always)]
unsafe fn refine_primal_step_bt_var<O: CertOps>(
    ctx: &CertCtx<'_>,
    scratch: &ChebLpScratch,
    x_in: &[f64],
    rx: &mut [f64],
    x_out: &mut [f64],
) -> bool {
    let (p, d, n_kept, stride) = (ctx.p, ctx.p + 1, ctx.n_kept, scratch.simplex.stride);
    let (a_ptr, b_ptr, bas_ptr, ki_ptr, kn_ptr) = (
        ctx.a_rows.as_ptr(),
        ctx.b_rhs.as_ptr(),
        scratch.simplex.basis.as_ptr(),
        scratch.kept_indices.as_ptr(),
        scratch.kept_norms.as_ptr(),
    );
    let xp = *x_in.get_unchecked(p);
    for col in 0..d {
        let r_idx = *bas_ptr.add(col);
        if r_idx < n_kept {
            let orig_i = *ki_ptr.add(r_idx);
            let inv_n = if ctx.all_unit_norms {
                1.0
            } else {
                1.0 / *kn_ptr.add(r_idx)
            };
            let rp = a_ptr.add(orig_i * p);
            let mut s = *b_ptr.add(orig_i) * inv_n - xp;
            for j in 0..p {
                s = O::fma64(-(*rp.add(j) * inv_n), *x_in.get_unchecked(j), s);
            }
            *rx.get_unchecked_mut(col) = s;
        } else if ctx.include_unit_box {
            let (box_off, dim) = (r_idx - n_kept, (r_idx - n_kept) >> 1);
            if dim >= p {
                return false;
            }
            let xd = *x_in.get_unchecked(dim);
            *rx.get_unchecked_mut(col) = if (box_off & 1) == 0 {
                1.0 - xd - xp
            } else {
                1.0 + xd - xp
            };
        } else {
            return false;
        }
    }
    O::bt_var_primal_add(&scratch.simplex.bt_var, stride, d, rx, x_in, x_out);
    true
}

#[inline(always)]
unsafe fn eval_r_upper_stage1<O: CertOps, const CAP_P: usize>(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    y_cand: &[f64],
    use_fast_aos: bool,
    escalate_near_zero: bool,
) -> (f64, f64) {
    let (mut r_ub, mut sum_err) = if use_fast_aos {
        eval_r_upper_unit_box_fast::<O, CAP_P>(ctx, scratch, y_cand)
    } else {
        ctx.eval_r_upper_simplex(scratch, y_cand)
    };
    if use_fast_aos && escalate_near_zero && (0.0..=1e-13).contains(&r_ub) {
        (r_ub, sum_err) = ctx.eval_r_upper_simplex(scratch, y_cand);
    }
    (r_ub, sum_err)
}

/// Unified Stage-0 (`allow_lb`) and Stage-1 (`O(d^2)` variable-major `bt_var` refinement) certifier.
/// Dispatches compact `CAP_D = 9` stack frames for `p <= 8` (`0 memset`), `CAP_D = 32` for `p <= 31`,
/// and heap slices for `p >= 32`. Zero closures for clean `#[target_feature]` inlining.
#[inline(always)]
pub(crate) unsafe fn certify_simplex_stage0_stage1<O: CertOps>(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    stop: SimplexStopReason,
) -> Option<ChebLpResult> {
    let d = ctx.p + 1;
    if d <= 9 {
        certify_simplex_stage0_stage1_cap::<O, 9, 8>(ctx, scratch, stop)
    } else if d <= STACK_CERT_MAX_D {
        certify_simplex_stage0_stage1_cap::<O, STACK_CERT_MAX_D, FAST_BOX_MAX_P>(ctx, scratch, stop)
    } else {
        certify_simplex_stage0_stage1_cap::<O, 0, FAST_BOX_MAX_P>(ctx, scratch, stop)
    }
}

#[inline(always)]
unsafe fn certify_simplex_stage0_stage1_cap<O: CertOps, const CAP_D: usize, const CAP_P: usize>(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    stop: SimplexStopReason,
) -> Option<ChebLpResult> {
    let (p, d, stride, iters) = (
        ctx.p,
        ctx.p + 1,
        scratch.simplex.stride,
        scratch.simplex.iters,
    );
    let x_r = scratch.simplex.x[p];
    let use_fast_aos =
        O::HAS_FAST_UNIT_AOS && ctx.all_unit_norms && ctx.include_unit_box && p <= CAP_P;
    let eps_target = 1e-9_f64.min(1e-2 * ctx.r_cut.max(0.0));

    // Stage 0: Direct primal lower-bound certification from `f32` center when `allow_lb`
    // (allocated lazily before Stage-1 `work_s` so early Stage-0 exits zero only `p` doubles).
    if ctx.allow_lb && stop != SimplexStopReason::EarlyNeg && x_r > (ctx.r_cut.max(1e-7) as f32) {
        let mut x_lb_s = [0.0f64; CAP_D];
        let mut x_lb_h = if CAP_D == 0 {
            vec![0.0f64; p]
        } else {
            Vec::new()
        };
        let x_lb: &mut [f64] = if CAP_D > 0 {
            &mut x_lb_s[..p]
        } else {
            &mut x_lb_h[..p]
        };
        let mut finite = true;
        for j in 0..p {
            let v = *scratch.simplex.x.get_unchecked(j) as f64;
            if !v.is_finite() {
                finite = false;
                break;
            }
            *x_lb.get_unchecked_mut(j) = v;
        }
        if finite {
            let cut_thr = ctx.r_cut.max(1e-7);
            let (mut r_lower, mut r_nom_lo) = if use_fast_aos {
                O::eval_r_lower_unit_fast(
                    ctx.a_rows,
                    ctx.b_rhs,
                    &scratch.kept_indices,
                    &scratch.kept_errs_norm,
                    ctx.n_kept,
                    p,
                    x_lb,
                    true,
                )
            } else {
                ctx.eval_r_lower_exact(scratch, x_lb)
            };
            if use_fast_aos
                && r_lower.is_finite()
                && r_lower < cut_thr + eps_target
                && r_lower >= cut_thr + eps_target - 1e-12
            {
                (r_lower, r_nom_lo) = ctx.eval_r_lower_exact(scratch, x_lb);
            }
            if r_lower.is_finite()
                && r_nom_lo.is_finite()
                && r_lower >= cut_thr + eps_target
                && r_nom_lo >= 0.0
            {
                return Some(ChebLpResult {
                    status: ChebStatus::Optimal,
                    center: CenterVec::from_slice(x_lb),
                    radius: r_nom_lo,
                    r_lower_64: r_lower,
                    r_upper_64: f64::INFINITY,
                    dual_y: Vec::new(),
                    active_rows: Vec::new(),
                    iterations: iters,
                });
            }
        }
    }
    if stop == SimplexStopReason::EarlyFeas {
        return None;
    }

    let mut work_s = [[0.0f64; CAP_D]; 7];
    let mut work_h = if CAP_D == 0 {
        vec![0.0f64; 7 * d]
    } else {
        Vec::new()
    };
    let (y0, y1, y2, y_pos, r_tmp, x0, x1) = if CAP_D > 0 {
        let [w0, w1, w2, w3, w4, w5, w6] = &mut work_s;
        (
            &mut w0[..d],
            &mut w1[..d],
            &mut w2[..d],
            &mut w3[..d],
            &mut w4[..d],
            &mut w5[..d],
            &mut w6[..d],
        )
    } else {
        let (a0, rest) = work_h.split_at_mut(d);
        let (a1, rest) = rest.split_at_mut(d);
        let (a2, rest) = rest.split_at_mut(d);
        let (a3, rest) = rest.split_at_mut(d);
        let (a4, rest) = rest.split_at_mut(d);
        let (a5, a6) = rest.split_at_mut(d);
        (a0, a1, a2, a3, a4, a5, a6)
    };

    let y_row_off = p * stride;
    for col in 0..d {
        y0[col] = scratch.simplex.bt_var[y_row_off + col] as f64;
    }
    if !refine_dual_step_bt_var::<O>(ctx, scratch, y0, r_tmp, y1) {
        return None;
    }
    let need_tight_ir = ctx.r_cut <= 0.0 || x_r.abs() <= (ctx.r_cut as f32) + 1e-3_f32;
    let y_ref: &[f64] = if need_tight_ir {
        if !refine_dual_step_bt_var::<O>(ctx, scratch, y1, r_tmp, y2) {
            return None;
        }
        y2
    } else {
        y1
    };

    let has_y_ref = clamp_norm_y_slice(y_ref, y_pos, d);
    let mut cached_upper: Option<(f64, f64)> = None;

    if stop == SimplexStopReason::EarlyNeg || x_r <= (ctx.r_cut as f32) + 1e-4_f32 {
        let y_try: Option<&[f64]> = if has_y_ref {
            Some(y_pos)
        } else if clamp_norm_y_slice(y0, r_tmp, d) {
            Some(r_tmp)
        } else {
            None
        };
        if let Some(yc) = y_try {
            let (r_ub, sum_err) =
                eval_r_upper_stage1::<O, CAP_P>(ctx, scratch, yc, use_fast_aos, true);
            if r_ub < 0.0 {
                scratch.set_cert_from_simplex(yc, ctx.n_kept);
                return Some(ChebLpResult::infeasible_fast(r_ub, iters));
            }
            if has_y_ref {
                cached_upper = Some((r_ub, sum_err));
            }
        }
    }
    if stop == SimplexStopReason::EarlyNeg || !has_y_ref {
        return None;
    }

    for j in 0..d {
        x0[j] = scratch.simplex.x[j] as f64;
    }
    if !refine_primal_step_bt_var::<O>(ctx, scratch, x0, r_tmp, x1) {
        return None;
    }
    let x_ref: &[f64] = if need_tight_ir {
        if !refine_primal_step_bt_var::<O>(ctx, scratch, x1, r_tmp, x0) {
            return None;
        }
        x0
    } else {
        x1
    };
    for j in 0..p {
        if !x_ref[j].is_finite() {
            return None;
        }
    }

    let (mut r_upper, mut sum_err) = if let Some(pair) = cached_upper {
        pair
    } else {
        eval_r_upper_stage1::<O, CAP_P>(ctx, scratch, y_pos, use_fast_aos, false)
    };
    if r_upper < 0.0 {
        scratch.set_cert_from_simplex(y_pos, ctx.n_kept);
        return Some(ChebLpResult::infeasible_fast(r_upper, iters));
    }

    let (mut r_lower, mut r_nom_lo) = if use_fast_aos {
        O::eval_r_lower_unit_fast(
            ctx.a_rows,
            ctx.b_rhs,
            &scratch.kept_indices,
            &scratch.kept_errs_norm,
            ctx.n_kept,
            p,
            &x_ref[..p],
            true,
        )
    } else {
        ctx.eval_r_lower_exact(scratch, &x_ref[..p])
    };
    if use_fast_aos && r_lower > -1e-13 && r_lower <= 0.0 && r_upper > 0.0 {
        (r_lower, r_nom_lo) = ctx.eval_r_lower_exact(scratch, &x_ref[..p]);
    }
    if let Some(res) = ctx.try_accept(
        r_lower,
        r_nom_lo,
        r_upper,
        sum_err,
        &x_ref[..p],
        &scratch.simplex.basis[..d],
        &scratch.kept_indices,
        iters,
    ) {
        return Some(res);
    }
    if use_fast_aos && r_lower.is_finite() && ((r_upper - sum_err) - r_nom_lo).abs() <= 1e-9 {
        (r_upper, sum_err) = ctx.eval_r_upper_simplex(scratch, y_pos);
        if r_upper < 0.0 {
            scratch.set_cert_from_simplex(y_pos, ctx.n_kept);
            return Some(ChebLpResult::infeasible_fast(r_upper, iters));
        }
        (r_lower, r_nom_lo) = ctx.eval_r_lower_exact(scratch, &x_ref[..p]);
        return ctx.try_accept(
            r_lower,
            r_nom_lo,
            r_upper,
            sum_err,
            &x_ref[..p],
            &scratch.simplex.basis[..d],
            &scratch.kept_indices,
            iters,
        );
    }
    None
}

fn verify_exact_pair(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    basis: &[usize],
    y_pos: &[f64],
    x_p: &[f64],
    iters: usize,
) -> Option<ChebLpResult> {
    let (r_upper, sum_err) = eval_basis_r_upper_ws(
        &mut scratch.polish,
        ctx.a_rows,
        ctx.b_rhs,
        &scratch.kept_indices,
        &scratch.kept_norms,
        &scratch.kept_errs_norm,
        ctx.n_kept,
        ctx.p,
        ctx.include_unit_box,
        basis,
        y_pos,
    );
    if r_upper < 0.0 {
        scratch.set_cert_from_basis(basis, y_pos, ctx.n_kept);
        return Some(ChebLpResult::infeasible_fast(r_upper, iters));
    }
    let (r_lower, r_nom_lo) = ctx.eval_r_lower_exact(scratch, x_p);
    ctx.try_accept(
        r_lower,
        r_nom_lo,
        r_upper,
        sum_err,
        x_p,
        basis,
        &scratch.kept_indices,
        iters,
    )
}

/// Cold Stage-2 (`PA = LU` + EFT-IR) and Stage-3 (1..6 pivot `f64` basis polish) certifier.
#[cold]
pub(crate) fn certify_simplex_stage2_3(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
) -> Option<ChebLpResult> {
    let (p, d, iters) = (ctx.p, ctx.p + 1, scratch.simplex.iters);
    let (mut y_pos, mut x_copy) = (vec![0.0f64; d], vec![0.0f64; d]);
    let mut polish_basis = scratch.simplex.basis[..d].to_vec();

    if scratch.polish.assemble_basis(
        ctx.a_rows,
        ctx.b_rhs,
        &scratch.kept_indices,
        &scratch.kept_norms,
        ctx.n_kept,
        p,
        ctx.include_unit_box,
        &polish_basis,
    ) && scratch.polish.factor_lu()
        && scratch.polish.solve_dual_y_into()
        && scratch.polish.solve_primal_x_into()
        && clamp_norm_y_slice(&scratch.polish.y_tmp, &mut y_pos, d)
    {
        x_copy.copy_from_slice(&scratch.polish.x_tmp[..d]);
        if let Some(res) =
            verify_exact_pair(ctx, scratch, &polish_basis, &y_pos, &x_copy[..p], iters)
        {
            return Some(res);
        }
    }

    match polish_cheb_basis_f64(
        &mut scratch.polish,
        ctx.a_rows,
        ctx.b_rhs,
        &scratch.kept_indices,
        &scratch.kept_norms,
        &scratch.kept_errs_norm,
        ctx.n_kept,
        p,
        ctx.include_unit_box,
        &mut polish_basis,
    )? {
        PolishBasisOut::Infeasible { r_upper, steps } => {
            scratch.simplex.basis[..d].copy_from_slice(&polish_basis);
            write_cert_from_basis(
                &mut scratch.cert_rows,
                &scratch.polish.ray_idx,
                &scratch.polish.ray_y,
                &scratch.kept_indices,
                &scratch.kept_norms,
                ctx.n_kept,
            );
            Some(ChebLpResult::infeasible_fast(r_upper, iters + steps))
        }
        PolishBasisOut::Optimal { steps } => {
            scratch.simplex.basis[..d].copy_from_slice(&polish_basis);
            if !clamp_norm_y_slice(&scratch.polish.y_tmp, &mut y_pos, d) {
                return None;
            }
            x_copy.copy_from_slice(&scratch.polish.x_tmp[..d]);
            verify_exact_pair(
                ctx,
                scratch,
                &polish_basis,
                &y_pos,
                &x_copy[..p],
                iters + steps,
            )
        }
    }
}

fn certify_simplex_full(
    ctx: &CertCtx<'_>,
    scratch: &mut ChebLpScratch,
    stop: SimplexStopReason,
) -> Option<ChebLpResult> {
    if let Some(res) = unsafe { certify_simplex_stage0_stage1::<ScalarCertOps>(ctx, scratch, stop) }
    {
        return Some(res);
    }
    (stop == SimplexStopReason::OptimalOrLimit)
        .then(|| certify_simplex_stage2_3(ctx, scratch))
        .flatten()
}

// ---------------------------------------------------------------------------
// Variable-Major `f32` Refactorization & Ratio Test (Shared by AVX2 & Scalar)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn select_leaving_row_f32(
    u: &[f32],
    y_b: &[f32],
    basis: &[usize],
    piv_floor: f32,
    use_bland: bool,
) -> Option<usize> {
    let mut leave = None;
    if use_bland {
        let mut min_r = f32::INFINITY;
        for k in 0..u.len() {
            if u[k] <= piv_floor {
                continue;
            }
            let r = y_b[k].max(0.0) / u[k];
            let tie = 1e-6_f32 * (1.0 + min_r.abs());
            let better = match leave {
                None => true,
                Some(pr) => r < min_r - tie || ((r - min_r).abs() <= tie && basis[k] < basis[pr]),
            };
            if better {
                if leave.is_none() || r < min_r - tie {
                    min_r = r;
                }
                leave = Some(k);
            }
        }
    } else {
        let mut alpha_max = f32::INFINITY;
        for k in 0..u.len() {
            if u[k] > piv_floor {
                alpha_max = alpha_max.min((y_b[k].max(0.0) + 1e-6_f32) / u[k]);
            }
        }
        if alpha_max.is_finite() {
            let mut best_u = 0.0f32;
            for k in 0..u.len() {
                if u[k] > piv_floor && y_b[k].max(0.0) / u[k] <= alpha_max && u[k] > best_u {
                    best_u = u[k];
                    leave = Some(k);
                }
            }
        }
    }
    leave
}

/// Core body for factoring `B` (`d x d` in `st.lu_f32`) and inverting into variable-major
/// `st.bt_var` without rejecting or clamping negative `y_b` entries. Inlined ONLY into the
/// backend-specific `#[inline(never)]` wrappers (`factor_and_invert_bt_var_raw_scalar` and
/// `lp_f32_avx2::factor_and_invert_bt_var_raw_avx2`) so AVX2 compiles with hardware FMA and zero
/// `vzeroupper` while keeping callers free of code bloat.
#[inline(always)]
pub(crate) fn factor_and_invert_bt_var_raw_inner_f32<O: CertOps>(
    st: &mut ChebDualSimplexState,
) -> bool {
    let (d, stride) = (st.d, st.stride);
    if st.perm_f32.len() < d {
        st.perm_f32.resize(d, 0);
    }
    if st.sol_f32.len() < d {
        st.sol_f32.resize(d, 0.0);
    }
    for i in 0..d {
        st.perm_f32[i] = i;
    }
    let (lu, perm) = (&mut st.lu_f32[..d * d], &mut st.perm_f32[..d]);
    for k in 0..d {
        let (mut pr, mut mv) = (k, lu[k * d + k].abs());
        for i in (k + 1)..d {
            let v = lu[i * d + k].abs();
            if v > mv {
                mv = v;
                pr = i;
            }
        }
        if !mv.is_finite() || mv < 1e-5_f32 {
            return false;
        }
        if pr != k {
            perm.swap(k, pr);
            for j in 0..d {
                lu.swap(k * d + j, pr * d + j);
            }
        }
        let inv_d = 1.0f32 / lu[k * d + k];
        for i in (k + 1)..d {
            let mult = lu[i * d + k] * inv_d;
            lu[i * d + k] = mult;
            for j in (k + 1)..d {
                lu[i * d + j] = O::fma32(-mult, lu[k * d + j], lu[i * d + j]);
            }
        }
    }
    st.bt_var[..d * stride].fill(0.0);
    let sol = &mut st.sol_f32[..d];
    for k0 in 0..d {
        let orig_var = perm[k0];
        sol[..k0].fill(0.0);
        sol[k0] = 1.0;
        for i in (k0 + 1)..d {
            let mut s = 0.0f32;
            for c in k0..i {
                s = O::fma32(-lu[i * d + c], sol[c], s);
            }
            sol[i] = s;
        }
        let var_off = orig_var * stride;
        for i in (0..d).rev() {
            let mut s = sol[i];
            for c in (i + 1)..d {
                s = O::fma32(-lu[i * d + c], sol[c], s);
            }
            let v = s / lu[i * d + i];
            if !v.is_finite() {
                return false;
            }
            sol[i] = v;
            st.bt_var[var_off + i] = v;
        }
    }
    st.x[..stride].fill(0.0);
    for j in 0..d {
        let (off, mut s) = (j * stride, 0.0f32);
        for k in 0..d {
            s = O::fma32(st.bt_var[off + k], st.b_vec_f32[k], s);
        }
        if !s.is_finite() {
            return false;
        }
        st.x[j] = s;
    }
    true
}

#[inline(never)]
fn factor_and_invert_bt_var_raw_scalar(st: &mut ChebDualSimplexState) -> bool {
    factor_and_invert_bt_var_raw_inner_f32::<ScalarCertOps>(st)
}

/// Out-of-line backend dispatch for raw `B` LU factorization + inversion (`#[inline(never)]` per backend).
#[inline(always)]
pub(crate) fn factor_and_invert_bt_var_raw_f32<O: CertOps>(st: &mut ChebDualSimplexState) -> bool {
    O::factor_and_invert_bt_var_raw(st)
}

/// Factor `B` (`d x d` in `st.lu_f32`) and invert into variable-major `st.bt_var`, recomputing `st.x`.
#[inline(always)]
pub(crate) fn factor_and_invert_bt_var_f32<O: CertOps>(st: &mut ChebDualSimplexState) -> bool {
    if !factor_and_invert_bt_var_raw_f32::<O>(st) {
        return false;
    }
    let (p, d, stride) = (st.p, st.d, st.stride);
    let y_off = p * stride;
    for k in 0..d {
        let yk = st.bt_var[y_off + k];
        if !yk.is_finite() || yk < -1e-4_f32 {
            return false;
        }
        if yk < 0.0 {
            st.bt_var[y_off + k] = 0.0;
        }
    }
    true
}

#[cold]
#[inline(never)]
pub(crate) fn invalidate_warm_basis_io(warm_basis_io: &mut Option<&mut [u32]>) {
    if let Some(io) = warm_basis_io {
        for slot in io.iter_mut() {
            *slot = WARM_BASIS_INVALID;
        }
    }
}

/// Map caller row indices (`0..q_eff` real + optional `q_eff..q_eff+2*p` box) into internal
/// kept/box row indices (`0..n_kept + 2*p`), verifying bounds and pairwise distinctness.
/// Zero closures so it inlines cleanly inside `#[target_feature]` callers.
#[inline(always)]
pub(crate) fn map_warm_basis_to_internal(
    kept_indices: &[usize],
    n_kept: usize,
    q_eff: usize,
    p: usize,
    eff_unit_box: bool,
    warm_in: &[u32],
    out_internal: &mut [usize],
) -> bool {
    let d = p + 1;
    if p < 2 || warm_in.len() != d || out_internal.len() < d {
        return false;
    }
    let total_caller = q_eff + if eff_unit_box { 2 * p } else { 0 };
    let identity_kept = n_kept == q_eff;
    for k in 0..d {
        let raw = warm_in[k];
        if raw == WARM_BASIS_INVALID {
            return false;
        }
        let r = raw as usize;
        if r >= total_caller {
            return false;
        }
        let internal = if r < q_eff {
            if identity_kept && r < n_kept && kept_indices[r] == r {
                r
            } else {
                let (mut lo, mut hi, mut found) = (0usize, n_kept, usize::MAX);
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    let km = kept_indices[mid];
                    if km == r {
                        found = mid;
                        break;
                    } else if km < r {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if found == usize::MAX {
                    return false;
                }
                found
            }
        } else {
            n_kept + (r - q_eff)
        };
        for prev in 0..k {
            if out_internal[prev] == internal {
                return false;
            }
        }
        out_internal[k] = internal;
    }
    true
}

/// Export internal terminal basis row indices (`0..n_kept + 2*p`) back to caller row indices.
#[inline(never)]
pub(crate) fn export_internal_basis_to_caller(
    basis: &[usize],
    kept_indices: &[usize],
    n_kept: usize,
    q_eff: usize,
    p: usize,
    eff_unit_box: bool,
    warm_out: &mut [u32],
) {
    let d = p + 1;
    if warm_out.len() != d || basis.len() < d {
        for slot in warm_out.iter_mut() {
            *slot = WARM_BASIS_INVALID;
        }
        return;
    }
    let max_int = n_kept + if eff_unit_box { 2 * p } else { 0 };
    for k in 0..d {
        let br = basis[k];
        if br < n_kept {
            warm_out[k] = kept_indices[br] as u32;
        } else if eff_unit_box && br < max_int {
            warm_out[k] = (q_eff + (br - n_kept)) as u32;
        } else {
            for slot in warm_out.iter_mut() {
                *slot = WARM_BASIS_INVALID;
            }
            return;
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum WarmYClass {
    DualFeasible,
    OneNegative { slot: usize },
    Reject,
}

#[inline(always)]
fn classify_warm_y_f32(st: &ChebDualSimplexState) -> WarmYClass {
    let (p, d, stride) = (st.p, st.d, st.stride);
    for j in 0..d {
        let xj = st.x[j];
        if !xj.is_finite() {
            return WarmYClass::Reject;
        }
    }
    if !(st.x[p].abs() < 1e5_f32) {
        return WarmYClass::Reject;
    }
    for j in 0..d {
        let off = j * stride;
        for k in 0..d {
            let v = st.bt_var[off + k];
            if !v.is_finite() || v.abs() > 1e5_f32 {
                return WarmYClass::Reject;
            }
        }
    }
    let y_off = p * stride;
    let (mut n_neg, mut neg_slot) = (0usize, 0usize);
    let (mut sum_y, mut sum_pos) = (0.0f32, 0.0f32);
    for k in 0..d {
        let yk = st.bt_var[y_off + k];
        if !yk.is_finite() {
            return WarmYClass::Reject;
        }
        sum_y += yk;
        if yk > 0.0 {
            sum_pos += yk;
        }
        if yk < -1e-5_f32 {
            n_neg += 1;
            neg_slot = k;
        }
    }
    if !sum_y.is_finite() || !sum_pos.is_finite() {
        return WarmYClass::Reject;
    }
    if n_neg == 0 {
        if (sum_y - 1.0_f32).abs() < 1e-3_f32 && (sum_pos - 1.0_f32).abs() < 1e-3_f32 {
            WarmYClass::DualFeasible
        } else {
            WarmYClass::Reject
        }
    } else if n_neg == 1 && (sum_y - 1.0_f32).abs() < 1e-2_f32 {
        WarmYClass::OneNegative { slot: neg_slot }
    } else {
        WarmYClass::Reject
    }
}

/// Core body for Case-2 1-step Sherman-Morrison dual-feasibility repair testing at most 2 `O(1)`
/// unit-box face candidates aligned with the dual column `w_j = bt_var[j * stride + slot]`.
/// Inlined ONLY into `#[inline(never)]` per-backend wrappers (`try_repair_1step_box_scalar` /
/// `lp_f32_avx2::try_repair_1step_box_avx2`).
#[inline(always)]
pub(crate) fn try_repair_1step_box_inner_f32<O: CertOps>(
    st: &mut ChebDualSimplexState,
    slot: usize,
    n_kept_implicit: usize,
    pos_box: &[usize],
    neg_box: &[usize],
    soa_b: Option<&[f32]>,
) -> bool {
    let (p, d, stride) = (st.p, st.d, st.stride);
    let (mut c0_row, mut c0_side, mut c0_sc) = (usize::MAX, 0usize, 0.0f32);
    let (mut c1_row, mut c1_side, mut c1_sc) = (usize::MAX, 0usize, 0.0f32);

    for j in 0..p {
        let wj = st.bt_var[j * stride + slot];
        if !wj.is_finite() || wj == 0.0 {
            continue;
        }
        let side = if wj > 0.0 { 2 * j + 1 } else { 2 * j };
        let cand_row = if n_kept_implicit != usize::MAX {
            n_kept_implicit + side
        } else if (side & 1) == 0 {
            if j < pos_box.len() {
                pos_box[j]
            } else {
                usize::MAX
            }
        } else if j < neg_box.len() {
            neg_box[j]
        } else {
            usize::MAX
        };
        if cand_row == usize::MAX {
            continue;
        }
        let mut in_bas = false;
        for k in 0..d {
            if st.basis[k] == cand_row {
                in_bas = true;
                break;
            }
        }
        if in_bas {
            continue;
        }
        let sc = wj.abs();
        if sc > c0_sc {
            (c1_row, c1_side, c1_sc) = (c0_row, c0_side, c0_sc);
            (c0_row, c0_side, c0_sc) = (cand_row, side, sc);
        } else if sc > c1_sc {
            (c1_row, c1_side, c1_sc) = (cand_row, side, sc);
        }
    }

    let cands = [(c0_row, c0_side), (c1_row, c1_side)];
    let y_off = p * stride;
    for &(cand_row, side) in &cands {
        if cand_row == usize::MAX {
            continue;
        }
        let (dim, is_pos) = (side >> 1, (side & 1) == 0);
        let d_off = dim * stride;
        let (mut u_max, mut u_ok) = (0.0f32, true);
        for k in 0..d {
            let yk = st.bt_var[y_off + k];
            let dk = st.bt_var[d_off + k];
            let uk = if is_pos { yk + dk } else { yk - dk };
            if !uk.is_finite() {
                u_ok = false;
                break;
            }
            st.u_buf[k] = uk;
            let auk = uk.abs();
            if auk > u_max {
                u_max = auk;
            }
        }
        if !u_ok || !(u_max > 0.0) {
            continue;
        }
        let piv = st.u_buf[slot];
        let piv_min = (1e-3_f32 * u_max).max(1e-4_f32);
        if !(piv < -piv_min) {
            continue;
        }
        let c_p = st.bt_var[y_off + slot] / piv;
        if !c_p.is_finite() || !(c_p >= -1e-5_f32) {
            continue;
        }
        let (mut feas_ok, mut sum_y, mut sum_pos) = (true, 0.0f32, 0.0f32);
        for k in 0..d {
            let yk_new = if k == slot {
                c_p
            } else {
                O::fma32(-c_p, st.u_buf[k], st.bt_var[y_off + k])
            };
            if !yk_new.is_finite() || yk_new < -1e-5_f32 {
                feas_ok = false;
                break;
            }
            sum_y += yk_new;
            if yk_new > 0.0 {
                sum_pos += yk_new;
            }
        }
        if !feas_ok
            || !sum_y.is_finite()
            || !((sum_y - 1.0_f32).abs() < 1e-3_f32)
            || !((sum_pos - 1.0_f32).abs() < 1e-3_f32)
        {
            continue;
        }

        let b_cand = match soa_b {
            Some(b_arr) => {
                if cand_row >= b_arr.len() {
                    continue;
                }
                b_arr[cand_row]
            }
            None => 1.0_f32,
        };
        if !b_cand.is_finite() {
            continue;
        }
        let dot_cand = if is_pos {
            st.x[dim] + st.x[p]
        } else {
            -st.x[dim] + st.x[p]
        };
        let delta_b = b_cand - dot_cand;
        let inv_piv = 1.0_f32 / piv;
        let step_x = delta_b * inv_piv;
        if !inv_piv.is_finite() || !step_x.is_finite() {
            return false;
        }
        for j in 0..d {
            let off = j * stride;
            let b_jl = st.bt_var[off + slot];
            let x_new = O::fma32(step_x, b_jl, st.x[j]);
            if !x_new.is_finite() {
                return false;
            }
            st.x[j] = x_new;
            let cj = b_jl * inv_piv;
            if !cj.is_finite() || cj.abs() > 1e5_f32 {
                return false;
            }
            for k in 0..d {
                let nv = O::fma32(-cj, st.u_buf[k], st.bt_var[off + k]);
                if !nv.is_finite() || nv.abs() > 1e5_f32 {
                    return false;
                }
                st.bt_var[off + k] = nv;
            }
            st.bt_var[off + slot] = cj;
        }
        for k in 0..d {
            let yk = st.bt_var[y_off + k];
            if !yk.is_finite() || yk < -1e-5_f32 {
                return false;
            }
            if yk < 0.0 {
                st.bt_var[y_off + k] = 0.0;
            }
        }
        st.basis[slot] = cand_row;
        st.pivots_since_refact = 1;
        return true;
    }
    false
}

#[inline(never)]
fn try_repair_1step_box_scalar(
    st: &mut ChebDualSimplexState,
    slot: usize,
    n_kept_implicit: usize,
    pos_box: &[usize],
    neg_box: &[usize],
    soa_b: Option<&[f32]>,
) -> bool {
    try_repair_1step_box_inner_f32::<ScalarCertOps>(
        st,
        slot,
        n_kept_implicit,
        pos_box,
        neg_box,
        soa_b,
    )
}

#[inline(always)]
fn try_repair_1step_box_f32<O: CertOps>(
    st: &mut ChebDualSimplexState,
    slot: usize,
    n_kept_implicit: usize,
    pos_box: &[usize],
    neg_box: &[usize],
    soa_b: Option<&[f32]>,
) -> bool {
    O::try_repair_1step_box(st, slot, n_kept_implicit, pos_box, neg_box, soa_b)
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline(always)]
fn assemble_box_b_f32(at32: &[f32], b32: &[f32], n_kept: usize, st: &mut ChebDualSimplexState) {
    let (p, d) = (st.p, st.d);
    if st.lu_f32.len() < d * d {
        st.lu_f32.resize(d * d, 0.0);
    }
    if st.b_vec_f32.len() < d {
        st.b_vec_f32.resize(d, 0.0);
    }
    st.lu_f32[..d * d].fill(0.0);
    for col in 0..d {
        let r = st.basis[col];
        if r < n_kept {
            for j in 0..p {
                st.lu_f32[j * d + col] = at32[j * FAST_LD + r];
            }
            st.b_vec_f32[col] = b32[r];
        } else {
            let box_off = r - n_kept;
            st.lu_f32[(box_off >> 1) * d + col] = if (box_off & 1) == 0 { 1.0 } else { -1.0 };
            st.b_vec_f32[col] = 1.0;
        }
        st.lu_f32[p * d + col] = 1.0;
    }
}

#[inline(always)]
fn assemble_soa_b_f32(soa: &HalfspaceSoA<f32>, st: &mut ChebDualSimplexState) {
    let (d, q_pad) = (st.d, soa.q_pad);
    if st.lu_f32.len() < d * d {
        st.lu_f32.resize(d * d, 0.0);
    }
    if st.b_vec_f32.len() < d {
        st.b_vec_f32.resize(d, 0.0);
    }
    for j in 0..d {
        let a_col = &soa.a_cols[j * q_pad..];
        for col in 0..d {
            st.lu_f32[j * d + col] = a_col[st.basis[col]];
        }
    }
    for col in 0..d {
        st.b_vec_f32[col] = soa.b[st.basis[col]];
    }
}

/// Unified three-branch warm-basis initializer for both implicit unit-box (`IMPLICIT_BOX = true`)
/// and general `HalfspaceSoA<f32>` (`IMPLICIT_BOX = false`) Dual Simplex.
/// NOTE: inlined into `#[target_feature(enable = "avx2,fma")]` — MUST remain closure-free!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_init_warm_basis_inner_f32<O: CertOps, const IMPLICIT_BOX: bool>(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    soa_opt: Option<&mut HalfspaceSoA<f32>>,
    pos_box: &[usize],
    neg_box: &[usize],
    p: usize,
    warm_internal: &[usize],
    st: &mut ChebDualSimplexState,
) -> bool {
    let d = p + 1;
    let (total_rows, col_stride) = if IMPLICIT_BOX {
        if n_kept == 0
            || n_kept > FAST_MAX_ROWS
            || !(2..=FAST_BOX_MAX_P).contains(&p)
            || warm_internal.len() != d
        {
            return false;
        }
        (n_kept + 2 * p, FAST_LD)
    } else {
        let Some(soa) = soa_opt.as_deref() else {
            return false;
        };
        if p < 2 || soa.q < d || warm_internal.len() != d {
            return false;
        }
        (soa.q, soa.q_pad)
    };

    st.prepare_dim(p);
    let (a_cols, b_slice) = if IMPLICIT_BOX {
        (at32, b32)
    } else {
        let soa = soa_opt.as_deref().unwrap();
        (&soa.a_cols[..], &soa.b[..])
    };
    for k in 0..d {
        let r = warm_internal[k];
        if r >= total_rows {
            return false;
        }
        for prev in 0..k {
            if st.basis[prev] == r {
                return false;
            }
        }
        if !IMPLICIT_BOX || r < n_kept {
            if !b_slice[r].is_finite() || (!IMPLICIT_BOX && a_cols[p * col_stride + r] != 1.0_f32) {
                return false;
            }
            let mut n2 = 0.0f32;
            for j in 0..p {
                let v = a_cols[j * col_stride + r];
                if !v.is_finite() {
                    return false;
                }
                n2 = O::fma32(v, v, n2);
            }
            if !(0.5_f32..=2.0_f32).contains(&n2) {
                return false;
            }
        }
        st.basis[k] = r;
    }

    let mut factored = false;
    for attempt in 0..2 {
        if IMPLICIT_BOX {
            assemble_box_b_f32(at32, b32, n_kept, st);
        } else {
            assemble_soa_b_f32(soa_opt.as_deref().unwrap(), st);
        }
        if factor_and_invert_bt_var_raw_f32::<O>(st) {
            factored = true;
            break;
        }
        if attempt == 1 || (!IMPLICIT_BOX && (pos_box.len() < p || neg_box.len() < p)) {
            return false;
        }
        // Axis-aligned 1-flip collision: e.g. `Dual(c) == Box(-j)` when `Inactive(c)` flipped to `Dual(c)`.
        let mut swapped = false;
        for kb in 0..d {
            let rb = st.basis[kb];
            let found_box = if IMPLICIT_BOX {
                if rb < n_kept {
                    None
                } else {
                    let off = rb - n_kept;
                    let sgn = if (off & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    Some((off >> 1, sgn, n_kept + (off ^ 1)))
                }
            } else {
                let mut fb = None;
                for dim in 0..p {
                    if pos_box[dim] == rb && neg_box[dim] != usize::MAX {
                        fb = Some((dim, 1.0f32, neg_box[dim]));
                        break;
                    } else if neg_box[dim] == rb && pos_box[dim] != usize::MAX {
                        fb = Some((dim, -1.0f32, pos_box[dim]));
                        break;
                    }
                }
                fb
            };
            let Some((dim, sgn, opp_row)) = found_box else {
                continue;
            };
            let mut opp_in = false;
            for m in 0..d {
                if st.basis[m] == opp_row {
                    opp_in = true;
                    break;
                }
            }
            if opp_in {
                continue;
            }
            for kr in 0..d {
                let rr = st.basis[kr];
                let eligible = if IMPLICIT_BOX { rr < n_kept } else { kr != kb };
                if eligible && sgn * a_cols[dim * col_stride + rr] > 0.99_f32 {
                    st.basis[kb] = opp_row;
                    swapped = true;
                    break;
                }
            }
            if swapped {
                break;
            }
        }
        if !swapped {
            return false;
        }
    }
    if !factored {
        return false;
    }

    match classify_warm_y_f32(st) {
        WarmYClass::DualFeasible => {
            let y_off = p * st.stride;
            for k in 0..d {
                if st.bt_var[y_off + k] < 0.0 {
                    st.bt_var[y_off + k] = 0.0;
                }
            }
            st.pivots_since_refact = 0;
        }
        WarmYClass::OneNegative { slot } => {
            let ok = if IMPLICIT_BOX {
                try_repair_1step_box_f32::<O>(st, slot, n_kept, &[], &[], None)
            } else {
                try_repair_1step_box_f32::<O>(
                    st,
                    slot,
                    usize::MAX,
                    pos_box,
                    neg_box,
                    Some(&b_slice[..total_rows]),
                )
            };
            if !ok {
                return false;
            }
        }
        WarmYClass::Reject => return false,
    }

    // Cold unit-box start already achieves dual bound `r = 1.0` with `cond(B) = 1`;
    // reject any warm apex worse than the unit box so Dual Simplex never starts farther from `r*`.
    let has_unit_box = IMPLICIT_BOX
        || (pos_box.len() >= p
            && neg_box.len() >= p
            && pos_box[0] < total_rows
            && neg_box[0] < total_rows
            && (b_slice[pos_box[0]] - 1.0_f32).abs() <= 1e-5_f32
            && (b_slice[neg_box[0]] - 1.0_f32).abs() <= 1e-5_f32);
    if !st.x[p].is_finite() || (has_unit_box && st.x[p] >= 0.995_f32) {
        return false;
    }

    if IMPLICIT_BOX {
        let (mut in_real, mut in_box) = (0u64, 0u64);
        for k in 0..d {
            let r = st.basis[k];
            if r < n_kept {
                in_real |= 1u64 << r;
            } else {
                in_box |= 1u64 << (r - n_kept);
            }
        }
        st.in_basis_real = in_real;
        st.in_basis_box = in_box;
    } else {
        let soa = soa_opt.unwrap();
        soa.active_mask[..soa.q].fill(1);
        for k in 0..d {
            soa.active_mask[st.basis[k]] = 0;
        }
        st.in_basis_real = 0;
        st.in_basis_box = 0;
    }
    st.skipped_real = 0;
    st.skipped_box = 0;
    st.best_obj = st.x[p];
    st.stall_count = 0;
    st.iters = 0;
    st.refact_retried = false;
    st.first_origin = false;
    true
}

/// Core body for three-branch warm-basis initializer for implicit unit-box `f32` Dual Simplex
/// (`n_kept <= 64, 2 <= p <= 32`). Inlined into `lp_f32_avx2::try_init_warm_basis_box_avx2`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline(always)]
pub(crate) fn try_init_warm_basis_box_inner_f32<O: CertOps>(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    p: usize,
    warm_internal: &[usize],
    st: &mut ChebDualSimplexState,
) -> bool {
    try_init_warm_basis_inner_f32::<O, true>(
        at32,
        b32,
        n_kept,
        None,
        &[],
        &[],
        p,
        warm_internal,
        st,
    )
}

/// Three-branch warm-basis initializer for general `HalfspaceSoA<f32>` Dual Simplex (arbitrary `p >= 2`).
/// Strictly isomorphic to [`try_init_warm_basis_box_inner_f32`]; leaves `soa.active_mask` untouched on failure.
#[inline(never)]
pub(crate) fn try_init_warm_basis_soa_f32<O: CertOps>(
    soa: &mut HalfspaceSoA<f32>,
    p: usize,
    pos_box: &[usize],
    neg_box: &[usize],
    warm_internal: &[usize],
    st: &mut ChebDualSimplexState,
) -> bool {
    try_init_warm_basis_inner_f32::<O, false>(
        &[],
        &[],
        0,
        Some(soa),
        pos_box,
        neg_box,
        p,
        warm_internal,
        st,
    )
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline(always)]
pub(crate) fn refactorize_box_f32<O: CertOps>(
    at32: &[f32],
    b32: &[f32],
    n_kept: usize,
    st: &mut ChebDualSimplexState,
) -> bool {
    assemble_box_b_f32(at32, b32, n_kept, st);
    factor_and_invert_bt_var_f32::<O>(st)
}

#[inline(always)]
pub(crate) fn refactorize_soa_f32<O: CertOps>(
    soa: &HalfspaceSoA<f32>,
    st: &mut ChebDualSimplexState,
) -> bool {
    assemble_soa_b_f32(soa, st);
    factor_and_invert_bt_var_f32::<O>(st)
}

#[cold]
#[inline(never)]
fn refactorize_soa_scalar(soa: &HalfspaceSoA<f32>, st: &mut ChebDualSimplexState) -> bool {
    refactorize_soa_f32::<ScalarCertOps>(soa, st)
}

// ---------------------------------------------------------------------------
// General `HalfspaceSoA<f32>` Dual Simplex Dispatcher & Scalar Variable-Major Engine
// ---------------------------------------------------------------------------

pub(crate) fn run_cheb_dual_simplex_soa(
    scratch: &mut ChebLpScratch,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    scratch.skipped.clear();
    #[cfg(target_arch = "x86_64")]
    if CpuTier::active() >= CpuTier::Avx2Fma {
        scratch.soa.assert_layout_bounds();
        return unsafe {
            crate::lp_f32_avx2::run_cheb_dual_simplex_soa_avx2(
                &mut scratch.soa,
                &mut scratch.simplex,
                &mut scratch.skipped,
                early_stop_r,
                feas_stop_r,
            )
        };
    }
    run_cheb_dual_simplex_soa_scalar(
        &mut scratch.soa,
        &mut scratch.simplex,
        &mut scratch.skipped,
        early_stop_r,
        feas_stop_r,
    )
}

/// Scalar variable-major `f32` Dual Simplex over [`HalfspaceSoA<f32>`] (arbitrary `p >= 1`).
pub(crate) fn run_cheb_dual_simplex_soa_scalar(
    soa: &mut HalfspaceSoA<f32>,
    st: &mut ChebDualSimplexState,
    skipped: &mut Vec<usize>,
    early_stop_r: f32,
    feas_stop_r: f32,
) -> Option<SimplexStopReason> {
    let (p, d, stride, m, q_pad) = (st.p, st.d, st.stride, soa.q, soa.q_pad);
    let (max_iters, refact_period) = ((24 * d).max(120), (3 * d).max(24));
    st.best_obj = st.x[p];
    st.stall_count = 0;
    st.refact_retried = false;
    let mut step_iters = 0usize;

    let restore_sk = |soa_m: &mut HalfspaceSoA<f32>, sk: &mut Vec<usize>| {
        for &s in sk.iter() {
            soa_m.active_mask[s] = 1;
        }
        sk.clear();
    };

    for _guard in 0..(max_iters * 2) {
        if st.x[p] < early_stop_r && st.y_b().iter().all(|&v| v.is_finite() && v >= -1e-5_f32) {
            restore_sk(soa, skipped);
            st.iters += step_iters;
            return Some(SimplexStopReason::EarlyNeg);
        }
        if step_iters >= max_iters {
            break;
        }
        let use_bland = st.stall_count >= 16;
        let x_inf = st.x[..d].iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
        let tol_rc = 5e-7_f32 * x_inf;

        let enter_opt: Option<usize> = if use_bland {
            (0..m).find(|&i| {
                if soa.active_mask[i] == 0 {
                    return false;
                }
                let mut dot = st.x[p];
                for j in 0..p {
                    dot = fmadd_f32(soa.a_cols[j * q_pad + i], st.x[j], dot);
                }
                dot - soa.b[i] > tol_rc
            })
        } else {
            let (idx, viol) = price_max_f32(soa, &st.x[..d]);
            (idx != usize::MAX && viol > tol_rc).then_some(idx)
        };

        let Some(enter) = enter_opt else {
            let had_skipped = !skipped.is_empty();
            restore_sk(soa, skipped);
            if st.pivots_since_refact >= 16 || (st.pivots_since_refact > 0 && had_skipped) {
                if !refactorize_soa_scalar(soa, st) {
                    return None;
                }
                st.pivots_since_refact = 0;
                if !had_skipped {
                    let x_inf2 = st.x[..d].iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                    let (idx, viol) = price_max_f32(soa, &st.x[..d]);
                    if idx != usize::MAX && viol > 5e-7_f32 * x_inf2 {
                        continue;
                    }
                }
            } else if had_skipped {
                let x_inf2 = st.x[..d].iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
                let (idx, viol) = price_max_f32(soa, &st.x[..d]);
                if idx != usize::MAX && viol > 5e-7_f32 * x_inf2 {
                    return None;
                }
            }
            st.iters += step_iters;
            return Some(SimplexStopReason::OptimalOrLimit);
        };

        let mut dot_enter = st.x[p];
        for j in 0..p {
            dot_enter = fmadd_f32(soa.a_cols[j * q_pad + enter], st.x[j], dot_enter);
        }
        let delta_b = soa.b[enter] - dot_enter;
        if !use_bland
            && skipped.is_empty()
            && st.x[p] + delta_b > feas_stop_r + 5e-5_f32 * x_inf
            && st.y_b().iter().all(|&v| v.is_finite() && v >= -1e-5_f32)
        {
            st.iters += step_iters;
            return Some(SimplexStopReason::EarlyFeas);
        }

        let y_off = p * stride;
        st.u_buf[..d].copy_from_slice(&st.bt_var[y_off..y_off + d]);
        for j in 0..p {
            let aj = soa.a_cols[j * q_pad + enter];
            if aj != 0.0 {
                let row_off = j * stride;
                for k in 0..d {
                    st.u_buf[k] = fmadd_f32(aj, st.bt_var[row_off + k], st.u_buf[k]);
                }
            }
        }
        let mut u_max = 0.0f32;
        for &uk in &st.u_buf[..d] {
            if !uk.is_finite() {
                restore_sk(soa, skipped);
                return None;
            }
            u_max = u_max.max(uk.abs());
        }

        let piv_floor = (1e-5_f32 * u_max).max(1e-6_f32);
        let Some(leave) = select_leaving_row_f32(
            &st.u_buf[..d],
            &st.bt_var[y_off..y_off + d],
            &st.basis[..d],
            piv_floor,
            use_bland,
        ) else {
            if !st.refact_retried && st.pivots_since_refact > 0 && refactorize_soa_scalar(soa, st) {
                st.pivots_since_refact = 0;
                st.refact_retried = true;
                continue;
            }
            restore_sk(soa, skipped);
            return None;
        };
        st.refact_retried = false;

        let (old_row, piv) = (st.basis[leave], st.u_buf[leave]);
        let (inv_piv, step_x) = (1.0f32 / piv, delta_b / piv);
        for j in 0..d {
            let off = j * stride;
            let b_jl = st.bt_var[off + leave];
            st.x[j] = fmadd_f32(step_x, b_jl, st.x[j]);
            let cj = b_jl * inv_piv;
            for k in 0..d {
                st.bt_var[off + k] = fmadd_f32(-cj, st.u_buf[k], st.bt_var[off + k]);
            }
            st.bt_var[off + leave] = cj;
        }
        st.basis[leave] = enter;

        let mut bad_y = st.x[..d].iter().any(|v| !v.is_finite());
        for k in 0..d {
            let yk = st.bt_var[y_off + k];
            if !yk.is_finite() || yk < -1e-4_f32 {
                bad_y = true;
                break;
            }
            if yk < 0.0 && yk > -1e-5_f32 {
                st.bt_var[y_off + k] = 0.0;
            }
        }

        if st.pivots_since_refact + 1 >= refact_period || piv.abs() < 2e-5_f32 * u_max || bad_y {
            if !refactorize_soa_scalar(soa, st) {
                st.basis[leave] = old_row;
                if !refactorize_soa_scalar(soa, st) {
                    restore_sk(soa, skipped);
                    return None;
                }
                soa.active_mask[enter] = 0;
                skipped.push(enter);
                st.pivots_since_refact = 0;
                continue;
            }
            st.pivots_since_refact = 0;
        } else {
            st.pivots_since_refact += 1;
        }

        soa.active_mask[old_row] = 1;
        soa.active_mask[enter] = 0;
        restore_sk(soa, skipped);
        step_iters += 1;

        let cur_obj = st.x[p];
        if cur_obj < st.best_obj - 1e-6_f32 * (1.0 + st.best_obj.abs()) {
            st.best_obj = cur_obj;
            st.stall_count = 0;
        } else {
            st.stall_count += 1;
        }
    }

    restore_sk(soa, skipped);
    st.iters += step_iters;
    (st.x[p] < 0.0
        && st.x[..d].iter().all(|v| v.is_finite())
        && st.y_b().iter().all(|&v| v.is_finite() && v >= -1e-5_f32))
    .then_some(SimplexStopReason::OptimalOrLimit)
}

// ---------------------------------------------------------------------------
// Incremental Warm-Started `ChebLpF32Warm` (Arbitrary `p >= 1`, Variable-Major)
// ---------------------------------------------------------------------------

/// Incremental warm-started `f32` Dual Simplex solver for cutting-plane active-set screening.
pub struct ChebLpF32Warm<'a> {
    p: usize,
    max_err: f64,
    all_unit_norms: bool,
    scratch: &'a mut ChebLpScratch,
}

impl<'a> ChebLpF32Warm<'a> {
    pub fn new(
        scratch: &'a mut ChebLpScratch,
        a_rows: &[f64],
        b_rhs: &[f64],
        row_err_norm: &[f64],
        q_init: usize,
        max_q: usize,
        p: usize,
    ) -> Result<Option<Self>, ChebLpResult> {
        let Some(mut warm) = Self::alloc_empty(scratch, p, q_init, max_q, p + 1) else {
            return Ok(None);
        };
        warm.scratch.pos_box_tmp.clear();
        warm.scratch.pos_box_tmp.resize(p, usize::MAX);
        warm.scratch.neg_box_tmp.clear();
        warm.scratch.neg_box_tmp.resize(p, usize::MAX);
        for i in 0..q_init {
            let prev_q = warm.scratch.soa.q;
            let Some(stat) = warm.push_row_inner(
                &a_rows[i * p..(i + 1) * p],
                b_rhs[i],
                row_err_norm[i],
                i,
                q_init,
                false,
                BoxScreen::InfeasOnly,
            )?
            else {
                return Ok(None);
            };
            if let Some((nnz, last_j, last_v)) = stat {
                if nnz == 1
                    && (last_v - 1.0).abs() <= 1e-14
                    && warm.scratch.pos_box_tmp[last_j] == usize::MAX
                {
                    warm.scratch.pos_box_tmp[last_j] = prev_q;
                } else if nnz == 1
                    && (last_v + 1.0).abs() <= 1e-14
                    && warm.scratch.neg_box_tmp[last_j] == usize::MAX
                {
                    warm.scratch.neg_box_tmp[last_j] = prev_q;
                }
            }
        }
        if warm.scratch.soa.q < p + 1
            || warm.scratch.pos_box_tmp[0] == usize::MAX
            || warm.scratch.neg_box_tmp[0] == usize::MAX
            || warm.scratch.pos_box_tmp[1..p].contains(&usize::MAX)
        {
            return Ok(None);
        }
        warm.scratch.init_basis_tmp.clear();
        warm.scratch
            .init_basis_tmp
            .push(warm.scratch.pos_box_tmp[0]);
        warm.scratch
            .init_basis_tmp
            .push(warm.scratch.neg_box_tmp[0]);
        warm.scratch
            .init_basis_tmp
            .extend_from_slice(&warm.scratch.pos_box_tmp[1..p]);
        warm.finish_init(None);
        Ok(Some(warm))
    }

    /// Fast constructor when `a_rows[0..2*p]` are `[+e_0, -e_0, ..., +e_{p-1}, -e_{p-1}]`
    /// and `2*p..q_init` are already unit-normalized rows.
    pub fn new_unit_box_prefix(
        scratch: &'a mut ChebLpScratch,
        a_rows: &[f64],
        b_rhs: &[f64],
        row_err_norm: &[f64],
        q_init: usize,
        max_q: usize,
        p: usize,
    ) -> Result<Option<Self>, ChebLpResult> {
        Self::new_unit_box_prefix_warm(scratch, a_rows, b_rhs, row_err_norm, q_init, max_q, p, None)
    }

    /// Fast constructor with unit-box prefix and optional warm-start basis row indices (`len == p + 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_unit_box_prefix_warm(
        scratch: &'a mut ChebLpScratch,
        a_rows: &[f64],
        b_rhs: &[f64],
        row_err_norm: &[f64],
        q_init: usize,
        max_q: usize,
        p: usize,
        warm_basis_in: Option<&[u32]>,
    ) -> Result<Option<Self>, ChebLpResult> {
        let Some(mut warm) = Self::alloc_empty(scratch, p, q_init, max_q, 2 * p) else {
            return Ok(None);
        };
        for i in 0..q_init {
            if !warm.push_unit_row(&a_rows[i * p..(i + 1) * p], b_rhs[i], row_err_norm[i], i)? {
                return Ok(None);
            }
        }
        warm.scratch.pos_box_tmp.clear();
        warm.scratch.neg_box_tmp.clear();
        for j in 0..p {
            warm.scratch.pos_box_tmp.push(2 * j);
            warm.scratch.neg_box_tmp.push(2 * j + 1);
        }
        warm.scratch.init_basis_tmp.clear();
        warm.scratch.init_basis_tmp.push(0);
        warm.scratch.init_basis_tmp.push(1);
        for j in 1..p {
            warm.scratch.init_basis_tmp.push(2 * j);
        }
        warm.finish_init(warm_basis_in);
        Ok(Some(warm))
    }

    fn alloc_empty(
        scratch: &'a mut ChebLpScratch,
        p: usize,
        q_init: usize,
        max_q: usize,
        min_q: usize,
    ) -> Option<Self> {
        if p == 0 || q_init < min_q || max_q < q_init {
            return None;
        }
        scratch.clear_cert();
        scratch.soa.prepare_warm(max_q, p + 1);
        scratch.kept_indices.clear();
        scratch.kept_norms.clear();
        scratch.kept_errs_norm.clear();
        Some(Self {
            p,
            max_err: 0.0,
            all_unit_norms: true,
            scratch,
        })
    }

    fn finish_init(&mut self, warm_basis_in: Option<&[u32]>) {
        self.scratch.soa.seal_tail();
        let d = self.p + 1;
        let mut warm_ok = false;
        if let Some(wb_in) = warm_basis_in {
            if wb_in.len() == d && wb_in[0] != WARM_BASIS_INVALID {
                let n_kept = self.scratch.kept_indices.len();
                let q_eff = self.scratch.kept_indices.last().map_or(0, |&x| x + 1);
                let mut mapped_stack = [0usize; PACKED_CHEB_BASIS_MAX_D];
                let mut mapped_heap = Vec::new();
                let mapped: &mut [usize] = if d <= PACKED_CHEB_BASIS_MAX_D {
                    &mut mapped_stack[..d]
                } else {
                    mapped_heap.resize(d, 0);
                    &mut mapped_heap[..d]
                };
                if map_warm_basis_to_internal(
                    &self.scratch.kept_indices,
                    n_kept,
                    q_eff,
                    self.p,
                    false,
                    wb_in,
                    mapped,
                ) {
                    warm_ok = try_init_warm_basis_soa_f32::<ScalarCertOps>(
                        &mut self.scratch.soa,
                        self.p,
                        &self.scratch.pos_box_tmp,
                        &self.scratch.neg_box_tmp,
                        mapped,
                        &mut self.scratch.simplex,
                    );
                }
            }
        }
        if !warm_ok {
            self.scratch.simplex.init_unit_box_soa(
                &mut self.scratch.soa,
                self.p,
                &self.scratch.init_basis_tmp,
            );
        }
    }

    /// Export the current simplex basis as caller row indices (`out.len() == p + 1`).
    /// Returns `true` iff all `p + 1` basis rows mapped cleanly to caller row indices.
    #[inline]
    pub fn export_basis_rows(&self, out: &mut [u32]) -> bool {
        let d = self.p + 1;
        let n_kept = self.scratch.kept_indices.len();
        if out.len() != d || self.scratch.simplex.basis.len() < d {
            for slot in out.iter_mut() {
                *slot = WARM_BASIS_INVALID;
            }
            return false;
        }
        for k in 0..d {
            let br = self.scratch.simplex.basis[k];
            if br < n_kept {
                out[k] = self.scratch.kept_indices[br] as u32;
            } else {
                for slot in out.iter_mut() {
                    *slot = WARM_BASIS_INVALID;
                }
                return false;
            }
        }
        true
    }

    /// Push an already unit-normalized row (`||a_row||_2 == 1.0`), skipping norm/sqrt classification.
    pub fn push_unit_row(
        &mut self,
        a_row: &[f64],
        b_val: f64,
        err_norm: f64,
        orig_idx: usize,
    ) -> Result<bool, ChebLpResult> {
        let screen = if orig_idx >= 2 * self.p {
            BoxScreen::InfeasAndRedundant
        } else {
            BoxScreen::InfeasOnly
        };
        match self.push_row_inner(a_row, b_val, err_norm, orig_idx, orig_idx + 1, true, screen) {
            Ok(Some(_)) => Ok(true),
            Ok(None) => Ok(false),
            Err(res) if res.status == ChebStatus::Infeasible => Err(res),
            Err(_) => Ok(false),
        }
    }

    pub fn push_row(
        &mut self,
        a_row: &[f64],
        b_val: f64,
        err_norm: f64,
        orig_idx: usize,
        q_total: usize,
    ) -> Result<bool, ChebLpResult> {
        Ok(self
            .push_row_inner(
                a_row,
                b_val,
                err_norm,
                orig_idx,
                q_total,
                false,
                BoxScreen::InfeasOnly,
            )?
            .is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_row_inner(
        &mut self,
        a_row: &[f64],
        b_val: f64,
        err_norm: f64,
        orig_idx: usize,
        q_total: usize,
        unit_rows: bool,
        box_screen: BoxScreen,
    ) -> Result<Option<Option<(usize, usize, f64)>>, ChebLpResult> {
        self.scratch.clear_cert();
        let norm = match classify_cheb_row_f64(
            a_row,
            b_val,
            Some(err_norm),
            orig_idx,
            q_total,
            self.p,
            unit_rows,
            box_screen,
        ) {
            RowClass::Keep { norm } => norm,
            RowClass::Redundant => return Ok(Some(None)),
            RowClass::Terminal { res, cert_weight } => {
                if res.status == ChebStatus::Infeasible {
                    self.scratch.set_cert_single(orig_idx, cert_weight);
                }
                return Err(res);
            }
        };
        if norm != 1.0 {
            self.all_unit_norms = false;
        }
        let (idx_pos, inv_n) = (self.scratch.soa.q, if unit_rows { 1.0 } else { 1.0 / norm });
        if idx_pos >= self.scratch.soa.q_pad {
            return Ok(None);
        }
        let Some(stat) =
            write_normalized_f32_row(&mut self.scratch.soa, a_row, b_val, inv_n, self.p, idx_pos)
        else {
            return Ok(None);
        };
        self.scratch.soa.q += 1;
        let ei = err_norm.max(0.0);
        self.max_err = self.max_err.max(ei);
        self.scratch.kept_indices.push(orig_idx);
        self.scratch.kept_norms.push(norm);
        self.scratch.kept_errs_norm.push(ei);
        Ok(Some(Some(stat)))
    }

    #[inline]
    pub fn solve_current(
        &mut self,
        a_all: &[f64],
        b_all: &[f64],
        r_cut: f64,
    ) -> Option<ChebLpResult> {
        self.solve_current_opts(a_all, b_all, r_cut, false)
    }

    #[inline]
    pub fn solve_current_opts(
        &mut self,
        a_all: &[f64],
        b_all: &[f64],
        r_cut: f64,
        allow_lb: bool,
    ) -> Option<ChebLpResult> {
        self.scratch.clear_cert();
        self.scratch.n_lp_calls += 1;
        self.scratch.soa.seal_tail();
        let raw_early = -((2.0 * self.max_err) as f32 + 1.5e-5_f32);
        let early_stop_r = if self.scratch.simplex.x[self.p] < -1e-4_f32 && raw_early < -1e-4_f32 {
            -1e-4_f32
        } else {
            raw_early
        };
        let feas_stop_r = if allow_lb {
            ((r_cut.max(1e-7) + 2.0 * self.max_err) as f32) + 5e-5_f32
        } else {
            f32::INFINITY
        };
        let ctx = CertCtx {
            a_rows: a_all,
            b_rhs: b_all,
            n_kept: self.scratch.kept_indices.len(),
            q_eff: b_all.len(),
            p: self.p,
            include_unit_box: false,
            orig_include_unit_box: false,
            all_unit_norms: self.all_unit_norms,
            allow_lb,
            r_cut,
        };
        solve_and_certify_soa(&ctx, self.scratch, early_stop_r, feas_stop_r)
    }
}
