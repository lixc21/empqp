//! Direct AVX2+FMA Tile-of-8 (`p in 3..=32`) single-precision Clarkson solver and hoisted `f64` cone certifier (`x86_64`).
//!
//! # Architectural Boundary
//! Executes Tile-of-8 (`<T, CAP, P_FIXED>`, with compile-time folding for `p = 3..=8` and tiled
//! runtime `p` for `9..=16`, `17..=24`, `25..=32`) Clarkson redundancy elimination inside a single
//! `#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]` entry point ([`clarkson_f32_avx2`])
//! with zero `vzeroupper` transitions. Non-AVX2 targets, `EMPQP_FORCE_SCALAR=1`, and `p > 32`
//! dispatch directly to [`crate::minrep_f64::run_minrep_clarkson_f64_ws`] from [`crate::minrep`].
//!
//! # Primary Types & Entry Points
//! - [`ClarksonVtx32`]: 32-byte aligned variable-major Simplex vertex (`bt[j][k] = (B^{-1})_{j,k}`),
//!   managed inside a lazily initialized 8-slot warm-start vertex pool with cached polyhedral
//!   slacks (`sl_raw`), immutable implicit `box_pos32 / box_neg32` (`box_basis_id`), and radial slack scaling.
//! - [`HoistedBasis64`] & [`SimplexCtx32`]: Pointer-only `f64` basis-row references (`a_ptrs`, referencing
//!   padded `a_flat` rows and static [`AXIS_UNIT_ROWS`]) plus error-padded RHS bounds for directional
//!   `[cert_lb, cert_ub]` Farkas certification, and borrowed Simplex views.
//! - [`run_minrep_f32_ws`]: Certifies parent entry-facet anchors (`O(p)` on exact 1-bit KKT transitions and
//!   error-guarded outward steps otherwise), runs branchless 16-wide axis-ray scans and Tile-of-8 Clarkson
//!   sweeps over compacted `f32` SoA undecided buffers with exact-interval ray certification, resolves any
//!   deferred rows via [`ClarksonVertexF64::resolve_rows_ws`] (with early bailout on consecutive deferrals),
//!   and populates [`crate::minrep::FacetBatch`].

use core::arch::x86_64::*;
use std::time::Instant;

use empqp_core::cheb_lp::{PackedChebBasis, PackedChebRow};
use empqp_core::simd::{align_up, HalfspaceSoA, LANE_ALIGN};

use crate::kkt::RowKind;
use crate::minrep::{
    fbbt_dom_box_f64_with_l1, fill_batch_from_kept, MinrepWorkspace, RowState, FINAL_VTX_CAP,
    FINAL_VTX_MAX_P_INLINE,
};
use crate::minrep_avx2::{
    axis_ray_scan_f32_avx2, basis_cone_interior_dir_avx2, check_witness_row_avx2,
    cone_bound_hoisted_avx2, cone_bound_hoisted_outlined_fast_avx2, cone_scan_batch_avx2,
    cone_scan_dom_box_avx2, ensure_dual_cone_feasible_avx2, enter_w_and_delta_rhs_avx2,
    exec_pivot_with_refact_avx2, fma_f32_avx2, fma_f64_avx2, has_neg_yk_avx2, hmax256_ps,
    hmax_abs_finite_tile_avx2, init_inv_s64_avx2, matvec_bt_avx2, maximize_cand_impl,
    maximize_cand_outlined, min_other_slack_capped_f64_avx2, neumaier_dot_avx2, prep_f32_soa_avx2,
    price_kept_violated_avx2, ray_shoot_fast_f32_avx2, ray_shoot_soa_f64_avx2,
    refact_vtx_and_dual_avx2, select_dual_leave_avx2, verify_witness_f64_avx2,
    verify_witness_soa_rows_avx2, x_inf_avx2,
};
use crate::minrep_f64::{
    certify_exact_lu_tile, refine_x_basis_tile_tol, solve_basis_lu_tile, CachedBasisLu,
    ClarksonVertexF64,
};
use crate::prof::{mr_prof_start, mr_prof_stop, MinrepSubBucket};

const MAX_INLINE_CUTS: usize = 32;
const POOL_SLOTS: usize = 8;

/// Resolve effective parameter dimension (`P_FIXED` compile-time folded for `3..=8`, `p_dyn` for `9..=32`).
#[inline(always)]
pub(crate) const fn eff_p<const P_FIXED: usize>(p_dyn: usize) -> usize {
    if P_FIXED > 0 {
        P_FIXED
    } else {
        p_dyn
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum MaxCandF32<const CAP: usize> {
    Optimal([f32; CAP], usize),
    Violated(usize, bool),
    EarlyFarkas(usize),
}

/// 32-byte aligned variable-major `f32` Simplex vertex (`bt[j][k] = (B^{-1})_{j, k}`).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClarksonVtx32<const T: usize, const CAP: usize> {
    pub bt: [[f32; CAP]; CAP],
    pub sl_raw: [f32; 32],
    pub x: [f32; CAP],
    pub yk: [f32; CAP],
    pub nrm2: [f32; CAP],
    pub basis: [u16; CAP],
    pub stamp: u32,
    pub piv_since: u8,
    pub sl_n: u8,
    pub sl_age: u8,
    pub cone_scanned: bool,
    pub dom_scanned: bool,
    pub nrm_valid: bool,
    pub valid: bool,
}

const _: () = assert!(core::mem::size_of::<ClarksonVtx32<1, 8>>() <= 512);
const _: () = assert!(core::mem::align_of::<ClarksonVtx32<1, 8>>() == 32);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<1, 8>, sl_raw) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<1, 8>, x) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<1, 8>, yk) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<1, 8>, nrm2) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<2, 16>, sl_raw) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<2, 16>, x) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<2, 16>, yk) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<2, 16>, nrm2) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<3, 24>, sl_raw) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<3, 24>, x) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<3, 24>, yk) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<3, 24>, nrm2) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<4, 32>, sl_raw) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<4, 32>, x) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<4, 32>, yk) % 32 == 0);
const _: () = assert!(core::mem::offset_of!(ClarksonVtx32<4, 32>, nrm2) % 32 == 0);

impl<const T: usize, const CAP: usize> ClarksonVtx32<T, CAP> {
    #[inline(always)]
    pub unsafe fn init_empty_at(ptr: *mut Self) {
        core::ptr::write_bytes(ptr, 0, 1);
        let s = &mut *ptr;
        s.nrm2 = [1.0; CAP];
        s.sl_n = u8::MAX;
        s.nrm_valid = true;
    }

    #[inline(always)]
    pub fn init_corner<const P_FIXED: usize>(
        &mut self,
        box_basis_id: &[[u16; 2]; CAP],
        box_pos32: &[f32; CAP],
        box_neg32: &[f32; CAP],
        c_dir: &[f32; CAP],
        p_dyn: usize,
    ) {
        let p = eff_p::<P_FIXED>(p_dyn);
        self.x = [0.0; CAP];
        self.yk = [0.0; CAP];
        self.nrm2 = [1.0; CAP];
        for j in 0..p {
            self.bt[j] = [0.0; CAP];
            let cj = c_dir[j];
            let pos = cj >= 0.0;
            self.basis[j] = box_basis_id[j][usize::from(!pos)];
            self.bt[j][j] = if pos { 1.0 } else { -1.0 };
            self.x[j] = if pos { box_pos32[j] } else { -box_neg32[j] };
            self.yk[j] = cj.abs();
        }
        self.piv_since = 0;
        self.sl_n = u8::MAX;
        self.sl_age = 0;
        self.cone_scanned = false;
        self.dom_scanned = false;
        self.nrm_valid = true;
        self.valid = true;
    }

    #[inline(always)]
    pub fn is_in_basis<const P_FIXED: usize>(&self, r: usize, p_dyn: usize) -> bool {
        let p = eff_p::<P_FIXED>(p_dyn);
        let ru = r as u16;
        let mut k = 0usize;
        while k < p {
            if self.basis[k] == ru {
                return true;
            }
            k += 1;
        }
        false
    }

    #[inline(always)]
    pub fn x_inf<const P_FIXED: usize>(&self, p_dyn: usize) -> f32 {
        let p = eff_p::<P_FIXED>(p_dyn);
        let mut mx = 0.0f32;
        for j in 0..p {
            let av = self.x[j].abs();
            if av > mx {
                mx = av;
            }
        }
        mx
    }

    #[inline(always)]
    pub unsafe fn row_a_b<const P_FIXED: usize>(
        &self,
        ctx: &SimplexCtx32<'_, CAP>,
        r: usize,
        p_dyn: usize,
    ) -> ([f32; CAP], f32) {
        let p = eff_p::<P_FIXED>(p_dyn);
        let mut out_a = [0.0f32; CAP];
        if r < ctx.m_poly {
            let a32 = ctx.hs32.a_cols.as_ptr();
            let cs = ctx.hs32.q_pad;
            for j in 0..p {
                out_a[j] = *a32.add(j * cs + r);
            }
            (out_a, *ctx.hs32.b.get_unchecked(r))
        } else {
            let o = r - ctx.m_poly;
            let dim = o >> 1;
            let is_pos = (o & 1) == 0;
            out_a[dim] = if is_pos { 1.0 } else { -1.0 };
            let br = if is_pos {
                ctx.box_pos32[dim]
            } else {
                ctx.box_neg32[dim]
            };
            (out_a, br)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn row_dot_x<const P_FIXED: usize>(
        &self,
        hs32: &HalfspaceSoA<f32>,
        box_pos32: &[f32; CAP],
        box_neg32: &[f32; CAP],
        m: usize,
        p_dyn: usize,
        r: usize,
    ) -> (f32, f32) {
        let p = eff_p::<P_FIXED>(p_dyn);
        if r < m {
            let a32 = hs32.a_cols.as_ptr();
            let cs = hs32.q_pad;
            let mut s = 0.0f32;
            for j in 0..p {
                s = fma_f32_avx2(*a32.add(j * cs + r), self.x[j], s);
            }
            (s, *hs32.b.get_unchecked(r))
        } else {
            let o = r - m;
            let dim = o >> 1;
            if (o & 1) == 0 {
                (self.x[dim], box_pos32[dim])
            } else {
                (-self.x[dim], box_neg32[dim])
            }
        }
    }
}

/// 32-byte aligned static table of signed canonical basis rows `+-e_dim` (`dim = 0..32`).
#[repr(C, align(32))]
pub(crate) struct AlignedAxisUnitRows(pub [[f64; 32]; 64]);

/// Static signed canonical basis rows `+-e_dim` (`dim = 0..32`) used for zero-copy pointer hoisting.
pub(crate) static AXIS_UNIT_ROWS: AlignedAxisUnitRows = {
    let mut rows = [[0.0f64; 32]; 64];
    let mut d = 0usize;
    while d < 32 {
        rows[2 * d][d] = 1.0;
        rows[2 * d + 1][d] = -1.0;
        d += 1;
    }
    AlignedAxisUnitRows(rows)
};

/// Pointer-only hoisted `f64` basis row references and error-padded RHS bounds.
#[derive(Clone, Copy)]
pub(crate) struct HoistedBasis64<const CAP: usize> {
    pub a_ptrs: [*const f64; CAP],
    pub b_bas: [f64; CAP],
    pub b_bas_dom: [f64; CAP],
    pub valid: bool,
}

impl<const CAP: usize> HoistedBasis64<CAP> {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            a_ptrs: [core::ptr::null(); CAP],
            b_bas: [0.0; CAP],
            b_bas_dom: [0.0; CAP],
            valid: false,
        }
    }

    #[inline(always)]
    pub fn invalidate(&mut self) {
        self.valid = false;
    }
}

#[inline(always)]
const fn hoisted_slot<const H_SLOTS: usize>(s: usize) -> usize {
    if H_SLOTS == 1 {
        0
    } else {
        s
    }
}

#[inline(always)]
fn slack_viol_tol_f32(br: f32, x_inf: f32, p: usize) -> f32 {
    (8e-6_f32 * br.abs() + (2.0 * f32::EPSILON * (p as f32)) * x_inf).max(1e-12_f32)
}

#[inline(always)]
pub(crate) fn early_viol_thr_base_f32(s_c: f32) -> f32 {
    s_c + 5e-5_f32 * s_c.abs() + 1e-6_f32
}

#[inline(always)]
pub(crate) fn early_viol_thr_f32(s_c: f32, x_inf: f32, p: usize) -> f32 {
    early_viol_thr_base_f32(s_c) + (2.0 * f32::EPSILON * (p as f32)) * x_inf
}

#[inline(always)]
pub(crate) fn primal_opt_tol_f32(s_c: f32, x_inf: f32, p: usize) -> f32 {
    (2e-6_f32 * s_c.abs() + (2.0 * f32::EPSILON * (p as f32)) * x_inf).max(1e-12_f32)
}

pub(crate) struct SimplexCtx32<'a, const CAP: usize> {
    pub hs32: &'a HalfspaceSoA<f32>,
    pub kept_poly: &'a [usize],
    pub kc: &'a [f32],
    pub kb: &'a [f32],
    pub ks: usize,
    pub box_pos32: &'a [f32; CAP],
    pub box_neg32: &'a [f32; CAP],
    pub box_basis_id: &'a [[u16; 2]; CAP],
    pub m_poly: usize,
}

/// Compact argument bundle for [`cone_bound_hoisted_avx2`] (2 register arguments on win64).
pub(crate) struct ConeCertCtx<'a, const CAP: usize> {
    pub hoisted: &'a HoistedBasis64<CAP>,
    pub a_cand64: &'a [f64],
    pub cert_lb: &'a [f64; CAP],
    pub cert_ub: &'a [f64; CAP],
    pub y32: &'a [f32; CAP],
    pub b_cand64: f64,
    pub err_cand64: f64,
    pub b_dom: f64,
    pub max_row_err: f64,
    pub p_dyn: usize,
    pub touches_dom: bool,
    pub zero_in_box: bool,
    pub strict_lt: bool,
}

/// Compact argument bundle for [`cone_scan_batch_avx2`] and [`cone_scan_dom_box_avx2`] (2 register args).
pub(crate) struct ConeScanCtx<'a, const CAP: usize> {
    pub hoisted: &'a mut HoistedBasis64<CAP>,
    pub ws: &'a mut MinrepWorkspace,
    pub box_pos32: &'a [f32; CAP],
    pub box_neg32: &'a [f32; CAP],
    pub cert_lb_poly: &'a [f64; CAP],
    pub cert_ub_poly: &'a [f64; CAP],
    pub cert_lb_unit: &'a [f64; CAP],
    pub cert_ub_unit: &'a [f64; CAP],
    pub undec_dom_rows: &'a mut [[u16; 2]; CAP],
    pub undec_dom_mask: &'a mut u64,
    pub m_poly: usize,
    pub p_dyn: usize,
    pub poly_cert_bnd: f64,
    pub unit_cert_bnd: f64,
    pub max_row_err: f64,
    pub scale32: f32,
    pub dom_box_base_coeff: f32,
    pub s_bas_min_cached: f32,
    pub sym_poly_box: bool,
    pub zero_in_poly_box: bool,
    pub inv_s64_ready: bool,
}

/// 32B-aligned transposed 8-slot pool coordinate cache for 1-YMM pool search & invalidation.
#[repr(C, align(32))]
struct PoolXCache<const CAP: usize> {
    cols: [[f32; 8]; CAP],
    x_inf: [f32; 8],
    valid_mask: u8,
}

impl<const CAP: usize> PoolXCache<CAP> {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            cols: [[0.0; 8]; CAP],
            x_inf: [0.0; 8],
            valid_mask: 0,
        }
    }

    #[inline(always)]
    fn sync_slot<const T: usize, const P_FIXED: usize>(
        &mut self,
        slot: usize,
        vtx: &ClarksonVtx32<T, CAP>,
        p_dyn: usize,
    ) {
        let p = eff_p::<P_FIXED>(p_dyn);
        if vtx.valid {
            for j in 0..p {
                self.cols[j][slot] = vtx.x[j];
            }
            self.x_inf[slot] = vtx.x_inf::<P_FIXED>(p);
            self.valid_mask |= 1u8 << slot;
        } else {
            self.valid_mask &= !(1u8 << slot);
        }
    }

    #[inline(always)]
    fn clear_slot(&mut self, slot: usize) {
        self.valid_mask &= !(1u8 << slot);
    }

    #[inline(always)]
    fn copy_slot<const P_FIXED: usize>(&mut self, src: usize, dst: usize, p_dyn: usize) {
        let p = eff_p::<P_FIXED>(p_dyn);
        for j in 0..p {
            self.cols[j][dst] = self.cols[j][src];
        }
        self.x_inf[dst] = self.x_inf[src];
        if (self.valid_mask & (1u8 << src)) != 0 {
            self.valid_mask |= 1u8 << dst;
        } else {
            self.valid_mask &= !(1u8 << dst);
        }
    }

    #[inline(always)]
    unsafe fn select_best_from_vals_avx2(
        &self,
        val_v: __m256,
        s_c: f32,
        p: usize,
    ) -> (usize, bool, bool) {
        let vm = self.valid_mask;
        let thr_base = early_viol_thr_base_f32(s_c);
        let thr_v = _mm256_fmadd_ps(
            _mm256_set1_ps(2.0 * f32::EPSILON * (p as f32)),
            _mm256_load_ps(self.x_inf.as_ptr()),
            _mm256_set1_ps(thr_base),
        );
        let early_m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(val_v, thr_v)) as u8) & vm;
        if early_m != 0 {
            return (early_m.trailing_zeros() as usize, true, true);
        }
        let viol_m = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(val_v, _mm256_set1_ps(s_c)))
            as u8)
            & vm;
        if (vm & (vm - 1)) == 0 {
            let s = vm.trailing_zeros() as usize;
            return (s, false, (viol_m & (1u8 << s)) != 0);
        }
        let bit_v = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let inv_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
            _mm256_and_si256(_mm256_set1_epi32(vm as i32), bit_v),
            _mm256_setzero_si256(),
        ));
        let valid_v = _mm256_blendv_ps(val_v, _mm256_set1_ps(f32::NEG_INFINITY), inv_m);
        let best_v = hmax256_ps(valid_v);
        let bm = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(valid_v, _mm256_set1_ps(best_v)))
            as u8)
            & vm;
        let found = if bm != 0 {
            bm.trailing_zeros() as usize
        } else {
            vm.trailing_zeros() as usize
        };
        (found, false, (viol_m & (1u8 << found)) != 0)
    }

    #[inline(always)]
    unsafe fn find_best_avx2<const P_FIXED: usize>(
        &self,
        a_cand: &[f32; CAP],
        s_c: f32,
        p_dyn: usize,
    ) -> (usize, bool, bool) {
        let p = eff_p::<P_FIXED>(p_dyn);
        if self.valid_mask == 0 {
            return (usize::MAX, false, false);
        }
        let mut val_v = _mm256_mul_ps(
            _mm256_load_ps(self.cols[0].as_ptr()),
            _mm256_set1_ps(a_cand[0]),
        );
        for j in 1..p {
            val_v = _mm256_fmadd_ps(
                _mm256_load_ps(self.cols[j].as_ptr()),
                _mm256_set1_ps(a_cand[j]),
                val_v,
            );
        }
        self.select_best_from_vals_avx2(val_v, s_c, p)
    }

    #[inline(always)]
    unsafe fn find_best_axis_avx2<const P_FIXED: usize>(
        &self,
        dim: usize,
        is_pos: bool,
        s_c: f32,
        p_dyn: usize,
    ) -> (usize, bool, bool) {
        let p = eff_p::<P_FIXED>(p_dyn);
        if self.valid_mask == 0 {
            return (usize::MAX, false, false);
        }
        let col_v = _mm256_load_ps(self.cols[dim].as_ptr());
        let val_v = if is_pos {
            col_v
        } else {
            _mm256_xor_ps(col_v, _mm256_set1_ps(-0.0_f32))
        };
        self.select_best_from_vals_avx2(val_v, s_c, p)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn invalidate_poly_cut_avx2<
        const T: usize,
        const P_FIXED: usize,
        const H_SLOTS: usize,
    >(
        &mut self,
        pool: &mut [ClarksonVtx32<T, CAP>],
        hoisted_pool: &mut [HoistedBasis64<CAP>],
        act_s: usize,
        hs32: &HalfspaceSoA<f32>,
        hit_r: usize,
        p_dyn: usize,
    ) {
        let p = eff_p::<P_FIXED>(p_dyn);
        let skip_bit = if act_s < 8 { 1u8 << act_s } else { 0u8 };
        let check_m = self.valid_mask & !skip_bit;
        if check_m == 0 {
            return;
        }
        let a32 = hs32.a_cols.as_ptr();
        let cs = hs32.q_pad;
        let b_hit = *hs32.b.get_unchecked(hit_r);
        let mut dv = _mm256_mul_ps(
            _mm256_load_ps(self.cols[0].as_ptr()),
            _mm256_set1_ps(*a32.add(hit_r)),
        );
        for j in 1..p {
            dv = _mm256_fmadd_ps(
                _mm256_load_ps(self.cols[j].as_ptr()),
                _mm256_set1_ps(*a32.add(j * cs + hit_r)),
                dv,
            );
        }
        let diff = _mm256_sub_ps(dv, _mm256_set1_ps(b_hit));
        let tol_v = _mm256_max_ps(
            _mm256_set1_ps(1e-12_f32),
            _mm256_fmadd_ps(
                _mm256_set1_ps(2.0 * f32::EPSILON * (p as f32)),
                _mm256_load_ps(self.x_inf.as_ptr()),
                _mm256_set1_ps(8e-6_f32 * b_hit.abs()),
            ),
        );
        let mut kill_m =
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(diff, tol_v)) as u8) & check_m;
        self.valid_mask &= !kill_m;
        while kill_m != 0 {
            let si = kill_m.trailing_zeros() as usize;
            kill_m &= kill_m - 1;
            pool[si].valid = false;
            if H_SLOTS > 1 {
                hoisted_pool[si].invalidate();
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn invalidate_box_cut_avx2<
        const T: usize,
        const P_FIXED: usize,
        const H_SLOTS: usize,
    >(
        &mut self,
        pool: &mut [ClarksonVtx32<T, CAP>],
        hoisted_pool: &mut [HoistedBasis64<CAP>],
        act_s: usize,
        dim: usize,
        is_pos: bool,
        new_b32: f32,
        virt_id: usize,
        p_dyn: usize,
    ) {
        let p = eff_p::<P_FIXED>(p_dyn);
        let skip_bit = if act_s < 8 { 1u8 << act_s } else { 0u8 };
        let mut check_m = self.valid_mask & !skip_bit;
        if check_m == 0 {
            return;
        }
        let col_v = _mm256_load_ps(self.cols[dim].as_ptr());
        let signed_v = if is_pos {
            col_v
        } else {
            _mm256_xor_ps(col_v, _mm256_set1_ps(-0.0_f32))
        };
        let diff = _mm256_sub_ps(signed_v, _mm256_set1_ps(new_b32));
        let tol_v = _mm256_max_ps(
            _mm256_set1_ps(1e-12_f32),
            _mm256_fmadd_ps(
                _mm256_set1_ps(2.0 * f32::EPSILON * (p as f32)),
                _mm256_load_ps(self.x_inf.as_ptr()),
                _mm256_set1_ps(8e-6_f32 * new_b32.abs()),
            ),
        );
        let mut kill_m =
            (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NLE_UQ>(diff, tol_v)) as u8) & check_m;
        check_m &= !kill_m;
        while check_m != 0 {
            let si = check_m.trailing_zeros() as usize;
            check_m &= check_m - 1;
            if pool[si].is_in_basis::<P_FIXED>(virt_id, p) {
                kill_m |= 1u8 << si;
            }
        }
        self.valid_mask &= !kill_m;
        while kill_m != 0 {
            let si = kill_m.trailing_zeros() as usize;
            kill_m &= kill_m - 1;
            pool[si].valid = false;
            if H_SLOTS > 1 {
                hoisted_pool[si].invalidate();
            }
        }
    }
}

#[inline(always)]
unsafe fn dot_f32_row_avx2<const P_FIXED: usize>(
    a: *const f32,
    b: *const f32,
    p_dyn: usize,
) -> f32 {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut s = 0.0f32;
    for j in 0..p {
        s = fma_f32_avx2(*a.add(j), *b.add(j), s);
    }
    s
}

#[inline(always)]
unsafe fn build_pre_max_after_repair<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    a_cand32: &[f32; CAP],
    s_c32: f32,
    early_stopped: bool,
    allow_early: bool,
    c_exact: bool,
    p_dyn: usize,
) -> Option<MaxCandF32<CAP>> {
    let p = eff_p::<P_FIXED>(p_dyn);
    let obj_after = dot_f32_row_avx2::<P_FIXED>(a_cand32.as_ptr(), vtx.x.as_ptr(), p);
    let x_inf_a = vtx.x_inf::<P_FIXED>(p);
    if !early_stopped && c_exact {
        let opt_tol = primal_opt_tol_f32(s_c32, x_inf_a, p);
        if obj_after - s_c32 <= opt_tol {
            let mut y_out = [0.0f32; CAP];
            for k in 0..p {
                let yk = vtx.yk[k];
                y_out[k] = if yk.is_finite() {
                    yk.max(0.0)
                } else {
                    f32::NAN
                };
            }
            Some(MaxCandF32::Optimal(y_out, 1))
        } else {
            Some(MaxCandF32::Violated(1, false))
        }
    } else if early_stopped && allow_early && obj_after > early_viol_thr_f32(s_c32, x_inf_a, p) {
        Some(MaxCandF32::Violated(1, true))
    } else {
        None
    }
}

#[inline(always)]
unsafe fn find_dom_box_in_vtx<const T: usize, const CAP: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    undec_dom_mask: u64,
    undec_dom_rows: &[[u16; 2]; CAP],
    state: &[RowState],
    m: usize,
    p: usize,
) -> usize {
    for k in 0..p {
        let rb = vtx.basis[k] as usize;
        if rb >= m {
            let side = rb - m;
            if side < 2 * p && ((undec_dom_mask >> side) & 1) != 0 {
                let r = undec_dom_rows[side >> 1][side & 1] as usize;
                if r < m && state[r] == RowState::Unknown {
                    return r;
                }
            }
        }
    }
    usize::MAX
}

/// Exact power-of-2 scaling factor `s = 2^k` mapping `x_inf` into `[0.5, 1.0)` with zero mantissa rounding.
#[inline(always)]
fn pow2_norm_f32(x_inf: f32) -> f32 {
    if !x_inf.is_finite() || x_inf <= 1e-30_f32 || x_inf >= 1e35_f32 {
        return 0.0;
    }
    let exp = (x_inf.to_bits() >> 23) & 0xFF;
    f32::from_bits((253u32 - exp) << 23)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn repair_single_cut_impl<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    mut first_enter: Option<usize>,
    c_target: &[f32; CAP],
    central_yk_ready: bool,
    yk_precomputed: bool,
    p_dyn: usize,
) -> (bool, bool) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let mut c_0 = *c_target;
    let mut c_exact = !central_yk_ready;
    let was_valid = vtx.valid;
    if !was_valid {
        vtx.init_corner::<P_FIXED>(ctx.box_basis_id, ctx.box_pos32, ctx.box_neg32, &c_0, p);
    } else {
        vtx.sl_n = u8::MAX;
        vtx.sl_age = 0;
    }
    if !was_valid || !central_yk_ready {
        let st = ensure_dual_cone_feasible_avx2::<T, CAP, P_FIXED>(
            vtx,
            ctx,
            &mut c_0,
            was_valid && yk_precomputed,
            p,
        );
        if st == 0 {
            vtx.valid = false;
            return (false, false);
        }
        if st == 2 {
            c_exact = false;
        }
    }

    let mut stall = 0usize;
    let mut best_obj = f32::INFINITY;

    for iter in 0..(6 * p + 20) {
        let use_bland = stall >= 8;
        let mut xv = [_mm256_setzero_ps(); T];
        for t in 0..T {
            xv[t] = _mm256_load_ps(vtx.x.as_ptr().add(8 * t));
        }
        let Some(x_inf) = hmax_abs_finite_tile_avx2::<T, P_FIXED>(&xv, p) else {
            vtx.valid = false;
            return (false, false);
        };
        let mut fe_res = None;
        if let Some(fe) = first_enter.take() {
            if !vtx.is_in_basis::<P_FIXED>(fe, p) {
                let (wv_fe, dr_fe) =
                    enter_w_and_delta_rhs_avx2::<T, CAP, P_FIXED>(vtx, ctx, fe, usize::MAX, p);
                let br = if fe < ctx.m_poly {
                    *ctx.hs32.b.get_unchecked(fe)
                } else {
                    let o = fe - ctx.m_poly;
                    if (o & 1) == 0 {
                        ctx.box_pos32[o >> 1]
                    } else {
                        ctx.box_neg32[o >> 1]
                    }
                };
                if -dr_fe > -1e-6_f32 * (x_inf + br.abs()).max(1e-12_f32) {
                    fe_res = Some((fe, wv_fe, dr_fe));
                }
            }
        }
        let (enter, wv, delta_rhs) = if let Some(res) = fe_res {
            res
        } else {
            let Some((e, _, e_ki)) =
                price_kept_violated_avx2::<T, CAP, P_FIXED>(vtx, ctx, x_inf, use_bland, p)
            else {
                vtx.valid = true;
                return (true, c_exact);
            };
            let (wv_e, dr_e) = enter_w_and_delta_rhs_avx2::<T, CAP, P_FIXED>(vtx, ctx, e, e_ki, p);
            (e, wv_e, dr_e)
        };

        let Some((leave, w_max)) =
            select_dual_leave_avx2::<T, CAP, P_FIXED>(vtx, &wv, use_bland, p)
        else {
            if vtx.piv_since > 0 {
                let st = refact_vtx_and_dual_avx2::<T, CAP, P_FIXED>(vtx, ctx, &mut c_0, true, p);
                if st != 0 {
                    if st == 2 {
                        c_exact = false;
                    }
                    continue;
                }
            }
            vtx.valid = false;
            return (false, false);
        };

        let (piv_ok, did_refact, perturbed, _) =
            exec_pivot_with_refact_avx2::<T, CAP, P_FIXED, false>(
                vtx, ctx, leave, enter, delta_rhs, &wv, w_max, None, None, &mut c_0, true, p,
            );
        if !piv_ok {
            return (false, false);
        }
        if did_refact && perturbed {
            c_exact = false;
        }
        vtx.sl_n = u8::MAX;

        if iter >= 3 {
            let mut cur_obj = 0.0f32;
            for j in 0..p {
                cur_obj = fma_f32_avx2(c_0[j], vtx.x[j], cur_obj);
            }
            if !best_obj.is_finite() || cur_obj < best_obj - 1e-6_f32 * (1.0 + best_obj.abs()) {
                best_obj = cur_obj;
                stall = 0;
            } else {
                stall += 1;
            }
        }
    }
    (false, false)
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn repair_single_cut_outlined<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &mut ClarksonVtx32<T, CAP>,
    ctx: &SimplexCtx32<'_, CAP>,
    first_enter: Option<usize>,
    c_target: &[f32; CAP],
    central_yk_ready: bool,
    yk_precomputed: bool,
    p_dyn: usize,
) -> (bool, bool) {
    repair_single_cut_impl::<T, CAP, P_FIXED>(
        vtx,
        ctx,
        first_enter,
        c_target,
        central_yk_ready,
        yk_precomputed,
        p_dyn,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_kept_row<const P_FIXED: usize>(
    kept: &mut [usize],
    n_kept: &mut usize,
    kept_cols32: &mut [f32],
    kept_b32: &mut [f32],
    kept_stride: usize,
    hs32: &HalfspaceSoA<f32>,
    p_dyn: usize,
    r: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let idx = *n_kept;
    if (idx & 7) == 0 {
        for j in 0..p {
            kept_cols32[j * kept_stride + idx..j * kept_stride + idx + 8].fill(0.0);
        }
        kept_b32[idx..idx + 8].fill(f32::INFINITY);
    }
    kept[idx] = r;
    let cs = hs32.q_pad;
    for j in 0..p {
        kept_cols32[j * kept_stride + idx] = hs32.a_cols[j * cs + r];
    }
    kept_b32[idx] = hs32.b[r];
    *n_kept = idx + 1;
}

type RepairCutFn<const T: usize, const CAP: usize> = unsafe fn(
    &mut ClarksonVtx32<T, CAP>,
    &SimplexCtx32<'_, CAP>,
    Option<usize>,
    &[f32; CAP],
    bool,
    bool,
    usize,
) -> (bool, bool);

struct ClarksonRun<'a, const T: usize, const CAP: usize> {
    ws: &'a mut MinrepWorkspace,
    p_dyn: usize,
    box_pos64: [f64; CAP],
    box_neg64: [f64; CAP],
    box_pos32: [f32; CAP],
    box_neg32: [f32; CAP],
    box_basis_id: [[u16; 2]; CAP],
    inv_s64_ready: bool,
    cert_lb_poly: [f64; CAP],
    cert_ub_poly: [f64; CAP],
    cert_lb_unit: [f64; CAP],
    cert_ub_unit: [f64; CAP],
    virt_bnd_poly: [[f64; 2]; CAP],
    virt_bnd_unit: [[f64; 2]; CAP],
    m: usize,
    q_pad: usize,
    kept_stride: usize,
    n_kept: usize,
    kept_dom_box: [[usize; 2]; CAP],
    kept_dom_side_row: [[u16; 2]; CAP],
    n_kept_dom_box: usize,
    undec_dom_rows: [[u16; 2]; CAP],
    undec_dom_mask: u64,
    clamp_dom_box: bool,
    sym_poly_box: bool,
    zero_in_poly_box: bool,
    fbbt_last_n_kept: usize,
    r_eff: f64,
    min_s_64: f64,
    cur_theta_inf: f64,
    rel_s_err: f64,
    max_row_err: f64,
    scale_x: f64,
    scale32: f32,
    sqrt_p32: f32,
    dom_box_base_coeff: f32,
    inv_scale_x: f64,
    poly_cert_bnd: f64,
    unit_cert_bnd: f64,
    outer_box_bound: f64,
    lp_calls: usize,
    consec_defer: usize,
    any_deferred: bool,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hoist_basis_in_place<const T: usize, const CAP: usize, const P_FIXED: usize>(
    vtx: &ClarksonVtx32<T, CAP>,
    h: &mut HoistedBasis64<CAP>,
    a_flat: &[f64],
    b_flat: &[f64],
    row_err_flat: &[f64],
    cert_lb_poly: &[f64; CAP],
    cert_ub_poly: &[f64; CAP],
    unit_cert_bnd: f64,
    m_poly: usize,
    p_dyn: usize,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let a_base = a_flat.as_ptr();
    for k in 0..p {
        let r = vtx.basis[k] as usize;
        if r < m_poly {
            h.a_ptrs[k] = unsafe { a_base.add(r * p) };
            let er = row_err_flat[r];
            let br = if er.is_finite() {
                b_flat[r] + er.max(0.0)
            } else {
                f64::NAN
            };
            h.b_bas[k] = br;
            h.b_bas_dom[k] = br;
        } else {
            let o = r - m_poly;
            let dim = o >> 1;
            let is_pos = (o & 1) == 0;
            h.a_ptrs[k] = AXIS_UNIT_ROWS.0[o].as_ptr();
            h.b_bas[k] = if is_pos {
                cert_ub_poly[dim]
            } else {
                -cert_lb_poly[dim]
            };
            h.b_bas_dom[k] = unit_cert_bnd;
        }
    }
    h.valid = true;
}

impl<'a, const T: usize, const CAP: usize> ClarksonRun<'a, T, CAP> {
    #[inline(always)]
    fn p_eff<const P_FIXED: usize>(&self) -> usize {
        eff_p::<P_FIXED>(self.p_dyn)
    }

    #[inline(always)]
    fn clear_undec<const P_FIXED: usize>(&mut self, r: usize) {
        let p = self.p_eff::<P_FIXED>();
        let side = self.ws.dom_box_side[r] as usize;
        if side < 2 * p {
            let bit = 1u64 << side;
            let dim = side >> 1;
            let sgn_i = side & 1;
            if (self.undec_dom_mask & bit) != 0 && self.undec_dom_rows[dim][sgn_i] == r as u16 {
                self.undec_dom_mask &= !bit;
                self.undec_dom_rows[dim][sgn_i] = u16::MAX;
            }
            return;
        }
        let bit = 1u64 << (r & 63);
        let w = &mut self.ws.undec_poly_bits[r >> 6];
        if (*w & bit) != 0 {
            *w &= !bit;
            debug_assert!(self.ws.n_undec > 0);
            self.ws.n_undec -= 1;
        }
    }

    #[inline(always)]
    fn has_undec(&self) -> bool {
        self.ws.n_undec > 0 || self.undec_dom_mask != 0
    }

    #[inline(always)]
    fn is_undec<const P_FIXED: usize>(&self, r: usize) -> bool {
        let p = self.p_eff::<P_FIXED>();
        let side = self.ws.dom_box_side[r] as usize;
        if side < 2 * p {
            (self.undec_dom_mask & (1u64 << side)) != 0
                && self.undec_dom_rows[side >> 1][side & 1] == r as u16
        } else {
            ((self.ws.undec_poly_bits[r >> 6] >> (r & 63)) & 1) != 0
        }
    }

    #[inline(always)]
    fn mark_redundant<const P_FIXED: usize>(&mut self, r: usize) {
        self.clear_undec::<P_FIXED>(r);
        self.ws.state[r] = RowState::Redundant;
        self.ws.skip_mask[r] = 1;
        self.ws.inv_s32[r] = 0.0;
        if self.inv_s64_ready {
            self.ws.hs64.active_mask[r] = 0;
            self.ws.inv_s64[r] = 0.0;
        }
        self.consec_defer = 0;
    }

    #[inline(always)]
    fn defer_cand<const P_FIXED: usize>(&mut self, cand: usize) {
        self.clear_undec::<P_FIXED>(cand);
        self.ws.deferred[cand] = 1;
        self.consec_defer += 1;
        self.any_deferred = true;
    }

    #[inline(always)]
    fn commit_kept_row<const P_FIXED: usize>(&mut self, f: usize) {
        let p = self.p_eff::<P_FIXED>();
        let side = self.ws.dom_box_side[f] as usize;
        if self.clamp_dom_box && side < 2 * p && self.n_kept_dom_box < 2 * p {
            self.kept_dom_side_row[side >> 1][side & 1] = f as u16;
            let k_idx = self.n_kept_dom_box;
            self.kept_dom_box[k_idx >> 1][k_idx & 1] = f;
            self.n_kept_dom_box = k_idx + 1;
            return;
        }
        push_kept_row::<P_FIXED>(
            &mut self.ws.kept,
            &mut self.n_kept,
            &mut self.ws.kept_cols32,
            &mut self.ws.kept_b32,
            self.kept_stride,
            &self.ws.hs32,
            p,
            f,
        );
    }

    #[inline(always)]
    fn tighten_dom_box_side(&mut self, side: usize, r_dom: usize) -> (usize, f32, f32, bool, bool) {
        let dim = side >> 1;
        let virt_id = self.m + side;
        let new_b64 = self.ws.slacks_64[r_dom].max(1e-13);
        let new_b32 = self.ws.hs32.b[r_dom];
        let (b64_slot, b32_slot) = if (side & 1) == 0 {
            (&mut self.box_pos64[dim], &mut self.box_pos32[dim])
        } else {
            (&mut self.box_neg64[dim], &mut self.box_neg32[dim])
        };
        let (old_b64, old_b32) = (*b64_slot, *b32_slot);
        *b64_slot = new_b64;
        *b32_slot = new_b32;
        (
            virt_id,
            new_b32 - old_b32,
            new_b32,
            old_b32 != new_b32,
            (old_b64 - new_b64).abs() > 1e-15,
        )
    }

    #[inline(always)]
    fn record_kept<const P_FIXED: usize>(&mut self, f: usize, theta_w: &[f64; CAP]) {
        let p = self.p_eff::<P_FIXED>();
        self.clear_undec::<P_FIXED>(f);
        self.ws.state[f] = RowState::Kept;
        self.ws.witness_flat[f * p..(f + 1) * p].copy_from_slice(&theta_w[..p]);
        self.ws.has_witness[f] = 1;
        self.commit_kept_row::<P_FIXED>(f);
        self.consec_defer = 0;
    }

    #[inline(always)]
    fn record_kept_no_wit<const P_FIXED: usize>(&mut self, f: usize) {
        self.clear_undec::<P_FIXED>(f);
        self.ws.state[f] = RowState::Kept;
        self.ws.has_witness[f] = 0;
        self.commit_kept_row::<P_FIXED>(f);
        self.consec_defer = 0;
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn export_final_vtx_and_warm_basis(
        &mut self,
        pool_slice: &[ClarksonVtx32<T, CAP>],
        has_unit_box: bool,
    ) -> Option<[usize; CAP]> {
        let p = self.p_dyn;
        let m = self.m;
        {
            let fv = &mut self.ws.final_vtx;
            fv.clear();
            fv.p = p as u8;
            fv.has_unit_box = has_unit_box;
            fv.m_poly = m;
            fv.unit_cert_bnd = self.unit_cert_bnd;
            for j in 0..p {
                fv.cert_lb[j] = self.cert_lb_poly[j];
                fv.cert_ub[j] = self.cert_ub_poly[j];
            }
            if p > FINAL_VTX_MAX_P_INLINE {
                let need = FINAL_VTX_CAP * p * p;
                if fv.bt_wide.len() < need {
                    fv.bt_wide.resize(need, 0.0);
                }
            }
            let mut out_s = 0usize;
            for pv in pool_slice {
                if !pv.valid || out_s >= FINAL_VTX_CAP {
                    continue;
                }
                if !has_unit_box {
                    let mut all_poly = true;
                    for k in 0..p {
                        if (pv.basis[k] as usize) >= m {
                            all_poly = false;
                            break;
                        }
                    }
                    if !all_poly {
                        continue;
                    }
                }
                fv.basis[out_s][..p].copy_from_slice(&pv.basis[..p]);
                for j in 0..p {
                    fv.x_theta[out_s][j] =
                        fma_f64_avx2(pv.x[j] as f64, self.inv_scale_x, self.ws.cur_theta[j]) as f32;
                }
                if p <= FINAL_VTX_MAX_P_INLINE {
                    for j in 0..p {
                        fv.bt_inline[out_s][j][..p].copy_from_slice(&pv.bt[j][..p]);
                    }
                } else {
                    let base = out_s * p * p;
                    for j in 0..p {
                        let dst = &mut fv.bt_wide[base + j * p..base + (j + 1) * p];
                        dst.copy_from_slice(&pv.bt[j][..p]);
                    }
                }
                out_s += 1;
            }
            fv.len = out_s as u8;
        }

        let mut warm_basis_out = None;
        let mut best_warm_virt = usize::MAX;
        let mut best_warm_stamp = 0u32;
        for pv in pool_slice {
            if !pv.valid {
                continue;
            }
            let mut wb = [0usize; CAP];
            let mut n_virt = 0usize;
            for k in 0..p {
                let bk = pv.basis[k] as usize;
                if bk >= m && (bk - m) < 2 * p {
                    let side = bk - m;
                    let kr = self.kept_dom_side_row[side >> 1][side & 1];
                    if kr != u16::MAX {
                        wb[k] = kr as usize;
                    } else {
                        let ur = self.undec_dom_rows[side >> 1][side & 1];
                        if ur != u16::MAX
                            && (ur as usize) < m
                            && self.ws.state[ur as usize] == RowState::Unknown
                        {
                            wb[k] = ur as usize;
                        } else {
                            wb[k] = bk;
                            n_virt += 1;
                        }
                    }
                } else {
                    wb[k] = bk;
                    if bk >= m {
                        n_virt += 1;
                    }
                }
            }
            if warm_basis_out.is_none()
                || n_virt < best_warm_virt
                || (n_virt == best_warm_virt && pv.stamp >= best_warm_stamp)
            {
                best_warm_virt = n_virt;
                best_warm_stamp = pv.stamp;
                warm_basis_out = Some(wb);
            }
        }
        warm_basis_out
    }

    #[inline(always)]
    unsafe fn verify_witness<const P_FIXED: usize>(
        &self,
        target: usize,
        theta_w: &[f64; CAP],
    ) -> bool {
        verify_witness_f64_avx2(
            &self.ws.hs32,
            &self.ws.a_flat,
            &self.ws.b_flat,
            &self.ws.cur_theta,
            &self.ws.state,
            &self.ws.skip_mask,
            self.m,
            self.p_dyn,
            self.scale_x,
            target,
            theta_w,
        )
    }

    /// Exact `O(n_kept + 2p)` witness verifier for unit-box tail candidates (`n_undec == 0 && !any_deferred`).
    #[inline(always)]
    unsafe fn verify_witness_dom_tail(
        &self,
        cand: usize,
        cand_side: usize,
        theta_w: &[f64; CAP],
    ) -> bool {
        if self.any_deferred || self.ws.n_undec != 0 || !self.clamp_dom_box {
            return self.verify_witness::<0>(cand, theta_w);
        }
        let ok = verify_witness_dom_tail_avx2(
            self.ws,
            &self.kept_dom_side_row[..self.p_dyn],
            &self.undec_dom_rows[..self.p_dyn],
            self.undec_dom_mask,
            self.n_kept,
            self.kept_stride,
            self.scale_x,
            self.m,
            self.p_dyn,
            cand,
            cand_side,
            &theta_w[..self.p_dyn],
        );
        if ok {
            debug_assert!(self.verify_witness::<0>(cand, theta_w));
        }
        ok
    }

    #[inline(always)]
    unsafe fn ray_shoot_f64(&mut self, dir: &[f64; CAP]) -> (Option<usize>, f64, f64) {
        let p = self.p_dyn;
        if !self.inv_s64_ready {
            self.ws.hs64.prepare_warm(self.m, p);
            self.ws.hs64.q = self.m;
            self.ws.hs64.q_pad = self.q_pad;
            self.ws.hs64.p = p;
            if self.ws.inv_s64.len() < self.q_pad {
                self.ws.inv_s64.resize(self.q_pad, 0.0);
            }
            init_inv_s64_avx2::<0>(
                &self.ws.a_flat,
                &self.ws.slacks_64,
                &self.ws.state,
                &mut self.ws.hs64,
                &mut self.ws.inv_s64[..self.q_pad],
                self.m,
                p,
                self.q_pad,
            );
            self.inv_s64_ready = true;
        }
        ray_shoot_soa_f64_avx2::<T, CAP, 0>(
            &self.ws.hs64,
            &self.ws.inv_s64,
            dir,
            &self.ws.skip_mask,
            p,
        )
    }

    /// Cold fallback for `try_accept_ray_fast` when interval certification does not suffice.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn try_accept_ray_fallback_cold(
        &mut self,
        dir_64: &[f64; CAP],
        f: usize,
        u2_hi_raw: f64,
        sl_f: f64,
        ad_f: f64,
        t_mid_opt: Option<f64>,
    ) -> bool {
        let p = self.p_dyn;
        let t_w = if let Some(t_mid) = t_mid_opt {
            t_mid
        } else {
            let t1 = sl_f / ad_f;
            if !t1.is_finite() || t1 <= 0.0 {
                return false;
            }
            let t2_nom = if u2_hi_raw > 0.0 {
                1.0 / u2_hi_raw
            } else {
                f64::INFINITY
            };
            if t2_nom.is_finite() && t2_nom - t1 <= 1e-13 * t1.max(self.r_eff) {
                return false;
            }
            let dt = if t2_nom.is_finite() {
                (0.5 * (t2_nom - t1)).min(0.5 * self.r_eff + 1e-4)
            } else {
                (0.5 * self.r_eff).clamp(1e-7, 1e-2)
            };
            t1 + dt
        };
        if !t_w.is_finite() || t_w <= 0.0 {
            return false;
        }
        let mut theta_w = [0.0f64; CAP];
        for j in 0..p {
            theta_w[j] = fma_f64_avx2(t_w, dir_64[j], self.ws.cur_theta[j]);
        }
        if self.verify_witness::<0>(f, &theta_w) {
            self.record_kept::<0>(f, &theta_w);
            return true;
        }
        false
    }

    /// Unified Higham interval certification + optional witness-scan fallback for ray shoots.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn certify_ray_interval_and_record<const P_FIXED: usize>(
        &mut self,
        dir_64: &[f64; CAP],
        f: usize,
        ad_f: f64,
        err_ad_f: f64,
        u2_hi_raw: f64,
        unit_pad: f64,
        allow_fallback: bool,
    ) -> bool {
        let p = self.p_eff::<P_FIXED>();
        if f >= self.m || self.ws.state[f] != RowState::Unknown || !u2_hi_raw.is_finite() {
            return false;
        }
        if ad_f <= err_ad_f + 1e-15 {
            return false;
        }
        let sl_f = self.ws.slacks_64[f];
        if !(sl_f > 0.0) || !sl_f.is_finite() {
            return false;
        }
        let rel_ok = self.rel_s_err < 0.05;
        let b_f_abs = self.ws.b_flat[f].abs();
        let err_s_f = if sl_f > 1e-9 * (b_f_abs + 1.0) {
            ((p + 4) as f64)
                * 0.5
                * f64::EPSILON
                * (b_f_abs + (p as f64) * self.cur_theta_inf + 1.0)
        } else {
            4.0 * f64::EPSILON * (b_f_abs + (p as f64) * self.cur_theta_inf + 1.0)
        };
        let t1_hi = ((sl_f + err_s_f) / (ad_f - err_ad_f)) * (1.0 + 4.0 * f64::EPSILON);
        let denom_u2 = u2_hi_raw * unit_pad;
        let t2_lo = if u2_hi_raw > 0.0 {
            if denom_u2 > 0.0 && denom_u2.is_finite() {
                let numer = if rel_ok { 1.0 - self.rel_s_err } else { 1.0 };
                numer / denom_u2
            } else {
                return false;
            }
        } else {
            f64::INFINITY
        };
        if rel_ok && t1_hi.is_finite() && t1_hi < t2_lo {
            let t_mid = if t2_lo.is_finite() {
                let hi_cap = t2_lo.min(3.0 * t1_hi);
                let step = (0.5 * (hi_cap - t1_hi)).min(0.5 * self.r_eff + 1e-4);
                t1_hi + step
            } else {
                t1_hi + (0.5 * self.r_eff).clamp(1e-7, 1e-2)
            };
            let eps_w = ((p + 6) as f64) * f64::EPSILON * (self.cur_theta_inf + t_mid + 1.0);
            let other_margin = if t2_lo.is_finite() {
                self.min_s_64 * ((1.0 - self.rel_s_err) - t_mid * denom_u2)
            } else {
                self.min_s_64 * (1.0 - self.rel_s_err)
            };
            if t_mid > t1_hi && t_mid < t2_lo && t_mid.is_finite() && other_margin > 2.0 * eps_w {
                if t_mid <= 0.0 {
                    return false;
                }
                let mut theta_w = [0.0f64; CAP];
                let mut th_inf = 0.0f64;
                for j in 0..p {
                    let wj = fma_f64_avx2(t_mid, dir_64[j], self.ws.cur_theta[j]);
                    theta_w[j] = wj;
                    th_inf = th_inf.max(wj.abs());
                }
                let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
                let ok = check_witness_row_avx2::<P_FIXED>(
                    self.ws.a_flat.as_ptr().add(f * p),
                    self.ws.b_flat[f],
                    theta_w.as_ptr(),
                    higham_g,
                    (p as f64) * th_inf,
                    true,
                    p,
                );
                if ok {
                    self.record_kept::<P_FIXED>(f, &theta_w);
                }
                return ok;
            }
            return allow_fallback
                && self.try_accept_ray_fallback_cold(
                    dir_64,
                    f,
                    u2_hi_raw,
                    sl_f,
                    ad_f,
                    Some(t_mid),
                );
        }
        allow_fallback && self.try_accept_ray_fallback_cold(dir_64, f, u2_hi_raw, sl_f, ad_f, None)
    }

    #[inline(always)]
    unsafe fn ray_dot_err<const P_FIXED: usize>(
        &self,
        dir_64: &[f64; CAP],
        f: usize,
    ) -> (f64, f64) {
        let p = self.p_eff::<P_FIXED>();
        let row_f = &self.ws.a_flat[f * p..(f + 1) * p];
        let mut ad_f = 0.0f64;
        let mut ad_abs = 0.0f64;
        for j in 0..p {
            ad_f = fma_f64_avx2(row_f[j], dir_64[j], ad_f);
            ad_abs += (row_f[j] * dir_64[j]).abs();
        }
        let err_ad_f = ((p + 4) as f64) * 0.5 * f64::EPSILON * (ad_abs + 1.0);
        (ad_f, err_ad_f)
    }

    /// Inline `O(p)` single-row certification fast path for `cert.certified == true` `f32` rays.
    #[inline(always)]
    unsafe fn try_accept_ray_fast<const P_FIXED: usize>(
        &mut self,
        dir_64: &[f64; CAP],
        f: usize,
        u2_hi_raw: f64,
    ) -> bool {
        if f >= self.m || self.ws.state[f] != RowState::Unknown || !u2_hi_raw.is_finite() {
            return false;
        }
        let (ad_f, err_ad_f) = self.ray_dot_err::<P_FIXED>(dir_64, f);
        self.certify_ray_interval_and_record::<P_FIXED>(
            dir_64,
            f,
            ad_f,
            err_ad_f,
            u2_hi_raw,
            1.0 + 4.0 * (f32::EPSILON as f64),
            true,
        )
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn try_accept_ray(
        &mut self,
        dir_64: &[f64; CAP],
        f: usize,
        u2_hi_raw: f64,
        is_f32_ray: bool,
    ) -> bool {
        if f >= self.m || self.ws.state[f] != RowState::Unknown || !u2_hi_raw.is_finite() {
            return false;
        }
        let (ad_f, err_ad_f) = self.ray_dot_err::<0>(dir_64, f);
        let unit_pad = if is_f32_ray {
            1.0 + 4.0 * (f32::EPSILON as f64)
        } else {
            1.0 + 8.0 * f64::EPSILON
        };
        self.certify_ray_interval_and_record::<0>(
            dir_64, f, ad_f, err_ad_f, u2_hi_raw, unit_pad, true,
        )
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn try_accept_ray_witness(
        &mut self,
        dir_64: &[f64; CAP],
        f: usize,
        raw_u2: f64,
    ) -> bool {
        let p = self.p_dyn;
        if f >= self.m || self.ws.state[f] != RowState::Unknown || !raw_u2.is_finite() {
            return false;
        }
        let row_f = &self.ws.a_flat[f * p..(f + 1) * p];
        let mut ad_f = 0.0f64;
        for j in 0..p {
            ad_f = fma_f64_avx2(row_f[j], dir_64[j], ad_f);
        }
        let sl_f = self.ws.slacks_64[f];
        if ad_f <= 1e-13 || sl_f <= 0.0 {
            return false;
        }
        self.try_accept_ray_fallback_cold(dir_64, f, raw_u2, sl_f, ad_f, None)
    }

    #[inline(always)]
    fn simplex_ctx(&self) -> SimplexCtx32<'_, CAP> {
        SimplexCtx32 {
            hs32: &self.ws.hs32,
            kept_poly: &self.ws.kept[..self.n_kept],
            kc: &self.ws.kept_cols32,
            kb: &self.ws.kept_b32,
            ks: self.kept_stride,
            box_pos32: &self.box_pos32,
            box_neg32: &self.box_neg32,
            box_basis_id: &self.box_basis_id,
            m_poly: self.m,
        }
    }

    #[inline(always)]
    fn hoist_vtx<const P_FIXED: usize>(
        &self,
        vtx: &ClarksonVtx32<T, CAP>,
        h: &mut HoistedBasis64<CAP>,
    ) {
        let p = self.p_eff::<P_FIXED>();
        hoist_basis_in_place::<T, CAP, P_FIXED>(
            vtx,
            h,
            &self.ws.a_flat,
            &self.ws.b_flat,
            &self.ws.row_err_flat,
            &self.cert_lb_poly,
            &self.cert_ub_poly,
            self.unit_cert_bnd,
            self.m,
            p,
        );
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn refresh_vtx(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        out_lu: &mut CachedBasisLu<CAP>,
    ) -> bool {
        let p = self.p_dyn;
        let mut basis_usz = [0usize; CAP];
        for k in 0..p {
            basis_usz[k] = vtx.basis[k] as usize;
        }
        if !solve_basis_lu_tile::<T, CAP, 0>(
            self.ws,
            &basis_usz,
            &self.box_pos64,
            &self.box_neg64,
            self.m,
            p,
            self.outer_box_bound,
            out_lu,
        ) {
            vtx.valid = false;
            return false;
        }
        for j in 0..p {
            vtx.bt[j] = [0.0; CAP];
        }
        vtx.nrm2 = [1.0; CAP];
        let b_ptr = out_lu.b_rows_ptr();
        let x64_sol = out_lu.x_64_copy();
        for k in 0..p {
            let mut n2 = 0.0f32;
            let row_off = k * CAP;
            for j in 0..p {
                let v = (*b_ptr.add(row_off + j)) as f32;
                vtx.bt[j][k] = v;
                n2 = fma_f32_avx2(v, v, n2);
            }
            if !n2.is_finite() || n2 <= 1e-24 {
                vtx.valid = false;
                out_lu.valid = false;
                return false;
            }
            vtx.nrm2[k] = n2;
        }
        vtx.x = [0.0; CAP];
        for j in 0..p {
            let vx = (x64_sol[j] * self.scale_x) as f32;
            if !vx.is_finite() {
                vtx.valid = false;
                out_lu.valid = false;
                return false;
            }
            vtx.x[j] = vx;
        }
        vtx.piv_since = 0;
        vtx.sl_n = u8::MAX;
        vtx.sl_age = 0;
        vtx.cone_scanned = false;
        vtx.dom_scanned = false;
        vtx.nrm_valid = true;
        vtx.valid = true;
        true
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn repair_vtx_impl<const P_FIXED: usize>(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        scratch_lu: &mut CachedBasisLu<CAP>,
        first_enter: Option<usize>,
        c_dir: &[f32; CAP],
        central_yk_ready: bool,
        yk_precomputed: bool,
        with_f64_rescue: bool,
        repair_fn: RepairCutFn<T, CAP>,
    ) -> (bool, bool) {
        let p = self.p_eff::<P_FIXED>();
        let s_ctx = self.simplex_ctx();
        let saved_basis = vtx.basis;
        let saved_piv = vtx.piv_since;
        let (ok, c_exact) = repair_fn(
            vtx,
            &s_ctx,
            first_enter,
            c_dir,
            central_yk_ready,
            yk_precomputed,
            p,
        );
        if ok {
            return (true, c_exact);
        }
        if with_f64_rescue && (saved_piv > 0 || vtx.piv_since > 0) {
            if saved_piv > 0 {
                vtx.basis = saved_basis;
            }
            if self.refresh_vtx(vtx, scratch_lu) {
                scratch_lu.valid = false;
                let c_rep2 = basis_cone_interior_dir_avx2::<T, CAP, P_FIXED>(vtx, &s_ctx, p);
                let fe2 = if saved_piv > 0 { first_enter } else { None };
                let (ok2, _) = repair_fn(vtx, &s_ctx, fe2, &c_rep2, true, false, p);
                return (ok2, false);
            }
        }
        (false, false)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn repair_vtx<const P_FIXED: usize>(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        scratch_lu: &mut CachedBasisLu<CAP>,
        first_enter: Option<usize>,
        c_dir: &[f32; CAP],
        central_yk_ready: bool,
        yk_precomputed: bool,
        with_f64_rescue: bool,
    ) -> (bool, bool) {
        self.repair_vtx_impl::<P_FIXED>(
            vtx,
            scratch_lu,
            first_enter,
            c_dir,
            central_yk_ready,
            yk_precomputed,
            with_f64_rescue,
            repair_single_cut_outlined::<T, CAP, P_FIXED>,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn maximize_vtx<const P_FIXED: usize>(
        &mut self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        cached_lu: &mut CachedBasisLu<CAP>,
        a_cand: &[f32; CAP],
        s_c: f32,
        allow_early: bool,
        allow_early_farkas: bool,
        early_farkas_box_scale: f32,
        yk_ready: bool,
        count_lp: bool,
    ) -> (Option<MaxCandF32<CAP>>, bool) {
        let p = self.p_eff::<P_FIXED>();
        if count_lp {
            self.lp_calls += 1;
        }
        let saved_basis = vtx.basis;
        let saved_piv = vtx.piv_since;
        let mut cur_yk_ready = yk_ready;
        for attempt in 0..2 {
            let out = {
                let MinrepWorkspace {
                    ref hs32,
                    ref kept,
                    ref kept_cols32,
                    ref kept_b32,
                    ref mut kept_sl_buf,
                    ref mut kept_ad_buf,
                    ..
                } = *self.ws;
                let s_ctx = SimplexCtx32 {
                    hs32,
                    kept_poly: &kept[..self.n_kept],
                    kc: kept_cols32,
                    kb: kept_b32,
                    ks: self.kept_stride,
                    box_pos32: &self.box_pos32,
                    box_neg32: &self.box_neg32,
                    box_basis_id: &self.box_basis_id,
                    m_poly: self.m,
                };
                if T == 1 && P_FIXED > 0 && P_FIXED <= 7 {
                    maximize_cand_impl::<T, CAP, P_FIXED>(
                        vtx,
                        &s_ctx,
                        kept_sl_buf,
                        kept_ad_buf,
                        a_cand,
                        s_c,
                        allow_early,
                        allow_early_farkas,
                        early_farkas_box_scale,
                        cur_yk_ready,
                        p,
                    )
                } else {
                    maximize_cand_outlined::<T, CAP, P_FIXED>(
                        vtx,
                        &s_ctx,
                        kept_sl_buf,
                        kept_ad_buf,
                        a_cand,
                        s_c,
                        allow_early,
                        allow_early_farkas,
                        early_farkas_box_scale,
                        cur_yk_ready,
                        p,
                    )
                }
            };
            if attempt == 1 || out.is_some() || saved_piv == 0 {
                return (out, attempt == 1);
            }
            vtx.basis = saved_basis;
            if !self.refresh_vtx(vtx, cached_lu) {
                return (None, false);
            }
            cur_yk_ready = false;
        }
        unreachable!()
    }

    #[inline(always)]
    fn resolve_cert_params<const P_FIXED: usize>(
        &self,
        vtx: &ClarksonVtx32<T, CAP>,
        cand: usize,
    ) -> Option<(bool, bool, &[f64; CAP], &[f64; CAP], f64, &[[f64; 2]; CAP])> {
        let p = self.p_eff::<P_FIXED>();
        let side = self.ws.dom_box_side[cand] as usize;
        let mut strict_lt = false;
        if side < 2 * p {
            let virt_id = (self.m + side) as u16;
            for k in 0..p {
                let bk = vtx.basis[k];
                if bk == virt_id {
                    return None;
                }
                let bku = bk as usize;
                if bku >= self.m {
                    let bside = bku - self.m;
                    if bside < 2 * p && self.kept_dom_side_row[bside >> 1][bside & 1] == u16::MAX {
                        strict_lt = true;
                    }
                }
            }
            Some((
                true,
                strict_lt,
                &self.cert_lb_unit,
                &self.cert_ub_unit,
                self.unit_cert_bnd,
                &self.virt_bnd_unit,
            ))
        } else if !self.ws.touches_dom[cand] {
            Some((
                false,
                false,
                &self.cert_lb_poly,
                &self.cert_ub_poly,
                self.poly_cert_bnd,
                &self.virt_bnd_poly,
            ))
        } else {
            Some((
                true,
                false,
                &self.cert_lb_unit,
                &self.cert_ub_unit,
                self.unit_cert_bnd,
                &self.virt_bnd_unit,
            ))
        }
    }

    #[inline(always)]
    fn make_cone_cert<'b>(
        &'b self,
        h: &'b HoistedBasis64<CAP>,
        clb: &'b [f64; CAP],
        cub: &'b [f64; CAP],
        y32: &'b [f32; CAP],
        cand: usize,
        err_cand: f64,
        cert_bnd: f64,
        p: usize,
        tdom: bool,
        strict_lt: bool,
    ) -> ConeCertCtx<'b, CAP> {
        ConeCertCtx {
            hoisted: h,
            a_cand64: &self.ws.a_flat[cand * p..],
            cert_lb: clb,
            cert_ub: cub,
            y32,
            b_cand64: self.ws.b_flat[cand],
            err_cand64: err_cand.max(0.0),
            b_dom: cert_bnd,
            max_row_err: self.max_row_err,
            p_dyn: p,
            touches_dom: tdom,
            zero_in_box: tdom || self.zero_in_poly_box,
            strict_lt,
        }
    }

    /// Fast hoisted-only `f64` Farkas certification (never runs `f64` LU; used for `EarlyFarkas`).
    #[inline(always)]
    unsafe fn certify_red_fast_only<const P_FIXED: usize>(
        &self,
        vtx: &ClarksonVtx32<T, CAP>,
        h: &mut HoistedBasis64<CAP>,
        y32: &[f32; CAP],
        cand: usize,
    ) -> bool {
        let p = self.p_eff::<P_FIXED>();
        let Some((tdom, strict_lt, clb, cub, cert_bnd, _)) =
            self.resolve_cert_params::<P_FIXED>(vtx, cand)
        else {
            return false;
        };
        if !h.valid {
            self.hoist_vtx::<P_FIXED>(vtx, h);
        }
        let err_cand = self.ws.row_err_flat[cand];
        if !err_cand.is_finite() {
            return false;
        }
        let cert = self.make_cone_cert(
            &*h, clb, cub, y32, cand, err_cand, cert_bnd, p, tdom, strict_lt,
        );
        cone_bound_hoisted_outlined_fast_avx2::<T, CAP, P_FIXED>(
            vtx,
            &cert,
            tdom || self.sym_poly_box,
        )
    }

    #[inline(always)]
    unsafe fn certify_red_hot<const P_FIXED: usize>(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        h: &mut HoistedBasis64<CAP>,
        cached_lu: &mut CachedBasisLu<CAP>,
        y32_opt: Option<&[f32; CAP]>,
        cand: usize,
    ) -> (bool, bool) {
        let p = self.p_eff::<P_FIXED>();
        let Some((tdom, strict_lt, clb, cub, cert_bnd, _)) =
            self.resolve_cert_params::<P_FIXED>(vtx, cand)
        else {
            return (false, false);
        };
        if let Some(y32) = y32_opt {
            if !h.valid {
                self.hoist_vtx::<P_FIXED>(vtx, h);
            }
            let err_cand = self.ws.row_err_flat[cand];
            if err_cand.is_finite() {
                let cert = self.make_cone_cert(
                    &*h, clb, cub, y32, cand, err_cand, cert_bnd, p, tdom, strict_lt,
                );
                let (ok, skip_lu) = cone_bound_hoisted_avx2::<T, CAP, P_FIXED, true>(
                    vtx,
                    &cert,
                    tdom || self.sym_poly_box,
                );
                if ok {
                    return (true, false);
                }
                if skip_lu {
                    return (false, false);
                }
            }
        }
        (
            self.certify_red_after_fast(
                vtx,
                h,
                cached_lu,
                cand,
                y32_opt.is_some(),
                tdom,
                strict_lt,
            ),
            true,
        )
    }

    /// Cold non-`P_FIXED` fallback for the rare `v_cand <= 0.0` backstop in `clarkson_f32_avx2`.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn certify_red_cold(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        h: &mut HoistedBasis64<CAP>,
        cached_lu: &mut CachedBasisLu<CAP>,
        y32_opt: Option<&[f32; CAP]>,
        cand: usize,
    ) -> bool {
        self.certify_red_hot::<0>(vtx, h, cached_lu, y32_opt, cand)
            .0
    }

    /// Run `fbbt_dom_box_f64` over kept polyhedral cuts and mark strictly dominated unit-box walls redundant.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn run_fbbt_dom_box(&mut self) {
        let p = self.p_dyn;
        let m = self.m;
        let t_cdom = mr_prof_start();
        let fbbt_killed = fbbt_dom_box_f64_with_l1(
            &self.ws.a_flat,
            &self.ws.b_flat,
            &self.ws.row_err_flat,
            Some(&self.ws.a_l1_flat),
            &self.ws.kept[..self.n_kept],
            &self.undec_dom_rows[..p],
            self.undec_dom_mask,
            self.unit_cert_bnd,
            m,
            p,
        );
        mr_prof_stop(MinrepSubBucket::ConeDom, t_cdom);
        let mut km = fbbt_killed;
        while km != 0 {
            let side = km.trailing_zeros() as usize;
            km &= km - 1;
            let r = self.undec_dom_rows[side >> 1][side & 1] as usize;
            if r < m && self.ws.state[r] == RowState::Unknown {
                self.mark_redundant::<0>(r);
            }
        }
        self.fbbt_last_n_kept = self.n_kept;
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn certify_red_after_fast(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        h: &mut HoistedBasis64<CAP>,
        cached_lu: &mut CachedBasisLu<CAP>,
        cand: usize,
        try_refresh: bool,
        tdom: bool,
        strict_lt: bool,
    ) -> bool {
        let p = self.p_dyn;
        if try_refresh && vtx.piv_since >= 4 && !cached_lu.valid {
            let basis_snap = vtx.basis;
            if self.refresh_vtx(vtx, cached_lu) {
                h.invalidate();
            } else {
                vtx.basis = basis_snap;
                return false;
            }
        }
        let (clb, cub, cert_bnd, cert_virt) = if !tdom {
            (
                &self.cert_lb_poly,
                &self.cert_ub_poly,
                self.poly_cert_bnd,
                &self.virt_bnd_poly,
            )
        } else {
            (
                &self.cert_lb_unit,
                &self.cert_ub_unit,
                self.unit_cert_bnd,
                &self.virt_bnd_unit,
            )
        };
        certify_exact_lu_tile::<T, CAP, 0>(
            self.ws,
            &vtx.basis,
            cached_lu,
            &self.box_pos64,
            &self.box_neg64,
            cert_virt,
            clb,
            cub,
            self.m,
            p,
            self.outer_box_bound,
            cert_bnd,
            cand,
            strict_lt,
        )
    }

    #[inline(always)]
    unsafe fn eval_cand_viol_64<const P_FIXED: usize>(
        &self,
        cand: usize,
        x_64: &[f64; CAP],
    ) -> f64 {
        let p = self.p_eff::<P_FIXED>();
        let row_c = &self.ws.a_flat[cand * p..(cand + 1) * p];
        let mut dot_c = 0.0f64;
        let mut abs_c = 0.0f64;
        let mut theta_v = [0.0f64; CAP];
        for j in 0..p {
            let tvj = self.ws.cur_theta[j] + x_64[j];
            theta_v[j] = tvj;
            dot_c = fma_f64_avx2(row_c[j], tvj, dot_c);
            abs_c += (row_c[j] * tvj).abs();
        }
        let bc = self.ws.b_flat[cand];
        let v_cand = dot_c - bc;
        if v_cand.abs() <= 1e-12 * (abs_c + bc.abs() + 1.0) {
            neumaier_dot_avx2::<P_FIXED>(row_c.as_ptr(), theta_v.as_ptr(), p) - bc
        } else {
            v_cand
        }
    }

    #[inline(always)]
    unsafe fn refine_or_lu_x64<const P_FIXED: usize>(
        &self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        cached_lu: &mut CachedBasisLu<CAP>,
        _cand: usize,
    ) -> Option<[f64; CAP]> {
        let p = self.p_eff::<P_FIXED>();
        if cached_lu.valid {
            return Some(cached_lu.x_64_copy());
        }
        if vtx.valid {
            if let Some(x) = refine_x_basis_tile_tol::<T, CAP, P_FIXED>(
                self.ws,
                &vtx.basis,
                &vtx.bt,
                &vtx.x,
                &self.box_pos64,
                &self.box_neg64,
                self.m,
                p,
                self.inv_scale_x,
                1e-8,
            ) {
                return Some(x);
            }
        }
        let mut basis_usz = [0usize; CAP];
        for k in 0..p {
            basis_usz[k] = vtx.basis[k] as usize;
        }
        if solve_basis_lu_tile::<T, CAP, 0>(
            self.ws,
            &basis_usz,
            &self.box_pos64,
            &self.box_neg64,
            self.m,
            p,
            self.outer_box_bound,
            cached_lu,
        ) && cached_lu.valid
        {
            Some(cached_lu.x_64_copy())
        } else {
            None
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn accept_witness_or_ray_from_x64(
        &mut self,
        x_64: &[f64; CAP],
        v_cand: f64,
        cand: usize,
        f32_best_row: usize,
    ) -> (Option<usize>, Option<usize>) {
        let p = self.p_dyn;
        let is_other_undec_poly = f32_best_row < self.m
            && f32_best_row != cand
            && self.ws.state[f32_best_row] == RowState::Unknown
            && self.ws.dom_box_side[f32_best_row] == u8::MAX;
        if !is_other_undec_poly {
            let s_pos = self.ws.slacks_64[cand].max(0.0);
            let t_cross = s_pos / (s_pos + v_cand);
            let t_try = t_cross + 0.5 * (1.0 - t_cross).min(2e-4);
            let mut theta_w = [0.0f64; CAP];
            for j in 0..p {
                theta_w[j] = fma_f64_avx2(t_try, x_64[j], self.ws.cur_theta[j]);
            }
            if self.verify_witness::<0>(cand, &theta_w) {
                self.record_kept::<0>(cand, &theta_w);
                return (Some(cand), None);
            }
        }
        let mut nrm2 = 0.0f64;
        for j in 0..p {
            nrm2 = fma_f64_avx2(x_64[j], x_64[j], nrm2);
        }
        let nrm = nrm2.sqrt();
        let mut kept_hit = None;
        if nrm.is_finite() && nrm > 1e-15 {
            let inv_n = 1.0 / nrm;
            let mut dir64 = [0.0f64; CAP];
            for j in 0..p {
                dir64[j] = x_64[j] * inv_n;
            }
            let (h_opt, _, u2_hi) = self.ray_shoot_f64(&dir64);
            if let Some(h) = h_opt {
                if self.ws.state[h] == RowState::Unknown {
                    if self.try_accept_ray(&dir64, h, u2_hi, false) {
                        return (Some(h), None);
                    }
                } else if self.ws.state[h] == RowState::Kept {
                    kept_hit = Some(h);
                }
            }
            // Deterministic jitter rays to break 2-facet ridge/corner ties with 100% Higham `f64` proof.
            let row_c = self.ws.a_flat.as_ptr().add(cand * p);
            let mut dir_j = [0.0f64; CAP];
            for (attempt, eps) in [(0usize, 1e-5_f64), (1, 1e-4_f64), (2, 1e-3_f64)] {
                let mut dn2 = 0.0f64;
                for j in 0..p {
                    let pat = (((j * 7 + attempt * 13 + 3) & 15) as f64) * 0.125 - 0.9375;
                    let dj = fma_f64_avx2(eps, pat, dir64[j]);
                    dir_j[j] = dj;
                    dn2 = fma_f64_avx2(dj, dj, dn2);
                }
                let dn = dn2.sqrt();
                if !dn.is_finite() || dn <= 1e-15 {
                    continue;
                }
                let inv_dn = 1.0 / dn;
                let mut adc = 0.0f64;
                for j in 0..p {
                    dir_j[j] *= inv_dn;
                    adc = fma_f64_avx2(*row_c.add(j), dir_j[j], adc);
                }
                if adc <= 0.0 {
                    continue;
                }
                let (hj_opt, _, uj2_hi) = self.ray_shoot_f64(&dir_j);
                if let Some(hj) = hj_opt {
                    if self.ws.state[hj] == RowState::Unknown {
                        if self.try_accept_ray(&dir_j, hj, uj2_hi, false) {
                            return (Some(hj), None);
                        }
                    } else if kept_hit.is_none() && self.ws.state[hj] == RowState::Kept {
                        kept_hit = Some(hj);
                    }
                }
            }
        }
        (None, kept_hit)
    }

    #[inline(always)]
    fn cone_scan_ctx<'b>(
        &'b mut self,
        hoisted: &'b mut HoistedBasis64<CAP>,
    ) -> ConeScanCtx<'b, CAP> {
        let p = self.p_dyn;
        ConeScanCtx {
            hoisted,
            ws: self.ws,
            box_pos32: &self.box_pos32,
            box_neg32: &self.box_neg32,
            cert_lb_poly: &self.cert_lb_poly,
            cert_ub_poly: &self.cert_ub_poly,
            cert_lb_unit: &self.cert_lb_unit,
            cert_ub_unit: &self.cert_ub_unit,
            undec_dom_rows: &mut self.undec_dom_rows,
            undec_dom_mask: &mut self.undec_dom_mask,
            m_poly: self.m,
            p_dyn: p,
            poly_cert_bnd: self.poly_cert_bnd,
            unit_cert_bnd: self.unit_cert_bnd,
            max_row_err: self.max_row_err,
            scale32: self.scale32,
            dom_box_base_coeff: self.dom_box_base_coeff,
            s_bas_min_cached: 0.0,
            sym_poly_box: self.sym_poly_box,
            zero_in_poly_box: self.zero_in_poly_box,
            inv_s64_ready: self.inv_s64_ready,
        }
    }

    /// Zero-relax unit-box witness certification along exact basis edge `d = B^{-1} e_{k_virt}`.
    #[inline(always)]
    unsafe fn try_dom_zero_relax_witness<const P_FIXED: usize>(
        &mut self,
        pool: &[ClarksonVtx32<T, CAP>],
        act_s: usize,
        cand: usize,
        cand_side: usize,
        k_virt: usize,
        s_c32: f32,
    ) -> Option<usize> {
        debug_assert_eq!(self.ws.n_undec, 0);
        if T > 1 && self.ws.n_undec != 0 {
            return None;
        }
        let p = self.p_eff::<P_FIXED>();
        let dim = cand_side >> 1;
        let is_pos = (cand_side & 1) == 0;
        let mut d_edge = [0.0f32; CAP];
        for j in 0..p {
            let dj = pool[act_s].bt[j][k_virt];
            d_edge[j] = dj;
            if !dj.is_finite() {
                return None;
            }
        }
        let d_sign = if is_pos { d_edge[dim] } else { -d_edge[dim] };
        if !(d_sign > 0.5_f32) {
            return None;
        }
        let sc64 = s_c32 as f64;
        for (c_x, c_d_mul) in [(0.995_f64, 7.5e-3_f64), (0.9998_f64, 3.0e-4_f64)] {
            let c_d = c_d_mul * sc64;
            let mut theta_w = [0.0f64; CAP];
            for j in 0..p {
                let xwj = fma_f64_avx2(c_d, d_edge[j] as f64, c_x * (pool[act_s].x[j] as f64));
                theta_w[j] = fma_f64_avx2(xwj, self.inv_scale_x, self.ws.cur_theta[j]);
            }
            if self.verify_witness_dom_tail(cand, cand_side, &theta_w) {
                self.record_kept::<P_FIXED>(cand, &theta_w);
                return Some(cand);
            }
        }
        None
    }

    /// Cold witness check after a degenerate single-wall unit-box relaxation (`< 0.2%` of iterations).
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn try_relaxed_dom_witness_cold(
        &mut self,
        vtx: &ClarksonVtx32<T, CAP>,
        cand: usize,
        cand_side: usize,
    ) -> Option<usize> {
        let p = self.p_dyn;
        let dim = cand_side >> 1;
        let ad_c = if (cand_side & 1) == 0 {
            (vtx.x[dim] as f64) * self.inv_scale_x
        } else {
            -(vtx.x[dim] as f64) * self.inv_scale_x
        };
        let sl_c = self.ws.slacks_64[cand];
        if ad_c > sl_c && sl_c > 0.0 {
            let t1 = sl_c / ad_c;
            if t1.is_finite() && t1 > 0.0 && 1.0 - t1 > 1e-13 * t1.max(self.r_eff) {
                let dt = (0.5 * (1.0 - t1)).min(0.5 * self.r_eff + 1e-4);
                let t_w = t1 + dt;
                let mut theta_w = [0.0f64; CAP];
                for j in 0..p {
                    let dxj = (vtx.x[j] as f64) * self.inv_scale_x;
                    theta_w[j] = fma_f64_avx2(t_w, dxj, self.ws.cur_theta[j]);
                }
                if self.verify_witness::<0>(cand, &theta_w) {
                    self.record_kept::<0>(cand, &theta_w);
                    return Some(cand);
                }
            }
        }
        None
    }

    /// Cold degenerate single-wall relax fallback for unit-box candidates (kept out of hot loop I-cache).
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dom_relax_fallback_cold(
        &mut self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        pool_x: &mut PoolXCache<CAP>,
        act_s: usize,
        hoisted: &mut HoistedBasis64<CAP>,
        cached_b_inv_64: &mut CachedBasisLu<CAP>,
        cand_side: usize,
        k_virt: usize,
        a_cand32: &[f32; CAP],
        s_c32: f32,
        relaxed_dom: &mut Option<(usize, bool, f64, f32)>,
        pre_max: &mut Option<MaxCandF32<CAP>>,
        init_yk_ready: &mut bool,
        repair_fn: RepairCutFn<T, CAP>,
    ) -> bool {
        let p = self.p_dyn;
        let dim = cand_side >> 1;
        let is_pos = (cand_side & 1) == 0;
        let relax_bnd = self.outer_box_bound;
        let (b64_slot, b32_slot, th_sgn) = if is_pos {
            (
                &mut self.box_pos64[dim],
                &mut self.box_pos32[dim],
                -self.ws.cur_theta[dim],
            )
        } else {
            (
                &mut self.box_neg64[dim],
                &mut self.box_neg32[dim],
                self.ws.cur_theta[dim],
            )
        };
        let (old_b64, old_b32) = (*b64_slot, *b32_slot);
        let nb64 = (relax_bnd + th_sgn).max(1e-13);
        let relax_b32 = (nb64 * self.scale_x) as f32;
        *b64_slot = nb64;
        *b32_slot = relax_b32;
        *relaxed_dom = Some((dim, is_pos, old_b64, old_b32));
        if k_virt < p {
            hoisted.invalidate();
            cached_b_inv_64.valid = false;
            let d32 = relax_b32 - old_b32;
            let mut new_x = vtx.x;
            let mut all_fin = true;
            for j in 0..p {
                let xj = fma_f32_avx2(d32, vtx.bt[j][k_virt], new_x[j]);
                new_x[j] = xj;
                if !xj.is_finite() {
                    all_fin = false;
                    break;
                }
            }
            let mut shift_ok = false;
            if all_fin {
                vtx.x = new_x;
                vtx.sl_n = u8::MAX;
                vtx.sl_age = 0;
                vtx.cone_scanned = false;
                vtx.dom_scanned = false;
                vtx.yk = [0.0; CAP];
                vtx.yk[k_virt] = 1.0;
                let x_inf_s = x_inf_avx2::<T, CAP, 0>(vtx, p);
                let viol_opt = {
                    let s_ctx = self.simplex_ctx();
                    price_kept_violated_avx2::<T, CAP, 0>(vtx, &s_ctx, x_inf_s, false, p)
                };
                if let Some((vr, _, _)) = viol_opt {
                    let (rep_ok, c_exact) = self.repair_vtx_impl::<0>(
                        vtx,
                        cached_b_inv_64,
                        Some(vr),
                        a_cand32,
                        false,
                        true,
                        true,
                        repair_fn,
                    );
                    if rep_ok {
                        shift_ok = true;
                        pool_x.sync_slot::<T, 0>(act_s, vtx, p);
                        if c_exact {
                            *pre_max = build_pre_max_after_repair::<T, CAP, 0>(
                                vtx, a_cand32, s_c32, false, false, true, p,
                            );
                        }
                    }
                } else {
                    shift_ok = true;
                    pool_x.sync_slot::<T, 0>(act_s, vtx, p);
                    *pre_max = Some(MaxCandF32::Violated(0, false));
                }
            }
            if !shift_ok {
                let mut c_fb = [0.0f32; CAP];
                for j in 0..p {
                    let mag = 1.0_f32 + 0.03125_f32 * (j as f32);
                    c_fb[j] = if a_cand32[j] < 0.0 { -mag } else { mag };
                }
                vtx.init_corner::<0>(
                    &self.box_basis_id,
                    &self.box_pos32,
                    &self.box_neg32,
                    &c_fb,
                    p,
                );
                let (rep_ok, _) = if self.n_kept == 0 {
                    (true, false)
                } else {
                    self.repair_vtx_impl::<0>(
                        vtx,
                        cached_b_inv_64,
                        None,
                        &c_fb,
                        false,
                        true,
                        true,
                        repair_fn,
                    )
                };
                if !rep_ok {
                    vtx.valid = false;
                    pool_x.clear_slot(act_s);
                    return false;
                }
                pool_x.sync_slot::<T, 0>(act_s, vtx, p);
            }
        } else {
            let sign_v = _mm256_set1_ps(-0.0_f32);
            for t in 0..T {
                let off = 8 * t;
                let bt_d = _mm256_load_ps(vtx.bt[dim].as_ptr().add(off));
                let yv = if is_pos {
                    bt_d
                } else {
                    _mm256_xor_ps(bt_d, sign_v)
                };
                _mm256_store_ps(vtx.yk.as_mut_ptr().add(off), yv);
            }
            *init_yk_ready = true;
        }
        true
    }

    /// Cold repair when a ray hits an already-kept row violated by `vtx.x` (returns `0=skip, 1=continue, 2=defer`).
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn repair_kept_hit_cold(
        &mut self,
        vtx: &mut ClarksonVtx32<T, CAP>,
        pool_x: &mut PoolXCache<CAP>,
        act_s: usize,
        hoisted: &mut HoistedBasis64<CAP>,
        cached_b_inv_64: &mut CachedBasisLu<CAP>,
        kept_row: usize,
        check_viol: bool,
        a_cand32: &[f32; CAP],
        s_c32: f32,
        early_stopped: bool,
        allow_early: &mut bool,
        cut_iter: usize,
        pre_max: &mut Option<MaxCandF32<CAP>>,
        repair_fn: RepairCutFn<T, CAP>,
    ) -> u8 {
        let p = self.p_dyn;
        let best_side = self.ws.dom_box_side[kept_row] as usize;
        let rep_r = if self.clamp_dom_box && best_side < 2 * p {
            self.m + best_side
        } else {
            kept_row
        };
        if vtx.is_in_basis::<0>(rep_r, p) {
            return 0;
        }
        if check_viol {
            let (d_kr, b_kr) = vtx.row_dot_x::<0>(
                &self.ws.hs32,
                &self.box_pos32,
                &self.box_neg32,
                self.m,
                p,
                rep_r,
            );
            if !(d_kr - b_kr > slack_viol_tol_f32(b_kr, vtx.x_inf::<0>(p), p)) {
                return 0;
            }
        }
        if cut_iter + 1 >= MAX_INLINE_CUTS {
            return 2;
        }
        let prev_basis = vtx.basis;
        hoisted.invalidate();
        cached_b_inv_64.valid = false;
        let (c_rep, yk_ready) = if early_stopped && check_viol {
            let s_ctx = self.simplex_ctx();
            (
                basis_cone_interior_dir_avx2::<T, CAP, 0>(vtx, &s_ctx, p),
                true,
            )
        } else {
            (*a_cand32, false)
        };
        let (rep_ok, c_exact) = self.repair_vtx_impl::<0>(
            vtx,
            cached_b_inv_64,
            Some(rep_r),
            &c_rep,
            yk_ready,
            !early_stopped,
            true,
            repair_fn,
        );
        if !rep_ok {
            vtx.valid = false;
            pool_x.clear_slot(act_s);
            return 2;
        }
        pool_x.sync_slot::<T, 0>(act_s, vtx, p);
        if vtx.basis[..p] == prev_basis[..p] {
            if early_stopped && *allow_early {
                *allow_early = false;
                return 1;
            }
            return 2;
        }
        if let Some(pm) = build_pre_max_after_repair::<T, CAP, 0>(
            vtx,
            a_cand32,
            s_c32,
            early_stopped,
            *allow_early,
            c_exact,
            p,
        ) {
            *pre_max = Some(pm);
        }
        1
    }

    /// Chebyshev ball tangency 0-LP seeding reusing `verify_witness` and `record_kept`.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn seed_cheb_tangency_avx2(&mut self, min_s_64: f64) {
        let p = self.p_dyn;
        let mut cands = [0usize; 33];
        let n_cands = collect_cheb_tangency_cands(self.ws, self.m, p, min_s_64, &mut cands);
        if n_cands == 0 {
            return;
        }
        let mut theta_w = [0.0f64; CAP];
        for ci in 0..n_cands {
            let r = cands[ci];
            if self.ws.state[r] != RowState::Unknown {
                continue;
            }
            let s_i = self.ws.slacks_64[r];
            if !s_i.is_finite() || s_i <= 0.0 {
                continue;
            }
            let b_abs = self.ws.b_flat[r].abs();
            let eps_floor =
                64.0 * ((p + 4) as f64) * f64::EPSILON * (1.0 + self.cur_theta_inf + s_i + b_abs);
            let eps = (1e-3 * s_i).max(eps_floor).min(1e-4);
            let step = s_i + eps;
            if !step.is_finite() || step <= s_i {
                continue;
            }
            let a_row = self.ws.a_flat.as_ptr().add(r * p);
            for j in 0..p {
                theta_w[j] = fma_f64_avx2(step, *a_row.add(j), self.ws.cur_theta[j]);
            }
            if self.verify_witness::<0>(r, &theta_w) {
                self.record_kept::<0>(r, &theta_w);
            }
        }
    }

    /// Single-anchor parent-witness certification (`O(p)` zero-scan fast path on exact 1-bit KKT transitions).
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
    unsafe fn certify_parent_anchor_hints(&mut self, min_s_64: f64) {
        let p = self.p_dyn;
        let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
        let n_hints = self.ws.hint_entries.len();
        for hi in 0..n_hints {
            let (f, anchor_off, p_len, exact_1bit) = self.ws.hint_entries[hi];
            if f >= self.m || self.ws.state[f] != RowState::Unknown || p_len as usize != p {
                continue;
            }
            let a_start = anchor_off as usize;
            let b_f = self.ws.b_flat[f];
            let mut dot_a = 0.0f64;
            for j in 0..p {
                dot_a = fma_f64_avx2(
                    self.ws.a_flat[f * p + j],
                    self.ws.hint_anchors_flat[a_start + j],
                    dot_a,
                );
            }
            let r0 = b_f - dot_a;
            if !r0.is_finite() || r0.abs() > 1e-4 {
                continue;
            }
            if exact_1bit
                && min_s_64 >= 1e-9
                && self.ws.copy_head[f] == u32::MAX
                && self.ws.dom_box_side[f] == u8::MAX
                && r0.abs() <= 1e-7 * (1.0 + b_f.abs())
            {
                self.record_kept_no_wit::<0>(f);
                continue;
            }
            let err_f = self.ws.row_err_flat[f];
            if !err_f.is_finite() {
                continue;
            }
            let mut pt_on_f = [0.0f64; CAP];
            for j in 0..p {
                pt_on_f[j] = fma_f64_avx2(
                    r0,
                    self.ws.a_flat[f * p + j],
                    self.ws.hint_anchors_flat[a_start + j],
                );
            }
            let s_min_other = min_other_slack_capped_f64_avx2(
                &self.ws.hs32,
                &self.ws.a_flat,
                &self.ws.b_flat,
                &self.ws.row_err_flat,
                &self.ws.cur_theta,
                &self.ws.state,
                self.m,
                p,
                self.scale_x,
                self.max_row_err,
                f,
                &pt_on_f,
                4e-6,
            );
            if s_min_other <= 0.0 || !s_min_other.is_finite() {
                continue;
            }
            let step = (0.25 * s_min_other).min(1e-6);
            let mut theta_w = [0.0f64; CAP];
            let mut th_inf = 0.0f64;
            for j in 0..p {
                let wj = fma_f64_avx2(step, self.ws.a_flat[f * p + j], pt_on_f[j]);
                theta_w[j] = wj;
                th_inf = th_inf.max(wj.abs());
            }
            let eps_w = ((p + 6) as f64) * f64::EPSILON * (th_inf + 1.0);
            if 0.75 * s_min_other <= 2.0 * eps_w {
                continue;
            }
            if check_witness_row_avx2::<0>(
                self.ws.a_flat.as_ptr().add(f * p),
                b_f + err_f.max(0.0),
                theta_w.as_ptr(),
                higham_g,
                (p as f64) * th_inf,
                true,
                p,
            ) {
                self.record_kept::<0>(f, &theta_w);
            }
        }
    }

    /// Inline setup + initial seeding (eliminates per-region Win64 `sret` copy of `ClarksonRun`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn init_and_seed_avx2<const P_FIXED: usize>(
        ws: &'a mut MinrepWorkspace,
        m: usize,
        p_dyn: usize,
        init_kept: usize,
        outer_box_bound: f64,
        has_unit_box: bool,
        min_s_64: f64,
        r_c: f64,
    ) -> Self {
        let p = eff_p::<P_FIXED>(p_dyn);
        let q_pad = align_up(m, LANE_ALIGN);
        let kept_stride = align_up(m.max(8), 8);
        let scale_x = if min_s_64 > 0.0 && min_s_64 < 1e-4 {
            (1.0 / min_s_64.max(1e-14)).min(1e14)
        } else {
            1.0
        };

        let hs32_ready = ws.hs32_ready;
        ws.hs32_ready = false;
        prep_f32_soa_avx2(
            &ws.a_flat,
            &ws.slacks_64,
            &mut ws.hs32,
            hs32_ready,
            &mut ws.inv_s32[..q_pad],
            m,
            p,
            scale_x,
        );

        let box_pad = ws.max_box_err.max(0.0);
        let unit_cert_bnd = if has_unit_box {
            1.0 + box_pad
        } else {
            outer_box_bound
        };
        let cert_lb_unit = [-unit_cert_bnd; CAP];
        let cert_ub_unit = [unit_cert_bnd; CAP];
        let mut cert_lb_poly = cert_lb_unit;
        let mut cert_ub_poly = cert_ub_unit;
        let mut poly_cert_bnd = unit_cert_bnd;
        if has_unit_box {
            if let Some(ref kb) = ws.k_box {
                if kb.p == p && p <= kb.lb.len() && p <= kb.ub.len() {
                    poly_cert_bnd = 0.0;
                    for j in 0..p {
                        cert_lb_poly[j] = (kb.lb[j] - box_pad).max(-unit_cert_bnd);
                        cert_ub_poly[j] = (kb.ub[j] + box_pad).min(unit_cert_bnd);
                        poly_cert_bnd = poly_cert_bnd
                            .max(cert_lb_poly[j].abs())
                            .max(cert_ub_poly[j].abs());
                    }
                }
            }
        }
        let mut virt_bnd_poly = [[unit_cert_bnd; 2]; CAP];
        for j in 0..p {
            virt_bnd_poly[j][0] = cert_ub_poly[j];
            virt_bnd_poly[j][1] = -cert_lb_poly[j];
        }

        let (any_dom_poly, max_b_abs, max_row_err) = if ws.dedup_stats_ready {
            ws.dedup_stats_ready = false;
            (
                ws.dedup_any_dom_poly,
                ws.dedup_max_b_abs,
                ws.dedup_max_row_err,
            )
        } else {
            let mut any_dp = false;
            let mut m_ba = 0.0f64;
            let mut m_re = 0.0f64;
            for r in 0..m {
                if *ws.dom_box_side.get_unchecked(r) == u8::MAX && *ws.touches_dom.get_unchecked(r)
                {
                    any_dp = true;
                }
                let ba = (*ws.b_flat.get_unchecked(r)).abs();
                if !ba.is_finite() {
                    m_ba = f64::INFINITY;
                } else if ba > m_ba {
                    m_ba = ba;
                }
                let re = *ws.row_err_flat.get_unchecked(r);
                if !re.is_finite() {
                    m_re = f64::INFINITY;
                } else if re > m_re {
                    m_re = re;
                }
            }
            (any_dp, m_ba, m_re)
        };
        let clamp_dom_box = has_unit_box;
        let mut any_tight_poly_box = false;
        let mut sym_poly_box = true;
        let mut zero_in_poly_box = true;
        for j in 0..p {
            if cert_ub_poly[j] < unit_cert_bnd - 1e-9 || -cert_lb_poly[j] < unit_cert_bnd - 1e-9 {
                any_tight_poly_box = true;
            }
            if cert_lb_poly[j] != -poly_cert_bnd || cert_ub_poly[j] != poly_cert_bnd {
                sym_poly_box = false;
            }
            if !(cert_lb_poly[j] <= 0.0 && cert_ub_poly[j] >= 0.0) {
                zero_in_poly_box = false;
            }
        }

        let mut box_basis_id = [[0u16; 2]; CAP];
        for j in 0..p {
            box_basis_id[j][0] = (m + 2 * j) as u16;
            box_basis_id[j][1] = (m + 2 * j + 1) as u16;
        }

        let mut cur_theta_inf = 0.0f64;
        for j in 0..p {
            let ct = ws.cur_theta[j];
            if !ct.is_finite() {
                cur_theta_inf = f64::INFINITY;
            } else {
                let ca = ct.abs();
                if ca > cur_theta_inf {
                    cur_theta_inf = ca;
                }
            }
        }
        let rel_fmadd =
            ((p + 4) as f64) * 0.5 * f64::EPSILON * (1.0 + (p as f64) * cur_theta_inf) * 1e9;
        let rel_neumaier =
            4.0 * f64::EPSILON * (max_b_abs + (p as f64) * cur_theta_inf + 1.0) / min_s_64;
        let rel_s_err = if min_s_64 > 0.0 && min_s_64.is_finite() {
            rel_fmadd.max(rel_neumaier)
        } else {
            f64::INFINITY
        };

        let sqrt_p32 = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(p as f32)));
        let scale32 = scale_x as f32;
        let dom_box_base_coeff =
            2.0_f32.max(0.75_f32 * sqrt_p32) * (unit_cert_bnd as f32) * scale32;
        let mut run = ClarksonRun::<T, CAP> {
            ws,
            p_dyn: p,
            box_pos64: [0.0; CAP],
            box_neg64: [0.0; CAP],
            box_pos32: [0.0; CAP],
            box_neg32: [0.0; CAP],
            box_basis_id,
            inv_s64_ready: false,
            cert_lb_poly,
            cert_ub_poly,
            cert_lb_unit,
            cert_ub_unit,
            virt_bnd_poly,
            virt_bnd_unit: [[unit_cert_bnd; 2]; CAP],
            m,
            q_pad,
            kept_stride,
            n_kept: 0,
            kept_dom_box: [[0; 2]; CAP],
            kept_dom_side_row: [[u16::MAX; 2]; CAP],
            n_kept_dom_box: 0,
            undec_dom_rows: [[u16::MAX; 2]; CAP],
            undec_dom_mask: 0,
            clamp_dom_box,
            sym_poly_box,
            zero_in_poly_box,
            fbbt_last_n_kept: 0,
            r_eff: r_c.max(1e-13),
            min_s_64,
            cur_theta_inf,
            rel_s_err,
            max_row_err,
            scale_x,
            scale32,
            sqrt_p32,
            dom_box_base_coeff,
            inv_scale_x: 1.0 / scale_x,
            poly_cert_bnd,
            unit_cert_bnd,
            outer_box_bound,
            lp_calls: 0,
            consec_defer: 0,
            any_deferred: false,
        };

        for idx in 0..init_kept {
            let r = run.ws.kept[idx];
            run.commit_kept_row::<P_FIXED>(r);
        }

        // Initial stage: single-anchor parent-witness certification (zero ray shoots).
        run.certify_parent_anchor_hints(min_s_64);

        // Axis stage: branchless 16-wide division-free `f32` axis-ray scan (`tied` rays skipped).
        let u2_floor = (f32::MIN_POSITIVE as f64) * (1.0 + 1.0 / run.min_s_64);
        let axis_pad = 1.0 + 4.0 * (f32::EPSILON as f64);
        let mut dir_ax = [0.0f64; CAP];
        for axis in 0..p {
            let (rp, rn) = axis_ray_scan_f32_avx2(&run.ws.hs32, &run.ws.inv_s32, m, axis);
            for (sgn, (h, u1, u2)) in [(1.0f64, rp), (-1.0f64, rn)] {
                if h == usize::MAX || run.ws.state[h] != RowState::Unknown || !(u1 > u2 * 1.001_f32)
                {
                    continue;
                }
                let ad = sgn * run.ws.a_flat[h * p + axis];
                if ad <= 1e-13 {
                    continue;
                }
                dir_ax[axis] = sgn;
                let u2_hi = (u2.max(0.0) as f64) + u2_floor;
                let _ = run.certify_ray_interval_and_record::<P_FIXED>(
                    &dir_ax, h, ad, 0.0, u2_hi, axis_pad, false,
                );
            }
            dir_ax[axis] = 0.0;
        }

        // Chebyshev ball tangency 0-LP seeding (AFTER axis-ray scan so axis-certified walls are skipped in O(1),
        // and ONLY when `cheb_warm_basis` is non-empty so chord-accepted regions pay 0 overhead!).
        if !run.ws.cheb_warm_basis.is_empty() {
            let t_tang = mr_prof_start();
            run.seed_cheb_tangency_avx2(min_s_64);
            mr_prof_stop(MinrepSubBucket::Tangency, t_tang);
        }

        // Order undecided polyhedral rows first (hints, then remaining rows sorted by `slacks_64` ascending)
        // and populate `undec_poly_bits` bitmask in one pass.
        run.ws.order.clear();
        for &(r_hint, _, _, _) in &run.ws.hint_entries {
            if r_hint < m
                && run.ws.state[r_hint] == RowState::Unknown
                && run.ws.dom_box_side[r_hint] == u8::MAX
            {
                let bit = 1u64 << (r_hint & 63);
                let w = &mut run.ws.undec_poly_bits[r_hint >> 6];
                if (*w & bit) == 0 {
                    *w |= bit;
                    run.ws.order.push(r_hint);
                }
            }
        }
        let n_hint_ord = run.ws.order.len();
        let mut dom_box_tail = core::mem::MaybeUninit::<[usize; 64]>::uninit();
        let dom_tail_ptr = dom_box_tail.as_mut_ptr() as *mut usize;
        let mut n_dom_tail = 0usize;
        for r in 0..m {
            if *run.ws.state.get_unchecked(r) != RowState::Unknown {
                continue;
            }
            let side = *run.ws.dom_box_side.get_unchecked(r) as usize;
            if side == u8::MAX as usize {
                let bit = 1u64 << (r & 63);
                let w = run.ws.undec_poly_bits.get_unchecked_mut(r >> 6);
                if (*w & bit) == 0 {
                    *w |= bit;
                    run.ws.order.push(r);
                }
            } else if side < 2 * p {
                run.undec_dom_mask |= 1u64 << side;
                run.undec_dom_rows[side >> 1][side & 1] = r as u16;
                if n_dom_tail < 64 {
                    dom_tail_ptr.add(n_dom_tail).write(r);
                    n_dom_tail += 1;
                }
            }
        }
        // Early FBBT over seeded polyhedral cuts (`T >= 2`): kills 40%-80% of redundant unit-box walls
        // before the Clarkson loop starts (avoiding repeated cone_scan_dom_box checks on every vertex).
        if T >= 2 && run.clamp_dom_box && run.undec_dom_mask != 0 && run.n_kept >= p {
            run.run_fbbt_dom_box();
        }
        let n_poly_ord = run.ws.order.len();
        if n_poly_ord > n_hint_ord + 1 {
            sort_order_by_slack(
                &mut run.ws.order[n_hint_ord..n_poly_ord],
                &run.ws.slacks_64,
                p,
            );
        }
        let k_box_simplex =
            has_unit_box && !any_dom_poly && any_tight_poly_box && run.undec_dom_mask == 0;

        // Initialize exact implicit Simplex box bounds (`[-1, 1]^p` or certified `KBox`, zero inflation).
        for j in 0..p {
            for is_pos in [true, false] {
                let kr = run.kept_dom_side_row[j][usize::from(!is_pos)];
                let (b64, b32) = if kr != u16::MAX {
                    let rk = kr as usize;
                    (run.ws.slacks_64[rk].max(1e-13), run.ws.hs32.b[rk])
                } else {
                    let bnd = if has_unit_box {
                        let b0 = if k_box_simplex {
                            if is_pos {
                                cert_ub_poly[j]
                            } else {
                                -cert_lb_poly[j]
                            }
                        } else {
                            unit_cert_bnd
                        };
                        b0.min(outer_box_bound)
                    } else {
                        outer_box_bound
                    };
                    let b64 = (bnd
                        + if is_pos {
                            -run.ws.cur_theta[j]
                        } else {
                            run.ws.cur_theta[j]
                        })
                    .max(1e-13);
                    (b64, (b64 * scale_x) as f32)
                };
                if is_pos {
                    run.box_pos64[j] = b64;
                    run.box_pos32[j] = b32;
                } else {
                    run.box_neg64[j] = b64;
                    run.box_neg32[j] = b32;
                }
            }
        }

        run.ws.n_undec = n_poly_ord;
        if n_dom_tail > 0 && run.undec_dom_mask != 0 {
            let tail_slice = core::slice::from_raw_parts(dom_tail_ptr, n_dom_tail);
            for &r in tail_slice {
                if run.ws.state[r] == RowState::Unknown {
                    run.ws.order.push(r);
                }
            }
        }
        run
    }

    /// Inline vertex-pool initialization (hit on ~90% of regions; direct `P_FIXED` repair).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn cold_init_vtx_avx2<const P_FIXED: usize, const H_SLOTS: usize>(
        &mut self,
        pool_ptr: *mut ClarksonVtx32<T, CAP>,
        pool_len: &mut usize,
        act_s: &mut usize,
        pool_x: &mut PoolXCache<CAP>,
        hoisted_ptr: *mut HoistedBasis64<CAP>,
        cached_b_inv_64: &mut CachedBasisLu<CAP>,
        a_cand32: &[f32; CAP],
        cand: usize,
    ) -> bool {
        let p = self.p_eff::<P_FIXED>();
        if *pool_len == 0 {
            ClarksonVtx32::<T, CAP>::init_empty_at(pool_ptr);
            hoisted_ptr.write(HoistedBasis64::<CAP>::empty());
            *pool_len = 1;
            *act_s = 0;
        } else {
            let pool = core::slice::from_raw_parts_mut(pool_ptr, *pool_len);
            let mut best_lru_s = 0usize;
            let mut best_lru_st = u32::MAX;
            for s in 0..*pool_len {
                let st = if pool[s].valid { pool[s].stamp } else { 0 };
                if st < best_lru_st {
                    best_lru_st = st;
                    best_lru_s = s;
                }
            }
            *act_s = best_lru_s;
        }
        let pool = core::slice::from_raw_parts_mut(pool_ptr, *pool_len);
        (*hoisted_ptr.add(hoisted_slot::<H_SLOTS>(*act_s))).invalidate();
        cached_b_inv_64.valid = false;
        let mut cold_ok = false;
        for mode in 0u8..2 {
            let mut c_init = [0.0f32; CAP];
            for j in 0..p {
                let aj = a_cand32[j];
                let cj = if mode == 0 && aj.is_finite() {
                    let mag =
                        aj.abs().max(1e-3_f32) + 1e-4_f32 * (1.0_f32 + 0.03125_f32 * (j as f32));
                    if aj < 0.0 {
                        -mag
                    } else {
                        mag
                    }
                } else {
                    let mag = 1.0_f32 + 0.03125_f32 * (j as f32);
                    let sgn_a = if aj < 0.0 { -mag } else { mag };
                    if mode == 0 {
                        sgn_a
                    } else {
                        -sgn_a
                    }
                };
                c_init[j] = cj;
            }
            pool[*act_s].init_corner::<P_FIXED>(
                &self.box_basis_id,
                &self.box_pos32,
                &self.box_neg32,
                &c_init,
                p,
            );
            if self.n_kept == 0 {
                cold_ok = true;
                break;
            }
            let (rep_ok, _) = self.repair_vtx::<P_FIXED>(
                &mut pool[*act_s],
                cached_b_inv_64,
                None,
                &c_init,
                true,
                true,
                true,
            );
            if rep_ok {
                cold_ok = true;
                break;
            }
        }
        if !cold_ok {
            pool[*act_s].valid = false;
            pool_x.clear_slot(*act_s);
            self.defer_cand::<P_FIXED>(cand);
        } else {
            pool_x.sync_slot::<T, P_FIXED>(*act_s, &pool[*act_s], p);
        }
        cold_ok
    }
}

/// Non-generic `O(n_kept + 2p)` exact `f64` witness verifier for unit-box tail candidates,
/// accelerated by an 8-wide `f32` Higham pre-screen over L1-hot `kept_cols32` / `kept_b32`.
#[inline(never)]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn verify_witness_dom_tail_avx2(
    ws: &MinrepWorkspace,
    kept_dom_side_row: &[[u16; 2]],
    undec_dom_rows: &[[u16; 2]],
    undec_dom_mask: u64,
    n_kept: usize,
    kept_stride: usize,
    scale_x: f64,
    m: usize,
    p: usize,
    cand: usize,
    cand_side: usize,
    theta_w: &[f64],
) -> bool {
    let mut th_inf = 0.0f64;
    for j in 0..p {
        let av = (*theta_w.get_unchecked(j)).abs();
        if !av.is_finite() {
            return false;
        }
        if av > th_inf {
            th_inf = av;
        }
    }
    let p_th_inf = (p as f64) * th_inf;
    let higham_g = ((p + 3) as f64) * (0.5 * f64::EPSILON);
    let a_base = ws.a_flat.as_ptr();
    let b_flat = &ws.b_flat;
    if !check_witness_row_avx2::<0>(
        a_base.add(cand * p),
        *b_flat.get_unchecked(cand),
        theta_w.as_ptr(),
        higham_g,
        p_th_inf,
        true,
        p,
    ) {
        return false;
    }
    let box_guard = 1e-9 * (1.0 + p_th_inf);
    for dim in 0..p {
        let tw_j = *theta_w.get_unchecked(dim);
        for sgn_i in 0..2 {
            let side = 2 * dim + sgn_i;
            if side == cand_side {
                continue;
            }
            let kr = kept_dom_side_row[dim][sgn_i] as usize;
            let r_side = if kr < m {
                kr
            } else if (undec_dom_mask & (1u64 << side)) != 0 {
                let ur = undec_dom_rows[dim][sgn_i] as usize;
                if ur < m {
                    ur
                } else {
                    continue;
                }
            } else {
                continue;
            };
            let val = if sgn_i == 0 { tw_j } else { -tw_j };
            let b_s = *b_flat.get_unchecked(r_side);
            if !(b_s - val > box_guard)
                && !check_witness_row_avx2::<0>(
                    a_base.add(r_side * p),
                    b_s,
                    theta_w.as_ptr(),
                    higham_g,
                    p_th_inf,
                    false,
                    p,
                )
            {
                return false;
            }
        }
    }
    if n_kept == 0 {
        return true;
    }
    debug_assert!(
        ws.kept_cols32.len() >= p * kept_stride
            && ws.kept_b32.len() >= kept_stride
            && n_kept <= kept_stride
    );
    verify_witness_soa_rows_avx2(
        ws.kept_cols32.as_ptr(),
        ws.kept_b32.as_ptr(),
        kept_stride,
        n_kept,
        Some(ws.kept.as_ptr()),
        None,
        None,
        a_base,
        b_flat,
        &ws.cur_theta,
        theta_w,
        scale_x,
        higham_g,
        p_th_inf,
        4.0 * f32::EPSILON,
        4,
        cand,
        p,
    )
}

/// Non-generic candidate collector for Chebyshev ball tangency 0-LP seeding.
#[inline(never)]
fn collect_cheb_tangency_cands(
    ws: &MinrepWorkspace,
    m: usize,
    p: usize,
    min_s_64: f64,
    cands: &mut [usize; 33],
) -> usize {
    if m == 0 || p == 0 || p > 32 {
        return 0;
    }
    let mut n_cands = 0usize;
    let mut targets = [RowKind::Dual(0); 33];
    let mut n_targets = 0usize;
    let wb = ws.cheb_warm_basis;
    if !wb.is_empty() {
        let n_wb = wb.len().min(33);
        for k in 0..n_wb {
            let target = match PackedChebBasis::decode_slot(wb.rows[k]) {
                Some(PackedChebRow::Dual(idx)) => RowKind::Dual(idx as u32),
                Some(PackedChebRow::Inactive(idx)) => RowKind::Inactive(idx as u32),
                Some(PackedChebRow::DomainBox(side)) => {
                    let dim = (side >> 1) as u16;
                    let sgn = if (side & 1) == 0 { 1i8 } else { -1i8 };
                    RowKind::DomainBox(dim, sgn)
                }
                Some(PackedChebRow::DomainCut(idx)) => RowKind::DomainPoly(idx as u32),
                None => continue,
            };
            targets[n_targets] = target;
            n_targets += 1;
        }
    }
    if n_targets > 0 {
        for r in 0..m {
            if ws.state[r] != RowState::Unknown {
                continue;
            }
            let rk = ws.kinds[r];
            let mut matched = false;
            for ti in 0..n_targets {
                if targets[ti] == rk {
                    matched = true;
                    break;
                }
            }
            if !matched {
                let mut cur = ws.copy_head[r];
                while cur != u32::MAX {
                    let (ck, next) = ws.copy_nodes[cur as usize];
                    for ti in 0..n_targets {
                        if targets[ti] == ck {
                            matched = true;
                            break;
                        }
                    }
                    if matched {
                        break;
                    }
                    cur = next;
                }
            }
            if matched {
                cands[n_cands] = r;
                n_cands += 1;
                if n_cands >= n_targets {
                    break;
                }
            }
        }
    }
    if n_targets == 0 && min_s_64.is_finite() && min_s_64 > 0.0 {
        let thr = 1.001 * min_s_64;
        let cap_c = (p + 1).min(33);
        for r in 0..m {
            if ws.state[r] == RowState::Unknown && ws.slacks_64[r] <= thr {
                cands[n_cands] = r;
                n_cands += 1;
                if n_cands >= cap_c {
                    break;
                }
            }
        }
    }
    n_cands
}

/// Sort `order` by ascending `slacks_64` (insertion sort for `n <= 24`, partial select+sort for `n > 24`).
/// Non-generic and placed outside `#[target_feature]` so zero closures compile under AVX2/FMA.
#[inline(never)]
fn sort_order_by_slack(order: &mut [usize], slacks_64: &[f64], p: usize) {
    let n = order.len();
    if n <= 1 {
        return;
    }
    if n <= 24 {
        for i in 1..n {
            let key = order[i];
            let s_key = slacks_64[key];
            let mut j = i;
            while j > 0 && slacks_64[order[j - 1]].total_cmp(&s_key).is_gt() {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }
    } else {
        let k = (2 * p + 8).min(n);
        if k < n {
            order.select_nth_unstable_by(k - 1, |&a, &b| slacks_64[a].total_cmp(&slacks_64[b]));
        }
        order[..k].sort_unstable_by(|&a, &b| slacks_64[a].total_cmp(&slacks_64[b]));
    }
}

/// Pre-size `f32` SoA / kept / undecided buffers before entering `#[target_feature]` (zero memsets, lazy `hs64`).
#[inline]
pub(crate) fn prepare_clarkson_f32_buffers<const CAP: usize>(
    ws: &mut MinrepWorkspace,
    m: usize,
    p: usize,
) -> usize {
    let q_pad = align_up(m, LANE_ALIGN);
    let kept_stride = align_up(m.max(8), 8);
    let n_words = (m + 63) >> 6;
    let init_kept = ws.kept.len();
    if !ws.hs32_ready {
        ws.hs32.prepare_warm(m, p);
        ws.hs32.q = m;
        ws.hs32.q_pad = q_pad;
        ws.hs32.p = p;
    }
    if ws.inv_s32.len() < q_pad {
        ws.inv_s32.resize(q_pad, 0.0);
    }
    if ws.kept_cols32.len() < p * kept_stride {
        ws.kept_cols32.resize(p * kept_stride, 0.0);
    }
    if ws.kept_b32.len() < kept_stride {
        ws.kept_b32.resize(kept_stride, f32::INFINITY);
    }
    if ws.kept_sl_buf.len() < kept_stride {
        ws.kept_sl_buf.resize(kept_stride, 0.0);
    }
    if ws.kept_ad_buf.len() < kept_stride {
        ws.kept_ad_buf.resize(kept_stride, 0.0);
    }
    ws.cone_dense_len = 0;
    if ws.undec_poly_bits.len() < n_words {
        ws.undec_poly_bits.resize(n_words, 0);
    }
    ws.undec_poly_bits[..n_words].fill(0);
    ws.n_undec = 0;
    ws.kept.resize((m + 2 * CAP + 8).max(init_kept), 0);
    ws.a_flat.resize(m * p + CAP, 0.0);
    init_kept
}

/// Single `#[target_feature]` AVX2+FMA Tile-of-8 Clarkson engine for `p in 3..=32` (zero `vzeroupper` transitions).
#[target_feature(enable = "avx2,fma,bmi1,bmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn clarkson_f32_avx2<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const H_SLOTS: usize,
>(
    ws: &mut MinrepWorkspace,
    m: usize,
    p_dyn: usize,
    init_kept: usize,
    outer_box_bound: f64,
    has_unit_box: bool,
    min_s_64: f64,
    r_c: f64,
    deadline: Option<Instant>,
) -> (usize, usize, Option<[usize; CAP]>, bool) {
    let t_init = mr_prof_start();
    let p = eff_p::<P_FIXED>(p_dyn);
    debug_assert!(CAP == 8 * T && p >= 3 && p <= CAP && (H_SLOTS == 1 || H_SLOTS == POOL_SLOTS));
    let mut run = ClarksonRun::<T, CAP>::init_and_seed_avx2::<P_FIXED>(
        ws,
        m,
        p,
        init_kept,
        outer_box_bound,
        has_unit_box,
        min_s_64,
        r_c,
    );
    let clamp_dom_box = run.clamp_dom_box;
    let mut dir32 = [0.0f32; CAP];
    let mut dir64 = [0.0f64; CAP];
    let mut pool_raw = core::mem::MaybeUninit::<[ClarksonVtx32<T, CAP>; POOL_SLOTS]>::uninit();
    let pool_ptr = pool_raw.as_mut_ptr() as *mut ClarksonVtx32<T, CAP>;
    let mut pool_len = 0usize;
    let mut hoisted_raw = core::mem::MaybeUninit::<[HoistedBasis64<CAP>; H_SLOTS]>::uninit();
    let hoisted_ptr = hoisted_raw.as_mut_ptr() as *mut HoistedBasis64<CAP>;
    let ord_len = run.ws.order.len();
    mr_prof_stop(MinrepSubBucket::InitPrep, t_init);

    if m > 0 && run.has_undec() {
        let mut pool_x = PoolXCache::<CAP>::empty();
        let mut cached_b_inv_64_raw = core::mem::MaybeUninit::<CachedBasisLu<CAP>>::uninit();
        CachedBasisLu::<CAP>::init_invalid_at(cached_b_inv_64_raw.as_mut_ptr());
        let cached_b_inv_64 = cached_b_inv_64_raw.assume_init_mut();
        let mut act_s = 0usize;
        let mut lru_clk = 1u32;
        let mut hint_row = None::<usize>;
        let mut dom_tail_prepass_done = false;

        let dl_mask = if p >= 9 { 7 } else { 31 };
        let mut outer_step = 0usize;
        let mut ord_cur = 0usize;
        while run.has_undec() {
            if run.consec_defer >= 8 {
                break;
            }
            outer_step += 1;
            if (outer_step & dl_mask) == 0 {
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        run.ws.timed_out = true;
                        break;
                    }
                }
            }
            if !dom_tail_prepass_done && run.ws.n_undec == 0 && run.undec_dom_mask != 0 {
                dom_tail_prepass_done = true;
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        run.ws.timed_out = true;
                        break;
                    }
                }
                if run.clamp_dom_box && run.n_kept > run.fbbt_last_n_kept {
                    run.run_fbbt_dom_box();
                }
                if !run.has_undec() {
                    break;
                }
            }
            let mut harvested_slot = usize::MAX;
            let mut h_cand = usize::MAX;
            if run.ws.n_undec == 0 && run.undec_dom_mask != 0 && pool_len > 0 {
                let pool_ro = core::slice::from_raw_parts(pool_ptr, pool_len);
                let mut check_m = pool_x.valid_mask;
                let mut first = (check_m & (1u8 << act_s)) != 0;
                check_m &= !(1u8 << act_s);
                while h_cand == usize::MAX && (first || check_m != 0) {
                    let s = if first {
                        first = false;
                        act_s
                    } else {
                        let ss = check_m.trailing_zeros() as usize;
                        check_m &= check_m - 1;
                        ss
                    };
                    h_cand = find_dom_box_in_vtx(
                        &pool_ro[s],
                        run.undec_dom_mask,
                        &run.undec_dom_rows,
                        &run.ws.state,
                        m,
                        p,
                    );
                    if h_cand != usize::MAX {
                        harvested_slot = s;
                    }
                }
            }
            let cand = if h_cand != usize::MAX {
                h_cand
            } else {
                match hint_row.take() {
                    Some(h) if h < m && run.is_undec::<P_FIXED>(h) => h,
                    _ => {
                        while ord_cur < ord_len && !run.is_undec::<P_FIXED>(run.ws.order[ord_cur]) {
                            ord_cur += 1;
                        }
                        if ord_cur >= ord_len {
                            break;
                        }
                        run.ws.order[ord_cur]
                    }
                }
            };
            if run.ws.state[cand] != RowState::Unknown {
                run.clear_undec::<P_FIXED>(cand);
                continue;
            }

            let cand_side = run.ws.dom_box_side[cand] as usize;
            let mut a_cand32 = [0.0f32; CAP];
            let a32_ptr = run.ws.hs32.a_cols.as_ptr();
            let cs32 = run.ws.hs32.q_pad;
            for j in 0..p {
                a_cand32[j] = *a32_ptr.add(j * cs32 + cand);
            }
            let s_c32 = *run.ws.hs32.b.get_unchecked(cand);
            let (found_s, pool_early_hit, pool_viol_hit) = if harvested_slot != usize::MAX {
                (harvested_slot, false, false)
            } else if cand_side < 2 * p {
                pool_x.find_best_axis_avx2::<P_FIXED>(
                    cand_side >> 1,
                    (cand_side & 1) == 0,
                    s_c32,
                    p,
                )
            } else {
                pool_x.find_best_avx2::<P_FIXED>(&a_cand32, s_c32, p)
            };

            // Zero-relax unit-box protocol: keep `[-1, 1]^p` untouched first; only relax `cand_side`
            // on degenerate fallback when `B^{-1} e_{k_virt}` witness and strict `<` certification fail.
            let mut relaxed_dom: Option<(usize, bool, f64, f32)> = None;

            let mut init_yk_ready = false;
            let mut pre_max: Option<MaxCandF32<CAP>> =
                pool_early_hit.then_some(MaxCandF32::Violated(0, true));

            if found_s != usize::MAX {
                let pool = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
                if found_s != act_s {
                    act_s = found_s;
                    cached_b_inv_64.valid = false;
                    if H_SLOTS == 1 {
                        (*hoisted_ptr).invalidate();
                    }
                }
                let mut chk_yk: Option<([f32; CAP], bool, f32)> = None;
                if cand_side < 2 * p {
                    let virt_id = (m + cand_side) as u16;
                    let mut k_in = p;
                    for k in 0..p {
                        if pool[act_s].basis[k] == virt_id {
                            k_in = k;
                            break;
                        }
                    }
                    if k_in < p {
                        // Already optimal on exact unit box wall `cand_side` (0 primal pivots).
                        pool[act_s].yk = [0.0; CAP];
                        pool[act_s].yk[k_in] = 1.0;
                        pre_max = Some(MaxCandF32::Optimal([0.0; CAP], 0));
                    } else if !pool_early_hit {
                        let dim = cand_side >> 1;
                        let is_pos = (cand_side & 1) == 0;
                        let sign_v = _mm256_set1_ps(-0.0_f32);
                        let mut yk_chk = [0.0f32; CAP];
                        for t in 0..T {
                            let off = 8 * t;
                            let bt_d = _mm256_load_ps(pool[act_s].bt[dim].as_ptr().add(off));
                            let yv = if is_pos {
                                bt_d
                            } else {
                                _mm256_xor_ps(bt_d, sign_v)
                            };
                            _mm256_storeu_ps(yk_chk.as_mut_ptr().add(off), yv);
                        }
                        let cur_obj = if is_pos {
                            pool[act_s].x[dim]
                        } else {
                            -pool[act_s].x[dim]
                        };
                        chk_yk = Some((
                            yk_chk,
                            pool[act_s].dom_scanned || pool[act_s].cone_scanned,
                            cur_obj,
                        ));
                    }
                } else {
                    let rem_undec_pre = run.ws.n_undec + (run.undec_dom_mask.count_ones() as usize);
                    if !pool_early_hit
                        && !pool_viol_hit
                        && rem_undec_pre > 1
                        && pool[act_s].cone_scanned
                    {
                        let yk_chk = matvec_bt_avx2::<T, CAP, P_FIXED>(&pool[act_s], &a_cand32, p);
                        let cur_obj = dot_f32_row_avx2::<P_FIXED>(
                            a_cand32.as_ptr(),
                            pool[act_s].x.as_ptr(),
                            p,
                        );
                        chk_yk = Some((yk_chk, true, cur_obj));
                    }
                }
                if let Some((yk_chk, can_clone, cur_obj)) = chk_yk {
                    if has_neg_yk_avx2::<T, CAP, P_FIXED>(&yk_chk, p) {
                        let rem_undec_pre =
                            run.ws.n_undec + (run.undec_dom_mask.count_ones() as usize);
                        if !pool_viol_hit && rem_undec_pre > 1 && can_clone {
                            let alloc_mask = ((1u32 << pool_len) - 1) as u8;
                            let free_m = (!pool_x.valid_mask) & alloc_mask;
                            let free_opt = if free_m != 0 {
                                Some(free_m.trailing_zeros() as usize)
                            } else if pool_len < POOL_SLOTS {
                                Some(pool_len)
                            } else {
                                None
                            };
                            if let Some(free_s) = free_opt {
                                core::ptr::copy_nonoverlapping(
                                    pool_ptr.add(act_s),
                                    pool_ptr.add(free_s),
                                    1,
                                );
                                if free_s == pool_len {
                                    pool_len += 1;
                                    if H_SLOTS > 1 {
                                        if (*hoisted_ptr.add(act_s)).valid {
                                            core::ptr::copy_nonoverlapping(
                                                hoisted_ptr.add(act_s),
                                                hoisted_ptr.add(free_s),
                                                1,
                                            );
                                        } else {
                                            hoisted_ptr
                                                .add(free_s)
                                                .write(HoistedBasis64::<CAP>::empty());
                                        }
                                    }
                                } else if H_SLOTS > 1 {
                                    if (*hoisted_ptr.add(act_s)).valid {
                                        *hoisted_ptr.add(free_s) = *hoisted_ptr.add(act_s);
                                    } else {
                                        (*hoisted_ptr.add(free_s)).invalidate();
                                    }
                                }
                                pool_x.copy_slot::<P_FIXED>(act_s, free_s, p);
                                act_s = free_s;
                            }
                        }
                        let pool_cur = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
                        pool_cur[act_s].yk = yk_chk;
                        init_yk_ready = true;
                    } else {
                        let pool_cur = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
                        pool_cur[act_s].yk = yk_chk;
                        let opt_tol =
                            primal_opt_tol_f32(s_c32, pool_cur[act_s].x_inf::<P_FIXED>(p), p);
                        if cur_obj - s_c32 <= opt_tol {
                            let mut y_out = [0.0f32; CAP];
                            for k in 0..p {
                                y_out[k] = yk_chk[k].max(0.0);
                            }
                            pre_max = Some(MaxCandF32::Optimal(y_out, 0));
                        } else {
                            pre_max = Some(MaxCandF32::Violated(0, false));
                        }
                    }
                }
            }

            let mut cold_ok = true;
            let mut cand_certified_red = false;
            if found_s == usize::MAX {
                let t_cold = mr_prof_start();
                pre_max = None;
                init_yk_ready = false;
                cold_ok = run.cold_init_vtx_avx2::<P_FIXED, H_SLOTS>(
                    pool_ptr,
                    &mut pool_len,
                    &mut act_s,
                    &mut pool_x,
                    hoisted_ptr,
                    cached_b_inv_64,
                    &a_cand32,
                    cand,
                );
                mr_prof_stop(MinrepSubBucket::ColdInit, t_cold);
            }

            if cold_ok {
                let pool = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
                let hoisted_len = if H_SLOTS == 1 { 1 } else { pool_len };
                let hoisted_pool = core::slice::from_raw_parts_mut(hoisted_ptr, hoisted_len);
                let h_s = hoisted_slot::<H_SLOTS>(act_s);
                macro_rules! kill_act_slot {
                    () => {{
                        pool[act_s].valid = false;
                        pool_x.clear_slot(act_s);
                        hoisted_pool[h_s].invalidate();
                        cached_b_inv_64.valid = false;
                    }};
                }
                lru_clk = lru_clk.wrapping_add(1);
                pool[act_s].stamp = lru_clk;
                let mut allow_early = cand_side >= 2 * p;
                let b_dom_cand = if cand_side < 2 * p || run.ws.touches_dom[cand] {
                    run.unit_cert_bnd
                } else {
                    run.poly_cert_bnd
                };
                let ef_box_scale = 0.85_f32 * run.sqrt_p32 * (b_dom_cand as f32) * run.scale32;
                let mut allow_early_farkas =
                    p >= 9 && ef_box_scale.is_finite() && ef_box_scale > 0.0;
                let mut ef_resumed = false;

                for cut_iter in 0..MAX_INLINE_CUTS {
                    if p >= 9 && cut_iter > 0 && (cut_iter & 3) == 0 {
                        if let Some(dl) = deadline {
                            if Instant::now() >= dl {
                                run.ws.timed_out = true;
                                break;
                            }
                        }
                    }
                    let (max_opt, did_refresh) = if let Some(pm) = pre_max.take() {
                        (Some(pm), false)
                    } else {
                        let yk_r = init_yk_ready;
                        init_yk_ready = false;
                        let count_lp = !ef_resumed;
                        ef_resumed = false;
                        let t_max = mr_prof_start();
                        let res = run.maximize_vtx::<P_FIXED>(
                            &mut pool[act_s],
                            cached_b_inv_64,
                            &a_cand32,
                            s_c32,
                            allow_early,
                            allow_early_farkas && cut_iter + 1 < MAX_INLINE_CUTS,
                            ef_box_scale,
                            yk_r,
                            count_lp,
                        );
                        mr_prof_stop(MinrepSubBucket::Maximize, t_max);
                        res
                    };
                    let Some(max_out) = max_opt else {
                        kill_act_slot!();
                        run.defer_cand::<P_FIXED>(cand);
                        break;
                    };

                    if let MaxCandF32::EarlyFarkas(iters) = max_out {
                        if iters > 0 || did_refresh {
                            pool_x.sync_slot::<T, P_FIXED>(act_s, &pool[act_s], p);
                            if iters > 0 {
                                hoisted_pool[h_s].invalidate();
                                cached_b_inv_64.valid = false;
                            }
                        }
                        let t_cert = mr_prof_start();
                        let red_ok = run.certify_red_fast_only::<P_FIXED>(
                            &pool[act_s],
                            &mut hoisted_pool[h_s],
                            &pool[act_s].yk,
                            cand,
                        );
                        mr_prof_stop(MinrepSubBucket::CertRed, t_cert);
                        if red_ok {
                            run.mark_redundant::<P_FIXED>(cand);
                            cand_certified_red = true;
                            break;
                        }
                        allow_early_farkas = false;
                        init_yk_ready = true;
                        ef_resumed = true;
                        continue;
                    }

                    let (y32_opt, iters, is_opt, early_stopped) = match max_out {
                        MaxCandF32::Optimal(y, it) => (Some(y), it, true, false),
                        MaxCandF32::Violated(it, es) => (None, it, false, es),
                        MaxCandF32::EarlyFarkas(_) => unreachable!(),
                    };
                    if iters > 0 || did_refresh {
                        pool_x.sync_slot::<T, P_FIXED>(act_s, &pool[act_s], p);
                        if iters > 0 {
                            hoisted_pool[h_s].invalidate();
                            cached_b_inv_64.valid = false;
                        }
                    }

                    // Zero-relax unit-box fast path (`cand_side < 2 * p && relaxed_dom.is_none()`):
                    // 1) If `virt_id` is NOT in basis: share the single hot `certify_red_hot` path (0 relax, 0 repair).
                    // 2) If `virt_id` IS in basis at `k_virt`: push along exact basis edge `d = B^{-1} e_{k_virt}`
                    //    from inward-shrunk `(1 - alpha) * x^*` so all other `p - 1` active walls stay strictly
                    //    interior (`a_i^T d = 0`) while `cand` is violated -> certify via `ray_shoot` or `verify_witness`
                    //    with ZERO wall relaxation and ZERO `repair_vtx`!
                    // 3) Only if both fail (degenerate corner / ridge), fall back to single-wall relax.
                    let mut added_row = None;
                    let mut f32_best_row = usize::MAX;
                    let is_zero_relax_dom = cand_side < 2 * p && relaxed_dom.is_none();
                    let k_virt = if is_zero_relax_dom {
                        let virt_id = (m + cand_side) as u16;
                        let mut kv = p;
                        for k in 0..p {
                            if pool[act_s].basis[k] == virt_id {
                                kv = k;
                                break;
                            }
                        }
                        kv
                    } else {
                        p
                    };
                    let mut lu_cert_tried = false;
                    if !is_zero_relax_dom || k_virt == p {
                        let t_cert = mr_prof_start();
                        let (red_ok, tried_lu) = if is_opt {
                            run.certify_red_hot::<P_FIXED>(
                                &mut pool[act_s],
                                &mut hoisted_pool[h_s],
                                cached_b_inv_64,
                                y32_opt.as_ref(),
                                cand,
                            )
                        } else {
                            (false, false)
                        };
                        lu_cert_tried = tried_lu;
                        mr_prof_stop(MinrepSubBucket::CertRed, t_cert);
                        if !pool[act_s].valid {
                            kill_act_slot!();
                        }
                        if red_ok {
                            run.mark_redundant::<P_FIXED>(cand);
                            cand_certified_red = true;
                            break;
                        }
                    } else {
                        let t_wit = mr_prof_start();
                        added_row = run.try_dom_zero_relax_witness::<P_FIXED>(
                            pool, act_s, cand, cand_side, k_virt, s_c32,
                        );
                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit);
                    }
                    if is_zero_relax_dom {
                        if added_row.is_none() {
                            if cut_iter + 1 >= MAX_INLINE_CUTS || !pool[act_s].valid {
                                run.defer_cand::<P_FIXED>(cand);
                                break;
                            }
                            allow_early = true;
                            let dom_rel_ok = run.dom_relax_fallback_cold(
                                &mut pool[act_s],
                                &mut pool_x,
                                act_s,
                                &mut hoisted_pool[h_s],
                                cached_b_inv_64,
                                cand_side,
                                k_virt,
                                &a_cand32,
                                s_c32,
                                &mut relaxed_dom,
                                &mut pre_max,
                                &mut init_yk_ready,
                                repair_single_cut_outlined::<T, CAP, P_FIXED>,
                            );
                            if !dom_rel_ok {
                                run.defer_cand::<P_FIXED>(cand);
                                break;
                            }
                            continue;
                        }
                    } else if !is_opt && cand_side < 2 * p && run.ws.n_undec == 0 {
                        let t_wit = mr_prof_start();
                        added_row = run.try_relaxed_dom_witness_cold(&pool[act_s], cand, cand_side);
                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit);
                    }
                    let t_wit_all = mr_prof_start();
                    if !is_opt && added_row.is_none() {
                        let x_inf_r = pool[act_s].x_inf::<P_FIXED>(p);
                        let s_pow2 = pow2_norm_f32(x_inf_r);
                        if s_pow2 > 0.0 {
                            let mut d_n2 = 0.0f32;
                            for j in 0..p {
                                let dj = pool[act_s].x[j] * s_pow2;
                                dir32[j] = dj;
                                dir64[j] = dj as f64;
                                d_n2 = fma_f32_avx2(dj, dj, d_n2);
                            }
                            let d_norm = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(d_n2)))
                                * (1.0 + 4.0 * f32::EPSILON);
                            let (cert, raw_u1, raw_u2) = ray_shoot_fast_f32_avx2::<T, CAP, P_FIXED>(
                                &run.ws.hs32,
                                &run.ws.inv_s32,
                                &run.ws.skip_mask,
                                &dir32,
                                d_norm,
                                p,
                            );
                            f32_best_row = cert.best_row;
                            if cert.certified
                                && cert.best_row < m
                                && run.ws.state[cert.best_row] == RowState::Unknown
                            {
                                if run.try_accept_ray_fast::<P_FIXED>(
                                    &dir64,
                                    cert.best_row,
                                    cert.second_u as f64,
                                ) {
                                    added_row = Some(cert.best_row);
                                }
                            } else if cert.best_row < m
                                && run.ws.state[cert.best_row] == RowState::Unknown
                                && raw_u1 > raw_u2 * 1.001_f32
                            {
                                if run.try_accept_ray_witness(&dir64, cert.best_row, raw_u2 as f64)
                                {
                                    added_row = Some(cert.best_row);
                                }
                            } else if cert.best_row < m
                                && run.ws.state[cert.best_row] == RowState::Kept
                            {
                                let rk_st = run.repair_kept_hit_cold(
                                    &mut pool[act_s],
                                    &mut pool_x,
                                    act_s,
                                    &mut hoisted_pool[h_s],
                                    cached_b_inv_64,
                                    cert.best_row,
                                    true,
                                    &a_cand32,
                                    s_c32,
                                    early_stopped,
                                    &mut allow_early,
                                    cut_iter,
                                    &mut pre_max,
                                    repair_single_cut_outlined::<T, CAP, P_FIXED>,
                                );
                                match rk_st {
                                    1 => {
                                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                        continue;
                                    }
                                    2 => {
                                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                        run.defer_cand::<P_FIXED>(cand);
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }

                    if added_row.is_none() {
                        if early_stopped && allow_early && cut_iter + 1 < MAX_INLINE_CUTS {
                            if f32_best_row == cand {
                                if let Some(x_64) = run.refine_or_lu_x64::<P_FIXED>(
                                    &mut pool[act_s],
                                    cached_b_inv_64,
                                    cand,
                                ) {
                                    let v_cand = run.eval_cand_viol_64::<P_FIXED>(cand, &x_64);
                                    if v_cand > 0.0 {
                                        let s_pos = run.ws.slacks_64[cand].max(0.0);
                                        let t_cross = s_pos / (s_pos + v_cand);
                                        let t_try = t_cross + 0.5 * (1.0 - t_cross).min(2e-4);
                                        let mut theta_w = [0.0f64; CAP];
                                        for j in 0..p {
                                            theta_w[j] =
                                                fma_f64_avx2(t_try, x_64[j], run.ws.cur_theta[j]);
                                        }
                                        if run.verify_witness::<P_FIXED>(cand, &theta_w) {
                                            run.record_kept::<P_FIXED>(cand, &theta_w);
                                            added_row = Some(cand);
                                        }
                                    }
                                }
                            }
                            if added_row.is_none() {
                                allow_early = false;
                                mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                continue;
                            }
                        } else if let Some(x_64) =
                            run.refine_or_lu_x64::<P_FIXED>(&mut pool[act_s], cached_b_inv_64, cand)
                        {
                            let v_cand = run.eval_cand_viol_64::<P_FIXED>(cand, &x_64);
                            if v_cand <= 0.0 {
                                if early_stopped && allow_early && cut_iter + 1 < MAX_INLINE_CUTS {
                                    allow_early = false;
                                    mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                    continue;
                                }
                                let red_ok2 = if is_opt && lu_cert_tried && cached_b_inv_64.valid {
                                    false
                                } else {
                                    let y_hint = if is_opt {
                                        None
                                    } else if !early_stopped {
                                        Some(pool[act_s].yk)
                                    } else {
                                        y32_opt
                                    };
                                    run.certify_red_cold(
                                        &mut pool[act_s],
                                        &mut hoisted_pool[h_s],
                                        cached_b_inv_64,
                                        y_hint.as_ref(),
                                        cand,
                                    )
                                };
                                if !pool[act_s].valid {
                                    kill_act_slot!();
                                }
                                if red_ok2 {
                                    run.mark_redundant::<P_FIXED>(cand);
                                    cand_certified_red = true;
                                    mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                    break;
                                } else {
                                    run.defer_cand::<P_FIXED>(cand);
                                    mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                    break;
                                }
                            } else {
                                let (acc_opt, kept_opt) = run.accept_witness_or_ray_from_x64(
                                    &x_64,
                                    v_cand,
                                    cand,
                                    f32_best_row,
                                );
                                if let Some(acc_r) = acc_opt {
                                    added_row = Some(acc_r);
                                } else if let Some(kh) = kept_opt {
                                    let st = run.repair_kept_hit_cold(
                                        &mut pool[act_s],
                                        &mut pool_x,
                                        act_s,
                                        &mut hoisted_pool[h_s],
                                        cached_b_inv_64,
                                        kh,
                                        false,
                                        &a_cand32,
                                        s_c32,
                                        early_stopped,
                                        &mut allow_early,
                                        cut_iter,
                                        &mut pre_max,
                                        repair_single_cut_outlined::<T, CAP, P_FIXED>,
                                    );
                                    if st == 1 {
                                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                        continue;
                                    } else if st == 2 {
                                        mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);
                                        run.defer_cand::<P_FIXED>(cand);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    mr_prof_stop(MinrepSubBucket::WitnessRay, t_wit_all);

                    let hit_r = match added_row {
                        Some(r) => r,
                        None => {
                            if early_stopped && allow_early && cut_iter + 1 < MAX_INLINE_CUTS {
                                allow_early = false;
                                continue;
                            }
                            run.defer_cand::<P_FIXED>(cand);
                            break;
                        }
                    };

                    let hit_side = run.ws.dom_box_side[hit_r] as usize;
                    let prev_basis = pool[act_s].basis;
                    let mut rep_c_exact = false;
                    let mut box_shifted = false;

                    let mut need_repair = false;
                    let mut rep_enter = None;
                    if clamp_dom_box && hit_side < 2 * p {
                        let dim = hit_side >> 1;
                        let is_pos = (hit_side & 1) == 0;
                        if hit_side == cand_side {
                            relaxed_dom = None;
                        }
                        let (virt_id, delta32, new_b32, moved_f32, moved_f64) =
                            run.tighten_dom_box_side(hit_side, hit_r);
                        if moved_f32 {
                            pool_x.invalidate_box_cut_avx2::<T, P_FIXED, H_SLOTS>(
                                pool,
                                hoisted_pool,
                                act_s,
                                dim,
                                is_pos,
                                new_b32,
                                virt_id,
                                p,
                            );
                        }
                        if hit_r == cand && !run.has_undec() {
                            if moved_f32 || moved_f64 {
                                kill_act_slot!();
                            }
                            break;
                        }
                        let mut in_bas_k = p;
                        for k in 0..p {
                            if pool[act_s].basis[k] as usize == virt_id {
                                in_bas_k = k;
                                break;
                            }
                        }
                        if in_bas_k < p {
                            hoisted_pool[h_s].invalidate();
                            if moved_f64 || moved_f32 {
                                cached_b_inv_64.valid = false;
                            }
                            if moved_f32 {
                                if delta32 != 0.0 {
                                    let mut all_fin = true;
                                    for j in 0..p {
                                        let xj = fma_f32_avx2(
                                            delta32,
                                            pool[act_s].bt[j][in_bas_k],
                                            pool[act_s].x[j],
                                        );
                                        pool[act_s].x[j] = xj;
                                        if !xj.is_finite() {
                                            all_fin = false;
                                        }
                                    }
                                    if !all_fin {
                                        pool[act_s].valid = false;
                                        pool_x.clear_slot(act_s);
                                        cached_b_inv_64.valid = false;
                                        if run.ws.state[cand] == RowState::Unknown {
                                            run.defer_cand::<P_FIXED>(cand);
                                        }
                                        break;
                                    }
                                    box_shifted = true;
                                }
                                pool[act_s].sl_n = u8::MAX;
                                pool[act_s].cone_scanned = false;
                                pool[act_s].dom_scanned = false;
                                need_repair = true;
                            }
                        } else if moved_f32 {
                            let d_hit = if is_pos {
                                pool[act_s].x[dim]
                            } else {
                                -pool[act_s].x[dim]
                            };
                            if d_hit - new_b32
                                > slack_viol_tol_f32(new_b32, pool[act_s].x_inf::<P_FIXED>(p), p)
                            {
                                need_repair = true;
                                rep_enter = Some(virt_id);
                            }
                        }
                    } else {
                        pool_x.invalidate_poly_cut_avx2::<T, P_FIXED, H_SLOTS>(
                            pool,
                            hoisted_pool,
                            act_s,
                            &run.ws.hs32,
                            hit_r,
                            p,
                        );
                        if (hit_r == cand && !run.has_undec())
                            || ((hit_r == cand || run.ws.state[cand] != RowState::Unknown)
                                && (pool_x.valid_mask & !(1u8 << act_s)) != 0)
                        {
                            kill_act_slot!();
                            break;
                        }
                        let (d_hit, b_hit) = pool[act_s].row_dot_x::<P_FIXED>(
                            &run.ws.hs32,
                            &run.box_pos32,
                            &run.box_neg32,
                            m,
                            p,
                            hit_r,
                        );
                        if !pool[act_s].is_in_basis::<P_FIXED>(hit_r, p)
                            && d_hit - b_hit
                                > slack_viol_tol_f32(b_hit, pool[act_s].x_inf::<P_FIXED>(p), p)
                        {
                            need_repair = true;
                            rep_enter = Some(hit_r);
                        }
                    }
                    if need_repair {
                        if (hit_r == cand || run.ws.state[cand] != RowState::Unknown)
                            && (pool_x.valid_mask & !(1u8 << act_s)) != 0
                        {
                            kill_act_slot!();
                            break;
                        }
                        hoisted_pool[h_s].invalidate();
                        cached_b_inv_64.valid = false;
                        let use_cone_dir = early_stopped || cand_side < 2 * p;
                        let (c_rep, yk_ready) = if use_cone_dir {
                            let s_ctx = run.simplex_ctx();
                            (
                                basis_cone_interior_dir_avx2::<T, CAP, P_FIXED>(
                                    &mut pool[act_s],
                                    &s_ctx,
                                    p,
                                ),
                                true,
                            )
                        } else {
                            (a_cand32, false)
                        };
                        let t_rep = mr_prof_start();
                        let (rep_ok, c_exact) = run.repair_vtx::<P_FIXED>(
                            &mut pool[act_s],
                            cached_b_inv_64,
                            rep_enter,
                            &c_rep,
                            yk_ready,
                            !use_cone_dir && cand_side >= 2 * p,
                            true,
                        );
                        mr_prof_stop(MinrepSubBucket::Repair, t_rep);
                        if !rep_ok {
                            pool[act_s].valid = false;
                            pool_x.clear_slot(act_s);
                            if run.ws.state[cand] == RowState::Unknown {
                                run.defer_cand::<P_FIXED>(cand);
                            }
                            break;
                        }
                        pool_x.sync_slot::<T, P_FIXED>(act_s, &pool[act_s], p);
                        rep_c_exact = c_exact;
                    }
                    if hit_r == cand || run.ws.state[cand] != RowState::Unknown {
                        break;
                    }
                    if !box_shifted && pool[act_s].basis[..p] == prev_basis[..p] {
                        if early_stopped && allow_early && cut_iter + 1 < MAX_INLINE_CUTS {
                            allow_early = false;
                            continue;
                        }
                        run.defer_cand::<P_FIXED>(cand);
                        break;
                    }
                    if cut_iter + 1 == MAX_INLINE_CUTS {
                        run.defer_cand::<P_FIXED>(cand);
                        break;
                    }
                    if let Some(pm) = build_pre_max_after_repair::<T, CAP, P_FIXED>(
                        &pool[act_s],
                        &a_cand32,
                        s_c32,
                        early_stopped,
                        allow_early,
                        rep_c_exact,
                        p,
                    ) {
                        pre_max = Some(pm);
                    }
                }
            }

            if let Some((dim, is_pos, old_b64, old_b32)) = relaxed_dom {
                if is_pos {
                    run.box_pos64[dim] = old_b64;
                    run.box_pos32[dim] = old_b32;
                } else {
                    run.box_neg64[dim] = old_b64;
                    run.box_neg32[dim] = old_b32;
                }
                if pool_len > 0 {
                    let pool = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
                    if pool[act_s].valid {
                        let virt_id = m + 2 * dim + usize::from(!is_pos);
                        let xv = if is_pos {
                            pool[act_s].x[dim]
                        } else {
                            -pool[act_s].x[dim]
                        };
                        if pool[act_s].is_in_basis::<P_FIXED>(virt_id, p)
                            || !(xv - old_b32
                                <= slack_viol_tol_f32(old_b32, pool[act_s].x_inf::<P_FIXED>(p), p))
                        {
                            pool[act_s].valid = false;
                            pool_x.clear_slot(act_s);
                            (*hoisted_ptr.add(hoisted_slot::<H_SLOTS>(act_s))).invalidate();
                            cached_b_inv_64.valid = false;
                        }
                    }
                }
            }

            if run.ws.timed_out {
                break;
            }

            if !cold_ok {
                if pool_x.valid_mask == 0 && cand_side >= 2 * p && run.consec_defer >= 2 {
                    break;
                }
                continue;
            }

            let pool = core::slice::from_raw_parts_mut(pool_ptr, pool_len);
            let hoisted_len = if H_SLOTS == 1 { 1 } else { pool_len };
            let hoisted_pool = core::slice::from_raw_parts_mut(hoisted_ptr, hoisted_len);
            if pool[act_s].valid {
                let want_poly =
                    cand_certified_red && !pool[act_s].cone_scanned && run.ws.n_undec >= 2;
                let want_dom = !pool[act_s].dom_scanned
                    && run.undec_dom_mask != 0
                    && (cand_certified_red || run.ws.n_undec == 0);
                if want_poly || want_dom {
                    if want_poly {
                        pool[act_s].cone_scanned = true;
                    }
                    if want_dom {
                        pool[act_s].dom_scanned = true;
                    }
                    let mut scan_ctx =
                        run.cone_scan_ctx(&mut hoisted_pool[hoisted_slot::<H_SLOTS>(act_s)]);
                    if want_poly {
                        let t_cp = mr_prof_start();
                        hint_row =
                            cone_scan_batch_avx2::<T, CAP, P_FIXED>(&pool[act_s], &mut scan_ctx);
                        mr_prof_stop(MinrepSubBucket::ConePoly, t_cp);
                    }
                    if want_dom {
                        let t_cd = mr_prof_start();
                        let want_dom_hint = scan_ctx.ws.n_undec == 0;
                        let dom_hint = cone_scan_dom_box_avx2::<T, CAP, P_FIXED>(
                            &pool[act_s],
                            &mut scan_ctx,
                            want_dom_hint,
                        );
                        mr_prof_stop(MinrepSubBucket::ConeDom, t_cd);
                        if want_dom_hint && dom_hint.is_some() {
                            hint_row = dom_hint;
                        }
                    }
                }
            }
        }
    }

    let pool_slice = core::slice::from_raw_parts(pool_ptr, pool_len);
    let warm_basis_out = run.export_final_vtx_and_warm_basis(pool_slice, has_unit_box);

    let n_kept_poly = run.n_kept;
    #[cfg(test)]
    if n_kept_poly < run.kept_stride {
        let ks = run.kept_stride;
        for j in 0..p {
            run.ws.kept_cols32[j * ks + n_kept_poly..(j + 1) * ks].fill(0.0);
        }
        run.ws.kept_b32[n_kept_poly..ks].fill(f32::INFINITY);
    }
    let n_kept_total = n_kept_poly + run.n_kept_dom_box;
    for k in 0..run.n_kept_dom_box {
        run.ws.kept[n_kept_poly + k] = run.kept_dom_box[k >> 1][k & 1];
    }

    (
        run.lp_calls,
        n_kept_total,
        warm_basis_out,
        run.inv_s64_ready,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_clarkson_tile<
    const T: usize,
    const CAP: usize,
    const P_FIXED: usize,
    const H_SLOTS: usize,
>(
    ws: &mut MinrepWorkspace,
    m: usize,
    p_dyn: usize,
    outer_box_bound: f64,
    has_unit_box: bool,
    min_s_64: f64,
    r_c: f64,
    deadline: Option<Instant>,
) {
    let p = eff_p::<P_FIXED>(p_dyn);
    let init_kept = prepare_clarkson_f32_buffers::<CAP>(ws, m, p);
    let (mut lp_calls, n_kept, warm_opt, inv_s64_ready) = unsafe {
        clarkson_f32_avx2::<T, CAP, P_FIXED, H_SLOTS>(
            ws,
            m,
            p,
            init_kept,
            outer_box_bound,
            has_unit_box,
            min_s_64,
            r_c,
            deadline,
        )
    };
    ws.a_flat.truncate(m * p);
    ws.kept.truncate(n_kept);

    if ws.timed_out {
        ws.final_vtx.clear();
        fill_batch_from_kept(ws, p, lp_calls);
        return;
    }

    if ws.state[..m].contains(&RowState::Unknown) {
        let t_fb = mr_prof_start();
        ws.final_vtx.clear();
        let min_s = ws.slacks_64[..m]
            .iter()
            .copied()
            .fold(f64::INFINITY, |a, b| {
                if b.is_finite() {
                    a.min(b)
                } else {
                    f64::NEG_INFINITY
                }
            });
        ClarksonVertexF64::resolve_rows_ws(
            ws,
            m,
            p,
            min_s,
            outer_box_bound,
            r_c,
            warm_opt.as_ref().map(|b| &b[..p]),
            inv_s64_ready,
            inv_s64_ready,
            deadline,
            &mut lp_calls,
        );
        mr_prof_stop(MinrepSubBucket::F64Fb, t_fb);
    }
    let t_fill = mr_prof_start();
    fill_batch_from_kept(ws, p, lp_calls);
    mr_prof_stop(MinrepSubBucket::FillExp, t_fill);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_minrep_f32_ws(
    ws: &mut MinrepWorkspace,
    m: usize,
    p: usize,
    outer_box_bound: f64,
    has_unit_box: bool,
    min_s_64: f64,
    r_c: f64,
    deadline: Option<Instant>,
) {
    macro_rules! call_tile {
        ($t:literal, $cap:literal, $pf:literal, $hs:expr) => {
            dispatch_clarkson_tile::<$t, $cap, $pf, $hs>(
                ws,
                m,
                p,
                outer_box_bound,
                has_unit_box,
                min_s_64,
                r_c,
                deadline,
            )
        };
    }
    match p {
        3 => call_tile!(1, 8, 3, 1),
        4 => call_tile!(1, 8, 4, 1),
        5 => call_tile!(1, 8, 5, 1),
        6 => call_tile!(1, 8, 6, 1),
        7 => call_tile!(1, 8, 7, 1),
        8 => call_tile!(1, 8, 8, 1),
        9..=16 => call_tile!(2, 16, 0, POOL_SLOTS),
        17..=24 => call_tile!(3, 24, 0, POOL_SLOTS),
        25..=32 => call_tile!(4, 32, 0, POOL_SLOTS),
        _ => unreachable!("run_minrep_f32_ws requires 3 <= p <= 32"),
    }
}

#[cfg(test)]
mod minrep_f32_tests {
    use crate::kkt::RowKind;
    use crate::minrep::{
        compute_minrep, compute_minrep_f64, compute_minrep_recenter_batch_unit_ws,
        fbbt_dom_box_f64, AnchorVec, EntryFacetHint, MinrepWorkspace,
    };

    fn normalize_row(a: &[f64], b: f64) -> (Vec<f64>, f64) {
        let nrm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        (a.iter().map(|v| v / nrm).collect(), b / nrm)
    }

    fn push_unit_box(a: &mut Vec<f64>, b: &mut Vec<f64>, kinds: &mut Vec<RowKind>, p: usize) {
        for j in 0..p {
            let mut rp = vec![0.0; p];
            rp[j] = 1.0;
            a.extend_from_slice(&rp);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(j as u16, 1));

            let mut rn = vec![0.0; p];
            rn[j] = -1.0;
            a.extend_from_slice(&rn);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(j as u16, -1));
        }
    }

    fn facet_orig_set(res: &crate::minrep::MinrepResult) -> Vec<usize> {
        let mut out: Vec<usize> = res.facets.iter().map(|f| f.orig_row).collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn dag_exact_unit_box_certifies_tight_kkt_and_matches_f64() {
        // KKT rows that are strictly redundant against [-1, 1]^p with tiny margin 1e-5
        // must certify cleanly in one pass against the exact unit box.
        for p in [3usize, 5, 8, 12] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();

            // Active non-redundant diagonal cut near one corner so the region is non-trivial.
            let mut cut = vec![0.0; p];
            cut[0] = 1.0;
            cut[1] = 1.0;
            let (cn, cb) = normalize_row(&cut, 1.5);
            a.extend_from_slice(&cn);
            b.push(cb);
            kinds.push(RowKind::Inactive(0));

            // Tight redundant KKT cuts supported by exact unit-box corners (margin = 1e-5).
            for k in 0..p {
                let mut r = vec![0.0; p];
                r[k] = 1.0;
                r[(k + 1) % p] = -1.0;
                let (rn, rb) = normalize_row(&r, 2.0 + 1e-5);
                a.extend_from_slice(&rn);
                b.push(rb);
                kinds.push(RowKind::Inactive((k + 1) as u32));
            }
            // Extra redundant KKT cuts with larger margins to exercise cone_scan as well.
            for k in 0..p {
                let mut r = vec![0.0; p];
                r[k] = -1.0;
                r[(k + 2) % p] = -1.0;
                let (rn, rb) = normalize_row(&r, 2.05);
                a.extend_from_slice(&rn);
                b.push(rb);
                kinds.push(RowKind::Dual(k as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.5;
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "DAG exact unit-box mismatch at p={p}"
            );
            // Only the 1 active diagonal cut + 2*p unit-box walls are irredundant.
            assert_eq!(res_fast.facets.len(), 1 + 2 * p);
        }
    }

    #[test]
    fn dag_dom_box_never_cross_deletes_and_certifies_from_kept_only() {
        // Test 1: Mutually coupled KKT rows where two box walls are BOTH irredundant
        // and two other box walls are strictly redundant via kept KKT rows (including |R_kept| < p).
        let p = 4usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        // theta_0 <= 0.6 makes +e_0 <= 1.0 redundant purely from R_kept (even if other walls undecided).
        let (r0, b0) = normalize_row(&[1.0, 0.0, 0.0, 0.0], 0.6);
        a.extend_from_slice(&r0);
        b.push(b0);
        kinds.push(RowKind::Inactive(0));

        // Coupled oblique cuts: theta_1 - 0.15 * theta_2 <= 0.5 and theta_2 - 0.15 * theta_1 <= 0.5
        // Together they bound both theta_1 <= 0.5/0.85 < 1 and theta_2 <= 0.5/0.85 < 1 purely from R_kept,
        // while theta_3 remains bounded ONLY by the unit box walls +/-theta_3 <= 1.0!
        let (r1, b1) = normalize_row(&[0.0, 1.0, -0.15, 0.0], 0.5);
        a.extend_from_slice(&r1);
        b.push(b1);
        kinds.push(RowKind::Inactive(1));

        let (r2, b2) = normalize_row(&[0.0, -0.15, 1.0, 0.0], 0.5);
        a.extend_from_slice(&r2);
        b.push(b2);
        kinds.push(RowKind::Inactive(2));

        // One-sided coupling on theta_3: theta_1 - 0.2 * theta_3 <= 0.9 (redundant against kept+box),
        // while +/-theta_3 <= 1.0 MUST survive!
        let (r3, b3) = normalize_row(&[0.0, 1.0, 0.0, -0.2], 0.95);
        a.extend_from_slice(&r3);
        b.push(b3);
        kinds.push(RowKind::Dual(0));

        // Single-sided coupling where theta_3 <= 1.0 is KEPT and makes theta_2 + 0.1*theta_3 <= 0.7?
        // Add another system where one box wall is implied only AFTER another box wall is kept:
        // theta_0 - 0.1 * theta_3 <= 0.5 (redundant? No, at theta_3=1 -> theta_0<=0.6, at theta_3=-1 -> theta_0<=0.4;
        // make -theta_0 - 0.1 * theta_3 <= 0.5 so -theta_0 <= 1 requires theta_3 >= -1 (a KEPT box wall)!).
        let (r4, b4) = normalize_row(&[-1.0, 0.0, 0.0, -0.1], 0.5);
        a.extend_from_slice(&r4);
        b.push(b4);
        kinds.push(RowKind::Inactive(3));

        push_unit_box(&mut a, &mut b, &mut kinds, p);

        let q = b.len();
        let theta_c = vec![0.0; p];
        let r_c = 0.25;
        let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
        assert_eq!(
            facet_orig_set(&res_fast),
            facet_orig_set(&res_f64),
            "dom_box DAG certification diverged from f64"
        );
    }

    #[test]
    fn coincident_kkt_and_dom_box_wall_matches_f64() {
        // Test BOTH orderings:
        // (1) KKT row identical to +e_0 <= 1.0 arriving BEFORE DomainBox(0, +1) (db == 0.0),
        // (2) KKT row at -e_1 <= 1.0 - 1e-13 arriving AFTER DomainBox(1, -1) (db < 0.0),
        // (3) Redundant KKT row at +e_2 <= 1.0 + 1e-11 (within copy_tol, db > 0.0).
        let p = 3usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        // (1) KKT before DomainBox with exact b == 1.0
        a.extend_from_slice(&[1.0, 0.0, 0.0]);
        b.push(1.0);
        kinds.push(RowKind::Inactive(10));

        // Active oblique facet so it is not just a pure cube
        let (ro, bo) = normalize_row(&[1.0, 1.0, 1.0], 2.2);
        a.extend_from_slice(&ro);
        b.push(bo);
        kinds.push(RowKind::Dual(11));

        // DomainBox walls
        push_unit_box(&mut a, &mut b, &mut kinds, p);

        // (2) KKT after DomainBox with b == 1.0 - 1e-13 on -e_1
        a.extend_from_slice(&[0.0, -1.0, 0.0]);
        b.push(1.0 - 1e-13);
        kinds.push(RowKind::Inactive(12));

        // (3) KKT after DomainBox with b == 1.0 + 1e-11 on +e_2
        a.extend_from_slice(&[0.0, 0.0, 1.0]);
        b.push(1.0 + 1e-11);
        kinds.push(RowKind::Dual(13));

        let q = b.len();
        let theta_c = vec![0.0; p];
        let r_c = 0.5;

        let mut ws_fast = MinrepWorkspace::new();
        compute_minrep_recenter_batch_unit_ws(
            &mut ws_fast,
            &a,
            &b,
            &kinds,
            q,
            p,
            &theta_c,
            r_c,
            false,
            false,
            true,
            None,
            None,
            None,
            None,
        );
        let res_fast = ws_fast.batch.to_minrep_result();
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

        assert_eq!(
            facet_orig_set(&res_fast),
            facet_orig_set(&res_f64),
            "coincident KKT+DomainBox mismatch vs f64"
        );
        // Verify touches_domain_boundary is true for the coincident KKT facet (orig_row 0).
        let f0 = res_fast
            .facets
            .iter()
            .find(|f| f.orig_row == 0)
            .expect("coincident KKT+DomainBox facet must be kept");
        assert!(f0.touches_domain_boundary);
        assert!(f0.copy_kinds.contains(&RowKind::DomainBox(0, 1)));
    }

    #[test]
    fn near_tie_ray_and_parent_anchor_hints_match_f64() {
        // Construct a 4D region with:
        // - facets protruding only slightly past an existing vertex (testing early_viol_thr_f32),
        // - valid non-exact_1bit parent anchor hint (strictly interior to its facet),
        // - invalid non-exact_1bit parent anchor hint (violating another facet, triggering f32 prescreen).
        let p = 4usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        // Near-tie corner chamfer: theta_0 + theta_1 <= 1.999 (protrudes ~5e-4 past vertex (1,1,*,*))
        let (r0, b0) = normalize_row(&[1.0, 1.0, 0.0, 0.0], 1.999);
        a.extend_from_slice(&r0);
        b.push(b0);
        kinds.push(RowKind::Inactive(0));

        // Second small chamfer: theta_0 + theta_1 + 0.05*theta_2 <= 2.0485 (irredundant near-tie!)
        let (r1, b1) = normalize_row(&[1.0, 1.0, 0.05, 0.0], 2.0485);
        a.extend_from_slice(&r1);
        b.push(b1);
        kinds.push(RowKind::Inactive(1));

        // Clean active facet for valid non-exact_1bit anchor hint: -theta_2 - theta_3 <= 1.2
        let (r2, b2) = normalize_row(&[0.0, 0.0, -1.0, -1.0], 1.2);
        a.extend_from_slice(&r2);
        b.push(b2);
        kinds.push(RowKind::Dual(2));

        // Non-collinear redundant facet (survives dedup!) for invalid non-exact_1bit anchor hint:
        // -0.1*theta_1 - theta_2 - theta_3 <= 1.4 (implied by r2 + (-theta_1 <= 1.0) => <= 1.3 < 1.4).
        let (r3, b3) = normalize_row(&[0.0, -0.1, -1.0, -1.0], 1.4);
        a.extend_from_slice(&r3);
        b.push(b3);
        kinds.push(RowKind::Dual(3));

        // Additional active + redundant rows so m >= 16 exercises 8-wide f32 prescreen + cone_scan.
        for k in 0..8usize {
            let mut v = vec![0.0; p];
            v[k % p] = 1.0;
            v[(k + 1) % p] = if (k & 1) == 0 { 0.5 } else { -0.5 };
            let (rn, rb) = normalize_row(&v, 1.7 + 0.05 * (k as f64));
            a.extend_from_slice(&rn);
            b.push(rb);
            kinds.push(RowKind::Inactive((10 + k) as u32));
        }

        push_unit_box(&mut a, &mut b, &mut kinds, p);

        let q = b.len();
        let theta_c = vec![0.0; p];
        let r_c = 0.3;

        let mut ws = MinrepWorkspace::new();
        // Valid anchor on r2: theta = (0, 0, -0.6, -0.6) -> -(-0.6)-(-0.6) = 1.2, strictly satisfies all others.
        ws.entry_facet_hints.push(EntryFacetHint {
            kind: RowKind::Dual(2),
            anchor: AnchorVec::from_slice(&[0.0, 0.0, -0.6, -0.6]),
            exact_1bit_flip: false,
        });
        // Invalid anchor on r3: theta = (0, 0, -0.7, -0.7) lies on r3 (r0 == 0),
        // yet strictly violates r2 (-(-0.7)-(-0.7) = 1.4 > 1.2), exercising f32 violation prescreen!
        ws.entry_facet_hints.push(EntryFacetHint {
            kind: RowKind::Dual(3),
            anchor: AnchorVec::from_slice(&[0.0, 0.0, -0.7, -0.7]),
            exact_1bit_flip: false,
        });

        compute_minrep_recenter_batch_unit_ws(
            &mut ws, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None, None,
            None,
        );
        let res_fast = ws.batch.to_minrep_result();
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

        assert_eq!(
            facet_orig_set(&res_fast),
            facet_orig_set(&res_f64),
            "near-tie + parent-anchor hints mismatch vs f64"
        );
        assert!(res_fast.facets.iter().any(|f| f.orig_row == 0));
        assert!(res_fast.facets.iter().any(|f| f.orig_row == 2));
        assert!(!res_fast.facets.iter().any(|f| f.orig_row == 3));
    }

    #[test]
    fn high_dim_tiled_p9_p17_matches_f64() {
        for p in [9usize, 17] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();

            // Active simplex-like cuts + redundant outer cuts across T = 2 and T = 3 tiles.
            for k in 0..p {
                let mut v = vec![0.0; p];
                v[k] = 1.0;
                v[(k + 1) % p] = 1.0;
                let (rn, rb) = normalize_row(&v, 1.6);
                a.extend_from_slice(&rn);
                b.push(rb);
                kinds.push(RowKind::Inactive(k as u32));

                let (rn2, rb2) = normalize_row(&v, 1.85);
                a.extend_from_slice(&rn2);
                b.push(rb2);
                kinds.push(RowKind::Dual(k as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.4;
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "high-dim T>=2 mismatch at p={p}"
            );
        }
    }

    #[test]
    fn finite_box_certifies_coupled_p10_without_defer_or_cross_delete() {
        // p = 10 coupled region exercising exact unit-box `[-1, 1]^10` zero-inflation certification:
        // - Dims 0..5: coupled oblique KKT rows depending on unkept box walls in dims 5..10
        //   strictly imply all 10 unit-box walls `±theta_{0..5} <= 1.0` over `[-1, 1]^10`,
        //   so `certify_red` / `cone_scan_dom_box_avx2` must certify them in one shot without
        //   hitting `f64::INFINITY` noise rejection or deferring to scalar `f64`.
        // - Dims 5, 6: mutually coupled corridor `|theta_5 - theta_6| <= 0.05` whose 4 box walls
        //   are all irredundant (100% immune to circular cross-deletion).
        // - Dims 7, 8: asymmetric coupling `theta_7 - 0.98 * theta_8 <= 0.005` making `+e_7 <= 1.0`
        //   redundant over `[-1, 1]^10` while keeping `-e_7` and `±e_8` irredundant.
        // - Dim 9: both `±e_9 <= 1.0` remain irredundant.
        let p = 10usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        for j in 0..5usize {
            let mut rp = vec![0.0; p];
            rp[j] = 1.0;
            rp[(j + 1) % 5] = -0.1;
            rp[5 + j] = 0.05;
            let (an, bn) = normalize_row(&rp, 0.72);
            a.extend_from_slice(&an);
            b.push(bn);
            kinds.push(RowKind::Inactive((2 * j) as u32));

            let mut rn = vec![0.0; p];
            rn[j] = -1.0;
            rn[(j + 1) % 5] = 0.1;
            rn[5 + j] = -0.05;
            let (an, bn) = normalize_row(&rn, 0.72);
            a.extend_from_slice(&an);
            b.push(bn);
            kinds.push(RowKind::Inactive((2 * j + 1) as u32));
        }

        // Mutually coupled corridor on dims 5, 6: all 4 box walls on dims 5, 6 must survive.
        let mut c56 = vec![0.0; p];
        c56[5] = 1.0;
        c56[6] = -1.0;
        let (an, bn) = normalize_row(&c56, 0.05);
        a.extend_from_slice(&an);
        b.push(bn);
        kinds.push(RowKind::Dual(20));

        let mut c65 = vec![0.0; p];
        c65[5] = -1.0;
        c65[6] = 1.0;
        let (an, bn) = normalize_row(&c65, 0.05);
        a.extend_from_slice(&an);
        b.push(bn);
        kinds.push(RowKind::Dual(21));

        // Asymmetric tight coupling on dims 7, 8: `+e_7 <= 1.0` is redundant while `+e_8 <= 1.0` is kept.
        let mut c78 = vec![0.0; p];
        c78[7] = 1.0;
        c78[8] = -0.98;
        let (an, bn) = normalize_row(&c78, 0.005);
        a.extend_from_slice(&an);
        b.push(bn);
        kinds.push(RowKind::Dual(22));

        push_unit_box(&mut a, &mut b, &mut kinds, p);

        let q = b.len();
        let theta_c = vec![0.0; p];
        let r_c = 0.003;

        let mut ws = MinrepWorkspace::new();
        compute_minrep_recenter_batch_unit_ws(
            &mut ws, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None, None,
            None,
        );
        let res_fast = ws.batch.to_minrep_result();
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

        assert_eq!(
            facet_orig_set(&res_fast),
            facet_orig_set(&res_f64),
            "p=10 coupled finite-box mismatch vs f64"
        );
        assert_eq!(res_fast.facets.len(), 22);
        let deferred_rows: Vec<_> = (0..ws.b_flat.len())
            .filter(|&r| ws.deferred[r] != 0)
            .map(|r| {
                (
                    r,
                    ws.orig_rows[r],
                    ws.kinds[r],
                    ws.dom_box_side[r],
                    ws.state[r],
                )
            })
            .collect();
        assert!(
            deferred_rows.is_empty(),
            "coupled p=10 exact-unit-box deferred rows: {deferred_rows:?}"
        );
    }

    #[test]
    fn exact_unit_box_strict_lt_prevents_cross_delete_and_certifies_tight_box() {
        // Exercises exact [-1, 1]^p zero-inflation convexity certification:
        // - Dims 0, 1: tight symmetric corridor |theta_0 - theta_1| <= 1e-4; all 4 box walls
        //   touch at +-1.0 and MUST survive (zero cross-deletion without 1.01 inflation).
        // - Dims 2, 3: tight implication theta_2 - 0.9999 * theta_3 <= 5e-5 -> max theta_2 = 0.99995 < 1.0;
        //   +e_2 <= 1.0 MUST certify strictly redundant (`ub < 0.0`)
        //   with zero deferrals, while +e_3 <= 1.0 survives as a true box facet.
        let p = 4usize;
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut kinds = Vec::new();

        let (r0, b0) = normalize_row(&[1.0, -1.0, 0.0, 0.0], 1e-4);
        a.extend_from_slice(&r0);
        b.push(b0);
        kinds.push(RowKind::Dual(0));

        let (r1, b1) = normalize_row(&[-1.0, 1.0, 0.0, 0.0], 1e-4);
        a.extend_from_slice(&r1);
        b.push(b1);
        kinds.push(RowKind::Dual(1));

        let (r2, b2) = normalize_row(&[0.0, 0.0, 1.0, -0.9999], 5e-5);
        a.extend_from_slice(&r2);
        b.push(b2);
        kinds.push(RowKind::Inactive(2));

        let (r3, b3) = normalize_row(&[0.0, 0.0, -1.0, 0.9999], 5e-5);
        a.extend_from_slice(&r3);
        b.push(b3);
        kinds.push(RowKind::Inactive(3));

        push_unit_box(&mut a, &mut b, &mut kinds, p);

        let q = b.len();
        let theta_c = vec![0.0; p];
        let r_c = 1e-5;
        let mut ws = MinrepWorkspace::new();
        compute_minrep_recenter_batch_unit_ws(
            &mut ws, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None, None,
            None,
        );
        let res_fast = ws.batch.to_minrep_result();
        let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

        assert_eq!(
            facet_orig_set(&res_fast),
            facet_orig_set(&res_f64),
            "exact unit-box strict-< mismatch vs f64"
        );
        // 4 oblique cuts + 4 corridor box walls (+/-0, +/-1) + 2 dim-3 box walls (+/-3) = 10 facets;
        // both +/-e_2 <= 1.0 are strictly redundant (`max |theta_2| = 0.99995 < 1.0`).
        assert_eq!(res_fast.facets.len(), 10);
        assert!(
            ws.deferred[..ws.b_flat.len()].iter().all(|&d| d == 0),
            "tight unit-box walls should certify without deferral"
        );
    }

    #[test]
    fn exact_unit_box_dense_oblique_and_box_match_f64_across_tiles() {
        // Exercise exact zero-inflation [-1, 1]^p unit-box, T = 1/2/3 cone certification,
        // and zero-relax basis-edge box witnesses across p = 3, 6, 8, 12, 20.
        for p in [3usize, 6, 8, 12, 20] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();

            // 2*p tight irredundant oblique facets around origin.
            for k in 0..p {
                let mut vp = vec![0.0; p];
                vp[k] = 1.0;
                vp[(k + 1) % p] = 0.7;
                if p >= 4 {
                    vp[(k + 2) % p] = -0.3;
                }
                let (an, bn) = normalize_row(&vp, 0.85 + 0.01 * ((k % 5) as f64));
                a.extend_from_slice(&an);
                b.push(bn);
                kinds.push(RowKind::Inactive((2 * k) as u32));

                let mut vn = vec![0.0; p];
                vn[k] = -1.0;
                vn[(k + 1) % p] = 0.6;
                let (an, bn) = normalize_row(&vn, 0.88 + 0.01 * ((k % 3) as f64));
                a.extend_from_slice(&an);
                b.push(bn);
                kinds.push(RowKind::Inactive((2 * k + 1) as u32));

                // Outer redundant shell (non-collinear, must be eliminated)
                let mut vr = vec![0.0; p];
                vr[k] = 1.0;
                vr[(k + 1) % p] = 0.75;
                let (an, bn) = normalize_row(&vr, 1.9);
                a.extend_from_slice(&an);
                b.push(bn);
                kinds.push(RowKind::Dual(k as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.35;
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "exact unit-box dense oblique mismatch vs f64 at p={p}"
            );
            assert!(
                res_fast.facets.len() >= 2 * p,
                "expected at least 2*p facets at p={p}, got {}",
                res_fast.facets.len()
            );
        }
    }

    #[test]
    fn minrep_f64_phase2_skips_warm_basis_containing_cand() {
        use crate::minrep::RowState;
        use crate::minrep_f64::ClarksonVertexF64;

        let run_case = |r_other_a: [f64; 3],
                        r_other_b: f64,
                        r_a_b: f64,
                        r_b_b: f64,
                        cand0_a: [f64; 3],
                        cand0_b: f64|
         -> (RowState, u8, Vec<f64>, Vec<f64>, Vec<f64>) {
            let p = 3usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            // Rows 0..6: kept unit box `[-1, 1]^3`.
            for j in 0..p {
                for sgn in [1.0f64, -1.0f64] {
                    let mut row = [0.0f64; 3];
                    row[j] = sgn;
                    a.extend_from_slice(&row);
                    b.push(1.0);
                }
            }
            // Row 6 (`cand_0`), Row 7 (`r_other`), Row 8 (`r_a`), Row 9 (`r_b`): all `Unknown`.
            for (raw_a, raw_b) in [
                (cand0_a, cand0_b),
                (r_other_a, r_other_b),
                ([1.0, 0.8, 0.4], r_a_b),
                ([0.4, 0.8, 1.0], r_b_b),
            ] {
                let (an, bn) = normalize_row(&raw_a, raw_b);
                a.extend_from_slice(&an);
                b.push(bn);
            }
            let m = b.len();
            assert_eq!(m, 10);

            let mut ws = MinrepWorkspace::new();
            ws.a_flat = a.clone();
            ws.b_flat = b.clone();
            ws.row_err_flat = vec![0.0; m];
            ws.cur_theta = vec![0.0; p];
            ws.slacks_64 = b.clone();
            ws.state = vec![RowState::Unknown; m];
            ws.skip_mask = vec![0u8; m];
            ws.kept = (0..6).collect();
            for r in 0..6 {
                ws.state[r] = RowState::Kept;
            }
            ws.witness_flat = vec![0.0; m * p];
            ws.has_witness = vec![0u8; m];

            let mut lp_calls = 0usize;
            ClarksonVertexF64::resolve_rows_ws(
                &mut ws,
                m,
                p,
                0.5,
                2.0,
                0.3,
                None,
                false,
                false,
                None,
                &mut lp_calls,
            );
            (
                ws.state[7],
                ws.has_witness[7],
                ws.witness_flat[7 * p..8 * p].to_vec(),
                a,
                b,
            )
        };

        // Case 1: Redundant `r_other` (Row 7) is tight within `repair_rows_f64` tolerance (`2e-12`)
        // behind true facets Rows 8 & 9, gets pivoted into `work.basis` during `cand_0`'s Phase-2,
        // and must not 0-pivot short-circuit: it must be certified `RowState::Redundant`.
        let (st_red, _, _, _, _) = run_case(
            [0.7, 0.8, 0.7],
            1.54,
            1.54 - 2e-12,
            1.54 - 2e-12,
            [0.71, 0.80, 0.69],
            1.59,
        );
        assert_eq!(
            st_red,
            RowState::Redundant,
            "redundant r_other previously in work.basis must be deleted, not falsely kept"
        );

        // Case 2: True irredundant `r_other` (Row 7) ties with Rows 8 & 9 on ray `(1,1,1)` at `t=0.7`,
        // gets pivoted into `work.basis` during `cand_0`'s Phase-2, and must not 0-pivot short-circuit:
        // it must be `RowState::Kept` with a valid strict witness (`has_witness == 1`).
        let (st_kept, hw_kept, wit, a_all, b_all) =
            run_case([0.6, 1.0, 0.6], 1.54, 1.54, 1.54, [0.62, 0.99, 0.59], 1.59);
        assert_eq!(st_kept, RowState::Kept);
        assert_eq!(
            hw_kept, 1,
            "true irredundant r_other previously in work.basis must retain valid strict witness"
        );
        let p = 3usize;
        for r in 0..b_all.len() {
            if r == 6 {
                continue; // cand_0 is redundant
            }
            let dot: f64 = (0..p).map(|j| a_all[r * p + j] * wit[j]).sum();
            if r == 7 {
                assert!(
                    dot > b_all[r] + 1e-12,
                    "witness must strictly violate r_other (dot={dot}, b={})",
                    b_all[r]
                );
            } else {
                assert!(
                    dot <= b_all[r] + 1e-12,
                    "witness must satisfy row {r} (dot={dot}, b={})",
                    b_all[r]
                );
            }
        }
    }

    #[test]
    fn fbbt_and_reduced_dual_dom_box_strict_lt_parity() {
        // 1) p = 5 and p = 12 chamfered cubes with redundant + active unit-box walls.
        for &p in &[5usize, 12usize] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();
            // Tight polyhedral cuts implying |theta_0| <= 0.65, theta_1 <= 0.72, -theta_2 <= 0.80
            // via 2-pass FBBT + multi-row reduced-dual Farkas, while keeping remaining box walls active.
            let mut r0 = vec![0.0; p];
            r0[0] = 1.0;
            r0[1] = 0.25;
            let (rn, bn) = normalize_row(&r0, 0.85);
            a.extend_from_slice(&rn);
            b.push(bn);
            kinds.push(RowKind::Inactive(0));

            let mut r1 = vec![0.0; p];
            r1[0] = 1.0;
            r1[1] = -0.25;
            let (rn, bn) = normalize_row(&r1, 0.85);
            a.extend_from_slice(&rn);
            b.push(bn);
            kinds.push(RowKind::Dual(1));

            let mut r2 = vec![0.0; p];
            r2[0] = -1.0;
            r2[2] = 0.2;
            let (rn, bn) = normalize_row(&r2, 0.78);
            a.extend_from_slice(&rn);
            b.push(bn);
            kinds.push(RowKind::Inactive(2));

            let mut r3 = vec![0.0; p];
            r3[1] = 1.0;
            r3[2] = 0.2;
            let (rn, bn) = normalize_row(&r3, 0.88);
            a.extend_from_slice(&rn);
            b.push(bn);
            kinds.push(RowKind::Dual(3));

            let mut r4 = vec![0.0; p];
            r4[1] = 1.0;
            r4[2] = -0.2;
            let (rn, bn) = normalize_row(&r4, 0.88);
            a.extend_from_slice(&rn);
            b.push(bn);
            kinds.push(RowKind::Inactive(4));

            // Extra chamfer cuts across higher coordinates (multi-row dual cover)
            for k in 3..p {
                let mut v = vec![0.0; p];
                v[k] = 1.0;
                v[k - 1] = 0.35;
                let (rn, bn) = normalize_row(&v, 1.15);
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Inactive((10 + k) as u32));
            }

            push_unit_box(&mut a, &mut b, &mut kinds, p);
            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.25;
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "p={p} chamfered cube diverged from f64 oracle"
            );
        }

        // 2) Tight symmetric corridor: strict_lt must produce 0 cross-deletions.
        {
            let p = 5usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();
            let (r0, b0) = normalize_row(&[1.0, -1.0, 0.0, 0.0, 0.0], 1e-4);
            a.extend_from_slice(&r0);
            b.push(b0);
            kinds.push(RowKind::Dual(0));
            let (r1, b1) = normalize_row(&[-1.0, 1.0, 0.0, 0.0, 0.0], 1e-4);
            a.extend_from_slice(&r1);
            b.push(b1);
            kinds.push(RowKind::Dual(1));
            let (r2, b2) = normalize_row(&[0.0, 0.0, 1.0, -0.9999, 0.0], 5e-5);
            a.extend_from_slice(&r2);
            b.push(b2);
            kinds.push(RowKind::Inactive(2));
            let (r3, b3) = normalize_row(&[0.0, 0.0, -1.0, 0.9999, 0.0], 5e-5);
            a.extend_from_slice(&r3);
            b.push(b3);
            kinds.push(RowKind::Inactive(3));
            let (r4, b4) = normalize_row(&[1.0, 0.0, 0.0, 0.0, 0.0], 1.0005);
            a.extend_from_slice(&r4);
            b.push(b4);
            kinds.push(RowKind::Inactive(4));
            push_unit_box(&mut a, &mut b, &mut kinds, p);
            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 1e-5;
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "tight symmetric corridor diverged from f64 oracle"
            );
            assert_eq!(res_fast.facets.len(), 12);
        }

        // 3) 1e-12 tilted dom_box rows: FBBT must NOT delete an active tilted wall,
        //    and MUST still match exact f64 oracle on both active and redundant tilted walls.
        {
            let p = 5usize;
            // Direct FBBT unit check: poly rows theta_0 <= 1.0 - 5e-13 and -theta_0 <= 0.5;
            // tilted box wall theta_0 + 1e-12 * theta_1 <= 1.0 is STILL active at (1 - 5e-13, 1.0)
            // -> must NOT kill! Tilted -theta_0 + 1e-12 * theta_1 <= 1.0 IS strictly redundant -> MUST kill!
            let mut a_flat4 = vec![0.0; 4 * p];
            a_flat4[0] = 1.0;
            a_flat4[p] = -1.0;
            a_flat4[2 * p] = 1.0;
            a_flat4[2 * p + 1] = 1e-12;
            a_flat4[3 * p] = -1.0;
            a_flat4[3 * p + 1] = 1e-12;
            let b_flat = [1.0 - 5e-13, 0.5, 1.0, 1.0];
            let err_flat = [0.0; 4];
            let mut undec_rows = [[u16::MAX; 2]; 5];
            undec_rows[0][0] = 2; // side 0 (+e_0 tilted active)
            undec_rows[0][1] = 3; // side 1 (-e_0 tilted redundant)
            let killed = fbbt_dom_box_f64(
                &a_flat4,
                &b_flat,
                &err_flat,
                &[0, 1],
                &undec_rows,
                0b11u64,
                1.0,
                4,
                p,
            );
            assert_eq!(killed & 1, 0, "FBBT must NOT kill 1e-12 tilted active wall");
            assert_eq!(killed & 2, 2, "FBBT must kill strictly redundant -e_0 wall");

            // End-to-end minrep parity with 1e-12 tilted DomainBox walls
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();
            let (r0, b0) = normalize_row(&[1.0, 0.0, 0.0, 0.0, 0.0], 1.0 - 5e-13);
            a.extend_from_slice(&r0);
            b.push(b0);
            kinds.push(RowKind::Inactive(0));
            let (r1, b1) = normalize_row(&[-1.0, 0.0, 0.0, 0.0, 0.0], 0.5);
            a.extend_from_slice(&r1);
            b.push(b1);
            kinds.push(RowKind::Inactive(1));
            // Push unit box with 1e-12 tilt on dim 0
            for j in 0..p {
                let mut rp = vec![0.0; p];
                rp[j] = 1.0;
                if j == 0 {
                    rp[1] = 1e-12;
                }
                let (rn, bn) = normalize_row(&rp, 1.0);
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::DomainBox(j as u16, 1));
                let mut rm = vec![0.0; p];
                rm[j] = -1.0;
                if j == 0 {
                    rm[1] = 1e-12;
                }
                let (rn, bn) = normalize_row(&rm, 1.0);
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::DomainBox(j as u16, -1));
            }
            let q = b.len();
            let theta_c = vec![0.0; p];
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, 0.25, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, 0.25);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "1e-12 tilted dom_box minrep diverged from f64 oracle"
            );
        }

        // 4) Direct FBBT + end-to-end `cone_scan_dom_box_avx2` parity on chamfered 5D box:
        //    Verify strictly redundant `+e_0` is killed while active `-e_1` is preserved and
        //    `fbbt_dom_box_f64` respects `unit_cert_bnd` strictly.
        {
            let p = 5usize;
            let s125 = 1.25f64.sqrt();
            let c = 1.0 / s125;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();
            let mut r0 = vec![0.0; p];
            r0[0] = c;
            r0[1] = 0.5 * c;
            a.extend_from_slice(&r0);
            b.push(0.70 * c);
            kinds.push(RowKind::Inactive(0));
            let mut r1 = vec![0.0; p];
            r1[0] = c;
            r1[1] = -0.5 * c;
            a.extend_from_slice(&r1);
            b.push(0.70 * c);
            kinds.push(RowKind::Dual(1));
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            // Direct FBBT on single slanted row `theta_0 + 0.2 * theta_1 <= 0.70`:
            // max |theta_1| <= 1.0 => theta_0 <= 0.90 < 1.0 kills +e_0, keeps -e_1.
            let mut a_f = vec![0.0; 3 * p];
            let (rn_f, bn_f) = normalize_row(&[1.0, 0.2, 0.0, 0.0, 0.0], 0.70);
            a_f[..p].copy_from_slice(&rn_f);
            a_f[p] = 1.0;
            a_f[2 * p + 1] = -1.0;
            let b_f = [bn_f, 1.0, 1.0];
            let err_f = [0.0; 3];
            let mut undec_rows = [[u16::MAX; 2]; 5];
            undec_rows[0][0] = 1;
            undec_rows[1][1] = 2;
            let killed = fbbt_dom_box_f64(
                &a_f,
                &b_f,
                &err_f,
                &[0],
                &undec_rows,
                (1u64 << 0) | (1u64 << 3),
                1.0,
                3,
                p,
            );
            assert_eq!(
                killed & (1 << 0),
                1 << 0,
                "FBBT must kill strictly redundant +e_0"
            );
            assert_eq!(killed & (1 << 3), 0, "FBBT must NOT kill active -e_1");

            // End-to-end minrep exercises `fbbt_dom_box_f64` + `cone_scan_dom_box_avx2` parity vs f64 oracle.
            let q = b.len();
            let theta_c = vec![0.0; p];
            let res_fast = compute_minrep(&a, &b, &kinds, q, p, &theta_c, 0.25, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, 0.25);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "5D cone_scan_dom_box parity diverged from f64 oracle"
            );
            assert!(
                !facet_orig_set(&res_fast).contains(&2),
                "+e_0 (orig_row 2) must be killed by 0.5*(r0+r1) => theta_0 <= 0.70"
            );
            assert!(
                facet_orig_set(&res_fast).contains(&5),
                "-e_1 (orig_row 5) must remain kept"
            );
        }
    }

    #[test]
    fn test_tilted_domain_box_p3_keeps_r0_avx2_and_scalar() {
        // Adversarial tilted-box regression (p = 3):
        // Tilted DomainBox row r2 allows theta_1 > 1.0 while passing |a[dim]-sgn|<=1e-12 & |a[j]|<=1e-12.
        // Combined with r6: (theta_0 - theta_1)/sqrt(2) <= -1e-12/sqrt(2), r0 (theta_0 <= 1.0) is a
        // TRUE non-redundant facet and MUST be kept on BOTH AVX2 (f32/minrep) and Scalar (f64)!
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        for &(r2_diag, r2_off, r6_rhs) in &[
            // Variant A: r2 = [0, 1 - 1e-12, -1e-12] <= 1.0 => theta_1 <= (1+1e-12)/(1-1e-12) ~ 1+2e-12,
            // r6: (theta_0 - theta_1)/sqrt(2) <= -1e-12/sqrt(2) => theta_0 <= 1+1e-12 > 1.0!
            (1.0 - 1e-12, -1e-12, -1e-12 * inv_s2),
            // Variant B: unit-norm in f64 (1 + 1e-24 == 1.0): r2 = [0, 1.0, -1e-12] <= 1.0 => theta_1 <= 1+1e-12,
            // r6: (theta_0 - theta_1)/sqrt(2) <= -0.5e-12/sqrt(2) => theta_0 <= 1+0.5e-12 > 1.0!
            (1.0, -1e-12, -0.5e-12 * inv_s2),
        ] {
            let p = 3usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();
            // r0: +theta_0 <= 1.0
            a.extend_from_slice(&[1.0, 0.0, 0.0]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(0, 1));
            // r1: -theta_0 <= 1.0
            a.extend_from_slice(&[-1.0, 0.0, 0.0]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(0, -1));
            // r2: tilted +theta_1 <= 1.0
            a.extend_from_slice(&[0.0, r2_diag, r2_off]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(1, 1));
            // r3: -theta_1 <= 1.0
            a.extend_from_slice(&[0.0, -1.0, 0.0]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(1, -1));
            // r4: +theta_2 <= 1.0
            a.extend_from_slice(&[0.0, 0.0, 1.0]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(2, 1));
            // r5: -theta_2 <= 1.0
            a.extend_from_slice(&[0.0, 0.0, -1.0]);
            b.push(1.0);
            kinds.push(RowKind::DomainBox(2, -1));
            // r6: (theta_0 - theta_1)/sqrt(2) <= r6_rhs
            a.extend_from_slice(&[inv_s2, -inv_s2, 0.0]);
            b.push(r6_rhs);
            kinds.push(RowKind::Inactive(0));

            let q = b.len();
            let theta_c = [-0.25, 0.25, 0.0];
            let r_c = 0.25;

            let res_avx2 = compute_minrep(&a, &b, &kinds, q, p, &theta_c, r_c, false);
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            let set_avx2 = facet_orig_set(&res_avx2);
            let set_f64 = facet_orig_set(&res_f64);
            assert!(
                set_avx2.contains(&0),
                "AVX2/fast path falsely dropped active r0 (theta_0 <= 1.0) on tilted box ({r2_diag:e}, {r2_off:e}): kept={set_avx2:?}"
            );
            assert!(
                set_f64.contains(&0),
                "Scalar f64 path falsely dropped active r0 (theta_0 <= 1.0) on tilted box ({r2_diag:e}, {r2_off:e}): kept={set_f64:?}"
            );
            assert_eq!(
                set_avx2, set_f64,
                "AVX2 and scalar f64 kept sets must match"
            );
        }
    }

    #[test]
    fn dom_box_tail_zero_pivot_and_hint_chaining() {
        for &p in &[3usize, 4, 6, 8, 12, 16] {
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut kinds = Vec::new();

            // Build a skewed polytope with a mix of tight polyhedral facets, redundant outer cuts,
            // redundant unit-box walls (implied by 1-2 poly cuts), and true unit-box facets.
            for k in 0..p {
                let mut v = vec![0.0; p];
                v[k] = 1.0;
                v[(k + 1) % p] = 0.22;
                // First half of dims strongly tightened so +e_k is strictly redundant,
                // second half gently chamfered so +e_k remains an active facet!
                let rhs = if k < p / 2 { 0.85 } else { 1.12 };
                let (rn, bn) = normalize_row(&v, rhs);
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Inactive(k as u32));

                let mut v2 = vec![0.0; p];
                v2[k] = 1.0;
                v2[(k + 1) % p] = -0.22;
                let (rn2, bn2) = normalize_row(&v2, rhs);
                a.extend_from_slice(&rn2);
                b.push(bn2);
                kinds.push(RowKind::Dual((p + k) as u32));
            }
            // Add 16 redundant outer cuts in arbitrary order (stresses ws.order slack sorting)
            for k in 0..16usize {
                let mut v = vec![0.0; p];
                v[k % p] = if (k & 1) == 0 { 1.0 } else { -1.0 };
                v[(k + 1) % p] = if (k & 2) == 0 { 0.45 } else { -0.45 };
                v[(k + 2) % p] = 0.15;
                let (rn, bn) = normalize_row(&v, 1.75 + 0.03 * (k as f64));
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Inactive((100 + k) as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.2;
            let mut ws = MinrepWorkspace::new();
            compute_minrep_recenter_batch_unit_ws(
                &mut ws, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None, None,
                None,
            );
            let res_fast = ws.batch.to_minrep_result();
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "p={p} dom_box_tail diverged from f64 oracle"
            );
            // FBBT + cone_scan_dom_box + reduced_dual + zero-pivot bypass must drastically cut LPs vs q.
            if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
                assert!(
                    res_fast.lp_calls < q,
                    "p={p}: expected lp_calls ({}) < q ({q})",
                    res_fast.lp_calls
                );
            }
        }
    }

    #[test]
    fn test_tangency_and_normal_ray_seeding_parity_across_dims() {
        use empqp_core::cheb_lp::PackedChebBasis;
        for &p in &[3usize, 5, 8, 12] {
            let mut a: Vec<f64> = Vec::new();
            let mut b: Vec<f64> = Vec::new();
            let mut kinds: Vec<RowKind> = Vec::new();
            // Tangent ball walls at exact radius r = 0.25 along oblique normals (active at Chebyshev ball!)
            let mut wb = PackedChebBasis::empty();
            let mut wb_len = 0usize;
            for k in 0..(p + 1) {
                let mut v = vec![0.0f64; p];
                if k < p {
                    v[k] = 1.0;
                    v[(k + 1) % p] = 0.25;
                } else {
                    for j in 0..p {
                        v[j] = -1.0;
                    }
                }
                let (rn, bn) = normalize_row(&v, 0.25);
                a.extend_from_slice(&rn);
                b.push(bn);
                let kind = RowKind::Inactive(k as u32);
                kinds.push(kind);
                if wb_len < p + 1 {
                    wb.rows[wb_len] = PackedChebBasis::encode_inactive(k).unwrap();
                    wb_len += 1;
                }
            }
            wb.len = wb_len as u8;
            // Tight near-tangent oblique facets (caught by bounded normal-ray seeding)
            for k in 0..(2 * p + 6) {
                let mut v = vec![0.0f64; p];
                v[k % p] = if (k & 1) == 0 { 0.85 } else { -0.85 };
                v[(k + 1) % p] = if (k & 2) == 0 { 0.45 } else { -0.45 };
                v[(k + 2) % p] = if (k & 4) == 0 { 0.25 } else { -0.25 };
                let (rn, bn) = normalize_row(&v, 0.27 + 0.015 * ((k % 7) as f64));
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Dual((100 + k) as u32));
            }
            // Redundant outer oblique cuts
            for k in 0..16usize {
                let mut v = vec![0.0f64; p];
                v[k % p] = if (k & 1) == 0 { 1.0 } else { -1.0 };
                v[(k + 2) % p] = 0.35;
                let (rn, bn) = normalize_row(&v, 1.4 + 0.05 * (k as f64));
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Inactive((200 + k) as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.24;
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);

            // Case A: with explicit `cheb_warm_basis` populated
            let mut ws_wb = MinrepWorkspace::new();
            ws_wb.cheb_warm_basis = wb;
            compute_minrep_recenter_batch_unit_ws(
                &mut ws_wb, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None,
                None, None,
            );
            assert!(
                ws_wb.cheb_warm_basis.is_empty(),
                "cheb_warm_basis must be cleared on exit"
            );
            let res_wb = ws_wb.batch.to_minrep_result();
            assert_eq!(
                facet_orig_set(&res_wb),
                facet_orig_set(&res_f64),
                "p={p}: warm-basis tangency + normal-ray seeding diverged from f64 oracle"
            );

            // Case B: with empty `cheb_warm_basis` (exercises min-slack fallback + normal-ray seeding)
            let mut ws_fb = MinrepWorkspace::new();
            compute_minrep_recenter_batch_unit_ws(
                &mut ws_fb, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None,
                None, None,
            );
            let res_fb = ws_fb.batch.to_minrep_result();
            assert_eq!(
                facet_orig_set(&res_fb),
                facet_orig_set(&res_f64),
                "p={p}: fallback tangency + normal-ray seeding diverged from f64 oracle"
            );
            if empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
                assert!(
                    res_wb.lp_calls < q && res_fb.lp_calls < q,
                    "p={p}: expected seeding to beat cold LP count (wb={}, fb={}, q={q})",
                    res_wb.lp_calls,
                    res_fb.lp_calls
                );
            }
        }
    }

    #[test]
    fn test_clamped_cone_and_dom_box_tilted_parity() {
        for &p in &[3usize, 5, 8, 12] {
            let mut a: Vec<f64> = Vec::new();
            let mut b: Vec<f64> = Vec::new();
            let mut kinds: Vec<RowKind> = Vec::new();

            // Tight symmetric corridor on first half of coordinates + coupled oblique walls
            for j in 0..p {
                let mut v = vec![0.0f64; p];
                v[j] = 1.0;
                v[(j + 1) % p] = 0.15;
                let (rn, bn) = normalize_row(&v, 0.35 + 0.04 * ((j % 3) as f64));
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Inactive((2 * j) as u32));

                let mut vn = vec![0.0f64; p];
                vn[j] = -1.0;
                vn[(j + 1) % p] = -0.15;
                let (rn2, bn2) = normalize_row(&vn, 0.35 + 0.04 * (((j + 1) % 3) as f64));
                a.extend_from_slice(&rn2);
                b.push(bn2);
                kinds.push(RowKind::Inactive((2 * j + 1) as u32));
            }
            // Extra near-tight redundant oblique rows exercising clamped-negative cone certification
            for k in 0..(2 * p + 4) {
                let mut v = vec![0.0f64; p];
                v[k % p] = if (k & 1) == 0 { 1.0 } else { -1.0 };
                v[(k + 2) % p] = if (k & 2) == 0 { 0.4 } else { -0.4 };
                let (rn, bn) = normalize_row(&v, 0.72 + 0.03 * ((k % 5) as f64));
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Dual((100 + k) as u32));
            }
            // Slightly tilted (1e-12) DomainBox walls: must suffer 0 false deletions!
            for j in 0..p {
                for &sgn in &[1i8, -1i8] {
                    let mut v = vec![0.0f64; p];
                    v[j] = sgn as f64;
                    v[(j + 1) % p] = 1e-12 * (sgn as f64);
                    let (rn, bn) = normalize_row(&v, 1.0);
                    a.extend_from_slice(&rn);
                    b.push(bn);
                    kinds.push(RowKind::DomainBox(j as u16, sgn));
                }
            }

            let q = b.len();
            let theta_c = vec![0.0; p];
            let r_c = 0.25;
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, r_c);
            let mut ws = MinrepWorkspace::new();
            compute_minrep_recenter_batch_unit_ws(
                &mut ws, &a, &b, &kinds, q, p, &theta_c, r_c, false, false, true, None, None, None,
                None,
            );
            let res_fast = ws.batch.to_minrep_result();
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "p={p}: clamped-cone + tilted DomainBox diverged from f64 oracle"
            );
        }
    }

    #[test]
    fn test_resolve_rows_ws_compact_small_tail_and_warm_basis_kick() {
        use crate::minrep::RowState;
        use crate::minrep_f64::ClarksonVertexF64;
        for &p in &[3usize, 5, 8, 12] {
            let mut a: Vec<f64> = Vec::new();
            let mut b: Vec<f64> = Vec::new();
            let mut kinds: Vec<RowKind> = Vec::new();
            // Core bounded cube [-0.5, 0.5]^p (2p kept facets)
            for j in 0..p {
                for &sgn in &[1.0f64, -1.0f64] {
                    let mut v = vec![0.0f64; p];
                    v[j] = sgn;
                    a.extend_from_slice(&v);
                    b.push(0.5);
                    kinds.push(RowKind::Inactive((a.len() / p) as u32));
                }
            }
            // 8 candidate rows: mix of tight kept cuts and redundant outer cuts
            let n_tail = 8usize;
            for k in 0..n_tail {
                let mut v = vec![0.0f64; p];
                v[k % p] = if (k & 1) == 0 { 1.0 } else { -1.0 };
                v[(k + 1) % p] = if (k & 2) == 0 { 0.8 } else { -0.8 };
                let rhs = if (k & 1) == 0 { 0.55 } else { 1.25 };
                let (rn, bn) = normalize_row(&v, rhs);
                a.extend_from_slice(&rn);
                b.push(bn);
                kinds.push(RowKind::Dual((200 + k) as u32));
            }
            let m = b.len();
            let theta_c = vec![0.05; p];
            let r_c = 0.2;
            let oracle = compute_minrep_f64(&a, &b, &kinds, m, p, &theta_c, r_c);

            for &n_unk in &[1usize, 3, 5, 8] {
                let mut ws = MinrepWorkspace::new();
                ws.a_flat = a.clone();
                ws.b_flat = b.clone();
                ws.row_err_flat = vec![0.0; m];
                ws.orig_rows = (0..m).collect();
                ws.kinds = kinds.clone();
                ws.touches_dom = vec![false; m];
                ws.copy_head = vec![u32::MAX; m];
                ws.copy_tail = vec![u32::MAX; m];
                ws.cur_theta = theta_c.clone();
                ws.slacks_64 = (0..m)
                    .map(|r| {
                        let mut d = 0.0;
                        for j in 0..p {
                            d += a[r * p + j] * theta_c[j];
                        }
                        b[r] - d
                    })
                    .collect();
                ws.state = vec![RowState::Kept; m];
                ws.skip_mask = vec![0u8; m];
                ws.has_witness = vec![0u8; m];
                ws.witness_flat = vec![0.0; m * p];
                ws.order = (0..m).collect();
                let unk_start = m - n_unk;
                for r in unk_start..m {
                    ws.state[r] = RowState::Unknown;
                }
                ws.kept = (0..unk_start).collect();
                // Place the first unknown row directly inside `warm_basis` to exercise `kick_cand_from_basis_f64`!
                let mut wb: Vec<usize> = (0..p).map(|j| 2 * j).collect();
                wb[0] = unk_start;
                let min_s = ws.slacks_64.iter().copied().fold(f64::INFINITY, f64::min);
                let mut lp_calls = 0usize;
                ClarksonVertexF64::resolve_rows_ws(
                    &mut ws,
                    m,
                    p,
                    min_s,
                    2.0,
                    r_c,
                    Some(&wb),
                    false,
                    false,
                    None,
                    &mut lp_calls,
                );
                assert!(
                    ws.state.iter().all(|&s| s != RowState::Unknown),
                    "p={p} n_unk={n_unk}: unresolved row left in resolve_rows_ws"
                );
                let got: std::collections::BTreeSet<usize> =
                    (0..m).filter(|&r| ws.state[r] == RowState::Kept).collect();
                let exp = facet_orig_set(&oracle);
                // Oracle only marks kept among the exact same row set; any pre-marked kept rows in 0..unk_start
                // are either true facets (0..2p) or redundant tail rows we left as Kept when n_unk < 8.
                for r in unk_start..m {
                    assert_eq!(
                        got.contains(&r),
                        exp.contains(&r),
                        "p={p} n_unk={n_unk} row={r}: compact small-tail resolve_rows_ws disagreed with f64 oracle"
                    );
                }
            }
        }
    }

    #[test]
    fn test_small_radius_min_s_1e6_and_warm_basis_selection_parity() {
        for &p in &[3usize, 5, 8, 12] {
            let mut a: Vec<f64> = Vec::new();
            let mut b: Vec<f64> = Vec::new();
            let mut kinds: Vec<RowKind> = Vec::new();
            let theta_c: Vec<f64> = (0..p).map(|j| 0.12 - 0.015 * (j as f64)).collect();
            let rad = 1.0e-6;

            // Tight small-radius polytope around `theta_c` (min_s_64 == 1e-6 -> scale_x == 1e6)
            for j in 0..p {
                for &sgn in &[1.0f64, -1.0f64] {
                    let mut v = vec![0.0f64; p];
                    v[j] = sgn;
                    v[(j + 1) % p] = 0.2 * sgn;
                    let (rn, _) = normalize_row(&v, 1.0);
                    let dot_c: f64 = rn.iter().zip(&theta_c).map(|(x, y)| x * y).sum();
                    a.extend_from_slice(&rn);
                    b.push(dot_c + rad * (1.0 + 0.15 * ((j % 3) as f64)));
                    kinds.push(RowKind::Inactive((a.len() / p) as u32));
                }
            }
            // Extra redundant cuts slightly outside the small-radius polytope
            for k in 0..(p + 6) {
                let mut v = vec![0.0f64; p];
                v[k % p] = if (k & 1) == 0 { 1.0 } else { -1.0 };
                v[(k + 2) % p] = 0.5;
                let (rn, _) = normalize_row(&v, 1.0);
                let dot_c: f64 = rn.iter().zip(&theta_c).map(|(x, y)| x * y).sum();
                a.extend_from_slice(&rn);
                b.push(dot_c + 4.5 * rad);
                kinds.push(RowKind::Dual((300 + k) as u32));
            }
            push_unit_box(&mut a, &mut b, &mut kinds, p);

            let q = b.len();
            let res_f64 = compute_minrep_f64(&a, &b, &kinds, q, p, &theta_c, 0.9 * rad);
            let mut ws = MinrepWorkspace::new();
            compute_minrep_recenter_batch_unit_ws(
                &mut ws,
                &a,
                &b,
                &kinds,
                q,
                p,
                &theta_c,
                0.9 * rad,
                false,
                false,
                true,
                None,
                None,
                None,
                None,
            );
            let res_fast = ws.batch.to_minrep_result();
            assert_eq!(
                facet_orig_set(&res_fast),
                facet_orig_set(&res_f64),
                "p={p}: min_s_64=1e-6 small-radius polytope diverged from f64 oracle"
            );
        }
    }
}
