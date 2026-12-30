//! Active-set KKT system builder, Tier-1 Gram Cholesky primitives, and Tier-1 / Tier-2 solver routing.
//!
//! # Architectural Boundary
//! Constructs parametric critical-region halfspace systems ([`KktSystem`]) and affine primal/dual laws
//! in whitened coordinates (`Tier-1` Gram Cholesky and whitened two-pass Modified Gram-Schmidt QR)
//! when `H` is strictly convex and reasonably conditioned, escalating to unwhitened Householder QR +
//! 106-bit EFT-IR (`Tier-2`) whenever conditioning or boundary-margin envelopes require higher precision.
//!
//! # Primary Types & Entry Points
//! - [`KktSystem`], [`CachedTier1Dual`], [`RowKind`], & [`KktEvalResult`]: Evaluated active-set representation,
//!   compact chord/lazy-cut dual laws, and halfspace tags.
//! - [`KktWorkspace`] & [`PopCacheSlot`]: Thread-local / worker-local workspace holding pre-normalized rows,
//!   a 64-slot `fast_q` pop cache, recycled `KktSystem` / `CachedTier1Dual` pools, `licq_circuit` bitmasks,
//!   [`FarkasClauseCache`] complementarity clauses, `MgsQrScratch`, `Tier2Scratch`, and `RescueWorkspace`.
//! - [`evaluate_active_set`], [`rebuild_kkt_for_expand`], & [`solve_cheb_lp_unified_opts`]: KKT evaluation and rebuild routines.

use std::sync::Arc;

use empqp_core::cheb_lp::{
    PackedChebBasis, PackedChebRow, PACKED_CHEB_BASIS_MAX_D, PACKED_CHEB_BASIS_MAX_IDX,
    WARM_BASIS_INVALID,
};
use empqp_core::cpu::{fmadd, AlignedVec};
use empqp_core::eft::eft_dot_value;
use empqp_core::linalg::{
    cholesky_lower, neumaier_dot, solve_upper_from_lower_t_in_place, KktResiduals,
};
use empqp_core::lp::{CenterVec, ChebLpResult, ChebStatus};
use empqp_core::lp_f32::{
    solve_chebyshev_ball_lp_fast, solve_chebyshev_ball_lp_fast_opts,
    solve_chebyshev_ball_lp_fast_opts_warm, solve_chebyshev_ball_lp_fast_trailing_box_warm,
    ChebLpScratch,
};
use empqp_core::problem::NormalizedProblem;
use empqp_core::simd::{
    build_kkt_rows_f64_batch_opts, BoxFilterParams, ComponentwiseRowErr, KktBatchOutcome,
    KktRowOutOpts,
};
use empqp_core::types::ActiveSetKey;

use crate::farkas_clause::{ConstFail, FarkasClauseCache, SharedClauseHub};

use crate::graph::{
    WarmHandle, WarmPageWriter, WarmPayload, WARM_PAGE_CAP_COLD, WARM_PAGE_CAP_NORMAL,
};
use crate::kkt_mgs_qr::{
    compute_mgs_comp_bounds_with_whiten, find_matching_licq_circuit, is_licq_circuit_superset,
    seed_collinear_licq_circuits, try_factor_and_solve_tier1_mgs_qr_ws_with_whiten, CompactCircuit,
    CompactCircuitIndex, LicqCircuitEntry, MgsQrOutcome, MgsQrScratch, SharedLicqCircuits,
};
use crate::kkt_polish::{check_orig_kkt_detail_ws, tighten_cheb_r_upper_slices};
use crate::kkt_rank1::{
    refresh_parent_cache_from_key, refresh_parent_cache_l_a_only,
    try_rank1_from_parent_ws_with_cond, FactorReusePolicy, ParentFactorCache, Rank1WsOutcome,
};
use crate::kkt_tier2::evaluate_tier2_unwhitened_prof;
use crate::kkt_tier2_solve::Tier2Scratch;
use crate::kkt_witness::FacetHint;
use crate::minrep::EntryFacetHint;
use crate::prof::{PhaseBucket, PhaseProfiler, PruneCounter};
use crate::ray_rescue::RescueWorkspace;
use crate::visited::hash_active_set_key;

pub(crate) use crate::kkt_polish::verify_orig_kkt_from_reduced;
pub use crate::kkt_polish::{
    min_nominal_slack_on_sys, polish_region_for_export, polish_region_for_export_with_slack,
    polish_region_law_ball, PolishExportOutcome,
};
pub(crate) use crate::kkt_precomp::*;

const ZERO_SLIVER_TOL: f64 = 1e-9;
pub(crate) const POP_CACHE_SLOTS: usize = 64;
const COVER_CACHE_SETS: usize = 256;
const COVER_CACHE_MAX_BYTES: usize = 8 * 1024 * 1024;
const COVER_CACHE_MAX_ENTRY: usize = 256 * 1024;
const MAX_RECYCLED_SYS: usize = 64;
const MAX_RECYCLED_DUAL: usize = 512;
const MAX_RECYCLED_HINTS: usize = 512;

#[inline]
fn pop_cache_tag(key: &ActiveSetKey) -> u64 {
    hash_active_set_key(key) | 1
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowKind {
    Dual(u32),
    Inactive(u32),
    DomainPoly(u32),
    DomainBox(u16, i8),
}

const _: () = assert!(std::mem::size_of::<RowKind>() == 8);

impl RowKind {
    #[inline]
    pub const fn is_domain_boundary(self) -> bool {
        matches!(self, Self::DomainPoly(_) | Self::DomainBox(_, _))
    }
}

/// Borrowed active Gram triangular factor `G_A` (`Cholesky` `L_A L_A^T` or `MgsQr` `R_A^T R_A`).
#[derive(Copy, Clone, Debug)]
pub(crate) enum Tier1TriFactor<'a> {
    /// Lower-triangular Cholesky factor `L_A` (`G_A = L_A L_A^T`, row-major `k x k`).
    Cholesky(&'a [f64]),
    /// Upper-triangular MGS-QR factor `R_A` (`G_A = R_A^T R_A`, row-major `k x k`).
    MgsQr(&'a [f64]),
}

/// Owned cached active Gram triangular factor preserving exact Cholesky vs MGS-QR lineage
/// and optional inline Chebyshev dual-basis warm-start payload (`0` bytes added to `StackEntry`).
#[derive(Clone, Debug, Default)]
pub(crate) enum CachedTier1Factor {
    #[default]
    None,
    Cholesky {
        l_a: Vec<f64>,
        min_d: f64,
        max_d: f64,
        inv_r_fro2: f64,
        gen: u8,
    },
    MgsQr {
        /// Empty when `!FactorReusePolicy::can_cache_fresh(...)`, while still marking MGS lineage.
        r_a: Vec<f64>,
        r_min: f64,
        r_max: f64,
        inv_r_fro2: f64,
    },
    WarmBasisOnly(PackedChebBasis),
    CholeskyWithWarm {
        l_a: Vec<f64>,
        min_d: f64,
        max_d: f64,
        inv_r_fro2: f64,
        gen: u8,
        warm_basis: PackedChebBasis,
    },
    MgsQrWithWarm {
        r_a: Vec<f64>,
        r_min: f64,
        r_max: f64,
        inv_r_fro2: f64,
        warm_basis: PackedChebBasis,
    },
}

impl CachedTier1Factor {
    #[inline]
    pub(crate) fn is_mgs_qr(&self) -> bool {
        matches!(self, Self::MgsQr { .. } | Self::MgsQrWithWarm { .. })
    }

    #[inline]
    pub(crate) fn has_factor(&self, k: usize) -> bool {
        if k == 0 {
            return false;
        }
        let want = k * k;
        match self {
            Self::Cholesky { l_a, .. } | Self::CholeskyWithWarm { l_a, .. } => l_a.len() == want,
            Self::MgsQr { r_a, .. } | Self::MgsQrWithWarm { r_a, .. } => r_a.len() == want,
            Self::None | Self::WarmBasisOnly(_) => false,
        }
    }

    #[inline]
    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::None | Self::WarmBasisOnly(_) => 0,
            Self::Cholesky { l_a, .. } | Self::CholeskyWithWarm { l_a, .. } => l_a.capacity() * 8,
            Self::MgsQr { r_a, .. } | Self::MgsQrWithWarm { r_a, .. } => r_a.capacity() * 8,
        }
    }

    #[inline]
    pub(crate) fn warm_basis(&self) -> PackedChebBasis {
        match self {
            Self::WarmBasisOnly(b)
            | Self::CholeskyWithWarm { warm_basis: b, .. }
            | Self::MgsQrWithWarm { warm_basis: b, .. } => *b,
            Self::None | Self::Cholesky { .. } | Self::MgsQr { .. } => PackedChebBasis::empty(),
        }
    }

    #[inline]
    pub(crate) fn set_warm_basis(&mut self, basis: PackedChebBasis) {
        let cur = std::mem::take(self);
        *self = if basis.is_empty() {
            match cur {
                Self::None | Self::WarmBasisOnly(_) => Self::None,
                Self::Cholesky {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                }
                | Self::CholeskyWithWarm {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                    ..
                } => Self::Cholesky {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                },
                Self::MgsQr {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                }
                | Self::MgsQrWithWarm {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                    ..
                } => Self::MgsQr {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                },
            }
        } else {
            match cur {
                Self::None | Self::WarmBasisOnly(_) => Self::WarmBasisOnly(basis),
                Self::Cholesky {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                }
                | Self::CholeskyWithWarm {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                    ..
                } => Self::CholeskyWithWarm {
                    l_a,
                    min_d,
                    max_d,
                    inv_r_fro2,
                    gen,
                    warm_basis: basis,
                },
                Self::MgsQr {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                }
                | Self::MgsQrWithWarm {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                    ..
                } => Self::MgsQrWithWarm {
                    r_a,
                    r_min,
                    r_max,
                    inv_r_fro2,
                    warm_basis: basis,
                },
            }
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refresh_parent_cache(
        &self,
        key: &ActiveSetKey,
        active_ineq: &[usize],
        f_lt: &[f64],
        g_lt: &[f64],
        p_eff: usize,
        eff_cond_lh: f64,
        cond_l_h: f64,
        parent_cache: &mut ParentFactorCache,
    ) -> bool {
        let k = active_ineq.len();
        if k == 0 {
            return false;
        }
        let (tri, min_d, max_d, inv_r_fro2, gen) = match self {
            Self::Cholesky {
                l_a,
                min_d,
                max_d,
                inv_r_fro2,
                gen,
            }
            | Self::CholeskyWithWarm {
                l_a,
                min_d,
                max_d,
                inv_r_fro2,
                gen,
                ..
            } if l_a.len() == k * k => (
                Tier1TriFactor::Cholesky(l_a),
                *min_d,
                *max_d,
                *inv_r_fro2,
                *gen,
            ),
            Self::MgsQr {
                r_a,
                r_min,
                r_max,
                inv_r_fro2,
            }
            | Self::MgsQrWithWarm {
                r_a,
                r_min,
                r_max,
                inv_r_fro2,
                ..
            } if r_a.len() == k * k => (Tier1TriFactor::MgsQr(r_a), *r_min, *r_max, *inv_r_fro2, 0),
            _ => return false,
        };
        parent_cache.refresh_with_gen(
            key,
            active_ineq,
            tri,
            f_lt,
            g_lt,
            min_d,
            max_d,
            inv_r_fro2,
            p_eff,
            eff_cond_lh,
            cond_l_h,
            gen,
        );
        parent_cache.valid
    }
}

#[derive(Clone, Debug)]
pub struct KktSystem {
    pub key: ActiveSetKey,
    pub active_ineq: Vec<usize>,
    pub q_rows: usize,
    pub p_eff: usize,
    pub a_rows: Vec<f64>,
    pub b_rhs: Vec<f64>,
    pub row_err_norm: Vec<f64>,
    pub(crate) row_raw_grad_norm: Vec<f64>,
    pub row_kinds: Vec<RowKind>,
    pub f_z_red: Vec<f64>,
    pub g_z_red: Vec<f64>,
    pub f_lam: Vec<f64>,
    pub g_lam: Vec<f64>,
    pub used_qr_protection: bool,
    pub used_eft_ir: bool,
    pub used_nullspace: bool,
    pub is_degen_dual: bool,
    pub is_degen_primal: bool,
    pub(crate) tier1_gram_amp: f64,
    pub(crate) tier1_inv_r_fro: f64,
    pub(crate) tier2_a_sigma_min_lb: f64,
    pub(crate) f_u_fro: f64,
    pub(crate) halfspace_gen: u32,
    pub(crate) psd_max_inact_u_norm: f64,
    pub(crate) psd_max_inact_raw_err: f64,
    pub(crate) psd_inact_dropped_near_const: bool,
    pub(crate) ambiguous_radius_kept: bool,
    pub(crate) tier1_factor: CachedTier1Factor,
}

impl KktSystem {
    #[inline]
    pub(crate) fn empty(key: ActiveSetKey, p_eff: usize) -> Self {
        Self {
            key,
            active_ineq: Vec::new(),
            q_rows: 0,
            p_eff,
            a_rows: Vec::new(),
            b_rhs: Vec::new(),
            row_err_norm: Vec::new(),
            row_raw_grad_norm: Vec::new(),
            row_kinds: Vec::new(),
            f_z_red: Vec::new(),
            g_z_red: Vec::new(),
            f_lam: Vec::new(),
            g_lam: Vec::new(),
            used_qr_protection: false,
            used_eft_ir: false,
            used_nullspace: false,
            is_degen_dual: false,
            is_degen_primal: false,
            tier1_gram_amp: f64::INFINITY,
            tier1_inv_r_fro: f64::INFINITY,
            tier2_a_sigma_min_lb: 0.0,
            f_u_fro: f64::INFINITY,
            halfspace_gen: 0,
            psd_max_inact_u_norm: f64::INFINITY,
            psd_max_inact_raw_err: f64::INFINITY,
            psd_inact_dropped_near_const: true,
            ambiguous_radius_kept: false,
            tier1_factor: CachedTier1Factor::None,
        }
    }

    #[inline]
    fn reset(&mut self, key: ActiveSetKey, p_eff: usize) {
        self.key = key;
        self.active_ineq.clear();
        self.q_rows = 0;
        self.p_eff = p_eff;
        self.a_rows.clear();
        self.b_rhs.clear();
        self.row_err_norm.clear();
        self.row_raw_grad_norm.clear();
        self.row_kinds.clear();
        self.f_z_red.clear();
        self.g_z_red.clear();
        self.f_lam.clear();
        self.g_lam.clear();
        self.used_qr_protection = false;
        self.used_eft_ir = false;
        self.used_nullspace = false;
        self.is_degen_dual = false;
        self.is_degen_primal = false;
        self.tier1_gram_amp = f64::INFINITY;
        self.tier1_inv_r_fro = f64::INFINITY;
        self.tier2_a_sigma_min_lb = 0.0;
        self.f_u_fro = f64::INFINITY;
        self.halfspace_gen = 0;
        self.psd_max_inact_u_norm = f64::INFINITY;
        self.psd_max_inact_raw_err = f64::INFINITY;
        self.psd_inact_dropped_near_const = true;
        self.ambiguous_radius_kept = false;
        self.tier1_factor = CachedTier1Factor::None;
    }

    #[inline]
    pub(crate) fn replace_preserving_gen(&mut self, mut next: KktSystem) -> KktSystem {
        next.halfspace_gen = self.halfspace_gen.wrapping_add(1);
        next.ambiguous_radius_kept |= self.ambiguous_radius_kept;
        std::mem::replace(self, next)
    }

    #[inline]
    pub(crate) fn is_mgs_qr(&self) -> bool {
        self.tier1_factor.is_mgs_qr()
    }

    #[inline]
    pub(crate) fn warm_basis(&self) -> PackedChebBasis {
        self.tier1_factor.warm_basis()
    }

    #[inline]
    pub(crate) fn set_warm_basis(&mut self, basis: PackedChebBasis) {
        self.tier1_factor.set_warm_basis(basis);
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        (self.a_rows.capacity()
            + self.b_rhs.capacity()
            + self.row_err_norm.capacity()
            + self.row_raw_grad_norm.capacity()
            + self.f_z_red.capacity()
            + self.g_z_red.capacity()
            + self.f_lam.capacity()
            + self.g_lam.capacity())
            * 8
            + self.tier1_factor.heap_bytes()
            + self.active_ineq.capacity() * std::mem::size_of::<usize>()
            + self.row_kinds.capacity() * std::mem::size_of::<RowKind>()
    }
}

#[derive(Clone, Debug)]
pub enum KktEvalResult {
    Evaluated {
        sys: KktSystem,
        cheb: ChebLpResult,
        max_kkt_residual: f64,
    },
    StructuralLicq,
    NumericalError(String),
}

#[derive(Clone, Debug)]
pub(crate) struct PopCacheSlot {
    pub key: ActiveSetKey,
    pub sys: KktSystem,
    pub cheb: ChebLpResult,
    pub max_kkt_residual: f64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum DualFactorKind {
    #[default]
    None,
    Cholesky,
    MgsQr,
}

/// Flat single-buffer Tier-1 cached dual/primal law slab attached to queued frontier entries.
///
/// Layout of contiguous `data: Vec<f64>`:
/// `[f_lt (k*p) | g_lt (k) | f_u (n*p) | g_u (n) | factor_mat (0 or k*k) |
///   (if comp_valid: err_lam (k) | err_u_tot (n) | u_box_mag (n))]`
///
/// Preserves exact factor-order active indices (rank-1 appends new constraints at the end, NOT
/// sorted order): stored inline in `active_inline[..k]` for `k <= 32` (0 allocs), spilling to
/// `active_heap` only when `k > 32`.
#[derive(Clone, Debug)]
pub(crate) struct CachedTier1Dual {
    pub data: Vec<f64>,
    pub active_heap: Vec<u32>,
    pub active_inline: [u32; 32],
    pub warm_basis: PackedChebBasis,
    pub factor_min_d: f64,
    pub factor_max_d: f64,
    pub comp_c_w: f64,
    pub comp_c_self: f64,
    pub comp_dense_u_err: f64,
    pub inv_r_fro2: f64,
    pub amp: f64,
    pub amp_dual: f64,
    pub active_w_input_scale: f64,
    pub u_eff_mag: f64,
    pub f_u_fro: f64,
    pub k: u16,
    pub n_red: u16,
    pub p_eff: u16,
    pub factor_kind: DualFactorKind,
    pub factor_has_mat: bool,
    pub factor_gen: u8,
    pub comp_valid: bool,
    pub has_u_law: bool,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CachedTier1Dual>();
};

impl Default for CachedTier1Dual {
    #[inline]
    fn default() -> Self {
        Self {
            data: Vec::new(),
            active_heap: Vec::new(),
            active_inline: [0; 32],
            warm_basis: PackedChebBasis::empty(),
            factor_min_d: 0.0,
            factor_max_d: 0.0,
            comp_c_w: 0.0,
            comp_c_self: 0.0,
            comp_dense_u_err: 0.0,
            inv_r_fro2: 0.0,
            amp: f64::INFINITY,
            amp_dual: f64::INFINITY,
            active_w_input_scale: 0.0,
            u_eff_mag: 0.0,
            f_u_fro: 0.0,
            k: 0,
            n_red: 0,
            p_eff: 0,
            factor_kind: DualFactorKind::None,
            factor_has_mat: false,
            factor_gen: 0,
            comp_valid: false,
            has_u_law: false,
        }
    }
}

impl CachedTier1Dual {
    #[inline(always)]
    fn k_usize(&self) -> usize {
        self.k as usize
    }

    #[inline(always)]
    fn n_usize(&self) -> usize {
        self.n_red as usize
    }

    #[inline(always)]
    fn p_usize(&self) -> usize {
        self.p_eff as usize
    }

    #[inline(always)]
    fn off_g_lt(&self) -> usize {
        self.k_usize() * self.p_usize()
    }

    #[inline(always)]
    fn off_f_u(&self) -> usize {
        self.off_g_lt() + self.k_usize()
    }

    #[inline(always)]
    fn off_g_u(&self) -> usize {
        if self.has_u_law {
            self.off_f_u() + self.n_usize() * self.p_usize()
        } else {
            self.off_f_u()
        }
    }

    #[inline(always)]
    fn off_factor_mat(&self) -> usize {
        if self.has_u_law {
            self.off_g_u() + self.n_usize()
        } else {
            self.off_f_u()
        }
    }

    #[inline(always)]
    fn len_factor_mat(&self) -> usize {
        if self.factor_has_mat {
            self.k_usize() * self.k_usize()
        } else {
            0
        }
    }

    #[inline(always)]
    fn off_err_lam(&self) -> usize {
        self.off_factor_mat() + self.len_factor_mat()
    }

    #[inline(always)]
    fn off_err_u_tot(&self) -> usize {
        self.off_err_lam() + self.k_usize()
    }

    #[inline(always)]
    fn off_u_box_mag(&self) -> usize {
        self.off_err_u_tot() + self.n_usize()
    }

    #[inline]
    pub fn expected_data_len(&self) -> usize {
        let base = self.off_err_lam();
        if self.comp_valid {
            base + self.k_usize() + 2 * self.n_usize()
        } else {
            base
        }
    }

    #[inline]
    pub fn is_valid_for(&self, n_red: usize, p_eff: usize) -> bool {
        let k = self.k_usize();
        self.n_usize() == n_red
            && self.p_usize() == p_eff
            && self.data.len() == self.expected_data_len()
            && (k <= 32 || self.active_heap.len() == k)
    }

    #[inline]
    pub fn f_lt(&self) -> &[f64] {
        &self.data[0..self.off_g_lt()]
    }

    #[inline]
    pub fn g_lt(&self) -> &[f64] {
        &self.data[self.off_g_lt()..self.off_f_u()]
    }

    #[inline]
    pub fn f_u(&self) -> &[f64] {
        &self.data[self.off_f_u()..self.off_g_u()]
    }

    #[inline]
    pub fn g_u(&self) -> &[f64] {
        &self.data[self.off_g_u()..self.off_factor_mat()]
    }

    #[inline]
    pub fn factor_mat(&self) -> &[f64] {
        &self.data[self.off_factor_mat()..self.off_err_lam()]
    }

    #[inline]
    pub fn err_lam(&self) -> &[f64] {
        if self.comp_valid {
            &self.data[self.off_err_lam()..self.off_err_u_tot()]
        } else {
            &[]
        }
    }

    #[inline]
    pub fn err_u_tot(&self) -> &[f64] {
        if self.comp_valid {
            &self.data[self.off_err_u_tot()..self.off_u_box_mag()]
        } else {
            &[]
        }
    }

    #[inline]
    pub fn u_box_mag(&self) -> &[f64] {
        if self.comp_valid {
            &self.data[self.off_u_box_mag()..self.off_u_box_mag() + self.n_usize()]
        } else {
            &[]
        }
    }

    #[inline]
    pub fn set_active_from_usize(&mut self, active: &[usize]) {
        debug_assert!(active.len() <= u16::MAX as usize);
        let k = active.len();
        self.k = k as u16;
        self.active_heap.clear();
        if k <= 32 {
            for (dst, &src) in self.active_inline[..k].iter_mut().zip(active.iter()) {
                *dst = src as u32;
            }
        } else {
            self.active_heap.reserve(k);
            for &src in active {
                self.active_heap.push(src as u32);
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn active_at(&self, i: usize) -> usize {
        if self.k_usize() <= 32 {
            self.active_inline[i] as usize
        } else {
            self.active_heap[i] as usize
        }
    }

    #[inline]
    pub fn write_active_into(&self, out: &mut Vec<usize>) {
        let k = self.k_usize();
        out.clear();
        out.reserve(k);
        let src: &[u32] = if k <= 32 {
            &self.active_inline[..k]
        } else {
            &self.active_heap[..k]
        };
        for &a in src {
            out.push(a as usize);
        }
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.data.capacity() * 8 + self.active_heap.capacity() * 4
    }

    #[inline]
    pub fn reset(&mut self) {
        self.data.clear();
        self.active_heap.clear();
        self.warm_basis = PackedChebBasis::empty();
        self.factor_min_d = 0.0;
        self.factor_max_d = 0.0;
        self.comp_c_w = 0.0;
        self.comp_c_self = 0.0;
        self.comp_dense_u_err = 0.0;
        self.inv_r_fro2 = 0.0;
        self.amp = f64::INFINITY;
        self.amp_dual = f64::INFINITY;
        self.active_w_input_scale = 0.0;
        self.u_eff_mag = 0.0;
        self.f_u_fro = 0.0;
        self.k = 0;
        self.n_red = 0;
        self.p_eff = 0;
        self.factor_kind = DualFactorKind::None;
        self.factor_has_mat = false;
        self.factor_gen = 0;
        self.comp_valid = false;
        self.has_u_law = false;
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct Tier1GramStats {
    pub min_d: f64,
    pub max_d: f64,
    pub inv_r_fro2: f64,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ConstRowOutcome {
    Ok,
    Infeasible(Option<(usize, f64)>),
    Ambiguous,
}

/// Worker-local componentwise Higham/Skeel bound scratch buffers.
#[derive(Default)]
pub(crate) struct CompScratch {
    pub(crate) err_lam: Vec<f64>,
    pub(crate) lam_box: Vec<f64>,
    pub(crate) err_u_tot: Vec<f64>,
    pub(crate) u_box_mag: Vec<f64>,
    pub(crate) inv_l_buf: Vec<f64>,
    pub(crate) abs_ginv_buf: Vec<f64>,
    pub(crate) eg_buf: Vec<f64>,
}

impl CompScratch {
    #[inline]
    fn memory_bytes(&self) -> usize {
        (self.err_lam.capacity()
            + self.lam_box.capacity()
            + self.err_u_tot.capacity()
            + self.u_box_mag.capacity()
            + self.inv_l_buf.capacity()
            + self.abs_ginv_buf.capacity()
            + self.eg_buf.capacity())
            * 8
    }
}

/// Worker-local halfspace assembly and lazy-cut separation scratch buffers.
#[derive(Default)]
pub(crate) struct LazyRowScratch {
    pub(crate) u_hat: Vec<f64>,
    pub(crate) lam_hat: Vec<f64>,
    pub(crate) u0: Vec<f64>,
    pub(crate) ud: Vec<f64>,
    pub(crate) chord_c0: Vec<f32>,
    pub(crate) chord_cp: Vec<f32>,
    pub(crate) materialized: Vec<bool>,
    pub(crate) viol_cands: Vec<(f64, usize)>,
    pub(crate) a_rows: Vec<f64>,
    pub(crate) b_rhs: Vec<f64>,
    pub(crate) row_err: Vec<f64>,
    pub(crate) raw_grad_norm: Vec<f64>,
    pub(crate) row_kinds: Vec<RowKind>,
    pub(crate) last_lazy_key: Option<ActiveSetKey>,
    pub(crate) last_lazy_complete: bool,
}

impl LazyRowScratch {
    #[inline]
    pub(crate) fn clear_rows(&mut self) {
        self.a_rows.clear();
        self.b_rhs.clear();
        self.row_err.clear();
        self.raw_grad_norm.clear();
        self.row_kinds.clear();
        self.last_lazy_key = None;
        self.last_lazy_complete = false;
    }

    #[inline]
    pub(crate) fn set_last_lazy_complete(&mut self, key: &ActiveSetKey) {
        self.last_lazy_key = Some(key.clone());
        self.last_lazy_complete = true;
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        let key_heap = match &self.last_lazy_key {
            Some(ActiveSetKey::Dyn(ws)) => ws.len() * 8,
            _ => 0,
        };
        (self.u_hat.capacity()
            + self.lam_hat.capacity()
            + self.u0.capacity()
            + self.ud.capacity()
            + self.a_rows.capacity()
            + self.b_rhs.capacity()
            + self.row_err.capacity()
            + self.raw_grad_norm.capacity())
            * 8
            + (self.chord_c0.capacity() + self.chord_cp.capacity()) * 4
            + self.materialized.capacity()
            + self.viol_cands.capacity() * std::mem::size_of::<(f64, usize)>()
            + self.row_kinds.capacity() * std::mem::size_of::<RowKind>()
            + key_heap
    }
}

/// Worker-local Tier-1 factorization, law evaluation, componentwise bound, and lazy-row scratch.
pub(crate) struct Tier1Scratch {
    pub(crate) arena_f64: AlignedVec<f64>,
    pub(crate) active_idx: Vec<usize>,
    pub(crate) f_lam_tilde: Vec<f64>,
    pub(crate) g_lam_tilde: Vec<f64>,
    pub(crate) f_u: Vec<f64>,
    pub(crate) g_u: Vec<f64>,
    pub(crate) col: Vec<f64>,
    pub(crate) z_col: Vec<f64>,
    pub(crate) is_active: Vec<bool>,
    pub(crate) inactive_ids: Vec<usize>,
    pub(crate) mu_s_lo_buf: Vec<f32>,
    pub(crate) lam_s_lo_buf: Vec<f32>,
    pub(crate) comp: CompScratch,
    pub(crate) lazy: LazyRowScratch,
}

impl Tier1Scratch {
    fn new() -> Self {
        Self {
            arena_f64: AlignedVec::new(),
            active_idx: Vec::new(),
            f_lam_tilde: Vec::new(),
            g_lam_tilde: Vec::new(),
            f_u: Vec::new(),
            g_u: Vec::new(),
            col: Vec::new(),
            z_col: Vec::new(),
            is_active: Vec::new(),
            inactive_ids: Vec::new(),
            mu_s_lo_buf: Vec::new(),
            lam_s_lo_buf: Vec::new(),
            comp: CompScratch::default(),
            lazy: LazyRowScratch::default(),
        }
    }

    #[inline]
    fn memory_bytes(&self) -> usize {
        (self.arena_f64.capacity()
            + self.f_lam_tilde.capacity()
            + self.g_lam_tilde.capacity()
            + self.f_u.capacity()
            + self.g_u.capacity()
            + self.col.capacity()
            + self.z_col.capacity())
            * 8
            + (self.active_idx.capacity() + self.inactive_ids.capacity())
                * std::mem::size_of::<usize>()
            + self.is_active.capacity()
            + (self.mu_s_lo_buf.capacity() + self.lam_s_lo_buf.capacity()) * 4
            + self.comp.memory_bytes()
            + self.lazy.memory_bytes()
    }

    #[inline]
    fn evict_optional(&mut self) {
        *self = Self::new();
    }
}

/// Worker-local system caches, recycled pools, bulk `WarmPageWriter`, LICQ circuits, and Farkas clauses.
pub(crate) struct KktCaches {
    pub(crate) last_lp: Option<(ActiveSetKey, KktSystem, ChebLpResult, f64)>,
    pub(crate) pop_cache: Vec<Option<PopCacheSlot>>,
    pub(crate) pop_cache_tags: Vec<u64>,
    pub(crate) pop_cache_cursor: usize,
    pub(crate) cover_cache_tag: u64,
    pub(crate) cover_cache: Vec<Option<KktSystem>>,
    pub(crate) cover_cache_bytes: usize,
    pub(crate) cover_cache_victim: u64,
    pub(crate) recycled_sys: Vec<KktSystem>,
    // Recycled heap-box pools retain pre-allocated `Box<T>` slots across pops to avoid hot-path allocations.
    #[allow(clippy::vec_box)]
    pub(crate) recycled_sys_boxes: Vec<Box<KktSystem>>,
    #[allow(clippy::vec_box)]
    pub(crate) recycled_dual: Vec<Box<CachedTier1Dual>>,
    #[allow(clippy::vec_box)]
    pub(crate) recycled_hints: Vec<Box<EntryFacetHint>>,
    pub(crate) warm_page_writer: WarmPageWriter,
    pub(crate) cold_warm_page_writer: WarmPageWriter,
    pub(crate) pre_prune_ticks: u32,
    pub(crate) pre_red_buf: Vec<bool>,
    pub(crate) licq_circuits64: Vec<u64>,
    pub(crate) licq_circuits_compact: Vec<CompactCircuit>,
    pub(crate) licq_compact_version: u64,
    pub(crate) licq_compact_index: CompactCircuitIndex,
    pub(crate) shared_licq: Option<Arc<SharedLicqCircuits>>,
    pub(crate) synced_licq_len: usize,
    pub(crate) clause_cache: FarkasClauseCache,
    pub(crate) shared_clauses: Option<Arc<SharedClauseHub>>,
    pub(crate) synced_clauses_len: usize,
}

impl KktCaches {
    fn new(prob: &NormalizedProblem<'_>, pre: &ProblemKktPrecomp) -> Self {
        let mut licq_circuits64 = Vec::new();
        let mut licq_circuits_compact = Vec::new();
        seed_collinear_licq_circuits(
            prob,
            &pre.a_ineq_norms,
            &mut licq_circuits64,
            &mut licq_circuits_compact,
        );
        let licq_compact_version = u64::from(!licq_circuits_compact.is_empty());
        let mut licq_compact_index = CompactCircuitIndex::new();
        licq_compact_index.rebuild(&licq_circuits_compact, licq_compact_version);
        Self {
            last_lp: None,
            pop_cache: Vec::new(),
            pop_cache_tags: Vec::new(),
            pop_cache_cursor: 0,
            cover_cache_tag: 0,
            cover_cache: Vec::new(),
            cover_cache_bytes: 0,
            cover_cache_victim: 0,
            recycled_sys: Vec::new(),
            recycled_sys_boxes: Vec::new(),
            recycled_dual: Vec::new(),
            recycled_hints: Vec::new(),
            warm_page_writer: WarmPageWriter::new(WARM_PAGE_CAP_NORMAL),
            cold_warm_page_writer: WarmPageWriter::new(WARM_PAGE_CAP_COLD),
            pre_prune_ticks: 0,
            pre_red_buf: Vec::new(),
            licq_circuits64,
            licq_circuits_compact,
            licq_compact_version,
            licq_compact_index,
            shared_licq: None,
            synced_licq_len: 0,
            clause_cache: FarkasClauseCache::new_with_whiten_and_eq(
                prob,
                Some(&pre.whiten_err),
                pre.eq.as_ref(),
                Some(&pre.w_input_scale),
                pre.h_diag_exact_ortho_safe,
            ),
            shared_clauses: None,
            synced_clauses_len: 0,
        }
    }

    fn clone_for_worker(&self) -> Self {
        Self {
            last_lp: None,
            pop_cache: Vec::new(),
            pop_cache_tags: Vec::new(),
            pop_cache_cursor: 0,
            cover_cache_tag: 0,
            cover_cache: Vec::new(),
            cover_cache_bytes: 0,
            cover_cache_victim: 0,
            recycled_sys: Vec::new(),
            recycled_sys_boxes: Vec::new(),
            recycled_dual: Vec::new(),
            recycled_hints: Vec::new(),
            warm_page_writer: WarmPageWriter::new_with_tracker(
                self.warm_page_writer.cap(),
                self.warm_page_writer.tracker_cloned(),
            ),
            cold_warm_page_writer: WarmPageWriter::new_with_tracker(
                self.cold_warm_page_writer.cap(),
                self.cold_warm_page_writer.tracker_cloned(),
            ),
            pre_prune_ticks: 0,
            pre_red_buf: Vec::new(),
            licq_circuits64: self.licq_circuits64.clone(),
            licq_circuits_compact: self.licq_circuits_compact.clone(),
            licq_compact_version: self.licq_compact_version,
            licq_compact_index: self.licq_compact_index.clone(),
            shared_licq: self.shared_licq.clone(),
            synced_licq_len: self.synced_licq_len,
            clause_cache: self.clause_cache.clone_for_worker(),
            shared_clauses: self.shared_clauses.clone(),
            synced_clauses_len: self.synced_clauses_len,
        }
    }

    fn memory_bytes(&self) -> usize {
        let mut bytes = self.licq_circuits64.capacity() * 8
            + self.licq_circuits_compact.capacity() * std::mem::size_of::<CompactCircuit>()
            + self.licq_compact_index.memory_bytes()
            + self.clause_cache.memory_bytes()
            + self.pre_red_buf.capacity()
            + self.pop_cache.capacity() * std::mem::size_of::<Option<PopCacheSlot>>()
            + self.pop_cache_tags.capacity() * 8
            + self.cover_cache.capacity() * std::mem::size_of::<Option<KktSystem>>()
            + self.cover_cache_bytes;
        if let Some((_, ref sys, _, _)) = self.last_lp {
            bytes += sys.heap_bytes();
        }
        for s in self.pop_cache.iter().flatten() {
            bytes += s.sys.heap_bytes() + s.cheb.center.heap_capacity() * 8;
        }
        for s in &self.recycled_sys {
            bytes += s.heap_bytes();
        }
        bytes += self.recycled_sys_boxes.capacity() * std::mem::size_of::<Box<KktSystem>>();
        for b in &self.recycled_sys_boxes {
            bytes += std::mem::size_of::<KktSystem>() + b.heap_bytes();
        }
        for d in &self.recycled_dual {
            bytes += std::mem::size_of::<CachedTier1Dual>() + d.heap_bytes();
        }
        bytes += self.recycled_hints.capacity() * std::mem::size_of::<Box<EntryFacetHint>>();
        for h in &self.recycled_hints {
            bytes += std::mem::size_of::<EntryFacetHint>() + h.anchor.heap_bytes();
        }
        if !self.warm_page_writer.has_tracker() {
            bytes += self.warm_page_writer.unissued_bytes();
        }
        if !self.cold_warm_page_writer.has_tracker() {
            bytes += self.cold_warm_page_writer.unissued_bytes();
        }
        bytes
    }

    #[inline]
    pub(crate) fn bump_licq_compact_version(&mut self) {
        self.licq_compact_version = self.licq_compact_version.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn rebuild_licq_compact_index(&mut self) {
        self.licq_compact_index
            .rebuild(&self.licq_circuits_compact, self.licq_compact_version);
    }

    #[inline]
    #[allow(clippy::manual_contains)] // Rust 1.99 false positive on bitmask subset `(cand_bits & c) == c`
    pub(crate) fn is_licq_superset(&self, key: &ActiveSetKey) -> bool {
        match key {
            &ActiveSetKey::U64(cand_bits) => {
                self.licq_circuits64.iter().any(|&c| (cand_bits & c) == c)
            }
            ActiveSetKey::U128(words) => {
                if self.licq_circuits_compact.is_empty() {
                    return false;
                }
                let cand_fold = words[0] | words[1];
                if self
                    .licq_compact_index
                    .is_synced_with(&self.licq_circuits_compact, self.licq_compact_version)
                {
                    self.licq_compact_index.is_superset_words(
                        &self.licq_circuits_compact,
                        cand_fold,
                        words,
                    )
                } else {
                    is_licq_circuit_superset(
                        &self.licq_circuits64,
                        &self.licq_circuits_compact,
                        key,
                    )
                }
            }
            ActiveSetKey::U256(words) => {
                if self.licq_circuits_compact.is_empty() {
                    return false;
                }
                let cand_fold = words[0] | words[1] | words[2] | words[3];
                if self
                    .licq_compact_index
                    .is_synced_with(&self.licq_circuits_compact, self.licq_compact_version)
                {
                    self.licq_compact_index.is_superset_words(
                        &self.licq_circuits_compact,
                        cand_fold,
                        words,
                    )
                } else {
                    is_licq_circuit_superset(
                        &self.licq_circuits64,
                        &self.licq_circuits_compact,
                        key,
                    )
                }
            }
            ActiveSetKey::Dyn(words) => {
                if self.licq_circuits_compact.is_empty() {
                    return false;
                }
                let cand_fold = words.iter().fold(0u64, |acc, &w| acc | w);
                if self
                    .licq_compact_index
                    .is_synced_with(&self.licq_circuits_compact, self.licq_compact_version)
                {
                    self.licq_compact_index.is_superset_words(
                        &self.licq_circuits_compact,
                        cand_fold,
                        words,
                    )
                } else {
                    is_licq_circuit_superset(
                        &self.licq_circuits64,
                        &self.licq_circuits_compact,
                        key,
                    )
                }
            }
        }
    }

    #[inline]
    pub(crate) fn find_matching_licq_circuit(&self, key: &ActiveSetKey) -> Option<CompactCircuit> {
        match key {
            &ActiveSetKey::U64(_) => {
                find_matching_licq_circuit(&self.licq_circuits64, &self.licq_circuits_compact, key)
            }
            ActiveSetKey::U128(words) => self.find_matching_licq_compact_words(words),
            ActiveSetKey::U256(words) => self.find_matching_licq_compact_words(words),
            ActiveSetKey::Dyn(words) => self.find_matching_licq_compact_words(words),
        }
    }

    #[inline]
    pub(crate) fn find_matching_licq_compact_words(&self, words: &[u64]) -> Option<CompactCircuit> {
        if self.licq_circuits_compact.is_empty() {
            return None;
        }
        let cand_fold = words.iter().fold(0u64, |acc, &w| acc | w);
        if self
            .licq_compact_index
            .is_synced_with(&self.licq_circuits_compact, self.licq_compact_version)
        {
            self.licq_compact_index.find_matching_words(
                &self.licq_circuits_compact,
                cand_fold,
                words,
            )
        } else {
            self.licq_circuits_compact
                .iter()
                .find(|c| c.is_subset_of_words(cand_fold, words))
                .copied()
        }
    }

    #[inline]
    fn find_pop_cache_slot(&self, key: &ActiveSetKey, tag: u64) -> Option<usize> {
        if self.pop_cache.is_empty() {
            return None;
        }
        (0..self.pop_cache.len()).find(|&idx| {
            self.pop_cache_tags[idx] == tag
                && self.pop_cache[idx].as_ref().is_some_and(|e| &e.key == key)
        })
    }

    fn evict_optional(&mut self) {
        self.last_lp = None;
        self.pop_cache.clear();
        self.pop_cache.shrink_to_fit();
        self.pop_cache_tags.clear();
        self.pop_cache_tags.shrink_to_fit();
        self.pop_cache_cursor = 0;
        self.cover_cache_tag = 0;
        self.cover_cache.clear();
        self.cover_cache.shrink_to_fit();
        self.cover_cache_bytes = 0;
        self.cover_cache_victim = 0;
        self.recycled_sys.clear();
        self.recycled_sys.shrink_to_fit();
        self.recycled_sys_boxes.clear();
        self.recycled_sys_boxes.shrink_to_fit();
        self.recycled_dual.clear();
        self.recycled_dual.shrink_to_fit();
        self.recycled_hints.clear();
        self.recycled_hints.shrink_to_fit();
        self.warm_page_writer.seal();
        self.cold_warm_page_writer.seal();
        // Intentionally retain `synced_clauses_len` across memory-pressure eviction so previously
        // evicted shared clauses are not immediately re-imported into a memory-constrained worker.
        self.clause_cache.clear_and_shrink();
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum KeyRelation {
    Same,
    Add1(usize),
    Drop1(usize),
    Exchange1 { drop_d: usize, add_c: usize },
    Other,
}

#[inline]
pub(crate) fn active_set_key_relation(parent: &ActiveSetKey, cand: &ActiveSetKey) -> KeyRelation {
    match (parent, cand) {
        (ActiveSetKey::U64(p), ActiveSetKey::U64(c)) => {
            let add = *c & !*p;
            let rem = *p & !*c;
            match (add.count_ones(), rem.count_ones()) {
                (0, 0) => KeyRelation::Same,
                (1, 0) => KeyRelation::Add1(add.trailing_zeros() as usize),
                (0, 1) => KeyRelation::Drop1(rem.trailing_zeros() as usize),
                (1, 1) => KeyRelation::Exchange1 {
                    drop_d: rem.trailing_zeros() as usize,
                    add_c: add.trailing_zeros() as usize,
                },
                _ => KeyRelation::Other,
            }
        }
        (ActiveSetKey::U128(ps), ActiveSetKey::U128(cs)) => {
            let p = (ps[0] as u128) | ((ps[1] as u128) << 64);
            let c = (cs[0] as u128) | ((cs[1] as u128) << 64);
            let add = c & !p;
            let rem = p & !c;
            match (add.count_ones(), rem.count_ones()) {
                (0, 0) => KeyRelation::Same,
                (1, 0) => KeyRelation::Add1(add.trailing_zeros() as usize),
                (0, 1) => KeyRelation::Drop1(rem.trailing_zeros() as usize),
                (1, 1) => KeyRelation::Exchange1 {
                    drop_d: rem.trailing_zeros() as usize,
                    add_c: add.trailing_zeros() as usize,
                },
                _ => KeyRelation::Other,
            }
        }
        (ActiveSetKey::U256(ps), ActiveSetKey::U256(cs)) => classify_key_words(ps, cs),
        (ActiveSetKey::Dyn(ps), ActiveSetKey::Dyn(cs)) if ps.len() == cs.len() => {
            classify_key_words(ps, cs)
        }
        _ => KeyRelation::Other,
    }
}

#[inline]
fn classify_key_words(ps: &[u64], cs: &[u64]) -> KeyRelation {
    let (mut add_idx, mut rem_idx) = (None, None);
    for (wi, (&pw, &cw)) in ps.iter().zip(cs.iter()).enumerate() {
        let add = cw & !pw;
        let rem = pw & !cw;
        if add != 0 {
            if add.count_ones() > 1 || add_idx.is_some() {
                return KeyRelation::Other;
            }
            add_idx = Some((wi << 6) + add.trailing_zeros() as usize);
        }
        if rem != 0 {
            if rem.count_ones() > 1 || rem_idx.is_some() {
                return KeyRelation::Other;
            }
            rem_idx = Some((wi << 6) + rem.trailing_zeros() as usize);
        }
    }
    match (add_idx, rem_idx) {
        (None, None) => KeyRelation::Same,
        (Some(a), None) => KeyRelation::Add1(a),
        (None, Some(r)) => KeyRelation::Drop1(r),
        (Some(a), Some(r)) => KeyRelation::Exchange1 {
            drop_d: r,
            add_c: a,
        },
    }
}

/// Encode caller row indices `raw_rows[0..p_eff + 1]` into a compact logical [`PackedChebBasis`].
#[inline]
pub(crate) fn encode_cheb_basis_from_kinds(
    raw_rows: &[u32],
    row_kinds: &[RowKind],
    p_eff: usize,
    include_unit_box: bool,
) -> PackedChebBasis {
    let d = p_eff + 1;
    if p_eff < 2 || d > PACKED_CHEB_BASIS_MAX_D || raw_rows.len() != d {
        return PackedChebBasis::empty();
    }
    let q_kinds = row_kinds.len();
    let mut out = PackedChebBasis::empty();
    for k in 0..d {
        let raw = raw_rows[k];
        if raw == WARM_BASIS_INVALID {
            return PackedChebBasis::empty();
        }
        let ru = raw as usize;
        let code = if ru < q_kinds {
            match row_kinds[ru] {
                RowKind::Dual(i) => PackedChebBasis::encode_dual(i as usize),
                RowKind::Inactive(i) => PackedChebBasis::encode_inactive(i as usize),
                RowKind::DomainBox(dim, sgn) => {
                    PackedChebBasis::encode_domain_box_dim_sign(dim as usize, sgn)
                }
                RowKind::DomainPoly(i) => PackedChebBasis::encode_domain_cut(i as usize),
            }
        } else if include_unit_box && ru < q_kinds + 2 * p_eff {
            PackedChebBasis::encode_domain_box(ru - q_kinds)
        } else {
            None
        };
        let Some(c) = code else {
            return PackedChebBasis::empty();
        };
        out.rows[k] = c;
    }
    out.len = d as u8;
    out
}

/// Worker-local zero-allocation Chebyshev dual-basis warm-transfer cache and self-validating
/// `O(1)` sparse row-index maps (L1-resident, `0` bytes added to `StackEntry`).
#[derive(Clone, Debug)]
pub(crate) struct ChebWarmCache {
    pub(crate) parent_cheb_basis: PackedChebBasis,
    pub(crate) parent_key: Option<ActiveSetKey>,
    pub(crate) sibling_infeas_basis: PackedChebBasis,
    pub(crate) sibling_add_c: usize,
    pub(crate) last_infeas_basis: PackedChebBasis,
    pub(crate) last_infeas_key: Option<ActiveSetKey>,
    pub(crate) same_key_retry_basis: PackedChebBasis,
    pub(crate) same_key_retry_key: Option<ActiveSetKey>,
    pub(crate) dual_to_row: Vec<u16>,
    pub(crate) inact_to_row: Vec<u16>,
    pub(crate) cut_to_row: Vec<u16>,
    pub(crate) cap_ineq: usize,
    pub(crate) cap_cut: usize,
    pub(crate) box_to_row: [u16; 64],
    pub(crate) raw_io: [u32; PACKED_CHEB_BASIS_MAX_D],
}

impl Default for ChebWarmCache {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ChebWarmCache {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::with_bounds(0, 0)
    }

    /// Preallocate lookup tables sized to the problem's inequality and domain-cut counts
    /// (clamped to `PACKED_CHEB_BASIS_MAX_IDX + 1 == 16_384`), eliminating per-call max-index scans.
    #[inline]
    pub(crate) fn with_bounds(m_ineq: usize, k_th_norm: usize) -> Self {
        let cap_max = PACKED_CHEB_BASIS_MAX_IDX + 1;
        let cap_ineq = m_ineq.min(cap_max);
        let cap_cut = k_th_norm.min(cap_max);
        Self {
            parent_cheb_basis: PackedChebBasis::empty(),
            parent_key: None,
            sibling_infeas_basis: PackedChebBasis::empty(),
            sibling_add_c: usize::MAX,
            last_infeas_basis: PackedChebBasis::empty(),
            last_infeas_key: None,
            same_key_retry_basis: PackedChebBasis::empty(),
            same_key_retry_key: None,
            dual_to_row: Vec::new(),
            inact_to_row: Vec::new(),
            cut_to_row: Vec::new(),
            cap_ineq,
            cap_cut,
            box_to_row: [u16::MAX; 64],
            raw_io: [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D],
        }
    }

    #[inline]
    pub(crate) fn memory_bytes(&self) -> usize {
        (self.dual_to_row.capacity() + self.inact_to_row.capacity() + self.cut_to_row.capacity())
            * std::mem::size_of::<u16>()
    }

    pub(crate) fn evict_optional(&mut self) {
        self.parent_cheb_basis.clear();
        self.parent_key = None;
        self.sibling_infeas_basis.clear();
        self.sibling_add_c = usize::MAX;
        self.last_infeas_basis.clear();
        self.last_infeas_key = None;
        self.same_key_retry_basis.clear();
        self.same_key_retry_key = None;
        self.dual_to_row.clear();
        self.dual_to_row.shrink_to_fit();
        self.inact_to_row.clear();
        self.inact_to_row.shrink_to_fit();
        self.cut_to_row.clear();
        self.cut_to_row.shrink_to_fit();
        self.box_to_row.fill(u16::MAX);
    }

    #[inline]
    pub(crate) fn set_parent_basis(&mut self, key: &ActiveSetKey, basis: PackedChebBasis) {
        self.parent_cheb_basis = basis;
        self.parent_key = Some(key.clone());
        self.sibling_infeas_basis.clear();
        self.sibling_add_c = usize::MAX;
    }

    #[inline]
    pub(crate) fn clear_parent_basis(&mut self) {
        self.parent_cheb_basis.clear();
        self.parent_key = None;
        self.sibling_infeas_basis.clear();
        self.sibling_add_c = usize::MAX;
    }

    #[inline]
    pub(crate) fn begin_sibling_exchange_batch(&mut self, add_c: usize) {
        self.sibling_add_c = add_c;
        self.sibling_infeas_basis.clear();
    }

    #[inline]
    pub(crate) fn clear_sibling_infeas(&mut self) {
        self.sibling_add_c = usize::MAX;
        self.sibling_infeas_basis.clear();
    }

    #[inline]
    pub(crate) fn record_infeas_basis(&mut self, key: &ActiveSetKey, basis: PackedChebBasis) {
        if !basis.is_empty() {
            self.last_infeas_basis = basis;
            self.last_infeas_key = Some(key.clone());
        }
    }

    #[inline]
    pub(crate) fn promote_last_infeas_to_sibling(&mut self, key: &ActiveSetKey, add_c: usize) {
        if self.sibling_add_c == add_c
            && !self.last_infeas_basis.is_empty()
            && self.last_infeas_key.as_ref() == Some(key)
        {
            self.sibling_infeas_basis = self.last_infeas_basis;
        }
    }

    #[inline]
    pub(crate) fn set_same_key_retry_basis(&mut self, key: &ActiveSetKey, basis: PackedChebBasis) {
        if !basis.is_empty() {
            self.same_key_retry_basis = basis;
            self.same_key_retry_key = Some(key.clone());
        }
    }

    #[inline]
    pub(crate) fn clear_same_key_retry_basis(&mut self) {
        self.same_key_retry_basis.clear();
        self.same_key_retry_key = None;
    }

    /// Resolve the best logical warm-start basis for candidate `key` from same-key retry,
    /// same-key parent cache, sibling 1-exchange infeasibility cache, or — when `q_rows >= 4 * d`
    /// so cold `O(d * q_rows)` simplex pricing outweighs warm `O(d^3)` LU trial cost —
    /// parent 1-add / 1-drop / 1-exchange transfer.
    #[inline]
    pub(crate) fn resolve_warm_basis_for_key(
        &self,
        key: &ActiveSetKey,
        q_rows: usize,
        p_eff: usize,
    ) -> PackedChebBasis {
        if !self.same_key_retry_basis.is_empty() && self.same_key_retry_key.as_ref() == Some(key) {
            return self.same_key_retry_basis;
        }
        let Some(ref pkey) = self.parent_key else {
            return PackedChebBasis::empty();
        };
        if self.parent_cheb_basis.is_empty() && self.sibling_infeas_basis.is_empty() {
            return PackedChebBasis::empty();
        }
        let allow_neighbor_transfer = p_eff >= 2 && q_rows >= 4 * (p_eff + 1);
        if !allow_neighbor_transfer && self.sibling_infeas_basis.is_empty() {
            return if pkey == key {
                self.parent_cheb_basis
            } else {
                PackedChebBasis::empty()
            };
        }
        match active_set_key_relation(pkey, key) {
            KeyRelation::Same => self.parent_cheb_basis,
            KeyRelation::Add1(c) => {
                if allow_neighbor_transfer && !self.parent_cheb_basis.is_empty() {
                    self.parent_cheb_basis.flipped_inactive_to_dual(c).0
                } else {
                    PackedChebBasis::empty()
                }
            }
            KeyRelation::Drop1(d) => {
                if allow_neighbor_transfer && !self.parent_cheb_basis.is_empty() {
                    self.parent_cheb_basis.flipped_dual_to_inactive(d).0
                } else {
                    PackedChebBasis::empty()
                }
            }
            KeyRelation::Exchange1 { drop_d, add_c } => {
                if self.sibling_add_c == add_c && !self.sibling_infeas_basis.is_empty() {
                    self.sibling_infeas_basis
                } else if allow_neighbor_transfer && !self.parent_cheb_basis.is_empty() {
                    self.parent_cheb_basis.flipped_exchange(drop_d, add_c).0
                } else {
                    PackedChebBasis::empty()
                }
            }
            KeyRelation::Other => PackedChebBasis::empty(),
        }
    }

    /// Map a logical [`PackedChebBasis`] into `self.raw_io[0..p_eff + 1]` in single-pass `O(q + d)`
    /// with zero per-candidate heap allocation and self-validating `O(1)` lookup tables.
    /// Returns `true` iff all `p_eff + 1` rows mapped; otherwise fills `self.raw_io[0..d]` with
    /// `WARM_BASIS_INVALID` so the LP still starts cold and exports its terminal basis back into `raw_io`.
    pub(crate) fn prepare_raw_io_from_basis(
        &mut self,
        basis: PackedChebBasis,
        row_kinds: &[RowKind],
        p_eff: usize,
        include_unit_box: bool,
    ) -> bool {
        let d = p_eff + 1;
        if p_eff < 2 || d > PACKED_CHEB_BASIS_MAX_D {
            return false;
        }
        self.raw_io[..d].fill(WARM_BASIS_INVALID);
        let q_rows = row_kinds.len();
        if basis.len() != d || q_rows >= (u16::MAX as usize) {
            return false;
        }

        if self.dual_to_row.len() < self.cap_ineq {
            self.dual_to_row.resize(self.cap_ineq, u16::MAX);
        }
        if self.inact_to_row.len() < self.cap_ineq {
            self.inact_to_row.resize(self.cap_ineq, u16::MAX);
        }
        if self.cut_to_row.len() < self.cap_cut {
            self.cut_to_row.resize(self.cap_cut, u16::MAX);
        }

        for (r, &rk) in row_kinds.iter().enumerate() {
            let ru = r as u16;
            match rk {
                RowKind::Dual(i) => {
                    let iu = i as usize;
                    if iu < self.dual_to_row.len() {
                        self.dual_to_row[iu] = ru;
                    }
                }
                RowKind::Inactive(i) => {
                    let iu = i as usize;
                    if iu < self.inact_to_row.len() {
                        self.inact_to_row[iu] = ru;
                    }
                }
                RowKind::DomainPoly(i) => {
                    let iu = i as usize;
                    if iu < self.cut_to_row.len() {
                        self.cut_to_row[iu] = ru;
                    }
                }
                RowKind::DomainBox(dim, sgn) => {
                    let side = ((dim as usize) << 1) | usize::from(sgn < 0);
                    if side < 64 {
                        self.box_to_row[side] = ru;
                    }
                }
            }
        }

        for k in 0..d {
            let Some(slot) = PackedChebBasis::decode_slot(basis.rows[k]) else {
                self.raw_io[..d].fill(WARM_BASIS_INVALID);
                return false;
            };
            let mapped = match slot {
                PackedChebRow::Dual(i) => {
                    let iu = i as usize;
                    let r_d = if iu < self.dual_to_row.len() {
                        self.dual_to_row[iu] as usize
                    } else {
                        usize::MAX
                    };
                    if r_d < q_rows && row_kinds[r_d] == RowKind::Dual(i as u32) {
                        Some(r_d as u32)
                    } else {
                        let r_i = if iu < self.inact_to_row.len() {
                            self.inact_to_row[iu] as usize
                        } else {
                            usize::MAX
                        };
                        (r_i < q_rows && row_kinds[r_i] == RowKind::Inactive(i as u32))
                            .then_some(r_i as u32)
                    }
                }
                PackedChebRow::Inactive(i) => {
                    let iu = i as usize;
                    let r_i = if iu < self.inact_to_row.len() {
                        self.inact_to_row[iu] as usize
                    } else {
                        usize::MAX
                    };
                    if r_i < q_rows && row_kinds[r_i] == RowKind::Inactive(i as u32) {
                        Some(r_i as u32)
                    } else {
                        let r_d = if iu < self.dual_to_row.len() {
                            self.dual_to_row[iu] as usize
                        } else {
                            usize::MAX
                        };
                        (r_d < q_rows && row_kinds[r_d] == RowKind::Dual(i as u32))
                            .then_some(r_d as u32)
                    }
                }
                PackedChebRow::DomainCut(i) => {
                    let iu = i as usize;
                    let r_c = if iu < self.cut_to_row.len() {
                        self.cut_to_row[iu] as usize
                    } else {
                        usize::MAX
                    };
                    (r_c < q_rows && row_kinds[r_c] == RowKind::DomainPoly(i as u32))
                        .then_some(r_c as u32)
                }
                PackedChebRow::DomainBox(side) => {
                    let su = side as usize;
                    if include_unit_box {
                        (su < 2 * p_eff).then_some((q_rows + su) as u32)
                    } else {
                        let r_b = self.box_to_row[su] as usize;
                        let exp = RowKind::DomainBox(
                            (su >> 1) as u16,
                            if (su & 1) == 0 { 1 } else { -1 },
                        );
                        (r_b < q_rows && row_kinds[r_b] == exp).then_some(r_b as u32)
                    }
                }
            };
            let Some(row_u32) = mapped else {
                self.raw_io[..d].fill(WARM_BASIS_INVALID);
                return false;
            };
            self.raw_io[k] = row_u32;
        }
        true
    }
}

pub struct KktWorkspace {
    pub(crate) pre: Arc<ProblemKktPrecomp>,
    pub(crate) tier1: Tier1Scratch,
    pub(crate) cache: KktCaches,
    pub(crate) parent_cache: ParentFactorCache,
    pub(crate) warm: ChebWarmCache,
    pub(crate) cheb_scratch: ChebLpScratch,
    pub(crate) mgs: MgsQrScratch,
    pub(crate) tier2: Tier2Scratch,
    pub(crate) eft_scratch: Vec<f64>,
    pub(crate) rescue: RescueWorkspace,
    pub(crate) strict_radius_cut: bool,
    pub(crate) n_ambiguous_radius_thin: usize,
}

impl KktWorkspace {
    pub fn new(prob: &NormalizedProblem<'_>) -> Self {
        let pre = Arc::new(ProblemKktPrecomp::new(prob));
        let cache = KktCaches::new(prob, &pre);
        Self {
            pre,
            tier1: Tier1Scratch::new(),
            cache,
            parent_cache: ParentFactorCache::new(),
            warm: ChebWarmCache::with_bounds(prob.m_ineq, prob.k_th_norm),
            cheb_scratch: ChebLpScratch::new(),
            mgs: MgsQrScratch::new(),
            tier2: Tier2Scratch::new(),
            eft_scratch: Vec::new(),
            rescue: RescueWorkspace::default(),
            strict_radius_cut: false,
            n_ambiguous_radius_thin: 0,
        }
    }

    #[inline]
    pub fn set_strict_radius_cut(&mut self, strict: bool) {
        self.strict_radius_cut = strict;
    }

    /// Clone worker-local caches while sharing immutable `Arc<ProblemKktPrecomp>` with zero deep copy.
    pub(crate) fn clone_for_worker(&self) -> Self {
        Self {
            pre: Arc::clone(&self.pre),
            tier1: Tier1Scratch::new(),
            cache: self.cache.clone_for_worker(),
            parent_cache: ParentFactorCache::new(),
            warm: ChebWarmCache::with_bounds(self.warm.cap_ineq, self.warm.cap_cut),
            cheb_scratch: ChebLpScratch::new(),
            mgs: MgsQrScratch::new(),
            tier2: Tier2Scratch::new(),
            eft_scratch: Vec::new(),
            rescue: RescueWorkspace::default(),
            strict_radius_cut: self.strict_radius_cut,
            n_ambiguous_radius_thin: 0,
        }
    }

    #[inline]
    pub(crate) fn attach_shared_licq(&mut self, shared: Arc<SharedLicqCircuits>, init_len: usize) {
        self.cache.synced_licq_len = init_len;
        self.cache.shared_licq = Some(shared);
    }

    #[inline]
    pub(crate) fn sync_from_shared_licq(&mut self) {
        if let Some(ref shared) = self.cache.shared_licq {
            if shared.len_hint() > self.cache.synced_licq_len {
                let compact_changed = shared.sync_into(
                    &mut self.cache.synced_licq_len,
                    &mut self.cache.licq_circuits64,
                    &mut self.cache.licq_circuits_compact,
                );
                if compact_changed {
                    self.cache.bump_licq_compact_version();
                    self.cache.rebuild_licq_compact_index();
                }
            }
        }
    }

    #[inline]
    pub(crate) fn publish_local_licq(&mut self, entry: Option<LicqCircuitEntry>) {
        if matches!(entry, Some(LicqCircuitEntry::Compact(_))) {
            self.cache.bump_licq_compact_version();
            self.cache.rebuild_licq_compact_index();
        }
        if let Some(ref shared) = self.cache.shared_licq {
            if let Some(e) = entry {
                shared.publish(e);
            }
            let compact_changed = shared.sync_into(
                &mut self.cache.synced_licq_len,
                &mut self.cache.licq_circuits64,
                &mut self.cache.licq_circuits_compact,
            );
            if compact_changed {
                self.cache.bump_licq_compact_version();
                self.cache.rebuild_licq_compact_index();
            }
        }
    }

    #[inline]
    pub(crate) fn attach_shared_clauses(&mut self, shared: Arc<SharedClauseHub>, init_len: usize) {
        self.cache.synced_clauses_len = init_len;
        self.cache.shared_clauses = Some(shared);
    }

    #[inline]
    pub(crate) fn sync_from_shared_clauses(&mut self) {
        if let Some(ref shared) = self.cache.shared_clauses {
            if shared.len_hint() > self.cache.synced_clauses_len {
                shared.sync_into(
                    &mut self.cache.synced_clauses_len,
                    &mut self.cache.clause_cache,
                );
            }
        }
    }

    /// Worker-private heap bytes (excludes shared read-only `Arc<ProblemKktPrecomp>`).
    pub fn memory_bytes(&self) -> usize {
        self.tier1.memory_bytes()
            + self.cache.memory_bytes()
            + self.parent_cache.memory_bytes()
            + self.warm.memory_bytes()
            + self.eft_scratch.capacity() * 8
            + self.mgs.memory_bytes()
            + self.tier2.memory_bytes()
            + self.rescue.memory_bytes()
    }

    #[inline]
    pub(crate) fn shared_precomp_bytes(&self) -> usize {
        self.pre.memory_bytes()
    }

    #[inline]
    pub(crate) fn take_recycled_sys(&mut self, key: ActiveSetKey, p_eff: usize) -> KktSystem {
        if let Some(mut sys) = self.cache.recycled_sys.pop() {
            sys.reset(key, p_eff);
            sys
        } else {
            KktSystem::empty(key, p_eff)
        }
    }

    #[inline]
    pub(crate) fn recycle_sys(&mut self, sys: KktSystem) {
        if self.cache.recycled_sys.len() < MAX_RECYCLED_SYS && sys.a_rows.capacity() > 0 {
            self.cache.recycled_sys.push(sys);
        }
    }

    #[inline]
    pub(crate) fn box_sys(&mut self, sys: KktSystem) -> Box<KktSystem> {
        if let Some(mut b) = self.cache.recycled_sys_boxes.pop() {
            *b = sys;
            b
        } else {
            Box::new(sys)
        }
    }

    #[inline]
    pub(crate) fn unbox_sys(&mut self, mut b: Box<KktSystem>) -> KktSystem {
        if self.cache.recycled_sys_boxes.len() < MAX_RECYCLED_SYS {
            let sys = std::mem::replace(b.as_mut(), KktSystem::empty(ActiveSetKey::U64(0), 0));
            self.cache.recycled_sys_boxes.push(b);
            sys
        } else {
            *b
        }
    }

    #[inline]
    pub(crate) fn recycle_boxed_sys(&mut self, b: Box<KktSystem>) {
        let sys = self.unbox_sys(b);
        self.recycle_sys(sys);
    }

    #[inline]
    pub(crate) fn set_warm_page_cap_for_mem_limit(&mut self, max_memory_bytes: Option<usize>) {
        self.cache
            .warm_page_writer
            .set_cap(WarmPageWriter::cap_for_mem_limit(max_memory_bytes));
    }

    #[inline]
    pub(crate) fn attach_warm_page_tracker(
        &mut self,
        tracker: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) {
        self.cache.warm_page_writer.attach_tracker(tracker.clone());
        self.cache.cold_warm_page_writer.attach_tracker(tracker);
    }

    #[inline]
    pub(crate) fn seal_warm_pages(&mut self) {
        self.cache.warm_page_writer.seal();
        self.cache.cold_warm_page_writer.seal();
    }

    #[inline]
    pub(crate) fn box_hint(&mut self, hint: EntryFacetHint) -> Box<EntryFacetHint> {
        if let Some(mut b) = self.cache.recycled_hints.pop() {
            *b = hint;
            b
        } else {
            Box::new(hint)
        }
    }

    #[inline]
    pub(crate) fn unbox_hint(&mut self, mut b: Box<EntryFacetHint>) -> EntryFacetHint {
        if self.cache.recycled_hints.len() < MAX_RECYCLED_HINTS {
            let out = std::mem::replace(
                &mut *b,
                EntryFacetHint {
                    kind: RowKind::Dual(0),
                    anchor: crate::minrep::AnchorVec::new(),
                    exact_1bit_flip: false,
                },
            );
            self.cache.recycled_hints.push(b);
            out
        } else {
            *b
        }
    }

    #[inline]
    pub(crate) fn take_recycled_dual(&mut self) -> Box<CachedTier1Dual> {
        if let Some(mut dual) = self.cache.recycled_dual.pop() {
            dual.reset();
            dual
        } else {
            Box::default()
        }
    }

    #[inline]
    pub(crate) fn recycle_dual(&mut self, dual: Box<CachedTier1Dual>) {
        if !dual.has_u_law && self.cache.recycled_dual.len() < MAX_RECYCLED_DUAL {
            self.cache.recycled_dual.push(dual);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn box_warm(
        &mut self,
        center: &[f64],
        radius: f64,
        r_lower_64: f64,
        first_hint: Option<Box<EntryFacetHint>>,
        cached_sys: Option<Box<KktSystem>>,
        cached_dual: Option<Box<CachedTier1Dual>>,
        is_fast: bool,
    ) -> WarmHandle {
        let r_lower_gap_f32 = WarmPayload::compute_r_lower_gap_f32(radius, r_lower_64);
        let payload = WarmPayload::from_parts(
            center,
            radius,
            r_lower_gap_f32,
            first_hint,
            cached_sys,
            cached_dual,
        );
        if is_fast {
            self.cache.warm_page_writer.alloc(payload)
        } else {
            self.cache.cold_warm_page_writer.alloc(payload)
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn evict_optional_caches(&mut self) {
        self.cache.evict_optional();
        self.tier1.evict_optional();
        self.parent_cache.evict_optional();
        self.warm.evict_optional();
        self.rescue.clear_caches();
    }

    /// Clear `cover_cache` entries (recycling them into `recycled_sys`) between distinct domain-decomp leaves.
    #[inline]
    pub(crate) fn clear_cover_cache(&mut self) {
        if !self.cache.cover_cache.is_empty() {
            let mut old_vec = std::mem::take(&mut self.cache.cover_cache);
            for slot in &mut old_vec {
                if let Some(old) = slot.take() {
                    self.recycle_sys(old);
                }
            }
            self.cache.cover_cache = old_vec;
        }
        self.cache.cover_cache_tag = 0;
        self.cache.cover_cache_bytes = 0;
        self.cache.cover_cache_victim = 0;
    }

    #[inline]
    pub(crate) fn take_last_lp_sys(&mut self, key: &ActiveSetKey) -> Option<KktSystem> {
        if self
            .cache
            .last_lp
            .as_ref()
            .is_some_and(|(ck, ..)| ck == key)
        {
            self.cache.last_lp.take().map(|(_, sys, _, _)| sys)
        } else {
            None
        }
    }

    /// Promote `last_lp` into the lazily allocated 64-slot `pop_cache` when an expandable child is enqueued.
    #[inline]
    pub(crate) fn promote_last_lp_to_pop_cache(&mut self, key: &ActiveSetKey, allow_evict: bool) {
        if !self
            .cache
            .last_lp
            .as_ref()
            .is_some_and(|(ck, ..)| ck == key)
        {
            return;
        }
        if self.cache.pop_cache.is_empty() {
            self.cache.pop_cache.resize_with(POP_CACHE_SLOTS, || None);
            self.cache.pop_cache_tags.resize(POP_CACHE_SLOTS, 0);
        }
        let tag = pop_cache_tag(key);
        let slot_idx = self
            .cache
            .find_pop_cache_slot(key, tag)
            .or_else(|| self.cache.pop_cache_tags.iter().position(|&t| t == 0))
            .or_else(|| {
                allow_evict.then(|| {
                    let idx = self.cache.pop_cache_cursor & (POP_CACHE_SLOTS - 1);
                    self.cache.pop_cache_cursor = self.cache.pop_cache_cursor.wrapping_add(1);
                    idx
                })
            });
        let Some(idx) = slot_idx else {
            return;
        };
        let (ck, sys, cheb, max_kkt_residual) = self.cache.last_lp.take().unwrap();
        self.cache.pop_cache_tags[idx] = tag;
        if let Some(old) = self.cache.pop_cache[idx].replace(PopCacheSlot {
            key: ck,
            sys,
            cheb,
            max_kkt_residual,
        }) {
            self.recycle_sys(old.sys);
        }
    }

    /// Borrow a cached `KktSystem` from `last_lp` or `pop_cache` without consuming it.
    #[inline]
    pub(crate) fn peek_cached_sys(&self, key: &ActiveSetKey) -> Option<&KktSystem> {
        if let Some((ref ck, ref sys, ..)) = self.cache.last_lp {
            if ck == key {
                return Some(sys);
            }
        }
        let idx = self.cache.find_pop_cache_slot(key, pop_cache_tag(key))?;
        self.cache.pop_cache[idx].as_ref().map(|s| &s.sys)
    }

    /// Borrow a cached `KktSystem` for read-only halfspace cover checks (`last_lp`, `pop_cache`,
    /// or the bounded 2-way associative `cover_cache` keyed by `prob.instance_id`).
    #[inline]
    pub(crate) fn peek_cover_sys(
        &self,
        prob: &NormalizedProblem<'_>,
        key: &ActiveSetKey,
    ) -> Option<&KktSystem> {
        if let Some(sys) = self.peek_cached_sys(key) {
            return Some(sys);
        }
        if self.cache.cover_cache.is_empty() || self.cache.cover_cache_tag != prob.instance_id {
            return None;
        }
        let base = ((hash_active_set_key(key) as usize) & (COVER_CACHE_SETS - 1)) * 2;
        if let Some(ref s) = self.cache.cover_cache[base] {
            if &s.key == key {
                return Some(s);
            }
        }
        if let Some(ref s) = self.cache.cover_cache[base + 1] {
            if &s.key == key {
                return Some(s);
            }
        }
        None
    }

    /// Stash an already-built `KktSystem` in the bounded 2-way associative `cover_cache` so
    /// neighboring facet cover checks avoid redundant Tier-2/PSD rebuilds; evicted or oversized
    /// systems are returned directly to `recycle_sys`.
    pub(crate) fn stash_cover_sys(&mut self, prob: &NormalizedProblem<'_>, sys: KktSystem) {
        if self.cache.cover_cache_tag != prob.instance_id {
            self.clear_cover_cache();
            self.cache.cover_cache_tag = prob.instance_id;
        }
        let entry_bytes = sys.heap_bytes();
        if entry_bytes == 0 || entry_bytes > COVER_CACHE_MAX_ENTRY {
            self.recycle_sys(sys);
            return;
        }
        if self.cache.cover_cache.is_empty() {
            self.cache
                .cover_cache
                .resize_with(COVER_CACHE_SETS * 2, || None);
        }
        let base = ((hash_active_set_key(&sys.key) as usize) & (COVER_CACHE_SETS - 1)) * 2;
        let slot_idx = if self.cache.cover_cache[base]
            .as_ref()
            .is_some_and(|s| s.key == sys.key)
        {
            base
        } else if self.cache.cover_cache[base + 1]
            .as_ref()
            .is_some_and(|s| s.key == sys.key)
        {
            base + 1
        } else if self.cache.cover_cache[base].is_none() {
            base
        } else if self.cache.cover_cache[base + 1].is_none() {
            base + 1
        } else {
            let way = (self.cache.cover_cache_victim & 1) as usize;
            self.cache.cover_cache_victim = self.cache.cover_cache_victim.wrapping_add(1);
            base + way
        };
        let old_bytes = self.cache.cover_cache[slot_idx]
            .as_ref()
            .map_or(0, KktSystem::heap_bytes);
        let next_bytes = self
            .cache
            .cover_cache_bytes
            .saturating_sub(old_bytes)
            .saturating_add(entry_bytes);
        if next_bytes > COVER_CACHE_MAX_BYTES {
            self.recycle_sys(sys);
            return;
        }
        self.cache.cover_cache_bytes = next_bytes;
        if let Some(old) = self.cache.cover_cache[slot_idx].replace(sys) {
            self.recycle_sys(old);
        }
    }

    #[inline]
    fn peek_cached_eval(&self, key: &ActiveSetKey, n_red: usize) -> Option<KktEvalResult> {
        if let Some((ref ck, ref sys, ref cheb, max_kkt_residual)) = self.cache.last_lp {
            if ck == key && (n_red == 0 || !sys.g_z_red.is_empty()) {
                return Some(KktEvalResult::Evaluated {
                    sys: sys.clone(),
                    cheb: cheb.clone(),
                    max_kkt_residual,
                });
            }
        }
        let idx = self.cache.find_pop_cache_slot(key, pop_cache_tag(key))?;
        let s = self.cache.pop_cache[idx].as_ref()?;
        (n_red == 0 || !s.sys.g_z_red.is_empty()).then(|| KktEvalResult::Evaluated {
            sys: s.sys.clone(),
            cheb: s.cheb.clone(),
            max_kkt_residual: s.max_kkt_residual,
        })
    }

    /// Take `(key, sys, cheb, max_kkt_residual)` from `pop_cache` or `last_lp` on frontier pop.
    #[inline]
    pub(crate) fn take_pop_cached(&mut self, key: &ActiveSetKey) -> Option<PopCacheSlot> {
        if let Some(idx) = self.cache.find_pop_cache_slot(key, pop_cache_tag(key)) {
            self.cache.pop_cache_tags[idx] = 0;
            return self.cache.pop_cache[idx].take();
        }
        if self
            .cache
            .last_lp
            .as_ref()
            .is_some_and(|(ck, ..)| ck == key)
        {
            let (ck, sys, cheb, max_kkt_residual) = self.cache.last_lp.take().unwrap();
            return Some(PopCacheSlot {
                key: ck,
                sys,
                cheb,
                max_kkt_residual,
            });
        }
        None
    }

    #[inline]
    pub fn check_orig_kkt_at(
        &self,
        prob: &NormalizedProblem<'_>,
        sys: &KktSystem,
        theta_norm: &[f64],
    ) -> f64 {
        check_orig_kkt_detail_ws(&self.pre.eq_qr, prob, sys, theta_norm).max_scaled
    }

    #[inline]
    pub fn check_orig_kkt_detail(
        &self,
        prob: &NormalizedProblem<'_>,
        sys: &KktSystem,
        theta_norm: &[f64],
    ) -> KktResiduals {
        check_orig_kkt_detail_ws(&self.pre.eq_qr, prob, sys, theta_norm)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_tier1_gram_only(
    a_u_unit: &[f64],
    a_u_norms: &[f64],
    active_ineq: &[usize],
    n_red: usize,
    min_ratio: f64,
    min_d_abs: f64,
    max_inv_fro2: f64,
    arena_f64: &mut AlignedVec<f64>,
) -> Option<Tier1GramStats> {
    let k = active_ineq.len();
    if active_ineq.iter().any(|&idx| a_u_norms[idx] <= 0.0) {
        return None;
    }
    arena_f64.resize(3 * k * k, 0.0);
    let (g_mat, rest) = arena_f64.as_mut_slice().split_at_mut(k * k);
    let (l_a, inv_l) = rest.split_at_mut(k * k);
    for r1 in 0..k {
        let row1 = &a_u_unit[active_ineq[r1] * n_red..(active_ineq[r1] + 1) * n_red];
        g_mat[r1 * k + r1] = 1.0;
        for r2 in 0..r1 {
            let row2 = &a_u_unit[active_ineq[r2] * n_red..(active_ineq[r2] + 1) * n_red];
            let dot = (0..n_red).fold(0.0f64, |s, j| fmadd(row1[j], row2[j], s));
            g_mat[r1 * k + r2] = dot;
            g_mat[r2 * k + r1] = dot;
        }
    }
    if cholesky_lower(g_mat, k, l_a).is_err() {
        return None;
    }
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0f64;
    for i in 0..k {
        let d = l_a[i * k + i].abs();
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    if !min_d.is_finite() || min_d < min_d_abs || max_d <= 0.0 || (min_d / max_d) < min_ratio {
        return None;
    }
    inv_l.fill(0.0);
    let mut inv_r_fro2 = 0.0f64;
    for j in 0..k {
        let d_jj = 1.0 / l_a[j * k + j];
        inv_l[j * k + j] = d_jj;
        inv_r_fro2 = fmadd(d_jj, d_jj, inv_r_fro2);
        for i in (j + 1)..k {
            let mut s = 0.0f64;
            for c in j..i {
                s = fmadd(-l_a[i * k + c], inv_l[c * k + j], s);
            }
            let val = s / l_a[i * k + i];
            inv_l[i * k + j] = val;
            inv_r_fro2 = fmadd(val, val, inv_r_fro2);
        }
    }
    if !inv_r_fro2.is_finite() || inv_r_fro2 > max_inv_fro2 {
        return None;
    }
    Some(Tier1GramStats {
        min_d,
        max_d,
        inv_r_fro2,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_and_solve_tier1_gram(
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    active_ineq: &[usize],
    n_red: usize,
    p_eff: usize,
    min_ratio: f64,
    min_d_abs: f64,
    max_inv_fro2: f64,
    arena_f64: &mut AlignedVec<f64>,
    scratch_col: &mut Vec<f64>,
    out_f_lt: &mut Vec<f64>,
    out_g_lt: &mut Vec<f64>,
) -> Option<Tier1GramStats> {
    let k = active_ineq.len();
    let stats = factor_tier1_gram_only(
        a_u_unit,
        a_u_norms,
        active_ineq,
        n_red,
        min_ratio,
        min_d_abs,
        max_inv_fro2,
        arena_f64,
    )?;
    let l_a = &arena_f64.as_slice()[k * k..2 * k * k];

    out_g_lt.resize(k, 0.0);
    out_f_lt.resize(k * p_eff, 0.0);
    scratch_col.resize(k, 0.0);
    for i in 0..k {
        scratch_col[i] = 1.0 / l_a[i * k + i];
    }

    for i in 0..k {
        let idx_i = active_ineq[i];
        let mut g_i = -w_const_unit[idx_i];
        let wt_i = &w_th_unit[idx_i * p_eff..(idx_i + 1) * p_eff];
        for t in 0..p_eff {
            out_f_lt[i * p_eff + t] = -wt_i[t];
        }
        let l_row = &l_a[i * k..i * k + i];
        let (f_prev, f_cur) = out_f_lt.split_at_mut(i * p_eff);
        let f_i = &mut f_cur[..p_eff];
        for (j, &lij) in l_row.iter().enumerate() {
            g_i = fmadd(-lij, out_g_lt[j], g_i);
            let f_j = &f_prev[j * p_eff..(j + 1) * p_eff];
            for t in 0..p_eff {
                f_i[t] = fmadd(-lij, f_j[t], f_i[t]);
            }
        }
        let id = scratch_col[i];
        out_g_lt[i] = g_i * id;
        for v in f_i.iter_mut() {
            *v *= id;
        }
    }

    for i in (0..k).rev() {
        let mut g_i = out_g_lt[i];
        let (f_head, f_tail) = out_f_lt.split_at_mut((i + 1) * p_eff);
        let f_i = &mut f_head[i * p_eff..(i + 1) * p_eff];
        for j in (i + 1)..k {
            let lji = l_a[j * k + i];
            g_i = fmadd(-lji, out_g_lt[j], g_i);
            let f_j = &f_tail[(j - i - 1) * p_eff..(j - i) * p_eff];
            for t in 0..p_eff {
                f_i[t] = fmadd(-lji, f_j[t], f_i[t]);
            }
        }
        let id = scratch_col[i];
        out_g_lt[i] = g_i * id;
        for v in f_i.iter_mut() {
            *v *= id;
        }
    }
    Some(stats)
}

#[inline]
pub(crate) fn eff_whitening_cond_lh(prob: &NormalizedProblem<'_>) -> f64 {
    if is_h_red_diag(prob) {
        1.0
    } else {
        prob.cond_l_h.max(1.0)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn tier1_amp_and_input_scales_cond(
    prob: &NormalizedProblem<'_>,
    cond_lh: f64,
    whiten: Option<&WhitenErrorPrecomp>,
    w_input_scale: &[f64],
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    inv_r_fro2: f64,
) -> (f64, f64, f64, f64) {
    let k = active_ineq.len();
    let p_eff = prob.p_eff;
    let dim_fac = 16.0_f64.max((prob.n_red + p_eff) as f64);
    let k_f = k as f64;
    let k_sqrt = k_f.sqrt();
    let fro2 = inv_r_fro2.max(0.0);
    let (amp, amp_dual) = if let Some(w) = whiten.filter(|w| w.valid) {
        let c_w = w.c_w_eff;
        let base_eps = dim_fac * f64::EPSILON;
        let fro = fro2.sqrt();
        let a = c_w * (1.0 + k_sqrt * fro) + base_eps * k_sqrt * fro2;
        let dual_fro2_fac = k_f * w.eps_whiten_gram + w.eps_rhs + k_sqrt * base_eps;
        let ad = (c_w * (1.0 + k_sqrt * fro) + dual_fro2_fac * fro2).max(a);
        (a, ad)
    } else {
        let chol_metric = cond_lh * cond_lh * (1.0 + k_sqrt * fro2.sqrt());
        let a = dim_fac * f64::EPSILON * (chol_metric + k_sqrt * fro2);
        let ad = dim_fac * f64::EPSILON * (chol_metric + cond_lh * k_sqrt * fro2);
        (a, ad)
    };
    let mut w_act_sq = 0.0f64;
    let mut lam_sq = 0.0f64;
    let mut u_lam_contrib = 0.0f64;
    for r in 0..k {
        let wi = w_input_scale[active_ineq[r]];
        w_act_sq = fmadd(wi, wi, w_act_sq);
        let gl = g_lam_tilde[r];
        lam_sq = fmadd(gl, gl, lam_sq);
        let mut fl_r2 = 0.0f64;
        for t in 0..p_eff {
            let fl = f_lam_tilde[r * p_eff + t];
            fl_r2 = fmadd(fl, fl, fl_r2);
        }
        lam_sq += fl_r2;
        u_lam_contrib += gl.abs() + fl_r2.sqrt();
    }
    (
        amp,
        amp_dual,
        w_act_sq.sqrt() + lam_sq.sqrt() + 1e-30,
        u_lam_contrib,
    )
}

/// Compute componentwise Higham/Skeel per-row dual error bounds `out_err_lam[0..k]` for a
/// Tier-1 Cholesky or rank-1 active Gram factorization `G = L_A L_A^T` (`1 <= k <= 32`).
///
/// Uses exact `|G^{-1}| = |L_A^{-T} L_A^{-1}|`, block-sparse `|L_A||L_A^T| + |A_A||A_A^T|`
/// perturbations on diagonal Hessians (and `cond_lh^2` coupling floors on dense Hessians), and a
/// rigorous 2-term Neumann series + quadratic tail bound (`eta < 0.5`). Returns `Some(c_w)` on
/// success and fills `out_err_lam` and `out_lam_box`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tier1_comp_dual_err_with_cw_ws(
    h_red_is_diag: bool,
    cond_lh: f64,
    c_w_override: Option<f64>,
    a_u_unit: &[f64],
    w_input_scale: &[f64],
    active_ineq: &[usize],
    l_a: &[f64],
    precomputed_inv_l: Option<&[f64]>,
    f_lt: &[f64],
    g_lt: &[f64],
    n_red: usize,
    p_eff: usize,
    gen_scale: f64,
    out_err_lam: &mut Vec<f64>,
    out_lam_box: &mut Vec<f64>,
    inv_l_buf: &mut Vec<f64>,
    abs_ginv_buf: &mut Vec<f64>,
    eg_buf: &mut Vec<f64>,
) -> Option<f64> {
    let k = active_ineq.len();
    if k == 0 || l_a.len() < k * k {
        return None;
    }

    let mut inv_l_stack = [0.0f64; 64];
    let inv_l: &[f64] = if let Some(pre) = precomputed_inv_l {
        if pre.len() < k * k {
            return None;
        }
        &pre[..k * k]
    } else {
        let dst: &mut [f64] = if k <= 8 {
            &mut inv_l_stack[..k * k]
        } else {
            if inv_l_buf.len() < k * k {
                inv_l_buf.resize(k * k, 0.0);
            }
            &mut inv_l_buf[..k * k]
        };
        dst.fill(0.0);
        for j in 0..k {
            let diag = l_a[j * k + j];
            if !diag.is_finite() || diag.abs() <= 0.0 {
                return None;
            }
            dst[j * k + j] = 1.0 / diag;
            for i in (j + 1)..k {
                let mut s = 0.0f64;
                for c in j..i {
                    s = fmadd(-l_a[i * k + c], dst[c * k + j], s);
                }
                dst[i * k + j] = s / l_a[i * k + i];
            }
        }
        &*dst
    };

    let mut abs_ginv_stack = [0.0f64; 64];
    let abs_ginv: &mut [f64] = if k <= 8 {
        &mut abs_ginv_stack[..k * k]
    } else {
        if abs_ginv_buf.len() < k * k {
            abs_ginv_buf.resize(k * k, 0.0);
        }
        &mut abs_ginv_buf[..k * k]
    };
    let g_inv_eps = (2 * (k + 1)) as f64 * f64::EPSILON;
    for r in 0..k {
        for s in 0..=r {
            let mut sum = 0.0f64;
            let mut abs_sum = 0.0f64;
            for i in r..k {
                let lir = inv_l[i * k + r];
                let lis = inv_l[i * k + s];
                sum = fmadd(lir, lis, sum);
                abs_sum = fmadd(lir.abs(), lis.abs(), abs_sum);
            }
            let v = sum.abs() + g_inv_eps * abs_sum;
            if !v.is_finite() {
                return None;
            }
            abs_ginv[r * k + s] = v;
            abs_ginv[s * k + r] = v;
        }
    }

    let dim_fac = 16.0_f64.max((n_red + p_eff) as f64);
    let c_w = c_w_override.unwrap_or(dim_fac * f64::EPSILON * (cond_lh * cond_lh));
    let c_chol = ((3 * k + 8) as f64) * 0.5 * f64::EPSILON * gen_scale.max(1.0);
    let c_form = ((n_red + 6) as f64) * f64::EPSILON;

    let mut eg_stack = [0.0f64; 64];
    let mut aux_stack = [0.0f64; 4 * 64];
    let (e_g, eg_row_sum, r_vec, e0, eg_e0): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ) = if k <= 8 {
        let (a0, rest) = aux_stack[..4 * k].split_at_mut(k);
        let (a1, rest) = rest.split_at_mut(k);
        let (a2, a3) = rest.split_at_mut(k);
        (&mut eg_stack[..k * k], a0, a1, a2, a3)
    } else if k <= 64 {
        if eg_buf.len() < k * k {
            eg_buf.resize(k * k, 0.0);
        }
        let (a0, rest) = aux_stack[..4 * k].split_at_mut(k);
        let (a1, rest) = rest.split_at_mut(k);
        let (a2, a3) = rest.split_at_mut(k);
        (&mut eg_buf[..k * k], a0, a1, a2, a3)
    } else {
        let need = k * k + 4 * k;
        if eg_buf.len() < need {
            eg_buf.resize(need, 0.0);
        }
        let (eg_part, rest) = eg_buf[..need].split_at_mut(k * k);
        let (a0, rest) = rest.split_at_mut(k);
        let (a1, rest) = rest.split_at_mut(k);
        let (a2, a3) = rest.split_at_mut(k);
        (eg_part, a0, a1, a2, a3)
    };
    for s in 0..k {
        let row_s = &a_u_unit[active_ineq[s] * n_red..(active_ineq[s] + 1) * n_red];
        for q in 0..=s {
            let mut ll_abs = 0.0f64;
            for c in 0..=q {
                ll_abs = fmadd(l_a[s * k + c].abs(), l_a[q * k + c].abs(), ll_abs);
            }
            let eg_sq = if h_red_is_diag {
                let row_q = &a_u_unit[active_ineq[q] * n_red..(active_ineq[q] + 1) * n_red];
                let mut aa_abs = 0.0f64;
                for d in 0..n_red {
                    aa_abs = fmadd(row_s[d].abs(), row_q[d].abs(), aa_abs);
                }
                c_chol * ll_abs + c_form * aa_abs
            } else {
                c_chol * ll_abs + c_w
            };
            e_g[s * k + q] = eg_sq;
            e_g[q * k + s] = eg_sq;
        }
    }
    for s in 0..k {
        let mut rs = 0.0f64;
        for q in 0..k {
            rs += e_g[s * k + q];
        }
        eg_row_sum[s] = rs;
    }

    out_lam_box.resize(k, 0.0);
    for q in 0..k {
        let mut s = g_lt[q].abs();
        let row = &f_lt[q * p_eff..(q + 1) * p_eff];
        for &v in row {
            s += v.abs();
        }
        out_lam_box[q] = s;
    }

    for s in 0..k {
        let mut rs = c_w * w_input_scale[active_ineq[s]];
        for q in 0..k {
            rs = fmadd(e_g[s * k + q], out_lam_box[q], rs);
        }
        r_vec[s] = rs;
    }

    let mut e0_inf = 0.0f64;
    let mut eta = 0.0f64;
    for r in 0..k {
        let mut er = 0.0f64;
        let mut eta_r = 0.0f64;
        for s in 0..k {
            let ag = abs_ginv[r * k + s];
            er = fmadd(ag, r_vec[s], er);
            eta_r = fmadd(ag, eg_row_sum[s], eta_r);
        }
        e0[r] = er;
        e0_inf = e0_inf.max(er);
        eta = eta.max(eta_r);
    }
    if !eta.is_finite() || eta >= 0.5 || !e0_inf.is_finite() {
        return None;
    }
    let tail = (eta * eta / (1.0 - eta)) * e0_inf;

    for s in 0..k {
        let mut v = 0.0f64;
        for q in 0..k {
            v = fmadd(e_g[s * k + q], e0[q], v);
        }
        eg_e0[s] = v;
    }

    out_err_lam.resize(k, 0.0);
    for r in 0..k {
        let mut me0 = 0.0f64;
        for s in 0..k {
            me0 = fmadd(abs_ginv[r * k + s], eg_e0[s], me0);
        }
        let val = e0[r] + me0 + tail;
        if !val.is_finite() {
            return None;
        }
        out_err_lam[r] = val;
    }
    Some(c_w)
}

/// Compute per-coordinate primal error vector `out_err_u_tot[0..n_red]` and box magnitudes
/// `out_u_box_mag[0..n_red]` from componentwise active dual bounds `err_lam` (`k == 0` supported).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_tier1_comp_primal_err_with_cw(
    h_red_is_diag: bool,
    cond_lh: f64,
    c_w_override: Option<f64>,
    a_u_unit: &[f64],
    u_shift_mag: f64,
    active_ineq: &[usize],
    err_lam: &[f64],
    lam_box: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    n_red: usize,
    p_eff: usize,
    out_err_u_tot: &mut Vec<f64>,
    out_u_box_mag: &mut Vec<f64>,
) -> (f64, f64, f64) {
    let k = active_ineq.len();
    let dim_fac = 16.0_f64.max((n_red + p_eff) as f64);
    let (c_w, c_u_acc) = if let Some(cw) = c_w_override {
        (cw, ((k + p_eff + 8) as f64) * f64::EPSILON)
    } else {
        (
            dim_fac * f64::EPSILON * (cond_lh * cond_lh),
            ((k + p_eff + 8) as f64) * f64::EPSILON * cond_lh,
        )
    };
    let c_self = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;
    let c_u_dot = ((n_red + p_eff + 8) as f64) * f64::EPSILON;

    out_u_box_mag.resize(n_red, 0.0);
    out_err_u_tot.resize(n_red, 0.0);
    if k == 0 {
        out_u_box_mag.fill(0.0);
        out_err_u_tot.fill(0.0);
        return (c_w, c_self, 0.0);
    }

    let mut u_box_l2_sq = 0.0f64;
    for d in 0..n_red {
        let mut s = g_u[d].abs();
        let row = &f_u[d * p_eff..(d + 1) * p_eff];
        for &v in row {
            s += v.abs();
        }
        out_u_box_mag[d] = s;
        out_err_u_tot[d] = c_u_dot * s;
        u_box_l2_sq = fmadd(s, s, u_box_l2_sq);
    }
    for (r, &idx) in active_ineq.iter().enumerate() {
        let coef = err_lam[r] + c_u_acc * lam_box[r];
        let a_row = &a_u_unit[idx * n_red..(idx + 1) * n_red];
        for d in 0..n_red {
            out_err_u_tot[d] = fmadd(a_row[d].abs(), coef, out_err_u_tot[d]);
        }
    }
    let lam_box_l1: f64 = lam_box.iter().take(k).sum();
    let err_lam_l1: f64 = err_lam.iter().take(k).sum();
    let dense_u_err = if h_red_is_diag {
        0.0
    } else {
        c_w * (u_box_l2_sq.sqrt() + u_shift_mag + lam_box_l1 + err_lam_l1)
    };
    (c_w, c_self, dense_u_err)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tier1_dual_rows_unit(
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    p_eff: usize,
    amp_dual: f64,
    comp_err_lam: Option<&[f64]>,
    active_w_input_scale: f64,
    u_shift_mag: f64,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    row_raw_grad_norm: Option<&mut Vec<f64>>,
    row_kinds: &mut Vec<RowKind>,
) -> ConstRowOutcome {
    emit_tier1_dual_rows_unit_inner(
        active_ineq,
        f_lam_tilde,
        g_lam_tilde,
        p_eff,
        amp_dual,
        None,
        comp_err_lam,
        active_w_input_scale,
        u_shift_mag,
        a_rows,
        b_rhs,
        row_err_norm,
        row_raw_grad_norm,
        row_kinds,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_tier1_dual_rows_unit_inner(
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    p_eff: usize,
    amp_dual: f64,
    mgs_per_row: Option<(&[f64], &[f64], f64, f64)>,
    comp_err_lam: Option<&[f64]>,
    active_w_input_scale: f64,
    u_shift_mag: f64,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    mut row_raw_grad_norm: Option<&mut Vec<f64>>,
    row_kinds: &mut Vec<RowKind>,
) -> ConstRowOutcome {
    let k = active_ineq.len();
    let k_sqrt = (k as f64).sqrt();
    let box_guard = 1.0 + ((p_eff + 8) as f64) * 2.220446049250313e-16_f64;
    let dual_scale = active_w_input_scale + u_shift_mag;
    let self_fac = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;
    for r in 0..k {
        let mut norm2 = 0.0f64;
        let mut a_inf = 0.0f64;
        let mut a_l1 = 0.0f64;
        for t in 0..p_eff {
            let v = -f_lam_tilde[r * p_eff + t];
            norm2 = fmadd(v, v, norm2);
            let av = v.abs();
            a_inf = a_inf.max(av);
            a_l1 += av;
        }
        let b_val = g_lam_tilde[r];
        let norm = norm2.sqrt();
        let cancel_scale = a_inf.max(b_val.abs());
        let normwise_err = if let Some((row_rinv_l2, row_dual_base, d_fac_dw, fro)) = mgs_per_row {
            let ri = row_rinv_l2[r];
            row_dual_base[r]
                + d_fac_dw * (1.0 + k_sqrt * ri * fro) * dual_scale
                + self_fac * (norm + b_val.abs())
        } else {
            amp_dual * (norm + b_val.abs() + dual_scale)
        };
        let raw_err = if let Some(err_lam) = comp_err_lam {
            (err_lam[r] + self_fac * (norm + b_val.abs())).min(normwise_err)
        } else {
            normwise_err
        };
        if !b_val.is_finite() || !a_l1.is_finite() || !raw_err.is_finite() {
            return ConstRowOutcome::Ambiguous;
        }
        if b_val + (a_l1 + raw_err) * box_guard < 0.0 {
            return ConstRowOutcome::Infeasible(Some((r, b_val)));
        }
        if norm > 1e-14 * cancel_scale && norm > 0.0 {
            let inv = 1.0 / norm;
            for t in 0..p_eff {
                a_rows.push(-f_lam_tilde[r * p_eff + t] * inv);
            }
            b_rhs.push(b_val * inv);
            row_err_norm.push(raw_err * inv);
            if let Some(gn) = row_raw_grad_norm.as_deref_mut() {
                gn.push(norm);
            }
            row_kinds.push(RowKind::Dual(active_ineq[r] as u32));
        } else {
            let err = if comp_err_lam.is_some() {
                raw_err.max(1e-15 * cancel_scale)
            } else {
                raw_err.max(1e-15 * cancel_scale.max(dual_scale))
            };
            if b_val + err < 0.0 {
                return ConstRowOutcome::Infeasible(Some((r, b_val)));
            }
            if b_val - err <= 1e-9 {
                return ConstRowOutcome::Ambiguous;
            }
        }
    }
    ConstRowOutcome::Ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hw_fma_f64_kkt(a: f64, b: f64, c: f64) -> f64 {
    use std::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_tier1_u_law_avx2(
    a_u_unit: &[f64],
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    n_red: usize,
    p_eff: usize,
    out_f_u: &mut Vec<f64>,
    out_g_u: &mut Vec<f64>,
) -> (f64, f64) {
    use std::arch::x86_64::*;
    let k = active_ineq.len();
    let mut a_ptrs_stack = [core::ptr::null::<f64>(); 64];
    let mut a_ptrs_heap: Vec<*const f64> = Vec::new();
    let a_ptrs: &mut [*const f64] = if k <= 64 {
        &mut a_ptrs_stack[..k]
    } else {
        a_ptrs_heap.resize(k, core::ptr::null());
        &mut a_ptrs_heap[..]
    };
    let a_base = a_u_unit.as_ptr();
    for r in 0..k {
        *a_ptrs.get_unchecked_mut(r) = a_base.add(*active_ineq.get_unchecked(r) * n_red);
    }
    let out_f_ptr = out_f_u.as_mut_ptr();
    let out_g_ptr = out_g_u.as_mut_ptr();
    let gl_ptr = g_lam_tilde.as_ptr();

    if p_eff <= 12 {
        let stride = if p_eff <= 4 {
            4usize
        } else if p_eff <= 8 {
            8usize
        } else {
            12usize
        };
        let mut pack_stack = [0.0f64; 12 * 64];
        let mut pack_heap: Vec<f64> = Vec::new();
        let pack_buf: &mut [f64] = if k <= 64 {
            &mut pack_stack[..stride * k]
        } else {
            pack_heap.resize(stride * k, 0.0);
            &mut pack_heap[..]
        };
        for r in 0..k {
            let src = f_lam_tilde.as_ptr().add(r * p_eff);
            let dst = pack_buf.as_mut_ptr().add(r * stride);
            core::ptr::copy_nonoverlapping(src, dst, p_eff);
            for t in p_eff..stride {
                *dst.add(t) = 0.0;
            }
        }
        let active_tail = ((p_eff - 1) & 3) + 1;
        let m_arr: [u64; 4] = [
            u64::MAX,
            if active_tail >= 2 { u64::MAX } else { 0 },
            if active_tail >= 3 { u64::MAX } else { 0 },
            if active_tail >= 4 { u64::MAX } else { 0 },
        ];
        let tail_mask = _mm256_castsi256_pd(_mm256_loadu_si256(m_arr.as_ptr().cast()));
        let pack_ptr = pack_buf.as_ptr();
        let mut v_fro2 = _mm256_setzero_pd();
        let mut g_u_nrm2 = 0.0f64;
        let mut tmp = [0.0f64; 4];

        if stride == 4 {
            for j in 0..n_red {
                let mut acc0 = _mm256_setzero_pd();
                let mut g_acc = 0.0f64;
                for r in 0..k {
                    let neg_a = -*(*a_ptrs.get_unchecked(r)).add(j);
                    g_acc = hw_fma_f64_kkt(neg_a, *gl_ptr.add(r), g_acc);
                    let v_na = _mm256_set1_pd(neg_a);
                    acc0 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pack_ptr.add(r * 4)), acc0);
                }
                // Mask inactive pad lanes to exact +0.0 before squaring so (-Inf)*0.0 = NaN never leaks.
                acc0 = _mm256_and_pd(acc0, tail_mask);
                v_fro2 = _mm256_fmadd_pd(acc0, acc0, v_fro2);
                *out_g_ptr.add(j) = g_acc;
                g_u_nrm2 = hw_fma_f64_kkt(g_acc, g_acc, g_u_nrm2);
                let row_ptr = out_f_ptr.add(j * p_eff);
                if p_eff == 4 {
                    _mm256_storeu_pd(row_ptr, acc0);
                } else {
                    _mm256_storeu_pd(tmp.as_mut_ptr(), acc0);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), row_ptr, p_eff);
                }
            }
        } else if stride == 8 {
            let tail_n = p_eff - 4;
            for j in 0..n_red {
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut g_acc = 0.0f64;
                for r in 0..k {
                    let neg_a = -*(*a_ptrs.get_unchecked(r)).add(j);
                    g_acc = hw_fma_f64_kkt(neg_a, *gl_ptr.add(r), g_acc);
                    let v_na = _mm256_set1_pd(neg_a);
                    let pr = pack_ptr.add(r * 8);
                    acc0 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pr), acc0);
                    acc1 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pr.add(4)), acc1);
                }
                acc1 = _mm256_and_pd(acc1, tail_mask);
                v_fro2 = _mm256_fmadd_pd(acc0, acc0, v_fro2);
                v_fro2 = _mm256_fmadd_pd(acc1, acc1, v_fro2);
                *out_g_ptr.add(j) = g_acc;
                g_u_nrm2 = hw_fma_f64_kkt(g_acc, g_acc, g_u_nrm2);
                let row_ptr = out_f_ptr.add(j * p_eff);
                _mm256_storeu_pd(row_ptr, acc0);
                if tail_n == 4 {
                    _mm256_storeu_pd(row_ptr.add(4), acc1);
                } else {
                    _mm256_storeu_pd(tmp.as_mut_ptr(), acc1);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), row_ptr.add(4), tail_n);
                }
            }
        } else {
            let tail_n = p_eff - 8;
            for j in 0..n_red {
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut acc2 = _mm256_setzero_pd();
                let mut g_acc = 0.0f64;
                for r in 0..k {
                    let neg_a = -*(*a_ptrs.get_unchecked(r)).add(j);
                    g_acc = hw_fma_f64_kkt(neg_a, *gl_ptr.add(r), g_acc);
                    let v_na = _mm256_set1_pd(neg_a);
                    let pr = pack_ptr.add(r * 12);
                    acc0 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pr), acc0);
                    acc1 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pr.add(4)), acc1);
                    acc2 = _mm256_fmadd_pd(v_na, _mm256_loadu_pd(pr.add(8)), acc2);
                }
                acc2 = _mm256_and_pd(acc2, tail_mask);
                v_fro2 = _mm256_fmadd_pd(acc0, acc0, v_fro2);
                v_fro2 = _mm256_fmadd_pd(acc1, acc1, v_fro2);
                v_fro2 = _mm256_fmadd_pd(acc2, acc2, v_fro2);
                *out_g_ptr.add(j) = g_acc;
                g_u_nrm2 = hw_fma_f64_kkt(g_acc, g_acc, g_u_nrm2);
                let row_ptr = out_f_ptr.add(j * p_eff);
                _mm256_storeu_pd(row_ptr, acc0);
                _mm256_storeu_pd(row_ptr.add(4), acc1);
                if tail_n == 4 {
                    _mm256_storeu_pd(row_ptr.add(8), acc2);
                } else {
                    _mm256_storeu_pd(tmp.as_mut_ptr(), acc2);
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), row_ptr.add(8), tail_n);
                }
            }
        }
        let mut fro_arr = [0.0f64; 4];
        _mm256_storeu_pd(fro_arr.as_mut_ptr(), v_fro2);
        let f_u_fro2 = (fro_arr[0] + fro_arr[1]) + (fro_arr[2] + fro_arr[3]);
        return (f_u_fro2.sqrt(), (f_u_fro2 + g_u_nrm2).sqrt());
    }

    // Wide path (`p_eff >= 13`): outer `j` keeps `out_f_u[j, 0..p_eff]` L1-hot.
    let fl_base = f_lam_tilde.as_ptr();
    let mut v_fro2 = _mm256_setzero_pd();
    let mut fro2_tail = 0.0f64;
    let mut g_u_nrm2 = 0.0f64;
    let p4 = p_eff & !3;
    for j in 0..n_red {
        let row_ptr = out_f_ptr.add(j * p_eff);
        let mut t = 0usize;
        while t < p4 {
            _mm256_storeu_pd(row_ptr.add(t), _mm256_setzero_pd());
            t += 4;
        }
        while t < p_eff {
            *row_ptr.add(t) = 0.0;
            t += 1;
        }
        let mut g_acc = 0.0f64;
        for r in 0..k {
            let neg_a = -*(*a_ptrs.get_unchecked(r)).add(j);
            g_acc = hw_fma_f64_kkt(neg_a, *gl_ptr.add(r), g_acc);
            let v_na = _mm256_set1_pd(neg_a);
            let fl_r = fl_base.add(r * p_eff);
            let mut t = 0usize;
            while t < p4 {
                let cur = _mm256_loadu_pd(row_ptr.add(t));
                let flv = _mm256_loadu_pd(fl_r.add(t));
                _mm256_storeu_pd(row_ptr.add(t), _mm256_fmadd_pd(v_na, flv, cur));
                t += 4;
            }
            while t < p_eff {
                let cur = *row_ptr.add(t);
                *row_ptr.add(t) = hw_fma_f64_kkt(neg_a, *fl_r.add(t), cur);
                t += 1;
            }
        }
        *out_g_ptr.add(j) = g_acc;
        g_u_nrm2 = hw_fma_f64_kkt(g_acc, g_acc, g_u_nrm2);
        let mut t = 0usize;
        while t < p4 {
            let v = _mm256_loadu_pd(row_ptr.add(t));
            v_fro2 = _mm256_fmadd_pd(v, v, v_fro2);
            t += 4;
        }
        while t < p_eff {
            let v = *row_ptr.add(t);
            fro2_tail = hw_fma_f64_kkt(v, v, fro2_tail);
            t += 1;
        }
    }
    let mut fro_arr = [0.0f64; 4];
    _mm256_storeu_pd(fro_arr.as_mut_ptr(), v_fro2);
    let f_u_fro2 = ((fro_arr[0] + fro_arr[1]) + (fro_arr[2] + fro_arr[3])) + fro2_tail;
    (f_u_fro2.sqrt(), (f_u_fro2 + g_u_nrm2).sqrt())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_tier1_u_law_scalar(
    a_u_unit: &[f64],
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    n_red: usize,
    p_eff: usize,
    out_f_u: &mut Vec<f64>,
    out_g_u: &mut Vec<f64>,
) -> (f64, f64) {
    let k = active_ineq.len();
    out_f_u.resize(n_red * p_eff, 0.0);
    out_g_u.resize(n_red, 0.0);
    if k == 0 || n_red == 0 {
        out_f_u.fill(0.0);
        out_g_u.fill(0.0);
        return (0.0, 0.0);
    }
    let mut f_u_fro2 = 0.0f64;
    let mut g_u_nrm2 = 0.0f64;
    for j in 0..n_red {
        let out_row = &mut out_f_u[j * p_eff..(j + 1) * p_eff];
        out_row.fill(0.0);
        let mut g_acc = 0.0f64;
        for (r, &idx) in active_ineq.iter().enumerate() {
            let neg_a = -a_u_unit[idx * n_red + j];
            g_acc = fmadd(neg_a, g_lam_tilde[r], g_acc);
            let fl_row = &f_lam_tilde[r * p_eff..(r + 1) * p_eff];
            for t in 0..p_eff {
                out_row[t] = fmadd(neg_a, fl_row[t], out_row[t]);
            }
        }
        out_g_u[j] = g_acc;
        g_u_nrm2 = fmadd(g_acc, g_acc, g_u_nrm2);
        for &v in out_row.iter() {
            f_u_fro2 = fmadd(v, v, f_u_fro2);
        }
    }
    (f_u_fro2.sqrt(), (f_u_fro2 + g_u_nrm2).sqrt())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_tier1_u_law(
    a_u_unit: &[f64],
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    n_red: usize,
    p_eff: usize,
    out_f_u: &mut Vec<f64>,
    out_g_u: &mut Vec<f64>,
) -> (f64, f64) {
    let k = active_ineq.len();
    out_f_u.resize(n_red * p_eff, 0.0);
    out_g_u.resize(n_red, 0.0);
    if k == 0 || n_red == 0 {
        out_f_u.fill(0.0);
        out_g_u.fill(0.0);
        return (0.0, 0.0);
    }
    assert!(
        f_lam_tilde.len() >= k * p_eff && g_lam_tilde.len() >= k,
        "accumulate_tier1_u_law: dual slices too short"
    );
    for &idx in active_ineq {
        assert!(
            (idx + 1) * n_red <= a_u_unit.len(),
            "accumulate_tier1_u_law: active_ineq idx out of bounds"
        );
    }
    #[cfg(target_arch = "x86_64")]
    if p_eff > 0 && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma {
        // SAFETY: Runtime CPU check verified AVX2+FMA; all input/output slice bounds are
        // asserted above.
        return unsafe {
            accumulate_tier1_u_law_avx2(
                a_u_unit,
                active_ineq,
                f_lam_tilde,
                g_lam_tilde,
                n_red,
                p_eff,
                out_f_u,
                out_g_u,
            )
        };
    }
    accumulate_tier1_u_law_scalar(
        a_u_unit,
        active_ineq,
        f_lam_tilde,
        g_lam_tilde,
        n_red,
        p_eff,
        out_f_u,
        out_g_u,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn screen_inactive_box_f32_soa_avx2(
    pre: &ProblemKktPrecomp,
    f_u: &[f64],
    g_u: &[f64],
    is_active: &[bool],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    col2_ub: f64,
    g_u_ub: f64,
    a1_round_fac: f64,
    amp: f64,
    u_eff_mag: f64,
    p_sqrt: f64,
    box_pad: f64,
    box_tol: f64,
    post_err_eps: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    inactive_ids: &mut Vec<usize>,
) -> Option<u64> {
    use crate::kkt_precomp::f64_to_f32_nonneg_hi;
    use std::arch::x86_64::*;

    let m_pad8 = pre.m_pad8;
    if !pre.f32_soa_valid
        || n_red == 0
        || !(5..=16).contains(&p_eff)
        || m_pad8 < m_ineq
        || (m_pad8 & 7) != 0
        || is_active.len() < m_ineq
        || f_u.len() < n_red * p_eff
        || g_u.len() < n_red
        || pre.au_wt_aosoa8_f32.len() < m_pad8 * (n_red + p_eff)
        || pre.w_const_unit_f32.len() < m_pad8
        || pre.has_au_f32.len() < m_pad8
        || pre.w_th_norms_f32_hi.len() < m_pad8
        || pre.w_th_unit_l1_f32_hi.len() < m_pad8
        || pre.w_const_abs_f32_hi.len() < m_pad8
        || pre.w_input_scale_f32_hi.len() < m_pad8
        || !col2_ub.is_finite()
        || !g_u_ub.is_finite()
        || !a1_round_fac.is_finite()
        || !amp.is_finite()
        || amp < 0.0
        || !u_eff_mag.is_finite()
        || u_eff_mag < 0.0
    {
        return None;
    }

    let u64_half = 0.5 * f64::EPSILON;
    let u32_f64 = 0.5 * (f32::EPSILON as f64);
    let eta32_f64 = f32::MIN_POSITIVE as f64;
    let mu_n7 = ((n_red + 7) as f64) * u32_f64;
    let mu_n6 = ((n_red + 6) as f64) * u32_f64;
    let mu_p2 = ((p_eff + 2) as f64) * u32_f64;
    if mu_n7 >= 0.5 || mu_p2 >= 0.5 {
        return None;
    }
    let g32_n7 = mu_n7 / (1.0 - mu_n7);
    let g32_n6 = mu_n6 / (1.0 - mu_n6);
    let g32_p2 = mu_p2 / (1.0 - mu_p2);

    // Cast `g_u` and `f_u` to finite `f32` buffers (stack for `n_red <= 64`, `Vec` fallback).
    let mut gu_stack = [0.0f32; 64];
    let mut gu_heap = Vec::new();
    let gu32: &mut [f32] = if n_red <= 64 {
        &mut gu_stack[..n_red]
    } else {
        gu_heap.resize(n_red, 0.0);
        &mut gu_heap[..]
    };
    for j in 0..n_red {
        let vf = *g_u.get_unchecked(j) as f32;
        if !vf.is_finite() {
            return None;
        }
        *gu32.get_unchecked_mut(j) = vf;
    }

    let fu_len = n_red * p_eff;
    let mut fu_stack = [0.0f32; 16 * 64];
    let mut fu_heap = Vec::new();
    let fu32: &mut [f32] = if fu_len <= fu_stack.len() {
        &mut fu_stack[..fu_len]
    } else {
        fu_heap.resize(fu_len, 0.0);
        &mut fu_heap[..]
    };
    for idx in 0..fu_len {
        let vf = *f_u.get_unchecked(idx) as f32;
        if !vf.is_finite() {
            return None;
        }
        *fu32.get_unchecked_mut(idx) = vf;
    }

    let pad_c = 1.0 + 32.0 * u32_f64;
    let grow_32 = f64_to_f32_nonneg_hi(1.0 + 16.0 * u32_f64);
    let shrink_32 = 1.0f32 - 8.0f32 * f32::EPSILON;
    let one_m_2u32 = 1.0f32 - f32::EPSILON;
    let box_pad_hi = f64_to_f32_nonneg_hi(box_pad);
    let box_tol_hi = f64_to_f32_nonneg_hi(box_tol);
    let gu_ub_hi = f64_to_f32_nonneg_hi(g_u_ub);
    let col2_ub_hi = f64_to_f32_nonneg_hi(col2_ub * a1_round_fac);
    let u_mag_hi = f64_to_f32_nonneg_hi(u_eff_mag);
    let amp_hi = f64_to_f32_nonneg_hi((amp + post_err_eps) * pad_c);
    let zero_fac_hi = f64_to_f32_nonneg_hi(1.1e-14 * p_sqrt * pad_c);
    let c_eb_wc_hi = f64_to_f32_nonneg_hi(2.0 * u32_f64 * pad_c);
    let c_eb_au_hi = f64_to_f32_nonneg_hi(g32_n7 * g_u_ub * pad_c);
    let c_eb_sub_hi =
        f64_to_f32_nonneg_hi(((2 * n_red + 6) as f64) * eta32_f64 * (1.0 + g_u_ub) * pad_c);
    let c_s1_sub_hi = f64_to_f32_nonneg_hi(4.0 * eta32_f64);
    let c_a1_p2_hi = f64_to_f32_nonneg_hi((1.0 + g32_p2) * pad_c);
    let c_a1_wt_hi = f64_to_f32_nonneg_hi(u32_f64 * pad_c);
    let c_a1_au_hi = f64_to_f32_nonneg_hi(g32_n6 * col2_ub * pad_c);
    let c_a1_sub_hi = f64_to_f32_nonneg_hi(
        ((2 * n_red + 6) as f64) * eta32_f64 * ((p_eff as f64) + col2_ub) * pad_c,
    );

    if !(grow_32.is_finite()
        && shrink_32.is_finite()
        && shrink_32 > 0.0
        && box_pad_hi.is_finite()
        && box_tol_hi.is_finite()
        && gu_ub_hi.is_finite()
        && col2_ub_hi.is_finite()
        && u_mag_hi.is_finite()
        && amp_hi.is_finite()
        && zero_fac_hi.is_finite()
        && c_eb_wc_hi.is_finite()
        && c_eb_au_hi.is_finite()
        && c_eb_sub_hi.is_finite()
        && c_s1_sub_hi.is_finite()
        && c_a1_p2_hi.is_finite()
        && c_a1_wt_hi.is_finite()
        && c_a1_au_hi.is_finite()
        && c_a1_sub_hi.is_finite())
    {
        return None;
    }

    let (has_comp_f32, comp_cw_hi, comp_au_hi, comp_cs_hi) = if let Some(ce) = comp {
        if ce.err_u_tot.len() == n_red {
            let mut s2 = 0.0f64;
            for j in 0..n_red {
                let e = *ce.err_u_tot.get_unchecked(j);
                s2 = hw_fma_f64_kkt(e, e, s2);
            }
            let err_u_l2 = s2.sqrt() * (1.0 + higham_gamma_kkt(n_red + 4));
            let cw = f64_to_f32_nonneg_hi(ce.c_w * pad_c);
            let au =
                f64_to_f32_nonneg_hi(((1.0 + 4.0 * u64_half) * err_u_l2 + ce.dense_u_err) * pad_c);
            let cs = f64_to_f32_nonneg_hi((ce.c_self.max(amp) + post_err_eps) * pad_c);
            if cw.is_finite() && au.is_finite() && cs.is_finite() {
                (true, cw, au, cs)
            } else {
                (false, 0.0, 0.0, 0.0)
            }
        } else {
            (false, 0.0, 0.0, 0.0)
        }
    } else {
        (false, 0.0, 0.0, 0.0)
    };

    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_abs_mask = _mm256_set1_ps(f32::from_bits(0x7fff_ffff));
    let v_grow = _mm256_set1_ps(grow_32);
    let v_shrink = _mm256_set1_ps(shrink_32);
    let v_one_m_2u32 = _mm256_set1_ps(one_m_2u32);
    let v_box_pad_hi = _mm256_set1_ps(box_pad_hi);
    let v_box_tol_hi = _mm256_set1_ps(box_tol_hi);
    let v_gu_ub_hi = _mm256_set1_ps(gu_ub_hi);
    let v_col2_ub_hi = _mm256_set1_ps(col2_ub_hi);
    let v_umag_hi = _mm256_set1_ps(u_mag_hi);
    let v_amp_hi = _mm256_set1_ps(amp_hi);
    let v_zero_fac_hi = _mm256_set1_ps(zero_fac_hi);
    let v_c_eb_wc_hi = _mm256_set1_ps(c_eb_wc_hi);
    let v_c_eb_au_hi = _mm256_set1_ps(c_eb_au_hi);
    let v_c_eb_sub_hi = _mm256_set1_ps(c_eb_sub_hi);
    let v_c_s1_sub_hi = _mm256_set1_ps(c_s1_sub_hi);
    let v_c_a1_p2_hi = _mm256_set1_ps(c_a1_p2_hi);
    let v_c_a1_wt_hi = _mm256_set1_ps(c_a1_wt_hi);
    let v_c_a1_au_hi = _mm256_set1_ps(c_a1_au_hi);
    let v_c_a1_sub_hi = _mm256_set1_ps(c_a1_sub_hi);
    let v_comp_cw_hi = _mm256_set1_ps(comp_cw_hi);
    let v_comp_au_hi = _mm256_set1_ps(comp_au_hi);
    let v_comp_cs_hi = _mm256_set1_ps(comp_cs_hi);

    let aosoa_ptr = pre.au_wt_aosoa8_f32.as_ptr();
    let tile_stride = (n_red + p_eff) * 8;
    let wc_ptr = pre.w_const_unit_f32.as_ptr();
    let has_ptr = pre.has_au_f32.as_ptr();
    let wtn_ptr = pre.w_th_norms_f32_hi.as_ptr();
    let wtl1_ptr = pre.w_th_unit_l1_f32_hi.as_ptr();
    let wca_ptr = pre.w_const_abs_f32_hi.as_ptr();
    let win_ptr = pre.w_input_scale_f32_hi.as_ptr();
    let gu32_ptr = gu32.as_ptr();
    let fu32_ptr = fu32.as_ptr();

    macro_rules! eval_screen_mask {
        ($v_b_check:expr, $v_b_lo:expr, $v_b_abs_hi:expr, $v_a1_hi:expr, $v_has:expr, $v_wtn:expr, $v_wca:expr, $v_win:expr) => {{
            let v_a1_b_one = _mm256_add_ps(_mm256_add_ps($v_a1_hi, $v_b_abs_hi), v_one);
            let v_enorm = _mm256_mul_ps(v_amp_hi, _mm256_fmadd_ps($v_has, v_umag_hi, v_a1_b_one));
            let v_ebase = if has_comp_f32 {
                let v_ecomp = _mm256_fmadd_ps(
                    v_comp_cw_hi,
                    $v_win,
                    _mm256_fmadd_ps(
                        $v_has,
                        v_comp_au_hi,
                        _mm256_mul_ps(v_comp_cs_hi, v_a1_b_one),
                    ),
                );
                _mm256_min_ps(v_ecomp, v_enorm)
            } else {
                v_enorm
            };
            let v_cancel = _mm256_max_ps(
                _mm256_max_ps(
                    _mm256_max_ps(_mm256_mul_ps($v_has, v_umag_hi), $v_wtn),
                    _mm256_max_ps($v_wca, $v_a1_hi),
                ),
                v_one,
            );
            let v_ekkt = _mm256_max_ps(v_ebase, _mm256_mul_ps(v_zero_fac_hi, v_cancel));
            let v_rhs = _mm256_mul_ps(
                _mm256_add_ps(
                    _mm256_fmadd_ps(v_box_pad_hi, $v_a1_hi, v_ekkt),
                    v_box_tol_hi,
                ),
                v_grow,
            );
            let v_ok = _mm256_and_ps(
                _mm256_and_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>($v_has, v_zero),
                    _mm256_cmp_ps::<_CMP_GT_OQ>($v_b_lo, v_zero),
                ),
                _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps($v_b_check, $v_b_check), v_zero),
                        _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_sub_ps(v_rhs, v_rhs), v_zero),
                    ),
                    _mm256_cmp_ps::<_CMP_GT_OQ>($v_b_lo, v_rhs),
                ),
            );
            _mm256_movemask_ps(v_ok) as u32
        }};
    }

    macro_rules! pass_b_cols {
        ($au_ptr:expr, $wt_ptr:expr, $t0:expr, $v_al1:ident; $($idx:tt : $reg:ident),+) => {{
            $(let mut $reg = _mm256_setzero_ps();)+
            for j in 0..n_red {
                let va = _mm256_loadu_ps($au_ptr.add(j * 8));
                let fu_j = fu32_ptr.add(j * p_eff + $t0);
                $($reg = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*fu_j.add($idx)), $reg);)+
            }
            $(
                let wt_t = _mm256_loadu_ps($wt_ptr.add(($t0 + $idx) * 8));
                let at_t = _mm256_sub_ps($reg, wt_t);
                $v_al1 = _mm256_add_ps($v_al1, _mm256_and_ps(at_t, v_abs_mask));
            )+
        }};
    }

    let mut n_skipped = 0u64;
    let mut i = 0usize;
    while i < m_ineq {
        let mut inact_m = 0u32;
        let rem_rows = (m_ineq - i).min(8);
        for l in 0..rem_rows {
            if !*is_active.get_unchecked(i + l) {
                inact_m |= 1u32 << l;
            }
        }
        if inact_m == 0 {
            i += 8;
            continue;
        }

        let v_wc = _mm256_loadu_ps(wc_ptr.add(i));
        let v_has = _mm256_loadu_ps(has_ptr.add(i));
        let v_wtn = _mm256_loadu_ps(wtn_ptr.add(i));
        let v_wtl1 = _mm256_loadu_ps(wtl1_ptr.add(i));
        let v_wca = _mm256_loadu_ps(wca_ptr.add(i));
        let v_win = _mm256_loadu_ps(win_ptr.add(i));

        // Stage 1 (0 `a_u` reads): coarse Cauchy-Schwarz `w_c - g_u_ub` skip.
        let v_a1_coarse = _mm256_mul_ps(_mm256_fmadd_ps(v_has, v_col2_ub_hi, v_wtl1), v_grow);
        let v_wc_lo = _mm256_sub_ps(_mm256_mul_ps(v_wc, v_one_m_2u32), v_c_s1_sub_hi);
        let v_b1_lo = _mm256_mul_ps(
            _mm256_sub_ps(
                _mm256_sub_ps(v_wc_lo, _mm256_mul_ps(v_has, v_gu_ub_hi)),
                v_c_s1_sub_hi,
            ),
            v_shrink,
        );
        let v_b1_abs_hi = _mm256_mul_ps(_mm256_fmadd_ps(v_has, v_gu_ub_hi, v_wca), v_grow);
        let pass1_m = eval_screen_mask!(
            v_wc,
            v_b1_lo,
            v_b1_abs_hi,
            v_a1_coarse,
            v_has,
            v_wtn,
            v_wca,
            v_win
        );
        n_skipped += (inact_m & pass1_m).count_ones() as u64;
        let mut rem = inact_m & !pass1_m;
        if rem == 0 {
            i += 8;
            continue;
        }

        // Pass A (Stage 1.5 — `n_red` FMAs, 0 `F_u`/`w_th` reads): exact `f32` `dot_gu`.
        let blk_ptr = aosoa_ptr.add((i >> 3) * tile_stride);
        let au_ptr = blk_ptr;
        let wt_ptr = blk_ptr.add(n_red * 8);
        let mut v_dot_gu = _mm256_setzero_ps();
        for j in 0..n_red {
            let va = _mm256_loadu_ps(au_ptr.add(j * 8));
            v_dot_gu = _mm256_fmadd_ps(va, _mm256_broadcast_ss(&*gu32_ptr.add(j)), v_dot_gu);
        }
        let v_b = _mm256_sub_ps(v_wc, v_dot_gu);
        let v_eb_hi = _mm256_mul_ps(
            _mm256_fmadd_ps(
                v_wca,
                v_c_eb_wc_hi,
                _mm256_fmadd_ps(v_has, v_c_eb_au_hi, v_c_eb_sub_hi),
            ),
            v_grow,
        );
        let v_b_lo = _mm256_mul_ps(
            _mm256_sub_ps(_mm256_mul_ps(v_b, v_one_m_2u32), v_eb_hi),
            v_shrink,
        );
        let v_b_abs_hi = _mm256_mul_ps(_mm256_add_ps(v_b, v_eb_hi), v_grow);
        let pass_a_m = eval_screen_mask!(
            v_b,
            v_b_lo,
            v_b_abs_hi,
            v_a1_coarse,
            v_has,
            v_wtn,
            v_wca,
            v_win
        );
        n_skipped += (rem & pass_a_m).count_ones() as u64;
        rem &= !pass_a_m;
        if rem == 0 {
            i += 8;
            continue;
        }

        // Pass B (Stage 2.5 — exact `f32` `||A_u * F_u - w_th||_1`, zero spills).
        // Reuses L1-hot `au_ptr[0..n_red*8]` and streams adjacent `wt_ptr[0..p_eff*8]`.
        let mut v_al1 = _mm256_setzero_ps();
        match p_eff {
            5 => pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4),
            6 => pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5),
            7 => pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6),
            8 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7)
            }
            9 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7, 8:d8)
            }
            10 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7, 8:d8, 9:d9);
            }
            11 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7, 8:d8, 9:d9, 10:d10);
            }
            12 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7, 8:d8, 9:d9, 10:d10, 11:d11);
            }
            13 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7);
                pass_b_cols!(au_ptr, wt_ptr, 8, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4);
            }
            14 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7);
                pass_b_cols!(au_ptr, wt_ptr, 8, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5);
            }
            15 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7);
                pass_b_cols!(au_ptr, wt_ptr, 8, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6);
            }
            16 => {
                pass_b_cols!(au_ptr, wt_ptr, 0, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7);
                pass_b_cols!(au_ptr, wt_ptr, 8, v_al1; 0:d0, 1:d1, 2:d2, 3:d3, 4:d4, 5:d5, 6:d6, 7:d7);
            }
            _ => unreachable!(),
        }
        let v_a1_b = _mm256_mul_ps(
            _mm256_fmadd_ps(
                v_c_a1_p2_hi,
                v_al1,
                _mm256_fmadd_ps(
                    v_c_a1_wt_hi,
                    v_wtl1,
                    _mm256_fmadd_ps(v_has, v_c_a1_au_hi, v_c_a1_sub_hi),
                ),
            ),
            v_grow,
        );
        let pass_b_m =
            eval_screen_mask!(v_b, v_b_lo, v_b_abs_hi, v_a1_b, v_has, v_wtn, v_wca, v_win);
        n_skipped += (rem & pass_b_m).count_ones() as u64;
        rem &= !pass_b_m;
        while rem != 0 {
            let l = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            inactive_ids.push(i + l);
        }
        i += 8;
    }
    Some(n_skipped)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_tier1_inactive_rows_unit(
    pre: &ProblemKktPrecomp,
    f_u: &[f64],
    g_u: &[f64],
    is_active: &[bool],
    m_ineq: usize,
    n_red: usize,
    p_eff: usize,
    amp: f64,
    u_eff_mag: f64,
    comp: Option<ComponentwiseRowErr<'_>>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    mut row_raw_grad_norm: Option<&mut Vec<f64>>,
    row_kinds: &mut Vec<RowKind>,
    inactive_ids: &mut Vec<usize>,
) -> ConstRowOutcome {
    let a_u_unit = &pre.a_u_unit;
    let w_const_unit = &pre.w_const_unit;
    let w_th_unit = &pre.w_th_unit;
    let w_th_norms = &pre.w_th_norms;
    let w_th_unit_l1 = &pre.w_th_unit_l1;
    let a_u_norms = &pre.a_u_norms;
    let start_row = b_rhs.len();
    let use_box_filter = m_ineq > 64
        && p_eff >= 3
        && n_red > 0
        && w_th_unit_l1.len() == m_ineq
        && w_th_norms.len() == m_ineq
        && amp.is_finite()
        && amp >= 0.0
        && u_eff_mag.is_finite()
        && u_eff_mag >= 0.0;

    let all_nonzero_finite = if use_box_filter {
        let a1_round_fac = 1.0 + higham_gamma_kkt(2 * n_red + p_eff + 16);
        let b_round_fac = higham_gamma_kkt(n_red + 4);
        let p_sqrt = (p_eff as f64).sqrt();
        let box_pad = 1.0 + 2e-6;
        let box_tol = 1e-9;
        let post_err_eps = ((n_red + p_eff + 8) as f64) * f64::EPSILON;

        // Precompute O(n*p) column-norm bounds ONLY when Stage 1 (O(1) pre-filter) or Stage 2
        // (wide pre-AXPY skip) will run (`p_eff >= 9 || m_ineq >= 128`); otherwise
        // `col2_ub = inf` skips Stage 1/2 in 0 ns while Stage 3 exact-`||a_raw||_1` filters in SIMD.
        let (col2_ub, g_u_ub) = if p_eff >= 9 || m_ineq >= 128 {
            let mut col2_stack = [0.0f64; 32];
            let mut col2_heap = Vec::new();
            let col_sq: &mut [f64] = if p_eff <= 32 {
                &mut col2_stack[..p_eff]
            } else {
                col2_heap.resize(p_eff, 0.0);
                &mut col2_heap[..]
            };
            for j in 0..n_red {
                let frow = &f_u[j * p_eff..(j + 1) * p_eff];
                for t in 0..p_eff {
                    let v = frow[t];
                    col_sq[t] = fmadd(v, v, col_sq[t]);
                }
            }
            let f_u_col2sum: f64 = col_sq.iter().map(|&s| s.sqrt()).sum();
            let g_u_l2 = overflow_safe_l2(g_u);
            let au_nrm2_fac = 1.0 + higham_gamma_kkt(2 * n_red + 16);
            let c2 = f_u_col2sum * au_nrm2_fac;
            let gu = g_u_l2 * au_nrm2_fac;
            if c2.is_finite()
                && gu.is_finite()
                && a1_round_fac.is_finite()
                && b_round_fac.is_finite()
            {
                (c2, gu)
            } else {
                (f64::INFINITY, f64::INFINITY)
            }
        } else {
            (f64::INFINITY, f64::INFINITY)
        };

        inactive_ids.clear();
        inactive_ids.reserve(m_ineq);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut f32_screen_skips: Option<u64> = None;
        #[cfg(target_arch = "x86_64")]
        if pre.f32_soa_valid
            && m_ineq >= 128
            && (5..=16).contains(&p_eff)
            && col2_ub.is_finite()
            && g_u_ub.is_finite()
            && empqp_core::cpu::CpuTier::active() >= empqp_core::cpu::CpuTier::Avx2Fma
        {
            // SAFETY: Runtime CPU check verified AVX2+FMA and all SoA slice bounds are checked
            // inside `screen_inactive_box_f32_soa_avx2`.
            f32_screen_skips = unsafe {
                screen_inactive_box_f32_soa_avx2(
                    pre,
                    f_u,
                    g_u,
                    is_active,
                    m_ineq,
                    n_red,
                    p_eff,
                    col2_ub,
                    g_u_ub,
                    a1_round_fac,
                    amp,
                    u_eff_mag,
                    p_sqrt,
                    box_pad,
                    box_tol,
                    post_err_eps,
                    comp,
                    inactive_ids,
                )
            };
        }

        let mut n_o1_skipped = 0u64;
        if let Some(sk) = f32_screen_skips {
            n_o1_skipped = sk;
        } else if col2_ub.is_finite() && g_u_ub.is_finite() {
            // Stage 1: O(1) Cauchy-Schwarz filter (0 `a_u_unit` memory reads!) folded into the
            // existing `is_active` compaction pass.
            for (i, &act) in is_active.iter().enumerate().take(m_ineq) {
                if act {
                    continue;
                }
                let wci = w_const_unit[i];
                let wt_l1 = w_th_unit_l1[i];
                let b_raw_lo = wci - g_u_ub;
                // 2-cycle fast reject: `u_a1_coarse >= col2_ub + wt_l1`, `box_pad >= 1`, `e_coarse_ub >= 0`.
                if b_raw_lo <= col2_ub + wt_l1 {
                    inactive_ids.push(i);
                    continue;
                }
                let au_nrm = a_u_norms[i];
                let wt_nrm = w_th_norms[i];
                if au_nrm > 0.0
                    && au_nrm.is_finite()
                    && wci.is_finite()
                    && wt_l1.is_finite()
                    && wt_nrm.is_finite()
                {
                    let u_a1_coarse = (col2_ub + wt_l1) * a1_round_fac;
                    let b_abs_max = wci.abs() + g_u_ub;
                    let b_round_coarse = b_round_fac * b_abs_max;
                    let raw_err_coarse =
                        amp * (u_eff_mag + u_a1_coarse + b_abs_max + b_round_coarse);
                    let cancel_coarse = u_eff_mag
                        .max(wt_nrm)
                        .max(wci.abs())
                        .max(u_a1_coarse)
                        .max(1.0);
                    let e_coarse_ub =
                        raw_err_coarse.max(1.1e-14 * p_sqrt * cancel_coarse) + b_round_coarse;
                    if b_raw_lo.is_finite()
                        && u_a1_coarse.is_finite()
                        && e_coarse_ub.is_finite()
                        && b_raw_lo - box_pad * u_a1_coarse - e_coarse_ub > box_tol
                    {
                        n_o1_skipped += 1;
                        continue;
                    }
                }
                inactive_ids.push(i);
            }
        } else {
            for (i, &act) in is_active.iter().enumerate().take(m_ineq) {
                if !act {
                    inactive_ids.push(i);
                }
            }
        }

        let bf = BoxFilterParams {
            w_th_unit_l1,
            w_th_norms,
            col2_ub,
            g_u_ub,
            a1_round_fac,
            b_round_fac,
            p_sqrt,
            box_pad,
            box_tol,
            post_err_eps,
        };
        let bf_opt = if n_o1_skipped > 0
            || inactive_ids.len() > 64
            || (p_eff >= 9 && inactive_ids.len() >= 32)
        {
            Some(&bf)
        } else {
            None
        };
        match build_kkt_rows_f64_batch_opts(
            a_u_unit,
            w_const_unit,
            w_th_unit,
            a_u_norms,
            f_u,
            g_u,
            None,
            inactive_ids,
            m_ineq,
            n_red,
            p_eff,
            amp,
            u_eff_mag,
            KktRowOutOpts {
                comp,
                box_filter: bf_opt,
                raw_grad_norm: row_raw_grad_norm.as_deref_mut(),
            },
            a_rows,
            b_rhs,
            row_err_norm,
        ) {
            KktBatchOutcome::Ok {
                all_nonzero_finite,
                skipped,
            } => {
                crate::prof::add_prof_t1_box_skips(n_o1_skipped + skipped);
                all_nonzero_finite
            }
            KktBatchOutcome::BoxInfeasible {
                row_idx,
                box_hi,
                skipped,
            } => {
                crate::prof::add_prof_t1_box_skips(n_o1_skipped + skipped);
                return ConstRowOutcome::Infeasible(Some((row_idx, box_hi)));
            }
        }
    } else {
        match build_kkt_rows_f64_batch_opts(
            a_u_unit,
            w_const_unit,
            w_th_unit,
            a_u_norms,
            f_u,
            g_u,
            Some(is_active),
            inactive_ids,
            m_ineq,
            n_red,
            p_eff,
            amp,
            u_eff_mag,
            KktRowOutOpts {
                comp,
                box_filter: None,
                raw_grad_norm: row_raw_grad_norm.as_deref_mut(),
            },
            a_rows,
            b_rhs,
            row_err_norm,
        ) {
            KktBatchOutcome::Ok {
                all_nonzero_finite, ..
            } => all_nonzero_finite,
            KktBatchOutcome::BoxInfeasible { .. } => unreachable!(),
        }
    };
    if all_nonzero_finite && p_eff > 0 {
        row_kinds.reserve(inactive_ids.len());
        for &idx in inactive_ids.iter() {
            row_kinds.push(RowKind::Inactive(idx as u32));
        }
        return ConstRowOutcome::Ok;
    }
    let p_sqrt = (p_eff as f64).sqrt();
    let mut dst = start_row;
    for (off, &idx) in inactive_ids.iter().enumerate() {
        let src = start_row + off;
        let is_zero = p_eff == 0
            || (a_rows[src * p_eff] == 0.0
                && a_rows[src * p_eff..(src + 1) * p_eff]
                    .iter()
                    .all(|&v| v == 0.0));
        if is_zero {
            let u_row_ub = if let Some(ce) = comp {
                let au_row = &a_u_unit[idx * n_red..(idx + 1) * n_red];
                (0..n_red).fold(0.0f64, |s, d| fmadd(au_row[d].abs(), ce.u_box_mag[d], s))
            } else {
                let au_nrm = if a_u_norms[idx] > 0.0 { 1.0 } else { 0.0 };
                au_nrm * u_eff_mag
            };
            let cancel_ub = u_row_ub
                .max(w_th_norms[idx])
                .max(w_const_unit[idx].abs())
                .max(1.0);
            let err = row_err_norm[src].max(1.1e-14 * p_sqrt * cancel_ub);
            let b_val = b_rhs[src];
            if !b_val.is_finite() || !err.is_finite() {
                return ConstRowOutcome::Ambiguous;
            }
            if b_val + err < 0.0 {
                return ConstRowOutcome::Infeasible(Some((idx, b_val + err)));
            }
            if b_val - err <= 1e-9 {
                return ConstRowOutcome::Ambiguous;
            }
            continue;
        }
        if dst != src {
            a_rows.copy_within(src * p_eff..(src + 1) * p_eff, dst * p_eff);
            b_rhs[dst] = b_rhs[src];
            row_err_norm[dst] = row_err_norm[src];
            if let Some(gn) = row_raw_grad_norm.as_deref_mut() {
                gn[dst] = gn[src];
            }
        }
        row_kinds.push(RowKind::Inactive(idx as u32));
        dst += 1;
    }
    a_rows.truncate(dst * p_eff);
    b_rhs.truncate(dst);
    row_err_norm.truncate(dst);
    if let Some(gn) = row_raw_grad_norm {
        gn.truncate(dst);
    }
    ConstRowOutcome::Ok
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn materialize_tier1_laws_into(
    prob: &NormalizedProblem<'_>,
    a_u_norms: &[f64],
    inv_lh_diag: &[f64],
    h_red_is_diag: bool,
    active_ineq: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    scratch_z_col: &mut Vec<f64>,
    need_primal_law: bool,
    out_f_z_red: &mut Vec<f64>,
    out_g_z_red: &mut Vec<f64>,
    out_f_lam: &mut Vec<f64>,
    out_g_lam: &mut Vec<f64>,
) {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let k = active_ineq.len();

    out_f_lam.resize(k * p_eff, 0.0);
    out_g_lam.resize(k, 0.0);
    for r in 0..k {
        let inv_s = 1.0 / a_u_norms[active_ineq[r]];
        out_g_lam[r] = g_lam_tilde[r] * inv_s;
        for t in 0..p_eff {
            out_f_lam[r * p_eff + t] = f_lam_tilde[r * p_eff + t] * inv_s;
        }
    }
    if !need_primal_law {
        out_f_z_red.clear();
        out_g_z_red.clear();
        return;
    }

    let l_h = prob.l_h.as_deref().expect("l_h present in Tier-1");
    let u_shift_c = prob
        .u_shift_c
        .as_deref()
        .expect("u_shift_c present in Tier-1");
    let u_shift_th = prob
        .u_shift_th
        .as_deref()
        .expect("u_shift_th present in Tier-1");

    out_g_z_red.resize(n_red, 0.0);
    out_f_z_red.resize(n_red * p_eff, 0.0);
    if h_red_is_diag && inv_lh_diag.len() == n_red {
        for i in 0..n_red {
            let inv_d = inv_lh_diag[i];
            out_g_z_red[i] = (g_u[i] + u_shift_c[i]) * inv_d;
            let src_f = &f_u[i * p_eff..(i + 1) * p_eff];
            let src_s = &u_shift_th[i * p_eff..(i + 1) * p_eff];
            let dst_f = &mut out_f_z_red[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                dst_f[t] = (src_f[t] + src_s[t]) * inv_d;
            }
        }
        return;
    }
    if inv_lh_diag.len() == n_red {
        for i in (0..n_red).rev() {
            let mut g_i = g_u[i] + u_shift_c[i];
            let (fz_head, fz_tail) = out_f_z_red.split_at_mut((i + 1) * p_eff);
            let fz_i = &mut fz_head[i * p_eff..(i + 1) * p_eff];
            for t in 0..p_eff {
                fz_i[t] = f_u[i * p_eff + t] + u_shift_th[i * p_eff + t];
            }
            for j in (i + 1)..n_red {
                let lji = l_h[j * n_red + i];
                if lji == 0.0 {
                    continue;
                }
                g_i = fmadd(-lji, out_g_z_red[j], g_i);
                let fz_j = &fz_tail[(j - i - 1) * p_eff..(j - i) * p_eff];
                for t in 0..p_eff {
                    fz_i[t] = fmadd(-lji, fz_j[t], fz_i[t]);
                }
            }
            let inv_d = inv_lh_diag[i];
            out_g_z_red[i] = g_i * inv_d;
            for v in fz_i.iter_mut() {
                *v *= inv_d;
            }
        }
        return;
    }

    for j in 0..n_red {
        out_g_z_red[j] = g_u[j] + u_shift_c[j];
    }
    solve_upper_from_lower_t_in_place(l_h, n_red, out_g_z_red);
    scratch_z_col.resize(n_red, 0.0);
    for t in 0..p_eff {
        for j in 0..n_red {
            scratch_z_col[j] = f_u[j * p_eff + t] + u_shift_th[j * p_eff + t];
        }
        solve_upper_from_lower_t_in_place(l_h, n_red, scratch_z_col);
        for j in 0..n_red {
            out_f_z_red[j * p_eff + t] = scratch_z_col[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn materialize_tier1_laws_into_sys(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    active_ineq: &[usize],
    f_lt: &[f64],
    g_lt: &[f64],
    f_u: &[f64],
    g_u: &[f64],
    z_col: &mut Vec<f64>,
    need_primal_law: bool,
    sys: &mut KktSystem,
) {
    materialize_tier1_laws_into(
        prob,
        &pre.a_u_norms,
        &pre.inv_lh_diag,
        pre.h_red_is_diag,
        active_ineq,
        f_lt,
        g_lt,
        f_u,
        g_u,
        z_col,
        need_primal_law,
        &mut sys.f_z_red,
        &mut sys.g_z_red,
        &mut sys.f_lam,
        &mut sys.g_lam,
    );
}

#[inline]
pub(crate) fn materialize_ws_tier1_laws_into_sys(
    prob: &NormalizedProblem<'_>,
    ws: &mut KktWorkspace,
    need_primal_law: bool,
    sys: &mut KktSystem,
) {
    let pre = &*ws.pre;
    let t1 = &mut ws.tier1;
    materialize_tier1_laws_into_sys(
        prob,
        pre,
        &t1.active_idx,
        &t1.f_lam_tilde,
        &t1.g_lam_tilde,
        &t1.f_u,
        &t1.g_u,
        &mut t1.z_col,
        need_primal_law,
        sys,
    );
}

/// Evaluate `z_red(tf)` at a single parameter point `tf` using `sys.{g_z_red, f_z_red}` when
/// materialized, or directly from `ws.parent_cache` via a single `L_H^T` back-solve on `Thin` cells.
pub(crate) fn eval_sys_z_red_at_point(
    prob: &NormalizedProblem<'_>,
    sys: &KktSystem,
    ws: &KktWorkspace,
    tf: &[f64],
    out_z_red: &mut Vec<f64>,
) -> bool {
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    if n_red == 0 || tf.len() != p_eff {
        return false;
    }
    if sys.g_z_red.len() == n_red && sys.f_z_red.len() == n_red * p_eff {
        out_z_red.resize(n_red, 0.0);
        for j in 0..n_red {
            out_z_red[j] =
                sys.g_z_red[j] + neumaier_dot(&sys.f_z_red[j * p_eff..(j + 1) * p_eff], tf);
        }
        return true;
    }
    let (Some(l_h), Some(u_shift_c), Some(u_shift_th)) = (
        prob.l_h.as_deref(),
        prob.u_shift_c.as_deref(),
        prob.u_shift_th.as_deref(),
    ) else {
        return false;
    };
    let pre = &*ws.pre;
    if !ws.parent_cache.valid
        || ws.parent_cache.parent_key != sys.key
        || pre.a_u_unit.len() != prob.m_ineq * n_red
    {
        return false;
    }
    out_z_red.resize(n_red, 0.0);
    for j in 0..n_red {
        out_z_red[j] = u_shift_c[j] + eft_dot_value(&u_shift_th[j * p_eff..(j + 1) * p_eff], tf);
    }
    for (r, &idx) in ws.parent_cache.active_ineq.iter().enumerate() {
        let lam_t = ws.parent_cache.g_lam_tilde[r]
            + neumaier_dot(&ws.parent_cache.f_lam_tilde[r * p_eff..(r + 1) * p_eff], tf);
        let a_row = &pre.a_u_unit[idx * n_red..(idx + 1) * n_red];
        for j in 0..n_red {
            out_z_red[j] = fmadd(-a_row[j], lam_t, out_z_red[j]);
        }
    }
    solve_upper_from_lower_t_in_place(l_h, n_red, out_z_red);
    true
}

#[inline]
fn maybe_tighten_cheb_gray(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p_eff: usize,
    r_cut: f64,
    cheb: &mut ChebLpResult,
) {
    if p_eff == 1 || cheb.status != ChebStatus::Optimal {
        return;
    }
    let eps_target = 1e-9_f64.min(1e-2 * r_cut.max(0.0));
    let z_sliver = ZERO_SLIVER_TOL.min(0.01 * r_cut.max(0.0));
    let in_zero_gray = cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 > z_sliver;
    let in_cut_gray = cheb.r_lower_64 < r_cut + eps_target && cheb.r_upper_64 >= r_cut - eps_target;
    if in_zero_gray || in_cut_gray {
        tighten_cheb_r_upper_slices(a_rows, b_rhs, row_err_norm, q_rows, p_eff, cheb);
    }
}

#[inline]
pub(crate) fn cheb_in_gray_band(cheb: &ChebLpResult, r_cut: f64, eps_target: f64) -> bool {
    let z_sliver = ZERO_SLIVER_TOL.min(0.01 * r_cut.max(0.0));
    match cheb.status {
        ChebStatus::Optimal => {
            (cheb.r_lower_64 < r_cut && cheb.r_upper_64 >= r_cut - eps_target)
                || (cheb.r_lower_64 <= 0.0 && cheb.r_upper_64 > z_sliver)
                || (cheb.r_upper_64 - r_cut).abs() <= eps_target
                || (cheb.r_lower_64 - r_cut).abs() <= eps_target
        }
        ChebStatus::Infeasible => false,
        ChebStatus::AmbiguousConstantRow { .. } | ChebStatus::NumericalError => true,
    }
}

#[inline]
pub(crate) fn solve_cheb_lp_sys_warm(
    ws: &mut KktWorkspace,
    sys: &mut KktSystem,
    unit_rows: bool,
    r_cut: f64,
) -> ChebLpResult {
    let p_eff = sys.p_eff;
    let q_rows = sys.q_rows;
    let has_trail_box = p_eff > 0
        && q_rows >= 2 * p_eff
        && matches!(
            sys.row_kinds.get(q_rows - 2 * p_eff),
            Some(RowKind::DomainBox(0, 1))
        );
    let q_non_box = if has_trail_box {
        q_rows - 2 * p_eff
    } else {
        q_rows
    };
    let hint = {
        let sb = sys.warm_basis();
        if !sb.is_empty() {
            sb
        } else {
            ws.warm
                .resolve_warm_basis_for_key(&sys.key, q_non_box, p_eff)
        }
    };
    let use_io = (2..=32).contains(&p_eff);
    if use_io {
        if !hint.is_empty() {
            let _ = ws
                .warm
                .prepare_raw_io_from_basis(hint, &sys.row_kinds[..q_rows], p_eff, false);
        } else {
            ws.warm.raw_io[..p_eff + 1].fill(WARM_BASIS_INVALID);
        }
    }
    let io_opt = use_io.then(|| &mut ws.warm.raw_io[..p_eff + 1]);
    let mut cheb = if has_trail_box {
        solve_chebyshev_ball_lp_fast_trailing_box_warm(
            &mut ws.cheb_scratch,
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            q_rows,
            p_eff,
            unit_rows,
            false,
            r_cut,
            io_opt,
        )
    } else {
        solve_chebyshev_ball_lp_fast_opts_warm(
            &mut ws.cheb_scratch,
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            q_rows,
            p_eff,
            false,
            unit_rows,
            false,
            r_cut,
            io_opt,
        )
    };
    if use_io {
        let term = encode_cheb_basis_from_kinds(
            &ws.warm.raw_io[..p_eff + 1],
            &sys.row_kinds[..q_rows],
            p_eff,
            false,
        );
        if !term.is_empty() {
            sys.set_warm_basis(term);
        }
    }
    maybe_tighten_cheb_gray(
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_err_norm,
        q_rows,
        p_eff,
        r_cut,
        &mut cheb,
    );
    cheb
}

#[inline]
fn map_packed_basis_stack(
    basis: PackedChebBasis,
    row_kinds: &[RowKind],
    p_eff: usize,
    out_raw: &mut [u32],
) -> bool {
    let d = p_eff + 1;
    if p_eff < 2 || d > PACKED_CHEB_BASIS_MAX_D || basis.len() != d || out_raw.len() < d {
        return false;
    }
    out_raw[..d].fill(WARM_BASIS_INVALID);
    let mut remaining = d;
    for (r, &rk) in row_kinds.iter().enumerate() {
        let code = match rk {
            RowKind::Dual(i) => PackedChebBasis::encode_dual(i as usize),
            RowKind::Inactive(i) => PackedChebBasis::encode_inactive(i as usize),
            RowKind::DomainBox(dim, sgn) => {
                PackedChebBasis::encode_domain_box_dim_sign(dim as usize, sgn)
            }
            RowKind::DomainPoly(i) => PackedChebBasis::encode_domain_cut(i as usize),
        };
        let Some(c) = code else {
            continue;
        };
        for k in 0..d {
            if out_raw[k] == WARM_BASIS_INVALID && basis.rows[k] == c {
                out_raw[k] = r as u32;
                remaining -= 1;
                if remaining == 0 {
                    return true;
                }
                break;
            }
        }
    }
    remaining == 0
}

#[inline]
pub(crate) fn solve_cheb_lp_sys(
    scratch: &mut ChebLpScratch,
    sys: &KktSystem,
    unit_rows: bool,
    r_cut: f64,
) -> ChebLpResult {
    let p_eff = sys.p_eff;
    let q_rows = sys.q_rows;
    let has_trail_box = p_eff > 0
        && q_rows >= 2 * p_eff
        && matches!(
            sys.row_kinds.get(q_rows - 2 * p_eff),
            Some(RowKind::DomainBox(0, 1))
        );
    let mut raw_io = [WARM_BASIS_INVALID; PACKED_CHEB_BASIS_MAX_D];
    let wb = sys.warm_basis();
    let has_warm = !wb.is_empty()
        && (2..=32).contains(&p_eff)
        && map_packed_basis_stack(
            wb,
            &sys.row_kinds[..q_rows],
            p_eff,
            &mut raw_io[..p_eff + 1],
        );
    let io_opt = has_warm.then(|| &mut raw_io[..p_eff + 1]);
    let mut cheb = if has_trail_box {
        solve_chebyshev_ball_lp_fast_trailing_box_warm(
            scratch,
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            q_rows,
            p_eff,
            unit_rows,
            false,
            r_cut,
            io_opt,
        )
    } else {
        solve_chebyshev_ball_lp_fast_opts_warm(
            scratch,
            &sys.a_rows,
            &sys.b_rhs,
            Some(&sys.row_err_norm),
            q_rows,
            p_eff,
            false,
            unit_rows,
            false,
            r_cut,
            io_opt,
        )
    };
    maybe_tighten_cheb_gray(
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_err_norm,
        q_rows,
        p_eff,
        r_cut,
        &mut cheb,
    );
    cheb
}

/// Unified warm-started Chebyshev LP helper accepting raw caller row indices directly in
/// `warm.raw_io[..p_eff + 1]` (or `WARM_BASIS_INVALID` for cold start), returning the certified
/// result and encoding the terminal basis back into a [`PackedChebBasis`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_cheb_lp_unified_opts_raw_warm(
    warm: &mut ChebWarmCache,
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    row_kinds: &[RowKind],
    q_rows: usize,
    p_eff: usize,
    include_unit_box: bool,
    unit_rows: bool,
    allow_lb: bool,
    r_cut: f64,
) -> (ChebLpResult, PackedChebBasis) {
    scratch.clear_cert();
    let use_io = (2..=32).contains(&p_eff);
    let io_opt = use_io.then(|| &mut warm.raw_io[..p_eff + 1]);
    let mut cheb = solve_chebyshev_ball_lp_fast_opts_warm(
        scratch,
        a_rows,
        b_rhs,
        Some(row_err_norm),
        q_rows,
        p_eff,
        include_unit_box,
        unit_rows,
        allow_lb,
        r_cut,
        io_opt,
    );
    let term_basis = if use_io {
        encode_cheb_basis_from_kinds(
            &warm.raw_io[..p_eff + 1],
            &row_kinds[..q_rows],
            p_eff,
            include_unit_box,
        )
    } else {
        PackedChebBasis::empty()
    };
    if !include_unit_box {
        maybe_tighten_cheb_gray(a_rows, b_rhs, row_err_norm, q_rows, p_eff, r_cut, &mut cheb);
    }
    (cheb, term_basis)
}

#[inline]
pub(crate) fn solve_cheb_lp_unified(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p_eff: usize,
    r_cut: f64,
) -> ChebLpResult {
    solve_cheb_lp_unified_opts(
        scratch,
        a_rows,
        b_rhs,
        row_err_norm,
        q_rows,
        p_eff,
        false,
        false,
        r_cut,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_cheb_lp_unified_opts(
    scratch: &mut ChebLpScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: &[f64],
    q_rows: usize,
    p_eff: usize,
    include_unit_box: bool,
    unit_rows: bool,
    r_cut: f64,
) -> ChebLpResult {
    scratch.clear_cert();
    let mut cheb = if unit_rows || include_unit_box {
        solve_chebyshev_ball_lp_fast_opts(
            scratch,
            a_rows,
            b_rhs,
            Some(row_err_norm),
            q_rows,
            p_eff,
            include_unit_box,
            unit_rows,
            false,
            r_cut,
        )
    } else {
        solve_chebyshev_ball_lp_fast(
            scratch,
            a_rows,
            b_rhs,
            Some(row_err_norm),
            q_rows,
            p_eff,
            false,
            r_cut,
        )
    };
    if !include_unit_box {
        maybe_tighten_cheb_gray(a_rows, b_rhs, row_err_norm, q_rows, p_eff, r_cut, &mut cheb);
    }
    cheb
}

#[inline]
pub(crate) fn is_cheb_expandable(cheb: &ChebLpResult, r_cut: f64, eps_target: f64) -> bool {
    cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 > 0.0
        && (cheb.r_lower_64 > 0.0 || cheb.r_upper_64 >= r_cut - eps_target)
}

pub fn evaluate_active_set(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
    force_tier2: bool,
) -> KktEvalResult {
    evaluate_active_set_with_hint(prob, key, r_cut, None, ws, prof, force_tier2)
}

#[inline]
fn infeasible_eval(sys: KktSystem) -> KktEvalResult {
    KktEvalResult::Evaluated {
        sys,
        cheb: ChebLpResult {
            status: ChebStatus::Infeasible,
            center: CenterVec::new(),
            radius: -1.0,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: -1.0,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations: 0,
        },
        max_kkt_residual: 0.0,
    }
}

#[inline]
pub(crate) fn mark_active_flags(is_active: &mut Vec<bool>, m_ineq: usize, active_ineq: &[usize]) {
    is_active.resize(m_ineq, false);
    is_active.fill(false);
    for &idx in active_ineq {
        is_active[idx] = true;
    }
}

#[inline]
fn prepare_tier1_sys(
    ws: &mut KktWorkspace,
    key: &ActiveSetKey,
    prob: &NormalizedProblem<'_>,
) -> (KktSystem, bool) {
    let p_eff = prob.p_eff;
    let cap = prob.m_ineq + prob.k_th_norm + 2 * p_eff;
    let record_grad_norm =
        ws.cache.clause_cache.is_unit_prop_enabled() && ws.cache.clause_cache.len() > 0;
    let mut sys = ws.take_recycled_sys(key.clone(), p_eff);
    sys.a_rows.reserve(cap * p_eff);
    sys.b_rhs.reserve(cap);
    sys.row_err_norm.reserve(cap);
    if record_grad_norm {
        sys.row_raw_grad_norm.reserve(cap);
    }
    sys.row_kinds.reserve(cap);
    (sys, record_grad_norm)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn finish_tier1_sys(
    prob: &NormalizedProblem<'_>,
    record_grad_norm: bool,
    active_ineq: &[usize],
    amp_dual: f64,
    inv_r_fro2: f64,
    f_u_fro: f64,
    tier1_factor: CachedTier1Factor,
    sys: &mut KktSystem,
) {
    append_domain_rows(
        prob,
        &mut sys.a_rows,
        &mut sys.b_rhs,
        &mut sys.row_err_norm,
        &mut sys.row_kinds,
    );
    if record_grad_norm {
        sys.row_raw_grad_norm.resize(sys.b_rhs.len(), 0.0);
    }
    sys.q_rows = sys.b_rhs.len();
    sys.active_ineq.extend_from_slice(active_ineq);
    sys.tier1_gram_amp = amp_dual;
    sys.tier1_inv_r_fro = if active_ineq.is_empty() {
        0.0
    } else {
        inv_r_fro2.max(0.0).sqrt()
    };
    sys.f_u_fro = f_u_fro;
    sys.tier1_factor = tier1_factor;
}

pub fn evaluate_active_set_with_hint(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    facet_hint: Option<FacetHint<'_>>,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
    force_tier2: bool,
) -> KktEvalResult {
    let k = key.len();
    let n_red = prob.n_red;
    if k > n_red {
        return KktEvalResult::StructuralLicq;
    }
    if k >= 1 {
        ws.sync_from_shared_licq();
        if ws.cache.is_licq_superset(key) {
            prof.inc_counter(PruneCounter::LicqCircuit);
            return KktEvalResult::StructuralLicq;
        }
    }
    if ws.cache.clause_cache.len() > 0 || ws.cache.shared_clauses.is_some() {
        ws.sync_from_shared_clauses();
        if ws.cache.clause_cache.is_cand_infeasible(key) {
            prof.inc_counter(PruneCounter::FarkasClausePrune);
            return infeasible_eval(KktSystem::empty(key.clone(), prob.p_eff));
        }
    }

    if !force_tier2 {
        if let Some(ev) = ws.peek_cached_eval(key, n_red) {
            return ev;
        }
    }

    let eps_target = 1e-9_f64.min(1e-2 * r_cut);
    if n_red == 0 {
        return evaluate_zero_dim_primal(prob, key, r_cut, ws, Some(prof), false);
    }

    key.write_usize_indices(&mut ws.tier1.active_idx);
    if !force_tier2 && prob.l_h.is_some() {
        let mut attempt_mgs = false;
        loop {
            let t_kkt = prof.start();
            let tier1_attempt = build_tier1_halfspaces(
                prob,
                key,
                ws,
                false,
                Tier1LawMode::CandidateEval,
                r_cut,
                attempt_mgs,
            );
            prof.stop(PhaseBucket::ChkKkt, t_kkt);

            match tier1_attempt {
                Tier1BuildOutcome::StructuralLicq(recorded) => {
                    ws.publish_local_licq(recorded);
                    return KktEvalResult::StructuralLicq;
                }
                Tier1BuildOutcome::BoxInfeasible(sys, learned_clause) => {
                    if learned_clause {
                        prof.inc_counter(PruneCounter::FarkasClauseLearn);
                    }
                    return infeasible_eval(sys);
                }
                Tier1BuildOutcome::Built(mut sys, solved) => {
                    let t_lp = prof.start();
                    let cheb = solve_cheb_lp_sys_warm(
                        ws,
                        &mut sys,
                        prob.k_th_norm == 0 || prob.a_th_norm_is_unit,
                        r_cut,
                    );
                    prof.stop(PhaseBucket::ChkLp, t_lp);
                    let solved_basis = sys.warm_basis();

                    if cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0 {
                        ws.warm.record_infeas_basis(key, solved_basis);
                        ws.warm.clear_same_key_retry_basis();
                        let gn_opt = (!sys.row_raw_grad_norm.is_empty())
                            .then_some(sys.row_raw_grad_norm.as_slice());
                        solved.learn_clause_from_lp(
                            ws,
                            Some(prof),
                            Some((&sys.row_kinds, gn_opt)),
                            true,
                            0,
                        );
                        return KktEvalResult::Evaluated {
                            sys,
                            cheb,
                            max_kkt_residual: 0.0,
                        };
                    }
                    if !cheb_in_gray_band(&cheb, r_cut, eps_target) {
                        if !is_cheb_expandable(&cheb, r_cut, eps_target) {
                            ws.warm.clear_same_key_retry_basis();
                            return KktEvalResult::Evaluated {
                                sys,
                                cheb,
                                max_kkt_residual: 0.0,
                            };
                        }
                        materialize_ws_tier1_laws_into_sys(prob, ws, true, &mut sys);

                        let mut kkt_res = 0.0f64;
                        let mut escalate = false;
                        if cheb.r_upper_64 >= r_cut && prob.raw.n_eq > prob.rank_eq {
                            kkt_res = ws.check_orig_kkt_at(prob, &sys, &cheb.center);
                            if !kkt_res.is_finite() || kkt_res > 5e-10 {
                                escalate = true;
                            }
                        }
                        if !escalate {
                            ws.warm.clear_same_key_retry_basis();
                            return KktEvalResult::Evaluated {
                                sys,
                                cheb,
                                max_kkt_residual: kkt_res,
                            };
                        }
                    }
                    ws.warm.set_same_key_retry_basis(key, solved_basis);
                    ws.recycle_sys(sys);
                    if !attempt_mgs && solved.can_retry_mgs(prob) {
                        attempt_mgs = true;
                        continue;
                    }
                    break;
                }
                Tier1BuildOutcome::Escalate => break,
            }
        }
    }

    let t_qr = prof.start();
    let res =
        evaluate_tier2_unwhitened_prof(prob, key, r_cut, eps_target, facet_hint, ws, Some(prof));
    prof.stop(PhaseBucket::ChkQrEft, t_qr);
    ws.warm.clear_same_key_retry_basis();
    res
}

/// 100% deterministic, path-independent full-domain evaluation (`allow_rank1 = false`, fresh
/// `gen = 0` ascending active set, cold `PackedChebBasis::empty()`, no parent/pop/last_lp/clause
/// cache reuse) for bit-exact cross-cut ownership arbitration (`theta_canon(A)`) in `domain_decomp`.
pub(crate) fn evaluate_canonical_full_domain(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    prof: &mut PhaseProfiler,
) -> KktEvalResult {
    ws.cache.last_lp = None;
    ws.parent_cache.invalidate();
    ws.warm.clear_parent_basis();
    ws.warm.clear_same_key_retry_basis();
    ws.warm.last_infeas_basis.clear();
    ws.warm.sibling_infeas_basis.clear();

    if matches!(
        prob.class,
        empqp_core::types::ProblemClass::PositiveSemidefiniteQp
            | empqp_core::types::ProblemClass::LinearProgram
    ) {
        return crate::psd::evaluate_psd_active_set(prob, key, r_cut, ws, prof);
    }

    let k = key.len();
    let n_red = prob.n_red;
    if k > n_red {
        return KktEvalResult::StructuralLicq;
    }
    let eps_target = 1e-9_f64.min(1e-2 * r_cut);
    if n_red == 0 {
        return evaluate_zero_dim_primal(prob, key, r_cut, ws, Some(prof), false);
    }

    key.write_usize_indices(&mut ws.tier1.active_idx);
    if prob.l_h.is_some() {
        let mut attempt_mgs = false;
        loop {
            let t_kkt = prof.start();
            let tier1_attempt = build_tier1_halfspaces(
                prob,
                key,
                ws,
                false,
                Tier1LawMode::Full,
                r_cut,
                attempt_mgs,
            );
            prof.stop(PhaseBucket::ChkKkt, t_kkt);

            match tier1_attempt {
                Tier1BuildOutcome::StructuralLicq(_) => {
                    return KktEvalResult::StructuralLicq;
                }
                Tier1BuildOutcome::BoxInfeasible(sys, _) => {
                    return infeasible_eval(sys);
                }
                Tier1BuildOutcome::Built(mut sys, solved) => {
                    if !sys.row_err_norm.iter().all(|&e| e.is_finite() && e <= 1e-6) {
                        ws.recycle_sys(sys);
                        if !attempt_mgs && solved.can_retry_mgs(prob) {
                            attempt_mgs = true;
                            continue;
                        }
                        break;
                    }
                    sys.set_warm_basis(PackedChebBasis::empty());
                    let t_lp = prof.start();
                    let cheb = solve_cheb_lp_sys(
                        &mut ws.cheb_scratch,
                        &sys,
                        prob.k_th_norm == 0 || prob.a_th_norm_is_unit,
                        r_cut,
                    );
                    prof.stop(PhaseBucket::ChkLp, t_lp);

                    if cheb.status == ChebStatus::Infeasible || cheb.r_upper_64 < 0.0 {
                        return KktEvalResult::Evaluated {
                            sys,
                            cheb,
                            max_kkt_residual: 0.0,
                        };
                    }
                    if !cheb_in_gray_band(&cheb, r_cut, eps_target) {
                        if !is_cheb_expandable(&cheb, r_cut, eps_target) {
                            return KktEvalResult::Evaluated {
                                sys,
                                cheb,
                                max_kkt_residual: 0.0,
                            };
                        }
                        let mut kkt_res = 0.0f64;
                        let mut escalate = false;
                        if cheb.r_upper_64 >= r_cut && prob.raw.n_eq > prob.rank_eq {
                            kkt_res = ws.check_orig_kkt_at(prob, &sys, &cheb.center);
                            if !kkt_res.is_finite() || kkt_res > 5e-10 {
                                escalate = true;
                            }
                        }
                        if !escalate {
                            return KktEvalResult::Evaluated {
                                sys,
                                cheb,
                                max_kkt_residual: kkt_res,
                            };
                        }
                    }
                    ws.recycle_sys(sys);
                    if !attempt_mgs && solved.can_retry_mgs(prob) {
                        attempt_mgs = true;
                        continue;
                    }
                    break;
                }
                Tier1BuildOutcome::Escalate => break,
            }
        }
    }

    ws.warm.clear_parent_basis();
    ws.warm.clear_same_key_retry_basis();
    ws.warm.last_infeas_basis.clear();
    ws.warm.sibling_infeas_basis.clear();
    let t_qr = prof.start();
    let res = crate::kkt_tier2::evaluate_tier2_canonical_prof(
        prob,
        key,
        r_cut,
        eps_target,
        ws,
        Some(prof),
    );
    prof.stop(PhaseBucket::ChkQrEft, t_qr);
    ws.warm.clear_same_key_retry_basis();
    res
}

pub fn rebuild_kkt_for_expand(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    used_tier2: bool,
    used_nullspace: bool,
    need_primal_law: bool,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    let cached_sys = ws.take_pop_cached(key).map(|c| c.sys);
    rebuild_kkt_for_expand_with_cached(
        prob,
        key,
        false,
        used_tier2,
        used_nullspace,
        true,
        need_primal_law,
        1e-7,
        cached_sys,
        None,
        ws,
    )
}

fn build_tier1_halfspaces_from_cached_dual(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    dual: &CachedTier1Dual,
    need_primal_law: bool,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    let (n_red, m_ineq, p_eff, k) = (prob.n_red, prob.m_ineq, prob.p_eff, dual.k as usize);
    {
        let pre = &*ws.pre;
        if prob.l_h.is_none()
            || prob.cond_l_h > 1e4
            || !pre.tier1_a_u_valid
            || prob.u_shift_c.is_none()
            || prob.u_shift_th.is_none()
            || pre.a_u_unit.len() != m_ineq * n_red
            || !dual.is_valid_for(n_red, p_eff)
        {
            return None;
        }
    }

    dual.write_active_into(&mut ws.tier1.active_idx);
    let f_lt = dual.f_lt();
    let g_lt = dual.g_lt();
    let fmat = dual.factor_mat();
    let eff_cond_lh = ws.pre.eff_cond_lh(prob);
    let refreshed = if k > 0 && fmat.len() == k * k {
        match dual.factor_kind {
            DualFactorKind::Cholesky => {
                ws.parent_cache.refresh_with_gen(
                    key,
                    &ws.tier1.active_idx,
                    Tier1TriFactor::Cholesky(fmat),
                    f_lt,
                    g_lt,
                    dual.factor_min_d,
                    dual.factor_max_d,
                    dual.inv_r_fro2,
                    p_eff,
                    eff_cond_lh,
                    prob.cond_l_h,
                    dual.factor_gen,
                );
                ws.parent_cache.valid
            }
            DualFactorKind::MgsQr => {
                ws.parent_cache.refresh_with_gen(
                    key,
                    &ws.tier1.active_idx,
                    Tier1TriFactor::MgsQr(fmat),
                    f_lt,
                    g_lt,
                    dual.factor_min_d,
                    dual.factor_max_d,
                    dual.inv_r_fro2,
                    p_eff,
                    eff_cond_lh,
                    prob.cond_l_h,
                    0,
                );
                ws.parent_cache.valid
            }
            DualFactorKind::None => false,
        }
    } else {
        false
    };
    if !refreshed {
        if dual.factor_kind == DualFactorKind::MgsQr {
            ws.parent_cache.invalidate();
        } else {
            refresh_parent_cache_l_a_only(
                prob,
                key,
                &ws.tier1.active_idx,
                f_lt,
                g_lt,
                &ws.pre,
                &mut ws.tier1.arena_f64,
                &mut ws.parent_cache,
            );
        }
    }

    let exact_f_u_fro = if dual.has_u_law {
        dual.f_u_fro
    } else if k == 0 {
        ws.tier1.f_u.resize(n_red * p_eff, 0.0);
        ws.tier1.f_u.fill(0.0);
        ws.tier1.g_u.resize(n_red, 0.0);
        ws.tier1.g_u.fill(0.0);
        0.0
    } else {
        let (uf, _) = accumulate_tier1_u_law(
            &ws.pre.a_u_unit,
            &ws.tier1.active_idx,
            f_lt,
            g_lt,
            n_red,
            p_eff,
            &mut ws.tier1.f_u,
            &mut ws.tier1.g_u,
        );
        uf
    };

    let (mut sys, record_grad_norm) = prepare_tier1_sys(ws, key, prob);
    let pre = &*ws.pre;
    let sys_factor = match dual.factor_kind {
        DualFactorKind::MgsQr => CachedTier1Factor::MgsQr {
            r_a: Vec::new(),
            r_min: dual.factor_min_d,
            r_max: dual.factor_max_d,
            inv_r_fro2: dual.inv_r_fro2,
        },
        DualFactorKind::None | DualFactorKind::Cholesky => CachedTier1Factor::None,
    };
    let dual_comp = dual.comp_valid.then(|| dual.err_lam());
    if k > 0
        && !matches!(
            emit_tier1_dual_rows_unit(
                &ws.tier1.active_idx,
                f_lt,
                g_lt,
                p_eff,
                dual.amp_dual,
                dual_comp,
                dual.active_w_input_scale,
                pre.u_shift_mag,
                &mut sys.a_rows,
                &mut sys.b_rhs,
                &mut sys.row_err_norm,
                record_grad_norm.then_some(&mut sys.row_raw_grad_norm),
                &mut sys.row_kinds,
            ),
            ConstRowOutcome::Ok
        )
    {
        ws.recycle_sys(sys);
        return None;
    }

    let t1 = &mut ws.tier1;
    mark_active_flags(&mut t1.is_active, m_ineq, &t1.active_idx);
    let (f_u, g_u): (&[f64], &[f64]) = if dual.has_u_law {
        (dual.f_u(), dual.g_u())
    } else {
        (&t1.f_u[..n_red * p_eff], &t1.g_u[..n_red])
    };
    let inact_comp = dual.comp_valid.then(|| ComponentwiseRowErr {
        w_input_scale: &pre.w_input_scale,
        err_u_tot: dual.err_u_tot(),
        u_box_mag: dual.u_box_mag(),
        c_w: dual.comp_c_w,
        c_self: dual.comp_c_self,
        dense_u_err: dual.comp_dense_u_err,
    });
    if !matches!(
        append_tier1_inactive_rows_unit(
            pre,
            f_u,
            g_u,
            &t1.is_active,
            m_ineq,
            n_red,
            p_eff,
            dual.amp,
            dual.u_eff_mag,
            inact_comp,
            &mut sys.a_rows,
            &mut sys.b_rhs,
            &mut sys.row_err_norm,
            record_grad_norm.then_some(&mut sys.row_raw_grad_norm),
            &mut sys.row_kinds,
            &mut t1.inactive_ids,
        ),
        ConstRowOutcome::Ok
    ) {
        ws.recycle_sys(sys);
        return None;
    }
    finish_tier1_sys(
        prob,
        record_grad_norm,
        &t1.active_idx,
        dual.amp_dual,
        dual.inv_r_fro2,
        exact_f_u_fro,
        sys_factor,
        &mut sys,
    );
    sys.set_warm_basis(dual.warm_basis);

    let parent_ready = ws.parent_cache.valid && ws.parent_cache.parent_key == *key;
    materialize_tier1_laws_into_sys(
        prob,
        pre,
        &ws.tier1.active_idx,
        f_lt,
        g_lt,
        if dual.has_u_law {
            dual.f_u()
        } else {
            &ws.tier1.f_u[..n_red * p_eff]
        },
        if dual.has_u_law {
            dual.g_u()
        } else {
            &ws.tier1.g_u[..n_red]
        },
        &mut ws.tier1.z_col,
        need_primal_law || !parent_ready,
        &mut sys,
    );
    Some(sys)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_kkt_for_expand_with_cached(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    used_mgs_qr: bool,
    used_tier2: bool,
    used_nullspace: bool,
    used_eft_ir: bool,
    need_primal_law: bool,
    r_cut: f64,
    cached_sys: Option<KktSystem>,
    cached_dual: Option<Box<CachedTier1Dual>>,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    let from_pop = cached_sys.or_else(|| ws.take_pop_cached(key).map(|c| c.sys));
    if let Some(mut sys_c) = from_pop {
        if let Some(dual) = cached_dual {
            ws.recycle_dual(dual);
        }
        let mut ready = sys_c.q_rows > 0 || prob.p_eff == 0;
        if used_tier2
            && prob.n_red > 0
            && (sys_c.g_lam.len() != sys_c.active_ineq.len()
                || sys_c.f_lam.len() != sys_c.active_ineq.len() * prob.p_eff
                || sys_c.g_z_red.len() != prob.n_red
                || sys_c.f_z_red.len() != prob.n_red * prob.p_eff)
        {
            ready = false;
        }
        if ready && prob.l_h.is_some() && prob.n_red > 0 {
            let k = sys_c.active_ineq.len();
            let p_eff = prob.p_eff;
            let has_dual = sys_c.g_lam.len() == k && sys_c.f_lam.len() == k * p_eff;
            let has_primal =
                sys_c.g_z_red.len() == prob.n_red && sys_c.f_z_red.len() == prob.n_red * p_eff;
            let scale_dual_to_tilde = |pre: &ProblemKktPrecomp,
                                       act: &[usize],
                                       g_lam: &[f64],
                                       f_lam: &[f64],
                                       out_g: &mut Vec<f64>,
                                       out_f: &mut Vec<f64>| {
                out_g.resize(k, 0.0);
                out_f.resize(k * p_eff, 0.0);
                for r in 0..k {
                    let s = pre.a_u_norms[act[r]];
                    out_g[r] = g_lam[r] * s;
                    for t in 0..p_eff {
                        out_f[r * p_eff + t] = f_lam[r * p_eff + t] * s;
                    }
                }
            };
            if !used_tier2 && k > 0 && has_dual && sys_c.tier1_factor.has_factor(k) {
                scale_dual_to_tilde(
                    &ws.pre,
                    &sys_c.active_ineq,
                    &sys_c.g_lam,
                    &sys_c.f_lam,
                    &mut ws.tier1.g_lam_tilde,
                    &mut ws.tier1.f_lam_tilde,
                );
                let eff_cond_lh = ws.pre.eff_cond_lh(prob);
                sys_c.tier1_factor.refresh_parent_cache(
                    key,
                    &sys_c.active_ineq,
                    &ws.tier1.f_lam_tilde,
                    &ws.tier1.g_lam_tilde,
                    p_eff,
                    eff_cond_lh,
                    prob.cond_l_h,
                    &mut ws.parent_cache,
                );
            } else if !used_tier2 && (sys_c.is_mgs_qr() || k == 0) {
                ws.parent_cache.invalidate();
            } else if !used_tier2 && has_dual && k > 0 {
                if !ws.parent_cache.valid || ws.parent_cache.parent_key != *key {
                    scale_dual_to_tilde(
                        &ws.pre,
                        &sys_c.active_ineq,
                        &sys_c.g_lam,
                        &sys_c.f_lam,
                        &mut ws.tier1.g_lam_tilde,
                        &mut ws.tier1.f_lam_tilde,
                    );
                    refresh_parent_cache_l_a_only(
                        prob,
                        key,
                        &sys_c.active_ineq,
                        &ws.tier1.f_lam_tilde,
                        &ws.tier1.g_lam_tilde,
                        &ws.pre,
                        &mut ws.tier1.arena_f64,
                        &mut ws.parent_cache,
                    );
                }
            } else {
                refresh_parent_cache_from_key(prob, key, ws);
            }
            let parent_ready = ws.parent_cache.valid && ws.parent_cache.parent_key == *key;
            let need_dual = !has_dual;
            let need_primal = (need_primal_law || !parent_ready) && !has_primal;
            let pre = &*ws.pre;
            if !used_tier2 && (need_dual || need_primal) {
                if prob.u_shift_c.is_some()
                    && prob.u_shift_th.is_some()
                    && (parent_ready || sys_c.active_ineq.is_empty())
                {
                    let (act, flt, glt, fro2): (&[usize], &[f64], &[f64], f64) = if parent_ready {
                        if need_primal || !sys_c.f_u_fro.is_finite() {
                            let (uf, _) = accumulate_tier1_u_law(
                                &pre.a_u_unit,
                                &ws.parent_cache.active_ineq,
                                &ws.parent_cache.f_lam_tilde,
                                &ws.parent_cache.g_lam_tilde,
                                prob.n_red,
                                prob.p_eff,
                                &mut ws.tier1.f_u,
                                &mut ws.tier1.g_u,
                            );
                            if !sys_c.f_u_fro.is_finite() {
                                sys_c.f_u_fro = uf;
                            }
                        }
                        sys_c.active_ineq.clear();
                        sys_c
                            .active_ineq
                            .extend_from_slice(&ws.parent_cache.active_ineq);
                        (
                            &ws.parent_cache.active_ineq,
                            &ws.parent_cache.f_lam_tilde,
                            &ws.parent_cache.g_lam_tilde,
                            ws.parent_cache.inv_r_fro2,
                        )
                    } else {
                        sys_c.f_u_fro = 0.0;
                        ws.tier1.f_u.resize(prob.n_red * prob.p_eff, 0.0);
                        ws.tier1.f_u.fill(0.0);
                        ws.tier1.g_u.resize(prob.n_red, 0.0);
                        ws.tier1.g_u.fill(0.0);
                        (&[], &[], &[], 0.0)
                    };
                    materialize_tier1_laws_into_sys(
                        prob,
                        pre,
                        act,
                        flt,
                        glt,
                        &ws.tier1.f_u,
                        &ws.tier1.g_u,
                        &mut ws.tier1.z_col,
                        need_primal,
                        &mut sys_c,
                    );
                    if !sys_c.tier1_gram_amp.is_finite() && (parent_ready || prob.cond_l_h <= 1e4) {
                        let (_, a_dual, ..) = tier1_amp_and_input_scales_cond(
                            prob,
                            pre.eff_cond_lh(prob),
                            Some(&pre.whiten_err),
                            &pre.w_input_scale,
                            act,
                            flt,
                            glt,
                            fro2,
                        );
                        sys_c.tier1_gram_amp = a_dual;
                    }
                    if !sys_c.tier1_inv_r_fro.is_finite() || !parent_ready {
                        sys_c.tier1_inv_r_fro = fro2.max(0.0).sqrt();
                    }
                } else {
                    ready = false;
                }
            } else if !used_tier2 && !sys_c.f_u_fro.is_finite() {
                if parent_ready {
                    sys_c.f_u_fro = accumulate_tier1_u_law(
                        &pre.a_u_unit,
                        &ws.parent_cache.active_ineq,
                        &ws.parent_cache.f_lam_tilde,
                        &ws.parent_cache.g_lam_tilde,
                        prob.n_red,
                        prob.p_eff,
                        &mut ws.tier1.f_u,
                        &mut ws.tier1.g_u,
                    )
                    .0;
                } else if sys_c.active_ineq.is_empty() {
                    sys_c.f_u_fro = 0.0;
                }
            }
        } else {
            ws.parent_cache.invalidate();
        }
        if ready {
            return Some(sys_c);
        }
        ws.recycle_sys(sys_c);
    } else if let Some(dual) = cached_dual {
        if !used_tier2 && prob.n_red > 0 {
            let built =
                build_tier1_halfspaces_from_cached_dual(prob, key, &dual, need_primal_law, ws);
            ws.recycle_dual(dual);
            if let Some(sys) = built {
                return Some(sys);
            }
        } else {
            ws.recycle_dual(dual);
        }
    }
    ws.parent_cache.invalidate();
    if prob.n_red == 0 {
        return Some(build_zero_dim_kkt_system(prob, key, false));
    }
    key.write_usize_indices(&mut ws.tier1.active_idx);
    if !used_tier2 && prob.l_h.is_some() {
        let mode = if need_primal_law {
            Tier1LawMode::Full
        } else {
            Tier1LawMode::DualOnly
        };
        match build_tier1_halfspaces(prob, key, ws, true, mode, r_cut, used_mgs_qr) {
            Tier1BuildOutcome::Built(sys, _) => return Some(sys),
            Tier1BuildOutcome::StructuralLicq(rec) => ws.publish_local_licq(rec),
            Tier1BuildOutcome::BoxInfeasible(_, _) | Tier1BuildOutcome::Escalate => {}
        }
    }
    let sys_opt = crate::kkt_tier2::build_tier2_system_for_expand_ws(
        prob,
        key,
        used_nullspace,
        used_eft_ir,
        r_cut,
        ws,
    );
    if sys_opt.is_some() && prob.l_h.is_some() {
        refresh_parent_cache_from_key(prob, key, ws);
    }
    sys_opt
}

pub(crate) fn try_upgrade_tier1_mgs_for_export(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    active_ineq: &[usize],
    r_cut: f64,
    ws: &mut KktWorkspace,
) -> Option<KktSystem> {
    if active_ineq.is_empty() || prob.l_h.is_none() || prob.cond_l_h > 1e4 {
        return None;
    }
    ws.tier1.active_idx.clear();
    ws.tier1.active_idx.extend_from_slice(active_ineq);
    match build_tier1_halfspaces(prob, key, ws, false, Tier1LawMode::Full, r_cut, true) {
        Tier1BuildOutcome::Built(sys, _) => Some(sys),
        Tier1BuildOutcome::StructuralLicq(rec) => {
            ws.publish_local_licq(rec);
            None
        }
        Tier1BuildOutcome::BoxInfeasible(_, _) | Tier1BuildOutcome::Escalate => None,
    }
}

pub(crate) fn build_zero_dim_kkt_system(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    used_qr_protection: bool,
) -> KktSystem {
    let p_eff = prob.p_eff;
    let cap = prob.m_ineq + prob.k_th_norm + 2 * p_eff;
    let mut sys = KktSystem::empty(key.clone(), p_eff);
    sys.a_rows.reserve(cap * p_eff);
    sys.b_rhs.reserve(cap);
    sys.row_err_norm.reserve(cap);
    sys.row_kinds.reserve(cap);
    for i in 0..prob.m_ineq {
        for t in 0..p_eff {
            sys.a_rows.push(-prob.b_th_ineq[i * p_eff + t]);
        }
        sys.b_rhs.push(prob.b_ineq[i]);
        sys.row_err_norm.push(1e-14);
        sys.row_kinds.push(RowKind::Inactive(i as u32));
    }
    append_domain_rows(
        prob,
        &mut sys.a_rows,
        &mut sys.b_rhs,
        &mut sys.row_err_norm,
        &mut sys.row_kinds,
    );
    sys.q_rows = sys.b_rhs.len();
    sys.used_qr_protection = used_qr_protection;
    sys.tier1_gram_amp = 0.0;
    sys.tier1_inv_r_fro = 0.0;
    sys.f_u_fro = 0.0;
    sys
}

pub(crate) fn evaluate_zero_dim_primal(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    r_cut: f64,
    ws: &mut KktWorkspace,
    prof: Option<&mut PhaseProfiler>,
    used_qr_protection: bool,
) -> KktEvalResult {
    let sys = build_zero_dim_kkt_system(prob, key, used_qr_protection);
    let t_lp = prof.as_ref().map(|p| p.start());
    let cheb = solve_cheb_lp_unified(
        &mut ws.cheb_scratch,
        &sys.a_rows,
        &sys.b_rhs,
        &sys.row_err_norm,
        sys.q_rows,
        prob.p_eff,
        r_cut,
    );
    if let (Some(p), Some(t)) = (prof, t_lp) {
        p.stop(PhaseBucket::ChkLp, t);
    }
    if matches!(
        cheb.status,
        ChebStatus::NumericalError | ChebStatus::AmbiguousConstantRow { .. }
    ) {
        return KktEvalResult::NumericalError(format!(
            "Chebyshev LP failed on zero-dim reduced primal ({:?})",
            cheb.status
        ));
    }
    let mut kkt_res = 0.0f64;
    if cheb.status == ChebStatus::Optimal
        && cheb.r_upper_64 >= r_cut
        && cheb.center.len() == prob.p_eff
    {
        kkt_res = ws.check_orig_kkt_at(prob, &sys, &cheb.center);
        if !kkt_res.is_finite() || kkt_res > 1e-9 {
            return KktEvalResult::NumericalError(format!(
                "zero-dim primal KKT residual {kkt_res:.3e} exceeds 1e-9"
            ));
        }
    }
    if is_cheb_expandable(&cheb, r_cut, 1e-9_f64.min(1e-2 * r_cut)) {
        ws.cache.last_lp = Some((key.clone(), sys.clone(), cheb.clone(), kkt_res));
    }
    KktEvalResult::Evaluated {
        sys,
        cheb,
        max_kkt_residual: kkt_res,
    }
}

/// Provenance of a Tier-1 lower-triangular Cholesky factor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CholSource {
    FreshGram,
    Rank1 { gen: u8 },
}

/// Active-set Tier-1 factorization tag and summary scalars.
#[derive(Copy, Clone, Debug)]
pub(crate) enum Tier1Factor {
    ZeroActive,
    Cholesky {
        source: CholSource,
        min_d: f64,
        max_d: f64,
    },
    MgsQr {
        r_min: f64,
        r_max: f64,
    },
}

/// Unified Tier-1 active-set factorization state shared across `kkt.rs` and `kkt_lazy.rs`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Tier1SolvedActive {
    pub k: usize,
    pub cond_lh: f64,
    pub factor: Tier1Factor,
    pub inv_r_fro2: f64,
    pub amp: f64,
    pub amp_dual: f64,
    pub active_w_input_scale: f64,
    pub u_lam_contrib: f64,
    pub u_f_fro: f64,
    pub u_eff_mag: f64,
    pub u_law_ready: bool,
    pub comp_dual_ok: bool,
    pub comp_inact_params: Option<(f64, f64, f64)>,
    pub mgs_comp_attempted: bool,
}

/// Outcome of the unified Tier-1 active-set factorization entry point.
pub(crate) enum Tier1ActiveOutcome {
    Solved(Tier1SolvedActive),
    StructuralLicq(Option<LicqCircuitEntry>),
    Escalate,
}

struct RowBufs<'a> {
    a_rows: &'a mut Vec<f64>,
    b_rhs: &'a mut Vec<f64>,
    row_err: &'a mut Vec<f64>,
    raw_grad_norm: Option<&'a mut Vec<f64>>,
    row_kinds: &'a mut Vec<RowKind>,
}

impl<'a> RowBufs<'a> {
    #[inline]
    fn from_sys(sys: &'a mut KktSystem, record_grad_norm: bool) -> Self {
        Self {
            a_rows: &mut sys.a_rows,
            b_rhs: &mut sys.b_rhs,
            row_err: &mut sys.row_err_norm,
            raw_grad_norm: record_grad_norm.then_some(&mut sys.row_raw_grad_norm),
            row_kinds: &mut sys.row_kinds,
        }
    }

    #[inline]
    fn from_lazy(lazy: &'a mut LazyRowScratch) -> Self {
        Self {
            a_rows: &mut lazy.a_rows,
            b_rhs: &mut lazy.b_rhs,
            row_err: &mut lazy.row_err,
            raw_grad_norm: Some(&mut lazy.raw_grad_norm),
            row_kinds: &mut lazy.row_kinds,
        }
    }

    #[inline]
    fn truncate(&mut self, rows: usize, p_eff: usize) {
        self.a_rows.truncate(rows * p_eff);
        self.b_rhs.truncate(rows);
        self.row_err.truncate(rows);
        if let Some(gn) = self.raw_grad_norm.as_deref_mut() {
            gn.truncate(rows);
        }
        self.row_kinds.truncate(rows);
    }
}

#[inline]
fn record_clause_learned(learned: bool, prof: Option<&mut PhaseProfiler>) -> bool {
    if learned {
        if let Some(p) = prof {
            p.inc_counter(PruneCounter::FarkasClauseLearn);
        }
    }
    learned
}

struct Tier1RowViews<'a> {
    active_idx: &'a [usize],
    f_lam_tilde: &'a [f64],
    g_lam_tilde: &'a [f64],
    f_u: &'a [f64],
    g_u: &'a [f64],
    is_active: &'a [bool],
    inactive_ids: &'a mut Vec<usize>,
    comp: &'a mut CompScratch,
}

impl Tier1Scratch {
    #[inline]
    fn as_row_views(&mut self) -> Tier1RowViews<'_> {
        Tier1RowViews {
            active_idx: &self.active_idx,
            f_lam_tilde: &self.f_lam_tilde,
            g_lam_tilde: &self.g_lam_tilde,
            f_u: &self.f_u,
            g_u: &self.g_u,
            is_active: &self.is_active,
            inactive_ids: &mut self.inactive_ids,
            comp: &mut self.comp,
        }
    }

    #[inline]
    fn split_row_views_and_lazy(&mut self) -> (Tier1RowViews<'_>, RowBufs<'_>) {
        (
            Tier1RowViews {
                active_idx: &self.active_idx,
                f_lam_tilde: &self.f_lam_tilde,
                g_lam_tilde: &self.g_lam_tilde,
                f_u: &self.f_u,
                g_u: &self.g_u,
                is_active: &self.is_active,
                inactive_ids: &mut self.inactive_ids,
                comp: &mut self.comp,
            },
            RowBufs::from_lazy(&mut self.lazy),
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_chol_comp_dual_parts(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    cond_lh: f64,
    active_idx: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    l_a: &[f64],
    inv_l: Option<&[f64]>,
    gen_scale: f64,
    comp: &mut CompScratch,
) -> bool {
    compute_tier1_comp_dual_err_with_cw_ws(
        pre.h_red_is_diag,
        cond_lh,
        (!pre.h_red_is_diag && pre.whiten_err.valid).then_some(pre.whiten_err.c_w_eff),
        &pre.a_u_unit,
        &pre.w_input_scale,
        active_idx,
        l_a,
        inv_l,
        f_lam_tilde,
        g_lam_tilde,
        prob.n_red,
        prob.p_eff,
        gen_scale,
        &mut comp.err_lam,
        &mut comp.lam_box,
        &mut comp.inv_l_buf,
        &mut comp.abs_ginv_buf,
        &mut comp.eg_buf,
    )
    .is_some()
}

#[inline]
fn compute_comp_primal_parts(
    prob: &NormalizedProblem<'_>,
    pre: &ProblemKktPrecomp,
    cond_lh: f64,
    t1: &mut Tier1Scratch,
) -> (f64, f64, f64) {
    compute_tier1_comp_primal_err_with_cw(
        pre.h_red_is_diag,
        cond_lh,
        (!pre.h_red_is_diag && pre.whiten_err.valid).then_some(pre.whiten_err.c_w_eff),
        &pre.a_u_unit,
        pre.u_shift_mag,
        &t1.active_idx,
        &t1.comp.err_lam,
        &t1.comp.lam_box,
        &t1.f_u,
        &t1.g_u,
        prob.n_red,
        prob.p_eff,
        &mut t1.comp.err_u_tot,
        &mut t1.comp.u_box_mag,
    )
}

/// Single Tier-1 active-set factorization & dual-law solver shared by full and lazy evaluators.
///
/// Populates `ws.tier1.{active_idx, f_lam_tilde, g_lam_tilde}` (and `f_u, g_u` on MGS-QR).
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_and_solve_tier1_active(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    allow_rank1: bool,
    force_mgs: bool,
    eager_chol_comp: bool,
    r_cut: f64,
    ws: &mut KktWorkspace,
    mut prof: Option<&mut PhaseProfiler>,
) -> Tier1ActiveOutcome {
    let pre = &*ws.pre;
    let (n_red, m_ineq, p_eff) = (prob.n_red, prob.m_ineq, prob.p_eff);
    if n_red == 0
        || prob.l_h.is_none()
        || prob.cond_l_h > 1e4
        || !pre.tier1_a_u_valid
        || prob.u_shift_c.is_none()
        || prob.u_shift_th.is_none()
        || pre.a_u_unit.len() != m_ineq * n_red
    {
        return Tier1ActiveOutcome::Escalate;
    }

    let cond_lh = pre.eff_cond_lh(prob);
    let k = key.len();
    if k == 0 {
        let t1 = &mut ws.tier1;
        t1.active_idx.clear();
        t1.f_lam_tilde.clear();
        t1.g_lam_tilde.clear();
        t1.comp.err_lam.clear();
        t1.comp.lam_box.clear();
        let (amp, amp_dual, w_sc, u_lc) = tier1_amp_and_input_scales_cond(
            prob,
            cond_lh,
            Some(&pre.whiten_err),
            &pre.w_input_scale,
            &[],
            &[],
            &[],
            0.0,
        );
        if !amp.is_finite() || amp > 0.05 || !amp_dual.is_finite() || amp_dual > 0.05 {
            return Tier1ActiveOutcome::Escalate;
        }
        return Tier1ActiveOutcome::Solved(Tier1SolvedActive {
            k: 0,
            cond_lh,
            factor: Tier1Factor::ZeroActive,
            inv_r_fro2: 0.0,
            amp,
            amp_dual,
            active_w_input_scale: w_sc,
            u_lam_contrib: u_lc,
            u_f_fro: 0.0,
            u_eff_mag: pre.u_shift_mag + w_sc + 1e-30,
            u_law_ready: false,
            comp_dual_ok: eager_chol_comp && (amp * pre.u_shift_mag > 1e-10),
            comp_inact_params: None,
            mgs_comp_attempted: false,
        });
    }

    let max_chol_fro2 = 1e5_f64;
    let mut chol_factor: Option<(Tier1Factor, f64)> = None;
    if force_mgs {
        key.write_usize_indices(&mut ws.tier1.active_idx);
    } else {
        if allow_rank1 {
            match try_rank1_from_parent_ws_with_cond(
                prob,
                pre.whiten_cond_eff(prob),
                &pre.a_u_unit,
                &pre.w_const_unit,
                &pre.w_th_unit,
                &pre.a_u_norms,
                &pre.a_ineq_norms,
                &mut ws.parent_cache,
                &mut ws.cache.licq_circuits64,
                &mut ws.cache.licq_circuits_compact,
                key,
                &mut ws.tier1.active_idx,
                &mut ws.tier1.f_lam_tilde,
                &mut ws.tier1.g_lam_tilde,
            ) {
                Rank1WsOutcome::ExactLicq(recorded) => {
                    if matches!(recorded, Some(LicqCircuitEntry::Compact(_))) {
                        ws.cache.bump_licq_compact_version();
                    }
                    if let Some(p) = prof {
                        p.inc_counter(PruneCounter::Rank1Licq);
                    }
                    return Tier1ActiveOutcome::StructuralLicq(recorded);
                }
                Rank1WsOutcome::Updated {
                    inv_r_fro2,
                    min_d,
                    max_d,
                    child_gen,
                } => {
                    if let Some(p) = prof.as_mut() {
                        p.inc_counter(PruneCounter::Rank1Hit);
                    }
                    chol_factor = Some((
                        Tier1Factor::Cholesky {
                            source: CholSource::Rank1 { gen: child_gen },
                            min_d,
                            max_d,
                        },
                        inv_r_fro2,
                    ));
                }
                Rank1WsOutcome::Fallback => {}
            }
        }
        if chol_factor.is_none() {
            key.write_usize_indices(&mut ws.tier1.active_idx);
            let t1 = &mut ws.tier1;
            if let Some(stats) = factor_and_solve_tier1_gram(
                &pre.a_u_unit,
                &pre.w_const_unit,
                &pre.w_th_unit,
                &pre.a_u_norms,
                &t1.active_idx,
                n_red,
                p_eff,
                1e-5,
                0.0,
                max_chol_fro2,
                &mut t1.arena_f64,
                &mut t1.col,
                &mut t1.f_lam_tilde,
                &mut t1.g_lam_tilde,
            ) {
                chol_factor = Some((
                    Tier1Factor::Cholesky {
                        source: CholSource::FreshGram,
                        min_d: stats.min_d,
                        max_d: stats.max_d,
                    },
                    stats.inv_r_fro2,
                ));
            }
        }
    }

    if let Some((factor, fro2)) = chol_factor {
        let t1 = &mut ws.tier1;
        let (mut amp, mut amp_dual, w_sc, u_lc) = tier1_amp_and_input_scales_cond(
            prob,
            cond_lh,
            Some(&pre.whiten_err),
            &pre.w_input_scale,
            &t1.active_idx,
            &t1.f_lam_tilde,
            &t1.g_lam_tilde,
            fro2,
        );
        let g_scale = match factor {
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { gen },
                ..
            } if gen > 1 => gen as f64,
            _ => 1.0,
        };
        amp *= g_scale;
        amp_dual *= g_scale;
        let chol_ok = fro2.is_finite()
            && fro2 <= max_chol_fro2
            && amp.is_finite()
            && amp <= 0.05
            && amp_dual.is_finite()
            && amp_dual <= 0.05;
        if chol_ok {
            let comp_dual_ok = eager_chol_comp
                && matches!(
                    factor,
                    Tier1Factor::Cholesky {
                        source: CholSource::FreshGram,
                        ..
                    }
                )
                && (amp_dual * (w_sc + pre.u_shift_mag) > 5e-9 * (1.0 + pre.raw_h_inf)
                    || amp * (w_sc + pre.u_shift_mag + u_lc) > 5e-9 * (1.0 + pre.raw_h_inf))
                && compute_chol_comp_dual_parts(
                    prob,
                    pre,
                    cond_lh,
                    &t1.active_idx,
                    &t1.f_lam_tilde,
                    &t1.g_lam_tilde,
                    &t1.arena_f64.as_slice()[k * k..2 * k * k],
                    Some(&t1.arena_f64.as_slice()[2 * k * k..3 * k * k]),
                    1.0,
                    &mut t1.comp,
                );
            return Tier1ActiveOutcome::Solved(Tier1SolvedActive {
                k,
                cond_lh,
                factor,
                inv_r_fro2: fro2,
                amp,
                amp_dual,
                active_w_input_scale: w_sc,
                u_lam_contrib: u_lc,
                u_f_fro: 0.0,
                u_eff_mag: 0.0,
                u_law_ready: false,
                comp_dual_ok,
                comp_inact_params: None,
                mgs_comp_attempted: false,
            });
        }
    }

    let t1 = &mut ws.tier1;
    let mgs_out = try_factor_and_solve_tier1_mgs_qr_ws_with_whiten(
        prob,
        Some(&pre.whiten_err),
        &pre.a_u_unit,
        &pre.w_const_unit,
        &pre.w_th_unit,
        &pre.a_u_norms,
        &pre.a_ineq_norms,
        &t1.active_idx,
        &mut ws.mgs,
        &mut ws.cache.licq_circuits64,
        &mut ws.cache.licq_circuits_compact,
        &mut t1.f_lam_tilde,
        &mut t1.g_lam_tilde,
        &mut t1.f_u,
        &mut t1.g_u,
    );
    match mgs_out {
        MgsQrOutcome::Solved {
            amp_qr,
            amp_qr_dual,
            inv_r_fro2,
            r_min,
            r_max,
            u_f_fro,
            u_post_mag,
        } => {
            if let Some(p) = prof {
                p.inc_counter(PruneCounter::Tier1MgsQr);
            }
            let (_, _, w_sc, _) = tier1_amp_and_input_scales_cond(
                prob,
                cond_lh,
                Some(&pre.whiten_err),
                &pre.w_input_scale,
                &t1.active_idx,
                &t1.f_lam_tilde,
                &t1.g_lam_tilde,
                inv_r_fro2,
            );
            let mut solved = Tier1SolvedActive {
                k,
                cond_lh,
                factor: Tier1Factor::MgsQr { r_min, r_max },
                inv_r_fro2,
                amp: amp_qr,
                amp_dual: amp_qr_dual,
                active_w_input_scale: w_sc,
                u_lam_contrib: 0.0,
                u_f_fro,
                u_eff_mag: u_post_mag + pre.u_shift_mag + w_sc + 1e-30,
                u_law_ready: true,
                comp_dual_ok: false,
                comp_inact_params: None,
                mgs_comp_attempted: false,
            };
            let need_mgs_comp = !amp_qr_dual.is_finite()
                || amp_qr_dual > 0.05
                || r_cut <= 0.0
                || amp_qr * (u_post_mag + pre.u_shift_mag + w_sc) > 0.25 * r_cut;
            if need_mgs_comp
                && solved
                    .try_mgs_comp_bounds_parts(prob, pre, &mut ws.mgs, t1)
                    .is_none()
                && (!amp_qr_dual.is_finite() || amp_qr_dual > 0.05)
            {
                return Tier1ActiveOutcome::Escalate;
            }
            Tier1ActiveOutcome::Solved(solved)
        }
        MgsQrOutcome::StructuralLicq(recorded) => {
            if matches!(recorded, Some(LicqCircuitEntry::Compact(_))) {
                ws.cache.bump_licq_compact_version();
            }
            Tier1ActiveOutcome::StructuralLicq(recorded)
        }
        MgsQrOutcome::Escalate => Tier1ActiveOutcome::Escalate,
    }
}

impl Tier1SolvedActive {
    #[inline]
    pub(crate) fn is_mgs_qr(&self) -> bool {
        matches!(self.factor, Tier1Factor::MgsQr { .. })
    }

    #[inline]
    pub(crate) fn gen_scale(&self) -> f64 {
        match self.factor {
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { gen },
                ..
            } if gen > 1 => gen as f64,
            _ => 1.0,
        }
    }

    #[inline]
    pub(crate) fn can_retry_mgs(&self, prob: &NormalizedProblem<'_>) -> bool {
        self.k > 0 && !self.is_mgs_qr() && prob.cond_l_h <= 1e4
    }

    #[inline]
    pub(crate) fn can_try_comp(&self) -> bool {
        !self.comp_dual_ok && (!self.is_mgs_qr() || !self.mgs_comp_attempted)
    }

    #[inline]
    pub(crate) fn ensure_rank1_child_l_a(&self, ws: &mut KktWorkspace) {
        if matches!(
            self.factor,
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { .. },
                ..
            }
        ) {
            let _ = ws.parent_cache.ensure_last_child_l_a();
        }
    }

    #[inline]
    fn tri_factor_from_parts<'a>(
        &self,
        t1: &'a Tier1Scratch,
        mgs: &'a MgsQrScratch,
        parent_cache: &'a ParentFactorCache,
    ) -> Option<Tier1TriFactor<'a>> {
        let k = self.k;
        match self.factor {
            Tier1Factor::ZeroActive => Some(Tier1TriFactor::Cholesky(&[])),
            Tier1Factor::MgsQr { .. } => {
                (mgs.r.len() >= k * k).then(|| Tier1TriFactor::MgsQr(&mgs.r[..k * k]))
            }
            Tier1Factor::Cholesky {
                source: CholSource::FreshGram,
                ..
            } => (t1.arena_f64.len() >= 2 * k * k)
                .then(|| Tier1TriFactor::Cholesky(&t1.arena_f64.as_slice()[k * k..2 * k * k])),
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { .. },
                ..
            } => parent_cache.last_child_l_a(k).map(Tier1TriFactor::Cholesky),
        }
    }

    fn try_mgs_comp_bounds_views(
        &mut self,
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        mgs: &mut MgsQrScratch,
        v: &mut Tier1RowViews<'_>,
    ) -> Option<(f64, f64, f64)> {
        if !self.is_mgs_qr() || self.mgs_comp_attempted || self.comp_inact_params.is_some() {
            return None;
        }
        self.mgs_comp_attempted = true;
        let params = compute_mgs_comp_bounds_with_whiten(
            mgs,
            pre.h_red_is_diag,
            self.cond_lh,
            Some(&pre.whiten_err),
            &pre.a_u_unit,
            &pre.w_input_scale,
            pre.u_shift_mag,
            v.active_idx,
            v.f_lam_tilde,
            v.g_lam_tilde,
            v.f_u,
            v.g_u,
            prob.n_red,
            prob.p_eff,
            &mut v.comp.err_lam,
            &mut v.comp.err_u_tot,
            &mut v.comp.u_box_mag,
        )?;
        self.comp_inact_params = Some(params);
        self.comp_dual_ok = true;
        Some(params)
    }

    #[inline]
    pub(crate) fn try_mgs_comp_bounds_parts(
        &mut self,
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        mgs: &mut MgsQrScratch,
        t1: &mut Tier1Scratch,
    ) -> Option<(f64, f64, f64)> {
        self.try_mgs_comp_bounds_views(prob, pre, mgs, &mut t1.as_row_views())
    }

    /// Compute strict certified upper bounds `(u_f_fro, u_eff_mag)` and `sum_r ||F_lt[r,:]||_2`
    /// WITHOUT materializing `(f_u, g_u)` (`O(k^2 * p / 2)` via `L_A^T F_lt`, falling back to
    /// triangle inequality if `L_A` is absent). Leaves `self.u_law_ready` unchanged (`false`).
    pub(crate) fn compute_tier1_u_bounds_no_fu(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
    ) -> f64 {
        if self.u_law_ready {
            return 0.0;
        }
        let (k, n_red, p_eff) = (self.k, prob.n_red, prob.p_eff);
        if k == 0 {
            self.u_f_fro = 0.0;
            self.u_eff_mag = ws.pre.u_shift_mag + self.active_w_input_scale + 1e-30;
            return 0.0;
        }
        let pad_p4 = 1.0 + higham_gamma_kkt(p_eff + 4);
        let pad_k4 = 1.0 + higham_gamma_kkt(k + 4);
        let pad_n4 = 1.0 + higham_gamma_kkt(n_red + 4);
        let mut fl_fro_sq = 0.0f64;
        let mut sum_fl_row_l2 = 0.0f64;
        let mut sum_gl_abs = 0.0f64;
        let mut gl_sq = 0.0f64;
        for r in 0..k {
            let row = &ws.tier1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
            let mut r_sq = 0.0f64;
            for &v in row {
                r_sq = fmadd(v, v, r_sq);
            }
            fl_fro_sq += r_sq;
            sum_fl_row_l2 += r_sq.sqrt() * pad_p4;
            let g = ws.tier1.g_lam_tilde[r];
            sum_gl_abs += g.abs();
            gl_sq = fmadd(g, g, gl_sq);
        }
        let fl_fro = fl_fro_sq.sqrt() * (1.0 + higham_gamma_kkt(k * p_eff + 4));
        let gl_l2 = gl_sq.sqrt() * pad_k4;
        let uf_tri = pad_n4 * sum_fl_row_l2;
        let gu_tri = pad_n4 * pad_k4 * sum_gl_abs;

        let mut uf_ub = uf_tri;
        let mut gu_ub = gu_tri;
        if let Tier1Factor::Cholesky { source, .. } = self.factor {
            let (gen_scale, l_a_opt) = match source {
                CholSource::FreshGram => (
                    1.0,
                    (ws.tier1.arena_f64.len() >= 2 * k * k)
                        .then(|| &ws.tier1.arena_f64.as_slice()[k * k..2 * k * k]),
                ),
                CholSource::Rank1 { .. } => {
                    let _ = ws.parent_cache.ensure_last_child_l_a();
                    (self.gen_scale(), ws.parent_cache.last_child_l_a(k))
                }
            };
            if let Some(l_a) = l_a_opt {
                let dg_norm_ub =
                    gen_scale * (k as f64) * higham_gamma_kkt(3 * k + n_red + 12) * 1.05;
                let mut stack_y = [0.0f64; 32];
                let mut heap_y = Vec::new();
                let y_row: &mut [f64] = if p_eff <= 32 {
                    &mut stack_y[..p_eff]
                } else {
                    heap_y.resize(p_eff, 0.0);
                    &mut heap_y[..]
                };
                let mut yf_sq = 0.0f64;
                let mut yg_sq = 0.0f64;
                for c in 0..k {
                    y_row.fill(0.0);
                    let mut yg_c = 0.0f64;
                    for r in c..k {
                        let l_rc = l_a[r * k + c];
                        yg_c = fmadd(l_rc, ws.tier1.g_lam_tilde[r], yg_c);
                        let fl_r = &ws.tier1.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
                        for t in 0..p_eff {
                            y_row[t] = fmadd(l_rc, fl_r[t], y_row[t]);
                        }
                    }
                    yg_sq = fmadd(yg_c, yg_c, yg_sq);
                    for &v in y_row.iter() {
                        yf_sq = fmadd(v, v, yf_sq);
                    }
                }
                let pad_lf = higham_gamma_kkt(k) * (k as f64).sqrt() + dg_norm_ub.sqrt();
                let uf_chol =
                    (1.0 + higham_gamma_kkt(k * p_eff + 4)) * yf_sq.sqrt() + pad_lf * fl_fro;
                let gu_chol = (1.0 + higham_gamma_kkt(k + 4)) * yg_sq.sqrt() + pad_lf * gl_l2;
                if uf_chol.is_finite() {
                    uf_ub = uf_chol.min(uf_tri);
                }
                if gu_chol.is_finite() {
                    gu_ub = gu_chol.min(gu_tri);
                }
            }
        }
        let u64_half = 0.5 * f64::EPSILON;
        let upost_ub = uf_ub.hypot(gu_ub) * (1.0 + 4.0 * u64_half);
        self.u_f_fro = uf_ub;
        self.u_eff_mag =
            upost_ub + ws.pre.u_shift_mag + self.u_lam_contrib + self.active_w_input_scale + 1e-30;
        sum_fl_row_l2
    }

    /// Accumulate whitened primal law `(f_u, g_u)` when not already populated by MGS-QR,
    /// and derive componentwise primal bounds if `comp_dual_ok` is already active.
    pub(crate) fn ensure_u_law_and_comp(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
    ) {
        self.ensure_u_law_and_comp_parts(prob, &ws.pre, &mut ws.tier1);
    }

    pub(crate) fn ensure_u_law_and_comp_parts(
        &mut self,
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        t1: &mut Tier1Scratch,
    ) {
        if !self.u_law_ready {
            if self.k == 0 {
                t1.f_u.resize(prob.n_red * prob.p_eff, 0.0);
                t1.f_u.fill(0.0);
                t1.g_u.resize(prob.n_red, 0.0);
                t1.g_u.fill(0.0);
                self.u_f_fro = 0.0;
                self.u_eff_mag = pre.u_shift_mag + self.active_w_input_scale + 1e-30;
            } else {
                let (uf, upost) = accumulate_tier1_u_law(
                    &pre.a_u_unit,
                    &t1.active_idx,
                    &t1.f_lam_tilde,
                    &t1.g_lam_tilde,
                    prob.n_red,
                    prob.p_eff,
                    &mut t1.f_u,
                    &mut t1.g_u,
                );
                self.u_f_fro = uf;
                self.u_eff_mag = upost
                    + pre.u_shift_mag
                    + self.u_lam_contrib
                    + self.active_w_input_scale
                    + 1e-30;
            }
            self.u_law_ready = true;
        }
        if self.comp_dual_ok && self.comp_inact_params.is_none() && !self.is_mgs_qr() {
            self.comp_inact_params = Some(compute_comp_primal_parts(prob, pre, self.cond_lh, t1));
        }
    }

    /// Compute componentwise Higham/Skeel bounds on-demand for Cholesky, Rank-1, MGS-QR, or `k == 0`.
    pub(crate) fn compute_comp_bounds(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
    ) -> Option<(f64, f64, f64)> {
        if !self.u_law_ready {
            self.ensure_u_law_and_comp(prob, ws);
        }
        if self.comp_inact_params.is_some() {
            return self.comp_inact_params;
        }
        let k = self.k;
        match self.factor {
            Tier1Factor::MgsQr { .. } => {
                self.try_mgs_comp_bounds_parts(prob, &ws.pre, &mut ws.mgs, &mut ws.tier1)
            }
            Tier1Factor::ZeroActive => {
                let params = compute_comp_primal_parts(prob, &ws.pre, self.cond_lh, &mut ws.tier1);
                self.comp_dual_ok = true;
                self.comp_inact_params = Some(params);
                Some(params)
            }
            Tier1Factor::Cholesky { source, .. } => {
                let gen_scale = self.gen_scale();
                let dual_ok = match source {
                    CholSource::FreshGram if ws.tier1.arena_f64.len() >= 3 * k * k => {
                        let t1 = &mut ws.tier1;
                        compute_chol_comp_dual_parts(
                            prob,
                            &ws.pre,
                            self.cond_lh,
                            &t1.active_idx,
                            &t1.f_lam_tilde,
                            &t1.g_lam_tilde,
                            &t1.arena_f64.as_slice()[k * k..2 * k * k],
                            Some(&t1.arena_f64.as_slice()[2 * k * k..3 * k * k]),
                            1.0,
                            &mut t1.comp,
                        )
                    }
                    CholSource::Rank1 { .. } => {
                        let _ = ws.parent_cache.ensure_last_child_l_a();
                        let l_a = ws.parent_cache.last_child_l_a(k)?;
                        let t1 = &mut ws.tier1;
                        compute_chol_comp_dual_parts(
                            prob,
                            &ws.pre,
                            self.cond_lh,
                            &t1.active_idx,
                            &t1.f_lam_tilde,
                            &t1.g_lam_tilde,
                            l_a,
                            None,
                            gen_scale,
                            &mut t1.comp,
                        )
                    }
                    _ => false,
                };
                if !dual_ok {
                    return None;
                }
                let params = compute_comp_primal_parts(prob, &ws.pre, self.cond_lh, &mut ws.tier1);
                self.comp_dual_ok = true;
                self.comp_inact_params = Some(params);
                Some(params)
            }
        }
    }

    fn emit_dual_rows_with_bufs(
        &mut self,
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        mgs: &mut MgsQrScratch,
        v: &mut Tier1RowViews<'_>,
        dst: &mut RowBufs<'_>,
    ) -> ConstRowOutcome {
        if self.k == 0 {
            return ConstRowOutcome::Ok;
        }
        let p_eff = prob.p_eff;
        let start_row = dst.b_rhs.len();
        let is_mgs = self.is_mgs_qr();
        let d_fac_dw = if is_mgs {
            2.0 * pre.whiten_c_w(prob)
        } else {
            0.0
        };
        let inv_r_fro = if is_mgs {
            self.inv_r_fro2.max(0.0).sqrt()
        } else {
            0.0
        };
        let amp_dual = if is_mgs { 0.0 } else { self.amp_dual };
        loop {
            let mgs_per_row = is_mgs.then_some((
                mgs.row_rinv_l2.as_slice(),
                mgs.row_dual_base.as_slice(),
                d_fac_dw,
                inv_r_fro,
            ));
            let dual_comp = self.comp_dual_ok.then_some(v.comp.err_lam.as_slice());
            let out = emit_tier1_dual_rows_unit_inner(
                v.active_idx,
                v.f_lam_tilde,
                v.g_lam_tilde,
                p_eff,
                amp_dual,
                mgs_per_row,
                dual_comp,
                self.active_w_input_scale,
                pre.u_shift_mag,
                dst.a_rows,
                dst.b_rhs,
                dst.row_err,
                dst.raw_grad_norm.as_deref_mut(),
                dst.row_kinds,
            );
            if matches!(out, ConstRowOutcome::Ambiguous)
                && self.try_mgs_comp_bounds_views(prob, pre, mgs, v).is_some()
            {
                dst.truncate(start_row, p_eff);
                continue;
            }
            return out;
        }
    }

    pub(crate) fn emit_dual_rows_into_sys(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
        sys: &mut KktSystem,
        record_grad_norm: bool,
    ) -> ConstRowOutcome {
        let mut v = ws.tier1.as_row_views();
        let mut dst = RowBufs::from_sys(sys, record_grad_norm);
        self.emit_dual_rows_with_bufs(prob, &ws.pre, &mut ws.mgs, &mut v, &mut dst)
    }

    pub(crate) fn emit_dual_rows_into_lazy(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
    ) -> ConstRowOutcome {
        let (mut v, mut dst) = ws.tier1.split_row_views_and_lazy();
        self.emit_dual_rows_with_bufs(prob, &ws.pre, &mut ws.mgs, &mut v, &mut dst)
    }

    #[inline]
    pub(crate) fn inact_comp_err<'a>(
        &self,
        pre: &'a ProblemKktPrecomp,
        comp: &'a CompScratch,
    ) -> Option<ComponentwiseRowErr<'a>> {
        self.comp_inact_params
            .map(|(c_w, c_self, dense_u_err)| ComponentwiseRowErr {
                w_input_scale: &pre.w_input_scale,
                err_u_tot: &comp.err_u_tot,
                u_box_mag: &comp.u_box_mag,
                c_w,
                c_self,
                dense_u_err,
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn append_inactive_rows_with_bufs(
        &mut self,
        prob: &NormalizedProblem<'_>,
        pre: &ProblemKktPrecomp,
        mgs: &mut MgsQrScratch,
        v: &mut Tier1RowViews<'_>,
        tighten_dual_range: Option<(usize, usize)>,
        dst: &mut RowBufs<'_>,
    ) -> ConstRowOutcome {
        let (m_ineq, n_red, p_eff) = (prob.m_ineq, prob.n_red, prob.p_eff);
        let inact_start = dst.b_rhs.len();
        loop {
            let inact_comp = self.inact_comp_err(pre, v.comp);
            let out = append_tier1_inactive_rows_unit(
                pre,
                v.f_u,
                v.g_u,
                v.is_active,
                m_ineq,
                n_red,
                p_eff,
                self.amp,
                self.u_eff_mag,
                inact_comp,
                dst.a_rows,
                dst.b_rhs,
                dst.row_err,
                dst.raw_grad_norm.as_deref_mut(),
                dst.row_kinds,
                v.inactive_ids,
            );
            if matches!(out, ConstRowOutcome::Ambiguous)
                && self.try_mgs_comp_bounds_views(prob, pre, mgs, v).is_some()
            {
                if let Some((d_start, d_end)) = tighten_dual_range {
                    tighten_dual_row_errs_slice(
                        v.active_idx,
                        v.f_lam_tilde,
                        v.g_lam_tilde,
                        &v.comp.err_lam,
                        dst.row_kinds,
                        dst.row_err,
                        d_start,
                        d_end,
                        p_eff,
                    );
                }
                dst.truncate(inact_start, p_eff);
                continue;
            }
            return out;
        }
    }

    pub(crate) fn append_inactive_rows_into_sys(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
        sys: &mut KktSystem,
        record_grad_norm: bool,
    ) -> ConstRowOutcome {
        let mut v = ws.tier1.as_row_views();
        let mut dst = RowBufs::from_sys(sys, record_grad_norm);
        self.append_inactive_rows_with_bufs(prob, &ws.pre, &mut ws.mgs, &mut v, None, &mut dst)
    }

    pub(crate) fn append_inactive_rows_into_lazy(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
        dual_range: (usize, usize),
    ) -> ConstRowOutcome {
        let (mut v, mut dst) = ws.tier1.split_row_views_and_lazy();
        self.append_inactive_rows_with_bufs(
            prob,
            &ws.pre,
            &mut ws.mgs,
            &mut v,
            Some(dual_range),
            &mut dst,
        )
    }

    #[inline]
    pub(crate) fn tighten_emitted_dual_row_errs(
        &self,
        ws: &mut KktWorkspace,
        start: usize,
        end: usize,
        p_eff: usize,
    ) {
        let t1 = &mut ws.tier1;
        tighten_dual_row_errs_slice(
            &t1.active_idx,
            &t1.f_lam_tilde,
            &t1.g_lam_tilde,
            &t1.comp.err_lam,
            &t1.lazy.row_kinds,
            &mut t1.lazy.row_err,
            start,
            end,
            p_eff,
        );
    }

    /// Tighten high-error rows (`ws.tier1.lazy.row_err[r] > err_gate`) in place using componentwise
    /// Tier-1 Higham bounds without re-factorizing.
    pub(crate) fn tighten_emitted_rows_comp(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
        q_cur: usize,
        err_gate: f64,
    ) -> Option<(f64, f64, f64)> {
        let params = self.compute_comp_bounds(prob, ws)?;
        let (c_w, c_self, dense_u_err) = params;
        let (n_red, p_eff) = (prob.n_red, prob.p_eff);
        let c_dual_self = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;
        let pre = &*ws.pre;
        let t1 = &mut ws.tier1;
        for r in 0..q_cur {
            let cur_err = t1.lazy.row_err[r];
            if cur_err <= err_gate {
                continue;
            }
            let gn = t1.lazy.raw_grad_norm[r];
            if !(gn > 0.0 && gn.is_finite()) {
                continue;
            }
            let inv_exact = 1.0 / gn;
            let comp_norm = match t1.lazy.row_kinds[r] {
                RowKind::Dual(act_u32) => {
                    let Some(slot) = t1.active_idx.iter().position(|&x| x == act_u32 as usize)
                    else {
                        continue;
                    };
                    (t1.comp.err_lam[slot] + c_dual_self * (gn + t1.g_lam_tilde[slot].abs()))
                        * inv_exact
                }
                RowKind::Inactive(inact_u32) => {
                    let i = inact_u32 as usize;
                    if pre.a_u_norms[i] <= 0.0 {
                        continue;
                    }
                    let au = &pre.a_u_unit[i * n_red..(i + 1) * n_red];
                    let err_u_row =
                        (0..n_red).fold(0.0f64, |s, d| fmadd(au[d].abs(), t1.comp.err_u_tot[d], s));
                    (c_w * pre.w_input_scale[i] + err_u_row + dense_u_err) * inv_exact
                        + c_self * (1.0 + t1.lazy.b_rhs[r].abs())
                }
                RowKind::DomainPoly(_) | RowKind::DomainBox(_, _) => continue,
            };
            if comp_norm.is_finite() && comp_norm < cur_err {
                t1.lazy.row_err[r] = comp_norm;
            }
        }
        Some(params)
    }

    #[inline]
    pub(crate) fn ensure_export_comp_bounds(
        &mut self,
        prob: &NormalizedProblem<'_>,
        ws: &mut KktWorkspace,
        r_cut: f64,
    ) {
        if self.comp_inact_params.is_some() {
            return;
        }
        let err_est_dual = self.amp_dual * (self.active_w_input_scale + ws.pre.u_shift_mag);
        let err_est_inact = self.amp * self.u_eff_mag;
        let need = if self.is_mgs_qr() {
            !self.mgs_comp_attempted && (err_est_dual > 0.05 * r_cut || err_est_inact > 1e-5)
        } else {
            err_est_dual > 1e-4 || err_est_inact > 1e-4
        };
        if need {
            let _ = self.compute_comp_bounds(prob, ws);
        }
    }

    pub(crate) fn export_cached_factor(
        &self,
        prob: &NormalizedProblem<'_>,
        ws: &KktWorkspace,
        include_matrix: bool,
    ) -> CachedTier1Factor {
        let k = self.k;
        let eff_cond_lh = ws.pre.eff_cond_lh(prob);
        match self.factor {
            Tier1Factor::ZeroActive => CachedTier1Factor::None,
            Tier1Factor::MgsQr { r_min, r_max } => CachedTier1Factor::MgsQr {
                r_a: if include_matrix
                    && k > 0
                    && FactorReusePolicy::can_cache_fresh(
                        true,
                        r_min,
                        self.inv_r_fro2,
                        eff_cond_lh,
                        prob.cond_l_h,
                    )
                    && ws.mgs.r.len() >= k * k
                {
                    ws.mgs.r[..k * k].to_vec()
                } else {
                    Vec::new()
                },
                r_min,
                r_max,
                inv_r_fro2: self.inv_r_fro2,
            },
            Tier1Factor::Cholesky {
                source: CholSource::FreshGram,
                min_d,
                max_d,
            } if include_matrix
                && k > 0
                && FactorReusePolicy::can_cache_fresh(
                    false,
                    min_d,
                    self.inv_r_fro2,
                    eff_cond_lh,
                    prob.cond_l_h,
                )
                && ws.tier1.arena_f64.len() >= 2 * k * k =>
            {
                CachedTier1Factor::Cholesky {
                    l_a: ws.tier1.arena_f64.as_slice()[k * k..2 * k * k].to_vec(),
                    min_d,
                    max_d,
                    inv_r_fro2: self.inv_r_fro2,
                    gen: 0,
                }
            }
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { gen },
                min_d,
                max_d,
            } if include_matrix
                && k > 0
                && FactorReusePolicy::can_export_rank1_child(
                    gen,
                    min_d,
                    self.inv_r_fro2,
                    self.amp,
                    self.amp_dual,
                    ws.pre.whiten_c_w(prob),
                ) =>
            {
                let mut l_a = Vec::new();
                if ws.parent_cache.export_last_child_l_a(&mut l_a) {
                    CachedTier1Factor::Cholesky {
                        l_a,
                        min_d,
                        max_d,
                        inv_r_fro2: self.inv_r_fro2,
                        gen,
                    }
                } else {
                    CachedTier1Factor::None
                }
            }
            Tier1Factor::Cholesky { .. } => CachedTier1Factor::None,
        }
    }

    /// Append the active Gram triangular factor matrix directly into `out` (zero temporary `Vec`),
    /// returning `(factor_kind, factor_has_mat, factor_gen, factor_min_d, factor_max_d)`.
    pub(crate) fn append_factor_mat_into(
        &self,
        prob: &NormalizedProblem<'_>,
        ws: &KktWorkspace,
        out: &mut Vec<f64>,
    ) -> (DualFactorKind, bool, u8, f64, f64) {
        let k = self.k;
        let eff_cond_lh = ws.pre.eff_cond_lh(prob);
        match self.factor {
            Tier1Factor::ZeroActive => (DualFactorKind::None, false, 0, 0.0, 0.0),
            Tier1Factor::MgsQr { r_min, r_max } => {
                if k > 0
                    && FactorReusePolicy::can_cache_fresh(
                        true,
                        r_min,
                        self.inv_r_fro2,
                        eff_cond_lh,
                        prob.cond_l_h,
                    )
                    && ws.mgs.r.len() >= k * k
                {
                    out.extend_from_slice(&ws.mgs.r[..k * k]);
                    (DualFactorKind::MgsQr, true, 0, r_min, r_max)
                } else {
                    (DualFactorKind::MgsQr, false, 0, r_min, r_max)
                }
            }
            Tier1Factor::Cholesky {
                source: CholSource::FreshGram,
                min_d,
                max_d,
            } if k > 0
                && FactorReusePolicy::can_cache_fresh(
                    false,
                    min_d,
                    self.inv_r_fro2,
                    eff_cond_lh,
                    prob.cond_l_h,
                )
                && ws.tier1.arena_f64.len() >= 2 * k * k =>
            {
                out.extend_from_slice(&ws.tier1.arena_f64.as_slice()[k * k..2 * k * k]);
                (DualFactorKind::Cholesky, true, 0, min_d, max_d)
            }
            Tier1Factor::Cholesky {
                source: CholSource::Rank1 { gen },
                min_d,
                max_d,
            } if k > 0
                && FactorReusePolicy::can_export_rank1_child(
                    gen,
                    min_d,
                    self.inv_r_fro2,
                    self.amp,
                    self.amp_dual,
                    ws.pre.whiten_c_w(prob),
                ) =>
            {
                let len_before = out.len();
                if ws.parent_cache.append_last_child_l_a(out) && out.len() == len_before + k * k {
                    (DualFactorKind::Cholesky, true, gen, min_d, max_d)
                } else {
                    out.truncate(len_before);
                    (DualFactorKind::None, false, 0, 0.0, 0.0)
                }
            }
            Tier1Factor::Cholesky { .. } => (DualFactorKind::None, false, 0, 0.0, 0.0),
        }
    }

    pub(crate) fn refresh_parent_cache(
        &self,
        prob: &NormalizedProblem<'_>,
        key: &ActiveSetKey,
        ws: &mut KktWorkspace,
    ) {
        let k = self.k;
        if k == 0 {
            return;
        }
        let eff_cond_lh = ws.pre.eff_cond_lh(prob);
        let (tri, min_d, max_d) = match self.factor {
            Tier1Factor::Cholesky {
                source: CholSource::FreshGram,
                min_d,
                max_d,
            } if ws.tier1.arena_f64.len() >= 2 * k * k => (
                Tier1TriFactor::Cholesky(&ws.tier1.arena_f64.as_slice()[k * k..2 * k * k]),
                min_d,
                max_d,
            ),
            Tier1Factor::MgsQr { r_min, r_max }
                if FactorReusePolicy::can_cache_fresh(
                    true,
                    r_min,
                    self.inv_r_fro2,
                    eff_cond_lh,
                    prob.cond_l_h,
                ) && ws.mgs.r.len() >= k * k =>
            {
                (Tier1TriFactor::MgsQr(&ws.mgs.r[..k * k]), r_min, r_max)
            }
            _ => return,
        };
        ws.parent_cache.refresh(
            key,
            &ws.tier1.active_idx,
            tri,
            &ws.tier1.f_lam_tilde,
            &ws.tier1.g_lam_tilde,
            min_d,
            max_d,
            self.inv_r_fro2,
            prob.p_eff,
            eff_cond_lh,
            prob.cond_l_h,
        );
    }

    fn learn_clause_from_const_row(
        &self,
        ws: &mut KktWorkspace,
        prof: Option<&mut PhaseProfiler>,
        fail: ConstFail,
    ) -> bool {
        if (matches!(fail, ConstFail::DualSlot(_)) && self.k == 0)
            || !ws
                .cache
                .clause_cache
                .try_consume_learn_budget(&ws.tier1.active_idx)
        {
            return false;
        }
        self.ensure_rank1_child_l_a(ws);
        let pre = &*ws.pre;
        let Some(gram) = self.tri_factor_from_parts(&ws.tier1, &ws.mgs, &ws.parent_cache) else {
            return false;
        };
        let learned = ws.cache.clause_cache.learn_from_const_row(
            &ws.tier1.active_idx,
            Some(gram),
            fail,
            &pre.a_u_unit,
            &pre.a_u_norms,
            &pre.w_const_unit,
            &pre.w_th_unit,
            &pre.w_input_scale,
            pre.eq.as_ref(),
            ws.cache.shared_clauses.as_deref(),
        );
        record_clause_learned(learned, prof)
    }

    pub(crate) fn learn_clause_from_const_dual(
        &self,
        ws: &mut KktWorkspace,
        prof: Option<&mut PhaseProfiler>,
        failed_slot: usize,
    ) -> bool {
        self.learn_clause_from_const_row(ws, prof, ConstFail::DualSlot(failed_slot))
    }

    pub(crate) fn learn_clause_from_const_inact(
        &self,
        ws: &mut KktWorkspace,
        prof: Option<&mut PhaseProfiler>,
        failed_ineq: usize,
    ) -> bool {
        self.learn_clause_from_const_row(ws, prof, ConstFail::InactiveIneq(failed_ineq))
    }

    pub(crate) fn learn_clause_from_lp(
        &self,
        ws: &mut KktWorkspace,
        prof: Option<&mut PhaseProfiler>,
        row_kinds_and_norms: Option<(&[RowKind], Option<&[f64]>)>,
        has_f_u: bool,
        row_offset: usize,
    ) -> bool {
        if self.k == 0
            || ws.cheb_scratch.cert_rows.is_empty()
            || !ws
                .cache
                .clause_cache
                .try_consume_learn_budget(&ws.tier1.active_idx)
        {
            return false;
        }
        {
            let kinds =
                row_kinds_and_norms.map_or(ws.tier1.lazy.row_kinds.as_slice(), |(rk, _)| rk);
            let mut has_dual_or_inact = false;
            for &(orig_u32, y_q) in &ws.cheb_scratch.cert_rows {
                if !y_q.is_finite() || y_q <= 0.0 {
                    continue;
                }
                let Some(row_idx) = (orig_u32 as usize).checked_add(row_offset) else {
                    return false;
                };
                let Some(&rk) = kinds.get(row_idx) else {
                    return false;
                };
                match rk {
                    RowKind::DomainPoly(_) => return false,
                    RowKind::DomainBox(_, _) => {}
                    RowKind::Dual(_) => {
                        has_dual_or_inact = true;
                    }
                    RowKind::Inactive(_) => {
                        if !has_f_u {
                            return false;
                        }
                        has_dual_or_inact = true;
                    }
                }
            }
            if !has_dual_or_inact {
                return false;
            }
        }
        self.ensure_rank1_child_l_a(ws);
        let pre = &*ws.pre;
        let Some(gram) = self.tri_factor_from_parts(&ws.tier1, &ws.mgs, &ws.parent_cache) else {
            return false;
        };
        let (kinds, raw_grad_norms) = match row_kinds_and_norms {
            Some((rk, gn)) => (rk, gn),
            None => (
                ws.tier1.lazy.row_kinds.as_slice(),
                Some(ws.tier1.lazy.raw_grad_norm.as_slice()),
            ),
        };
        let f_u_slice: &[f64] = if has_f_u { &ws.tier1.f_u } else { &[] };
        let learned = ws.cache.clause_cache.learn_from_kkt_farkas(
            &ws.tier1.active_idx,
            gram,
            &ws.tier1.f_lam_tilde,
            f_u_slice,
            &ws.cheb_scratch.cert_rows,
            row_offset,
            kinds,
            raw_grad_norms,
            &pre.a_u_unit,
            &pre.a_u_norms,
            &pre.w_const_unit,
            &pre.w_th_unit,
            &pre.w_input_scale,
            pre.eq.as_ref(),
            ws.cache.shared_clauses.as_deref(),
        );
        record_clause_learned(learned, prof)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn tighten_dual_row_errs_slice(
    active_idx: &[usize],
    f_lam_tilde: &[f64],
    g_lam_tilde: &[f64],
    comp_err_lam: &[f64],
    row_kinds: &[RowKind],
    row_err: &mut [f64],
    start: usize,
    end: usize,
    p_eff: usize,
) {
    let c_dual_self = 8.0 * ((p_eff + 4) as f64) * f64::EPSILON;
    for r in start..end {
        if let RowKind::Dual(act_u32) = row_kinds[r] {
            let act = act_u32 as usize;
            if let Some(slot) = active_idx.iter().position(|&x| x == act) {
                let frow = &f_lam_tilde[slot * p_eff..(slot + 1) * p_eff];
                let gn = frow.iter().fold(0.0f64, |s, &v| fmadd(v, v, s)).sqrt();
                if gn > 0.0 && gn.is_finite() {
                    let comp_norm =
                        (comp_err_lam[slot] + c_dual_self * (gn + g_lam_tilde[slot].abs())) / gn;
                    if comp_norm.is_finite() && comp_norm < row_err[r] {
                        row_err[r] = comp_norm;
                    }
                }
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tier1LawMode {
    CandidateEval,
    CoverOnly,
    DualOnly,
    Full,
}

pub(crate) enum Tier1BuildOutcome {
    Built(KktSystem, Tier1SolvedActive),
    BoxInfeasible(KktSystem, bool),
    StructuralLicq(Option<LicqCircuitEntry>),
    Escalate,
}

pub(crate) fn build_tier1_halfspaces(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    ws: &mut KktWorkspace,
    refresh_parent: bool,
    law_mode: Tier1LawMode,
    r_cut: f64,
    force_mgs: bool,
) -> Tier1BuildOutcome {
    let mut solved =
        match factor_and_solve_tier1_active(prob, key, false, force_mgs, true, r_cut, ws, None) {
            Tier1ActiveOutcome::Solved(s) => s,
            Tier1ActiveOutcome::StructuralLicq(rec) => {
                return Tier1BuildOutcome::StructuralLicq(rec)
            }
            Tier1ActiveOutcome::Escalate => return Tier1BuildOutcome::Escalate,
        };
    if refresh_parent {
        solved.refresh_parent_cache(prob, key, ws);
    }

    let (mut sys, record_grad_norm) = prepare_tier1_sys(ws, key, prob);
    let make_box_infeas = |ws: &KktWorkspace, learned: bool| {
        let mut s = KktSystem::empty(key.clone(), prob.p_eff);
        s.active_ineq.extend_from_slice(&ws.tier1.active_idx);
        Tier1BuildOutcome::BoxInfeasible(s, learned)
    };

    match solved.emit_dual_rows_into_sys(prob, ws, &mut sys, record_grad_norm) {
        ConstRowOutcome::Ok => {}
        ConstRowOutcome::Infeasible(infeas_opt) if law_mode == Tier1LawMode::CandidateEval => {
            ws.recycle_sys(sys);
            let learned = infeas_opt
                .is_some_and(|(r_slot, _)| solved.learn_clause_from_const_dual(ws, None, r_slot));
            return make_box_infeas(ws, learned);
        }
        ConstRowOutcome::Infeasible(_) | ConstRowOutcome::Ambiguous => {
            ws.recycle_sys(sys);
            return Tier1BuildOutcome::Escalate;
        }
    }

    solved.ensure_u_law_and_comp(prob, ws);
    mark_active_flags(&mut ws.tier1.is_active, prob.m_ineq, &ws.tier1.active_idx);

    match solved.append_inactive_rows_into_sys(prob, ws, &mut sys, record_grad_norm) {
        ConstRowOutcome::Ok => {}
        ConstRowOutcome::Infeasible(infeas_opt) if law_mode == Tier1LawMode::CandidateEval => {
            ws.recycle_sys(sys);
            let learned = infeas_opt.is_some_and(|(inact_j, _)| {
                solved.learn_clause_from_const_inact(ws, None, inact_j)
            });
            return make_box_infeas(ws, learned);
        }
        ConstRowOutcome::Infeasible(_) | ConstRowOutcome::Ambiguous => {
            ws.recycle_sys(sys);
            return Tier1BuildOutcome::Escalate;
        }
    }

    let factor = solved.export_cached_factor(prob, ws, law_mode != Tier1LawMode::CoverOnly);
    finish_tier1_sys(
        prob,
        record_grad_norm,
        &ws.tier1.active_idx,
        solved.amp_dual,
        solved.inv_r_fro2,
        solved.u_f_fro,
        factor,
        &mut sys,
    );

    let parent_ready =
        refresh_parent && ws.parent_cache.valid && ws.parent_cache.parent_key == *key;
    if matches!(law_mode, Tier1LawMode::DualOnly | Tier1LawMode::Full) {
        materialize_ws_tier1_laws_into_sys(
            prob,
            ws,
            law_mode == Tier1LawMode::Full || !parent_ready,
            &mut sys,
        );
    }
    Tier1BuildOutcome::Built(sys, solved)
}

#[inline]
pub fn append_domain_poly_rows(
    prob: &NormalizedProblem<'_>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    row_kinds: &mut Vec<RowKind>,
) {
    let p_eff = prob.p_eff;
    for c in 0..prob.k_th_norm {
        a_rows.extend_from_slice(&prob.a_th_norm[c * p_eff..(c + 1) * p_eff]);
        b_rhs.push(prob.b_th_norm[c]);
        let err_c = prob.b_th_norm_err.get(c).copied().unwrap_or(f64::INFINITY);
        row_err_norm.push(if err_c.is_finite() {
            err_c.max(4e-15)
        } else {
            f64::INFINITY
        });
        row_kinds.push(RowKind::DomainPoly(c as u32));
    }
}

#[inline]
pub fn append_unit_box_rows(
    p_eff: usize,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    row_kinds: &mut Vec<RowKind>,
) {
    for j in 0..p_eff {
        for sgn in [1i8, -1i8] {
            for k in 0..p_eff {
                a_rows.push(if k == j { sgn as f64 } else { 0.0 });
            }
            b_rhs.push(1.0);
            row_err_norm.push(0.0);
            row_kinds.push(RowKind::DomainBox(j as u16, sgn));
        }
    }
}

pub fn append_domain_rows(
    prob: &NormalizedProblem<'_>,
    a_rows: &mut Vec<f64>,
    b_rhs: &mut Vec<f64>,
    row_err_norm: &mut Vec<f64>,
    row_kinds: &mut Vec<RowKind>,
) {
    append_domain_poly_rows(prob, a_rows, b_rhs, row_err_norm, row_kinds);
    append_unit_box_rows(prob.p_eff, a_rows, b_rhs, row_err_norm, row_kinds);
}
