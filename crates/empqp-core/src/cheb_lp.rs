//! Double-precision normalized Chebyshev ball linear programming solver and basis certifier.
//!
//! # Architectural Boundary
//! Solves the normalized inscribed-ball LP
//! `max r  s.t.  a_i^T theta + ||a_i||_2 r <= b_i,  theta in [-1, 1]^p`
//! with exact primal-dual radius certification `[r_lower_64, r_upper_64]`. Serves both as the
//! standalone `f64` Chebyshev solver and as the stack-allocated `f64` basis verifier/polisher
//! backing the mixed-precision `lp_f32` engine.
//!
//! # Key Types
//! - [`CenterVec`]: Inline stack buffer (`p <= 16`) with heap fallback (`p > 16`) for LP centers.
//! - [`ChebStatus`] & [`ChebLpResult`]: Chebyshev LP termination status, center `theta_c`, nominal
//!   `radius`, certified primal lower bound `r_lower_64`, and weak-duality upper bound `r_upper_64`.
//! - `BasisPolishScratch` & `PolishBasisOut`: Reusable `(p + 1) x (p + 1)` `PA = LU` factorization
//!   and 1-to-6 pivot `f64` basis polisher supporting arbitrary `p >= 1`.
//!
//! # Core Functions & Data Flow
//! - [`solve_chebyshev_ball_lp`] & [`solve_chebyshev_ball_lp_with_cert`]: Dispatch `p == 1` to the exact
//!   `O(q)` interval solver (`solve_cheb_1d_f64`) and `p >= 2` to `DualSimplexLp` initialized directly
//!   at a Phase-II dual-feasible unit-box corner, optionally exporting sparse Farkas dual rays on infeasibility.
//! - `compute_r_lower_64_pair` & [`crate::eft_cert::cert_below_from_y_f64`]: Certify primal slack lower
//!   bounds (subtracting optional `row_err_norm`) and dual weak-duality upper bounds.
//! - `polish_cheb_basis_f64`: Refines candidate `f32` bases in `f64` on the stack without cold Simplex restarts.

use std::borrow::Borrow;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::time::Instant;

use crate::cpu::fmadd;
use crate::eft::{two_prod, two_sum};
use crate::linalg::{cert_below_from_y_f64, neumaier_dot_with_err};
use crate::lp::{BasisVar, DualSimplexLp, LpStatus};

const MAX_P_INLINE: usize = 16;

/// Maximum basis dimension (`d = p + 1 <= 33`, supporting `p <= 32`) for [`PackedChebBasis`].
pub const PACKED_CHEB_BASIS_MAX_D: usize = 33;
/// Maximum logical row index encodable in a 14-bit [`PackedChebBasis`] slot (`0..=16383`).
pub const PACKED_CHEB_BASIS_MAX_IDX: usize = 16_383;
/// Sentinel row index in `warm_basis_io` indicating no valid warm-start or terminal basis.
pub const WARM_BASIS_INVALID: u32 = u32::MAX;

const PACKED_ROW_TAG_MASK: u16 = 0xC000;
const PACKED_ROW_IDX_MASK: u16 = 0x3FFF;
const PACKED_ROW_TAG_DUAL: u16 = 0 << 14;
const PACKED_ROW_TAG_INACTIVE: u16 = 1 << 14;
const PACKED_ROW_TAG_BOX: u16 = 2 << 14;
const PACKED_ROW_TAG_CUT: u16 = 3 << 14;

/// Decoded logical halfspace identity stored in one `u16` slot of [`PackedChebBasis`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PackedChebRow {
    Dual(u16),
    Inactive(u16),
    DomainBox(u8),
    DomainCut(u16),
}

/// Zero-allocation stack-resident logical Chebyshev LP basis (`68` bytes, supports `p <= 32`).
///
/// Each `u16` slot encodes a 2-bit logical kind tag in bits `14..16` and a 14-bit index in `0..14`:
/// - `00`: `Dual(idx < 16384)`
/// - `01`: `Inactive(idx < 16384)`
/// - `10`: `DomainBox(side < 64)` where `side = 2 * dim + usize::from(sign < 0)`
/// - `11`: `DomainCut(idx < 16384)`
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedChebBasis {
    pub rows: [u16; PACKED_CHEB_BASIS_MAX_D],
    pub len: u8,
}

const _: () = assert!(std::mem::size_of::<PackedChebBasis>() == 68);

impl Default for PackedChebBasis {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl PackedChebBasis {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            rows: [0u16; PACKED_CHEB_BASIS_MAX_D],
            len: 0,
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.rows[..(self.len as usize).min(PACKED_CHEB_BASIS_MAX_D)]
    }

    #[inline]
    pub const fn encode_dual(idx: usize) -> Option<u16> {
        if idx <= PACKED_CHEB_BASIS_MAX_IDX {
            Some(PACKED_ROW_TAG_DUAL | (idx as u16))
        } else {
            None
        }
    }

    #[inline]
    pub const fn encode_inactive(idx: usize) -> Option<u16> {
        if idx <= PACKED_CHEB_BASIS_MAX_IDX {
            Some(PACKED_ROW_TAG_INACTIVE | (idx as u16))
        } else {
            None
        }
    }

    #[inline]
    pub const fn encode_domain_box(side: usize) -> Option<u16> {
        if side < 64 {
            Some(PACKED_ROW_TAG_BOX | (side as u16))
        } else {
            None
        }
    }

    #[inline]
    pub const fn encode_domain_box_dim_sign(dim: usize, sign: i8) -> Option<u16> {
        if dim < 32 && (sign == 1 || sign == -1) {
            let side = (dim << 1) | if sign < 0 { 1 } else { 0 };
            Some(PACKED_ROW_TAG_BOX | (side as u16))
        } else {
            None
        }
    }

    #[inline]
    pub const fn encode_domain_cut(idx: usize) -> Option<u16> {
        if idx <= PACKED_CHEB_BASIS_MAX_IDX {
            Some(PACKED_ROW_TAG_CUT | (idx as u16))
        } else {
            None
        }
    }

    #[inline]
    pub const fn encode_row(row: PackedChebRow) -> Option<u16> {
        match row {
            PackedChebRow::Dual(i) => Self::encode_dual(i as usize),
            PackedChebRow::Inactive(i) => Self::encode_inactive(i as usize),
            PackedChebRow::DomainBox(s) => Self::encode_domain_box(s as usize),
            PackedChebRow::DomainCut(i) => Self::encode_domain_cut(i as usize),
        }
    }

    #[inline]
    pub const fn decode_slot(code: u16) -> Option<PackedChebRow> {
        let idx = code & PACKED_ROW_IDX_MASK;
        match code & PACKED_ROW_TAG_MASK {
            PACKED_ROW_TAG_DUAL => Some(PackedChebRow::Dual(idx)),
            PACKED_ROW_TAG_INACTIVE => Some(PackedChebRow::Inactive(idx)),
            PACKED_ROW_TAG_BOX => {
                if idx < 64 {
                    Some(PackedChebRow::DomainBox(idx as u8))
                } else {
                    None
                }
            }
            PACKED_ROW_TAG_CUT => Some(PackedChebRow::DomainCut(idx)),
            _ => None,
        }
    }

    #[inline]
    pub fn from_rows(logical_rows: &[PackedChebRow]) -> Option<Self> {
        let n = logical_rows.len();
        if n == 0 || n > PACKED_CHEB_BASIS_MAX_D {
            return None;
        }
        let mut out = Self::empty();
        for (k, &row) in logical_rows.iter().enumerate() {
            out.rows[k] = Self::encode_row(row)?;
        }
        out.len = n as u8;
        Some(out)
    }

    /// Flip `Inactive(idx) -> Dual(idx)` in place when constraint `idx` enters the active set.
    /// Returns the flipped slot index if present.
    #[inline]
    pub fn flip_inactive_to_dual(&mut self, idx: usize) -> Option<usize> {
        let src = Self::encode_inactive(idx)?;
        let dst = Self::encode_dual(idx)?;
        let n = (self.len as usize).min(PACKED_CHEB_BASIS_MAX_D);
        for k in 0..n {
            if self.rows[k] == src {
                self.rows[k] = dst;
                return Some(k);
            }
        }
        None
    }

    /// Flip `Dual(idx) -> Inactive(idx)` in place when constraint `idx` leaves the active set.
    /// Returns the flipped slot index if present.
    #[inline]
    pub fn flip_dual_to_inactive(&mut self, idx: usize) -> Option<usize> {
        let src = Self::encode_dual(idx)?;
        let dst = Self::encode_inactive(idx)?;
        let n = (self.len as usize).min(PACKED_CHEB_BASIS_MAX_D);
        for k in 0..n {
            if self.rows[k] == src {
                self.rows[k] = dst;
                return Some(k);
            }
        }
        None
    }

    /// Return a copy with `Inactive(idx) -> Dual(idx)` flipped when present.
    #[inline]
    pub fn flipped_inactive_to_dual(mut self, idx: usize) -> (Self, Option<usize>) {
        let slot = self.flip_inactive_to_dual(idx);
        (self, slot)
    }

    /// Return a copy with `Dual(idx) -> Inactive(idx)` flipped when present.
    #[inline]
    pub fn flipped_dual_to_inactive(mut self, idx: usize) -> (Self, Option<usize>) {
        let slot = self.flip_dual_to_inactive(idx);
        (self, slot)
    }

    /// Return a copy with a 1-exchange (`Dual(drop_idx) -> Inactive(drop_idx)` and
    /// `Inactive(add_idx) -> Dual(add_idx)`) flipped in place when present.
    #[inline]
    pub fn flipped_exchange(mut self, drop_idx: usize, add_idx: usize) -> (Self, Option<usize>) {
        let s_drop = self.flip_dual_to_inactive(drop_idx);
        let s_add = self.flip_inactive_to_dual(add_idx);
        (self, s_add.or(s_drop))
    }
}

/// Parameter-space point storing `p <= 16` coordinates inline without heap allocation.
#[derive(Clone)]
pub enum CenterVec {
    Inline { len: u8, buf: [f64; MAX_P_INLINE] },
    Heap(Vec<f64>),
}

impl CenterVec {
    #[inline]
    pub const fn new() -> Self {
        Self::Inline {
            len: 0,
            buf: [0.0; MAX_P_INLINE],
        }
    }

    #[inline]
    pub fn zeros(len: usize) -> Self {
        if len <= MAX_P_INLINE {
            Self::Inline {
                len: len as u8,
                buf: [0.0; MAX_P_INLINE],
            }
        } else {
            Self::Heap(vec![0.0; len])
        }
    }

    #[inline]
    pub fn from_slice(slice: &[f64]) -> Self {
        if slice.len() <= MAX_P_INLINE {
            let mut buf = [0.0f64; MAX_P_INLINE];
            buf[..slice.len()].copy_from_slice(slice);
            Self::Inline {
                len: slice.len() as u8,
                buf,
            }
        } else {
            Self::Heap(slice.to_vec())
        }
    }

    #[inline]
    pub fn from_vec(v: Vec<f64>) -> Self {
        if v.len() <= MAX_P_INLINE {
            Self::from_slice(&v)
        } else {
            Self::Heap(v)
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, buf } => &buf[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len as usize],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    pub fn into_vec(self) -> Vec<f64> {
        match self {
            Self::Inline { len, buf } => buf[..len as usize].to_vec(),
            Self::Heap(v) => v,
        }
    }

    #[inline]
    pub fn heap_capacity(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Heap(v) => v.capacity(),
        }
    }
}

impl Default for CenterVec {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for CenterVec {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl DerefMut for CenterVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f64] {
        self.as_mut_slice()
    }
}

impl AsRef<[f64]> for CenterVec {
    #[inline]
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl Borrow<[f64]> for CenterVec {
    #[inline]
    fn borrow(&self) -> &[f64] {
        self.as_slice()
    }
}

impl fmt::Debug for CenterVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl PartialEq for CenterVec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[f64]> for CenterVec {
    #[inline]
    fn eq(&self, other: &[f64]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[f64]> for CenterVec {
    #[inline]
    fn eq(&self, other: &&[f64]) -> bool {
        self.as_slice() == *other
    }
}

impl PartialEq<Vec<f64>> for CenterVec {
    #[inline]
    fn eq(&self, other: &Vec<f64>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl From<&[f64]> for CenterVec {
    #[inline]
    fn from(slice: &[f64]) -> Self {
        Self::from_slice(slice)
    }
}

impl From<Vec<f64>> for CenterVec {
    #[inline]
    fn from(v: Vec<f64>) -> Self {
        Self::from_vec(v)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChebStatus {
    Optimal,
    Infeasible,
    AmbiguousConstantRow { row_idx: usize },
    NumericalError,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChebLpResult {
    pub status: ChebStatus,
    pub center: CenterVec,
    pub radius: f64,
    pub r_lower_64: f64,
    pub r_upper_64: f64,
    pub dual_y: Vec<f64>,
    pub active_rows: Vec<usize>,
    pub iterations: usize,
}

impl ChebLpResult {
    #[inline]
    pub(crate) fn infeasible_fast(r_upper: f64, iterations: usize) -> Self {
        Self {
            status: ChebStatus::Infeasible,
            center: CenterVec::new(),
            radius: r_upper,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: r_upper,
            dual_y: Vec::new(),
            active_rows: Vec::new(),
            iterations,
        }
    }

    #[inline]
    pub(crate) fn numerical_error(p: usize, q: usize, iterations: usize) -> Self {
        Self {
            status: ChebStatus::NumericalError,
            center: CenterVec::zeros(p),
            radius: f64::NEG_INFINITY,
            r_lower_64: f64::NEG_INFINITY,
            r_upper_64: f64::INFINITY,
            dual_y: vec![0.0; q],
            active_rows: Vec::new(),
            iterations,
        }
    }
}

impl DualSimplexLp {
    /// Analytically initialize exact `cond(B) == 1` Phase-II basis `{+e_0, -e_0, +e_1..+e_{p-1}}` (0 Phase-I!).
    pub(crate) fn init_cheb_box_basis(&mut self, p: usize, box_rows: &[usize]) {
        let d = p + 1;
        debug_assert_eq!(self.d, d);
        debug_assert_eq!(box_rows.len(), d);
        self.basis.clear();
        self.locked.clear();
        for &r in box_rows {
            self.basis.push(BasisVar::Real(r));
            self.locked.push(false);
        }
        self.inv_b.resize(d * d, 0.0);
        self.inv_b.fill(0.0);
        self.y_b.resize(d, 0.0);
        self.y_b.fill(0.0);
        self.x.resize(d, 0.0);
        self.inv_b[0] = 0.5;
        self.inv_b[p] = 0.5;
        self.inv_b[d] = -0.5;
        self.inv_b[d + p] = 0.5;
        for j in 1..p {
            self.inv_b[j] = -0.5;
            self.inv_b[d + j] = -0.5;
            self.inv_b[(j + 1) * d + j] = 1.0;
        }
        self.y_b[0] = 0.5;
        self.y_b[1] = 0.5;
        self.c.copy_from_slice(&self.c_orig);
        self.perturbed = false;
        self.has_phase2_basis = true;
        self.recompute_x(false);
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum BoxScreen {
    None,
    InfeasOnly,
    InfeasAndRedundant,
}

pub(crate) enum RowClass {
    Keep { norm: f64 },
    Redundant,
    Terminal { res: ChebLpResult, cert_weight: f64 },
}

/// Shared `f64` constant-row pre-filter + optional 0-pivot single-row `[-1, 1]^p` box screen.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_cheb_row_f64(
    row: &[f64],
    b_val: f64,
    err_opt: Option<f64>,
    orig_idx: usize,
    q_tot: usize,
    p: usize,
    unit_rows: bool,
    box_screen: BoxScreen,
) -> RowClass {
    if !b_val.is_finite() || err_opt.is_some_and(|e| !e.is_finite()) {
        return RowClass::Terminal {
            res: ChebLpResult::numerical_error(p, q_tot, 0),
            cert_weight: 0.0,
        };
    }
    let (mut norm2, mut a_inf, mut a_l1) = (0.0f64, 0.0f64, 0.0f64);
    for &v in row {
        if !v.is_finite() {
            return RowClass::Terminal {
                res: ChebLpResult::numerical_error(p, q_tot, 0),
                cert_weight: 0.0,
            };
        }
        if !unit_rows {
            norm2 = fmadd(v, v, norm2);
        }
        let av = v.abs();
        a_inf = a_inf.max(av);
        a_l1 += av;
    }
    let norm = if unit_rows {
        if a_l1 == 0.0 {
            0.0
        } else {
            1.0
        }
    } else if a_inf > 1e150 || (a_inf > 0.0 && a_inf < 1e-150) {
        let inv_s = 1.0 / a_inf;
        let mut scaled_sq = 0.0f64;
        for &v in row {
            let sv = v * inv_s;
            scaled_sq = fmadd(sv, sv, scaled_sq);
        }
        a_inf * scaled_sq.sqrt()
    } else if (norm2 - 1.0).abs() <= 2.0 * f64::EPSILON {
        1.0
    } else {
        norm2.sqrt()
    };
    if !norm.is_finite() {
        return RowClass::Terminal {
            res: ChebLpResult::numerical_error(p, q_tot, 0),
            cert_weight: 0.0,
        };
    }
    let row_scale = a_inf.max(b_val.abs()).max(1.0);
    let eps_row = err_opt.map_or(1e-13 * row_scale, |e| {
        (if norm > 0.0 { e * norm } else { e }).max(1e-13 * row_scale)
    });
    if norm <= 1e-14 * row_scale {
        if b_val < -eps_row {
            return RowClass::Terminal {
                res: ChebLpResult::infeasible_fast(-1.0, 0),
                cert_weight: 1.0,
            };
        } else if b_val > eps_row {
            return RowClass::Redundant;
        }
        return RowClass::Terminal {
            res: ChebLpResult {
                status: ChebStatus::AmbiguousConstantRow { row_idx: orig_idx },
                center: CenterVec::new(),
                radius: 0.0,
                r_lower_64: 0.0,
                r_upper_64: 0.0,
                dual_y: Vec::new(),
                active_rows: vec![orig_idx],
                iterations: 0,
            },
            cert_weight: 0.0,
        };
    }
    if box_screen != BoxScreen::None {
        let e_norm = err_opt.map_or(0.0, |e| e.max(0.0));
        if box_screen == BoxScreen::InfeasAndRedundant && b_val > a_l1 + norm * (1.0 + e_norm) {
            return RowClass::Redundant;
        }
        if b_val + a_l1 + norm * e_norm < 0.0 {
            if let Some(r_up) =
                cert_below_from_y_f64(row, &[b_val], &[norm], &[e_norm], 1, p, &[1.0])
            {
                if r_up < 0.0 {
                    return RowClass::Terminal {
                        res: ChebLpResult::infeasible_fast(r_up, 0),
                        cert_weight: 1.0 / norm,
                    };
                }
            }
        }
    }
    RowClass::Keep { norm }
}

/// Certified `f64` `(r_lower_64, r_nominal_64)` pair with fast FMA + Cauchy-Schwarz error-bound
/// pre-screen (`neumaier_dot_with_err` invoked ONLY on minimum-achieving or `r_cut`-borderline rows,
/// plus immediate infeasible early exit when `early_abort_neg` and `b_i - dot_i + err_bound < -1e-9 * norm_i`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_r_lower_64_pair(
    a_rows: &[f64],
    b_rhs: &[f64],
    kept_indices: &[usize],
    kept_norms: &[f64],
    kept_errs_norm: &[f64],
    p: usize,
    include_unit_box: bool,
    center: &[f64],
    r_cut: f64,
    early_abort_neg: bool,
) -> (f64, f64) {
    let mut c_norm2 = 0.0f64;
    for &th in center {
        if !th.is_finite() {
            return (f64::NEG_INFINITY, f64::NEG_INFINITY);
        }
        c_norm2 = fmadd(th, th, c_norm2);
    }
    let c_norm = c_norm2.sqrt() * (1.0 + ((p + 2) as f64) * f64::EPSILON);
    if !c_norm.is_finite() {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }

    let guard = ((p + 6) as f64) * 1.12e-16;
    let err_scale = ((p + 6) as f64) * 1.15e-16;
    let (mut r_lower, mut r_nom, mut any_c) = (f64::INFINITY, f64::INFINITY, false);

    if include_unit_box {
        for &th in center {
            any_c = true;
            let (m_hi, m_lo) = (1.0 - th - 4.0e-16, 1.0 + th - 4.0e-16);
            r_lower = r_lower.min(m_hi).min(m_lo);
            r_nom = r_nom.min(m_hi).min(m_lo);
        }
        if early_abort_neg && r_lower < -1e-9 {
            return (r_lower, r_nom);
        }
    }

    for (idx_pos, &orig_i) in kept_indices.iter().enumerate() {
        any_c = true;
        let row = &a_rows[orig_i * p..(orig_i + 1) * p];
        let (bi, norm_i, err_n) = (b_rhs[orig_i], kept_norms[idx_pos], kept_errs_norm[idx_pos]);
        let mut dot_fast = 0.0f64;
        for j in 0..p {
            dot_fast = fmadd(row[j], center[j], dot_fast);
        }
        let err_bound = err_scale * (norm_i * c_norm + bi.abs() + dot_fast.abs()) + 2e-300;
        let slack_fast = bi - dot_fast;

        if early_abort_neg && slack_fast + err_bound < -1e-9 * norm_i {
            let (dot, dot_err) = neumaier_dot_with_err(row, center);
            let num = bi - dot - (dot_err + 2.5e-16 * (bi.abs() + dot.abs()));
            let raw_q = if norm_i == 1.0 { num } else { num / norm_i };
            let gq = raw_q - guard * raw_q.abs();
            let margin = gq - err_n;
            if !margin.is_finite() || !gq.is_finite() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
            return (r_lower.min(margin), r_nom.min(gq));
        }

        let raw_q_lo = if norm_i == 1.0 {
            slack_fast - err_bound
        } else {
            (slack_fast - err_bound) / norm_i
        };
        let gq_lo = raw_q_lo - guard * raw_q_lo.abs();
        let margin_lo = gq_lo - err_n;
        let near_cut = (slack_fast - r_cut * norm_i).abs() <= err_bound + 1e-11 * norm_i;
        let need_eft = !gq_lo.is_finite()
            || !margin_lo.is_finite()
            || near_cut
            || margin_lo.abs() <= 1e-11
            || gq_lo.abs() <= 1e-11
            || (r_cut <= 0.0 && (gq_lo <= r_nom || margin_lo <= r_lower));

        if need_eft {
            let (dot, dot_err) = neumaier_dot_with_err(row, center);
            let slack_err = dot_err + 2.5e-16 * (bi.abs() + dot.abs());
            let raw_q = if norm_i == 1.0 {
                bi - dot - slack_err
            } else {
                (bi - dot - slack_err) / norm_i
            };
            let guarded_q = raw_q - guard * raw_q.abs();
            let margin = guarded_q - err_n;
            if !margin.is_finite() || !guarded_q.is_finite() {
                return (f64::NEG_INFINITY, f64::NEG_INFINITY);
            }
            r_lower = r_lower.min(margin);
            r_nom = r_nom.min(guarded_q);
        } else {
            r_lower = r_lower.min(margin_lo);
            r_nom = r_nom.min(gq_lo);
        }
    }
    if !any_c || !r_lower.is_finite() || !r_nom.is_finite() {
        (f64::NEG_INFINITY, f64::NEG_INFINITY)
    } else {
        (r_lower, r_nom)
    }
}

/// Analytical `O(q)` 1D (`p == 1`) Chebyshev interval solver with 2-row dual certificate.
pub(crate) fn solve_cheb_1d_f64_with_cert(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    include_unit_box: bool,
    fast_infeas: bool,
    mut cert_out: Option<&mut Vec<(u32, f64)>>,
) -> ChebLpResult {
    if let Some(cr) = cert_out.as_deref_mut() {
        cr.clear();
    }
    let (mut has_l, mut l_nom, mut l_lo, mut l_up, mut i_up) = if include_unit_box {
        (true, -1.0f64, -1.0f64, -1.0f64, None)
    } else {
        (
            false,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            None,
        )
    };
    let (mut has_r, mut u_nom, mut u_lo, mut u_up, mut j_up) = if include_unit_box {
        (true, 1.0f64, 1.0f64, 1.0f64, None)
    } else {
        (false, f64::INFINITY, f64::INFINITY, f64::INFINITY, None)
    };

    for i in 0..q {
        let err_opt = row_err_norm.map(|e| e[i]);
        let box_screen = if fast_infeas && include_unit_box {
            BoxScreen::InfeasAndRedundant
        } else {
            BoxScreen::None
        };
        let norm = match classify_cheb_row_f64(
            &a_rows[i..i + 1],
            b_rhs[i],
            err_opt,
            i,
            q,
            1,
            false,
            box_screen,
        ) {
            RowClass::Keep { norm } => norm,
            RowClass::Redundant => continue,
            RowClass::Terminal { res, cert_weight } => {
                if res.status == ChebStatus::Infeasible
                    && cert_weight.is_finite()
                    && cert_weight > 0.0
                {
                    if let Some(cr) = cert_out {
                        cr.clear();
                        cr.push((i as u32, cert_weight));
                    }
                }
                return res;
            }
        };
        let (ai, ei, bound) = (
            a_rows[i],
            err_opt.map_or(0.0, |e| e.max(0.0)),
            b_rhs[i] / a_rows[i],
        );
        if !bound.is_finite() || norm <= 0.0 {
            return ChebLpResult::numerical_error(1, q, 0);
        }
        if ai > 0.0 {
            u_nom = u_nom.min(bound);
            u_lo = u_lo.min(bound - ei);
            if !has_r || bound + ei < u_up {
                u_up = bound + ei;
                j_up = Some(i);
            }
            has_r = true;
        } else {
            l_nom = l_nom.max(bound);
            l_lo = l_lo.max(bound + ei);
            if !has_l || bound - ei > l_up {
                l_up = bound - ei;
                i_up = Some(i);
            }
            has_l = true;
        }
    }
    if !has_l || !has_r {
        return ChebLpResult::numerical_error(1, q, 0);
    }

    let row_witness = |idx_opt: Option<usize>, box_sgn: f64| match idx_opt {
        Some(idx) => {
            let nrm = a_rows[idx].abs();
            (
                a_rows[idx],
                b_rhs[idx],
                nrm,
                row_err_norm.map_or(0.0, |e| e[idx].max(0.0)),
                0.5 / nrm,
            )
        }
        None => (box_sgn, 1.0, 1.0, 0.0, 0.5),
    };
    let (sa0, sb0, sn0, se0, sy0) = row_witness(i_up, -1.0);
    let (sa1, sb1, sn1, se1, sy1) = row_witness(j_up, 1.0);
    let r_upper = cert_below_from_y_f64(
        &[sa0, sa1],
        &[sb0, sb1],
        &[sn0, sn1],
        &[se0, se1],
        2,
        1,
        &[sy0, sy1],
    )
    .unwrap_or(f64::INFINITY);
    if r_upper < 0.0 {
        if let Some(cr) = cert_out {
            cr.clear();
            if let Some(idx0) = i_up {
                if sy0.is_finite() && sy0 > 0.0 {
                    cr.push((idx0 as u32, sy0));
                }
            }
            if let Some(idx1) = j_up {
                if sy1.is_finite() && sy1 > 0.0 {
                    cr.push((idx1 as u32, sy1));
                }
            }
        }
        if fast_infeas {
            return ChebLpResult::infeasible_fast(r_upper, 0);
        }
    }

    let eval_1d_at = |c_pt: f64| -> Option<(f64, f64)> {
        if !c_pt.is_finite() {
            return None;
        }
        let guard = 7.0 * 1.12e-16;
        let (mut r_lo, mut r_nom, mut any_c) = (f64::INFINITY, f64::INFINITY, false);
        for i in 0..q {
            let (ai, bi) = (a_rows[i], b_rhs[i]);
            let norm = ai.abs();
            if norm <= 1e-14 * norm.max(bi.abs()).max(1.0) {
                continue;
            }
            any_c = true;
            let (dot, dot_err) = neumaier_dot_with_err(&a_rows[i..i + 1], &[c_pt]);
            let raw_q = (bi - dot - (dot_err + 2.5e-16 * (bi.abs() + dot.abs()))) / norm;
            let gq = if raw_q >= 0.0 {
                raw_q * (1.0 - guard)
            } else {
                raw_q * (1.0 + guard)
            };
            let margin = gq - row_err_norm.map_or(0.0, |e| e[i].max(0.0));
            if !gq.is_finite() || !margin.is_finite() {
                return None;
            }
            r_nom = r_nom.min(gq);
            r_lo = r_lo.min(margin);
        }
        if include_unit_box {
            any_c = true;
            let (m_hi, m_lo) = (1.0 - c_pt - 4.0e-16, 1.0 + c_pt - 4.0e-16);
            if !m_hi.is_finite() || !m_lo.is_finite() {
                return None;
            }
            r_nom = r_nom.min(m_hi).min(m_lo);
            r_lo = r_lo.min(m_hi).min(m_lo);
        }
        (any_c && r_lo.is_finite() && r_nom.is_finite()).then_some((r_lo, r_nom))
    };

    let (c_nom, c_lo) = (0.5 * l_nom + 0.5 * u_nom, 0.5 * l_lo + 0.5 * u_lo);
    let (c, r_lower, radius) = match eval_1d_at(c_nom) {
        Some((r_lo_n, r_nom_n)) if r_lo_n > 0.0 || u_lo <= l_lo => (c_nom, r_lo_n, r_nom_n),
        Some((r_lo_n, r_nom_n)) => match eval_1d_at(c_lo) {
            Some((r_lo_p, r_nom_p)) if r_lo_p > r_lo_n => (c_lo, r_lo_p, r_nom_p),
            _ => (c_nom, r_lo_n, r_nom_n),
        },
        None => match eval_1d_at(c_lo) {
            Some((r_lo_p, r_nom_p)) => (c_lo, r_lo_p, r_nom_p),
            None => return ChebLpResult::numerical_error(1, q, 0),
        },
    };
    let (mut dual_y, mut active_rows) = (vec![0.0f64; q], Vec::with_capacity(2));
    if let Some(idx) = i_up {
        dual_y[idx] += sy0;
        active_rows.push(idx);
    }
    if let Some(idx) = j_up {
        dual_y[idx] += sy1;
        active_rows.push(idx);
    }
    ChebLpResult {
        status: ChebStatus::Optimal,
        center: CenterVec::from_slice(&[c]),
        radius,
        r_lower_64: r_lower,
        r_upper_64: r_upper,
        dual_y,
        active_rows,
        iterations: 0,
    }
}

#[inline]
pub(crate) fn has_trailing_unit_box_rows(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
) -> bool {
    if p == 0 || q < 2 * p {
        return false;
    }
    let base = q - 2 * p;
    for j in 0..p {
        for (off, sgn) in [(0usize, 1.0f64), (1usize, -1.0f64)] {
            let r = base + 2 * j + off;
            if b_rhs[r] != 1.0 {
                return false;
            }
            if let Some(errs) = row_err_norm {
                if errs[r] != 0.0 {
                    return false;
                }
            }
            let row = &a_rows[r * p..(r + 1) * p];
            for (k, &v) in row.iter().enumerate() {
                let expected = if k == j { sgn } else { 0.0 };
                if v != expected {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn write_dual_y_cert(dual_y_orig: &[f64], q_limit: usize, cert_out: Option<&mut Vec<(u32, f64)>>) {
    if let Some(cr) = cert_out {
        cr.clear();
        for (orig_i, &w) in dual_y_orig.iter().take(q_limit).enumerate() {
            if w.is_finite() && w > 0.0 {
                cr.push((orig_i as u32, w));
            }
        }
    }
}

/// Solve the normalized Euclidean Chebyshev ball LP over `theta in [-1, 1]^p`.
pub fn solve_chebyshev_ball_lp(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_with_cert(
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        include_unit_box,
        None,
        None,
    )
}

/// Solve the normalized Euclidean Chebyshev ball LP over `theta in [-1, 1]^p`, optionally
/// exporting sparse Farkas dual weights `(orig_row, weight)` when certified infeasible.
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_with_cert(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    cert_out: Option<&mut Vec<(u32, f64)>>,
    r_cut: Option<f64>,
) -> ChebLpResult {
    solve_chebyshev_ball_lp_with_cert_deadline(
        a_rows,
        b_rhs,
        row_err_norm,
        q,
        p,
        include_unit_box,
        cert_out,
        r_cut,
        None,
    )
}

/// Solve the normalized Euclidean Chebyshev ball LP over `theta in [-1, 1]^p` with an optional
/// wall-clock deadline propagated to `DualSimplexLp` and its recovery retries.
#[allow(clippy::too_many_arguments)]
pub fn solve_chebyshev_ball_lp_with_cert_deadline(
    a_rows: &[f64],
    b_rhs: &[f64],
    row_err_norm: Option<&[f64]>,
    q: usize,
    p: usize,
    include_unit_box: bool,
    mut cert_out: Option<&mut Vec<(u32, f64)>>,
    r_cut: Option<f64>,
    deadline: Option<Instant>,
) -> ChebLpResult {
    if let Some(cr) = cert_out.as_deref_mut() {
        cr.clear();
    }
    assert_eq!(a_rows.len(), q * p);
    assert_eq!(b_rhs.len(), q);
    if let Some(errs) = row_err_norm {
        assert_eq!(errs.len(), q);
    }
    if p == 1 {
        return solve_cheb_1d_f64_with_cert(
            a_rows,
            b_rhs,
            row_err_norm,
            q,
            include_unit_box,
            false,
            cert_out,
        );
    }
    if p == 0 {
        return ChebLpResult::numerical_error(0, q, 0);
    }

    let eff_unit_box =
        include_unit_box || has_trailing_unit_box_rows(a_rows, b_rhs, row_err_norm, q, p);
    let q_non_box = if !include_unit_box && eff_unit_box {
        q - 2 * p
    } else {
        q
    };
    let box_screen = if eff_unit_box {
        BoxScreen::InfeasAndRedundant
    } else {
        BoxScreen::None
    };

    let (mut kept_indices, mut kept_norms, mut kept_errs_norm) = (
        Vec::with_capacity(q),
        Vec::with_capacity(q),
        Vec::with_capacity(q),
    );
    for i in 0..q {
        let err_opt = row_err_norm.map(|e| e[i]);
        match classify_cheb_row_f64(
            &a_rows[i * p..(i + 1) * p],
            b_rhs[i],
            err_opt,
            i,
            q,
            p,
            false,
            box_screen,
        ) {
            RowClass::Keep { norm } => {
                kept_indices.push(i);
                kept_norms.push(norm);
                kept_errs_norm.push(err_opt.map_or(0.0, |e| e.max(0.0)));
            }
            RowClass::Redundant => {}
            RowClass::Terminal { res, cert_weight } => {
                if res.status == ChebStatus::Infeasible
                    && i < q_non_box
                    && cert_weight.is_finite()
                    && cert_weight > 0.0
                {
                    if let Some(cr) = cert_out {
                        cr.clear();
                        cr.push((i as u32, cert_weight));
                    }
                }
                return res;
            }
        }
    }

    let (d, n_kept) = (p + 1, kept_indices.len());
    let cap_rows = n_kept + if include_unit_box { 2 * p } else { 0 };
    let mut c = vec![0.0f64; d];
    c[p] = -1.0;

    let (mut lp_a, mut lp_b, mut lp_row_to_kept): (Vec<f64>, Vec<f64>, Vec<usize>) = (
        Vec::with_capacity(cap_rows * d),
        Vec::with_capacity(cap_rows),
        Vec::with_capacity(n_kept),
    );
    let mut row_unit = vec![0.0f64; p];
    let (mut pos_box, mut neg_box0) = (vec![usize::MAX; p], usize::MAX);
    for (idx_pos, &orig_i) in kept_indices.iter().enumerate() {
        let (row, inv_n) = (
            &a_rows[orig_i * p..(orig_i + 1) * p],
            1.0 / kept_norms[idx_pos],
        );
        let (mut nnz, mut last_j, mut last_v) = (0usize, 0usize, 0.0f64);
        for (j, &v) in row.iter().enumerate() {
            let vn = v * inv_n;
            row_unit[j] = vn;
            if vn != 0.0 {
                nnz += 1;
                last_j = j;
                last_v = vn;
            }
        }
        let bn = b_rhs[orig_i] * inv_n;
        let is_trail_box = !include_unit_box && eff_unit_box && orig_i >= q - 2 * p;
        let mut merged_dup = false;
        if !is_trail_box {
            let cur_lp_rows = lp_row_to_kept.len();
            for r_prev in 0..cur_lp_rows {
                let prev_slice = &lp_a[r_prev * d..r_prev * d + p];
                if (0..p).all(|j| (prev_slice[j] - row_unit[j]).abs() <= 1e-13) {
                    if bn < lp_b[r_prev] {
                        lp_a[r_prev * d..r_prev * d + p].copy_from_slice(&row_unit);
                        lp_b[r_prev] = bn;
                        lp_row_to_kept[r_prev] = idx_pos;
                    }
                    merged_dup = true;
                    break;
                }
            }
        }
        if merged_dup {
            continue;
        }
        let lp_idx = lp_row_to_kept.len();
        lp_a.extend_from_slice(&row_unit);
        lp_a.push(1.0);
        lp_b.push(bn);
        lp_row_to_kept.push(idx_pos);
        if !include_unit_box && nnz == 1 {
            if (last_v - 1.0).abs() <= 1e-14 && pos_box[last_j] == usize::MAX {
                pos_box[last_j] = lp_idx;
            } else if last_j == 0 && (last_v + 1.0).abs() <= 1e-14 && neg_box0 == usize::MAX {
                neg_box0 = lp_idx;
            }
        }
    }
    let n_lp_real = lp_row_to_kept.len();
    if include_unit_box {
        for j in 0..p {
            let (r_pos, r_neg) = (n_lp_real + 2 * j, n_lp_real + 2 * j + 1);
            for &sgn in &[1.0f64, -1.0] {
                for k in 0..p {
                    lp_a.push(if k == j { sgn } else { 0.0 });
                }
                lp_a.push(1.0);
                lp_b.push(1.0);
            }
            pos_box[j] = r_pos;
            if j == 0 {
                neg_box0 = r_neg;
            }
        }
    }
    let total_rows = lp_b.len();

    let box_basis_opt: Option<Vec<usize>> =
        (neg_box0 != usize::MAX && pos_box.iter().all(|&r| r != usize::MAX)).then(|| {
            let mut b_init = Vec::with_capacity(d);
            b_init.push(pos_box[0]);
            b_init.push(neg_box0);
            b_init.extend_from_slice(&pos_box[1..]);
            b_init
        });

    let eval_dual_upper = |y_lp: &[f64]| -> (f64, f64, Vec<f64>) {
        let mut dual_y_orig = vec![0.0f64; q];
        if y_lp.len() != total_rows {
            return (f64::INFINITY, 0.0, dual_y_orig);
        }
        let (mut sp_a, mut sp_b, mut sp_n, mut sp_e, mut sp_y) = (
            Vec::with_capacity(d * p),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        let (mut s_norm, mut weighted_err) = (0.0f64, 0.0f64);
        for (lp_r, &idx_pos) in lp_row_to_kept.iter().enumerate() {
            let yk = y_lp[lp_r];
            if yk > 0.0 && yk.is_finite() {
                let orig_i = kept_indices[idx_pos];
                let nrm = kept_norms[idx_pos];
                let err_k = kept_errs_norm[idx_pos];
                let y_unnorm = yk / nrm;
                dual_y_orig[orig_i] += y_unnorm;
                sp_a.extend_from_slice(&a_rows[orig_i * p..(orig_i + 1) * p]);
                sp_b.push(b_rhs[orig_i]);
                sp_n.push(nrm);
                sp_e.push(err_k);
                sp_y.push(y_unnorm);
                s_norm += yk;
                weighted_err = fmadd(yk, err_k, weighted_err);
            }
        }
        if include_unit_box {
            for j in 0..p {
                let box_base = n_lp_real + 2 * j;
                for &(off, sgn) in &[(0usize, 1.0f64), (1usize, -1.0f64)] {
                    let yk = y_lp[box_base + off];
                    if yk > 0.0 && yk.is_finite() {
                        for k in 0..p {
                            sp_a.push(if k == j { sgn } else { 0.0 });
                        }
                        sp_b.push(1.0);
                        sp_n.push(1.0);
                        sp_e.push(0.0);
                        sp_y.push(yk);
                        s_norm += yk;
                    }
                }
            }
        }
        let r_up = if sp_y.is_empty() || s_norm <= 0.0 || !s_norm.is_finite() {
            f64::INFINITY
        } else {
            cert_below_from_y_f64(&sp_a, &sp_b, &sp_n, &sp_e, sp_y.len(), p, &sp_y)
                .unwrap_or(f64::INFINITY)
        };
        let sum_err = if s_norm > 0.0 && s_norm.is_finite() {
            weighted_err / s_norm
        } else {
            0.0
        };
        (r_up, sum_err, dual_y_orig)
    };

    let mut lp = DualSimplexLp::new(d, &c, &lp_a, &lp_b);
    lp.set_deadline(deadline);
    if let Some(ref box_init) = box_basis_opt {
        lp.init_cheb_box_basis(p, box_init);
    }
    let mut cert = lp.solve();
    if cert.status == LpStatus::Infeasible {
        let (r_up, _, dy) = eval_dual_upper(&cert.y);
        if r_up < 0.0 {
            write_dual_y_cert(&dy, q_non_box, cert_out.as_deref_mut());
            return ChebLpResult::infeasible_fast(r_up, cert.iterations);
        }
    }
    let salvage_1 = lp.salvage_cert.take();
    let mut extra_salvages: Vec<crate::lp::LpCert> = Vec::new();
    if let Some(s1) = salvage_1 {
        extra_salvages.push(s1);
    }
    let deadline_hit = || deadline.is_some_and(|dl| Instant::now() >= dl);

    if cert.status != LpStatus::Optimal && total_rows >= 2 * p && !deadline_hit() {
        let b_scale = lp_b.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));
        let rec_b: Vec<f64> = lp_b.iter().map(|&v| v / b_scale).collect();
        lp.reset_in_place(d, &c, &lp_a, &rec_b);
        lp.set_deadline(deadline);
        if let Some(ref box_init) = box_basis_opt {
            lp.init_cheb_box_basis(p, box_init);
        }
        let mut cert_rec = lp.solve();
        if cert_rec.status == LpStatus::Infeasible {
            let (r_up, _, dy) = eval_dual_upper(&cert_rec.y);
            if r_up < 0.0 {
                write_dual_y_cert(&dy, q_non_box, cert_out.as_deref_mut());
                return ChebLpResult::infeasible_fast(r_up, cert.iterations + cert_rec.iterations);
            }
        }
        if cert_rec.status == LpStatus::Optimal
            && cert_rec.x.len() == d
            && cert_rec.y.len() == total_rows
        {
            for v in &mut cert_rec.x {
                *v *= b_scale;
            }
            cert_rec.objective *= b_scale;
            cert = cert_rec;
        } else if let Some(mut s2) = lp.salvage_cert.take() {
            for v in &mut s2.x {
                *v *= b_scale;
            }
            s2.objective *= b_scale;
            extra_salvages.push(s2);
        }
    }

    // Cold-start retry without `box_basis_opt` (Phase-I from artificial basis) in case the
    // unit-box starting basis landed in a degenerate/ill-conditioned pivot cycle.
    if cert.status != LpStatus::Optimal
        && total_rows >= d
        && box_basis_opt.is_some()
        && !deadline_hit()
    {
        lp.reset_in_place(d, &c, &lp_a, &lp_b);
        lp.set_deadline(deadline);
        let cert_cold = lp.solve();
        if cert_cold.status == LpStatus::Infeasible {
            let (r_up, _, dy) = eval_dual_upper(&cert_cold.y);
            if r_up < 0.0 {
                write_dual_y_cert(&dy, q_non_box, cert_out.as_deref_mut());
                return ChebLpResult::infeasible_fast(r_up, cert.iterations + cert_cold.iterations);
            }
        }
        if cert_cold.status == LpStatus::Optimal
            && cert_cold.x.len() == d
            && cert_cold.y.len() == total_rows
        {
            cert = cert_cold;
        } else if let Some(sc) = lp.salvage_cert.take() {
            extra_salvages.push(sc);
        }
    }

    // Outward primal-RHS tie-breaking retry (`b_pert = lp_b + eps_j * (1 + |lp_b|) * frac`):
    // preserves the exact unperturbed dual feasible polyhedron `{y >= 0 : A^T y = e_p}` while
    // breaking degenerate/near-collinear vertex ties on high-`m` active sets.
    if cert.status != LpStatus::Optimal && total_rows >= d && !deadline_hit() {
        let mut pert_b = vec![0.0f64; total_rows];
        for &eps_j in &[1e-11_f64, 1e-9_f64, 1e-7_f64] {
            if deadline_hit() {
                break;
            }
            for (ri, &bv) in lp_b.iter().enumerate() {
                let frac =
                    (((ri.wrapping_mul(2654435761) ^ 0x9e3779b9) % 1021) as f64 + 1.0) / 1022.0;
                pert_b[ri] = bv + eps_j * (1.0 + bv.abs()) * frac;
            }
            lp.reset_in_place(d, &c, &lp_a, &pert_b);
            lp.set_deadline(deadline);
            if let Some(ref box_init) = box_basis_opt {
                lp.init_cheb_box_basis(p, box_init);
            }
            let cert_p = lp.solve();
            if cert_p.status == LpStatus::Infeasible {
                let (r_up, _, dy) = eval_dual_upper(&cert_p.y);
                if r_up < 0.0 {
                    write_dual_y_cert(&dy, q_non_box, cert_out.as_deref_mut());
                    return ChebLpResult::infeasible_fast(
                        r_up,
                        cert.iterations + cert_p.iterations,
                    );
                }
            }
            if cert_p.status == LpStatus::Optimal
                && cert_p.x.len() == d
                && cert_p.y.len() == total_rows
            {
                cert = cert_p;
                break;
            }
            if let Some(sp) = lp.salvage_cert.take() {
                extra_salvages.push(sp);
            }
        }
        // Final cold-start `pert_b` retry without `box_basis_opt` if unit-box warm starts stalled.
        if cert.status != LpStatus::Optimal && box_basis_opt.is_some() && !deadline_hit() {
            for (ri, &bv) in lp_b.iter().enumerate() {
                let frac =
                    (((ri.wrapping_mul(2654435761) ^ 0x9e3779b9) % 1021) as f64 + 1.0) / 1022.0;
                pert_b[ri] = bv + 1e-9_f64 * (1.0 + bv.abs()) * frac;
            }
            lp.reset_in_place(d, &c, &lp_a, &pert_b);
            lp.set_deadline(deadline);
            let cert_pc = lp.solve();
            if cert_pc.status == LpStatus::Infeasible {
                let (r_up, _, dy) = eval_dual_upper(&cert_pc.y);
                if r_up < 0.0 {
                    write_dual_y_cert(&dy, q_non_box, cert_out.as_deref_mut());
                    return ChebLpResult::infeasible_fast(
                        r_up,
                        cert.iterations + cert_pc.iterations,
                    );
                }
            }
            if cert_pc.status == LpStatus::Optimal
                && cert_pc.x.len() == d
                && cert_pc.y.len() == total_rows
            {
                cert = cert_pc;
            } else if let Some(spc) = lp.salvage_cert.take() {
                extra_salvages.push(spc);
            }
        }
    }

    if cert.status != LpStatus::Optimal {
        for salv in extra_salvages {
            if salv.x.len() != d || salv.y.len() != total_rows {
                continue;
            }
            let (r_upper, sum_err, dual_y_orig) = eval_dual_upper(&salv.y);
            if r_upper < 0.0 {
                write_dual_y_cert(&dual_y_orig, q_non_box, cert_out.as_deref_mut());
                return ChebLpResult::infeasible_fast(r_upper, cert.iterations);
            }
            let center = CenterVec::from_slice(&salv.x[0..p]);
            let (r_lower, r_nom_lo) = compute_r_lower_64_pair(
                a_rows,
                b_rhs,
                &kept_indices,
                &kept_norms,
                &kept_errs_norm,
                p,
                include_unit_box,
                &center,
                0.0,
                false,
            );
            if !r_lower.is_finite() || !r_nom_lo.is_finite() {
                continue;
            }
            let r_nom_ub = (r_upper - sum_err).max(r_nom_lo);
            let close_opt =
                r_upper.is_finite() && (r_nom_ub - r_nom_lo) <= 1e-6 * (1.0 + r_nom_lo.abs());
            let tiny_sub = r_upper <= 1e-9 && r_lower <= 0.0;
            let cut_decided = r_cut.is_some_and(|rc| {
                if !(rc > 0.0
                    && rc.is_finite()
                    && r_upper.is_finite()
                    && r_lower <= r_upper + 1e-12)
                {
                    return false;
                }
                let eps_target = 1e-9_f64.min(1e-2 * rc);
                let cert_region_lb = r_lower >= rc + eps_target && r_nom_lo > 0.0;
                let cert_thin = r_lower > 0.0 && r_upper < rc - eps_target;
                cert_region_lb || cert_thin
            });
            if close_opt || tiny_sub || cut_decided {
                let radius = salv.x[p].max(r_lower).min(r_nom_lo).min(r_upper);
                let active_rows: Vec<usize> = salv
                    .basis_rows
                    .iter()
                    .filter(|&&br| br < n_lp_real)
                    .map(|&br| kept_indices[lp_row_to_kept[br]])
                    .collect();
                return ChebLpResult {
                    status: ChebStatus::Optimal,
                    center,
                    radius,
                    r_lower_64: r_lower,
                    r_upper_64: r_upper,
                    dual_y: dual_y_orig,
                    active_rows,
                    iterations: cert.iterations,
                };
            }
        }
        return ChebLpResult::numerical_error(p, q, cert.iterations);
    }

    let center = CenterVec::from_slice(&cert.x[0..p]);
    let (r_lower, r_nom_lo) = compute_r_lower_64_pair(
        a_rows,
        b_rhs,
        &kept_indices,
        &kept_norms,
        &kept_errs_norm,
        p,
        include_unit_box,
        &center,
        0.0,
        false,
    );
    let radius = if r_nom_lo.is_finite() {
        cert.x[p].min(r_nom_lo)
    } else {
        cert.x[p]
    };
    let (r_upper, _, dual_y_orig) = eval_dual_upper(&cert.y);
    if r_upper < 0.0 {
        write_dual_y_cert(&dual_y_orig, q_non_box, cert_out);
    }
    let active_rows: Vec<usize> = cert
        .basis_rows
        .iter()
        .filter(|&&br| br < n_lp_real)
        .map(|&br| kept_indices[lp_row_to_kept[br]])
        .collect();
    ChebLpResult {
        status: ChebStatus::Optimal,
        center,
        radius,
        r_lower_64: r_lower,
        r_upper_64: r_upper,
        dual_y: dual_y_orig,
        active_rows,
        iterations: cert.iterations,
    }
}

// ---------------------------------------------------------------------------
// Reusable `PA = LU` + 1-to-6 Pivot `f64` Warm-Basis Polish (`polish_cheb_basis_f64`)
// ---------------------------------------------------------------------------

/// Reusable workspace for arbitrary-dimension `f64` basis LU, residual refinement, and polish.
#[derive(Clone, Debug, Default)]
pub(crate) struct BasisPolishScratch {
    pub(crate) d: usize,
    pub(crate) b_mat: Vec<f64>,
    pub(crate) lu: Vec<f64>,
    pub(crate) b_vec: Vec<f64>,
    pub(crate) perm: Vec<usize>,
    pub(crate) y_tmp: Vec<f64>,
    pub(crate) x_tmp: Vec<f64>,
    pub(crate) res_tmp: Vec<f64>,
    pub(crate) delta_tmp: Vec<f64>,
    pub(crate) w_tmp: Vec<f64>,
    pub(crate) row_tmp: Vec<f64>,
    pub(crate) enter_row: Vec<f64>,
    pub(crate) u_tmp: Vec<f64>,
    pub(crate) ray_idx: Vec<usize>,
    pub(crate) ray_y: Vec<f64>,
    pub(crate) sp_a: Vec<f64>,
    pub(crate) sp_b: Vec<f64>,
    pub(crate) sp_n: Vec<f64>,
    pub(crate) sp_e: Vec<f64>,
    pub(crate) sp_y: Vec<f64>,
}

impl BasisPolishScratch {
    #[inline]
    pub(crate) fn ensure_dim(&mut self, d: usize) {
        self.d = d;
        if self.b_mat.len() < d * d {
            self.b_mat.resize(d * d, 0.0);
        }
        if self.lu.len() < d * d {
            self.lu.resize(d * d, 0.0);
        }
        if self.b_vec.len() < d {
            self.b_vec.resize(d, 0.0);
        }
        if self.perm.len() < d {
            self.perm.resize(d, 0);
        }
        if self.y_tmp.len() < d {
            self.y_tmp.resize(d, 0.0);
        }
        if self.x_tmp.len() < d {
            self.x_tmp.resize(d, 0.0);
        }
        if self.res_tmp.len() < d {
            self.res_tmp.resize(d, 0.0);
        }
        if self.delta_tmp.len() < d {
            self.delta_tmp.resize(d, 0.0);
        }
        if self.w_tmp.len() < d {
            self.w_tmp.resize(d, 0.0);
        }
        if self.row_tmp.len() < d {
            self.row_tmp.resize(d, 0.0);
        }
        if self.enter_row.len() < d {
            self.enter_row.resize(d, 0.0);
        }
        if self.u_tmp.len() < d {
            self.u_tmp.resize(d, 0.0);
        }
    }

    /// Assemble the `(p + 1) x (p + 1)` basis matrix `B` (`b_mat`) and RHS `b_vec` in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_basis(
        &mut self,
        a_rows: &[f64],
        b_rhs: &[f64],
        kept_indices: &[usize],
        kept_norms: &[f64],
        n_kept: usize,
        p: usize,
        include_unit_box: bool,
        basis: &[usize],
    ) -> bool {
        let d = p + 1;
        debug_assert_eq!(basis.len(), d);
        self.ensure_dim(d);
        self.b_mat[..d * d].fill(0.0);
        self.b_vec[..d].fill(0.0);
        for (col, &r_idx) in basis.iter().enumerate() {
            if r_idx < n_kept {
                let (orig_i, inv_n) = (kept_indices[r_idx], 1.0 / kept_norms[r_idx]);
                let row = &a_rows[orig_i * p..(orig_i + 1) * p];
                for j in 0..p {
                    self.b_mat[j * d + col] = row[j] * inv_n;
                }
                self.b_mat[p * d + col] = 1.0;
                self.b_vec[col] = b_rhs[orig_i] * inv_n;
            } else if include_unit_box {
                let box_off = r_idx - n_kept;
                let dim = box_off >> 1;
                if dim >= p {
                    return false;
                }
                self.b_mat[dim * d + col] = if (box_off & 1) == 0 { 1.0 } else { -1.0 };
                self.b_mat[p * d + col] = 1.0;
                self.b_vec[col] = 1.0;
            } else {
                return false;
            }
        }
        true
    }

    /// Factor `P * b_mat = L * U` into `self.lu` and `self.perm`.
    pub(crate) fn factor_lu(&mut self) -> bool {
        let d = self.d;
        self.lu[..d * d].copy_from_slice(&self.b_mat[..d * d]);
        for i in 0..d {
            self.perm[i] = i;
        }
        for k in 0..d {
            let (mut pr, mut mv) = (k, self.lu[k * d + k].abs());
            for i in (k + 1)..d {
                let v = self.lu[i * d + k].abs();
                if v > mv {
                    mv = v;
                    pr = i;
                }
            }
            if !mv.is_finite() || mv < 1e-13 {
                return false;
            }
            if pr != k {
                self.perm.swap(k, pr);
                for j in 0..d {
                    self.lu.swap(k * d + j, pr * d + j);
                }
            }
            let inv = 1.0 / self.lu[k * d + k];
            for i in (k + 1)..d {
                let mult = self.lu[i * d + k] * inv;
                self.lu[i * d + k] = mult;
                for j in (k + 1)..d {
                    self.lu[i * d + j] = fmadd(-mult, self.lu[k * d + j], self.lu[i * d + j]);
                }
            }
        }
        true
    }

    #[inline]
    fn lu_solve_raw(lu: &[f64], perm: &[usize], d: usize, rhs: &[f64], sol: &mut [f64]) -> bool {
        for i in 0..d {
            let mut s = rhs[perm[i]];
            for j in 0..i {
                s = fmadd(-lu[i * d + j], sol[j], s);
            }
            sol[i] = s;
        }
        for i in (0..d).rev() {
            let mut s = sol[i];
            for j in (i + 1)..d {
                s = fmadd(-lu[i * d + j], sol[j], s);
            }
            let v = s / lu[i * d + i];
            if !v.is_finite() {
                return false;
            }
            sol[i] = v;
        }
        true
    }

    #[inline]
    fn lu_solve_bt_raw(
        lu: &[f64],
        perm: &[usize],
        d: usize,
        rhs: &[f64],
        w: &mut [f64],
        sol: &mut [f64],
    ) -> bool {
        for i in 0..d {
            let mut s = rhs[i];
            for j in 0..i {
                s = fmadd(-lu[j * d + i], w[j], s);
            }
            let v = s / lu[i * d + i];
            if !v.is_finite() {
                return false;
            }
            w[i] = v;
        }
        for i in (0..d).rev() {
            let mut s = w[i];
            for j in (i + 1)..d {
                s = fmadd(-lu[j * d + i], w[j], s);
            }
            if !s.is_finite() {
                return false;
            }
            w[i] = s;
            sol[perm[i]] = s;
        }
        true
    }

    /// Solve `B y = e_{d-1}` with 1-step EFT iterative refinement into `self.y_tmp[..d]`.
    pub(crate) fn solve_dual_y_into(&mut self) -> bool {
        let d = self.d;
        self.w_tmp[..d].fill(0.0);
        self.w_tmp[d - 1] = 1.0;
        if !Self::lu_solve_raw(
            &self.lu,
            &self.perm,
            d,
            &self.w_tmp[..d],
            &mut self.y_tmp[..d],
        ) {
            return false;
        }
        for i in 0..d {
            let (mut p, mut s) = (if i + 1 == d { 1.0 } else { 0.0 }, 0.0f64);
            for j in 0..d {
                let (h, r) = two_prod(-self.b_mat[i * d + j], self.y_tmp[j]);
                let (pn, q) = two_sum(p, h);
                p = pn;
                s += q + r;
            }
            self.res_tmp[i] = p + s;
        }
        if Self::lu_solve_raw(
            &self.lu,
            &self.perm,
            d,
            &self.res_tmp[..d],
            &mut self.delta_tmp[..d],
        ) {
            for j in 0..d {
                let v = self.y_tmp[j] + self.delta_tmp[j];
                if v.is_finite() {
                    self.y_tmp[j] = v;
                }
            }
        }
        self.y_tmp[..d].iter().all(|v| v.is_finite())
    }

    /// Solve `B^T x = b_vec` with 1-step EFT iterative refinement into `self.x_tmp[..d]`.
    pub(crate) fn solve_primal_x_into(&mut self) -> bool {
        let d = self.d;
        if !Self::lu_solve_bt_raw(
            &self.lu,
            &self.perm,
            d,
            &self.b_vec[..d],
            &mut self.w_tmp[..d],
            &mut self.x_tmp[..d],
        ) {
            return false;
        }
        for col in 0..d {
            let (mut p, mut s) = (self.b_vec[col], 0.0f64);
            for j in 0..d {
                let (h, r) = two_prod(-self.b_mat[j * d + col], self.x_tmp[j]);
                let (pn, q) = two_sum(p, h);
                p = pn;
                s += q + r;
            }
            self.res_tmp[col] = p + s;
        }
        if Self::lu_solve_bt_raw(
            &self.lu,
            &self.perm,
            d,
            &self.res_tmp[..d],
            &mut self.w_tmp[..d],
            &mut self.delta_tmp[..d],
        ) {
            for j in 0..d {
                let v = self.x_tmp[j] + self.delta_tmp[j];
                if v.is_finite() {
                    self.x_tmp[j] = v;
                }
            }
        }
        self.x_tmp[..d].iter().all(|v| v.is_finite())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_basis_r_upper_ws(
    ws: &mut BasisPolishScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    kept_indices: &[usize],
    kept_norms: &[f64],
    kept_errs_norm: &[f64],
    n_kept: usize,
    p: usize,
    include_unit_box: bool,
    basis: &[usize],
    y_b: &[f64],
) -> (f64, f64) {
    ws.sp_a.clear();
    ws.sp_b.clear();
    ws.sp_n.clear();
    ws.sp_e.clear();
    ws.sp_y.clear();
    let (mut s_norm, mut weighted_err) = (0.0f64, 0.0f64);
    for (k, &r_idx) in basis.iter().enumerate() {
        let yk_raw = y_b[k];
        if !yk_raw.is_finite() {
            return (f64::INFINITY, 0.0);
        }
        let yk = yk_raw.max(0.0);
        if yk <= 0.0 {
            continue;
        }
        if r_idx < n_kept {
            let (orig_i, nrm, err_k) = (
                kept_indices[r_idx],
                kept_norms[r_idx],
                kept_errs_norm[r_idx],
            );
            ws.sp_a
                .extend_from_slice(&a_rows[orig_i * p..(orig_i + 1) * p]);
            ws.sp_b.push(b_rhs[orig_i]);
            ws.sp_n.push(nrm);
            ws.sp_e.push(err_k);
            ws.sp_y.push(yk / nrm);
            s_norm += yk;
            weighted_err = fmadd(yk, err_k, weighted_err);
        } else if include_unit_box {
            let box_off = r_idx - n_kept;
            let dim = box_off >> 1;
            if dim >= p {
                return (f64::INFINITY, 0.0);
            }
            let base = ws.sp_a.len();
            ws.sp_a.resize(base + p, 0.0);
            ws.sp_a[base + dim] = if (box_off & 1) == 0 { 1.0 } else { -1.0 };
            ws.sp_b.push(1.0);
            ws.sp_n.push(1.0);
            ws.sp_e.push(0.0);
            ws.sp_y.push(yk);
            s_norm += yk;
        } else {
            return (f64::INFINITY, 0.0);
        }
    }
    let nnz = ws.sp_y.len();
    if nnz == 0 || s_norm <= 0.0 || !s_norm.is_finite() {
        return (f64::INFINITY, 0.0);
    }
    let r_up = cert_below_from_y_f64(&ws.sp_a, &ws.sp_b, &ws.sp_n, &ws.sp_e, nnz, p, &ws.sp_y)
        .unwrap_or(f64::INFINITY);
    let sum_err = weighted_err / s_norm;
    if r_up.is_finite() && sum_err.is_finite() {
        (r_up, sum_err)
    } else {
        (f64::INFINITY, 0.0)
    }
}

pub(crate) enum PolishBasisOut {
    /// Polished primal `x64` and dual `y64` reside in `ws.x_tmp[..d]` and `ws.y_tmp[..d]`.
    Optimal { steps: usize },
    /// Certified Farkas ray indices and weights reside in `ws.ray_idx` and `ws.ray_y`.
    Infeasible { r_upper: f64, steps: usize },
}

/// Reusable `f64` warm-basis polisher (1~6 pivots) supporting arbitrary `p >= 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn polish_cheb_basis_f64(
    ws: &mut BasisPolishScratch,
    a_rows: &[f64],
    b_rhs: &[f64],
    kept_indices: &[usize],
    kept_norms: &[f64],
    kept_errs_norm: &[f64],
    n_kept: usize,
    p: usize,
    include_unit_box: bool,
    basis: &mut [usize],
) -> Option<PolishBasisOut> {
    if p == 0 {
        return None;
    }
    let d = p + 1;
    debug_assert_eq!(basis.len(), d);
    ws.ensure_dim(d);
    let m_tot = n_kept + if include_unit_box { 2 * p } else { 0 };

    let fill_row = |r_idx: usize, row_d: &mut [f64]| -> f64 {
        row_d[..p].fill(0.0);
        row_d[p] = 1.0;
        if r_idx < n_kept {
            let (orig_i, inv_n) = (kept_indices[r_idx], 1.0 / kept_norms[r_idx]);
            let row = &a_rows[orig_i * p..(orig_i + 1) * p];
            for j in 0..p {
                row_d[j] = row[j] * inv_n;
            }
            b_rhs[orig_i] * inv_n
        } else {
            let box_off = r_idx - n_kept;
            row_d[box_off >> 1] = if (box_off & 1) == 0 { 1.0 } else { -1.0 };
            1.0
        }
    };

    for step in 0..6 {
        if !ws.assemble_basis(
            a_rows,
            b_rhs,
            kept_indices,
            kept_norms,
            n_kept,
            p,
            include_unit_box,
            basis,
        ) || !ws.factor_lu()
            || !ws.solve_dual_y_into()
            || !ws.solve_primal_x_into()
        {
            return None;
        }

        // 1. Repair dual negativity (`y64[leave] < -1e-10`) via primal simplex step.
        let mut min_y = (usize::MAX, -1e-10_f64);
        for k in 0..d {
            if ws.y_tmp[k] < min_y.1 {
                min_y = (k, ws.y_tmp[k]);
            }
        }
        if min_y.0 != usize::MAX {
            let leave = min_y.0;
            ws.res_tmp[..d].fill(0.0);
            ws.res_tmp[leave] = 1.0;
            if !BasisPolishScratch::lu_solve_bt_raw(
                &ws.lu,
                &ws.perm,
                d,
                &ws.res_tmp[..d],
                &mut ws.w_tmp[..d],
                &mut ws.delta_tmp[..d],
            ) {
                return None;
            }
            let mut enter_opt: Option<(usize, f64, f64)> = None;
            for i in 0..m_tot {
                if basis.contains(&i) {
                    continue;
                }
                let bi = fill_row(i, &mut ws.row_tmp[..d]);
                let mut wi = 0.0f64;
                for j in 0..d {
                    wi = fmadd(ws.delta_tmp[j], ws.row_tmp[j], wi);
                }
                if !wi.is_finite() {
                    return None;
                }
                if wi >= -1e-11 {
                    continue;
                }
                let mut ax = 0.0f64;
                for j in 0..d {
                    ax = fmadd(ws.row_tmp[j], ws.x_tmp[j], ax);
                }
                let ratio = (bi - ax).max(0.0) / (-wi);
                if !ratio.is_finite() {
                    return None;
                }
                if enter_opt.is_none_or(|(_, br, bw)| {
                    ratio < br - 1e-13 || ((ratio - br).abs() <= 1e-13 && -wi > bw)
                }) {
                    enter_opt = Some((i, ratio, -wi));
                }
            }
            let (enter, _, _) = enter_opt?;
            basis[leave] = enter;
            continue;
        }

        // 2. Repair primal violation (`a_i^T x64 - b_i > 1e-10`) via dual simplex step.
        let mut enter_opt: Option<(usize, f64)> = None;
        for i in 0..m_tot {
            if basis.contains(&i) {
                continue;
            }
            let bi = fill_row(i, &mut ws.row_tmp[..d]);
            let mut ax = 0.0f64;
            for j in 0..d {
                ax = fmadd(ws.row_tmp[j], ws.x_tmp[j], ax);
            }
            let viol = ax - bi;
            if !viol.is_finite() {
                return None;
            }
            if viol > 1e-10 && enter_opt.is_none_or(|(_, bv)| viol > bv) {
                enter_opt = Some((i, viol));
                ws.enter_row[..d].copy_from_slice(&ws.row_tmp[..d]);
            }
        }
        let Some((enter, _)) = enter_opt else {
            return Some(PolishBasisOut::Optimal { steps: step });
        };

        if !BasisPolishScratch::lu_solve_raw(
            &ws.lu,
            &ws.perm,
            d,
            &ws.enter_row[..d],
            &mut ws.u_tmp[..d],
        ) {
            return None;
        }
        let u_max = ws.u_tmp[..d].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let piv_floor = (1e-11 * u_max).max(1e-12);
        let mut leave_opt: Option<(usize, f64, f64)> = None;
        for k in 0..d {
            if ws.u_tmp[k] <= piv_floor {
                continue;
            }
            let r = ws.y_tmp[k].max(0.0) / ws.u_tmp[k];
            if leave_opt.is_none_or(|(_, br, bu)| {
                r < br - 1e-13 || ((r - br).abs() <= 1e-13 && ws.u_tmp[k] > bu)
            }) {
                leave_opt = Some((k, r, ws.u_tmp[k]));
            }
        }
        if let Some((leave, _, _)) = leave_opt {
            basis[leave] = enter;
        } else {
            ws.ray_idx.clear();
            ws.ray_y.clear();
            ws.ray_idx.push(enter);
            ws.ray_y.push(1.0);
            for k in 0..d {
                ws.ray_idx.push(basis[k]);
                ws.ray_y.push((-ws.u_tmp[k]).max(0.0));
            }
            let ray_idx_clone = std::mem::take(&mut ws.ray_idx);
            let ray_y_clone = std::mem::take(&mut ws.ray_y);
            let (r_up, _) = eval_basis_r_upper_ws(
                ws,
                a_rows,
                b_rhs,
                kept_indices,
                kept_norms,
                kept_errs_norm,
                n_kept,
                p,
                include_unit_box,
                &ray_idx_clone,
                &ray_y_clone,
            );
            ws.ray_idx = ray_idx_clone;
            ws.ray_y = ray_y_clone;
            if r_up < 0.0 {
                return Some(PolishBasisOut::Infeasible {
                    r_upper: r_up,
                    steps: step + 1,
                });
            }
            return None;
        }
    }

    if !ws.assemble_basis(
        a_rows,
        b_rhs,
        kept_indices,
        kept_norms,
        n_kept,
        p,
        include_unit_box,
        basis,
    ) || !ws.factor_lu()
        || !ws.solve_dual_y_into()
        || !ws.solve_primal_x_into()
    {
        return None;
    }
    ws.y_tmp[..d]
        .iter()
        .all(|&v| v.is_finite() && v >= -1e-9)
        .then_some(PolishBasisOut::Optimal { steps: 6 })
}
