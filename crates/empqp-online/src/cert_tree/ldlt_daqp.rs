//! Pre-factored compact `LDL^T` storage, zero-allocation stack `LDL^T` updates, and
//! deterministic dual-feasible DAQP active-set solver for [`super::tree::ShallowHybridTree`].
//!
//! # Exact Affine Invariant (Offline Linear Certification)
//! Every online pivot rule in [`solve_from_prefactored`] is strictly isomorphic to the offline
//! linear certifier:
//! - Starting from pre-factored `M_{WW} = L D L^T`, the initial multiplier vector
//!   `lam_0(theta) = -M_{WW}^{-1} r_{u,W}(theta)` is an exact affine function of `theta`.
//! - In **Phase 0** (dual repair), dropping the most negative active multiplier `r*` (tie-broken
//!   by smallest constraint index `act[r]`) and re-solving `M_{W'W'} lam = -r_{u,W'}` preserves
//!   exact affineness of `lam(theta)`.
//! - In **Phase 1** (dual-feasible Goldfarb-Idnani / Arnström DAQP loop), we maintain a working
//!   set `W` with `LDL^T` factorization, nonnegative multipliers `lam_cur >= 0`, and an optional
//!   `pending_add = Some(j*)` with accumulated multiplier `lam_pending >= 0` satisfying:
//!   1. Exact zero slack on `W`: `r_{u,W} + M_{WW} lam_cur + m_{W,j*} lam_pending = 0`.
//!   2. Step direction `p = -M_{WW}^{-1} m_{W,j*}` and Schur pivot
//!      `d_new = m_{j*,j*} - m_{W,j*}^T M_{WW}^{-1} m_{W,j*}` depend ONLY on `(M, W, j*)` and are
//!      completely independent of `theta`.
//!   3. On a partial/degenerate exchange step (`t_blk < t_full` or `d_new <= CERT_PIVOT_DIAG_TOL`),
//!      `t_blk(theta) = lam_cur[r_blk](theta) / (-p[r_blk])` is affine in `theta`, so both
//!      `lam_cur'(theta) = lam_cur(theta) + t_blk(theta) * p` (with `r_blk` dropped) and
//!      `lam_pending'(theta) = lam_pending(theta) + t_blk(theta)` remain exact affine functions
//!      of `theta`, and the active slack `s_{j*}(theta)` stays exact affine in `theta`.
//!   4. On a full step (`d_new > CERT_PIVOT_DIAG_TOL && t_full <= t_blk`),
//!      `t_full(theta) = -s_{j*}(theta) / d_new` is affine in `theta`, and appending `j*` restores
//!      the exact unconstrained subspace minimizer `M_{W'W'} lam'(theta) = -r_{u,W'}(theta)`.

#![forbid(unsafe_code)]

use empqp_core::cpu::{fmadd, CpuTier};
use empqp_core::eft::{eft_dot, two_prod, two_sum};

use crate::index::preprocess::SchurQpCore;
use crate::index::simd_index;

/// Maximum working-set cardinality supported on the stack (zero heap allocation).
pub const CERT_MAX_K: usize = 64;

/// Minimum Schur-complement diagonal pivot `d_new` for linear independence when adding constraints.
pub const CERT_PIVOT_DIAG_TOL: f64 = 1e-11;

/// Primal/dual feasibility zero tolerance shared with the offline linear certifier.
pub const CERT_ZERO_TOL: f64 = 1e-12;

/// Minimum negative step-direction magnitude `-p_r` eligible for dual blocking ratio tests.
pub(super) const BLOCKING_DIR_TOL: f64 = 1e-11;

#[inline]
fn packed_lower_row_offset(i: usize) -> usize {
    (i * i.saturating_sub(1)) >> 1
}

#[inline]
fn schur_entry_sym(qp: &SchurQpCore, i: usize, j: usize) -> f64 {
    let m_pad = qp.m_pad;
    let a = qp.m_mat[i * m_pad + j];
    if i == j {
        return a;
    }
    let b = qp.m_mat[j * m_pad + i];
    if a == b {
        a
    } else {
        0.5 * a + 0.5 * b
    }
}

/// Compact pre-factored `M_{WW} = L D L^T` stored in [`super::tree::ShallowHybridTree::factors`].
///
/// Stores only the strict lower triangle of unit lower-triangular `L` in packed row-major order
/// (`k * (k - 1) / 2` scalars) and reciprocal pivots `d_inv[i] = 1.0 / d_i` so online triangular
/// solves execute with zero divisions and minimal L3 cache footprint.
#[derive(Clone, Debug)]
pub struct PreFactoredLdlt {
    /// Initial active inequality constraint indices (`len == k <= CERT_MAX_K`).
    pub act: Vec<u16>,
    /// Packed strict lower triangle of `L`: entry `(i, j)` for `i > j` at `i * (i - 1) / 2 + j`.
    pub l_packed: Vec<f64>,
    /// Reciprocal pivots `1.0 / d_i` (`len == k`).
    pub d_inv: Vec<f64>,
    /// Minimum pivot `min_i d_i` (`1.0` when `k == 0`).
    pub min_d: f64,
    /// Rigorous lower bound on inverse condition number in `(0, 1]` (`1.0` when `k == 0`).
    pub cond_ratio_lb: f64,
    /// Rigorous Higham/Banach upper bound on `||M_{WW}^{-1}||_inf` (`0.0` when `k == 0`).
    pub inv_norm_ub: f64,
}

impl PreFactoredLdlt {
    /// Empty pre-factorization representing an unconstrained (`k = 0`) initial working set.
    #[inline]
    pub fn empty() -> Self {
        Self {
            act: Vec::new(),
            l_packed: Vec::new(),
            d_inv: Vec::new(),
            min_d: 1.0,
            cond_ratio_lb: 1.0,
            inv_norm_ub: 0.0,
        }
    }

    /// Factorize `M_{WW} = L D L^T` directly from `qp.m_mat` for inequality active set `act`.
    ///
    /// Returns `None` if `act.len() > CERT_MAX_K`, any index is out of bounds / an equality /
    /// duplicated, any pivot satisfies `d_i <= CERT_PIVOT_DIAG_TOL`, or any bound is non-finite.
    pub fn factor_from_schur(qp: &SchurQpCore, act: &[u16]) -> Option<Self> {
        let k = act.len();
        if k > CERT_MAX_K {
            return None;
        }
        if k == 0 {
            return Some(Self::empty());
        }

        let m = qp.raw.m;
        let m_pad = qp.m_pad;
        let mut seen = [0u64; 4];
        for (pos, &c_u16) in act.iter().enumerate() {
            let c = c_u16 as usize;
            if c >= m || qp.is_eq[c] {
                return None;
            }
            if c < 256 {
                let word = c >> 6;
                let bit = 1u64 << (c & 63);
                if (seen[word] & bit) != 0 {
                    return None;
                }
                seen[word] |= bit;
            } else if act[..pos].contains(&c_u16) {
                return None;
            }
        }

        let packed_len = packed_lower_row_offset(k);
        let mut l_packed = vec![0.0f64; packed_len];
        let mut d_inv = vec![0.0f64; k];
        let mut v_buf = [0.0f64; CERT_MAX_K];
        let mut v_inv = [0.0f64; CERT_MAX_K];

        let mut min_d = f64::INFINITY;
        let mut max_orig_diag = 0.0f64;
        let mut min_piv_ratio = 1.0f64;
        let mut l_inv_ub = 1.0f64;
        let mut m_inf = 0.0f64;

        for i in 0..k {
            let ai = act[i] as usize;
            let orig_d = qp.m_mat[ai * m_pad + ai];
            if !(orig_d.is_finite() && orig_d > CERT_PIVOT_DIAG_TOL) {
                return None;
            }

            let mut row_l1 = 0.0f64;
            for &cj in act {
                let v = schur_entry_sym(qp, ai, cj as usize).abs();
                if !v.is_finite() {
                    return None;
                }
                row_l1 += v;
            }
            if !row_l1.is_finite() {
                return None;
            }
            if row_l1 > m_inf {
                m_inf = row_l1;
            }

            let row_i = packed_lower_row_offset(i);
            let mut s_diag = orig_d;
            let mut vi = 1.0f64;

            for j in 0..i {
                let aj = act[j] as usize;
                let mut s = schur_entry_sym(qp, ai, aj);
                let row_j = packed_lower_row_offset(j);
                for t in 0..j {
                    s = fmadd(-l_packed[row_j + t], v_buf[t], s);
                }
                if !s.is_finite() {
                    return None;
                }
                v_buf[j] = s;
                let lij = s * d_inv[j];
                if !lij.is_finite() {
                    return None;
                }
                l_packed[row_i + j] = lij;
                vi = fmadd(lij.abs(), v_inv[j], vi);
                s_diag = fmadd(-lij, s, s_diag);
            }

            if !(s_diag.is_finite() && s_diag > CERT_PIVOT_DIAG_TOL && vi.is_finite()) {
                return None;
            }
            let inv_d = 1.0 / s_diag;
            if !inv_d.is_finite() {
                return None;
            }

            d_inv[i] = inv_d;
            v_inv[i] = vi;
            if vi > l_inv_ub {
                l_inv_ub = vi;
            }
            if s_diag < min_d {
                min_d = s_diag;
            }
            if orig_d > max_orig_diag {
                max_orig_diag = orig_d;
            }
            let piv_ratio = s_diag / orig_d;
            if piv_ratio < min_piv_ratio {
                min_piv_ratio = piv_ratio;
            }
        }

        // Higham M-matrix upper bound on `||L^{-T}||_inf = ||L^{-1}||_1`:
        // solve `M(L)^T w = 1` backward (`w_j = 1 + sum_{i > j} |L_{ij}| w_i`).
        let mut w_inv = [0.0f64; CERT_MAX_K];
        let mut lt_inv_ub = 1.0f64;
        for j in (0..k).rev() {
            let mut wj = 1.0f64;
            for i in (j + 1)..k {
                let lij = l_packed[packed_lower_row_offset(i) + j].abs();
                wj = fmadd(lij, w_inv[i], wj);
            }
            if !wj.is_finite() {
                return None;
            }
            w_inv[j] = wj;
            if wj > lt_inv_ub {
                lt_inv_ub = wj;
            }
        }

        // Outward-rounded Banach / M-matrix norm bound:
        // `||(L D L^T)^{-1}||_inf <= ||L^{-T}||_inf * ||D^{-1}||_inf * ||L^{-1}||_inf`.
        let up = 1.0 + (4.0 * (k + 1) as f64) * f64::EPSILON;
        let inv_norm_ub = ((lt_inv_ub * l_inv_ub) / min_d) * up;
        let m_inf_ub = m_inf * up;
        if !(inv_norm_ub.is_finite() && inv_norm_ub > 0.0 && m_inf_ub.is_finite() && m_inf_ub > 0.0)
        {
            return None;
        }

        let kappa_inf_ub = m_inf_ub * inv_norm_ub;
        let cond_from_kappa = if kappa_inf_ub.is_finite() && kappa_inf_ub > 0.0 {
            1.0 / kappa_inf_ub
        } else {
            0.0
        };
        let diag_ratio = if max_orig_diag > 0.0 {
            min_d / max_orig_diag
        } else {
            0.0
        };
        let cond_ratio_lb = cond_from_kappa
            .min(diag_ratio)
            .min(min_piv_ratio)
            .clamp(0.0, 1.0);

        Some(Self {
            act: act.to_vec(),
            l_packed,
            d_inv,
            min_d,
            cond_ratio_lb,
            inv_norm_ub,
        })
    }

    /// Solve `L D L^T lam = -r_{u, W}` directly from the packed `LDL^T` factors without unpacking
    /// into [`StackLdltState`]. Operation order is bit-identical to [`StackLdltState::solve_neg_ru`].
    pub fn solve_neg_ru(&self, ru: &[f64], lam_out: &mut [f64]) -> bool {
        let k = self.act.len();
        if k == 0 {
            return true;
        }
        if k > CERT_MAX_K
            || self.d_inv.len() < k
            || self.l_packed.len() < packed_lower_row_offset(k)
            || lam_out.len() < k
        {
            return false;
        }
        for i in 0..k {
            let ai = self.act[i] as usize;
            if ai >= ru.len() {
                return false;
            }
            let mut s = -ru[ai];
            let row = packed_lower_row_offset(i);
            for j in 0..i {
                s = fmadd(-self.l_packed[row + j], lam_out[j], s);
            }
            if !s.is_finite() {
                return false;
            }
            lam_out[i] = s;
        }
        for i in (0..k).rev() {
            let mut s = lam_out[i] * self.d_inv[i];
            for t in (i + 1)..k {
                s = fmadd(
                    -self.l_packed[packed_lower_row_offset(t) + i],
                    lam_out[t],
                    s,
                );
            }
            if !s.is_finite() {
                return false;
            }
            lam_out[i] = s;
        }
        true
    }

    /// Total memory footprint in bytes (struct header plus heap payloads).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.act.len() * std::mem::size_of::<u16>()
            + (self.l_packed.len() + self.d_inv.len()) * std::mem::size_of::<f64>()
    }
}

/// Zero-heap stack-allocated mutable `LDL^T` state supporting `O(k)` appends and
/// numerically stable `O(k^2)` positive-definite Gill-Murray C1 rank-1 downdates.
#[derive(Clone, Debug)]
pub struct StackLdltState {
    pub k: usize,
    pub act: [u16; CERT_MAX_K],
    pub in_act: [u64; 4],
    pub l: [f64; CERT_MAX_K * CERT_MAX_K],
    pub d: [f64; CERT_MAX_K],
    pub d_inv: [f64; CERT_MAX_K],
}

impl Default for StackLdltState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StackLdltState {
    /// Construct an empty (`k = 0`) stack `LDL^T` state with zero heap allocation.
    #[inline]
    pub fn new() -> Self {
        Self {
            k: 0,
            act: [0u16; CERT_MAX_K],
            in_act: [0u64; 4],
            l: [0.0f64; CERT_MAX_K * CERT_MAX_K],
            d: [0.0f64; CERT_MAX_K],
            d_inv: [0.0f64; CERT_MAX_K],
        }
    }

    /// `O(1)` working-set membership check for `c < 256` (linear scan fallback for `c >= 256`).
    #[inline]
    pub fn contains(&self, c: u16) -> bool {
        let idx = c as usize;
        if idx < 256 {
            ((self.in_act[idx >> 6] >> (idx & 63)) & 1u64) != 0
        } else {
            self.act[..self.k].contains(&c)
        }
    }

    #[inline]
    fn mark_in_act(&mut self, c: u16) {
        let idx = c as usize;
        if idx < 256 {
            self.in_act[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn unmark_in_act(&mut self, c: u16) {
        let idx = c as usize;
        if idx < 256 {
            self.in_act[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    /// Unpack a leaf [`PreFactoredLdlt`] into this stack workspace without clearing unused rows.
    pub fn load_prefactored(&mut self, pf: &PreFactoredLdlt) {
        let k = pf.act.len().min(CERT_MAX_K);
        debug_assert_eq!(pf.act.len(), k);
        debug_assert_eq!(pf.d_inv.len(), k);
        debug_assert_eq!(pf.l_packed.len(), packed_lower_row_offset(k));

        self.k = k;
        self.in_act = [0u64; 4];

        for i in 0..k {
            let c = pf.act[i];
            self.act[i] = c;
            self.mark_in_act(c);

            let inv = pf.d_inv[i];
            self.d_inv[i] = inv;
            self.d[i] = 1.0 / inv;

            let row_packed = packed_lower_row_offset(i);
            let row_l = i * CERT_MAX_K;
            for j in 0..i {
                self.l[row_l + j] = pf.l_packed[row_packed + j];
            }
            self.l[row_l + i] = 1.0;
        }
    }

    /// Solve `L D L^T x = rhs` for `x = out[..self.k]` with zero divisions and finiteness guards.
    pub fn solve_rhs(&self, rhs: &[f64], out: &mut [f64]) -> bool {
        let k = self.k;
        if k == 0 {
            return true;
        }
        if rhs.len() < k || out.len() < k {
            return false;
        }
        for i in 0..k {
            let mut s = rhs[i];
            let row = i * CERT_MAX_K;
            for j in 0..i {
                s = fmadd(-self.l[row + j], out[j], s);
            }
            if !s.is_finite() {
                return false;
            }
            out[i] = s;
        }
        for i in (0..k).rev() {
            let mut s = out[i] * self.d_inv[i];
            for t in (i + 1)..k {
                s = fmadd(-self.l[t * CERT_MAX_K + i], out[t], s);
            }
            if !s.is_finite() {
                return false;
            }
            out[i] = s;
        }
        true
    }

    /// Solve `L D L^T lam = -r_{u, W}` directly from full slack slice `ru`.
    pub fn solve_neg_ru(&self, ru: &[f64], lam_out: &mut [f64]) -> bool {
        let k = self.k;
        if k == 0 {
            return true;
        }
        if lam_out.len() < k {
            return false;
        }
        for i in 0..k {
            let ai = self.act[i] as usize;
            if ai >= ru.len() {
                return false;
            }
            let mut s = -ru[ai];
            let row = i * CERT_MAX_K;
            for j in 0..i {
                s = fmadd(-self.l[row + j], lam_out[j], s);
            }
            if !s.is_finite() {
                return false;
            }
            lam_out[i] = s;
        }
        for i in (0..k).rev() {
            let mut s = lam_out[i] * self.d_inv[i];
            for t in (i + 1)..k {
                s = fmadd(-self.l[t * CERT_MAX_K + i], lam_out[t], s);
            }
            if !s.is_finite() {
                return false;
            }
            lam_out[i] = s;
        }
        true
    }

    /// Compute candidate constraint `j`'s dual step direction `p = -M_{WW}^{-1} m_{W,j}`,
    /// cached forward solution `y = L^{-1} m_{W,j}`, and Schur pivot
    /// `d_new = m_{jj} - sum_{t=0}^{k-1} y_t^2 d_t^{-1}` in a single triangular solve.
    pub fn solve_add_direction(
        &self,
        qp: &SchurQpCore,
        j: u16,
        p_out: &mut [f64],
        y_out: &mut [f64],
    ) -> Option<f64> {
        let jj = j as usize;
        let k = self.k;
        if jj >= qp.raw.m || p_out.len() < k || y_out.len() < k {
            return None;
        }
        let m_jj = qp.m_mat[jj * qp.m_pad + jj];
        if !m_jj.is_finite() {
            return None;
        }

        let mut d_new = m_jj;
        for i in 0..k {
            let ai = self.act[i] as usize;
            let mut s = schur_entry_sym(qp, ai, jj);
            let row = i * CERT_MAX_K;
            for t in 0..i {
                s = fmadd(-self.l[row + t], y_out[t], s);
            }
            if !s.is_finite() {
                return None;
            }
            y_out[i] = s;
            let yd = s * self.d_inv[i];
            d_new = fmadd(-s, yd, d_new);
        }
        if !d_new.is_finite() {
            return None;
        }

        for i in (0..k).rev() {
            let mut s = -(y_out[i] * self.d_inv[i]);
            for t in (i + 1)..k {
                s = fmadd(-self.l[t * CERT_MAX_K + i], p_out[t], s);
            }
            if !s.is_finite() {
                return None;
            }
            p_out[i] = s;
        }

        Some(d_new)
    }

    /// Append constraint `j` in `O(k)` using cached `y = L^{-1} m_{W,j}` and `d_new` from
    /// [`Self::solve_add_direction`] (zero repeated forward substitution).
    pub fn append_from_cached_y(&mut self, j: u16, y: &[f64], d_new: f64) -> bool {
        let k = self.k;
        if k >= CERT_MAX_K
            || y.len() < k
            || self.contains(j)
            || !(d_new.is_finite() && d_new > CERT_PIVOT_DIAG_TOL)
        {
            return false;
        }
        let inv_d = 1.0 / d_new;
        if !inv_d.is_finite() {
            return false;
        }

        let row = k * CERT_MAX_K;
        for t in 0..k {
            let l_kt = y[t] * self.d_inv[t];
            if !l_kt.is_finite() {
                return false;
            }
            self.l[row + t] = l_kt;
        }
        self.l[row + k] = 1.0;
        self.d[k] = d_new;
        self.d_inv[k] = inv_d;
        self.act[k] = j;
        self.mark_in_act(j);
        self.k = k + 1;
        true
    }

    /// Delete row/column `pos` (`0 <= pos < self.k`) in `O((k - pos)^2)` via the unconditionally
    /// positive-definite Gill-Murray C1 rank-1 update `L_{33} D_{33} L_{33}^T + d_pos v v^T`.
    pub fn drop_at(&mut self, pos: usize) -> bool {
        let k = self.k;
        if pos >= k {
            return false;
        }
        let old_c = self.act[pos];
        let new_k = k - 1;
        let p2 = new_k - pos;

        if p2 == 0 {
            self.unmark_in_act(old_c);
            self.k = new_k;
            return true;
        }

        let mut alpha = self.d[pos];
        if !(alpha.is_finite() && alpha > 0.0) {
            return false;
        }
        let mut w = [0.0f64; CERT_MAX_K];
        for r in 0..p2 {
            let wr = self.l[(pos + 1 + r) * CERT_MAX_K + pos];
            if !wr.is_finite() {
                return false;
            }
            w[r] = wr;
        }

        // Shift rows/columns `pos + 1 .. k` up and left by 1 into `pos .. k - 1`.
        for i in pos..new_k {
            self.act[i] = self.act[i + 1];
            self.d[i] = self.d[i + 1];
            self.d_inv[i] = self.d_inv[i + 1];

            let dst_row = i * CERT_MAX_K;
            let src_row = (i + 1) * CERT_MAX_K;
            for c in 0..pos {
                self.l[dst_row + c] = self.l[src_row + c];
            }
            for c in pos..i {
                self.l[dst_row + c] = self.l[src_row + c + 1];
            }
            self.l[dst_row + i] = 1.0;
        }
        self.unmark_in_act(old_c);
        self.k = new_k;

        // Positive-definite Gill-Murray Method C1 rank-1 update on trailing `p2 x p2` block:
        // `L_33' D_33' L_33'^T = L_33 D_33 L_33^T + alpha * w * w^T`.
        for j in 0..p2 {
            let wj = w[j];
            if wj == 0.0 {
                continue;
            }
            let idx = pos + j;
            let dj = self.d[idx];
            let aw = alpha * wj;
            let d_new = fmadd(aw, wj, dj);
            if !(d_new.is_finite() && d_new > CERT_PIVOT_DIAG_TOL) {
                return false;
            }
            let inv_d_new = 1.0 / d_new;
            if !inv_d_new.is_finite() {
                return false;
            }
            let beta = aw * inv_d_new;
            let next_alpha = alpha * (dj * inv_d_new);
            if !(beta.is_finite() && next_alpha.is_finite()) {
                return false;
            }

            self.d[idx] = d_new;
            self.d_inv[idx] = inv_d_new;

            for r in (j + 1)..p2 {
                let row_idx = pos + r;
                let off = row_idx * CERT_MAX_K + idx;
                let l_rj = self.l[off];
                let wr_new = fmadd(-wj, l_rj, w[r]);
                let l_new = fmadd(beta, wr_new, l_rj);
                if !(wr_new.is_finite() && l_new.is_finite()) {
                    return false;
                }
                w[r] = wr_new;
                self.l[off] = l_new;
            }
            alpha = next_alpha;
        }

        true
    }

    /// Rigorous Higham M-matrix lower bound on `1 / kappa_inf(M_{WW})` for the current
    /// `LDL^T` state using `||M_{WW}||_inf <= k * max_i M_{ii}` (exact for SPD `M_{WW}`).
    ///
    /// Executes in `2 * k^2 - k + 8` FLOPs with zero heap allocation and fails closed to `0.0`
    /// on any non-finite or near-singular pivot.
    pub(crate) fn cond_ratio_lb_fast(&self, qp: &SchurQpCore) -> f64 {
        let k = self.k;
        if k == 0 {
            return 1.0;
        }
        let m_pad = qp.m_pad;
        let mut v_inv = [0.0f64; CERT_MAX_K];
        let mut l_inv_ub = 1.0f64;
        let mut min_d = f64::INFINITY;
        let mut max_orig_diag = 0.0f64;
        let mut min_piv_ratio = 1.0f64;

        for i in 0..k {
            let di = self.d[i];
            let ai = self.act[i] as usize;
            let orig_d = qp.m_mat[ai * m_pad + ai];
            if !(di.is_finite()
                && di > CERT_PIVOT_DIAG_TOL
                && orig_d.is_finite()
                && orig_d > CERT_PIVOT_DIAG_TOL)
            {
                return 0.0;
            }
            if di < min_d {
                min_d = di;
            }
            if orig_d > max_orig_diag {
                max_orig_diag = orig_d;
            }
            let piv_ratio = di / orig_d;
            if piv_ratio < min_piv_ratio {
                min_piv_ratio = piv_ratio;
            }
            let mut vi = 1.0f64;
            let row = i * CERT_MAX_K;
            for j in 0..i {
                vi = fmadd(self.l[row + j].abs(), v_inv[j], vi);
            }
            if !vi.is_finite() {
                return 0.0;
            }
            v_inv[i] = vi;
            if vi > l_inv_ub {
                l_inv_ub = vi;
            }
        }

        let mut w_inv = [0.0f64; CERT_MAX_K];
        let mut lt_inv_ub = 1.0f64;
        for j in (0..k).rev() {
            let mut wj = 1.0f64;
            for i in (j + 1)..k {
                wj = fmadd(self.l[i * CERT_MAX_K + j].abs(), w_inv[i], wj);
            }
            if !wj.is_finite() {
                return 0.0;
            }
            w_inv[j] = wj;
            if wj > lt_inv_ub {
                lt_inv_ub = wj;
            }
        }

        let up = 1.0 + (4.0 * (k + 1) as f64) * f64::EPSILON;
        let inv_norm_ub = ((lt_inv_ub * l_inv_ub) / min_d) * up;
        let m_inf_ub = ((k as f64) * max_orig_diag) * up;
        let kappa_inf_ub = m_inf_ub * inv_norm_ub;
        if !(kappa_inf_ub.is_finite() && kappa_inf_ub > 0.0) {
            return 0.0;
        }
        let cond_from_kappa = 1.0 / kappa_inf_ub;
        let diag_ratio = min_d / max_orig_diag;
        cond_from_kappa
            .min(diag_ratio)
            .min(min_piv_ratio)
            .clamp(0.0, 1.0)
    }
}

/// Convergence numerical telemetry returned alongside [`DaqpQueryStats`] by
/// [`solve_from_prefactored_with_cert_ws`] to drive the `O(k)` fast-accept guard.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct DaqpFastCert {
    pub cond_ratio_lb: f64,
    pub max_inact_viol: f64,
    pub max_act_res: f64,
    pub max_lam: f64,
    pub lam_l1: f64,
    pub max_act_ru: f64,
}

/// Internal outcome of [`solve_from_prefactored_with_cert_ws`] and
/// [`solve_from_prefactored_outcome`], distinguishing verified primal infeasibility from
/// iteration-limit / numerical failure.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum DaqpSolveOutcome {
    Optimal(DaqpQueryStats, DaqpFastCert),
    PrimalInfeasible(DaqpQueryStats),
    /// DAQP aborted before reaching a certified terminal state, carrying the
    /// FLOPs already executed prior to aborting.
    Failed(u64),
}

/// Rigorous dual-verification of a linearly dependent, unblocked DAQP step
/// (`!is_indep && blk_pos.is_none()`), certifying a nonnegative Farkas primal-infeasibility
/// relation between `j_star` and `ldlt.act[..ldlt.k]` independent of `theta`:
/// 1. `d_new <= CERT_PIVOT_DIAG_TOL`, `d_new <= 1e-11 * M[j*, j*]`, and `d_new >= -1e-10 * max(M[j*, j*], 1)`.
/// 2. `p_dir[r] >= -BLOCKING_DIR_TOL` for all `r < k` (nonnegative Farkas weights `p_r^+ = max(p_r, 0)`).
/// 3. When `qp.n_eq == 0`: exact original-space primal normal linear dependence
///    `||a_{j*} + sum_{r<k} p_r^+ a_{act[r]}||_inf <= 1e-12 * (||a_{j*}||_inf + sum_r p_r^+ ||a_{act[r]}||_inf)`.
/// 4. When `qp.n_eq > 0`: exact equality-nullspace linear dependence via `G = A H_tilde`
///    `||g_{j*} + sum_{r<k} p_r^+ g_{act[r]}||_inf <= 1e-12 * max_col(|g_{j*,col}| + sum_r p_r^+ |g_{act[r],col}|).max(1.0)`
///    (eliminating the `O(||v||^2)` quadratic blind spot of Schur `M`-space checks).
/// 5. Always: exact Schur `M`-space residuals `|M[j*, j*] + sum_r p_r^+ M[act[r], j*]| <= 1e-10 * scale_jj`
///    and `|M[act[q], j*] + sum_r p_r^+ M[act[r], act[q]]| <= 1e-10 * max(scale_q, sqrt(M[j*,j*] * M[q,q]))`.
///
/// Fails closed (`false`) on any near-singular or non-finite edge.
pub(crate) fn verify_primal_infeasible_dependent_step(
    qp: &SchurQpCore,
    ldlt: &StackLdltState,
    j_star: u16,
    d_new: f64,
    p_dir: &[f64],
) -> bool {
    let k = ldlt.k;
    let j_idx = j_star as usize;
    let m = qp.raw.m;
    let n = qp.raw.n;
    let m_pad = qp.m_pad;
    if j_idx >= m || k > CERT_MAX_K || p_dir.len() < k {
        return false;
    }
    let m_jj = qp.m_mat[j_idx * m_pad + j_idx];
    if !(m_jj.is_finite() && m_jj >= 0.0 && d_new.is_finite()) {
        return false;
    }
    if d_new > CERT_PIVOT_DIAG_TOL || d_new > 1e-11 * m_jj || d_new < -1e-10 * m_jj.max(1.0) {
        return false;
    }
    for &pr in &p_dir[..k] {
        if !pr.is_finite() || pr < -BLOCKING_DIR_TOL {
            return false;
        }
    }

    // 1. Linear normal dependence verification:
    //    - `n_eq == 0`: original primal normals `A` (`<= 1e-12 * scale_a`).
    //    - `n_eq > 0`: equality-nullspace projection `G = A H_tilde` (`<= 1e-12 * scale_g`).
    if qp.n_eq == 0 {
        let a_j = &qp.raw.a[j_idx * n..(j_idx + 1) * n];
        let mut a_j_inf = 0.0f64;
        for &v in a_j {
            if !v.is_finite() {
                return false;
            }
            a_j_inf = a_j_inf.max(v.abs());
        }
        let mut scale_a = a_j_inf;
        for r in 0..k {
            let pr = p_dir[r].max(0.0);
            if pr == 0.0 {
                continue;
            }
            let ar = ldlt.act[r] as usize;
            let a_r = &qp.raw.a[ar * n..(ar + 1) * n];
            let mut a_r_inf = 0.0f64;
            for &v in a_r {
                if !v.is_finite() {
                    return false;
                }
                a_r_inf = a_r_inf.max(v.abs());
            }
            scale_a = fmadd(pr, a_r_inf, scale_a);
        }
        if !scale_a.is_finite() {
            return false;
        }
        let tol_a = 1e-12 * scale_a;
        for col in 0..n {
            let mut res = a_j[col];
            for r in 0..k {
                let pr = p_dir[r].max(0.0);
                if pr != 0.0 {
                    let ar = ldlt.act[r] as usize;
                    res = fmadd(pr, qp.raw.a[ar * n + col], res);
                }
            }
            if !res.is_finite() || res.abs() > tol_a {
                return false;
            }
        }
    } else {
        let g_j = &qp.g_mat[j_idx * n..(j_idx + 1) * n];
        let mut max_g_res = 0.0f64;
        let mut max_g_abs = 0.0f64;
        for col in 0..n {
            let gj_c = g_j[col];
            if !gj_c.is_finite() {
                return false;
            }
            let mut res = gj_c;
            let mut abs_s = gj_c.abs();
            for r in 0..k {
                let pr = p_dir[r].max(0.0);
                if pr != 0.0 {
                    let ar = ldlt.act[r] as usize;
                    let gr_c = qp.g_mat[ar * n + col];
                    if !gr_c.is_finite() {
                        return false;
                    }
                    res = fmadd(pr, gr_c, res);
                    abs_s = fmadd(pr, gr_c.abs(), abs_s);
                }
            }
            if !(res.is_finite() && abs_s.is_finite()) {
                return false;
            }
            max_g_res = max_g_res.max(res.abs());
            max_g_abs = max_g_abs.max(abs_s);
        }
        let scale_g = max_g_abs;
        if max_g_res > 1e-12 * scale_g {
            return false;
        }
    }

    // 2. Schur-complement `M`-space dependence verification (`n_eq == 0` and `n_eq > 0`).
    let mut res_jj = m_jj;
    let mut scale_jj = m_jj.abs();
    for r in 0..k {
        let pr = p_dir[r].max(0.0);
        if pr != 0.0 {
            let mij = schur_entry_sym(qp, ldlt.act[r] as usize, j_idx);
            res_jj = fmadd(pr, mij, res_jj);
            scale_jj = fmadd(pr, mij.abs(), scale_jj);
        }
    }
    if !(res_jj.is_finite() && scale_jj.is_finite()) || res_jj.abs() > 1e-10 * scale_jj {
        return false;
    }
    for q in 0..k {
        let aq = ldlt.act[q] as usize;
        let m_qq = qp.m_mat[aq * m_pad + aq];
        if !(m_qq.is_finite() && m_qq >= 0.0) {
            return false;
        }
        let m_qj = schur_entry_sym(qp, aq, j_idx);
        let mut res_q = m_qj;
        let mut scale_q = m_qj.abs();
        for r in 0..k {
            let pr = p_dir[r].max(0.0);
            if pr != 0.0 {
                let m_rq = schur_entry_sym(qp, ldlt.act[r] as usize, aq);
                res_q = fmadd(pr, m_rq, res_q);
                scale_q = fmadd(pr, m_rq.abs(), scale_q);
            }
        }
        let diag_scale = (m_jj * m_qq).sqrt();
        if !(res_q.is_finite() && scale_q.is_finite() && diag_scale.is_finite()) {
            return false;
        }
        if res_q.abs() > 1e-10 * scale_q.max(diag_scale) {
            return false;
        }
    }

    true
}

/// Deterministic `O((k + 1) * p)` 106-bit EFT Farkas certificate verification at query `th[..p]`.
///
/// Assumes [`verify_primal_infeasible_dependent_step`] already verified linear dependence of
/// `(1, p_dir[0..k]^+)`. Evaluates the exact Farkas right-hand side in full 106-bit compensated
/// arithmetic (`b_{j*}(th) + sum_r p_r^+ b_{act[r]}(th)` when `qp.n_eq == 0`, or
/// `r_{u, j*}(th) + sum_r p_r^+ r_{u, act[r]}(th)` when `qp.n_eq > 0`) with zero heap allocation
/// and accepts iff `ray_val < -0.5 * CERT_ZERO_TOL && ray_val < -4.0 * farkas_err`.
pub(crate) fn verify_farkas_infeasible_at_theta_eft(
    qp: &SchurQpCore,
    ldlt: &StackLdltState,
    j_star: u16,
    p_dir: &[f64],
    th: &[f64],
) -> bool {
    let k = ldlt.k;
    let j_idx = j_star as usize;
    let m = qp.raw.m;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;
    if j_idx >= m || k > CERT_MAX_K || p_dir.len() < k || th.len() < p {
        return false;
    }
    let th_p = &th[..p];
    if !th_p.iter().all(|v| v.is_finite()) {
        return false;
    }

    let eval_row_eft_pair = |row_idx: usize| -> (f64, f64) {
        if qp.n_eq == 0 {
            let (d_hi, d_lo) = eft_dot(&qp.raw.b_th[row_idx * p..(row_idx + 1) * p], th_p);
            if !d_hi.is_finite() {
                return (qp.raw.b[row_idx] + d_hi, 0.0);
            }
            let (s, e) = two_sum(qp.raw.b[row_idx], d_hi);
            two_sum(s, e + d_lo)
        } else {
            let mut s_hi = qp.ru0[row_idx];
            let mut s_lo = 0.0f64;
            for d in 0..p {
                let (prod_hi, prod_lo) = two_prod(qp.ru_t[d * m_pad + row_idx], th_p[d]);
                let (sum_hi, sum_err) = two_sum(s_hi, prod_hi);
                s_hi = sum_hi;
                s_lo += sum_err + prod_lo;
            }
            two_sum(s_hi, s_lo)
        }
    };

    let (vj_hi, vj_lo) = eval_row_eft_pair(j_idx);
    if !(vj_hi.is_finite() && vj_lo.is_finite()) {
        return false;
    }

    let mut ray_hi = vj_hi;
    let mut ray_lo = vj_lo;
    let mut ray_abs = (vj_hi + vj_lo).abs();

    for r in 0..k {
        let pr = p_dir[r].max(0.0);
        if pr == 0.0 {
            continue;
        }
        let ar = ldlt.act[r] as usize;
        let (vr_hi, vr_lo) = eval_row_eft_pair(ar);
        if !(vr_hi.is_finite() && vr_lo.is_finite()) {
            return false;
        }
        let (prod_hi, prod_lo) = two_prod(pr, vr_hi);
        let (sum_hi, sum_err) = two_sum(ray_hi, prod_hi);
        ray_hi = sum_hi;
        ray_lo = fmadd(pr, vr_lo, ray_lo + sum_err + prod_lo);
        ray_abs = fmadd(pr, (vr_hi + vr_lo).abs(), ray_abs);
    }

    let j_tol = CERT_ZERO_TOL / qp.daqp_p1_scale[j_idx];
    let ray_val = ray_hi + ray_lo;
    let farkas_err = (2.0 * ((k + 2) as f64)) * f64::EPSILON * ray_abs + 4.0 * f64::MIN_POSITIVE;
    ray_val.is_finite()
        && ray_abs.is_finite()
        && farkas_err.is_finite()
        && j_tol.is_finite()
        && ray_val < -0.5 * j_tol
        && ray_val < -4.0 * farkas_err
}

/// Deterministic worst-case FLOP count for the dual-verified 106-bit EFT `PrimalInfeasible`
/// terminal check (`verify_primal_infeasible_dependent_step` +
/// `verify_farkas_infeasible_at_theta_eft`), strictly monotone in `k`.
#[inline]
pub(crate) fn flops_for_infeasible_farkas_cert(n: usize, p: usize, k: usize) -> u64 {
    let n = n as u64;
    let p = p as u64;
    let k = k as u64;
    let k1 = k.saturating_add(1);
    let lin_flops = k1.saturating_mul(n).saturating_mul(4);
    let m_flops = k.saturating_mul(k1).saturating_mul(4);
    let eft_flops = k1.saturating_mul(p.saturating_add(2)).saturating_mul(16);
    lin_flops.saturating_add(m_flops).saturating_add(eft_flops)
}

/// Per-query execution telemetry returned by [`solve_from_prefactored`] and the outer tree solver.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DaqpQueryStats {
    pub iters: u32,
    pub adds: u32,
    pub drops: u32,
    pub exchanges: u32,
    pub used_fallback: bool,
    pub certified_leaf: bool,
    pub leaf_id: u32,
    pub actual_flops: u64,
    pub kkt_res: f64,
}

/// Strict offline worst-case FLOPs budget formula matching [`solve_from_prefactored`].
///
/// Accounts for:
/// 1. Unconstrained slack evaluation `ru(theta) = ru0 + Ru_T^T * theta` (`2 m p`),
/// 2. Initial triangular solve `L D L^T lam = -ru_W` (`2 k^2`),
/// 3. Up to `max_iters` worst-case DAQP iterations (inactive scan, add direction `2 k^2 + 3 k`,
///    ratio test, and full-step `solve_neg_ru` `2 (k + 1)^2` or Gill-Murray C1 `drop_at` update),
/// 4. Final optimality scan, active residual check, final condition bound, and `O(k)` fast-accept
///    guard (`2 m k + 4 k^2 + 6 k + 36`),
/// 5. Primal vector recovery `z* = xe0 + Xe * theta - G_W^T * lam` (`2 n (p + k)`), and
/// 6. Equality multiplier recovery when `n_eq > 0` (`2 n_eq (p + k)`).
#[inline]
pub fn flops_for_daqp_budget(
    n: usize,
    m: usize,
    p: usize,
    n_eq: usize,
    max_k: usize,
    max_iters: u32,
) -> u64 {
    let n = n as u64;
    let m = m as u64;
    let p = p as u64;
    let n_eq = n_eq as u64;
    let k = max_k as u64;
    let iters = max_iters as u64;

    let ru_flops = m.saturating_mul(p).saturating_mul(2);
    let init_solve_flops = k.saturating_mul(k).saturating_mul(2).saturating_add(k);
    let per_iter_flops = m
        .saturating_mul(k)
        .saturating_mul(2)
        .saturating_add(m)
        .saturating_add(k.saturating_mul(k).saturating_mul(4))
        .saturating_add(k.saturating_mul(13))
        .saturating_add(4);
    let iter_flops = iters.saturating_mul(per_iter_flops);
    let final_scan_flops = m
        .saturating_mul(k)
        .saturating_mul(2)
        .saturating_add(m)
        .saturating_add(k.saturating_mul(k).saturating_mul(4))
        .saturating_add(k.saturating_mul(6))
        .saturating_add(36);
    let primal_flops = n.saturating_mul(p.saturating_add(k)).saturating_mul(2);
    let eq_lam_flops = n_eq.saturating_mul(p.saturating_add(k)).saturating_mul(2);

    let opt_tail_flops = final_scan_flops
        .saturating_add(primal_flops)
        .saturating_add(eq_lam_flops);
    let tail_flops = if max_iters > 0 {
        opt_tail_flops.max(flops_for_infeasible_farkas_cert(
            n as usize, p as usize, max_k,
        ))
    } else {
        opt_tail_flops
    };

    ru_flops
        .saturating_add(init_solve_flops)
        .saturating_add(iter_flops)
        .saturating_add(tail_flops)
}

/// Deterministic worst-case FLOP count for one 106-bit EFT `verify_kkt_orig_ws` check.
#[inline]
pub(crate) fn flops_for_verify_kkt_orig(n: usize, m: usize, p: usize) -> u64 {
    let n = n as u64;
    let m = m as u64;
    let p = p as u64;
    let eft_elems = m
        .saturating_mul(p)
        .saturating_add(n.saturating_mul(p))
        .saturating_add(m.saturating_mul(n).saturating_mul(2))
        .saturating_add(n.saturating_mul(n));
    eft_elems
        .saturating_mul(16)
        .saturating_add(n.saturating_mul(n))
        .saturating_add(m.saturating_mul(6))
        .saturating_add(n.saturating_mul(6))
}

/// Deterministic worst-case FLOP count for the fast `f64` Higham-bounded screen inside
/// `SchurQpCore::verify_kkt_fast_then_eft` (strictly `<= flops_for_verify_kkt_orig(n, m, p)`
/// for all `ka <= m`).
#[inline]
pub(crate) fn flops_for_verify_kkt_fast(n: usize, m: usize, p: usize, ka: usize) -> u64 {
    let n = n as u64;
    let m = m as u64;
    let p = p as u64;
    let ka = (ka as u64).min(m);
    let f64_elems = m
        .saturating_mul(p)
        .saturating_add(n.saturating_mul(p))
        .saturating_add(m.saturating_mul(n))
        .saturating_add(n.saturating_mul(n))
        .saturating_add(n.saturating_mul(ka));
    f64_elems
        .saturating_mul(4)
        .saturating_add(m.saturating_mul(6))
        .saturating_add(n.saturating_mul(6))
}

/// Deterministic worst-case FLOP count for one 1-step `fast_saddle_verify_cached`
/// saddle-point pivoted-LU + 3-step EFT-IR polish and KKT check (monotone in `k`).
#[inline]
pub(crate) fn flops_for_saddle_polish(n: usize, m: usize, p: usize, n_eq: usize, k: usize) -> u64 {
    let d = (n as u64)
        .saturating_add(n_eq as u64)
        .saturating_add(k as u64);
    let d2 = d.saturating_mul(d);
    let lu_flops = d2.saturating_mul(d).saturating_mul(2) / 3;
    let ir_flops = d2.saturating_mul(60);
    lu_flops
        .saturating_add(ir_flops)
        .saturating_add(flops_for_verify_kkt_orig(n, m, p))
}

/// Conservative FLOP count for one `OnlineSolver::solve_at_warm_noalloc` fallback solve
/// (parametric RHS/gradient evaluation, initial KKT solve and feasibility check, `iters`
/// active-set iterations with effective working-set size `k_eff = (k_act + n_eq).min(n)`,
/// plus the 106-bit EFT original-space KKT verification in `finalize_solution_ws`).
#[inline]
pub(crate) fn flops_for_online_fallback(
    n: usize,
    m: usize,
    p: usize,
    n_eq: usize,
    k_act: usize,
    iters: usize,
) -> u64 {
    let n64 = n as u64;
    let m64 = m as u64;
    let p64 = p as u64;
    let k_eff = k_act.saturating_add(n_eq).min(n) as u64;
    let it = iters as u64;

    let rhs_eval = n64
        .saturating_add(m64)
        .saturating_mul(p64)
        .saturating_mul(2);
    let init_step = n64
        .saturating_mul(n64)
        .saturating_mul(2)
        .saturating_add(m64.saturating_mul(n64).saturating_mul(2));
    let k3 = k_eff.saturating_mul(k_eff).saturating_mul(k_eff);
    let per_iter = n64
        .saturating_mul(n64)
        .saturating_mul(2)
        .saturating_add(k_eff.saturating_mul(n64).saturating_mul(2))
        .saturating_add(m64.saturating_mul(n64).saturating_mul(4))
        .saturating_add((k3.saturating_mul(2)) / 3)
        .saturating_add(16);
    let iter_flops = it.saturating_mul(per_iter);
    rhs_eval
        .saturating_add(init_step)
        .saturating_add(iter_flops)
        .saturating_add(flops_for_verify_kkt_orig(n, m, p))
}

/// Complete certified leaf solve FLOP budget (excluding root-to-leaf tree traversal),
/// aligned 1-to-1 with [`super::CertifiedActiveSetTree::eval_with_ws`].
#[inline]
pub(crate) fn flops_for_cert_leaf_solve(
    qp: &SchurQpCore,
    max_k: usize,
    max_iters: u32,
    fast_accept_guaranteed: bool,
) -> u64 {
    let (n, m, p, n_eq) = (qp.raw.n, qp.raw.m, qp.raw.p, qp.n_eq);
    let base = flops_for_daqp_budget(n, m, p, n_eq, max_k, max_iters);
    if fast_accept_guaranteed && n_eq == 0 && qp.well_conditioned_ru {
        base
    } else if !qp.well_conditioned_ru {
        base.saturating_add(flops_for_saddle_polish(n, m, p, n_eq, max_k))
    } else {
        base.saturating_add(flops_for_verify_kkt_orig(n, m, p))
            .saturating_add(flops_for_saddle_polish(n, m, p, n_eq, max_k))
    }
}

#[inline]
fn tri_solve_flops(k: usize) -> u64 {
    let k = k as u64;
    k.saturating_mul(k).saturating_mul(2)
}

#[inline]
fn drop_flops(k_before: usize, pos: usize) -> u64 {
    let p2 = k_before.saturating_sub(1).saturating_sub(pos) as u64;
    p2.saturating_mul(p2)
        .saturating_mul(2)
        .saturating_add(p2.saturating_mul(8))
}

#[inline]
fn compute_slack_at_constraint(
    qp: &SchurQpCore,
    state: &StackLdltState,
    ru: &[f64],
    lam_cur: &[f64],
    j: usize,
) -> f64 {
    let m_pad = qp.m_pad;
    let mut s = ru[j];
    for r in 0..state.k {
        let ar = state.act[r] as usize;
        s = fmadd(qp.m_mat[ar * m_pad + j], lam_cur[r], s);
    }
    s
}

/// Shared finalizer for 0-iter fast path and `iters >= 1` path: reads active residuals directly
/// from the freshly computed `slacks_ws` vector (zero `O(k^2)` recompute) and recovers the primal
/// solution `z* = x_u(theta) - G_W^T lam` in row-major order via [`simd_index::axpy_f64`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn finalize_daqp_solution(
    qp: &SchurQpCore,
    th: &[f64],
    ru: &[f64],
    ru_inf: f64,
    act: &[u16],
    lam_cur: &[f64],
    slacks_ws: &[f64],
    cond_ratio_lb: f64,
    max_inact_viol: f64,
    iters: u32,
    adds: u32,
    drops: u32,
    exchanges: u32,
    mut actual_flops: u64,
    tier: CpuTier,
    z_out: &mut [f64],
    lam_act_out: &mut [f64],
    act_out: &mut Vec<u16>,
) -> Option<(DaqpQueryStats, DaqpFastCert)> {
    let n = qp.raw.n;
    let p = qp.raw.p;
    let k = act.len();
    if lam_act_out.len() < k {
        return None;
    }

    let mut max_act_res = 0.0f64;
    let mut max_lam = 1.0f64;
    let mut lam_l1 = 0.0f64;
    let mut max_act_ru = 0.0f64;
    for r in 0..k {
        let ar = act[r] as usize;
        let s_r = slacks_ws[ar].abs();
        if !s_r.is_finite() {
            return None;
        }
        if s_r > max_act_res {
            max_act_res = s_r;
        }
        let lr = lam_cur[r].abs();
        if !lr.is_finite() {
            return None;
        }
        if lr > max_lam {
            max_lam = lr;
        }
        lam_l1 += lr;
        let ra = ru[ar].abs();
        if ra > max_act_ru {
            max_act_ru = ra;
        }
    }
    if !lam_l1.is_finite() {
        return None;
    }

    // Row-major primal recovery: `z = xe0 + Xe * th`, then `z += (-lam[r]) * G[act[r], :]`.
    for j in 0..n {
        let mut val = qp.xe0[j];
        let xe_row = &qp.xe[j * p..(j + 1) * p];
        for d in 0..p {
            val = fmadd(xe_row[d], th[d], val);
        }
        z_out[j] = val;
    }
    for r in 0..k {
        let ar = act[r] as usize;
        simd_index::axpy_f64(
            &mut z_out[..n],
            &qp.g_mat[ar * n..(ar + 1) * n],
            -lam_cur[r],
            tier,
        );
    }
    if !z_out[..n].iter().all(|v| v.is_finite()) {
        return None;
    }
    actual_flops =
        actual_flops.saturating_add((n as u64).saturating_mul((p + k) as u64).saturating_mul(2));

    act_out.clear();
    act_out.extend_from_slice(act);
    lam_act_out[..k].copy_from_slice(&lam_cur[..k]);

    let kkt_res = max_inact_viol.max(max_act_res) / (1.0 + ru_inf);
    if !kkt_res.is_finite() {
        return None;
    }

    Some((
        DaqpQueryStats {
            iters,
            adds,
            drops,
            exchanges,
            used_fallback: false,
            certified_leaf: false,
            leaf_id: 0,
            actual_flops,
            kkt_res,
        },
        DaqpFastCert {
            cond_ratio_lb,
            max_inact_viol,
            max_act_res,
            max_lam,
            lam_l1,
            max_act_ru,
        },
    ))
}

/// Deterministic dual-feasible DAQP solve starting from a leaf [`PreFactoredLdlt`].
///
/// Returns `Some(stats)` on certified primal/dual convergence within `max_iters`, writing the
/// primal vector into `z_out[..n]`, final active inequality indices into `act_out`, and
/// corresponding nonnegative multipliers into `lam_act_out[..act_out.len()]`.
/// Returns `None` if `max_iters` is exhausted, the problem is infeasible, `k` exceeds
/// [`CERT_MAX_K`], or any numerical guard fails (triggering safe fallback).
#[allow(clippy::too_many_arguments)]
pub fn solve_from_prefactored(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    th: &[f64],
    ru: &[f64],
    max_iters: u32,
    z_out: &mut [f64],
    lam_act_out: &mut [f64],
    act_out: &mut Vec<u16>,
) -> Option<DaqpQueryStats> {
    match solve_from_prefactored_outcome(qp, pf, th, ru, max_iters, z_out, lam_act_out, act_out) {
        DaqpSolveOutcome::Optimal(stats, _) => Some(stats),
        DaqpSolveOutcome::PrimalInfeasible(_) | DaqpSolveOutcome::Failed(_) => None,
    }
}

/// Internal variant of [`solve_from_prefactored`] returning the full [`DaqpSolveOutcome`]
/// (distinguishing verified [`DaqpSolveOutcome::PrimalInfeasible`] from [`DaqpSolveOutcome::Failed`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_from_prefactored_outcome(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    th: &[f64],
    ru: &[f64],
    max_iters: u32,
    z_out: &mut [f64],
    lam_act_out: &mut [f64],
    act_out: &mut Vec<u16>,
) -> DaqpSolveOutcome {
    let m = qp.raw.m;
    let p = qp.raw.p;
    if th.len() < p || ru.len() < m || !th[..p].iter().all(|v| v.is_finite()) {
        return DaqpSolveOutcome::Failed(0);
    }
    let mut ru_inf = 0.0f64;
    for &rv in &ru[..m] {
        if !rv.is_finite() {
            return DaqpSolveOutcome::Failed(0);
        }
        let av = rv.abs();
        if av > ru_inf {
            ru_inf = av;
        }
    }
    let mut ldlt_ws = StackLdltState::new();
    let mut slacks_ws = vec![0.0f64; qp.m_pad.max(m)];
    solve_from_prefactored_with_cert_ws(
        qp,
        pf,
        th,
        ru,
        ru_inf,
        max_iters,
        false,
        CpuTier::active(),
        &mut ldlt_ws,
        &mut slacks_ws,
        z_out,
        lam_act_out,
        act_out,
    )
}

/// Zero-clear workspace variant of [`solve_from_prefactored_outcome`]:
/// - Solves `L D L^T lam = -r_{u, W}` directly from packed `pf` via [`PreFactoredLdlt::solve_neg_ru`].
/// - On 0-iter convergence, evaluates all slacks in one AVX2 pass via [`simd_index::schur_slacks_f64`],
///   reads active residuals directly from `slacks_ws`, and returns **without touching `ldlt_ws`**.
/// - Unpacks `pf` into `ldlt_ws` lazily (only active `k x k` lower triangle, zero 32 KiB memset)
///   only when `iters >= 1` is required.
/// - Returns [`DaqpSolveOutcome::PrimalInfeasible`] when hitting a dual-verified linearly dependent
///   unblocked step within `max_iters`, and [`DaqpSolveOutcome::Failed`] on `max_iters`, non-finite
///   values, near-singular pivots, or `k >= CERT_MAX_K`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_from_prefactored_with_cert_ws(
    qp: &SchurQpCore,
    pf: &PreFactoredLdlt,
    th: &[f64],
    ru: &[f64],
    ru_inf: f64,
    max_iters: u32,
    skip_cond_lb: bool,
    tier: CpuTier,
    ldlt_ws: &mut StackLdltState,
    slacks_ws: &mut [f64],
    z_out: &mut [f64],
    lam_act_out: &mut [f64],
    act_out: &mut Vec<u16>,
) -> DaqpSolveOutcome {
    let n = qp.raw.n;
    let m = qp.raw.m;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;

    if m > u16::MAX as usize
        || pf.act.len() > CERT_MAX_K
        || th.len() < p
        || ru.len() < m
        || slacks_ws.len() < m
        || z_out.len() < n
        || !ru_inf.is_finite()
    {
        return DaqpSolveOutcome::Failed(0);
    }

    let k0 = pf.act.len();
    let mut lam_cur = [0.0f64; CERT_MAX_K];
    let mut actual_flops = tri_solve_flops(k0);

    // -----------------------------------------------------------------------
    // 0-Iter Zero-Unpack Fast Path: solve directly on packed `pf` without touching `ldlt_ws`.
    // -----------------------------------------------------------------------
    if !pf.solve_neg_ru(&ru[..m], &mut lam_cur) {
        return DaqpSolveOutcome::Failed(actual_flops);
    }

    let mut min_lam_score = 0.0f64;
    let mut init_drop_pos: Option<usize> = None;
    for r in 0..k0 {
        let v = lam_cur[r];
        if !v.is_finite() {
            return DaqpSolveOutcome::Failed(actual_flops);
        }
        let sc = v * qp.daqp_p0_scale[pf.act[r] as usize];
        if !sc.is_finite() {
            return DaqpSolveOutcome::Failed(actual_flops);
        }
        if sc < 0.0 {
            let better = match init_drop_pos {
                None => true,
                Some(prev) => {
                    sc < min_lam_score || (sc == min_lam_score && pf.act[r] < pf.act[prev])
                }
            };
            if better {
                min_lam_score = sc;
                init_drop_pos = Some(r);
            }
        }
    }
    actual_flops = actual_flops.saturating_add(k0 as u64);

    let mut pending_add: Option<u16> = None;
    let mut first_pending_slack: Option<f64> = None;

    if init_drop_pos.is_none() {
        let slack_slice: &[f64] = if k0 == 0 {
            &ru[..m]
        } else {
            simd_index::schur_slacks_f64(
                ru,
                &qp.m_mat,
                m,
                m_pad,
                &pf.act,
                &lam_cur[..k0],
                slacks_ws,
                tier,
            );
            &slacks_ws[..m]
        };
        actual_flops = actual_flops
            .saturating_add((m as u64).saturating_mul((k0 as u64).saturating_mul(2)))
            .saturating_add(m as u64);

        let mut in_pf = [0u64; 4];
        for &c in &pf.act {
            let idx = c as usize;
            if idx < 256 {
                in_pf[idx >> 6] |= 1u64 << (idx & 63);
            }
        }

        let mut worst_j: Option<u16> = None;
        let mut min_s_scaled = f64::INFINITY;
        let mut worst_raw_s = f64::INFINITY;
        let mut min_raw_s = f64::INFINITY;
        for j in 0..m {
            if qp.is_eq[j] {
                continue;
            }
            let is_act = if j < 256 {
                ((in_pf[j >> 6] >> (j & 63)) & 1u64) != 0
            } else {
                pf.act.contains(&(j as u16))
            };
            if is_act {
                continue;
            }
            let s_val = slack_slice[j];
            if !s_val.is_finite() {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            if s_val < min_raw_s {
                min_raw_s = s_val;
            }
            let s_sc = s_val * qp.daqp_p1_scale[j];
            if !s_sc.is_finite() {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            let j_u16 = j as u16;
            let better = match worst_j {
                None => true,
                Some(prev) => s_sc < min_s_scaled || (s_sc == min_s_scaled && j_u16 < prev),
            };
            if better {
                min_s_scaled = s_sc;
                worst_raw_s = s_val;
                worst_j = Some(j_u16);
            }
        }

        match worst_j {
            None => {
                let cond_ratio_lb = if k0 == 0 { 1.0 } else { pf.cond_ratio_lb };
                return match finalize_daqp_solution(
                    qp,
                    th,
                    ru,
                    ru_inf,
                    &pf.act[..k0],
                    &lam_cur[..k0],
                    slack_slice,
                    cond_ratio_lb,
                    0.0,
                    0,
                    0,
                    0,
                    0,
                    actual_flops,
                    tier,
                    z_out,
                    lam_act_out,
                    act_out,
                ) {
                    Some((stats, cert)) => DaqpSolveOutcome::Optimal(stats, cert),
                    None => DaqpSolveOutcome::Failed(actual_flops),
                };
            }
            Some(_) if min_s_scaled >= -CERT_ZERO_TOL => {
                let cond_ratio_lb = if k0 == 0 { 1.0 } else { pf.cond_ratio_lb };
                return match finalize_daqp_solution(
                    qp,
                    th,
                    ru,
                    ru_inf,
                    &pf.act[..k0],
                    &lam_cur[..k0],
                    slack_slice,
                    cond_ratio_lb,
                    (-min_raw_s).max(0.0),
                    0,
                    0,
                    0,
                    0,
                    actual_flops,
                    tier,
                    z_out,
                    lam_act_out,
                    act_out,
                ) {
                    Some((stats, cert)) => DaqpSolveOutcome::Optimal(stats, cert),
                    None => DaqpSolveOutcome::Failed(actual_flops),
                };
            }
            Some(j_u16) => {
                if max_iters == 0 {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                pending_add = Some(j_u16);
                first_pending_slack = Some(worst_raw_s);
            }
        }
    } else if max_iters == 0 {
        return DaqpSolveOutcome::Failed(actual_flops);
    }

    // Lazily unpack active `k0 x k0` lower triangle into reusable `ldlt_ws` (zero 32 KiB memset).
    ldlt_ws.load_prefactored(pf);

    let mut p_dir = [0.0f64; CERT_MAX_K];
    let mut y_buf = [0.0f64; CERT_MAX_K];

    let mut iters = 0u32;
    let mut adds = 0u32;
    let mut drops = 0u32;
    let mut exchanges = 0u32;

    // -----------------------------------------------------------------------
    // Phase 0: Dual repair (only when initial lam_cur had a negative entry).
    // -----------------------------------------------------------------------
    if let Some(mut pos) = init_drop_pos {
        loop {
            if iters >= max_iters {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            iters += 1;
            drops += 1;

            let k_before = ldlt_ws.k;
            actual_flops = actual_flops
                .saturating_add(k_before as u64)
                .saturating_add(drop_flops(k_before, pos));
            if !ldlt_ws.drop_at(pos) {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            actual_flops = actual_flops.saturating_add(tri_solve_flops(ldlt_ws.k));
            if !ldlt_ws.solve_neg_ru(ru, &mut lam_cur) {
                return DaqpSolveOutcome::Failed(actual_flops);
            }

            let mut min_score = 0.0f64;
            let mut next_drop: Option<usize> = None;
            for r in 0..ldlt_ws.k {
                let v = lam_cur[r];
                if !v.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                let sc = v * qp.daqp_p0_scale[ldlt_ws.act[r] as usize];
                if !sc.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                if sc < 0.0 {
                    let better = match next_drop {
                        None => true,
                        Some(prev) => {
                            sc < min_score
                                || (sc == min_score && ldlt_ws.act[r] < ldlt_ws.act[prev])
                        }
                    };
                    if better {
                        min_score = sc;
                        next_drop = Some(r);
                    }
                }
            }
            actual_flops = actual_flops.saturating_add(ldlt_ws.k as u64);
            match next_drop {
                Some(next_pos) => pos = next_pos,
                None => break,
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 1: Exact dual-feasible Goldfarb-Idnani / DAQP active-set loop.
    // Maintains the exact affine invariant across partial/exchange steps via
    // `(pending_add, lam_pending)` so `s_W = 0` and `lam >= 0` hold throughout.
    // -----------------------------------------------------------------------
    let mut lam_pending = 0.0f64;
    let max_inact_viol: f64;

    loop {
        let (j_star, s_j) = if let Some(pj) = pending_add {
            if let Some(s0) = first_pending_slack.take() {
                (pj, s0)
            } else {
                let j_idx = pj as usize;
                let base_s = compute_slack_at_constraint(qp, ldlt_ws, ru, &lam_cur, j_idx);
                let s_val = fmadd(qp.m_mat[j_idx * m_pad + j_idx], lam_pending, base_s);
                actual_flops =
                    actual_flops.saturating_add(((ldlt_ws.k + 1) as u64).saturating_mul(2));
                if !s_val.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                if s_val >= -CERT_ZERO_TOL && lam_pending <= 0.0 {
                    pending_add = None;
                    lam_pending = 0.0;
                    continue;
                }
                (pj, s_val)
            }
        } else {
            let k = ldlt_ws.k;
            let slack_slice: &[f64] = if k == 0 {
                &ru[..m]
            } else {
                simd_index::schur_slacks_f64(
                    ru,
                    &qp.m_mat,
                    m,
                    m_pad,
                    &ldlt_ws.act[..k],
                    &lam_cur[..k],
                    slacks_ws,
                    tier,
                );
                &slacks_ws[..m]
            };
            actual_flops = actual_flops
                .saturating_add((m as u64).saturating_mul((k as u64).saturating_mul(2)))
                .saturating_add(m as u64);

            let mut worst_j: Option<u16> = None;
            let mut min_s_scaled = f64::INFINITY;
            let mut worst_raw_s = f64::INFINITY;
            let mut min_raw_s = f64::INFINITY;
            for j in 0..m {
                if qp.is_eq[j] {
                    continue;
                }
                let j_u16 = j as u16;
                if ldlt_ws.contains(j_u16) {
                    continue;
                }
                let s_val = slack_slice[j];
                if !s_val.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                if s_val < min_raw_s {
                    min_raw_s = s_val;
                }
                let s_sc = s_val * qp.daqp_p1_scale[j];
                if !s_sc.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                let better = match worst_j {
                    None => true,
                    Some(prev) => s_sc < min_s_scaled || (s_sc == min_s_scaled && j_u16 < prev),
                };
                if better {
                    min_s_scaled = s_sc;
                    worst_raw_s = s_val;
                    worst_j = Some(j_u16);
                }
            }

            match worst_j {
                None => {
                    max_inact_viol = 0.0;
                    break;
                }
                Some(_) if min_s_scaled >= -CERT_ZERO_TOL => {
                    max_inact_viol = (-min_raw_s).max(0.0);
                    break;
                }
                Some(j_u16) => {
                    pending_add = Some(j_u16);
                    lam_pending = 0.0;
                    (j_u16, worst_raw_s)
                }
            }
        };

        if iters >= max_iters {
            return DaqpSolveOutcome::Failed(actual_flops);
        }
        iters += 1;

        let k = ldlt_ws.k;
        let Some(d_new) = ldlt_ws.solve_add_direction(qp, j_star, &mut p_dir, &mut y_buf) else {
            return DaqpSolveOutcome::Failed(actual_flops);
        };
        actual_flops = actual_flops.saturating_add(
            (k as u64)
                .saturating_mul(k as u64)
                .saturating_mul(2)
                .saturating_add((k as u64).saturating_mul(3)),
        );

        // Dual blocking ratio test: `t_r = lam_cur[r] / (-p_r)` over `p_r < -BLOCKING_DIR_TOL`,
        // tie-broken by smallest constraint index `ldlt_ws.act[r]`.
        let mut blk_pos: Option<usize> = None;
        let mut t_blk = f64::INFINITY;
        for r in 0..k {
            let pr = p_dir[r];
            if pr < -BLOCKING_DIR_TOL {
                let tr = lam_cur[r] / (-pr);
                if !tr.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                let better = match blk_pos {
                    None => true,
                    Some(prev) => tr < t_blk || (tr == t_blk && ldlt_ws.act[r] < ldlt_ws.act[prev]),
                };
                if better {
                    t_blk = tr;
                    blk_pos = Some(r);
                }
            }
        }
        let is_indep = d_new > CERT_PIVOT_DIAG_TOL;
        let t_full = if is_indep {
            let tf = (-s_j).max(0.0) / d_new;
            if !tf.is_finite() {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            tf
        } else {
            f64::INFINITY
        };
        actual_flops = actual_flops.saturating_add((k as u64).saturating_mul(2).saturating_add(2));

        if is_indep && t_full <= t_blk {
            // Full Step: append `j_star` to the working set and re-solve `L D L^T lam = -ru_{W'}`
            // directly to eliminate accumulated floating-point drift from preceding partial steps.
            if k >= CERT_MAX_K {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            if !ldlt_ws.append_from_cached_y(j_star, &y_buf, d_new) {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            if !ldlt_ws.solve_neg_ru(ru, &mut lam_cur) {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            for v in &mut lam_cur[..ldlt_ws.k] {
                if !v.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                *v = v.max(0.0);
            }
            actual_flops = actual_flops
                .saturating_add((k as u64).saturating_add(1))
                .saturating_add(tri_solve_flops(ldlt_ws.k));
            adds += 1;
            pending_add = None;
            lam_pending = 0.0;
        } else if let Some(r_blk) = blk_pos {
            // Partial / Degenerate Exchange Step: drop blocking constraint `r_blk` while keeping
            // `pending_add = Some(j_star)` and accumulating `lam_pending += t_blk`.
            for r in 0..k {
                if r == r_blk {
                    continue;
                }
                let v = fmadd(t_blk, p_dir[r], lam_cur[r]);
                if !v.is_finite() {
                    return DaqpSolveOutcome::Failed(actual_flops);
                }
                lam_cur[r] = v.max(0.0);
            }
            lam_cur.copy_within((r_blk + 1)..k, r_blk);
            lam_pending += t_blk;
            if !lam_pending.is_finite() {
                return DaqpSolveOutcome::Failed(actual_flops);
            }

            actual_flops = actual_flops
                .saturating_add((k as u64).saturating_mul(2))
                .saturating_add(drop_flops(k, r_blk));
            if !ldlt_ws.drop_at(r_blk) {
                return DaqpSolveOutcome::Failed(actual_flops);
            }
            drops += 1;
            if !is_indep {
                exchanges += 1;
            }
        } else {
            // `!is_indep && blk_pos.is_none()`: require strict negative scaled slack
            // (`s_j * daqp_p1_scale[j*] < -CERT_ZERO_TOL`, guarding against `lam_pending > 0`
            // with nonnegative slack), linear normal dependence (`A` or `G = A H_tilde` +
            // Schur `M`), and deterministic 106-bit EFT Farkas RHS proof.
            if s_j * qp.daqp_p1_scale[j_star as usize] < -CERT_ZERO_TOL
                && verify_primal_infeasible_dependent_step(qp, ldlt_ws, j_star, d_new, &p_dir)
                && verify_farkas_infeasible_at_theta_eft(qp, ldlt_ws, j_star, &p_dir, th)
            {
                actual_flops =
                    actual_flops.saturating_add(flops_for_infeasible_farkas_cert(n, p, k));
                return DaqpSolveOutcome::PrimalInfeasible(DaqpQueryStats {
                    iters,
                    adds,
                    drops,
                    exchanges,
                    used_fallback: false,
                    certified_leaf: false,
                    leaf_id: 0,
                    actual_flops,
                    kkt_res: 0.0,
                });
            }
            return DaqpSolveOutcome::Failed(actual_flops);
        }
    }

    // -----------------------------------------------------------------------
    // Final active residual read (already fresh in `slacks_ws`) & primal recovery.
    // -----------------------------------------------------------------------
    let k = ldlt_ws.k;
    let cond_ratio_lb = if k == 0 {
        1.0
    } else if skip_cond_lb {
        0.0
    } else if qp.n_eq == 0 && qp.well_conditioned_ru {
        actual_flops = actual_flops.saturating_add(
            (k as u64)
                .saturating_mul(k as u64)
                .saturating_mul(2)
                .saturating_add(8),
        );
        ldlt_ws.cond_ratio_lb_fast(qp)
    } else {
        0.0
    };

    let final_slacks = if k == 0 { &ru[..m] } else { &slacks_ws[..m] };
    match finalize_daqp_solution(
        qp,
        th,
        ru,
        ru_inf,
        &ldlt_ws.act[..k],
        &lam_cur[..k],
        final_slacks,
        cond_ratio_lb,
        max_inact_viol,
        iters,
        adds,
        drops,
        exchanges,
        actual_flops,
        tier,
        z_out,
        lam_act_out,
        act_out,
    ) {
        Some((stats, cert)) => DaqpSolveOutcome::Optimal(stats, cert),
        None => DaqpSolveOutcome::Failed(actual_flops),
    }
}

/// Normalized `theta`-space Benders feasibility boundary `(bn, br)` extracted from a
/// primal-infeasible DAQP trajectory, together with its linearly independent Farkas working set
/// `w_farkas` and strictly positive-weight Farkas support subset `s_farkas`.
#[derive(Clone, Debug)]
pub(super) struct InfeasibleBendersCut {
    pub bn: Vec<f64>,
    pub br: f64,
    pub w_farkas: Vec<u16>,
    pub s_farkas: Vec<u16>,
}

/// Extract the exact normalized `theta`-space Benders feasibility boundary `(bn, br)` and Farkas
/// working-set seeds `(w_farkas, s_farkas)` for a primal-infeasible point `theta` in `0` LPs by
/// running DAQP from `PreFactoredLdlt::empty()`.
///
/// When DAQP terminates at a dual-verified linearly dependent unblocked step
/// (`a_{j*} + sum_r p_r^+ a_{act[r]} == 0` in original / equality-nullspace coordinates),
/// `g_inf(theta) = r_{u, j*}(theta) + sum_r p_r^+ r_{u, act[r]}(theta) = s_c0 + s_cth^T theta < 0`
/// is an exact Farkas infeasibility certificate for every `theta` with `bn^T theta < br`.
pub(super) fn extract_infeasible_benders_cut(
    qp: &SchurQpCore,
    theta: &[f64],
    ru: &[f64],
    max_iters: u32,
) -> Option<InfeasibleBendersCut> {
    let m = qp.raw.m;
    let p = qp.raw.p;
    let m_pad = qp.m_pad;
    if p == 0
        || m > u16::MAX as usize
        || theta.len() < p
        || ru.len() < m
        || !theta[..p].iter().all(|v| v.is_finite())
        || !ru[..m].iter().all(|v| v.is_finite())
    {
        return None;
    }

    let tier = CpuTier::active();
    let mut ldlt_ws = Box::new(StackLdltState::new());
    let mut slacks_ws = vec![0.0f64; m_pad.max(m)];
    let mut lam_cur = [0.0f64; CERT_MAX_K];
    let mut p_dir = [0.0f64; CERT_MAX_K];
    let mut y_buf = [0.0f64; CERT_MAX_K];
    let mut pending_add: Option<u16> = None;
    let mut lam_pending = 0.0f64;
    let mut iters = 0u32;

    loop {
        let (j_star, s_j) = if let Some(pj) = pending_add {
            let j_idx = pj as usize;
            let base_s = compute_slack_at_constraint(qp, &ldlt_ws, ru, &lam_cur, j_idx);
            let s_val = fmadd(qp.m_mat[j_idx * m_pad + j_idx], lam_pending, base_s);
            if !s_val.is_finite() {
                return None;
            }
            if s_val >= -CERT_ZERO_TOL && lam_pending <= 0.0 {
                pending_add = None;
                lam_pending = 0.0;
                continue;
            }
            (pj, s_val)
        } else {
            let k = ldlt_ws.k;
            let slack_slice: &[f64] = if k == 0 {
                &ru[..m]
            } else {
                simd_index::schur_slacks_f64(
                    ru,
                    &qp.m_mat,
                    m,
                    m_pad,
                    &ldlt_ws.act[..k],
                    &lam_cur[..k],
                    &mut slacks_ws,
                    tier,
                );
                &slacks_ws[..m]
            };
            let mut worst_j: Option<u16> = None;
            let mut min_s = f64::INFINITY;
            for j in 0..m {
                if qp.is_eq[j] {
                    continue;
                }
                let j_u16 = j as u16;
                if ldlt_ws.contains(j_u16) {
                    continue;
                }
                let s_val = slack_slice[j];
                if !s_val.is_finite() {
                    return None;
                }
                let better = match worst_j {
                    None => true,
                    Some(prev) => s_val < min_s || (s_val == min_s && j_u16 < prev),
                };
                if better {
                    min_s = s_val;
                    worst_j = Some(j_u16);
                }
            }
            match worst_j {
                None => return None,
                Some(_) if min_s >= -CERT_ZERO_TOL => return None,
                Some(j_u16) => {
                    pending_add = Some(j_u16);
                    lam_pending = 0.0;
                    (j_u16, min_s)
                }
            }
        };

        if iters >= max_iters {
            return None;
        }
        iters += 1;

        let k = ldlt_ws.k;
        let d_new = ldlt_ws.solve_add_direction(qp, j_star, &mut p_dir, &mut y_buf)?;

        let mut blk_pos: Option<usize> = None;
        let mut t_blk = f64::INFINITY;
        for r in 0..k {
            let pr = p_dir[r];
            if pr < -BLOCKING_DIR_TOL {
                let tr = lam_cur[r] / (-pr);
                if !tr.is_finite() {
                    return None;
                }
                let better = match blk_pos {
                    None => true,
                    Some(prev) => tr < t_blk || (tr == t_blk && ldlt_ws.act[r] < ldlt_ws.act[prev]),
                };
                if better {
                    t_blk = tr;
                    blk_pos = Some(r);
                }
            }
        }
        let is_indep = d_new > CERT_PIVOT_DIAG_TOL;
        let t_full = if is_indep {
            let tf = (-s_j).max(0.0) / d_new;
            if !tf.is_finite() {
                return None;
            }
            tf
        } else {
            f64::INFINITY
        };

        if is_indep && t_full <= t_blk {
            if k >= CERT_MAX_K {
                return None;
            }
            if !ldlt_ws.append_from_cached_y(j_star, &y_buf, d_new) {
                return None;
            }
            if !ldlt_ws.solve_neg_ru(ru, &mut lam_cur) {
                return None;
            }
            for v in &mut lam_cur[..ldlt_ws.k] {
                if !v.is_finite() {
                    return None;
                }
                *v = v.max(0.0);
            }
            pending_add = None;
            lam_pending = 0.0;
        } else if let Some(r_blk) = blk_pos {
            for r in 0..k {
                if r == r_blk {
                    continue;
                }
                let v = fmadd(t_blk, p_dir[r], lam_cur[r]);
                if !v.is_finite() {
                    return None;
                }
                lam_cur[r] = v.max(0.0);
            }
            lam_cur.copy_within((r_blk + 1)..k, r_blk);
            lam_pending += t_blk;
            if !lam_pending.is_finite() || !ldlt_ws.drop_at(r_blk) {
                return None;
            }
        } else {
            if !(s_j < -CERT_ZERO_TOL)
                || !verify_primal_infeasible_dependent_step(qp, &ldlt_ws, j_star, d_new, &p_dir)
            {
                return None;
            }
            let j_idx = j_star as usize;
            let mut s_c0 = qp.ru0[j_idx];
            let mut s_cth = vec![0.0f64; p];
            for d in 0..p {
                s_cth[d] = qp.ru_t[d * m_pad + j_idx];
            }
            let mut s_farkas = Vec::with_capacity(k);
            for r in 0..k {
                let pr = p_dir[r].max(0.0);
                if pr == 0.0 {
                    continue;
                }
                if pr > 1e-12 {
                    s_farkas.push(ldlt_ws.act[r]);
                }
                let ar = ldlt_ws.act[r] as usize;
                s_c0 = fmadd(pr, qp.ru0[ar], s_c0);
                for d in 0..p {
                    s_cth[d] = fmadd(pr, qp.ru_t[d * m_pad + ar], s_cth[d]);
                }
            }
            if !s_c0.is_finite() || !s_cth.iter().all(|v| v.is_finite()) {
                return None;
            }
            let mut g_at_th = s_c0;
            for d in 0..p {
                g_at_th = fmadd(s_cth[d], theta[d], g_at_th);
            }
            if !(g_at_th.is_finite() && g_at_th < 0.0) {
                return None;
            }

            let mut a_inf = 0.0f64;
            for &v in &s_cth {
                a_inf = a_inf.max(v.abs());
            }
            if !(a_inf.is_finite() && a_inf > 1e-12) {
                return None;
            }
            let mut s2 = 0.0f64;
            for &v in &s_cth {
                let sv = v / a_inf;
                s2 = fmadd(sv, sv, s2);
            }
            let nrm = a_inf * s2.sqrt();
            if !(nrm.is_finite() && nrm > 1e-12) {
                return None;
            }
            let inv = 1.0 / nrm;
            let br = -s_c0 * inv;
            if !br.is_finite() {
                return None;
            }
            for v in &mut s_cth {
                *v *= inv;
                if !v.is_finite() {
                    return None;
                }
            }
            return Some(InfeasibleBendersCut {
                bn: s_cth,
                br,
                w_farkas: ldlt_ws.act[..k].to_vec(),
                s_farkas,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use empqp_core::linalg::verify_kkt_orig;
    use empqp_core::types::{
        ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveStatus,
    };

    use crate::index::preprocess::PreprocessedPartition;
    use crate::solver::{OnlineSolver, OnlineStatus};

    fn build_schur_core(raw: &MpqpRaw) -> SchurQpCore {
        let (n, m, p) = (raw.n, raw.m, raw.p);
        let mut theta_center = Vec::with_capacity(p);
        let mut theta_scale = Vec::with_capacity(p);
        let mut a_reg = Vec::with_capacity(2 * p * p);
        let mut b_reg = Vec::with_capacity(2 * p);
        for j in 0..p {
            let lo = raw.thmin[j];
            let hi = raw.thmax[j];
            theta_center.push(0.5 * (lo + hi));
            theta_scale.push((0.5 * (hi - lo)).max(1.0));
            let mut row_pos = vec![0.0; p];
            row_pos[j] = 1.0;
            a_reg.extend_from_slice(&row_pos);
            b_reg.push(hi);
            let mut row_neg = vec![0.0; p];
            row_neg[j] = -1.0;
            a_reg.extend_from_slice(&row_neg);
            b_reg.push(-lo);
        }
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m,
            p,
            min_norm_radius: 1e-7,
            theta_center: theta_center.clone(),
            theta_scale,
            n_regions: 1,
            region_halfspace_offsets: vec![0, (2 * p) as u64],
            a_reg,
            b_reg,
            cheb_centers: theta_center,
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0; n * p],
            g_z: vec![0.0; n],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let prep = PreprocessedPartition::build(&sol, Some(raw), 1e-8, false, 1)
            .expect("PreprocessedPartition::build failed");
        prep.qp_core
            .expect("strictly convex MpqpRaw must produce SchurQpCore")
    }

    fn eval_ru(qp: &SchurQpCore, th: &[f64]) -> Vec<f64> {
        let m = qp.raw.m;
        let p = qp.raw.p;
        let m_pad = qp.m_pad;
        let mut ru = vec![0.0f64; m];
        for j in 0..m {
            let mut s = qp.ru0[j];
            for d in 0..p {
                s = fmadd(qp.ru_t[d * m_pad + j], th[d], s);
            }
            ru[j] = s;
        }
        ru
    }

    fn build_full_lambda(qp: &SchurQpCore, th: &[f64], act: &[u16], lam_act: &[f64]) -> Vec<f64> {
        let m = qp.raw.m;
        let p = qp.raw.p;
        let mut lam = vec![0.0f64; m];
        for (r, &a) in act.iter().enumerate() {
            lam[a as usize] = lam_act[r];
        }
        for e in 0..qp.n_eq {
            let mut v = qp.lame0[e];
            for d in 0..p {
                v = fmadd(qp.lame[e * p + d], th[d], v);
            }
            for (r, &a) in act.iter().enumerate() {
                v = fmadd(-qp.me_inv_ae_hinv_at[e * m + a as usize], lam_act[r], v);
            }
            lam[qp.raw.eq[e] as usize] = v;
        }
        lam
    }

    fn max_ldlt_reconstruction_err(state: &StackLdltState, qp: &SchurQpCore) -> f64 {
        let k = state.k;
        let mut max_err = 0.0f64;
        for i in 0..k {
            for j in 0..k {
                let lim = i.min(j);
                let mut sum = 0.0f64;
                for t in 0..=lim {
                    let l_it = if t == i {
                        1.0
                    } else {
                        state.l[i * CERT_MAX_K + t]
                    };
                    let l_jt = if t == j {
                        1.0
                    } else {
                        state.l[j * CERT_MAX_K + t]
                    };
                    sum = fmadd(l_it * state.d[t], l_jt, sum);
                }
                let exact = schur_entry_sym(qp, state.act[i] as usize, state.act[j] as usize);
                max_err = max_err.max((sum - exact).abs());
            }
        }
        max_err
    }

    fn make_dense_5d_qp() -> MpqpRaw {
        let n = 5usize;
        let m = 6usize;
        let p = 2usize;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as i32 - j as i32).abs();
                h[i * n + j] = if d == 0 {
                    3.0 + 0.3 * (i as f64)
                } else {
                    0.45f64.powi(d) * if (i + j) % 2 == 0 { 1.0 } else { -0.7 }
                };
            }
        }
        let a = vec![
            1.6, 0.25, -0.2, 0.1, 0.0, // c0 (strictly diagonally dominant)
            -0.2, 1.7, 0.3, -0.25, 0.15, // c1
            0.3, -0.25, 1.8, 0.2, -0.15, // c2
            0.1, 0.2, -0.25, 1.9, 0.3, // c3
            -0.25, 0.15, 0.2, -0.2, 1.75, // c4
            0.6, 0.5, 0.4, 0.3, 0.2, // c5
        ];
        MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f: vec![0.1, -0.2, 0.3, -0.1, 0.2],
            f_th: vec![-1.0, 0.2, 0.3, -1.0, -0.5, 0.4, 0.2, -0.8, -0.3, -0.6],
            a,
            b: vec![0.5; m],
            b_th: vec![0.0; m * p],
            thmin: vec![-2.0, -2.0],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        }
    }

    #[test]
    fn test_ldlt_append_and_drop_positions_exact_reconstruction() {
        let raw = make_dense_5d_qp();
        let qp = build_schur_core(&raw);

        let pf = PreFactoredLdlt::factor_from_schur(&qp, &[0, 2]).expect("factor [0, 2]");
        assert_eq!(pf.act, vec![0, 2]);
        assert_eq!(pf.l_packed.len(), 1);
        assert_eq!(pf.d_inv.len(), 2);
        assert!(pf.min_d > CERT_PIVOT_DIAG_TOL);
        assert!(pf.cond_ratio_lb > 0.0 && pf.cond_ratio_lb <= 1.0);
        assert!(pf.inv_norm_ub.is_finite() && pf.inv_norm_ub > 0.0);
        assert!(pf.memory_bytes() > std::mem::size_of::<PreFactoredLdlt>());

        let mut st = StackLdltState::new();
        st.load_prefactored(&pf);
        assert!(max_ldlt_reconstruction_err(&st, &qp) <= 1e-13);

        // Append 3 more independent constraints (`4`, `1`, `3`) to reach k = 5.
        let mut p_buf = [0.0f64; CERT_MAX_K];
        let mut y_buf = [0.0f64; CERT_MAX_K];
        for &c in &[4u16, 1, 3] {
            let d_new = st
                .solve_add_direction(&qp, c, &mut p_buf, &mut y_buf)
                .expect("solve_add_direction");
            assert!(d_new > CERT_PIVOT_DIAG_TOL);
            assert!(st.append_from_cached_y(c, &y_buf, d_new));
            let err = max_ldlt_reconstruction_err(&st, &qp);
            assert!(err <= 1e-13, "append c={c} reconstruction err={err:e}");
        }
        assert_eq!(st.k, 5);
        assert_eq!(&st.act[..5], &[0, 2, 4, 1, 3]);

        // Verify solve_rhs residual at k = 5.
        let rhs = [1.2, -0.7, 0.5, 2.1, -1.3];
        let mut sol = [0.0f64; 5];
        assert!(st.solve_rhs(&rhs, &mut sol));
        for i in 0..5 {
            let mut mx = 0.0f64;
            for j in 0..5 {
                mx = fmadd(
                    schur_entry_sym(&qp, st.act[i] as usize, st.act[j] as usize),
                    sol[j],
                    mx,
                );
            }
            assert!(
                (mx - rhs[i]).abs() <= 1e-13,
                "solve_rhs residual at i={i}: {:e}",
                (mx - rhs[i]).abs()
            );
        }

        // Drop middle (pos = 2), then front (pos = 0), then tail (pos = k - 1), then remaining.
        let mut st_mid = st.clone();
        assert!(st_mid.drop_at(2));
        assert_eq!(&st_mid.act[..st_mid.k], &[0, 2, 1, 3]);
        assert!(!st_mid.contains(4));
        assert!(max_ldlt_reconstruction_err(&st_mid, &qp) <= 1e-13);

        let mut st_front = st.clone();
        assert!(st_front.drop_at(0));
        assert_eq!(&st_front.act[..st_front.k], &[2, 4, 1, 3]);
        assert!(!st_front.contains(0));
        assert!(max_ldlt_reconstruction_err(&st_front, &qp) <= 1e-13);

        let mut st_tail = st.clone();
        assert!(st_tail.drop_at(4));
        assert_eq!(&st_tail.act[..st_tail.k], &[0, 2, 4, 1]);
        assert!(!st_tail.contains(3));
        assert!(max_ldlt_reconstruction_err(&st_tail, &qp) <= 1e-13);

        // Cascaded drops all the way to k = 0, then re-append from k = 0.
        assert!(st_front.drop_at(1));
        assert!(max_ldlt_reconstruction_err(&st_front, &qp) <= 1e-13);
        assert!(st_front.drop_at(0));
        assert!(max_ldlt_reconstruction_err(&st_front, &qp) <= 1e-13);
        assert!(st_front.drop_at(1));
        assert!(max_ldlt_reconstruction_err(&st_front, &qp) <= 1e-13);
        assert!(st_front.drop_at(0));
        assert_eq!(st_front.k, 0);

        let d0 = st_front
            .solve_add_direction(&qp, 5, &mut p_buf, &mut y_buf)
            .expect("add from k=0");
        assert!(st_front.append_from_cached_y(5, &y_buf, d0));
        assert_eq!(st_front.k, 1);
        assert!(max_ldlt_reconstruction_err(&st_front, &qp) <= 1e-13);
    }

    #[test]
    fn test_solve_warm_zero_iter_and_multi_step_add_drop_vs_online_solver() {
        // 3D coupled strictly convex QP with 8 inequalities.
        let raw = MpqpRaw {
            n: 3,
            m: 8,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![
                2.5, 0.4, -0.2, //
                0.4, 2.0, 0.3, //
                -0.2, 0.3, 1.8, //
            ],
            f: vec![0.1, -0.15, 0.05],
            f_th: vec![
                -2.0, 0.2, 0.0, //
                0.0, -2.0, 0.3, //
                0.2, 0.0, -1.8, //
            ],
            a: vec![
                1.0, 0.0, 0.0, // c0: z0 <= 0.5
                -1.0, 0.0, 0.0, // c1: -z0 <= 0.5
                0.0, 1.0, 0.0, // c2: z1 <= 0.5
                0.0, -1.0, 0.0, // c3: -z1 <= 0.5
                0.0, 0.0, 1.0, // c4: z2 <= 0.5
                0.0, 0.0, -1.0, // c5: -z2 <= 0.5
                1.0, 1.0, 0.0, // c6: z0 + z1 <= 0.7
                0.0, 1.0, 1.0, // c7: z1 + z2 <= 0.7
            ],
            b: vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 0.7],
            b_th: vec![0.0; 24],
            thmin: vec![-2.0, -2.0, -2.0],
            thmax: vec![2.0, 2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = build_schur_core(&raw);
        let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver");

        // 1. 0-iteration warm start on exact active set `[0, 6]` at theta = (1.5, 0.6, -0.1).
        let th_warm = [1.5, 0.6, -0.1];
        let ref_warm = online.solve_at(&th_warm);
        assert_eq!(ref_warm.status, OnlineStatus::Optimal);
        let init_act: Vec<u16> = ref_warm.active_set.iter().map(|&i| i as u16).collect();
        let pf_exact = PreFactoredLdlt::factor_from_schur(&qp, &init_act).expect("exact pf");
        let ru_warm = eval_ru(&qp, &th_warm);
        let mut z = vec![0.0f64; 3];
        let mut lam_act = vec![0.0f64; CERT_MAX_K];
        let mut act_out = Vec::new();

        let st0 = solve_from_prefactored(
            &qp,
            &pf_exact,
            &th_warm,
            &ru_warm,
            8,
            &mut z,
            &mut lam_act,
            &mut act_out,
        )
        .expect("0-iter warm solve");
        assert_eq!(st0.iters, 0);
        assert_eq!(st0.adds, 0);
        assert_eq!(st0.drops, 0);
        assert!(st0.actual_flops <= flops_for_daqp_budget(3, 8, 3, 0, act_out.len(), 0));
        let lam_full = build_full_lambda(&qp, &th_warm, &act_out, &lam_act);
        let kkt0 = verify_kkt_orig(&raw, &th_warm, &z, &lam_full);
        assert!(kkt0.max_scaled <= 1e-11, "kkt0={:e}", kkt0.max_scaled);
        for i in 0..3 {
            assert!((z[i] - ref_warm.z[i]).abs() <= 1e-11);
        }

        // 2. Multi-step add/drop cases (1-4 steps) from empty and mismatched pre-factored sets.
        let pf_empty = PreFactoredLdlt::factor_from_schur(&qp, &[]).expect("empty pf");
        let pf_wrong = PreFactoredLdlt::factor_from_schur(&qp, &[1, 3, 5]).expect("wrong pf");
        let pf_partial = PreFactoredLdlt::factor_from_schur(&qp, &[0, 4]).expect("partial pf");

        let cases: &[(&PreFactoredLdlt, [f64; 3])] = &[
            (&pf_empty, [1.5, 1.2, 1.3]),
            (&pf_empty, [-1.4, 0.9, -1.2]),
            (&pf_wrong, [1.5, 0.6, -0.1]),
            (&pf_wrong, [0.1, 0.0, -0.05]),
            (&pf_partial, [-1.2, 1.1, 1.3]),
            (&pf_partial, [1.6, 1.4, -1.5]),
        ];

        for (case_idx, &(pf, th)) in cases.iter().enumerate() {
            let ru = eval_ru(&qp, &th);
            let stats =
                solve_from_prefactored(&qp, pf, &th, &ru, 16, &mut z, &mut lam_act, &mut act_out)
                    .unwrap_or_else(|| panic!("case {case_idx} failed"));
            assert!(stats.iters >= 1, "case {case_idx} expected >= 1 iter");
            let max_k = pf.act.len().max(act_out.len()).max(3);
            assert!(
                stats.actual_flops <= flops_for_daqp_budget(3, 8, 3, 0, max_k, stats.iters),
                "case {case_idx} flops exceeded budget"
            );

            let lam_full = build_full_lambda(&qp, &th, &act_out, &lam_act);
            let kkt = verify_kkt_orig(&raw, &th, &z, &lam_full);
            assert!(
                kkt.max_scaled <= 1e-11,
                "case {case_idx} kkt={:e}",
                kkt.max_scaled
            );

            let ref_sol = online.solve_at(&th);
            assert_eq!(ref_sol.status, OnlineStatus::Optimal);
            for i in 0..3 {
                assert!(
                    (z[i] - ref_sol.z[i]).abs() <= 1e-11,
                    "case {case_idx} z[{i}] mismatch: daqp={} online={}",
                    z[i],
                    ref_sol.z[i]
                );
            }
        }
    }

    #[test]
    fn test_solve_degenerate_linearly_dependent_constraint_exchange() {
        // n = 2, H = I_2, min 0.5 ||z - theta||^2 s.t.
        //   c0: z0 <= 0,  c1: z1 <= 0,  c2: z0 + z1 <= -1 (exact sum of c0 + c1!),
        //   c3: -z0 <= 5, c4: -z1 <= 5.
        // Starting from full-rank W_0 = [0, 1] forces `d_new == 0 <= CERT_PIVOT_DIAG_TOL`
        // when adding c2, exercising the degenerate exchange path!
        let raw = MpqpRaw {
            n: 2,
            m: 5,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0, 0.0, // c0
                0.0, 1.0, // c1
                1.0, 1.0, // c2 (linearly dependent on {c0, c1}!)
                -1.0, 0.0, // c3
                0.0, -1.0, // c4
            ],
            b: vec![0.0, 0.0, -1.0, 5.0, 5.0],
            b_th: vec![0.0; 10],
            thmin: vec![-2.0, -2.0],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = build_schur_core(&raw);
        let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver");
        let pf = PreFactoredLdlt::factor_from_schur(&qp, &[0, 1]).expect("factor [0, 1]");

        // Case A: theta = (0.8, 0.2) -> exchange drops c1, partial step drops c0, full adds c2.
        // Exact optimum: z* = (-0.2, -0.8), active = {2}, lam_2 = 1.0.
        // Case B: theta = (1.5, 0.1) -> exchange drops c1, full step adds c2.
        // Exact optimum: z* = (0.0, -1.0), active = {0, 2}, lam = (0.4, 1.1).
        for &(th, expected_z) in &[([0.8, 0.2], [-0.2, -0.8]), ([1.5, 0.1], [0.0, -1.0])] {
            let ru = eval_ru(&qp, &th);
            let mut z = [0.0f64; 2];
            let mut lam_act = [0.0f64; CERT_MAX_K];
            let mut act_out = Vec::new();
            let stats =
                solve_from_prefactored(&qp, &pf, &th, &ru, 10, &mut z, &mut lam_act, &mut act_out)
                    .expect("degenerate exchange solve");

            assert!(
                stats.exchanges >= 1,
                "expected degenerate exchange for th={th:?}, got {stats:?}"
            );
            assert!(
                stats.actual_flops <= flops_for_daqp_budget(2, 5, 2, 0, 2, stats.iters),
                "exchange flops exceeded budget"
            );

            let lam_full = build_full_lambda(&qp, &th, &act_out, &lam_act);
            let kkt = verify_kkt_orig(&raw, &th, &z, &lam_full);
            assert!(kkt.max_scaled <= 1e-11, "kkt={:e}", kkt.max_scaled);

            let ref_sol = online.solve_at(&th);
            assert_eq!(ref_sol.status, OnlineStatus::Optimal);
            for i in 0..2 {
                assert!((z[i] - expected_z[i]).abs() <= 1e-11);
                assert!((z[i] - ref_sol.z[i]).abs() <= 1e-11);
            }
        }
    }

    #[test]
    fn test_solve_with_equality_constraints_and_fail_closed_guards() {
        // n = 3, n_eq = 1 (z2 == theta1), plus 4 inequalities on (z0, z1).
        let raw = MpqpRaw {
            n: 3,
            m: 5,
            p: 2,
            k_th: 0,
            n_eq: 1,
            flags: 0,
            h: vec![
                2.0, 0.3, 0.1, //
                0.3, 1.5, -0.2, //
                0.1, -0.2, 2.2, //
            ],
            f: vec![0.0, 0.0, 0.0],
            f_th: vec![-2.0, 0.0, 0.0, -1.5, 0.0, 0.0],
            a: vec![
                1.0, 0.0, 0.0, // c0: z0 <= 0.4
                -1.0, 0.0, 0.0, // c1: -z0 <= 0.4
                0.0, 1.0, 0.0, // c2: z1 <= 0.4
                0.0, 0.0, 1.0, // eq 3: z2 == theta1
                1.0, 1.0, 0.0, // c4: z0 + z1 <= 0.5
            ],
            b: vec![0.4, 0.4, 0.4, 0.0, 0.5],
            b_th: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            thmin: vec![-1.5, -1.5],
            thmax: vec![1.5, 1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![3],
            meta_json: String::new(),
        };
        let qp = build_schur_core(&raw);
        let online = OnlineSolver::from_raw(&raw).expect("OnlineSolver");

        // Reject equality constraint inside inequality pre-factorization and duplicate indices.
        assert!(PreFactoredLdlt::factor_from_schur(&qp, &[3]).is_none());
        assert!(PreFactoredLdlt::factor_from_schur(&qp, &[0, 0]).is_none());

        let pf = PreFactoredLdlt::factor_from_schur(&qp, &[1]).expect("factor [1]");
        let th = [1.2, 0.75];
        let ru = eval_ru(&qp, &th);
        let mut z = [0.0f64; 3];
        let mut lam_act = [0.0f64; CERT_MAX_K];
        let mut act_out = Vec::new();

        // Insufficient budget returns None cleanly.
        assert!(
            solve_from_prefactored(&qp, &pf, &th, &ru, 0, &mut z, &mut lam_act, &mut act_out)
                .is_none()
        );

        let stats =
            solve_from_prefactored(&qp, &pf, &th, &ru, 8, &mut z, &mut lam_act, &mut act_out)
                .expect("equality-eliminated DAQP solve");
        let lam_full = build_full_lambda(&qp, &th, &act_out, &lam_act);
        let kkt = verify_kkt_orig(&raw, &th, &z, &lam_full);
        assert!(kkt.max_scaled <= 1e-11, "eq kkt={:e}", kkt.max_scaled);

        let ref_sol = online.solve_at(&th);
        assert_eq!(ref_sol.status, OnlineStatus::Optimal);
        for i in 0..3 {
            assert!((z[i] - ref_sol.z[i]).abs() <= 1e-11);
        }
        assert!(stats.actual_flops <= flops_for_daqp_budget(3, 5, 2, 1, 3, stats.iters));

        // Primal-infeasible problem (`z0 <= -1` and `-z0 <= -1`) must fail closed (`None`).
        let raw_inf = MpqpRaw {
            n: 1,
            m: 2,
            p: 1,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0],
            f: vec![0.0],
            f_th: vec![-1.0],
            a: vec![1.0, -1.0],
            b: vec![-1.0, -1.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp_inf = build_schur_core(&raw_inf);
        let pf_inf = PreFactoredLdlt::factor_from_schur(&qp_inf, &[]).expect("empty pf");
        let ru_inf = eval_ru(&qp_inf, &[0.0]);
        let mut z_inf = [0.0f64; 1];
        assert!(solve_from_prefactored(
            &qp_inf,
            &pf_inf,
            &[0.0],
            &ru_inf,
            8,
            &mut z_inf,
            &mut lam_act,
            &mut act_out,
        )
        .is_none());
    }

    #[test]
    fn test_solve_max_k_overflow_fails_closed_without_panic() {
        // n = CERT_MAX_K + 1 = 65 independent constraints all active at the optimum:
        // starting from k = CERT_MAX_K active constraints and adding the 65th must return
        // `None` cleanly instead of panicking on `lam_cur[CERT_MAX_K]`.
        let n = CERT_MAX_K + 1;
        let m = n;
        let p = 1usize;
        let mut h = vec![0.0f64; n * n];
        let mut a = vec![0.0f64; m * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
            a[i * n + i] = 1.0;
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h,
            f: vec![-1.0; n],
            f_th: vec![0.0; n],
            a,
            b: vec![0.0; m],
            b_th: vec![0.0; m],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let qp = build_schur_core(&raw);
        let init_act: Vec<u16> = (0..CERT_MAX_K as u16).collect();
        let pf = PreFactoredLdlt::factor_from_schur(&qp, &init_act).expect("factor CERT_MAX_K");
        let ru = eval_ru(&qp, &[0.0]);
        let mut z = vec![0.0f64; n];
        let mut lam_act = [0.0f64; CERT_MAX_K];
        let mut act_out = Vec::new();

        assert!(solve_from_prefactored(
            &qp,
            &pf,
            &[0.0],
            &ru,
            4,
            &mut z,
            &mut lam_act,
            &mut act_out,
        )
        .is_none());
    }
}
