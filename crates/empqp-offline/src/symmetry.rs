//! Exact and certified finite orthogonal and signed-permutation symmetry group detection and orbit reduction.
//!
//! # Architectural Boundary
//! Detects finite faithful orthogonal symmetry subgroups `(Q_z, Q_theta, pi_m)` (including signed
//! permutations `Z_2^k`, `C_k`, `D_k`, `A_k`, `S_k`, `B_k`, multi-agent block symmetries, and
//! non-monomial polyhedral point groups when `[-1, 1]^p` is strictly redundant over `K_norm`)
//! leaving the normalized strictly-convex mpQP invariant to `min(1.6e-14, 1e-10 / cond_h) * row_scale`.
//! Asymmetric problems are rejected in `< 100 ns` on the stack before any heap allocation.
//!
//! # Discovery Pipeline
//! 1. **Zero-allocation stack screen**: column-norm / row-norm multiset screening rejects asymmetric
//!    instances immediately.
//! 2. **Signed-permutation subgroup (`1-WL` + Schreier-pruned individualization-refinement)**:
//!    cliff-free value clustering (`1e-9 * scale`) + sparse 1-WL color refinement on the `2p + 2n + m + k_th`
//!    signed bipartite graph + Schreier stabilizer-tower generator search.
//! 3. **General orthogonal point-group subgroup (`k_th_norm >= p`)**:
//!    certifies `P_K subset (-1, 1)^p` via `2p` dual-simplex LPs, enumerates Gram- and `F^T F`/`B^T B`-invariant
//!    domain-facet frames to recover `Q_theta`, lifts to `Q_z` via closed-form `F_th` pseudoinverse or
//!    Gram-matched constraint frames, and collapses monomial elements back to fast signed-permutation form.
//! 4. **Zero-trust verification & faithfulness**: every generator and subgroup closure product is verified
//!    directly on `(H_red, f_red, F_th_red, A_ineq, b_ineq, B_th_ineq, K_norm)` with row-wise scales and
//!    strict parameter-space faithfulness (`Q_theta(g_1) != Q_theta(g_2)` for distinct `g_1, g_2 in G`).
//!
//! # Primary Types & Entry Points
//! - [`SymElement`] & [`SymmetryGroup`]: Verified symmetry elements and finite subgroup container.
//! - [`SymmetryGroup::detect`], [`SymmetryGroup::is_canonical`], & [`SymmetryGroup::for_each_orbit_member`]:
//!   Group discovery, zero-allocation canonical active-set filtering, and deduplicated orbit expansion.

use std::collections::HashMap;

use empqp_core::cpu::fmadd;
use empqp_core::linalg::neumaier_dot;
use empqp_core::lp::{DualSimplexLp, LpStatus};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::{ActiveSetKey, ProblemClass};

/// Maximum subgroup order retained (captures `B_3 = 48`, `S_4 x Z_2 = 48`, `S_3 x S_3 = 36`, `Z_2^6 = 64`).
pub const MAX_GROUP_ORDER: usize = 64;

/// Dense orthogonal action `(Q_z, Q_theta)` for non-monomial finite point-group symmetries.
/// Always canonicalized: if both `Q_z` and `Q_theta` are signed permutations, `SymElement::orth` is `None`.
#[derive(Clone, Debug)]
struct OrthAction {
    /// Row-major `n x n` orthogonal matrix `Q_z` (`z' = Q_z z`).
    q_z: Box<[f64]>,
    /// Row-major `p x p` orthogonal matrix `Q_theta` (`theta' = Q_theta theta`).
    q_th: Box<[f64]>,
}

/// Orthogonal symmetry element acting by forward push:
/// - Signed permutation (`orth == None`): `z'[perm_z[i]] = sign_z[i] * z[i]`,
///   `theta'[perm_th[t]] = sign_th[t] * theta[t]`.
/// - General orthogonal (`orth == Some(o)`): `z' = Q_z z`, `theta' = Q_theta theta`
///   (`perm_z`/`perm_th` hold identity indices of length `n`/`p`).
/// - Active set: `active_set' = { perm_m[r] : r in active_set }`.
#[derive(Clone, Debug)]
pub struct SymElement {
    pub perm_z: Vec<usize>,
    pub sign_z: Vec<i8>,
    pub perm_th: Vec<usize>,
    pub sign_th: Vec<i8>,
    pub perm_m: Vec<usize>,
    /// Measured maximum relative invariance residual across `(H, f, F_th, A, b, B_th, K_th)`.
    pub max_rel_err: f64,
    orth: Option<OrthAction>,
    /// Precomputed `1u64 << perm_m[r]` table when `m <= 64` for branchless zero-bounds-check `U64` key mapping.
    bit_img_u64: Option<Box<[u64; 64]>>,
    /// Precomputed `(lo, hi)` bit-image masks when `65 <= m <= 128` for branchless zero-shift `U128` key mapping.
    bit_img_u128: Option<Box<[(u64, u64); 128]>>,
}

#[inline]
fn build_bit_img_u64(perm_m: &[usize]) -> Option<Box<[u64; 64]>> {
    if perm_m.len() <= 64 {
        let mut tbl = Box::new([0u64; 64]);
        for (r, &dst) in perm_m.iter().enumerate() {
            tbl[r] = 1u64 << dst;
        }
        Some(tbl)
    } else {
        None
    }
}

#[inline]
fn build_bit_img_u128(perm_m: &[usize]) -> Option<Box<[(u64, u64); 128]>> {
    if perm_m.len() > 64 && perm_m.len() <= 128 {
        let mut tbl = Box::new([(0u64, 0u64); 128]);
        for (r, &dst) in perm_m.iter().enumerate() {
            tbl[r] = if dst < 64 {
                (1u64 << dst, 0u64)
            } else {
                (0u64, 1u64 << (dst - 64))
            };
        }
        Some(tbl)
    } else {
        None
    }
}

#[inline]
fn slice_approx_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| (x - y).abs() <= 1e-8)
}

impl SymElement {
    /// Cliff-free approximate equality on `(perm_m, Q_z, Q_theta)`.
    fn approx_eq(&self, other: &Self) -> bool {
        if self.perm_m != other.perm_m {
            return false;
        }
        match (&self.orth, &other.orth) {
            (None, None) => {
                self.perm_z == other.perm_z
                    && self.sign_z == other.sign_z
                    && self.perm_th == other.perm_th
                    && self.sign_th == other.sign_th
            }
            (Some(a), Some(b)) => {
                slice_approx_eq(&a.q_z, &b.q_z) && slice_approx_eq(&a.q_th, &b.q_th)
            }
            _ => {
                let ((za, ta), (zb, tb)) = (self.to_dense_matrices(), other.to_dense_matrices());
                slice_approx_eq(&za, &zb) && slice_approx_eq(&ta, &tb)
            }
        }
    }

    /// True iff `self` and `other` induce the same parameter-space action `Q_theta` (up to `1e-8`).
    fn same_q_theta(&self, other: &Self) -> bool {
        match (&self.orth, &other.orth) {
            (None, None) => self.perm_th == other.perm_th && self.sign_th == other.sign_th,
            (Some(a), Some(b)) => slice_approx_eq(&a.q_th, &b.q_th),
            _ => slice_approx_eq(&self.to_dense_matrices().1, &other.to_dense_matrices().1),
        }
    }

    pub fn identity(n_red: usize, p_eff: usize, m_ineq: usize) -> Self {
        let perm_m: Vec<usize> = (0..m_ineq).collect();
        let bit_img_u64 = build_bit_img_u64(&perm_m);
        let bit_img_u128 = build_bit_img_u128(&perm_m);
        Self {
            perm_z: (0..n_red).collect(),
            sign_z: vec![1; n_red],
            perm_th: (0..p_eff).collect(),
            sign_th: vec![1; p_eff],
            perm_m,
            max_rel_err: 0.0,
            orth: None,
            bit_img_u64,
            bit_img_u128,
        }
    }

    fn from_signed_perm(
        perm_z: Vec<usize>,
        sign_z: Vec<i8>,
        perm_th: Vec<usize>,
        sign_th: Vec<i8>,
        perm_m: Vec<usize>,
        max_rel_err: f64,
    ) -> Self {
        let bit_img_u64 = build_bit_img_u64(&perm_m);
        let bit_img_u128 = build_bit_img_u128(&perm_m);
        Self {
            perm_z,
            sign_z,
            perm_th,
            sign_th,
            perm_m,
            max_rel_err,
            orth: None,
            bit_img_u64,
            bit_img_u128,
        }
    }

    /// Construct from dense orthogonal matrices, automatically collapsing signed permutations to `orth: None`.
    fn from_orth(
        q_z: Vec<f64>,
        q_th: Vec<f64>,
        n: usize,
        p: usize,
        perm_m: Vec<usize>,
        max_rel_err: f64,
    ) -> Self {
        if let (Some((perm_z, sign_z)), Some((perm_th, sign_th))) = (
            try_extract_signed_perm(&q_z, n),
            try_extract_signed_perm(&q_th, p),
        ) {
            return Self::from_signed_perm(perm_z, sign_z, perm_th, sign_th, perm_m, max_rel_err);
        }
        let bit_img_u64 = build_bit_img_u64(&perm_m);
        let bit_img_u128 = build_bit_img_u128(&perm_m);
        Self {
            perm_z: (0..n).collect(),
            sign_z: vec![1; n],
            perm_th: (0..p).collect(),
            sign_th: vec![1; p],
            perm_m,
            max_rel_err,
            orth: Some(OrthAction {
                q_z: q_z.into_boxed_slice(),
                q_th: q_th.into_boxed_slice(),
            }),
            bit_img_u64,
            bit_img_u128,
        }
    }

    #[inline]
    pub(crate) fn is_signed_perm(&self) -> bool {
        self.orth.is_none()
    }

    fn to_dense_matrices(&self) -> (Vec<f64>, Vec<f64>) {
        if let Some(ref o) = self.orth {
            return (o.q_z.to_vec(), o.q_th.to_vec());
        }
        let (n, p) = (self.perm_z.len(), self.perm_th.len());
        let mut qz = vec![0.0f64; n * n];
        for i in 0..n {
            qz[self.perm_z[i] * n + i] = self.sign_z[i] as f64;
        }
        let mut qt = vec![0.0f64; p * p];
        for t in 0..p {
            qt[self.perm_th[t] * p + t] = self.sign_th[t] as f64;
        }
        (qz, qt)
    }

    /// Composition `self o other` (`x -> self(other(x))`).
    pub fn compose(&self, other: &Self) -> Self {
        let (n, p, m) = (self.perm_z.len(), self.perm_th.len(), self.perm_m.len());
        let mut perm_m = vec![0usize; m];
        for r in 0..m {
            perm_m[r] = self.perm_m[other.perm_m[r]];
        }
        if self.orth.is_none() && other.orth.is_none() {
            let (mut perm_z, mut sign_z) = (vec![0usize; n], vec![1i8; n]);
            for i in 0..n {
                let mid = other.perm_z[i];
                perm_z[i] = self.perm_z[mid];
                sign_z[i] = other.sign_z[i] * self.sign_z[mid];
            }
            let (mut perm_th, mut sign_th) = (vec![0usize; p], vec![1i8; p]);
            for t in 0..p {
                let mid = other.perm_th[t];
                perm_th[t] = self.perm_th[mid];
                sign_th[t] = other.sign_th[t] * self.sign_th[mid];
            }
            return Self::from_signed_perm(
                perm_z,
                sign_z,
                perm_th,
                sign_th,
                perm_m,
                self.max_rel_err + other.max_rel_err,
            );
        }
        let (qz_a, qt_a) = self.to_dense_matrices();
        let (qz_b, qt_b) = other.to_dense_matrices();
        let mut qz = mat_mul(&qz_a, &qz_b, n, n, n);
        let mut qt = mat_mul(&qt_a, &qt_b, p, p, p);
        polar_polish_orth(&mut qz, n);
        polar_polish_orth(&mut qt, p);
        Self::from_orth(qz, qt, n, p, perm_m, self.max_rel_err + other.max_rel_err)
    }

    #[inline(always)]
    fn apply_u64_raw(&self, mut w: u64) -> u64 {
        let tbl = self
            .bit_img_u64
            .as_deref()
            .expect("bit_img_u64 present for m <= 64");
        let mut out = 0u64;
        while w != 0 {
            let tz = (w.trailing_zeros() as usize) & 63;
            w &= w - 1;
            out |= tbl[tz];
        }
        out
    }

    #[inline(always)]
    fn apply_u128_raw(&self, ws: &[u64; 2]) -> [u64; 2] {
        let tbl = self
            .bit_img_u128
            .as_deref()
            .expect("bit_img_u128 present for 65 <= m <= 128");
        let (mut o0, mut o1) = (0u64, 0u64);
        let mut w0 = ws[0];
        while w0 != 0 {
            let (lo, hi) = tbl[(w0.trailing_zeros() as usize) & 63];
            w0 &= w0 - 1;
            o0 |= lo;
            o1 |= hi;
        }
        let mut w1 = ws[1];
        while w1 != 0 {
            let (lo, hi) = tbl[64 | ((w1.trailing_zeros() as usize) & 63)];
            w1 &= w1 - 1;
            o0 |= lo;
            o1 |= hi;
        }
        [o0, o1]
    }

    #[inline(always)]
    fn apply_u256_raw(&self, ws: &[u64; 4]) -> [u64; 4] {
        let pm = &self.perm_m;
        let mut out = [0u64; 4];
        for (wi, &word) in ws.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let dst = pm[base + w.trailing_zeros() as usize];
                w &= w - 1;
                out[dst >> 6] |= 1u64 << (dst & 63);
            }
        }
        out
    }

    #[inline]
    fn apply_dyn_into(&self, ws: &[u64], out: &mut [u64]) {
        out.fill(0);
        let pm = &self.perm_m;
        for (wi, &word) in ws.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let dst = pm[base + w.trailing_zeros() as usize];
                w &= w - 1;
                out[dst >> 6] |= 1u64 << (dst & 63);
            }
        }
    }

    #[inline]
    pub fn apply_key(&self, key: &ActiveSetKey) -> ActiveSetKey {
        match key {
            ActiveSetKey::U64(w) => ActiveSetKey::U64(self.apply_u64_raw(*w)),
            ActiveSetKey::U128(ws) => ActiveSetKey::U128(self.apply_u128_raw(ws)),
            ActiveSetKey::U256(ws) => ActiveSetKey::U256(self.apply_u256_raw(ws)),
            ActiveSetKey::Dyn(ws) => {
                let mut out = vec![0u64; ws.len()].into_boxed_slice();
                self.apply_dyn_into(ws, &mut out);
                ActiveSetKey::Dyn(out)
            }
        }
    }

    #[inline]
    pub fn apply_theta(&self, theta: &[f64], out: &mut [f64]) {
        if let Some(ref o) = self.orth {
            let p = self.perm_th.len();
            for i in 0..p {
                let row = &o.q_th[i * p..(i + 1) * p];
                let mut acc = 0.0f64;
                for t in 0..p {
                    acc = fmadd(row[t], theta[t], acc);
                }
                out[i] = acc;
            }
            return;
        }
        for (t, &v) in theta.iter().enumerate() {
            out[self.perm_th[t]] = (self.sign_th[t] as f64) * v;
        }
    }

    /// Transform reduced affine law `z_red(theta) = F_z * theta + g_z` to
    /// `z_red'(theta') = (Q_z F_z Q_th^T) theta' + (Q_z g_z)`.
    pub fn apply_red_law(
        &self,
        f_z_red: &[f64],
        g_z_red: &[f64],
        out_f: &mut [f64],
        out_g: &mut [f64],
    ) {
        let (n, p) = (self.perm_z.len(), self.perm_th.len());
        if let Some(ref o) = self.orth {
            for i in 0..n {
                let qrow = &o.q_z[i * n..(i + 1) * n];
                let mut acc_g = 0.0f64;
                for k in 0..n {
                    acc_g = fmadd(qrow[k], g_z_red[k], acc_g);
                }
                out_g[i] = acc_g;
            }
            // tmp[i, t] = sum_k Q_z[i, k] * F_z[k, t], then out_f[i, j] = sum_t tmp[i, t] * Q_th[j, t].
            let mut tmp_row = [0.0f64; 32];
            let mut tmp_vec = Vec::new();
            let tmp: &mut [f64] = if p <= 32 {
                &mut tmp_row[..p]
            } else {
                tmp_vec.resize(p, 0.0);
                &mut tmp_vec
            };
            for i in 0..n {
                let qrow = &o.q_z[i * n..(i + 1) * n];
                tmp.fill(0.0);
                for k in 0..n {
                    let qik = qrow[k];
                    if qik == 0.0 {
                        continue;
                    }
                    let frow = &f_z_red[k * p..(k + 1) * p];
                    for t in 0..p {
                        tmp[t] = fmadd(qik, frow[t], tmp[t]);
                    }
                }
                let dst = &mut out_f[i * p..(i + 1) * p];
                for j in 0..p {
                    let qt_row = &o.q_th[j * p..(j + 1) * p];
                    let mut acc = 0.0f64;
                    for t in 0..p {
                        acc = fmadd(tmp[t], qt_row[t], acc);
                    }
                    dst[j] = acc;
                }
            }
            return;
        }
        for i in 0..n {
            let (ni, si) = (self.perm_z[i], self.sign_z[i] as f64);
            out_g[ni] = si * g_z_red[i];
            let (src_row, dst_row) = (
                &f_z_red[i * p..(i + 1) * p],
                &mut out_f[ni * p..(ni + 1) * p],
            );
            for t in 0..p {
                dst_row[self.perm_th[t]] = si * (self.sign_th[t] as f64) * src_row[t];
            }
        }
    }
}

/// Verified finite subgroup `G` (`1 < |G| <= MAX_GROUP_ORDER`) of `NormalizedProblem`.
#[derive(Clone, Debug)]
pub struct SymmetryGroup {
    pub elements: Vec<SymElement>,
}

impl SymmetryGroup {
    #[inline]
    pub fn order(&self) -> usize {
        self.elements.len()
    }

    #[inline]
    fn with_dyn_buf<R>(nw: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
        let mut stack_buf = [0u64; 16];
        let mut heap_buf = Vec::new();
        let buf: &mut [u64] = if nw <= 16 {
            &mut stack_buf[..nw]
        } else {
            heap_buf.resize(nw, 0);
            &mut heap_buf
        };
        f(buf)
    }

    #[inline(always)]
    fn min_fixed_img<T: Copy + Ord>(
        &self,
        init: T,
        apply: impl Fn(&SymElement) -> T,
    ) -> (T, usize) {
        let (mut best, mut best_idx) = (init, 0usize);
        for (idx, g) in self.elements.iter().enumerate().skip(1) {
            let img = apply(g);
            if img < best {
                best = img;
                best_idx = idx;
            }
        }
        (best, best_idx)
    }

    #[inline(always)]
    fn for_each_orbit_fixed<'a, T: Copy + Eq + Default>(
        &'a self,
        apply: impl Fn(&'a SymElement) -> T,
        wrap: impl Fn(T) -> ActiveSetKey,
        mut f: impl FnMut(&'a SymElement, ActiveSetKey),
    ) {
        let mut seen = [T::default(); MAX_GROUP_ORDER];
        let mut n_seen = 0usize;
        for g in &self.elements {
            let img = apply(g);
            if !seen[..n_seen].contains(&img) {
                if n_seen < MAX_GROUP_ORDER {
                    seen[n_seen] = img;
                    n_seen += 1;
                }
                f(g, wrap(img));
            }
        }
    }

    /// Exact orbit cardinality `|G * key| = |G| / |Stab_G(key)|` via zero-allocation stabilizer count.
    #[inline]
    pub fn orbit_size(&self, key: &ActiveSetKey) -> usize {
        let rest = &self.elements[1..];
        let stab = 1 + match key {
            ActiveSetKey::U64(w) => rest.iter().filter(|g| g.apply_u64_raw(*w) == *w).count(),
            ActiveSetKey::U128(ws) => rest.iter().filter(|g| g.apply_u128_raw(ws) == *ws).count(),
            ActiveSetKey::U256(ws) => rest.iter().filter(|g| g.apply_u256_raw(ws) == *ws).count(),
            ActiveSetKey::Dyn(ws) => Self::with_dyn_buf(ws.len(), |buf| {
                rest.iter()
                    .filter(|g| {
                        g.apply_dyn_into(ws, buf);
                        &*buf == ws.as_ref()
                    })
                    .count()
            }),
        };
        debug_assert!(self.elements.len().is_multiple_of(stab));
        self.elements.len() / stab.max(1)
    }

    /// Extract a verified order-2 signed-permutation axis-flip subgroup `{id, g}` (`g^2 = id`,
    /// `g.perm_th[d0] == d0 && g.sign_th[d0] == -1`), preferring central inversion `-I` if present.
    pub(crate) fn extract_z2_axis_flip_subgroup(&self) -> Option<(SymmetryGroup, usize)> {
        let is_involution = |g: &SymElement| -> bool {
            g.is_signed_perm()
                && (0..g.perm_z.len()).all(|i| {
                    let j = g.perm_z[i];
                    g.perm_z[j] == i && g.sign_z[i] * g.sign_z[j] == 1
                })
                && (0..g.perm_th.len()).all(|t| {
                    let u = g.perm_th[t];
                    g.perm_th[u] == t && g.sign_th[t] * g.sign_th[u] == 1
                })
                && (0..g.perm_m.len()).all(|r| g.perm_m[g.perm_m[r]] == r)
        };
        let mut fallback: Option<(usize, usize)> = None;
        for (idx, g) in self.elements.iter().enumerate().skip(1) {
            if !is_involution(g) {
                continue;
            }
            let Some(d0) = (0..g.perm_th.len()).find(|&d| g.perm_th[d] == d && g.sign_th[d] == -1)
            else {
                continue;
            };
            let is_neg_i = (0..g.perm_th.len()).all(|d| g.perm_th[d] == d && g.sign_th[d] == -1);
            if is_neg_i {
                return Some((
                    SymmetryGroup {
                        elements: vec![self.elements[0].clone(), g.clone()],
                    },
                    d0,
                ));
            }
            if fallback.is_none() {
                fallback = Some((idx, d0));
            }
        }
        fallback.map(|(idx, d0)| {
            (
                SymmetryGroup {
                    elements: vec![self.elements[0].clone(), self.elements[idx].clone()],
                },
                d0,
            )
        })
    }

    #[inline]
    pub fn max_rel_err(&self) -> f64 {
        self.elements
            .iter()
            .fold(0.0f64, |acc, g| acc.max(g.max_rel_err))
    }

    /// Fast zero-allocation discrete check: returns `true` iff `key <= g(key)` for all `g in G`.
    #[inline]
    pub fn is_canonical(&self, key: &ActiveSetKey) -> bool {
        let rest = &self.elements[1..];
        match key {
            ActiveSetKey::U64(w) => rest.iter().all(|g| g.apply_u64_raw(*w) >= *w),
            ActiveSetKey::U128(ws) => rest.iter().all(|g| g.apply_u128_raw(ws) >= *ws),
            ActiveSetKey::U256(ws) => rest.iter().all(|g| g.apply_u256_raw(ws) >= *ws),
            ActiveSetKey::Dyn(ws) => Self::with_dyn_buf(ws.len(), |buf| {
                rest.iter().all(|g| {
                    g.apply_dyn_into(ws, buf);
                    &*buf >= ws.as_ref()
                })
            }),
        }
    }

    /// Return `(canonical_key, is_identity)` where `canonical_key = min_{g in G} g(key)`.
    #[inline]
    pub fn canonicalize(&self, key: &ActiveSetKey) -> (ActiveSetKey, bool) {
        let (best, idx) = self.canonicalize_with_elem(key);
        (best, idx == 0)
    }

    /// Return `(canonical_key, elem_idx)` where `self.elements[elem_idx].apply_key(key) == canonical_key`.
    #[inline]
    pub fn canonicalize_with_elem(&self, key: &ActiveSetKey) -> (ActiveSetKey, usize) {
        match key {
            ActiveSetKey::U64(w) => {
                let (b, i) = self.min_fixed_img(*w, |g| g.apply_u64_raw(*w));
                (ActiveSetKey::U64(b), i)
            }
            ActiveSetKey::U128(ws) => {
                let (b, i) = self.min_fixed_img(*ws, |g| g.apply_u128_raw(ws));
                (ActiveSetKey::U128(b), i)
            }
            ActiveSetKey::U256(ws) => {
                let (b, i) = self.min_fixed_img(*ws, |g| g.apply_u256_raw(ws));
                (ActiveSetKey::U256(b), i)
            }
            ActiveSetKey::Dyn(ws) => {
                let mut best = ws.to_vec();
                let mut best_idx = 0usize;
                Self::with_dyn_buf(ws.len(), |tmp| {
                    for (idx, g) in self.elements.iter().enumerate().skip(1) {
                        g.apply_dyn_into(ws, tmp);
                        if &*tmp < best.as_slice() {
                            best.copy_from_slice(tmp);
                            best_idx = idx;
                        }
                    }
                });
                (ActiveSetKey::Dyn(best.into_boxed_slice()), best_idx)
            }
        }
    }

    /// Invoke `f(g, img_key)` once per distinct orbit image `img_key = g.apply_key(key)`,
    /// deduplicated strictly by discrete `ActiveSetKey` equality (zero heap allocation for `m <= 256`).
    pub fn for_each_orbit_member<'a, F: FnMut(&'a SymElement, ActiveSetKey)>(
        &'a self,
        key: &ActiveSetKey,
        mut f: F,
    ) {
        match key {
            ActiveSetKey::U64(w) => {
                self.for_each_orbit_fixed(|g| g.apply_u64_raw(*w), ActiveSetKey::U64, f)
            }
            ActiveSetKey::U128(ws) => {
                self.for_each_orbit_fixed(|g| g.apply_u128_raw(ws), ActiveSetKey::U128, f)
            }
            ActiveSetKey::U256(ws) => {
                self.for_each_orbit_fixed(|g| g.apply_u256_raw(ws), ActiveSetKey::U256, f)
            }
            ActiveSetKey::Dyn(_) => {
                let mut seen: Vec<ActiveSetKey> = Vec::with_capacity(self.elements.len());
                for g in &self.elements {
                    let img = g.apply_key(key);
                    if !seen.contains(&img) {
                        seen.push(img.clone());
                        f(g, img);
                    }
                }
            }
        }
    }

    /// Detect exact finite orthogonal / signed-permutation symmetry subgroup of `prob`.
    /// Asymmetric problems are rejected in `< 100 ns` on the stack before any heap allocation.
    pub fn detect(prob: &NormalizedProblem<'_>) -> Option<Self> {
        if prob.class != ProblemClass::StrictConvexQp
            || prob.cond_h > 1e8
            || prob.p_eff < 2
            || prob.n_red < 1
            || prob.m_ineq < 2
            || prob.n_red > 128
            || prob.p_eff > 32
            || prob.m_ineq > 512
        {
            return None;
        }

        let (n, p, m, kth) = (prob.n_red, prob.p_eff, prob.m_ineq, prob.k_th_norm);

        // Step 0: Zero-allocation `< 100 ns` stack norm-multiset fast screen.
        let (mut f_col_n2, mut f_col_l1) = ([0.0f64; 32], [0.0f64; 32]);
        let (mut b_col_n2, mut b_col_l1, mut k_col_n2) = ([0.0f64; 32], [0.0f64; 32], [0.0f64; 32]);
        for i in 0..n {
            let row = &prob.f_th_red[i * p..(i + 1) * p];
            for t in 0..p {
                let v = row[t];
                f_col_n2[t] = fmadd(v, v, f_col_n2[t]);
                f_col_l1[t] += v.abs();
            }
        }
        for r in 0..m {
            let row = &prob.b_th_ineq[r * p..(r + 1) * p];
            for t in 0..p {
                let v = row[t];
                b_col_n2[t] = fmadd(v, v, b_col_n2[t]);
                b_col_l1[t] += v.abs();
            }
        }
        for c in 0..kth {
            let row = &prob.a_th_norm[c * p..(c + 1) * p];
            for t in 0..p {
                let v = row[t];
                k_col_n2[t] = fmadd(v, v, k_col_n2[t]);
            }
        }
        let (mut f_nrm, mut b_nrm, mut k_nrm) = ([0.0f64; 32], [0.0f64; 32], [0.0f64; 32]);
        let (mut max_fn, mut max_bn, mut max_kn) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..p {
            f_nrm[t] = f_col_n2[t].sqrt();
            b_nrm[t] = b_col_n2[t].sqrt();
            k_nrm[t] = k_col_n2[t].sqrt();
            max_fn = max_fn.max(f_nrm[t]);
            max_bn = max_bn.max(b_nrm[t]);
            max_kn = max_kn.max(k_nrm[t]);
        }

        let param_compat = |a: usize, b: usize| -> bool {
            (f_nrm[a] - f_nrm[b]).abs() <= 1e-10 * max_fn
                && (f_col_l1[a] - f_col_l1[b]).abs() <= 1e-10 * max_fn * (n as f64)
                && (b_nrm[a] - b_nrm[b]).abs() <= 1e-10 * max_bn
                && (b_col_l1[a] - b_col_l1[b]).abs() <= 1e-10 * max_bn * (m as f64)
                && (k_nrm[a] - k_nrm[b]).abs() <= 1e-10 * max_kn
        };

        let mut p_ord = [0usize; 32];
        for t in 0..p {
            p_ord[t] = t;
        }
        for a in 1..p {
            let (cur, mut b) = (p_ord[a], a);
            while b > 0 && f_nrm[p_ord[b - 1]].total_cmp(&f_nrm[cur]).is_gt() {
                p_ord[b] = p_ord[b - 1];
                b -= 1;
            }
            p_ord[b] = cur;
        }

        let mut can_perm_th = false;
        'pair_scan: for a in 0..p {
            let ta = p_ord[a];
            for b in (a + 1)..p {
                let tb = p_ord[b];
                if f_nrm[tb] - f_nrm[ta] > 1e-10 * max_fn {
                    break;
                }
                if param_compat(ta, tb) {
                    can_perm_th = true;
                    break 'pair_scan;
                }
            }
        }

        let h_max = prob.h_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let f_inf = prob.f_red.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let min_f_abs = prob
            .f_red
            .iter()
            .fold(f64::INFINITY, |acc, &v| acc.min(v.abs()));
        let mut can_sign_flip = min_f_abs <= 4e-15 * h_max && (f_inf <= 4e-15 * h_max || p <= 8);

        let mut b_sorted = [0.0f64; 512];
        let mut b_max = 0.0f64;
        for r in 0..m {
            let v = prob.b_ineq[r];
            b_sorted[r] = v;
            b_max = b_max.max(v.abs());
        }
        b_sorted[..m].sort_unstable_by(|x, y| x.total_cmp(y));
        let has_dup_b = b_sorted[..m]
            .windows(2)
            .any(|w| (w[1] - w[0]).abs() <= 1e-10 * b_max);

        if can_sign_flip && !can_perm_th {
            let has_zero_bth_col =
                (0..p).any(|t| b_nrm[t] <= 1e-14 * max_bn && k_nrm[t] <= 1e-14 * max_kn);
            if !has_dup_b && !has_zero_bth_col {
                can_sign_flip = false;
            }
        }

        // Stack fast screen for non-monomial orthogonal point groups (`k_th_norm >= p`).
        let mut can_orth = kth >= p && p <= 12 && n <= 32 && m <= 256 && kth <= 128 && has_dup_b;
        if can_orth {
            let mut kb_sorted = [0.0f64; 128];
            let mut kb_max = 0.0f64;
            for c in 0..kth {
                let v = prob.b_th_norm[c];
                kb_sorted[c] = v;
                kb_max = kb_max.max(v.abs());
            }
            kb_sorted[..kth].sort_unstable_by(|x, y| x.total_cmp(y));
            can_orth = kb_sorted[..kth]
                .windows(2)
                .any(|w| (w[1] - w[0]).abs() <= 1e-10 * kb_max);
        }

        if !can_perm_th && !can_sign_flip && !can_orth {
            return None;
        }
        if std::env::var_os("EMPQP_NO_SYMMETRY").is_some() {
            return None;
        }

        let scales = ProblemScales::from_prob(prob);
        let row_index = build_row_hash_index(prob, &scales);
        let mut sub = SubgroupBuilder::new(n, p, m);

        // Stage 1: Central sign-flip involution Z_2 (`z -> -z, theta -> -theta`) in O(m*(n+p)).
        if f_inf <= 4e-15 * h_max {
            let (perm_z, sign_z) = ((0..n).collect::<Vec<_>>(), vec![-1i8; n]);
            let (perm_th, sign_th) = ((0..p).collect::<Vec<_>>(), vec![-1i8; p]);
            if let Some(perm_m) = match_ineq_rows(
                prob, &perm_z, &sign_z, &perm_th, &sign_th, &scales, &row_index,
            ) {
                sub.try_add_gen(
                    prob,
                    SymElement::from_signed_perm(perm_z, sign_z, perm_th, sign_th, perm_m, 0.0),
                );
            }
        }

        // Stage 2: General signed-permutation subgroup via 1-WL color refinement + Schreier stabilizer tower.
        if (can_perm_th || can_sign_flip) && sub.elems.len() < MAX_GROUP_ORDER {
            let graph = WlGraph::build(prob, &scales);
            let mut wl_sc1 = WlScratch::default();
            let mut wl_sc2 = WlScratch::default();
            let mut base_cols = WlColors::initial(&graph, &mut wl_sc1);
            base_cols.refine(&graph, &mut wl_sc1, 12);

            let has_nontrivial_th = (0..p).any(|t| {
                let c = base_cols.th_col[2 * t];
                (0..(2 * p)).any(|u| u != 2 * t && base_cols.th_col[u] == c)
            });

            if has_nontrivial_th {
                let sctx = SignedSearchCtx {
                    prob,
                    graph: &graph,
                    sc: &scales,
                    row_index: &row_index,
                };
                let mut total_nodes = 0usize;
                for base_t in 0..p {
                    if sub.elems.len() >= MAX_GROUP_ORDER || total_nodes >= 2048 {
                        break;
                    }
                    let src_lit = 2 * base_t;
                    let src_col = base_cols.th_col[src_lit];
                    for tgt_lit in 0..(2 * p) {
                        if sub.elems.len() >= MAX_GROUP_ORDER || total_nodes >= 2048 {
                            break;
                        }
                        if tgt_lit == src_lit
                            || base_cols.th_col[tgt_lit] != src_col
                            || (tgt_lit >> 1) < base_t
                            || in_stabilizer_orbit(&sub.elems, base_t, src_lit, tgt_lit)
                        {
                            continue;
                        }
                        if let Some(g) = sctx.search_generator(
                            &base_cols,
                            base_t,
                            tgt_lit,
                            &mut wl_sc1,
                            &mut wl_sc2,
                            &mut total_nodes,
                        ) {
                            sub.try_add_gen(prob, g);
                        }
                    }
                }
            }
        }

        // Stage 3: General finite orthogonal point-group discovery (`k_th_norm >= p`, `P_K subset (-1, 1)^p`).
        if can_orth && sub.elems.len() < MAX_GROUP_ORDER {
            discover_orthogonal_point_group(prob, &scales, &mut sub);
        }

        if sub.elems.len() <= 1 {
            return None;
        }
        // Order non-identity elements with highest active-set displacement first for faster `is_canonical` early-exit.
        sub.elems[1..].sort_by_key(|g| {
            let moved = g
                .perm_m
                .iter()
                .enumerate()
                .filter(|&(r, &dst)| r != dst)
                .count();
            std::cmp::Reverse(moved)
        });
        Some(Self {
            elements: sub.elems,
        })
    }
}

// =================================================================================================
// Problem Scales & Row Hash Index
// =================================================================================================

struct ProblemScales {
    h_scale: f64,
    f_scale: f64,
    f_th_scale: f64,
    a_scale: f64,
    b_scale: f64,
    b_th_scale: f64,
    k_a_scale: f64,
    k_b_scale: f64,
    row_a_nrm2: Vec<f64>,
    row_bt_nrm2: Vec<f64>,
    at_b: Vec<f64>,
    at_bth: Vec<f64>,
    at_b_noise_scale: f64,
    at_bth_noise_scale: f64,
}

impl ProblemScales {
    fn from_prob(prob: &NormalizedProblem<'_>) -> Self {
        let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
        let max_abs = |s: &[f64]| s.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let (mut row_a_nrm2, mut row_bt_nrm2) = (vec![0.0f64; m], vec![0.0f64; m]);
        let (mut at_b, mut at_bth) = (vec![0.0f64; n], vec![0.0f64; n * p]);

        for r in 0..m {
            let (a_row, bt_row, br) = (
                &prob.a_ineq[r * n..(r + 1) * n],
                &prob.b_th_ineq[r * p..(r + 1) * p],
                prob.b_ineq[r],
            );
            row_a_nrm2[r] = a_row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s));
            row_bt_nrm2[r] = bt_row.iter().fold(0.0f64, |s, &v| fmadd(v, v, s));
            for i in 0..n {
                let a_ri = a_row[i];
                if a_ri == 0.0 {
                    continue;
                }
                at_b[i] = fmadd(a_ri, br, at_b[i]);
                let dst = &mut at_bth[i * p..(i + 1) * p];
                for t in 0..p {
                    dst[t] = fmadd(a_ri, bt_row[t], dst[t]);
                }
            }
        }
        let a_scale = max_abs(&prob.a_ineq);
        let b_scale = max_abs(&prob.b_ineq);
        let b_th_scale = max_abs(&prob.b_th_ineq);
        let mf = (m as f64).max(1.0);
        // Scale floor accounts for exact cancellation `A^T b = 0 + O(eps * m * ||A|| * ||b||)`.
        let at_b_noise_scale = max_abs(&at_b).max(a_scale * b_scale * mf);
        let at_bth_noise_scale = max_abs(&at_bth).max(a_scale * b_th_scale * mf);
        Self {
            h_scale: max_abs(&prob.h_red),
            f_scale: max_abs(&prob.f_red),
            f_th_scale: max_abs(&prob.f_th_red),
            a_scale,
            b_scale,
            b_th_scale,
            k_a_scale: max_abs(&prob.a_th_norm),
            k_b_scale: max_abs(&prob.b_th_norm),
            row_a_nrm2,
            row_bt_nrm2,
            at_b,
            at_bth,
            at_b_noise_scale,
            at_bth_noise_scale,
        }
    }
}

#[inline]
fn quant(v: f64, scale: f64) -> i64 {
    if scale <= 0.0 {
        return 0;
    }
    let q = (v / scale) * 1e6;
    if q.abs() < 0.5 {
        0
    } else {
        q.round() as i64
    }
}

#[inline]
fn mix64(h: u64, x: u64) -> u64 {
    crate::visited::mix64(h.rotate_left(27) ^ x.wrapping_mul(0x9e3779b97f4a7c15))
}

fn build_row_hash_index(
    prob: &NormalizedProblem<'_>,
    sc: &ProblemScales,
) -> HashMap<u64, Vec<usize>> {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let mut map: HashMap<u64, Vec<usize>> = HashMap::with_capacity(m * 2);
    for r in 0..m {
        let mut h = 0x1234_5678_9abc_def0u64;
        for j in 0..n {
            h = mix64(h, quant(prob.a_ineq[r * n + j], sc.a_scale) as u64);
        }
        h = mix64(h, quant(prob.b_ineq[r], sc.b_scale) as u64);
        for t in 0..p {
            h = mix64(h, quant(prob.b_th_ineq[r * p + t], sc.b_th_scale) as u64);
        }
        map.entry(h).or_default().push(r);
    }
    map
}

// =================================================================================================
// Cliff-Free 1-WL Color Refinement & Schreier-Pruned Signed-Permutation Search
// =================================================================================================

/// Cliff-free magnitude cluster encoder: values within `1e-9 * scale` map to the exact same `u32` ID.
struct MagCluster {
    reps: Vec<f64>,
    tol: f64,
}

impl MagCluster {
    fn from_slice(vals: &[f64], scale: f64) -> Self {
        let tol = 1e-9 * scale;
        if tol <= 0.0 || !tol.is_finite() {
            return Self {
                reps: Vec::new(),
                tol: 0.0,
            };
        }
        let mut mags: Vec<f64> = vals
            .iter()
            .map(|v| v.abs())
            .filter(|&v| v > tol && v.is_finite())
            .collect();
        if mags.is_empty() {
            return Self {
                reps: Vec::new(),
                tol,
            };
        }
        mags.sort_unstable_by(|a, b| a.total_cmp(b));
        let mut reps = Vec::with_capacity(mags.len().min(64));
        let mut anchor = mags[0];
        reps.push(anchor);
        for &v in &mags[1..] {
            if v - anchor > 4.0 * tol {
                anchor = v;
                reps.push(anchor);
            }
        }
        Self { reps, tol }
    }

    #[inline]
    fn encode_signed(&self, v: f64) -> i32 {
        let av = v.abs();
        if self.reps.is_empty() || av <= self.tol {
            return 0;
        }
        let idx = self.reps.partition_point(|&r| r < av);
        let best = if idx == 0 {
            0
        } else if idx >= self.reps.len() {
            self.reps.len() - 1
        } else if (av - self.reps[idx - 1]).abs() <= (self.reps[idx] - av).abs() {
            idx - 1
        } else {
            idx
        };
        let id = (best as i32) + 1;
        if v >= 0.0 {
            id
        } else {
            -id
        }
    }
}

struct WlGraph {
    n: usize,
    p: usize,
    m: usize,
    kth: usize,
    h_diag_code: Vec<i32>,
    f_code: Vec<i32>,
    b_code: Vec<i32>,
    kb_code: Vec<i32>,
    h_edges: Vec<Vec<(usize, i32)>>,
    ft_z: Vec<Vec<(usize, i32)>>,
    ft_th: Vec<Vec<(usize, i32)>>,
    a_row: Vec<Vec<(usize, i32)>>,
    a_z: Vec<Vec<(usize, i32)>>,
    bt_row: Vec<Vec<(usize, i32)>>,
    bt_th: Vec<Vec<(usize, i32)>>,
    k_row: Vec<Vec<(usize, i32)>>,
    k_th: Vec<Vec<(usize, i32)>>,
}

impl WlGraph {
    fn build(prob: &NormalizedProblem<'_>, sc: &ProblemScales) -> Self {
        let (n, p, m, kth) = (prob.n_red, prob.p_eff, prob.m_ineq, prob.k_th_norm);
        let h_cl = MagCluster::from_slice(&prob.h_red, sc.h_scale);
        let f_sc = if prob.rank_eq == 0 && prob.is_zero_theta_center {
            sc.f_scale
        } else {
            sc.f_scale.max(sc.h_scale)
        };
        let f_cl = MagCluster::from_slice(&prob.f_red, f_sc);
        let ft_cl = MagCluster::from_slice(&prob.f_th_red, sc.f_th_scale);
        let a_cl = MagCluster::from_slice(&prob.a_ineq, sc.a_scale);
        let b_cl = MagCluster::from_slice(&prob.b_ineq, sc.b_scale);
        let bt_cl = MagCluster::from_slice(&prob.b_th_ineq, sc.b_th_scale);
        let ka_cl = MagCluster::from_slice(&prob.a_th_norm, sc.k_a_scale);
        let kb_cl = MagCluster::from_slice(&prob.b_th_norm, sc.k_b_scale);

        let mut h_diag_code = vec![0i32; n];
        let mut f_code = vec![0i32; n];
        let mut h_edges = vec![Vec::new(); n];
        let mut ft_z = vec![Vec::new(); n];
        let mut ft_th = vec![Vec::new(); p];
        for i in 0..n {
            h_diag_code[i] = h_cl.encode_signed(prob.h_red[i * n + i]);
            f_code[i] = f_cl.encode_signed(prob.f_red[i]);
            for j in 0..n {
                if i == j {
                    continue;
                }
                let c = h_cl.encode_signed(prob.h_red[i * n + j]);
                if c != 0 {
                    h_edges[i].push((j, c));
                }
            }
            for t in 0..p {
                let c = ft_cl.encode_signed(prob.f_th_red[i * p + t]);
                if c != 0 {
                    ft_z[i].push((t, c));
                    ft_th[t].push((i, c));
                }
            }
        }

        let mut b_code = vec![0i32; m];
        let mut a_row = vec![Vec::new(); m];
        let mut a_z = vec![Vec::new(); n];
        let mut bt_row = vec![Vec::new(); m];
        let mut bt_th = vec![Vec::new(); p];
        for r in 0..m {
            b_code[r] = b_cl.encode_signed(prob.b_ineq[r]);
            for i in 0..n {
                let c = a_cl.encode_signed(prob.a_ineq[r * n + i]);
                if c != 0 {
                    a_row[r].push((i, c));
                    a_z[i].push((r, c));
                }
            }
            for t in 0..p {
                let c = bt_cl.encode_signed(prob.b_th_ineq[r * p + t]);
                if c != 0 {
                    bt_row[r].push((t, c));
                    bt_th[t].push((r, c));
                }
            }
        }

        let mut kb_code = vec![0i32; kth];
        let mut k_row = vec![Vec::new(); kth];
        let mut k_th = vec![Vec::new(); p];
        for c_idx in 0..kth {
            kb_code[c_idx] = kb_cl.encode_signed(prob.b_th_norm[c_idx]);
            for t in 0..p {
                let c = ka_cl.encode_signed(prob.a_th_norm[c_idx * p + t]);
                if c != 0 {
                    k_row[c_idx].push((t, c));
                    k_th[t].push((c_idx, c));
                }
            }
        }

        Self {
            n,
            p,
            m,
            kth,
            h_diag_code,
            f_code,
            b_code,
            kb_code,
            h_edges,
            ft_z,
            ft_th,
            a_row,
            a_z,
            bt_row,
            bt_th,
            k_row,
            k_th,
        }
    }
}

#[derive(Clone)]
struct WlColors {
    z_col: Vec<u32>,
    th_col: Vec<u32>,
    r_col: Vec<u32>,
    k_col: Vec<u32>,
}

#[derive(Default)]
struct WlScratch {
    keys: Vec<(u32, u64, u64)>,
    order: Vec<usize>,
    r_sigs: Vec<(u32, u64, u64)>,
    k_sigs: Vec<(u32, u64, u64)>,
    z_sigs: Vec<(u32, u64, u64)>,
    th_sigs: Vec<(u32, u64, u64)>,
}

#[inline]
fn relabel_by_keys(
    keys: &[(u32, u64, u64)],
    out: &mut [u32],
    order: &mut Vec<usize>,
    sorted_sigs: &mut Vec<(u32, u64, u64)>,
) -> usize {
    let len = keys.len();
    if len == 0 {
        sorted_sigs.clear();
        return 0;
    }
    order.clear();
    order.extend(0..len);
    order.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
    sorted_sigs.clear();
    sorted_sigs.reserve(len);
    let mut cur_id = 0u32;
    let mut prev = keys[order[0]];
    out[order[0]] = 0;
    sorted_sigs.push(prev);
    for &idx in &order[1..] {
        let k = keys[idx];
        if k != prev {
            cur_id += 1;
            prev = k;
        }
        out[idx] = cur_id;
        sorted_sigs.push(k);
    }
    (cur_id as usize) + 1
}

#[inline]
fn edge_hash_pair(tag: u64, code: i32, nbr_col: u32) -> (u64, u64) {
    let x = ((code as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ ((nbr_col as u64) << 1);
    let h1 = mix64(tag, x);
    let h2 = mix64(tag ^ 0x517c_c1b7_2722_0a95, x.rotate_left(19));
    (h1, h2)
}

impl WlColors {
    fn initial(g: &WlGraph, sc: &mut WlScratch) -> Self {
        let mut z_keys = Vec::with_capacity(2 * g.n);
        for i in 0..g.n {
            let hd = g.h_diag_code[i] as i64 as u64;
            let fp = g.f_code[i] as i64 as u64;
            let fm = (-g.f_code[i]) as i64 as u64;
            z_keys.push((0u32, hd, fp));
            z_keys.push((0u32, hd, fm));
        }
        let mut z_col = vec![0u32; 2 * g.n];
        relabel_by_keys(&z_keys, &mut z_col, &mut sc.order, &mut sc.z_sigs);

        let th_col = vec![0u32; 2 * g.p];

        let r_keys: Vec<(u32, u64, u64)> = (0..g.m)
            .map(|r| {
                (
                    0u32,
                    g.b_code[r] as i64 as u64,
                    ((g.a_row[r].len() as u64) << 16) | (g.bt_row[r].len() as u64),
                )
            })
            .collect();
        let mut r_col = vec![0u32; g.m];
        relabel_by_keys(&r_keys, &mut r_col, &mut sc.order, &mut sc.r_sigs);

        let k_keys: Vec<(u32, u64, u64)> = (0..g.kth)
            .map(|c| (0u32, g.kb_code[c] as i64 as u64, g.k_row[c].len() as u64))
            .collect();
        let mut k_col = vec![0u32; g.kth];
        relabel_by_keys(&k_keys, &mut k_col, &mut sc.order, &mut sc.k_sigs);

        Self {
            z_col,
            th_col,
            r_col,
            k_col,
        }
    }

    fn refine_one_round(&mut self, g: &WlGraph, sc: &mut WlScratch) -> usize {
        #[inline(always)]
        fn acc_lit_edges(
            edges: &[(usize, i32)],
            cols: &[u32],
            tag: u64,
            sgn: i32,
            s1: &mut u64,
            s2: &mut u64,
        ) {
            for &(idx, code) in edges {
                let c = sgn * code;
                let (a1, a2) = edge_hash_pair(tag, c, cols[2 * idx]);
                let (b1, b2) = edge_hash_pair(tag, -c, cols[2 * idx + 1]);
                *s1 = s1.wrapping_add(a1).wrapping_add(b1);
                *s2 ^= a2 ^ b2;
            }
        }
        #[inline(always)]
        fn acc_row_edges(
            edges: &[(usize, i32)],
            cols: &[u32],
            tag: u64,
            sgn: i32,
            s1: &mut u64,
            s2: &mut u64,
        ) {
            for &(idx, code) in edges {
                let (a1, a2) = edge_hash_pair(tag, sgn * code, cols[idx]);
                *s1 = s1.wrapping_add(a1);
                *s2 ^= a2;
            }
        }

        // 1. Inequality rows `r` from signed decision and parameter literals.
        sc.keys.clear();
        for r in 0..g.m {
            let (mut s1, mut s2) = (0u64, 0u64);
            acc_lit_edges(&g.a_row[r], &self.z_col, 0x11, 1, &mut s1, &mut s2);
            acc_lit_edges(&g.bt_row[r], &self.th_col, 0x22, 1, &mut s1, &mut s2);
            sc.keys.push((self.r_col[r], s1, s2));
        }
        let nr = relabel_by_keys(&sc.keys, &mut self.r_col, &mut sc.order, &mut sc.r_sigs);

        // 2. Domain-polytope rows `k`.
        sc.keys.clear();
        for c in 0..g.kth {
            let (mut s1, mut s2) = (0u64, 0u64);
            acc_lit_edges(&g.k_row[c], &self.th_col, 0x33, 1, &mut s1, &mut s2);
            sc.keys.push((self.k_col[c], s1, s2));
        }
        let nk = relabel_by_keys(&sc.keys, &mut self.k_col, &mut sc.order, &mut sc.k_sigs);

        // 3. Signed decision literals `(i, +1 / -1)`.
        sc.keys.clear();
        for i in 0..g.n {
            for s_idx in 0..2 {
                let sgn = if s_idx == 0 { 1i32 } else { -1i32 };
                let (mut s1, mut s2) = (0u64, 0u64);
                acc_lit_edges(&g.h_edges[i], &self.z_col, 0x44, sgn, &mut s1, &mut s2);
                acc_lit_edges(&g.ft_z[i], &self.th_col, 0x55, sgn, &mut s1, &mut s2);
                acc_row_edges(&g.a_z[i], &self.r_col, 0x66, sgn, &mut s1, &mut s2);
                let (m1, m2) = edge_hash_pair(0x77, 1, self.z_col[2 * i + (1 - s_idx)]);
                sc.keys
                    .push((self.z_col[2 * i + s_idx], s1.wrapping_add(m1), s2 ^ m2));
            }
        }
        let nz = relabel_by_keys(&sc.keys, &mut self.z_col, &mut sc.order, &mut sc.z_sigs);

        // 4. Signed parameter literals `(t, +1 / -1)`.
        sc.keys.clear();
        for t in 0..g.p {
            for s_idx in 0..2 {
                let sgn = if s_idx == 0 { 1i32 } else { -1i32 };
                let (mut s1, mut s2) = (0u64, 0u64);
                acc_lit_edges(&g.ft_th[t], &self.z_col, 0x88, sgn, &mut s1, &mut s2);
                acc_row_edges(&g.bt_th[t], &self.r_col, 0x99, sgn, &mut s1, &mut s2);
                acc_row_edges(&g.k_th[t], &self.k_col, 0xaa, sgn, &mut s1, &mut s2);
                let (m1, m2) = edge_hash_pair(0xbb, 1, self.th_col[2 * t + (1 - s_idx)]);
                sc.keys
                    .push((self.th_col[2 * t + s_idx], s1.wrapping_add(m1), s2 ^ m2));
            }
        }
        let nth = relabel_by_keys(&sc.keys, &mut self.th_col, &mut sc.order, &mut sc.th_sigs);
        nr + nk + nz + nth
    }

    fn refine(&mut self, g: &WlGraph, sc: &mut WlScratch, max_rounds: usize) {
        let mut prev_total = 0usize;
        for _ in 0..max_rounds {
            let tot = self.refine_one_round(g, sc);
            if tot == prev_total {
                break;
            }
            prev_total = tot;
        }
    }

    /// Individualize paired parameter literals `(u, u^1)` in `self` with unique fresh color IDs.
    fn individualize_th(&mut self, lit: usize) {
        let next = self.th_col.iter().copied().max().unwrap_or(0) + 1;
        self.th_col[lit] = next;
        self.th_col[lit ^ 1] = next + 1;
    }
}

/// Refine `(src, tgt)` in lockstep and prune immediately if any color-signature multiset diverges.
fn refine_pair_compatible(
    g: &WlGraph,
    src: &mut WlColors,
    tgt: &mut WlColors,
    sc1: &mut WlScratch,
    sc2: &mut WlScratch,
) -> bool {
    let mut prev_total = 0usize;
    for _ in 0..8 {
        let t1 = src.refine_one_round(g, sc1);
        let t2 = tgt.refine_one_round(g, sc2);
        if t1 != t2
            || sc1.r_sigs != sc2.r_sigs
            || sc1.k_sigs != sc2.k_sigs
            || sc1.z_sigs != sc2.z_sigs
            || sc1.th_sigs != sc2.th_sigs
        {
            return false;
        }
        if t1 == prev_total {
            break;
        }
        prev_total = t1;
    }
    true
}

/// Check if some element `g in group` fixes `0..base_t` (with `+1` sign) and maps `src_lit -> tgt_lit`.
fn in_stabilizer_orbit(
    group: &[SymElement],
    base_t: usize,
    src_lit: usize,
    tgt_lit: usize,
) -> bool {
    let src_t = src_lit >> 1;
    let tgt_t = tgt_lit >> 1;
    let tgt_s: i8 = if (tgt_lit & 1) == 0 { 1 } else { -1 };
    group.iter().any(|g| {
        g.is_signed_perm()
            && (0..base_t).all(|k| g.perm_th[k] == k && g.sign_th[k] == 1)
            && g.perm_th[src_t] == tgt_t
            && g.sign_th[src_t] == tgt_s
    })
}

struct SignedSearchCtx<'a, 'raw> {
    prob: &'a NormalizedProblem<'raw>,
    graph: &'a WlGraph,
    sc: &'a ProblemScales,
    row_index: &'a HashMap<u64, Vec<usize>>,
}

impl SignedSearchCtx<'_, '_> {
    fn search_generator(
        &self,
        base_cols: &WlColors,
        base_t: usize,
        tgt_lit: usize,
        wl_sc1: &mut WlScratch,
        wl_sc2: &mut WlScratch,
        total_nodes: &mut usize,
    ) -> Option<SymElement> {
        let (mut src, mut tgt) = (base_cols.clone(), base_cols.clone());
        for k in 0..base_t {
            src.individualize_th(2 * k);
            tgt.individualize_th(2 * k);
        }
        src.individualize_th(2 * base_t);
        tgt.individualize_th(tgt_lit);
        let mut local_nodes = 0usize;
        self.backtrack_th_aut(src, tgt, wl_sc1, wl_sc2, &mut local_nodes, total_nodes)
    }

    fn backtrack_th_aut(
        &self,
        mut src: WlColors,
        mut tgt: WlColors,
        wl_sc1: &mut WlScratch,
        wl_sc2: &mut WlScratch,
        local_nodes: &mut usize,
        total_nodes: &mut usize,
    ) -> Option<SymElement> {
        if *local_nodes >= 96 || *total_nodes >= 2048 {
            return None;
        }
        *local_nodes += 1;
        *total_nodes += 1;

        if !refine_pair_compatible(self.graph, &mut src, &mut tgt, wl_sc1, wl_sc2) {
            return None;
        }

        let (p, n_lit) = (self.graph.p, 2 * self.graph.p);
        let (mut best_lit, mut best_cnt, mut counts) = (usize::MAX, usize::MAX, [0usize; 64]);
        for l in 0..n_lit {
            let c = src.th_col[l] as usize;
            if c < counts.len() {
                counts[c] += 1;
            }
        }
        for t in 0..p {
            let l = 2 * t;
            let c = src.th_col[l] as usize;
            let cnt = if c < counts.len() {
                counts[c]
            } else {
                src.th_col.iter().filter(|&&x| x == src.th_col[l]).count()
            };
            if cnt > 1 && cnt < best_cnt {
                best_cnt = cnt;
                best_lit = l;
                if cnt == 2 {
                    break;
                }
            }
        }

        if best_lit == usize::MAX {
            let (mut perm_th, mut sign_th, mut used) =
                (vec![usize::MAX; p], vec![1i8; p], [false; 32]);
            for t in 0..p {
                let c = src.th_col[2 * t];
                let m_lit = (0..n_lit).find(|&u| tgt.th_col[u] == c)?;
                let dst = m_lit >> 1;
                if used[dst] {
                    return None;
                }
                used[dst] = true;
                perm_th[t] = dst;
                sign_th[t] = if (m_lit & 1) == 0 { 1 } else { -1 };
            }
            return lift_theta_action_guided(
                self.prob,
                &perm_th,
                &sign_th,
                self.sc,
                self.row_index,
            );
        }

        let col = src.th_col[best_lit];
        for cand_tgt in 0..n_lit {
            if tgt.th_col[cand_tgt] != col {
                continue;
            }
            let (mut s2, mut t2) = (src.clone(), tgt.clone());
            s2.individualize_th(best_lit);
            t2.individualize_th(cand_tgt);
            if let Some(g) = self.backtrack_th_aut(s2, t2, wl_sc1, wl_sc2, local_nodes, total_nodes)
            {
                return Some(g);
            }
            if *local_nodes >= 96 || *total_nodes >= 2048 {
                break;
            }
        }
        None
    }
}

fn lift_theta_action_guided(
    prob: &NormalizedProblem<'_>,
    perm_th: &[usize],
    sign_th: &[i8],
    sc: &ProblemScales,
    row_index: &HashMap<u64, Vec<usize>>,
) -> Option<SymElement> {
    let (n, p) = (prob.n_red, prob.p_eff);
    verify_k_poly_invariance(prob, perm_th, sign_th)?;

    let (mut h_diag, mut h_row_nrm, mut ft_row_nrm) =
        (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    for j in 0..n {
        h_diag[j] = prob.h_red[j * n + j];
        h_row_nrm[j] = prob.h_red[j * n..(j + 1) * n]
            .iter()
            .fold(0.0f64, |s, &v| fmadd(v, v, s))
            .sqrt();
        ft_row_nrm[j] = prob.f_th_red[j * p..(j + 1) * p]
            .iter()
            .fold(0.0f64, |s, &v| fmadd(v, v, s))
            .sqrt();
    }

    let (h_tol, f_tol, ft_tol) = (
        1e-10 * sc.h_scale,
        1e-10
            * if prob.rank_eq == 0 && prob.is_zero_theta_center {
                sc.f_scale
            } else {
                sc.f_scale.max(sc.h_scale)
            },
        1e-10 * sc.f_th_scale,
    );
    let (atb_tol, atbth_tol) = (1e-10 * sc.at_b_noise_scale, 1e-10 * sc.at_bth_noise_scale);
    let (mut mapped_ft, mut mapped_atbth, mut cands) =
        (vec![0.0f64; p], vec![0.0f64; p], Vec::with_capacity(n));

    for i in 0..n {
        for t in 0..p {
            let st = sign_th[t] as f64;
            mapped_ft[perm_th[t]] = st * prob.f_th_red[i * p + t];
            mapped_atbth[perm_th[t]] = st * sc.at_bth[i * p + t];
        }
        let mut ci = Vec::new();
        for &s in &[1i8, -1i8] {
            let sf = s as f64;
            for j in 0..n {
                if (h_diag[i] - h_diag[j]).abs() > h_tol
                    || (h_row_nrm[i] - h_row_nrm[j]).abs() > h_tol * (n as f64).sqrt()
                    || (ft_row_nrm[i] - ft_row_nrm[j]).abs() > ft_tol * (p as f64).sqrt()
                    || (sf * prob.f_red[i] - prob.f_red[j]).abs() > f_tol
                    || (sf * sc.at_b[i] - sc.at_b[j]).abs() > atb_tol
                {
                    continue;
                }
                if (0..p).all(|t| (sf * mapped_ft[t] - prob.f_th_red[j * p + t]).abs() <= ft_tol)
                    && (0..p)
                        .all(|t| (sf * mapped_atbth[t] - sc.at_bth[j * p + t]).abs() <= atbth_tol)
                {
                    ci.push((j, s));
                }
            }
        }
        if ci.is_empty() {
            return None;
        }
        cands.push(ci);
    }

    struct ZLiftCtx<'a, 'raw> {
        order: &'a [usize],
        cands: &'a [Vec<(usize, i8)>],
        prob: &'a NormalizedProblem<'raw>,
        perm_th: &'a [usize],
        sign_th: &'a [i8],
        sc: &'a ProblemScales,
        row_index: &'a HashMap<u64, Vec<usize>>,
        h_tol: f64,
    }

    impl ZLiftCtx<'_, '_> {
        fn dfs(
            &self,
            step: usize,
            perm_z: &mut [usize],
            sign_z: &mut [i8],
            used: &mut [bool],
            nodes: &mut usize,
        ) -> Option<Vec<usize>> {
            let n = self.order.len();
            if step == n {
                return match_ineq_rows(
                    self.prob,
                    perm_z,
                    sign_z,
                    self.perm_th,
                    self.sign_th,
                    self.sc,
                    self.row_index,
                );
            }
            if *nodes >= 128 {
                return None;
            }
            *nodes += 1;
            let i = self.order[step];
            for &(j, si) in &self.cands[i] {
                if used[j] {
                    continue;
                }
                let ok = self.order[..step].iter().all(|&prev_i| {
                    let prev_j = perm_z[prev_i];
                    ((si as f64) * (sign_z[prev_i] as f64) * self.prob.h_red[i * n + prev_i]
                        - self.prob.h_red[j * n + prev_j])
                        .abs()
                        <= self.h_tol
                });
                if !ok {
                    continue;
                }
                perm_z[i] = j;
                sign_z[i] = si;
                used[j] = true;
                if let Some(pm) = self.dfs(step + 1, perm_z, sign_z, used, nodes) {
                    return Some(pm);
                }
                perm_z[i] = usize::MAX;
                used[j] = false;
            }
            None
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| cands[i].len());
    let (mut perm_z, mut sign_z, mut used, mut nodes) =
        (vec![usize::MAX; n], vec![1i8; n], vec![false; n], 0usize);
    let ctx = ZLiftCtx {
        order: &order,
        cands: &cands,
        prob,
        perm_th,
        sign_th,
        sc,
        row_index,
        h_tol,
    };
    let perm_m = ctx.dfs(0, &mut perm_z, &mut sign_z, &mut used, &mut nodes)?;
    Some(SymElement::from_signed_perm(
        perm_z,
        sign_z,
        perm_th.to_vec(),
        sign_th.to_vec(),
        perm_m,
        0.0,
    ))
}

// =================================================================================================
// General Finite Orthogonal Point-Group Discovery (`k_th_norm >= p`, `P_K subset (-1, 1)^p`)
// =================================================================================================

fn mat_mul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        for r in 0..k {
            let air = a[i * k + r];
            if air == 0.0 {
                continue;
            }
            let brow = &b[r * n..(r + 1) * n];
            let dst = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                dst[j] = fmadd(air, brow[j], dst[j]);
            }
        }
    }
    out
}

/// Invert small `d x d` dense matrix via partial-pivoting Gaussian elimination.
fn invert_small(d: usize, mat: &[f64]) -> Option<Vec<f64>> {
    if d == 0 || mat.len() != d * d {
        return None;
    }
    let mut aug = vec![0.0f64; d * 2 * d];
    for i in 0..d {
        aug[i * 2 * d..i * 2 * d + d].copy_from_slice(&mat[i * d..(i + 1) * d]);
        aug[i * 2 * d + d + i] = 1.0;
    }
    for col in 0..d {
        let mut piv_r = col;
        let mut piv_v = aug[col * 2 * d + col].abs();
        for r in (col + 1)..d {
            let v = aug[r * 2 * d + col].abs();
            if v > piv_v {
                piv_v = v;
                piv_r = r;
            }
        }
        if !piv_v.is_finite() || piv_v <= 1e-12 {
            return None;
        }
        if piv_r != col {
            for c in 0..(2 * d) {
                aug.swap(col * 2 * d + c, piv_r * 2 * d + c);
            }
        }
        let inv_p = 1.0 / aug[col * 2 * d + col];
        for c in col..(2 * d) {
            aug[col * 2 * d + c] *= inv_p;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let f = aug[r * 2 * d + col];
            if f == 0.0 {
                continue;
            }
            for c in col..(2 * d) {
                aug[r * 2 * d + c] = fmadd(-f, aug[col * 2 * d + c], aug[r * 2 * d + c]);
            }
        }
    }
    let mut inv = vec![0.0f64; d * d];
    for i in 0..d {
        inv[i * d..(i + 1) * d].copy_from_slice(&aug[i * 2 * d + d..i * 2 * d + 2 * d]);
        if !inv[i * d..(i + 1) * d].iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    // Verify inverse residual `||M * M^{-1} - I||_max <= 1e-8`.
    let prod = mat_mul(mat, &inv, d, d, d);
    for i in 0..d {
        for j in 0..d {
            let err = (prod[i * d + j] - if i == j { 1.0 } else { 0.0 }).abs();
            if !err.is_finite() || err > 1e-8 {
                return None;
            }
        }
    }
    Some(inv)
}

#[inline]
fn orth_residual_max(q: &[f64], d: usize) -> f64 {
    let mut max_err = 0.0f64;
    for i in 0..d {
        for j in i..d {
            let mut dot = 0.0f64;
            for k in 0..d {
                dot = fmadd(q[k * d + i], q[k * d + j], dot);
            }
            let err = (dot - if i == j { 1.0 } else { 0.0 }).abs();
            max_err = max_err.max(err);
        }
    }
    max_err
}

/// One Newton-Schulz polar step `Q <- 0.5 * Q * (3I - Q^T Q)` to eliminate drift across group closure.
fn polar_polish_orth(q: &mut [f64], d: usize) {
    let err = orth_residual_max(q, d);
    if !err.is_finite() || err <= 1e-15 || err > 1e-6 {
        return;
    }
    let mut corr = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut dot = 0.0f64;
            for k in 0..d {
                dot = fmadd(q[k * d + i], q[k * d + j], dot);
            }
            corr[i * d + j] = 0.5 * (if i == j { 3.0 } else { 0.0 } - dot);
        }
    }
    let next = mat_mul(q, &corr, d, d, d);
    if orth_residual_max(&next, d) < err {
        q.copy_from_slice(&next);
    }
}

/// If `q` (`d x d`) is a signed permutation matrix (`Q[perm[j], j] = sign[j]`), extract `(perm, sign)`.
fn try_extract_signed_perm(q: &[f64], d: usize) -> Option<(Vec<usize>, Vec<i8>)> {
    let (mut perm, mut sign, mut used) = (vec![usize::MAX; d], vec![1i8; d], vec![false; d]);
    for col in 0..d {
        let mut found = None;
        for row in 0..d {
            let v = q[row * d + col];
            let av = v.abs();
            if av > 1.0 - 1e-9 {
                if av > 1.0 + 1e-9 || found.is_some() || used[row] {
                    return None;
                }
                found = Some((row, if v > 0.0 { 1i8 } else { -1i8 }));
            } else if av > 1e-9 {
                return None;
            }
        }
        let (r, s) = found?;
        perm[col] = r;
        sign[col] = s;
        used[r] = true;
    }
    Some((perm, sign))
}

/// Select `d` well-conditioned rows of `rows` (`nrows x d`) via pivoted Modified Gram-Schmidt,
/// returning `(chosen_row_indices, B^{-1})` where columns of `B` are the selected rows.
fn select_well_conditioned_frame(
    rows: &[f64],
    nrows: usize,
    d: usize,
) -> Option<(Vec<usize>, Vec<f64>)> {
    if nrows < d || d == 0 {
        return None;
    }
    let mgs_proj = |basis: &[Vec<f64>], work: &mut [f64]| {
        for q in basis {
            let dot = neumaier_dot(q, work);
            for k in 0..d {
                work[k] = fmadd(-dot, q[k], work[k]);
            }
        }
    };
    let (mut chosen, mut basis, mut work, mut used) = (
        Vec::with_capacity(d),
        Vec::<Vec<f64>>::with_capacity(d),
        vec![0.0f64; d],
        vec![false; nrows],
    );
    for _ in 0..d {
        let (mut best_r, mut best_nrm) = (usize::MAX, 1e-8f64);
        for r in 0..nrows {
            if used[r] {
                continue;
            }
            work.copy_from_slice(&rows[r * d..(r + 1) * d]);
            mgs_proj(&basis, &mut work);
            let nrm = neumaier_dot(&work, &work).sqrt();
            if nrm > best_nrm {
                best_nrm = nrm;
                best_r = r;
            }
        }
        if best_r == usize::MAX {
            return None;
        }
        used[best_r] = true;
        chosen.push(best_r);
        work.copy_from_slice(&rows[best_r * d..(best_r + 1) * d]);
        mgs_proj(&basis, &mut work);
        mgs_proj(&basis, &mut work);
        let nrm = neumaier_dot(&work, &work).sqrt();
        if nrm <= 1e-8 {
            return None;
        }
        let inv = 1.0 / nrm;
        for v in &mut work {
            *v *= inv;
        }
        basis.push(work.clone());
    }

    let mut b_mat = vec![0.0f64; d * d];
    for j in 0..d {
        let r = chosen[j];
        for i in 0..d {
            b_mat[i * d + j] = rows[r * d + i];
        }
    }
    Some((chosen, invert_small(d, &b_mat)?))
}

/// Certify via `2p` tiny dual-simplex LPs that `{theta : a_th_norm theta <= b_th_norm} subset (-1, 1)^p`
/// strictly, proving `[-1, 1]^p` is redundant so non-monomial `Q_theta in O(p)` preserves `K_norm`.
fn is_polytope_strictly_inside_unit_box(prob: &NormalizedProblem<'_>) -> bool {
    let (k, p) = (prob.k_th_norm, prob.p_eff);
    if k < p + 1 || p == 0 {
        return false;
    }
    let mut c = vec![0.0f64; p];
    for d in 0..p {
        for sgn in [1.0f64, -1.0f64] {
            c.fill(0.0);
            c[d] = -sgn; // minimize -sgn * theta[d] => max sgn * theta[d] = -obj
            let mut lp = DualSimplexLp::new(p, &c, &prob.a_th_norm, &prob.b_th_norm);
            let cert = lp.solve();
            if cert.status != LpStatus::Optimal
                || cert.y.len() != k
                || cert.x.len() != p
                || !cert.x.iter().all(|v| v.is_finite() && v.abs() < 1.0)
            {
                return false;
            }
            // Zero-trust dual certificate check including `b_th_norm_err` and dual-stationarity margin:
            // y >= 0, A_th^T y == sgn * e_d, y^T (b_th + err) + p * grad_err <= 1 - 1e-9.
            let (mut dual_ub, mut dual_err, mut dual_abs) = (0.0f64, 0.0f64, 0.0f64);
            for r in 0..k {
                let yr = cert.y[r];
                if !yr.is_finite() || yr < -1e-12 {
                    return false;
                }
                let y_pos = yr.max(0.0);
                let b_err = prob.b_th_norm_err[r];
                if !b_err.is_finite() || b_err < 0.0 {
                    return false;
                }
                dual_ub = fmadd(y_pos, prob.b_th_norm[r], dual_ub);
                dual_err = fmadd(y_pos, b_err, dual_err);
                dual_abs = fmadd(y_pos, prob.b_th_norm[r].abs(), dual_abs);
            }
            let mut grad_err = 0.0f64;
            for j in 0..p {
                let mut g = 0.0f64;
                for r in 0..k {
                    g = fmadd(cert.y[r].max(0.0), prob.a_th_norm[r * p + j], g);
                }
                let target = if j == d { sgn } else { 0.0 };
                grad_err = grad_err.max((g - target).abs());
            }
            if !dual_ub.is_finite()
                || !dual_err.is_finite()
                || grad_err > 1e-10
                || dual_ub + dual_err + (p as f64) * grad_err + 1e-12 * dual_abs > 1.0 - 1e-9
            {
                return false;
            }
        }
    }
    true
}

struct SubgroupBuilder {
    elems: Vec<SymElement>,
    gens: Vec<SymElement>,
}

impl SubgroupBuilder {
    fn new(n: usize, p: usize, m: usize) -> Self {
        Self {
            elems: vec![SymElement::identity(n, p, m)],
            gens: Vec::with_capacity(8),
        }
    }

    fn try_add_gen(&mut self, prob: &NormalizedProblem<'_>, mut cand_gen: SymElement) -> bool {
        if self.elems.iter().any(|e| e.approx_eq(&cand_gen)) {
            return false;
        }
        // Enforce faithfulness in parameter space: two distinct elements sharing Q_theta
        // would produce a non-trivial pure-z kernel element (Q_theta == I), which can map
        // distinct primal-degenerate active sets onto the same critical-region polytope.
        if self.elems.iter().any(|e| e.same_q_theta(&cand_gen)) {
            return false;
        }
        let Some(rel_err) = verify_element(prob, &cand_gen) else {
            return false;
        };
        cand_gen.max_rel_err = rel_err;
        if let Some(new_g) =
            try_close_subgroup(prob, &self.elems, &self.gens, &cand_gen, MAX_GROUP_ORDER)
        {
            self.elems = new_g;
            self.gens.push(cand_gen);
            true
        } else {
            false
        }
    }
}

fn discover_orthogonal_point_group(
    prob: &NormalizedProblem<'_>,
    sc: &ProblemScales,
    sub: &mut SubgroupBuilder,
) {
    let (n, p, m, kth) = (prob.n_red, prob.p_eff, prob.m_ineq, prob.k_th_norm);
    if !is_polytope_strictly_inside_unit_box(prob) {
        return;
    }

    let Some((frame_k, b_k_inv)) = select_well_conditioned_frame(&prob.a_th_norm, kth, p) else {
        return;
    };

    // Precompute exact O(p)-covariant matrices `G_F = F_th^T F_th` and `G_B = B_th^T B_th`.
    let mut g_f = vec![0.0f64; p * p];
    let mut g_b = vec![0.0f64; p * p];
    for a in 0..p {
        for b in a..p {
            let mut df = 0.0f64;
            for i in 0..n {
                df = fmadd(prob.f_th_red[i * p + a], prob.f_th_red[i * p + b], df);
            }
            g_f[a * p + b] = df;
            g_f[b * p + a] = df;
            let mut db = 0.0f64;
            for r in 0..m {
                db = fmadd(prob.b_th_ineq[r * p + a], prob.b_th_ineq[r * p + b], db);
            }
            g_b[a * p + b] = db;
            g_b[b * p + a] = db;
        }
    }
    let gf_scale = g_f.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let gb_scale = g_b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));

    // Precompute K_norm pairwise inner products under I, G_F, and G_B.
    let (mut k_nrm, mut k_gram, mut k_gf, mut k_gb) = (
        vec![0.0f64; kth],
        vec![0.0f64; kth * kth],
        vec![0.0f64; kth * kth],
        vec![0.0f64; kth * kth],
    );
    let quad_form = |u: &[f64], mat: &[f64], v: &[f64]| -> f64 {
        let mut acc = 0.0f64;
        for i in 0..p {
            let mut mv = 0.0f64;
            let row = &mat[i * p..(i + 1) * p];
            for j in 0..p {
                mv = fmadd(row[j], v[j], mv);
            }
            acc = fmadd(u[i], mv, acc);
        }
        acc
    };
    for c1 in 0..kth {
        let r1 = &prob.a_th_norm[c1 * p..(c1 + 1) * p];
        k_nrm[c1] = neumaier_dot(r1, r1).sqrt();
        for c2 in c1..kth {
            let r2 = &prob.a_th_norm[c2 * p..(c2 + 1) * p];
            let (d0, d1, d2) = (
                neumaier_dot(r1, r2),
                quad_form(r1, &g_f, r2),
                quad_form(r1, &g_b, r2),
            );
            k_gram[c1 * kth + c2] = d0;
            k_gram[c2 * kth + c1] = d0;
            k_gf[c1 * kth + c2] = d1;
            k_gf[c2 * kth + c1] = d1;
            k_gb[c1 * kth + c2] = d2;
            k_gb[c2 * kth + c1] = d2;
        }
    }

    // Precompute closed-form lift helper `F_th^+ = F_th^T (F_th F_th^T)^{-1}` if `rank(F_th) == n`.
    let mut fft = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let d = neumaier_dot(
                &prob.f_th_red[i * p..(i + 1) * p],
                &prob.f_th_red[j * p..(j + 1) * p],
            );
            fft[i * n + j] = d;
            fft[j * n + i] = d;
        }
    }
    let f_pinv_right: Option<Vec<f64>> = if p >= n {
        invert_small(n, &fft).map(|fft_inv| {
            let mut ft_t = vec![0.0f64; p * n];
            for i in 0..n {
                for t in 0..p {
                    ft_t[t * n + i] = prob.f_th_red[i * p + t];
                }
            }
            mat_mul(&ft_t, &fft_inv, p, n, n)
        })
    } else {
        None
    };

    let a_frame = if f_pinv_right.is_none() {
        select_well_conditioned_frame(&prob.a_ineq, m, n)
    } else {
        None
    };

    struct KFrameCtx<'a, 'raw> {
        prob: &'a NormalizedProblem<'raw>,
        sc: &'a ProblemScales,
        frame_k: &'a [usize],
        b_k_inv: &'a [f64],
        k_nrm: &'a [f64],
        k_gram: &'a [f64],
        k_gf: &'a [f64],
        k_gb: &'a [f64],
        tols: (f64, f64, f64, f64, f64),
        f_pinv_right: Option<&'a [f64]>,
        a_frame: Option<&'a (Vec<usize>, Vec<f64>)>,
    }

    impl KFrameCtx<'_, '_> {
        fn dfs(
            &self,
            step: usize,
            img_k: &mut [usize],
            used_k: &mut [bool],
            visited_frames: &mut usize,
            seen_qth: &mut Vec<Vec<f64>>,
            sub: &mut SubgroupBuilder,
        ) {
            let (p, kth) = (self.prob.p_eff, self.prob.k_th_norm);
            if sub.elems.len() >= MAX_GROUP_ORDER || *visited_frames >= 512 {
                return;
            }
            if step == p {
                *visited_frames += 1;
                let mut bp = vec![0.0f64; p * p];
                for j in 0..p {
                    let r = img_k[j];
                    for i in 0..p {
                        bp[i * p + j] = self.prob.a_th_norm[r * p + i];
                    }
                }
                let mut q_th = mat_mul(&bp, self.b_k_inv, p, p, p);
                if orth_residual_max(&q_th, p) > 1e-10 {
                    return;
                }
                polar_polish_orth(&mut q_th, p);
                if seen_qth.iter().any(|ex| slice_approx_eq(ex, &q_th)) {
                    return;
                }
                if verify_k_poly_invariance_orth(self.prob, &q_th).is_none() {
                    return;
                }
                if let Some(elem) =
                    lift_orth_q_theta(self.prob, &q_th, self.sc, self.f_pinv_right, self.a_frame)
                {
                    if sub.try_add_gen(self.prob, elem) {
                        seen_qth.clear();
                        for g in &sub.elems {
                            seen_qth.push(g.to_dense_matrices().1);
                        }
                    } else {
                        seen_qth.push(q_th);
                    }
                }
                return;
            }

            let (k_a_tol, k_b_tol, k_g_tol, k_gf_tol, k_gb_tol) = self.tols;
            let src_c = self.frame_k[step];
            for cand_c in 0..kth {
                if used_k[cand_c]
                    || (self.prob.b_th_norm[cand_c] - self.prob.b_th_norm[src_c]).abs() > k_b_tol
                    || (self.k_nrm[cand_c] - self.k_nrm[src_c]).abs() > k_a_tol
                    || (self.k_gf[cand_c * kth + cand_c] - self.k_gf[src_c * kth + src_c]).abs()
                        > k_gf_tol
                    || (self.k_gb[cand_c * kth + cand_c] - self.k_gb[src_c * kth + src_c]).abs()
                        > k_gb_tol
                {
                    continue;
                }
                let ok = (0..step).all(|prev| {
                    let (pc, pi) = (self.frame_k[prev], img_k[prev]);
                    (self.k_gram[cand_c * kth + pi] - self.k_gram[src_c * kth + pc]).abs()
                        <= k_g_tol
                        && (self.k_gf[cand_c * kth + pi] - self.k_gf[src_c * kth + pc]).abs()
                            <= k_gf_tol
                        && (self.k_gb[cand_c * kth + pi] - self.k_gb[src_c * kth + pc]).abs()
                            <= k_gb_tol
                });
                if !ok {
                    continue;
                }
                img_k[step] = cand_c;
                used_k[cand_c] = true;
                self.dfs(step + 1, img_k, used_k, visited_frames, seen_qth, sub);
                used_k[cand_c] = false;
                if sub.elems.len() >= MAX_GROUP_ORDER || *visited_frames >= 512 {
                    return;
                }
            }
        }
    }

    let ctx = KFrameCtx {
        prob,
        sc,
        frame_k: &frame_k,
        b_k_inv: &b_k_inv,
        k_nrm: &k_nrm,
        k_gram: &k_gram,
        k_gf: &k_gf,
        k_gb: &k_gb,
        tols: (
            1e-9 * sc.k_a_scale.max(1e-30),
            1e-9 * sc.k_b_scale.max(1e-30),
            1e-8 * sc.k_a_scale * sc.k_a_scale * (p as f64),
            1e-8 * sc.k_a_scale * sc.k_a_scale * gf_scale.max(1e-30) * (p as f64),
            1e-8 * sc.k_a_scale * sc.k_a_scale * gb_scale.max(1e-30) * (p as f64),
        ),
        f_pinv_right: f_pinv_right.as_deref(),
        a_frame: a_frame.as_ref(),
    };
    let mut img_k = vec![usize::MAX; p];
    let mut used_k = vec![false; kth];
    let mut visited_frames = 0usize;
    let mut seen_qth: Vec<Vec<f64>> = sub.elems.iter().map(|g| g.to_dense_matrices().1).collect();
    ctx.dfs(
        0,
        &mut img_k,
        &mut used_k,
        &mut visited_frames,
        &mut seen_qth,
        sub,
    );
}

fn lift_orth_q_theta(
    prob: &NormalizedProblem<'_>,
    q_th: &[f64],
    sc: &ProblemScales,
    f_pinv_right: Option<&[f64]>,
    a_frame: Option<&(Vec<usize>, Vec<f64>)>,
) -> Option<SymElement> {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);

    // Path A: Closed-form `Q_z = (F_th * Q_th) * F_th^+` when `rank(F_th) == n`.
    if let Some(pinv) = f_pinv_right {
        let fq = mat_mul(&prob.f_th_red, q_th, n, p, p);
        let mut q_z = mat_mul(&fq, pinv, n, p, n);
        if orth_residual_max(&q_z, n) <= 1e-10 {
            polar_polish_orth(&mut q_z, n);
            if let Some(perm_m) = match_ineq_rows_orth(prob, &q_z, q_th, sc) {
                return Some(SymElement::from_orth(q_z, q_th.to_vec(), n, p, perm_m, 0.0));
            }
        }
        return None;
    }

    // Path B: General Gram-matched constraint frame lifting when `rank(F_th) < n`.
    let (frame_r, r_inv) = a_frame?;
    let (b_tol, bt_tol, a_nrm2_tol) = (
        1e-10 * sc.b_scale.max(1e-30),
        1e-10 * sc.b_th_scale.max(1e-30),
        1e-9 * sc.a_scale * sc.a_scale * (n as f64),
    );
    let mut cands: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut bt_mapped = vec![0.0f64; p];
    for &r in frame_r {
        for t in 0..p {
            bt_mapped[t] = neumaier_dot(
                &prob.b_th_ineq[r * p..(r + 1) * p],
                &q_th[t * p..(t + 1) * p],
            );
        }
        let mut cr = Vec::new();
        for cand in 0..m {
            if (prob.b_ineq[cand] - prob.b_ineq[r]).abs() <= b_tol
                && (sc.row_a_nrm2[cand] - sc.row_a_nrm2[r]).abs() <= a_nrm2_tol
                && (0..p).all(|t| (prob.b_th_ineq[cand * p + t] - bt_mapped[t]).abs() <= bt_tol)
            {
                cr.push(cand);
            }
        }
        if cr.is_empty() {
            return None;
        }
        cands.push(cr);
    }

    struct RFrameCtx<'a, 'raw> {
        prob: &'a NormalizedProblem<'raw>,
        q_th: &'a [f64],
        sc: &'a ProblemScales,
        frame_r: &'a [usize],
        r_inv: &'a [f64],
        cands: &'a [Vec<usize>],
        a_nrm2_tol: f64,
    }

    impl RFrameCtx<'_, '_> {
        fn dfs(
            &self,
            step: usize,
            img_r: &mut [usize],
            used_r: &mut [bool],
            nodes: &mut usize,
        ) -> Option<SymElement> {
            let (n, p) = (self.prob.n_red, self.prob.p_eff);
            if step == n {
                let mut rp = vec![0.0f64; n * n];
                for j in 0..n {
                    let r = img_r[j];
                    for i in 0..n {
                        rp[i * n + j] = self.prob.a_ineq[r * n + i];
                    }
                }
                let mut q_z = mat_mul(&rp, self.r_inv, n, n, n);
                if orth_residual_max(&q_z, n) > 1e-10 {
                    return None;
                }
                polar_polish_orth(&mut q_z, n);
                let perm_m = match_ineq_rows_orth(self.prob, &q_z, self.q_th, self.sc)?;
                return Some(SymElement::from_orth(
                    q_z,
                    self.q_th.to_vec(),
                    n,
                    p,
                    perm_m,
                    0.0,
                ));
            }
            if *nodes >= 64 {
                return None;
            }
            *nodes += 1;
            let src_r = self.frame_r[step];
            for &cand in &self.cands[step] {
                if used_r[cand] {
                    continue;
                }
                let ok = (0..step).all(|prev| {
                    let d_src = neumaier_dot(
                        &self.prob.a_ineq[src_r * n..(src_r + 1) * n],
                        &self.prob.a_ineq[self.frame_r[prev] * n..(self.frame_r[prev] + 1) * n],
                    );
                    let d_img = neumaier_dot(
                        &self.prob.a_ineq[cand * n..(cand + 1) * n],
                        &self.prob.a_ineq[img_r[prev] * n..(img_r[prev] + 1) * n],
                    );
                    (d_img - d_src).abs() <= self.a_nrm2_tol
                });
                if !ok {
                    continue;
                }
                img_r[step] = cand;
                used_r[cand] = true;
                if let Some(elem) = self.dfs(step + 1, img_r, used_r, nodes) {
                    return Some(elem);
                }
                used_r[cand] = false;
            }
            None
        }
    }

    let ctx = RFrameCtx {
        prob,
        q_th,
        sc,
        frame_r,
        r_inv,
        cands: &cands,
        a_nrm2_tol,
    };
    let (mut img_r, mut used_r, mut nodes) = (vec![usize::MAX; n], vec![false; m], 0usize);
    ctx.dfs(0, &mut img_r, &mut used_r, &mut nodes)
}

// =================================================================================================
// Inequality Row Matching & Zero-Trust Verification (`4e-15 * row_scale`, no `max(1.0)` floor)
// =================================================================================================

fn match_ineq_rows(
    prob: &NormalizedProblem<'_>,
    perm_z: &[usize],
    sign_z: &[i8],
    perm_th: &[usize],
    sign_th: &[i8],
    sc: &ProblemScales,
    row_index: &HashMap<u64, Vec<usize>>,
) -> Option<Vec<usize>> {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let (a_tol, b_tol, bt_tol) = (
        1e-12 * sc.a_scale,
        1e-12 * sc.b_scale,
        1e-12 * sc.b_th_scale,
    );
    let a_nrm2_tol = 1e-10 * sc.a_scale * sc.a_scale * (n as f64);
    let bt_nrm2_tol = 1e-10 * sc.b_th_scale * sc.b_th_scale * (p as f64);

    let (mut perm_m, mut used) = (vec![usize::MAX; m], vec![false; m]);
    let (mut a_tmp, mut bt_tmp) = (vec![0.0f64; n], vec![0.0f64; p]);

    for r in 0..m {
        for j in 0..n {
            a_tmp[perm_z[j]] = (sign_z[j] as f64) * prob.a_ineq[r * n + j];
        }
        for t in 0..p {
            bt_tmp[perm_th[t]] = (sign_th[t] as f64) * prob.b_th_ineq[r * p + t];
        }
        let b_r = prob.b_ineq[r];

        let mut h = 0x1234_5678_9abc_def0u64;
        for &v in &a_tmp {
            h = mix64(h, quant(v, sc.a_scale) as u64);
        }
        h = mix64(h, quant(b_r, sc.b_scale) as u64);
        for &v in &bt_tmp {
            h = mix64(h, quant(v, sc.b_th_scale) as u64);
        }

        let row_matches = |cand: usize, used_ref: &[bool]| -> bool {
            !used_ref[cand]
                && (prob.b_ineq[cand] - b_r).abs() <= b_tol
                && (0..n).all(|j| (prob.a_ineq[cand * n + j] - a_tmp[j]).abs() <= a_tol)
                && (0..p).all(|t| (prob.b_th_ineq[cand * p + t] - bt_tmp[t]).abs() <= bt_tol)
        };

        let mut matched = row_index
            .get(&h)
            .and_then(|bkt| bkt.iter().copied().find(|&c| row_matches(c, &used)));
        if matched.is_none() {
            let (a_n2, bt_n2) = (sc.row_a_nrm2[r], sc.row_bt_nrm2[r]);
            matched = (0..m).find(|&cand| {
                !used[cand]
                    && (sc.row_a_nrm2[cand] - a_n2).abs() <= a_nrm2_tol
                    && (sc.row_bt_nrm2[cand] - bt_n2).abs() <= bt_nrm2_tol
                    && row_matches(cand, &used)
            });
        }
        let cand = matched?;
        perm_m[r] = cand;
        used[cand] = true;
    }
    Some(perm_m)
}

fn match_ineq_rows_orth(
    prob: &NormalizedProblem<'_>,
    q_z: &[f64],
    q_th: &[f64],
    sc: &ProblemScales,
) -> Option<Vec<usize>> {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let (a_tol, b_tol, bt_tol) = (
        1e-11 * sc.a_scale,
        1e-11 * sc.b_scale,
        1e-11 * sc.b_th_scale,
    );
    let (mut perm_m, mut used) = (vec![usize::MAX; m], vec![false; m]);
    let (mut a_tmp, mut bt_tmp) = (vec![0.0f64; n], vec![0.0f64; p]);

    for r in 0..m {
        let ar = &prob.a_ineq[r * n..(r + 1) * n];
        let btr = &prob.b_th_ineq[r * p..(r + 1) * p];
        for j in 0..n {
            a_tmp[j] = neumaier_dot(ar, &q_z[j * n..(j + 1) * n]);
        }
        for t in 0..p {
            bt_tmp[t] = neumaier_dot(btr, &q_th[t * p..(t + 1) * p]);
        }
        let b_r = prob.b_ineq[r];
        let cand = (0..m).find(|&c| {
            !used[c]
                && (prob.b_ineq[c] - b_r).abs() <= b_tol
                && (0..n).all(|j| (prob.a_ineq[c * n + j] - a_tmp[j]).abs() <= a_tol)
                && (0..p).all(|t| (prob.b_th_ineq[c * p + t] - bt_tmp[t]).abs() <= bt_tol)
        })?;
        perm_m[r] = cand;
        used[cand] = true;
    }
    Some(perm_m)
}

/// Verify invariance of `K_norm` (`A_th_norm theta <= b_th_norm`) to `<= 4e-15 * row_scale`
/// (zero `max(1.0)` floor!), returning `Some(max_rel_err)`.
fn verify_k_poly_invariance(
    prob: &NormalizedProblem<'_>,
    perm_th: &[usize],
    sign_th: &[i8],
) -> Option<f64> {
    let (k, p) = (prob.k_th_norm, prob.p_eff);
    if k == 0 {
        return Some(0.0);
    }
    verify_k_poly_rows(prob, |c, row_tmp| {
        for t in 0..p {
            row_tmp[perm_th[t]] = (sign_th[t] as f64) * prob.a_th_norm[c * p + t];
        }
    })
}

fn verify_k_poly_invariance_orth(prob: &NormalizedProblem<'_>, q_th: &[f64]) -> Option<f64> {
    let p = prob.p_eff;
    if prob.k_th_norm == 0 {
        return None;
    }
    verify_k_poly_rows(prob, |c, row_tmp| {
        let src = &prob.a_th_norm[c * p..(c + 1) * p];
        for t in 0..p {
            row_tmp[t] = neumaier_dot(src, &q_th[t * p..(t + 1) * p]);
        }
    })
}

fn verify_k_poly_rows(
    prob: &NormalizedProblem<'_>,
    mut map_row: impl FnMut(usize, &mut [f64]),
) -> Option<f64> {
    let (k, p) = (prob.k_th_norm, prob.p_eff);
    let k_row_scale = |row_idx: usize| -> f64 {
        (0..p).fold(prob.b_th_norm[row_idx].abs(), |s, t| {
            s.max(prob.a_th_norm[row_idx * p + t].abs())
        })
    };
    let (mut used, mut row_tmp, mut max_rel) = (vec![false; k], vec![0.0f64; p], 0.0f64);
    for c in 0..k {
        map_row(c, &mut row_tmp);
        let (bc, sc_c, mut found_rel) = (prob.b_th_norm[c], k_row_scale(c), None);
        for c2 in 0..k {
            if used[c2] {
                continue;
            }
            let sc = sc_c.max(k_row_scale(c2));
            let tol = 4e-15 * sc;
            let mut row_err = (prob.b_th_norm[c2] - bc).abs();
            if row_err > tol {
                continue;
            }
            let mut ok = true;
            for t in 0..p {
                let d = (prob.a_th_norm[c2 * p + t] - row_tmp[t]).abs();
                if d > tol {
                    ok = false;
                    break;
                }
                row_err = row_err.max(d);
            }
            if ok {
                used[c2] = true;
                found_rel = Some(if sc > 0.0 { row_err / sc } else { 0.0 });
                break;
            }
        }
        max_rel = max_rel.max(found_rel?);
    }
    Some(max_rel)
}

/// Condition-gated invariance tolerance (`1.6e-14` for well-conditioned problems absorbing
/// ~72-ULP DARE/condensing rounding while staying `> 6e5 x` tighter than `1e-8` micro-breaks,
/// tightening proportionally with `1 / cond_h` so `rel_tol * cond_h <= 1e-10 << 1e-9`; NO floor).
#[inline]
fn sym_rel_tol(prob: &NormalizedProblem<'_>) -> f64 {
    (1.6e-14_f64).min(1e-10 / prob.cond_h.max(1.0))
}

/// Zero-trust full matrix verification using condition-gated `sym_rel_tol(prob) * row_scale`
/// (NO `max(1.0)` floor!), returning `Some(measured_max_rel_err)` on pass.
fn verify_element(prob: &NormalizedProblem<'_>, g: &SymElement) -> Option<f64> {
    let (n, p, m) = (prob.n_red, prob.p_eff, prob.m_ineq);
    let rel_tol = sym_rel_tol(prob);
    if g.perm_z.len() != n || g.perm_th.len() != p || g.perm_m.len() != m {
        return None;
    }
    let is_bij = |perm: &[usize]| -> bool {
        let mut seen = vec![false; perm.len()];
        for &v in perm {
            if v >= perm.len() || seen[v] {
                return false;
            }
            seen[v] = true;
        }
        true
    };
    if !is_bij(&g.perm_m) {
        return None;
    }

    let h_row_scale =
        |row: usize| (0..n).fold(0.0f64, |acc, j| acc.max(prob.h_red[row * n + j].abs()));
    let ft_row_scale =
        |row: usize| (0..p).fold(0.0f64, |acc, t| acc.max(prob.f_th_red[row * p + t].abs()));
    let a_row_scale =
        |row: usize| (0..n).fold(0.0f64, |acc, j| acc.max(prob.a_ineq[row * n + j].abs()));
    let ineq_row_scale = |row: usize| {
        (0..p).fold(prob.b_ineq[row].abs().max(a_row_scale(row)), |s, t| {
            s.max(prob.b_th_ineq[row * p + t].abs())
        })
    };

    if let Some(ref o) = g.orth {
        let orth_z_err = orth_residual_max(&o.q_z, n);
        let orth_t_err = orth_residual_max(&o.q_th, p);
        if !orth_z_err.is_finite()
            || !orth_t_err.is_finite()
            || orth_z_err > 4e-15
            || orth_t_err > 4e-15
        {
            return None;
        }
        let mut max_rel = verify_k_poly_invariance_orth(prob, &o.q_th)?
            .max(orth_z_err)
            .max(orth_t_err);
        let mut check_diff = |diff: f64, sc: f64| -> bool {
            if !diff.is_finite() || diff > rel_tol * sc {
                return false;
            }
            if sc > 0.0 {
                max_rel = max_rel.max(diff / sc);
            }
            true
        };

        // Check `Q_z f == f` (row-wise scale so decoupled large blocks cannot mask breaks).
        for i in 0..n {
            let qrow = &o.q_z[i * n..(i + 1) * n];
            let qf_i = neumaier_dot(qrow, &prob.f_red);
            let f_row = (0..n).fold(prob.f_red[i].abs(), |a, k| {
                a.max(qrow[k].abs() * prob.f_red[k].abs())
            });
            let f_sc = if prob.rank_eq == 0 && prob.is_zero_theta_center {
                f_row
            } else {
                f_row.max(h_row_scale(i))
            };
            if !check_diff((qf_i - prob.f_red[i]).abs(), f_sc) {
                return None;
            }
        }
        // Check `Q_z H == H Q_z` with per-entry row/column scale `max(h_row(i), h_row(j))`.
        let qh = mat_mul(&o.q_z, &prob.h_red, n, n, n);
        let hq = mat_mul(&prob.h_red, &o.q_z, n, n, n);
        for i in 0..n {
            let hi = h_row_scale(i);
            for j in 0..n {
                if !check_diff(
                    (qh[i * n + j] - hq[i * n + j]).abs(),
                    hi.max(h_row_scale(j)),
                ) {
                    return None;
                }
            }
        }
        // Check `Q_z F_th == F_th Q_th` with row-wise scale `ft_row_scale(i)`.
        let qf = mat_mul(&o.q_z, &prob.f_th_red, n, n, p);
        let fq = mat_mul(&prob.f_th_red, &o.q_th, n, p, p);
        for i in 0..n {
            let ft_sc = ft_row_scale(i);
            for t in 0..p {
                if !check_diff((qf[i * p + t] - fq[i * p + t]).abs(), ft_sc) {
                    return None;
                }
            }
        }
        // Check inequality row mapping: `A_r Q_z^T == A_{nr}`, `b_r == b_{nr}`, `B_r Q_th^T == B_{nr}`.
        for r in 0..m {
            let nr = g.perm_m[r];
            let (a_sc, row_sc) = (
                a_row_scale(r).max(a_row_scale(nr)),
                ineq_row_scale(r).max(ineq_row_scale(nr)),
            );
            if !check_diff((prob.b_ineq[r] - prob.b_ineq[nr]).abs(), row_sc) {
                return None;
            }
            let ar = &prob.a_ineq[r * n..(r + 1) * n];
            for j in 0..n {
                let mapped = neumaier_dot(ar, &o.q_z[j * n..(j + 1) * n]);
                if !check_diff((mapped - prob.a_ineq[nr * n + j]).abs(), a_sc) {
                    return None;
                }
            }
            let btr = &prob.b_th_ineq[r * p..(r + 1) * p];
            for t in 0..p {
                let mapped = neumaier_dot(btr, &o.q_th[t * p..(t + 1) * p]);
                if !check_diff((mapped - prob.b_th_ineq[nr * p + t]).abs(), row_sc) {
                    return None;
                }
            }
        }
        return Some(max_rel);
    }

    if !is_bij(&g.perm_z) || !is_bij(&g.perm_th) {
        return None;
    }

    let mut max_rel = verify_k_poly_invariance(prob, &g.perm_th, &g.sign_th)?;
    let mut check_diff = |diff: f64, sc: f64| -> bool {
        if !diff.is_finite() || diff > rel_tol * sc {
            return false;
        }
        if sc > 0.0 {
            max_rel = max_rel.max(diff / sc);
        }
        true
    };

    for i in 0..n {
        let (ni, si) = (g.perm_z[i], g.sign_z[i] as f64);
        let h_sc = h_row_scale(i).max(h_row_scale(ni));
        let f_sc = if prob.rank_eq == 0 && prob.is_zero_theta_center {
            prob.f_red[i].abs().max(prob.f_red[ni].abs())
        } else {
            prob.f_red[i].abs().max(prob.f_red[ni].abs()).max(h_sc)
        };
        if !check_diff((si * prob.f_red[i] - prob.f_red[ni]).abs(), f_sc) {
            return None;
        }
        for j in 0..n {
            let (nj, sj) = (g.perm_z[j], g.sign_z[j] as f64);
            if !check_diff(
                (si * sj * prob.h_red[i * n + j] - prob.h_red[ni * n + nj]).abs(),
                h_sc,
            ) {
                return None;
            }
        }
        let ft_sc = ft_row_scale(i).max(ft_row_scale(ni));
        for t in 0..p {
            let (nt, st) = (g.perm_th[t], g.sign_th[t] as f64);
            if !check_diff(
                (si * st * prob.f_th_red[i * p + t] - prob.f_th_red[ni * p + nt]).abs(),
                ft_sc,
            ) {
                return None;
            }
        }
    }

    for r in 0..m {
        let nr = g.perm_m[r];
        let (a_sc, row_sc) = (
            a_row_scale(r).max(a_row_scale(nr)),
            ineq_row_scale(r).max(ineq_row_scale(nr)),
        );
        if !check_diff((prob.b_ineq[r] - prob.b_ineq[nr]).abs(), row_sc) {
            return None;
        }
        for j in 0..n {
            let (nj, sj) = (g.perm_z[j], g.sign_z[j] as f64);
            if !check_diff(
                (sj * prob.a_ineq[r * n + j] - prob.a_ineq[nr * n + nj]).abs(),
                a_sc,
            ) {
                return None;
            }
        }
        for t in 0..p {
            let (nt, st) = (g.perm_th[t], g.sign_th[t] as f64);
            if !check_diff(
                (st * prob.b_th_ineq[r * p + t] - prob.b_th_ineq[nr * p + nt]).abs(),
                row_sc,
            ) {
                return None;
            }
        }
    }
    Some(max_rel)
}

/// Close finite subgroup by BFS multiplying ONLY by the compact generator list (`1..5` generators
/// instead of all `|G|` elements), verifying every newly discovered element and enforcing strict
/// parameter-space faithfulness (`same_q_theta` rejected unless `approx_eq`).
fn try_close_subgroup(
    prob: &NormalizedProblem<'_>,
    cur_group: &[SymElement],
    cur_gens: &[SymElement],
    cand_gen: &SymElement,
    max_order: usize,
) -> Option<Vec<SymElement>> {
    let mut elems = cur_group.to_vec();
    if !elems.iter().any(|e| e.approx_eq(cand_gen)) {
        if elems.iter().any(|e| e.same_q_theta(cand_gen)) {
            return None;
        }
        elems.push(cand_gen.clone());
    }
    if elems.len() > max_order {
        return None;
    }
    let mut gens = Vec::with_capacity(cur_gens.len() + 1);
    gens.push(cand_gen.clone());
    gens.extend(cur_gens.iter().cloned());
    let mut head = 0usize;
    while head < elems.len() {
        let cur = elems[head].clone();
        head += 1;
        for g in &gens {
            for mut prod in [cur.compose(g), g.compose(&cur)] {
                if !elems.iter().any(|e| e.approx_eq(&prod)) {
                    if elems.len() + 1 > max_order || elems.iter().any(|e| e.same_q_theta(&prod)) {
                        return None;
                    }
                    prod.max_rel_err = verify_element(prob, &prod)?;
                    elems.push(prod);
                }
            }
        }
    }
    Some(elems)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::solve_with_settings_prof;
    use empqp_core::types::{MpqpRaw, SolveSettings, SolveStatus};
    use empqp_online::{EvalStatus, ExplicitEvaluator, OnlineSolver};

    fn close_orth_group(
        gens: &[(Vec<f64>, Vec<f64>)],
        n: usize,
        p: usize,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let mut id_z = vec![0.0; n * n];
        for i in 0..n {
            id_z[i * n + i] = 1.0;
        }
        let mut id_th = vec![0.0; p * p];
        for t in 0..p {
            id_th[t * p + t] = 1.0;
        }
        let mut elems = vec![(id_z, id_th)];
        let mut head = 0usize;
        while head < elems.len() {
            let (cz, ct) = elems[head].clone();
            head += 1;
            for (gz, gt) in gens {
                let nz = mat_mul(&cz, gz, n, n, n);
                let nt = mat_mul(&ct, gt, p, p, p);
                if !elems.iter().any(|(ez, et)| {
                    ez.iter().zip(&nz).all(|(&a, &b)| (a - b).abs() < 1e-8)
                        && et.iter().zip(&nt).all(|(&a, &b)| (a - b).abs() < 1e-8)
                }) {
                    elems.push((nz, nt));
                }
            }
        }
        elems
    }

    fn orbit_rows(
        elems: &[(Vec<f64>, Vec<f64>)],
        seeds: &[(&[f64], f64, &[f64])],
        n: usize,
        p: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut a_out, mut b_out, mut bt_out): (Vec<f64>, Vec<f64>, Vec<f64>) =
            (Vec::new(), Vec::new(), Vec::new());
        for &(a0, b0, bt0) in seeds {
            for (gz, gt) in elems {
                let mut ai = vec![0.0; n];
                for j in 0..n {
                    for k in 0..n {
                        ai[j] = fmadd(a0[k], gz[k * n + j], ai[j]);
                    }
                }
                let mut bi = vec![0.0; p];
                for j in 0..p {
                    for k in 0..p {
                        bi[j] = fmadd(bt0[k], gt[k * p + j], bi[j]);
                    }
                }
                let m_cur = b_out.len();
                let dup = (0..m_cur).any(|r| {
                    (b_out[r] - b0).abs() <= 1e-8
                        && (0..n).all(|j| (a_out[r * n + j] - ai[j]).abs() <= 1e-8)
                        && (0..p).all(|j| (bt_out[r * p + j] - bi[j]).abs() <= 1e-8)
                });
                if !dup {
                    a_out.extend_from_slice(&ai);
                    b_out.push(b0);
                    bt_out.extend_from_slice(&bi);
                }
            }
        }
        (a_out, b_out, bt_out)
    }

    fn verify_and_compare_online(label: &str, raw: &MpqpRaw, expected_order: usize) {
        let prob = NormalizedProblem::from_raw(raw).unwrap();
        let sym = SymmetryGroup::detect(&prob);
        let got_order = sym.as_ref().map_or(1, SymmetryGroup::order);
        assert_eq!(
            got_order, expected_order,
            "{label}: symmetry order mismatch"
        );

        let mut s = SolveSettings::with_min_radius(1e-6);
        s.threads = 1;
        let (sol, ps, _) = solve_with_settings_prof(raw, &s);
        assert_eq!(sol.status, SolveStatus::Solved, "{label}: 1T solve failed");
        assert_eq!(ps.presolve.sym_order, expected_order);
        assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
        assert_eq!(sol.diagnostics.inward_probes, 0);

        let rep = empqp_verify::verify_solution(raw, &sol);
        assert!(
            rep.passed && rep.true_gaps == 0 && rep.overlap_errors == 0 && rep.kkt_failures == 0,
            "{label}: verify failed: {:?}",
            rep.fail_reasons
        );

        // Also check 4T parity for higher-order symmetry groups.
        let mut s4 = s.clone();
        s4.threads = 4;
        let (sol4, ps4, _) = solve_with_settings_prof(raw, &s4);
        assert_eq!(sol4.status, SolveStatus::Solved, "{label}: 4T solve failed");
        assert_eq!(ps4.presolve.sym_order, expected_order);
        assert_eq!(sol4.n_regions, sol.n_regions, "{label}: 4T vs 1T n_cr");

        // Spot-check online optimality on centers of first 30 regions.
        let online = OnlineSolver::from_raw(raw).unwrap();
        let eval = ExplicitEvaluator::new(sol);
        for r in 0..eval.solution().n_regions.min(30) {
            let th = eval.solution().region_cheb_center(r).to_vec();
            let ev = eval.evaluate(&th);
            assert_eq!(ev.status, EvalStatus::HitExplicit, "{label}: hit at r={r}");
            let on = online.solve_at(&th);
            for j in 0..raw.n {
                assert!(
                    (ev.z[j] - on.z[j]).abs() < 1e-8,
                    "{label}: primal mismatch r={r} j={j}"
                );
            }
        }
    }

    #[test]
    fn test_exotic_a4_c5_b3_and_microbreak_rejection() {
        // 1) Tetrahedral A_4 (order 12) + microbreak twin H[0,1] = 1e-7 (order 1).
        let g1 = vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let g2 = vec![1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0];
        let elems_a4 = close_orth_group(&[(g1.clone(), g1), (g2.clone(), g2)], 3, 3);
        assert_eq!(elems_a4.len(), 12);
        let nrm_c = (0.22_f64 * 0.22 + 0.56 * 0.56 + 0.80 * 0.80).sqrt();
        let vc = [0.22 / nrm_c, 0.56 / nrm_c, 0.80 / nrm_c];
        let vt = [
            1.0 / 3.0_f64.sqrt(),
            1.0 / 3.0_f64.sqrt(),
            1.0 / 3.0_f64.sqrt(),
        ];
        let bc = [0.15 * vc[0], 0.15 * vc[1], 0.15 * vc[2]];
        let bt = [-0.10 * vt[0], -0.10 * vt[1], -0.10 * vt[2]];
        let (a, b, b_th) = orbit_rows(&elems_a4, &[(&vc, 1.15, &bc), (&vt, 1.05, &bt)], 3, 3);
        let m = b.len();
        assert_eq!(m, 16);
        let raw_a4 = MpqpRaw {
            n: 3,
            m,
            p: 3,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            f: vec![0.0; 3],
            f_th: vec![-4.5, 0.0, 0.0, 0.0, -4.5, 0.0, 0.0, 0.0, -4.5],
            a,
            b,
            b_th,
            thmin: vec![-1.0; 3],
            thmax: vec![1.0; 3],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        verify_and_compare_online("A4_exact", &raw_a4, 12);

        // Perturbing H[0,1] = 1e-7 breaks A_4 (order 12) down to its exact residual Z_2 subgroup {I, diag(-1,-1,1)}.
        let mut raw_a4_brk_z2 = raw_a4.clone();
        raw_a4_brk_z2.h[1] = 1e-7;
        raw_a4_brk_z2.h[3] = 1e-7;
        verify_and_compare_online("A4_microbreak_H01_exact_Z2", &raw_a4_brk_z2, 2);

        // Perturbing both H[0,1] = 1e-7 and H[0,2] = 2e-7 breaks every non-trivial element of A_4 -> order 1.
        let mut raw_a4_brk = raw_a4_brk_z2;
        raw_a4_brk.h[2] = 2e-7;
        raw_a4_brk.h[6] = 2e-7;
        verify_and_compare_online("A4_microbreak_H_full", &raw_a4_brk, 1);

        // 2) Chiral cyclic C_5 (order 5) + f[0] += 1e-8 microbreak (order 1).
        let mut p5 = vec![0.0; 25];
        for i in 0..5 {
            p5[((i + 1) % 5) * 5 + i] = 1.0;
        }
        let elems_c5 = close_orth_group(&[(p5.clone(), p5)], 5, 5);
        assert_eq!(elems_c5.len(), 5);
        let c_row = [3.0, 0.55, -0.15, -0.15, 0.55];
        let mut h5 = vec![0.0; 25];
        let f_row = [-6.2, -1.4, 0.45, 0.0, 0.0];
        let mut fth5 = vec![0.0; 25];
        for i in 0..5 {
            for j in 0..5 {
                h5[i * 5 + j] = c_row[(i + 5 - j) % 5];
                fth5[i * 5 + j] = f_row[(j + 5 - i) % 5];
            }
        }
        let a1_n = (1.0_f64 + 0.45 * 0.45 + 0.18 * 0.18).sqrt();
        let a1 = [1.0 / a1_n, 0.45 / a1_n, -0.18 / a1_n, 0.0, 0.0];
        let b1 = [0.12, -0.05, 0.0, 0.0, 0.0];
        let (a5, b5, bt5) = orbit_rows(&elems_c5, &[(&a1, 1.1, &b1)], 5, 5);
        let raw_c5 = MpqpRaw {
            n: 5,
            m: b5.len(),
            p: 5,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: h5,
            f: vec![0.15; 5],
            f_th: fth5,
            a: a5,
            b: b5,
            b_th: bt5,
            thmin: vec![-1.0; 5],
            thmax: vec![1.0; 5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        verify_and_compare_online("C5_exact", &raw_c5, 5);

        let mut raw_c5_brk = raw_c5.clone();
        raw_c5_brk.f[0] += 1e-8;
        verify_and_compare_online("C5_microbreak_f", &raw_c5_brk, 1);
    }

    #[test]
    fn test_orthogonal_d6_hex_and_box_redundancy_guard() {
        let rot60 = |ang: f64| vec![ang.cos(), -ang.sin(), ang.sin(), ang.cos()];
        let r6 = rot60(std::f64::consts::PI / 3.0);
        let s2 = vec![1.0, 0.0, 0.0, -1.0];
        let kron2 = |m: &[f64]| {
            vec![
                m[0], m[1], 0.0, 0.0, m[2], m[3], 0.0, 0.0, 0.0, 0.0, m[0], m[1], 0.0, 0.0, m[2],
                m[3],
            ]
        };
        let elems_d6 = close_orth_group(&[(kron2(&r6), r6), (kron2(&s2), s2)], 4, 2);
        assert_eq!(elems_d6.len(), 12);

        let mut ath = vec![0.0; 2 * 6];
        for k in 0..6 {
            let ang = (k as f64) * (std::f64::consts::PI / 3.0);
            ath[k] = ang.cos();
            ath[6 + k] = ang.sin();
        }
        let bth = vec![1.15; 6];
        let a_nrm = (1.0_f64 + 0.25 * 0.25 + 0.45 * 0.45 + 0.15 * 0.15).sqrt();
        let a_seed = [1.0 / a_nrm, 0.25 / a_nrm, 0.45 / a_nrm, -0.15 / a_nrm];
        let b_seed = [0.14, 0.05];
        let (a, b, b_th) = orbit_rows(&elems_d6, &[(&a_seed, 1.1, &b_seed)], 4, 2);
        assert_eq!(b.len(), 12);

        let raw_d6 = MpqpRaw {
            n: 4,
            m: 12,
            p: 2,
            k_th: 6,
            n_eq: 0,
            flags: 1,
            h: vec![
                2.0, 0.0, 0.6, 0.0, 0.0, 2.0, 0.0, 0.6, 0.6, 0.0, 1.5, 0.0, 0.0, 0.6, 0.0, 1.5,
            ],
            f: vec![0.0; 4],
            f_th: vec![-4.2, 0.0, 0.0, -4.2, -2.4, 0.0, 0.0, -2.4],
            a,
            b,
            b_th,
            thmin: vec![-1.5, -1.5],
            thmax: vec![1.5, 1.5],
            ath,
            bth,
            eq: Vec::new(),
            meta_json: String::new(),
        };
        verify_and_compare_online("D6_hex_exact", &raw_d6, 12);

        // Micro-broken Ath (1e-7 rad tilt) must reject D_6 completely.
        let mut raw_d6_brk = raw_d6.clone();
        let tilt = 1e-7_f64;
        raw_d6_brk.ath[0] = tilt.cos();
        raw_d6_brk.ath[6] = tilt.sin();
        verify_and_compare_online("D6_microbreak_Ath", &raw_d6_brk, 1);

        // Box-redundancy soundness guard: shrink box to `[-1.2, 1.2]^2` so the hexagon corners
        // (radius `1.15 / cos(30 deg) = 1.328 > 1.2`) are clipped by the square box.
        // 60-degree rotations NO LONGER preserve `K_norm`; only the signed-perm `Z_2 x Z_2` (order 4) survives!
        let mut raw_d6_clipped = raw_d6.clone();
        raw_d6_clipped.thmin = vec![-1.2, -1.2];
        raw_d6_clipped.thmax = vec![1.2, 1.2];
        verify_and_compare_online("D6_clipped_by_box", &raw_d6_clipped, 4);
    }

    #[test]
    fn test_nonfaithful_pure_z_primal_degen_rejected_and_verified() {
        // Pure decision-space swap `z_0 <-> z_1` fixing `theta` (`Q_theta == I_2`) on a strictly
        // convex primal-degenerate mpQP (at `z = (0.5, 0.5)`, all 3 inequalities bind together).
        // Non-faithful theta actions must be rejected so distinct primal-degenerate active sets
        // covering the same theta-polytope never emit overlapping regions.
        let raw = MpqpRaw {
            n: 2,
            m: 3,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 1,
            h: vec![2.0, 0.0, 0.0, 2.0],
            f: vec![0.0, 0.0],
            f_th: vec![-2.0, -1.0, -2.0, -1.0],
            a: vec![1.0, 0.2, 0.2, 1.0, 1.0, 1.0],
            b: vec![0.6, 0.6, 1.0],
            b_th: vec![0.0; 6],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let prob = NormalizedProblem::from_raw(&raw).unwrap();
        assert!(
            SymmetryGroup::detect(&prob).is_none(),
            "non-faithful pure-z symmetry must be rejected"
        );
        verify_and_compare_online("nonfaithful_pure_z_primal_degen", &raw, 1);
    }

    #[test]
    fn test_orth_rowwise_scale_rejects_decoupled_1e8_masked_d6_break() {
        // Construct D_6 block (4 vars, 2 params) + decoupled 5th variable `z_4` (`H_{44}` scaled up),
        // with asymmetric box bounds on `z_4` (`z_4 <= 1.0`, `-z_4 <= 2.0`) so `Q_z[4,4] = +1` is
        // uniquely forced while keeping exact faithful D_6 (order 12) when unperturbed.
        let c6 = 0.5_f64;
        let s6 = (3.0_f64).sqrt() * 0.5;
        let r6 = vec![c6, -s6, s6, c6];
        let s2 = vec![1.0, 0.0, 0.0, -1.0];
        let kron2 = |m: &[f64]| -> Vec<f64> {
            vec![
                m[0], m[1], 0.0, 0.0, m[2], m[3], 0.0, 0.0, 0.0, 0.0, m[0], m[1], 0.0, 0.0, m[2],
                m[3],
            ]
        };
        let elems_d6 = close_orth_group(&[(kron2(&r6), r6), (kron2(&s2), s2)], 4, 2);
        let mut ath = vec![0.0; 12];
        for k in 0..6 {
            let ang = (k as f64) * (std::f64::consts::PI / 3.0);
            ath[k] = ang.cos();
            ath[6 + k] = ang.sin();
        }
        let a_nrm = (1.0_f64 + 0.25 * 0.25 + 0.45 * 0.45 + 0.15 * 0.15).sqrt();
        let a_seed = [1.0 / a_nrm, 0.25 / a_nrm, 0.45 / a_nrm, -0.15 / a_nrm];
        let b_seed = [0.14, 0.05];
        let (a4, b4, bt4) = orbit_rows(&elems_d6, &[(&a_seed, 1.1, &b_seed)], 4, 2);

        let build_d6_plus_z4 = |h44: f64, h01_break: f64| -> MpqpRaw {
            let mut h = vec![0.0; 25];
            let h4 = [
                4.0, 0.0, 1.2, 0.0, 0.0, 4.0, 0.0, 1.2, 1.2, 0.0, 3.0, 0.0, 0.0, 1.2, 0.0, 3.0,
            ];
            for i in 0..4 {
                for j in 0..4 {
                    h[i * 5 + j] = h4[i * 4 + j];
                }
            }
            h[4 * 5 + 4] = h44;
            h[1] = h01_break;
            h[5] = h01_break;

            let mut a = Vec::with_capacity(14 * 5);
            for r in 0..12 {
                a.extend_from_slice(&a4[r * 4..(r + 1) * 4]);
                a.push(0.0);
            }
            a.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 1.0]);
            a.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, -1.0]);
            let mut b = b4.clone();
            b.extend_from_slice(&[1.0, 2.0]);
            let mut b_th = bt4.clone();
            b_th.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);

            MpqpRaw {
                n: 5,
                m: 14,
                p: 2,
                k_th: 6,
                n_eq: 0,
                flags: 1,
                h,
                f: vec![0.0; 5],
                f_th: vec![-4.2, 0.0, 0.0, -4.2, -2.4, 0.0, 0.0, -2.4, 0.0, 0.0],
                a,
                b,
                b_th,
                thmin: vec![-1.5, -1.5],
                thmax: vec![1.5, 1.5],
                ath: ath.clone(),
                bth: vec![1.15; 6],
                eq: Vec::new(),
                meta_json: String::new(),
            }
        };

        // 1) Baseline unperturbed (`H_{44} = 4.0`) genuinely has exact faithful D_6 (order 12).
        let raw_exact = build_d6_plus_z4(4.0, 0.0);
        verify_and_compare_online("P1_d6_plus_z4_exact", &raw_exact, 12);

        // 2) Decoupled `H_{44} = 1e8` (`cond_h <= 1e8`, so detection runs rather than short-circuiting)
        //    + `3e-7` break on D_6 block: `sym_rel_tol = 1e-10 / cond_h` tightens below `~4e-16`
        //    and row-wise scaling rejects D_6 (order 1; `verify_solution` PASS).
        let raw_1e8 = build_d6_plus_z4(1e8, 3e-7);
        let prob_1e8 = NormalizedProblem::from_raw(&raw_1e8).unwrap();
        assert!(
            prob_1e8.cond_h <= 1e8,
            "test must exercise verify_element, cond_h={}",
            prob_1e8.cond_h
        );
        let sym_1e8 = SymmetryGroup::detect(&prob_1e8);
        let ord_1e8 = sym_1e8.as_ref().map_or(1, SymmetryGroup::order);
        assert!(
            ord_1e8 < 12,
            "D_6 must be rejected under 3e-7 break + H44=1e8, got order {ord_1e8}"
        );
        verify_and_compare_online("P1_d6_decoupled_1e8_break_3e-7", &raw_1e8, 1);

        // 3) Moderate `H_{44} = 1e4` (`cond_h < 6250`, so `sym_rel_tol` stays at its `1.6e-14` ceiling)
        //    + `1e-11` break (`< 1.6e-14 * 1e4 = 1.6e-10` under global `h_max`): proves row-wise
        //    scaling independently rejects D_6 while preserving exact `diag(-I_4, +1)` (order 2)!
        let raw_1e4 = build_d6_plus_z4(1e4, 1e-11);
        let prob_1e4 = NormalizedProblem::from_raw(&raw_1e4).unwrap();
        assert!(
            prob_1e4.cond_h < 6250.0,
            "raw_1e4 must hit sym_rel_tol ceiling, cond_h={}",
            prob_1e4.cond_h
        );
        verify_and_compare_online("P1_d6_decoupled_1e4_break_1e-11", &raw_1e4, 2);
    }
}
