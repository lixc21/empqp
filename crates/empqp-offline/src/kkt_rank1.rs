//! Depth-1 rank-1 Cholesky updates, Givens downdates, and primal-sign / Farkas exchange screening.
//!
//! # Architectural Boundary
//! Maintains [`ParentFactorCache`], refreshed from Tier-1 Gram Cholesky factorizations (with bounded
//! `gen <= 6` rank-1 border reuse on well-conditioned active sets under `(1 + gen)` Higham error scaling
//! before resetting to `gen = 0`), enabling zero-allocation rank-1 updates, Givens downdates, 1-exchange
//! factorizations, and 0-LP Steinitz/Farkas drop pruning across inactive facets.
//!
//! # Primary Types & Entry Points
//! - [`ParentFactorCache`], [`Rank1WsOutcome`], & [`InactiveAddScreen`]: Cached parent Cholesky state and outcomes.
//! - [`try_rank1_from_parent_ws`], [`screen_inactive_add_for_parent`], & [`prune_dominated_drops_by_ratio`]:
//!   Rank-1 child factorization and 1-exchange partner screening.

use empqp_core::cpu::{fmadd, fmadd_f32};
use empqp_core::linalg::{inv_l_fro2, neumaier_dot};
use empqp_core::problem::NormalizedProblem;
use empqp_core::types::ActiveSetKey;

use crate::kkt::{
    factor_and_solve_tier1_gram, factor_tier1_gram_only, KktWorkspace, Tier1TriFactor,
};
use crate::kkt_mgs_qr::{verify_and_record_unwhitened_circuit, CompactCircuit, LicqCircuitEntry};

#[derive(Clone, Debug, Default)]
struct DowndateBaseCache {
    valid: bool,
    epoch: u64,
    drop_pos: usize,
    active_ineq: Vec<usize>,
    l_base: Vec<f64>,
    f_lam_tilde: Vec<f64>,
    g_lam_tilde: Vec<f64>,
    min_d: f64,
    max_d: f64,
    inv_r_fro2: f64,
}

#[derive(Copy, Clone, Debug, Default)]
enum LastChildFactor {
    #[default]
    None,
    UnitSingle,
    DropOnly,
    AddParent {
        delta: f64,
    },
    AddDowndated {
        delta: f64,
    },
}

#[derive(Clone, Debug)]
pub struct ParentFactorCache {
    pub valid: bool,
    pub gen: u8,
    pub factor_is_upper: bool,
    pub parent_key: ActiveSetKey,
    pub active_ineq: Vec<usize>,
    pub l_a: Vec<f64>,
    pub f_lam_tilde: Vec<f64>,
    pub g_lam_tilde: Vec<f64>,
    pub min_d: f64,
    pub max_d: f64,
    pub inv_r_fro2: f64,
    pub p_eff: usize,
    last_child: LastChildFactor,
    last_child_mat_len: usize,
    downdate_pool: Vec<DowndateBaseCache>,
    downdate_epoch: u64,
    last_downdate_slot: usize,
    work_c: Vec<f64>,
    work_v: Vec<f64>,
    work_u: Vec<f64>,
    work_h: Vec<f64>,
    work_mat: Vec<f64>,
    work_row: Vec<f64>,
}

/// Unified conditioning and generation policy for Tier-1 factor caching and rank-1 reuse.
pub(crate) struct FactorReusePolicy;

impl FactorReusePolicy {
    pub(crate) const MIN_DIAG: f64 = 1e-4;
    pub(crate) const MIN_DIAG_MGS: f64 = 1e-5;
    pub(crate) const MAX_INV_R_FRO2_MGS: f64 = 1e10;
    pub(crate) const MAX_COND_LH: f64 = 1e4;
    pub(crate) const MAX_RANK1_GEN: u8 = 6;

    /// Dimensionless Cholesky `||R^{-1}||_F^2` ceiling scaled inversely with effective whitening condition number.
    #[inline]
    pub(crate) fn max_chol_inv_r_fro2(eff_cond_lh: f64) -> f64 {
        (1e7 / eff_cond_lh.max(1.0)).max(1e5)
    }

    /// Whether a fresh (`gen == 0`) Cholesky or MGS-QR factor is well-conditioned enough to cache.
    #[inline]
    pub(crate) fn can_cache_fresh(
        is_upper: bool,
        min_d: f64,
        inv_r_fro2: f64,
        eff_cond_lh: f64,
        cond_l_h: f64,
    ) -> bool {
        if !min_d.is_finite()
            || !inv_r_fro2.is_finite()
            || inv_r_fro2 < 0.0
            || !eff_cond_lh.is_finite()
            || !cond_l_h.is_finite()
            || cond_l_h > Self::MAX_COND_LH
        {
            return false;
        }
        if is_upper {
            min_d >= Self::MIN_DIAG_MGS && inv_r_fro2 <= Self::MAX_INV_R_FRO2_MGS
        } else {
            min_d >= Self::MIN_DIAG && inv_r_fro2 <= Self::max_chol_inv_r_fro2(eff_cond_lh)
        }
    }

    /// Whether a rank-1 updated child factor may be exported as a parent factor for grandchildren.
    ///
    /// Tightens diagonal, Frobenius, and amplification limits monotonically with generation count
    /// so every export site enforces one consistent drift budget, gated by the dimensionless
    /// certified whitening error constant `c_w_eff`.
    #[inline]
    pub(crate) fn can_export_rank1_child(
        gen: u8,
        min_d: f64,
        inv_r_fro2: f64,
        amp: f64,
        amp_dual: f64,
        c_w_eff: f64,
    ) -> bool {
        if gen == 0 || gen > Self::MAX_RANK1_GEN {
            return false;
        }
        if !min_d.is_finite()
            || !inv_r_fro2.is_finite()
            || !amp.is_finite()
            || !amp_dual.is_finite()
            || !c_w_eff.is_finite()
        {
            return false;
        }
        let gen_f = gen as f64;
        let min_d_req = (1e-2 * gen_f).min(5e-2);
        let max_fro2 = (1e4 / (gen_f * gen_f)).max(100.0);
        let max_amp = 1e-10 / gen_f;
        let max_amp_dual = 1e-9 / gen_f;
        min_d >= min_d_req
            && inv_r_fro2 <= max_fro2
            && c_w_eff <= 1e-11
            && amp <= max_amp
            && amp_dual <= max_amp_dual
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refresh_with_gen_check(
    is_upper: bool,
    k: usize,
    min_d: f64,
    inv_r_fro2: f64,
    eff_cond_lh: f64,
    cond_l_h: f64,
    gen: u8,
) -> bool {
    k > 0
        && gen <= FactorReusePolicy::MAX_RANK1_GEN
        && FactorReusePolicy::can_cache_fresh(is_upper, min_d, inv_r_fro2, eff_cond_lh, cond_l_h)
}

impl ParentFactorCache {
    pub fn new() -> Self {
        Self {
            valid: false,
            gen: 0,
            factor_is_upper: false,
            parent_key: ActiveSetKey::empty(0),
            active_ineq: Vec::new(),
            l_a: Vec::new(),
            f_lam_tilde: Vec::new(),
            g_lam_tilde: Vec::new(),
            min_d: 0.0,
            max_d: 0.0,
            inv_r_fro2: 0.0,
            p_eff: 0,
            last_child: LastChildFactor::None,
            last_child_mat_len: 0,
            downdate_pool: Vec::new(),
            downdate_epoch: 1,
            last_downdate_slot: usize::MAX,
            work_c: Vec::new(),
            work_v: Vec::new(),
            work_u: Vec::new(),
            work_h: Vec::new(),
            work_mat: Vec::new(),
            work_row: Vec::new(),
        }
    }

    #[inline]
    fn bump_downdate_epoch(&mut self) {
        self.downdate_epoch = self.downdate_epoch.wrapping_add(1);
        if self.downdate_epoch == 0 {
            for slot in &mut self.downdate_pool {
                slot.valid = false;
                slot.epoch = 0;
            }
            self.downdate_epoch = 1;
        }
        self.last_downdate_slot = usize::MAX;
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        let pool_bytes: usize = self
            .downdate_pool
            .iter()
            .map(|d| {
                d.active_ineq.capacity() * std::mem::size_of::<usize>()
                    + (d.l_base.capacity() + d.f_lam_tilde.capacity() + d.g_lam_tilde.capacity())
                        * std::mem::size_of::<f64>()
            })
            .sum();
        self.downdate_pool.capacity() * std::mem::size_of::<DowndateBaseCache>()
            + pool_bytes
            + self.active_ineq.capacity() * std::mem::size_of::<usize>()
            + (self.l_a.capacity()
                + self.f_lam_tilde.capacity()
                + self.g_lam_tilde.capacity()
                + self.work_c.capacity()
                + self.work_v.capacity()
                + self.work_u.capacity()
                + self.work_h.capacity()
                + self.work_mat.capacity()
                + self.work_row.capacity())
                * std::mem::size_of::<f64>()
    }

    pub(crate) fn evict_optional(&mut self) {
        self.downdate_pool.clear();
        self.downdate_pool.shrink_to_fit();
        self.bump_downdate_epoch();
        if matches!(
            self.last_child,
            LastChildFactor::DropOnly | LastChildFactor::AddDowndated { .. }
        ) {
            self.last_child = LastChildFactor::None;
            self.last_child_mat_len = 0;
        }
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
        self.gen = 0;
        self.factor_is_upper = false;
        self.last_child = LastChildFactor::None;
        self.last_child_mat_len = 0;
        self.bump_downdate_epoch();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refresh(
        &mut self,
        key: &ActiveSetKey,
        active_ineq: &[usize],
        factor: Tier1TriFactor<'_>,
        f_lam_tilde: &[f64],
        g_lam_tilde: &[f64],
        min_d: f64,
        max_d: f64,
        inv_r_fro2: f64,
        p_eff: usize,
        eff_cond_lh: f64,
        cond_l_h: f64,
    ) {
        self.refresh_with_gen(
            key,
            active_ineq,
            factor,
            f_lam_tilde,
            g_lam_tilde,
            min_d,
            max_d,
            inv_r_fro2,
            p_eff,
            eff_cond_lh,
            cond_l_h,
            0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refresh_with_gen(
        &mut self,
        key: &ActiveSetKey,
        active_ineq: &[usize],
        factor: Tier1TriFactor<'_>,
        f_lam_tilde: &[f64],
        g_lam_tilde: &[f64],
        min_d: f64,
        max_d: f64,
        inv_r_fro2: f64,
        p_eff: usize,
        eff_cond_lh: f64,
        cond_l_h: f64,
        gen: u8,
    ) {
        self.bump_downdate_epoch();
        self.last_child = LastChildFactor::None;
        self.last_child_mat_len = 0;
        let (is_upper, tri_slice, eff_gen) = match factor {
            Tier1TriFactor::Cholesky(s) => (false, s, gen),
            Tier1TriFactor::MgsQr(s) => (true, s, 0),
        };
        let k = active_ineq.len();
        if !refresh_with_gen_check(
            is_upper,
            k,
            min_d,
            inv_r_fro2,
            eff_cond_lh,
            cond_l_h,
            eff_gen,
        ) || tri_slice.len() < k * k
        {
            self.valid = false;
            self.gen = 0;
            self.factor_is_upper = false;
            return;
        }
        self.parent_key = key.clone();
        self.active_ineq.clear();
        self.active_ineq.extend_from_slice(active_ineq);
        self.l_a.clear();
        self.l_a.extend_from_slice(&tri_slice[..k * k]);
        self.factor_is_upper = is_upper;
        self.f_lam_tilde.clear();
        self.f_lam_tilde
            .extend_from_slice(&f_lam_tilde[..k * p_eff]);
        self.g_lam_tilde.clear();
        self.g_lam_tilde.extend_from_slice(&g_lam_tilde[..k]);
        self.min_d = min_d;
        self.max_d = max_d;
        self.inv_r_fro2 = inv_r_fro2;
        self.p_eff = p_eff;
        self.gen = eff_gen;
        self.valid = true;
    }

    /// Solve `G_A * out = rhs` using the cached lower Cholesky (`L L^T`) or upper MGS-QR (`R^T R`) factor.
    #[inline]
    pub(crate) fn solve_gram(&self, rhs: &[f64], tmp: &mut [f64], out: &mut [f64]) {
        let k = self.active_ineq.len();
        if self.factor_is_upper {
            solve_lower_rt(&self.l_a, k, rhs, tmp);
            solve_upper_r(&self.l_a, k, tmp, out);
        } else {
            solve_lower(&self.l_a, k, rhs, tmp);
            solve_upper_lt(&self.l_a, k, tmp, out);
        }
    }

    #[inline]
    pub(crate) fn export_last_child_l_a(&self, out_l_a: &mut Vec<f64>) -> bool {
        if self.gen >= FactorReusePolicy::MAX_RANK1_GEN || self.factor_is_upper {
            return false;
        }
        self.export_last_child_l_a_unbounded(out_l_a)
    }

    /// Append the last rank-1 child lower-triangular `L_A` factor directly onto `out_l_a`
    /// without clearing existing contents or allocating a temporary `Vec`.
    #[inline]
    pub(crate) fn append_last_child_l_a(&self, out_l_a: &mut Vec<f64>) -> bool {
        if !self.valid || self.factor_is_upper || self.gen >= FactorReusePolicy::MAX_RANK1_GEN {
            return false;
        }
        let epoch = self.downdate_epoch;
        let downdate = self
            .downdate_pool
            .get(self.last_downdate_slot)
            .filter(|d| d.valid && d.epoch == epoch);
        append_last_child_l_a_into(
            self.last_child,
            &self.l_a,
            self.active_ineq.len(),
            downdate,
            &self.work_v,
            out_l_a,
        )
    }

    /// Materialize the last rank-1 child lower-triangular `L_A` factor into `self.work_mat` once.
    pub(crate) fn ensure_last_child_l_a(&mut self) -> bool {
        if !self.valid || self.factor_is_upper {
            return false;
        }
        if self.last_child_mat_len > 0 {
            return true;
        }
        let epoch = self.downdate_epoch;
        let downdate = self
            .downdate_pool
            .get(self.last_downdate_slot)
            .filter(|d| d.valid && d.epoch == epoch);
        let ok = write_last_child_l_a(
            self.last_child,
            &self.l_a,
            self.active_ineq.len(),
            downdate,
            &self.work_v,
            &mut self.work_mat,
        );
        if ok {
            self.last_child_mat_len = self.work_mat.len();
        }
        ok
    }

    #[inline]
    pub(crate) fn last_child_l_a(&self, k: usize) -> Option<&[f64]> {
        let want = k * k;
        (want > 0 && self.last_child_mat_len == want && self.work_mat.len() >= want)
            .then(|| &self.work_mat[..want])
    }

    pub(crate) fn export_last_child_l_a_unbounded(&self, out_l_a: &mut Vec<f64>) -> bool {
        let epoch = self.downdate_epoch;
        let downdate = self
            .downdate_pool
            .get(self.last_downdate_slot)
            .filter(|d| d.valid && d.epoch == epoch);
        self.valid
            && !self.factor_is_upper
            && write_last_child_l_a(
                self.last_child,
                &self.l_a,
                self.active_ineq.len(),
                downdate,
                &self.work_v,
                out_l_a,
            )
    }
}

fn append_last_child_l_a_into(
    last_child: LastChildFactor,
    l_parent: &[f64],
    k_parent: usize,
    downdate: Option<&DowndateBaseCache>,
    work_v: &[f64],
    out: &mut Vec<f64>,
) -> bool {
    match last_child {
        LastChildFactor::None => false,
        LastChildFactor::UnitSingle => {
            out.push(1.0);
            true
        }
        LastChildFactor::DropOnly => {
            let Some(d) = downdate else {
                return false;
            };
            out.extend_from_slice(&d.l_base);
            true
        }
        LastChildFactor::AddParent { delta } | LastChildFactor::AddDowndated { delta } => {
            let (base_l, kb) = if matches!(last_child, LastChildFactor::AddParent { .. }) {
                (l_parent, k_parent)
            } else if let Some(d) = downdate {
                (d.l_base.as_slice(), d.active_ineq.len())
            } else {
                return false;
            };
            if work_v.len() < kb {
                return false;
            }
            let base_off = out.len();
            let kn = kb + 1;
            out.resize(base_off + kn * kn, 0.0);
            let dst = &mut out[base_off..base_off + kn * kn];
            for r in 0..kb {
                dst[r * kn..r * kn + kb].copy_from_slice(&base_l[r * kb..(r + 1) * kb]);
            }
            dst[kb * kn..kb * kn + kb].copy_from_slice(&work_v[..kb]);
            dst[kb * kn + kb] = delta;
            true
        }
    }
}

fn write_last_child_l_a(
    last_child: LastChildFactor,
    l_parent: &[f64],
    k_parent: usize,
    downdate: Option<&DowndateBaseCache>,
    work_v: &[f64],
    out: &mut Vec<f64>,
) -> bool {
    out.clear();
    append_last_child_l_a_into(last_child, l_parent, k_parent, downdate, work_v, out)
}

/// Zero-allocation workspace outcome of depth-1 rank-1 Cholesky update, downdate, or 1-exchange.
pub(crate) enum Rank1WsOutcome {
    Updated {
        inv_r_fro2: f64,
        min_d: f64,
        max_d: f64,
        child_gen: u8,
    },
    ExactLicq(Option<LicqCircuitEntry>),
    Fallback,
}

/// Stack-backed drop candidate buffer avoiding heap allocation for `<= 96` drops with indices `<= u16::MAX`.
#[derive(Clone, Debug)]
pub(crate) enum SmallDrops {
    Inline { buf: [u16; 96], len: u8 },
    Heap(Vec<usize>),
}

impl SmallDrops {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self::Inline {
            buf: [0; 96],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub(crate) fn get(&self, idx: usize) -> usize {
        match self {
            Self::Inline { buf, .. } => buf[idx] as usize,
            Self::Heap(v) => v[idx],
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, idx: usize, val: usize) {
        match self {
            Self::Inline { buf, len } => {
                if val <= u16::MAX as usize {
                    buf[idx] = val as u16;
                } else {
                    let n = *len as usize;
                    let mut v = Vec::with_capacity(n.max(64));
                    for i in 0..n {
                        v.push(buf[i] as usize);
                    }
                    v[idx] = val;
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v[idx] = val,
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, val: usize) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                if n < 96 && val <= u16::MAX as usize {
                    buf[n] = val as u16;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(n + 16);
                    for i in 0..n {
                        v.push(buf[i] as usize);
                    }
                    v.push(val);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(val),
        }
    }

    #[inline(always)]
    pub(crate) fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len as usize {
                    *len = new_len as u8;
                }
            }
            Self::Heap(v) => v.truncate(new_len),
        }
    }

    /// Filter drops in place keeping only elements satisfying `pred`; returns count removed.
    #[inline]
    pub(crate) fn retain(&mut self, mut pred: impl FnMut(usize) -> bool) -> usize {
        match self {
            Self::Inline { buf, len } => {
                let old = *len as usize;
                let mut w = 0usize;
                for r in 0..old {
                    let val = buf[r];
                    if pred(val as usize) {
                        buf[w] = val;
                        w += 1;
                    }
                }
                *len = w as u8;
                old - w
            }
            Self::Heap(v) => {
                let old = v.len();
                v.retain(|&val| pred(val));
                old - v.len()
            }
        }
    }

    #[inline]
    pub(crate) fn fill_from_key(&mut self, key: &ActiveSetKey) {
        self.clear();
        for bit in key.iter_bits() {
            self.push(bit);
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<usize> {
        let n = self.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.get(i));
        }
        out
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn from_slice(src: &[usize]) -> Self {
        let mut out = Self::new();
        for &v in src {
            out.push(v);
        }
        out
    }

    #[inline]
    pub(crate) fn sort_by<F>(&mut self, mut cmp: F)
    where
        F: FnMut(usize, usize) -> std::cmp::Ordering,
    {
        match self {
            Self::Inline { buf, len } => {
                buf[..*len as usize].sort_by(|&a, &b| cmp(a as usize, b as usize));
            }
            Self::Heap(v) => {
                v.sort_by(|&a, &b| cmp(a, b));
            }
        }
    }
}

/// Stack-backed Gram solve vector `v = G_A^{-1} c` reused from `screen_inactive_add_into`
/// into `prune_dominated_drops_by_ratio_with_whiten` and `sort_drops_by_exact_ratio_at_theta_f`
/// to avoid duplicate `solve_gram` calls (covers up to `k <= 96` active constraints).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SmallV {
    pub buf: [f64; 96],
    pub len: u8,
    pub valid: bool,
}

impl SmallV {
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            buf: [0.0; 96],
            len: 0,
            valid: false,
        }
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> Option<&[f64]> {
        self.valid.then(|| &self.buf[..self.len as usize])
    }
}

/// Zero-allocation return code for `screen_inactive_add_into` writing survivors into [`SmallDrops`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum InactiveAddScreenCode {
    None,
    FarkasPrimalInfeasible,
    KeepDrops { pruned: usize },
}

/// Output of zero-LP inactive-add primal sign and Farkas infeasibility screening.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InactiveAddScreen {
    /// No screening applied (ill-conditioned, residual > 1e-13, or cache invalid); try all drops.
    None,
    /// Certified Farkas `K`-boundary: ENTIRE `mu_j < 0` halfspace is primal infeasible!
    /// Skip all 1-exchanges AND skip `ray_rescue`.
    FarkasPrimalInfeasible,
    /// Surviving active constraints `r in A` (`pruned` strictly eliminated by sign or Steinitz LICQ).
    KeepDrops {
        survivors: Vec<usize>,
        pruned: usize,
    },
}

enum Depth1Diff {
    Add(usize),
    Drop(usize),
    Exchange(usize, usize),
    None,
}

fn classify_diff(cache: &ParentFactorCache, key: &ActiveSetKey) -> Depth1Diff {
    if !cache.valid {
        return Depth1Diff::None;
    }
    let k = cache.active_ineq.len();
    let k_new = key.len();
    if k_new > k + 1 || k_new + 1 < k {
        return Depth1Diff::None;
    }
    let mut dropped_pos: Option<usize> = None;
    for (pos, &idx) in cache.active_ineq.iter().enumerate() {
        if !key.contains(idx) {
            if dropped_pos.is_some() {
                return Depth1Diff::None;
            }
            dropped_pos = Some(pos);
        }
    }
    let mut added_idx: Option<usize> = None;
    for idx in key.iter_bits() {
        if !cache.parent_key.contains(idx) {
            if added_idx.is_some() {
                return Depth1Diff::None;
            }
            added_idx = Some(idx);
        }
    }
    match (dropped_pos, added_idx) {
        (None, Some(j)) => Depth1Diff::Add(j),
        (Some(pos), None) => Depth1Diff::Drop(pos),
        (Some(pos), Some(j)) => Depth1Diff::Exchange(pos, j),
        (None, None) => Depth1Diff::None,
    }
}

#[inline]
fn solve_lower(l: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) {
    for i in 0..k {
        let mut s = rhs[i];
        let row = &l[i * k..(i + 1) * k];
        for j in 0..i {
            s = fmadd(-row[j], out[j], s);
        }
        out[i] = s / row[i];
    }
}

#[inline]
fn solve_upper_lt(l: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) {
    for i in (0..k).rev() {
        let mut s = rhs[i];
        for j in (i + 1)..k {
            s = fmadd(-l[j * k + i], out[j], s);
        }
        out[i] = s / l[i * k + i];
    }
}

#[inline]
fn solve_lower_rt(r: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) {
    for i in 0..k {
        let mut s = rhs[i];
        for m in 0..i {
            s = fmadd(-r[m * k + i], out[m], s);
        }
        out[i] = s / r[i * k + i];
    }
}

#[inline]
fn solve_upper_r(r: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) {
    for i in (0..k).rev() {
        let mut s = rhs[i];
        let row = &r[i * k..(i + 1) * k];
        for j in (i + 1)..k {
            s = fmadd(-row[j], out[j], s);
        }
        out[i] = s / row[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn rank1_add_onto_ws(
    prob: &NormalizedProblem<'_>,
    whiten_cond: f64,
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    a_ineq_norms: &[f64],
    parent_key: &ActiveSetKey,
    dropped_idx: Option<usize>,
    base_active: &[usize],
    l_base: &[f64],
    f_lam_base: &[f64],
    g_lam_base: &[f64],
    min_d_base: f64,
    max_d_base: f64,
    inv_r_fro2_base: f64,
    child_gen: u8,
    from_downdate: bool,
    add_j: usize,
    licq64: &mut Vec<u64>,
    licq_compact: &mut Vec<CompactCircuit>,
    last_child: &mut LastChildFactor,
    work_c: &mut Vec<f64>,
    work_v: &mut Vec<f64>,
    work_u: &mut Vec<f64>,
    work_row: &mut Vec<f64>,
    out_active: &mut Vec<usize>,
    out_f_lt: &mut Vec<f64>,
    out_g_lt: &mut Vec<f64>,
) -> Rank1WsOutcome {
    *last_child = LastChildFactor::None;
    if a_u_norms[add_j] <= 0.0 {
        return Rank1WsOutcome::Fallback;
    }
    let (n_red, p_eff, cond_l_h, k) = (prob.n_red, prob.p_eff, prob.cond_l_h, base_active.len());

    // O(1) zero-flop dyadic collinearity check: if `base_active` already contains any exact
    // parallel or antiparallel partner of `add_j`, `base U {add_j}` is 100% rank-deficient!
    if k > 0 {
        for &(partner_idx, _) in &prob.collinear_cliques[add_j] {
            if dropped_idx != Some(partner_idx) && parent_key.contains(partner_idx) {
                return Rank1WsOutcome::ExactLicq(None);
            }
        }
    }

    let row_j = &a_u_unit[add_j * n_red..(add_j + 1) * n_red];
    if k == 0 {
        out_active.clear();
        out_active.push(add_j);
        out_f_lt.resize(p_eff, 0.0);
        for t in 0..p_eff {
            out_f_lt[t] = -w_th_unit[add_j * p_eff + t];
        }
        out_g_lt.clear();
        out_g_lt.push(-w_const_unit[add_j]);
        *last_child = LastChildFactor::UnitSingle;
        return Rank1WsOutcome::Updated {
            inv_r_fro2: 1.0,
            min_d: 1.0,
            max_d: 1.0,
            child_gen,
        };
    }

    work_c.resize(k, 0.0);
    for r in 0..k {
        let row_r = &a_u_unit[base_active[r] * n_red..(base_active[r] + 1) * n_red];
        let mut dot = 0.0f64;
        for col in 0..n_red {
            dot = fmadd(row_r[col], row_j[col], dot);
        }
        work_c[r] = dot;
    }

    work_v.resize(k, 0.0);
    solve_lower(l_base, k, work_c, work_v);
    let mut v_nrm2 = 0.0f64;
    for &vi in work_v.iter() {
        v_nrm2 = fmadd(vi, vi, v_nrm2);
    }
    let rem = 1.0 - v_nrm2;

    work_u.resize(k, 0.0);
    solve_upper_lt(l_base, k, work_v, work_u);

    if rem <= 1e-11 {
        let mut supp_idx = [0usize; crate::kkt_mgs_qr::MAX_LICQ_SUPP];
        let mut supp_len = 0usize;
        let mut over_cap = false;
        for r in 0..k {
            if work_u[r].abs() > 1e-11 {
                if supp_len < crate::kkt_mgs_qr::MAX_LICQ_SUPP {
                    supp_idx[supp_len] = base_active[r];
                    supp_len += 1;
                } else {
                    over_cap = true;
                }
            }
        }
        if !over_cap && supp_len > 0 {
            let (verified, recorded) = verify_and_record_unwhitened_circuit(
                prob,
                a_ineq_norms,
                add_j,
                &supp_idx[..supp_len],
                None,
                licq64,
                licq_compact,
            );
            if verified {
                return Rank1WsOutcome::ExactLicq(recorded);
            }
        }
        if cond_l_h <= 1e4 {
            let mut rho2 = 0.0f64;
            for col in 0..n_red {
                let mut s = -row_j[col];
                for r in 0..k {
                    s = fmadd(a_u_unit[base_active[r] * n_red + col], work_u[r], s);
                }
                rho2 = fmadd(s, s, rho2);
            }
            if rho2.is_finite() && rho2.sqrt() * cond_l_h.max(1.0) <= 1e-13 {
                return Rank1WsOutcome::ExactLicq(None);
            }
        }
        return Rank1WsOutcome::Fallback;
    }

    if !rem.is_finite() || rem < 1e-6 {
        return Rank1WsOutcome::Fallback;
    }
    let delta = rem.sqrt();
    let min_d_new = min_d_base.min(delta);
    let max_d_new = max_d_base.max(delta);
    if min_d_new / max_d_new < 1e-4 {
        return Rank1WsOutcome::Fallback;
    }

    let mut u_nrm2 = 0.0f64;
    for &ui in work_u.iter() {
        u_nrm2 = fmadd(ui, ui, u_nrm2);
    }
    let inv_r_fro2_new = inv_r_fro2_base + (1.0 + u_nrm2) / rem;
    if !inv_r_fro2_new.is_finite()
        || !whiten_cond.is_finite()
        || inv_r_fro2_new > 1e6
        || cond_l_h > 1e4
        || whiten_cond * inv_r_fro2_new > 1e8
    {
        return Rank1WsOutcome::Fallback;
    }

    let inv_rem = 1.0 / rem;
    let mut c_dot_g = 0.0f64;
    for r in 0..k {
        c_dot_g = fmadd(work_c[r], g_lam_base[r], c_dot_g);
    }
    let g_new = -(w_const_unit[add_j] + c_dot_g) * inv_rem;
    if !g_new.is_finite() {
        return Rank1WsOutcome::Fallback;
    }

    work_row.resize(p_eff, 0.0);
    for t in 0..p_eff {
        let mut c_dot_f = 0.0f64;
        for r in 0..k {
            c_dot_f = fmadd(work_c[r], f_lam_base[r * p_eff + t], c_dot_f);
        }
        let val = -(w_th_unit[add_j * p_eff + t] + c_dot_f) * inv_rem;
        if !val.is_finite() {
            return Rank1WsOutcome::Fallback;
        }
        work_row[t] = val;
    }

    let k_new = k + 1;
    out_active.clear();
    out_active.extend_from_slice(base_active);
    out_active.push(add_j);

    out_g_lt.resize(k_new, 0.0);
    out_f_lt.resize(k_new * p_eff, 0.0);
    for r in 0..k {
        let ur = work_u[r];
        out_g_lt[r] = fmadd(-ur, g_new, g_lam_base[r]);
        for t in 0..p_eff {
            out_f_lt[r * p_eff + t] = fmadd(-ur, work_row[t], f_lam_base[r * p_eff + t]);
        }
    }
    out_g_lt[k] = g_new;
    out_f_lt[k * p_eff..(k + 1) * p_eff].copy_from_slice(work_row);
    *last_child = if from_downdate {
        LastChildFactor::AddDowndated { delta }
    } else {
        LastChildFactor::AddParent { delta }
    };

    Rank1WsOutcome::Updated {
        inv_r_fro2: inv_r_fro2_new,
        min_d: min_d_new,
        max_d: max_d_new,
        child_gen,
    }
}

/// Compute (or reuse pooled) Givens-downdated base `A_base = A \ {active[drop_pos]}` bounded to <= 1 MB/worker.
fn ensure_downdate_base(cache: &mut ParentFactorCache, drop_pos: usize) -> Option<usize> {
    let k = cache.active_ineq.len();
    let p_eff = cache.p_eff;
    if !cache.valid || cache.factor_is_upper || drop_pos >= k || k == 0 {
        return None;
    }
    let km1 = k - 1;
    let slot_b = std::mem::size_of::<DowndateBaseCache>()
        + km1.saturating_mul(std::mem::size_of::<usize>())
        + km1
            .saturating_mul(km1.saturating_add(p_eff).saturating_add(1))
            .saturating_mul(std::mem::size_of::<f64>());
    let max_slots = ((1024 * 1024) / slot_b.max(1)).clamp(1, 32);
    let slot_idx = if drop_pos < max_slots {
        drop_pos
    } else {
        drop_pos % max_slots
    };
    if let Some(slot) = cache.downdate_pool.get(slot_idx) {
        if slot.valid && slot.epoch == cache.downdate_epoch && slot.drop_pos == drop_pos {
            cache.last_downdate_slot = slot_idx;
            return Some(slot_idx);
        }
    }

    cache.work_v.resize(k, 0.0);
    cache.work_v[..drop_pos].fill(0.0);
    cache.work_v[drop_pos] = 1.0 / cache.l_a[drop_pos * k + drop_pos];
    for i in (drop_pos + 1)..k {
        let mut s = 0.0f64;
        for j in drop_pos..i {
            s = fmadd(-cache.l_a[i * k + j], cache.work_v[j], s);
        }
        cache.work_v[i] = s / cache.l_a[i * k + i];
    }
    let mut alpha_r = 0.0f64;
    for &wi in &cache.work_v[drop_pos..k] {
        alpha_r = fmadd(wi, wi, alpha_r);
    }
    if !alpha_r.is_finite() || alpha_r <= 0.0 || alpha_r > 1e3 {
        return None;
    }

    cache.work_h.resize(k, 0.0);
    solve_upper_lt(&cache.l_a, k, &cache.work_v, &mut cache.work_h);
    let inv_alpha = 1.0 / alpha_r;

    if cache.downdate_pool.len() <= slot_idx {
        cache
            .downdate_pool
            .resize_with(slot_idx + 1, DowndateBaseCache::default);
    }
    let d_cache = &mut cache.downdate_pool[slot_idx];
    d_cache.valid = false;
    d_cache.epoch = 0;
    d_cache.active_ineq.clear();
    d_cache.g_lam_tilde.clear();
    d_cache.f_lam_tilde.resize(km1 * p_eff, 0.0);
    let g_drop = cache.g_lam_tilde[drop_pos];
    let f_drop = &cache.f_lam_tilde[drop_pos * p_eff..(drop_pos + 1) * p_eff];

    let mut dst = 0usize;
    for s in 0..k {
        if s == drop_pos {
            continue;
        }
        let coeff = cache.work_h[s] * inv_alpha;
        d_cache.active_ineq.push(cache.active_ineq[s]);
        d_cache
            .g_lam_tilde
            .push(fmadd(-coeff, g_drop, cache.g_lam_tilde[s]));
        for t in 0..p_eff {
            d_cache.f_lam_tilde[dst * p_eff + t] =
                fmadd(-coeff, f_drop[t], cache.f_lam_tilde[s * p_eff + t]);
        }
        dst += 1;
    }

    d_cache.l_base.resize(km1 * km1, 0.0);
    d_cache.l_base.fill(0.0);
    let (mut min_d_b, mut max_d_b) = (f64::INFINITY, 0.0f64);
    let inv_r_fro2_b = if km1 == 0 {
        min_d_b = 1.0;
        max_d_b = 1.0;
        0.0
    } else {
        cache.work_mat.resize(km1 * k, 0.0);
        let mut r_dst = 0usize;
        for r in 0..k {
            if r == drop_pos {
                continue;
            }
            cache.work_mat[r_dst * k..(r_dst + 1) * k]
                .copy_from_slice(&cache.l_a[r * k..(r + 1) * k]);
            r_dst += 1;
        }
        for c in drop_pos..km1 {
            let a = cache.work_mat[c * k + c];
            let b = cache.work_mat[c * k + (c + 1)];
            let r_hyp = a.hypot(b);
            if !r_hyp.is_finite() || r_hyp < 1e-3 {
                return None;
            }
            let cos = a / r_hyp;
            let sin = b / r_hyp;
            cache.work_mat[c * k + c] = r_hyp;
            cache.work_mat[c * k + (c + 1)] = 0.0;
            for i in (c + 1)..km1 {
                let x = cache.work_mat[i * k + c];
                let y = cache.work_mat[i * k + (c + 1)];
                cache.work_mat[i * k + c] = fmadd(cos, x, sin * y);
                cache.work_mat[i * k + (c + 1)] = fmadd(-sin, x, cos * y);
            }
        }
        for i in 0..km1 {
            for j in 0..=i {
                d_cache.l_base[i * km1 + j] = cache.work_mat[i * k + j];
            }
            let d = d_cache.l_base[i * km1 + i].abs();
            min_d_b = min_d_b.min(d);
            max_d_b = max_d_b.max(d);
        }
        if !min_d_b.is_finite() || min_d_b < 1e-3 || max_d_b <= 0.0 {
            return None;
        }
        let fro2 = inv_l_fro2(&d_cache.l_base, km1);
        if !fro2.is_finite() || fro2 > 1e5 {
            return None;
        }
        fro2
    };

    d_cache.drop_pos = drop_pos;
    d_cache.min_d = min_d_b;
    d_cache.max_d = max_d_b;
    d_cache.inv_r_fro2 = inv_r_fro2_b;
    d_cache.epoch = cache.downdate_epoch;
    d_cache.valid = true;
    cache.last_downdate_slot = slot_idx;
    Some(slot_idx)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_rank1_from_parent_ws_with_cond(
    prob: &NormalizedProblem<'_>,
    whiten_cond: f64,
    a_u_unit: &[f64],
    w_const_unit: &[f64],
    w_th_unit: &[f64],
    a_u_norms: &[f64],
    a_ineq_norms: &[f64],
    cache: &mut ParentFactorCache,
    licq64: &mut Vec<u64>,
    licq_compact: &mut Vec<CompactCircuit>,
    key: &ActiveSetKey,
    out_active: &mut Vec<usize>,
    out_f_lt: &mut Vec<f64>,
    out_g_lt: &mut Vec<f64>,
) -> Rank1WsOutcome {
    cache.last_child = LastChildFactor::None;
    cache.last_child_mat_len = 0;
    cache.last_downdate_slot = usize::MAX;
    if !cache.valid || cache.factor_is_upper || a_u_unit.len() != prob.m_ineq * prob.n_red {
        return Rank1WsOutcome::Fallback;
    }
    let child_gen = cache.gen.saturating_add(1);
    match classify_diff(cache, key) {
        Depth1Diff::None => Rank1WsOutcome::Fallback,
        Depth1Diff::Add(j) => rank1_add_onto_ws(
            prob,
            whiten_cond,
            a_u_unit,
            w_const_unit,
            w_th_unit,
            a_u_norms,
            a_ineq_norms,
            &cache.parent_key,
            None,
            &cache.active_ineq,
            &cache.l_a,
            &cache.f_lam_tilde,
            &cache.g_lam_tilde,
            cache.min_d,
            cache.max_d,
            cache.inv_r_fro2,
            child_gen,
            false,
            j,
            licq64,
            licq_compact,
            &mut cache.last_child,
            &mut cache.work_c,
            &mut cache.work_v,
            &mut cache.work_u,
            &mut cache.work_row,
            out_active,
            out_f_lt,
            out_g_lt,
        ),
        Depth1Diff::Drop(pos) => {
            let Some(slot_idx) = ensure_downdate_base(cache, pos) else {
                return Rank1WsOutcome::Fallback;
            };
            let d = &cache.downdate_pool[slot_idx];
            out_active.clear();
            out_active.extend_from_slice(&d.active_ineq);
            out_f_lt.clear();
            out_f_lt.extend_from_slice(&d.f_lam_tilde);
            out_g_lt.clear();
            out_g_lt.extend_from_slice(&d.g_lam_tilde);
            let (inv_r_fro2, min_d, max_d) = (d.inv_r_fro2, d.min_d, d.max_d);
            cache.last_child = LastChildFactor::DropOnly;
            cache.last_downdate_slot = slot_idx;
            Rank1WsOutcome::Updated {
                inv_r_fro2,
                min_d,
                max_d,
                child_gen,
            }
        }
        Depth1Diff::Exchange(pos, j) => {
            let dropped_idx = cache.active_ineq[pos];
            let Some(slot_idx) = ensure_downdate_base(cache, pos) else {
                return Rank1WsOutcome::Fallback;
            };
            let d = &cache.downdate_pool[slot_idx];
            let out = rank1_add_onto_ws(
                prob,
                whiten_cond,
                a_u_unit,
                w_const_unit,
                w_th_unit,
                a_u_norms,
                a_ineq_norms,
                &cache.parent_key,
                Some(dropped_idx),
                &d.active_ineq,
                &d.l_base,
                &d.f_lam_tilde,
                &d.g_lam_tilde,
                d.min_d,
                d.max_d,
                d.inv_r_fro2,
                child_gen,
                true,
                j,
                licq64,
                licq_compact,
                &mut cache.last_child,
                &mut cache.work_c,
                &mut cache.work_v,
                &mut cache.work_u,
                &mut cache.work_row,
                out_active,
                out_f_lt,
                out_g_lt,
            );
            if matches!(cache.last_child, LastChildFactor::AddDowndated { .. }) {
                cache.last_downdate_slot = slot_idx;
            } else {
                cache.last_downdate_slot = usize::MAX;
            }
            out
        }
    }
}

/// Exact zero-LP inactive-add primal sign screen + Steinitz zero-coefficient `ST_LICQ`
/// pruning + sparse/square-subspace Farkas `K`-boundary proof, writing survivors into `out`.
///
/// Strictly ONLY invoked for `RowKind::Inactive(j)` (NEVER for `RowKind::Dual(r)`!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn screen_inactive_add_into(
    prob: &NormalizedProblem<'_>,
    eff_cond_lh: f64,
    c_w_eff: f64,
    eq_farkas_drift: f64,
    eps_a_whiten_opt: Option<f64>,
    a_u_unit: &[f64],
    a_u_norms: &[f64],
    w_input_scale: &[f64],
    w_const_unit: &[f64],
    w_th_norms: &[f64],
    cache: &ParentFactorCache,
    add_j: usize,
    out: &mut SmallDrops,
    mut out_v: Option<&mut SmallV>,
) -> InactiveAddScreenCode {
    out.clear();
    if let Some(sv) = out_v.as_deref_mut() {
        sv.valid = false;
    }
    if !cache.valid
        || !FactorReusePolicy::can_cache_fresh(
            cache.factor_is_upper,
            cache.min_d,
            cache.inv_r_fro2,
            eff_cond_lh,
            prob.cond_l_h,
        )
        || a_u_unit.len() != prob.m_ineq * prob.n_red
        || a_u_norms[add_j] <= 0.0
    {
        return InactiveAddScreenCode::None;
    }
    let k = cache.active_ineq.len();
    let n_red = prob.n_red;
    if k == 0 {
        return InactiveAddScreenCode::None;
    }

    let allow_tight_unwhitened = prob.raw.n_eq == 0
        || (prob.raw.n_eq == prob.rank_eq
            && eq_farkas_drift.is_finite()
            && eq_farkas_drift <= 1e-13);

    // O(clique) exact dyadic collinearity shortcut (0 flops!):
    // If `add_j` has a collinear partner `p_idx in A`, every `r != p_idx` leaves `{p_idx, add_j}`
    // active (`ST_LICQ`), and if `sgn == -1` (`a_j = -alpha a_{p_idx}`), `mu_j < 0` violates
    // Farkas `b_j(theta) + alpha b_{p_idx}(theta) >= 0` across ALL primal `z`!
    if allow_tight_unwhitened {
        for &(p_idx, sgn) in &prob.collinear_cliques[add_j] {
            if cache.parent_key.contains(p_idx) {
                if sgn == -1 {
                    if prob.rank_eq == 0 || prob.max_rhs_ratio <= 1e8 {
                        return InactiveAddScreenCode::FarkasPrimalInfeasible;
                    }
                    return InactiveAddScreenCode::KeepDrops { pruned: k };
                }
                out.push(p_idx);
                return InactiveAddScreenCode::KeepDrops { pruned: k - 1 };
            }
        }
    }

    let total_ws = 3 * k + n_red;
    let mut stack_ws = [0.0f64; 256];
    let mut heap_ws = Vec::new();
    let buf: &mut [f64] = if total_ws <= 256 {
        &mut stack_ws[..total_ws]
    } else {
        heap_ws.resize(total_ws, 0.0);
        &mut heap_ws[..]
    };
    let (c, rest) = buf.split_at_mut(k);
    let (v0, rest) = rest.split_at_mut(k);
    let (v, res_col) = rest.split_at_mut(k);

    let row_j = &a_u_unit[add_j * n_red..(add_j + 1) * n_red];
    for r in 0..k {
        let row_r = &a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
        let mut dot = 0.0f64;
        for col in 0..n_red {
            dot = fmadd(row_r[col], row_j[col], dot);
        }
        c[r] = dot;
    }

    cache.solve_gram(c, v0, v);
    if let Some(sv) = out_v {
        if k <= 96 && v.iter().all(|x| x.is_finite()) {
            sv.buf[..k].copy_from_slice(&v[..k]);
            sv.len = k as u8;
            sv.valid = true;
        }
    }

    let cond_scale = prob.cond_l_h.max(1.0);
    let mut rho2 = 0.0f64;
    for col in 0..n_red {
        let mut s = -row_j[col];
        for r in 0..k {
            s = fmadd(a_u_unit[cache.active_ineq[r] * n_red + col], v[r], s);
        }
        res_col[col] = s;
        rho2 = fmadd(s, s, rho2);
    }
    let v_inf = v.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
    if !rho2.is_finite() || !v_inf.is_finite() {
        return InactiveAddScreenCode::None;
    }
    let in_span = (k == n_red && rho2.sqrt() <= 1e-6 * (1.0 + v_inf))
        || rho2.sqrt() * cond_scale <= 1e-11 * (1.0 + v_inf);
    if !in_span {
        return InactiveAddScreenCode::None;
    }
    let mut eps_v = (1e-9 * cache.inv_r_fro2 * v_inf.max(1.0))
        .max(
            100.0
                * (1.0 + cache.gen as f64)
                * (k as f64)
                * c_w_eff
                * cache.inv_r_fro2
                * (1.0 + v_inf),
        )
        .max(1e-6);
    if k == n_red && prob.raw.n_eq == 0 && (!eps_v.is_finite() || eps_v >= 1e-2) {
        if let Some(eps_a_whiten) = eps_a_whiten_opt {
            let v_l1 = v.iter().fold(0.0f64, |acc, &x| acc + x.abs());
            if let Some(err_v_sq) =
                square_v_err_bound(a_u_unit, cache, add_j, v, v_l1, eps_a_whiten)
            {
                eps_v = (100.0 * err_v_sq).max(1e-6);
            }
        }
    }
    if !c_w_eff.is_finite() || !eps_v.is_finite() || eps_v >= 1e-2 {
        return InactiveAddScreenCode::None;
    }

    // Certified square-subspace Farkas K-boundary (`|A| == n_red && max_r v_r < -max(eps_v, 1e-4)`).
    if k == n_red && prob.max_rhs_ratio <= 1e7 && v.iter().all(|&vr| vr < -eps_v.max(1e-4)) {
        return InactiveAddScreenCode::FarkasPrimalInfeasible;
    }

    let mut pruned = 0usize;
    let mut neg_strong_pos: Option<usize> = None;
    let mut neg_strong_cnt = 0usize;
    for r in 0..k {
        let vr = v[r];
        if vr < -eps_v {
            pruned += 1;
            if vr < -1e-4 {
                neg_strong_pos = Some(r);
                neg_strong_cnt += 1;
            }
        } else if vr.abs() <= 1e-13 {
            // Steinitz exchange lemma: if removing `v[r] * m_r` keeps `rho_without_r * cond_l_h <= 1e-13`,
            // `add_j` lies in `span(A \ {r})` so `(A \ {r}) U {add_j}` is 100% `ST_LICQ`!
            let row_r = &a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
            let mut rho_wo2 = 0.0f64;
            for col in 0..n_red {
                let d = fmadd(-row_r[col], vr, res_col[col]);
                rho_wo2 = fmadd(d, d, rho_wo2);
            }
            if allow_tight_unwhitened && rho_wo2.is_finite() && rho_wo2.sqrt() * cond_scale <= 1e-13
            {
                pruned += 1;
            } else {
                out.push(cache.active_ineq[r]);
            }
        } else {
            out.push(cache.active_ineq[r]);
        }
    }

    if out.is_empty() && neg_strong_cnt >= 1 {
        let rhs_scale_ok = prob.max_rhs_ratio <= 1e7
            || (prob.rank_eq == 0
                && w_input_scale.len() == prob.m_ineq
                && w_const_unit.len() == prob.m_ineq
                && w_th_norms.len() == prob.m_ineq
                && {
                    let p_sqrt = (prob.p_eff as f64).sqrt();
                    let mut max_w_in = w_input_scale[add_j];
                    let w_mag_j = w_const_unit[add_j].abs() + p_sqrt * w_th_norms[add_j];
                    let mut min_w_mag = if w_mag_j > 0.0 {
                        w_mag_j
                    } else {
                        f64::INFINITY
                    };
                    for r in 0..k {
                        if v[r] < -eps_v {
                            let idx = cache.active_ineq[r];
                            max_w_in = max_w_in.max(w_input_scale[idx]);
                            let wm = w_const_unit[idx].abs() + p_sqrt * w_th_norms[idx];
                            if wm > 0.0 {
                                min_w_mag = min_w_mag.min(wm);
                            }
                        }
                    }
                    max_w_in.is_finite()
                        && (max_w_in <= 1e-12
                            || (min_w_mag.is_finite()
                                && min_w_mag > 0.0
                                && (max_w_in / min_w_mag) <= 1e7))
                });
        if rhs_scale_ok {
            if neg_strong_cnt == 1 {
                let s0_idx = cache.active_ineq[neg_strong_pos.unwrap()];
                if prob.collinear_cliques[add_j]
                    .iter()
                    .any(|&(p, sgn)| p == s0_idx && sgn == -1)
                {
                    return InactiveAddScreenCode::FarkasPrimalInfeasible;
                }
            }
            // General multi-row Farkas certificate: `y_0 a_{add_j} + sum_{r in A, v_r < -eps_v} y_r a_r = 0`
            // with `y_0 = 1 / a_u_norms[add_j] > 0`, `y_r = (-v_r) / a_u_norms[r] > 0`.
            // When global `max_rhs_ratio > 1e7`, tighten the unwhitened column residual tolerance
            // inversely with the global RHS ratio so an uninvolved large-RHS constraint cannot
            // exploit a tiny normal tilt.
            let farkas_col_tol = 1e-13 / (prob.max_rhs_ratio / 1e7).max(1.0);
            let aj_nrm = a_u_norms[add_j];
            if allow_tight_unwhitened && aj_nrm > 1e-14 && aj_nrm.is_finite() {
                let y0 = 1.0 / aj_nrm;
                let mut y_a = [0.0f64; 64];
                let mut y_vec: Vec<f64> = Vec::new();
                let y_slice: &mut [f64] = if k <= 64 {
                    &mut y_a[..k]
                } else {
                    y_vec.resize(k, 0.0);
                    &mut y_vec[..]
                };
                let mut valid_y = true;
                for r in 0..k {
                    if v[r] < -eps_v {
                        let ar_nrm = a_u_norms[cache.active_ineq[r]];
                        if ar_nrm <= 1e-14 || !ar_nrm.is_finite() {
                            valid_y = false;
                            break;
                        }
                        y_slice[r] = (-v[r]) / ar_nrm;
                    } else {
                        y_slice[r] = 0.0;
                    }
                }
                if valid_y {
                    let mut all_cols_ok = true;
                    for col in 0..n_red {
                        let aj_c = y0 * prob.a_ineq[add_j * n_red + col];
                        let (mut col_l1, mut s) = (aj_c.abs(), aj_c);
                        for r in 0..k {
                            let yr = y_slice[r];
                            if yr > 0.0 {
                                let ar_idx = cache.active_ineq[r];
                                let term = yr * prob.a_ineq[ar_idx * n_red + col];
                                col_l1 += term.abs();
                                s = fmadd(yr, prob.a_ineq[ar_idx * n_red + col], s);
                            }
                        }
                        if !s.is_finite()
                            || !col_l1.is_finite()
                            || s.abs() > farkas_col_tol * col_l1
                        {
                            all_cols_ok = false;
                            break;
                        }
                    }
                    if all_cols_ok {
                        return InactiveAddScreenCode::FarkasPrimalInfeasible;
                    }
                }
            }
        }
    }

    InactiveAddScreenCode::KeepDrops { pruned }
}

/// Strictly verify an unwhitened Farkas primal-infeasibility cone certificate over a minimal LICQ
/// circuit `cc` (`add_j in cc`, `2 <= cc.len <= MAX_LICQ_CIRCUIT_BITS`) when `PrimalSignPruned` +
/// Circuit-Directed Drop empties `drops`.
///
/// Certifies `y_0 a_{add_j} + sum_{d in cc \ {add_j}} y_d a_d = 0` directly in unwhitened space
/// with `y_0 > 0`, `y_d > 0`, `collinear_eq_ok`, local/global RHS scale guard, and
/// `|s_col| <= (1e-13 / max(1, max_rhs_ratio / 1e7)) * col_l1` on every coordinate. Fails closed to
/// `false` on any ambiguity so `ray_rescue` is never suppressed without a certified Farkas proof.
pub(crate) fn verify_circuit_unwhitened_farkas(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    cc: crate::kkt_mgs_qr::CompactCircuit,
    add_j: usize,
) -> bool {
    if !crate::graph_expand::collinear_eq_ok(prob, pre) {
        return false;
    }
    let len = cc.len as usize;
    let n_red = prob.n_red;
    let m_ineq = prob.m_ineq;
    if !(2..=crate::kkt_mgs_qr::MAX_LICQ_CIRCUIT_BITS).contains(&len)
        || n_red == 0
        || add_j >= m_ineq
    {
        return false;
    }
    let mut supp = [0usize; crate::kkt_mgs_qr::MAX_LICQ_SUPP];
    let mut s = 0usize;
    let mut found_add = false;
    for i in 0..len {
        let idx = cc.idx[i] as usize;
        if idx >= m_ineq {
            return false;
        }
        if idx == add_j {
            found_add = true;
        } else {
            if s >= crate::kkt_mgs_qr::MAX_LICQ_SUPP {
                return false;
            }
            supp[s] = idx;
            s += 1;
        }
    }
    if !found_add || s == 0 {
        return false;
    }

    let a_nrm_add = pre.a_ineq_norms[add_j];
    if !a_nrm_add.is_finite() || a_nrm_add <= 1e-14 {
        return false;
    }
    for &idx in &supp[..s] {
        let an = pre.a_ineq_norms[idx];
        if !an.is_finite() || an <= 1e-14 {
            return false;
        }
    }

    let rhs_scale_ok = prob.max_rhs_ratio <= 1e7
        || (prob.rank_eq == 0
            && pre.w_input_scale.len() == m_ineq
            && pre.w_const_unit.len() == m_ineq
            && pre.w_th_norms.len() == m_ineq
            && {
                let p_sqrt = (prob.p_eff as f64).sqrt();
                let mut max_w_in = pre.w_input_scale[add_j];
                let w_mag_j = pre.w_const_unit[add_j].abs() + p_sqrt * pre.w_th_norms[add_j];
                let mut min_w_mag = if w_mag_j > 0.0 {
                    w_mag_j
                } else {
                    f64::INFINITY
                };
                for &idx in &supp[..s] {
                    max_w_in = max_w_in.max(pre.w_input_scale[idx]);
                    let wm = pre.w_const_unit[idx].abs() + p_sqrt * pre.w_th_norms[idx];
                    if wm > 0.0 {
                        min_w_mag = min_w_mag.min(wm);
                    }
                }
                max_w_in.is_finite()
                    && (max_w_in <= 1e-12
                        || (min_w_mag.is_finite()
                            && min_w_mag > 0.0
                            && (max_w_in / min_w_mag) <= 1e7))
            });
    if !rhs_scale_ok {
        return false;
    }

    // Solve tiny `s x s` unwhitened unit-row Gram system `G v = b` (`a_hat_{add_j} = sum v_r a_hat_r`).
    let mut g = [0.0f64; crate::kkt_mgs_qr::MAX_LICQ_SUPP * crate::kkt_mgs_qr::MAX_LICQ_SUPP];
    let mut rhs = [0.0f64; crate::kkt_mgs_qr::MAX_LICQ_SUPP];
    let mut v = [0.0f64; crate::kkt_mgs_qr::MAX_LICQ_SUPP];
    let row_add = &prob.a_ineq[add_j * n_red..(add_j + 1) * n_red];
    let inv_add = 1.0 / a_nrm_add;
    for r in 0..s {
        let row_r = &prob.a_ineq[supp[r] * n_red..(supp[r] + 1) * n_red];
        let inv_r = 1.0 / pre.a_ineq_norms[supp[r]];
        let mut dot_b = 0.0f64;
        for col in 0..n_red {
            dot_b = fmadd(row_r[col], row_add[col], dot_b);
        }
        rhs[r] = dot_b * inv_r * inv_add;
        g[r * s + r] = 1.0;
        for c in 0..r {
            let row_c = &prob.a_ineq[supp[c] * n_red..(supp[c] + 1) * n_red];
            let inv_c = 1.0 / pre.a_ineq_norms[supp[c]];
            let mut dot_rc = 0.0f64;
            for col in 0..n_red {
                dot_rc = fmadd(row_r[col], row_c[col], dot_rc);
            }
            let val = dot_rc * inv_r * inv_c;
            g[r * s + c] = val;
            g[c * s + r] = val;
        }
    }
    if s == 1 {
        v[0] = rhs[0];
    } else if !crate::kkt_mgs_qr::solve_small_gram(&g, &rhs, s, &mut v) {
        return false;
    }

    let mut y = [0.0f64; crate::kkt_mgs_qr::MAX_LICQ_SUPP];
    for r in 0..s {
        if !v[r].is_finite() || v[r] >= -1e-9 {
            return false;
        }
        y[r] = (-v[r]) / pre.a_ineq_norms[supp[r]];
        if !y[r].is_finite() || y[r] <= 0.0 {
            return false;
        }
    }

    let farkas_col_tol = 1e-13 / (prob.max_rhs_ratio / 1e7).max(1.0);
    for col in 0..n_red {
        let aj_c = inv_add * row_add[col];
        let (mut col_l1, mut sum) = (aj_c.abs(), aj_c);
        for r in 0..s {
            let yr = y[r];
            let a_rc = prob.a_ineq[supp[r] * n_red + col];
            col_l1 += (yr * a_rc).abs();
            sum = fmadd(yr, a_rc, sum);
        }
        if !sum.is_finite() || !col_l1.is_finite() || sum.abs() > farkas_col_tol * col_l1 {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refresh_parent_cache_l_a_only(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    active_ineq: &[usize],
    f_lt: &[f64],
    g_lt: &[f64],
    pre: &crate::kkt::ProblemKktPrecomp,
    arena_f64: &mut empqp_core::cpu::AlignedVec<f64>,
    parent_cache: &mut ParentFactorCache,
) {
    if parent_cache.valid && parent_cache.parent_key == *key {
        return;
    }
    parent_cache.invalidate();
    let (k, n_red, p_eff) = (active_ineq.len(), prob.n_red, prob.p_eff);
    if k == 0 || prob.cond_l_h > 1e4 || pre.a_u_unit.len() != prob.m_ineq * n_red {
        return;
    }
    let eff_cond_lh = pre.eff_cond_lh(prob);
    let max_chol_fro2 = FactorReusePolicy::max_chol_inv_r_fro2(eff_cond_lh);
    let Some(stats) = factor_tier1_gram_only(
        &pre.a_u_unit,
        &pre.a_u_norms,
        active_ineq,
        n_red,
        1e-5,
        FactorReusePolicy::MIN_DIAG,
        max_chol_fro2,
        arena_f64,
    ) else {
        return;
    };
    let l_a = &arena_f64.as_slice()[k * k..2 * k * k];
    parent_cache.refresh(
        key,
        active_ineq,
        Tier1TriFactor::Cholesky(l_a),
        f_lt,
        g_lt,
        stats.min_d,
        stats.max_d,
        stats.inv_r_fro2,
        p_eff,
        eff_cond_lh,
        prob.cond_l_h,
    );
}

/// Inline stack vector for `n_red <= 64`, heap fallback for `n_red > 64`.
#[derive(Clone, Debug)]
pub(crate) enum DualDropVec {
    Inline64([f64; 64]),
    Heap(Vec<f64>),
}

impl DualDropVec {
    #[inline(always)]
    pub(crate) fn as_slice(&self, n_red: usize) -> &[f64] {
        match self {
            Self::Inline64(arr) => &arr[..n_red],
            Self::Heap(v) => &v[..n_red],
        }
    }
}

/// Certified dual-drop 1-exchange screen data for `(A \ {drop_d}) U {c}` at an outward facet step.
#[derive(Clone, Debug)]
pub(crate) struct DualDropScreen {
    pub v_w: DualDropVec,
    pub err_u: f64,
    pub delta_d_lo: f64,
    pub delta_d_hi: f64,
    pub pos: usize,
    pub err_lam_d: f64,
    pub err_z_base: f64,
    pub c_w: f64,
}

impl DualDropScreen {
    /// Return `true` iff interval arithmetic rigorously proves that dropping `drop_d` leaves
    /// candidate `k` strictly satisfied (`s_{u,k}(u_B) > 0`, so `tilde_lam'_k < 0`) at `theta_out`.
    #[inline]
    pub(crate) fn cert_infeas(
        &self,
        tilde_lam_d_out: f64,
        u_k: f64,
        s_u_out: f64,
        err_slack: f64,
    ) -> bool {
        if !tilde_lam_d_out.is_finite()
            || !u_k.is_finite()
            || !s_u_out.is_finite()
            || !err_slack.is_finite()
            || err_slack < 0.0
            || !self.err_lam_d.is_finite()
            || self.err_lam_d < 0.0
            || !self.err_u.is_finite()
            || self.err_u < 0.0
            || !self.delta_d_lo.is_finite()
            || !self.delta_d_hi.is_finite()
            || self.delta_d_lo <= 0.0
            || self.delta_d_hi < self.delta_d_lo
        {
            return false;
        }
        let lam_lo = tilde_lam_d_out - self.err_lam_d;
        let lam_hi = tilde_lam_d_out + self.err_lam_d;
        if !lam_lo.is_finite() || !lam_hi.is_finite() {
            return false;
        }
        let ld_lo = if lam_lo >= 0.0 {
            lam_lo * self.delta_d_lo
        } else {
            lam_lo * self.delta_d_hi
        };
        let ld_hi = if lam_hi >= 0.0 {
            lam_hi * self.delta_d_hi
        } else {
            lam_hi * self.delta_d_lo
        };
        let u_lo = u_k - self.err_u;
        let u_hi = u_k + self.err_u;
        if !ld_lo.is_finite() || !ld_hi.is_finite() || !u_lo.is_finite() || !u_hi.is_finite() {
            return false;
        }
        let p00 = ld_lo * u_lo;
        let p01 = ld_lo * u_hi;
        let p10 = ld_hi * u_lo;
        let p11 = ld_hi * u_hi;
        if !p00.is_finite() || !p01.is_finite() || !p10.is_finite() || !p11.is_finite() {
            return false;
        }
        let prod_ub = p00.max(p01).max(p10).max(p11);
        let s_lo = s_u_out - err_slack;
        if !s_lo.is_finite() {
            return false;
        }
        let pad = 4.0 * f64::EPSILON * (prod_ub.abs() + s_lo.abs());
        pad.is_finite() && prod_ub < s_lo - pad
    }
}

/// Prepare a zero-Gram `O(k^2 + k * n_red)` dual-drop filter for `Dual(drop_d)` 1-exchanges
/// `(A \ {drop_d}) U {c}` using the parent Cholesky factor `L_A L_A^T = G_A`.
///
/// Solves `G_A w = e_{pos}` and forms `v_w = A_{u,A}^T w` so `u_c = a_{u,c}^T v_w`, together with
/// rigorous interval bounds on `delta_d = 1 / w[pos]`, `u_c`, `tilde_lam_d(theta_out)`, and `z_red`.
pub(crate) fn prepare_dual_drop_screen(
    prob: &NormalizedProblem<'_>,
    ws: &KktWorkspace,
    cur_key: &ActiveSetKey,
    drop_d: usize,
) -> Option<DualDropScreen> {
    let cache = &ws.parent_cache;
    let pre = &*ws.pre;
    let n_red = prob.n_red;
    let p_eff = prob.p_eff;
    let eff_cond_lh = pre.eff_cond_lh(prob);
    if !cache.valid
        || cache.parent_key != *cur_key
        || !FactorReusePolicy::can_cache_fresh(
            cache.factor_is_upper,
            cache.min_d,
            cache.inv_r_fro2,
            eff_cond_lh,
            prob.cond_l_h,
        )
        || !pre.u_shift_mag.is_finite()
        || pre.u_shift_mag < 0.0
        || n_red == 0
        || pre.a_u_unit.len() != prob.m_ineq * n_red
        || pre.a_u_norms.len() != prob.m_ineq
    {
        return None;
    }
    let k = cache.active_ineq.len();
    if k == 0
        || cache.l_a.len() < k * k
        || cache.g_lam_tilde.len() < k
        || cache.f_lam_tilde.len() < k * p_eff
    {
        return None;
    }
    let pos = cache.active_ineq.iter().position(|&x| x == drop_d)?;
    let mut stack_buf = [0.0f64; 192];
    let mut heap_buf = Vec::new();
    let buf: &mut [f64] = if k <= 64 {
        &mut stack_buf[..3 * k]
    } else {
        heap_buf.resize(3 * k, 0.0);
        &mut heap_buf[..]
    };
    let (e_pos, rest) = buf.split_at_mut(k);
    let (w0, w) = rest.split_at_mut(k);
    e_pos[pos] = 1.0;
    cache.solve_gram(e_pos, w0, w);
    let w_pos = w[pos];
    if !w_pos.is_finite() || w_pos <= 1e-15 {
        return None;
    }
    let mut wnorm = 0.0f64;
    for &wr in w.iter() {
        if !wr.is_finite() {
            return None;
        }
        wnorm += wr.abs();
    }
    if !wnorm.is_finite() {
        return None;
    }
    let cond_lh = prob.cond_l_h.max(1.0);
    let gen_scale = 1.0 + (cache.gen as f64);
    let dim_fac = 16.0_f64.max((3 * k + n_red + p_eff + 8) as f64);
    let use_measured_whiten = !pre.h_red_is_diag && pre.whiten_err.valid;
    let (c_w, c_g_op, err_u_b) = if use_measured_whiten {
        let we = &pre.whiten_err;
        let cw = we.c_w_eff.max(dim_fac * f64::EPSILON);
        let cg = (we.eps_gram * (k as f64).max(1.0))
            .max(we.eps_rhs * (k as f64).sqrt().max(1.0))
            .max(dim_fac * f64::EPSILON);
        let eb = 1e-12 * we.whiten_cond_eff * wnorm.max(1.0);
        (cw, cg, eb)
    } else {
        let cond_lh2 = cond_lh * cond_lh;
        let cw = dim_fac * f64::EPSILON * cond_lh2;
        let cg = dim_fac * f64::EPSILON * cond_lh2;
        let eb = 1e-12 * cond_lh * wnorm.max(1.0);
        (cw, cg, eb)
    };
    if !(c_g_op * gen_scale * cache.inv_r_fro2 < 0.05) {
        return None;
    }
    let amp_c = 1.1 * c_g_op * gen_scale * cache.inv_r_fro2.max(wnorm).max(1.0);
    let err_u_a = amp_c * wnorm.max(1.0);
    if !c_w.is_finite() || !amp_c.is_finite() || !err_u_a.is_finite() || !err_u_b.is_finite() {
        return None;
    }
    let err_u = err_u_a.max(err_u_b);
    if !err_u.is_finite() || err_u < 0.0 || err_u >= 0.5 * w_pos {
        return None;
    }
    let delta_d_lo = 1.0 / (w_pos + err_u);
    let delta_d_hi = 1.0 / (w_pos - err_u);
    if !delta_d_lo.is_finite()
        || !delta_d_hi.is_finite()
        || delta_d_lo <= 0.0
        || delta_d_hi < delta_d_lo
    {
        return None;
    }

    let mut max_w_act = 1.0f64;
    let mut lam_all_box = 0.0f64;
    for (r, &idx) in cache.active_ineq.iter().enumerate() {
        if let Some(&ws_i) = pre.w_input_scale.get(idx) {
            if !ws_i.is_finite() {
                return None;
            }
            max_w_act = max_w_act.max(ws_i);
        }
        let g_r = cache.g_lam_tilde[r];
        if !g_r.is_finite() {
            return None;
        }
        let mut lb = g_r.abs();
        let row = &cache.f_lam_tilde[r * p_eff..(r + 1) * p_eff];
        for &v in row {
            if !v.is_finite() {
                return None;
            }
            lb += v.abs();
        }
        lam_all_box += lb;
    }
    if !max_w_act.is_finite() || !lam_all_box.is_finite() {
        return None;
    }
    let err_lam_a = amp_c * (max_w_act + lam_all_box);
    let err_lam_b = 1e-12 * (1.0 + lam_all_box);
    if !err_lam_a.is_finite() || !err_lam_b.is_finite() {
        return None;
    }
    let err_lam_d = err_lam_a.max(err_lam_b);
    let err_z_base = if use_measured_whiten {
        let we = &pre.whiten_err;
        let u_shift_whiten_err =
            (1.0 + we.eps_au_max) * (1.0 + we.eta_h) * (we.eps_u_c + we.eps_u_th_col_sum);
        err_lam_d * (k as f64).sqrt() + u_shift_whiten_err + c_w * (pre.u_shift_mag + lam_all_box)
    } else {
        err_lam_d * (k as f64).sqrt() + c_w * (pre.u_shift_mag + lam_all_box)
    };
    if !err_lam_d.is_finite() || err_lam_d < 0.0 || !err_z_base.is_finite() || err_z_base < 0.0 {
        return None;
    }

    let v_w = if n_red <= 64 {
        let mut arr = [0.0f64; 64];
        for r in 0..k {
            let wr = w[r];
            if wr == 0.0 {
                continue;
            }
            let a_row =
                &pre.a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
            for col in 0..n_red {
                arr[col] = fmadd(wr, a_row[col], arr[col]);
            }
        }
        if !arr[..n_red].iter().all(|v| v.is_finite()) {
            return None;
        }
        DualDropVec::Inline64(arr)
    } else {
        let mut vec = vec![0.0f64; n_red];
        for r in 0..k {
            let wr = w[r];
            if wr == 0.0 {
                continue;
            }
            let a_row =
                &pre.a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
            for col in 0..n_red {
                vec[col] = fmadd(wr, a_row[col], vec[col]);
            }
        }
        if !vec.iter().all(|v| v.is_finite()) {
            return None;
        }
        DualDropVec::Heap(vec)
    };
    Some(DualDropScreen {
        v_w,
        err_u,
        delta_d_lo,
        delta_d_hi,
        pos,
        err_lam_d,
        err_z_base,
        c_w,
    })
}

pub(crate) fn refresh_parent_cache_from_key(
    prob: &NormalizedProblem<'_>,
    key: &ActiveSetKey,
    ws: &mut KktWorkspace,
) {
    if ws.parent_cache.valid && ws.parent_cache.parent_key == *key {
        return;
    }
    ws.parent_cache.invalidate();
    key.write_usize_indices(&mut ws.tier1.active_idx);
    let pre = &*ws.pre;
    let (k, n_red, p_eff) = (ws.tier1.active_idx.len(), prob.n_red, prob.p_eff);
    if k == 0 || prob.cond_l_h > 1e4 || pre.a_u_unit.len() != prob.m_ineq * n_red {
        return;
    }
    let eff_cond_lh = pre.eff_cond_lh(prob);
    let max_chol_fro2 = FactorReusePolicy::max_chol_inv_r_fro2(eff_cond_lh);
    let t1 = &mut ws.tier1;
    let Some(stats) = factor_and_solve_tier1_gram(
        &pre.a_u_unit,
        &pre.w_const_unit,
        &pre.w_th_unit,
        &pre.a_u_norms,
        &t1.active_idx,
        n_red,
        p_eff,
        1e-5,
        FactorReusePolicy::MIN_DIAG,
        max_chol_fro2,
        &mut t1.arena_f64,
        &mut t1.col,
        &mut t1.f_lam_tilde,
        &mut t1.g_lam_tilde,
    ) else {
        return;
    };
    let l_a = &t1.arena_f64.as_slice()[k * k..2 * k * k];
    ws.parent_cache.refresh(
        key,
        &t1.active_idx,
        Tier1TriFactor::Cholesky(l_a),
        &t1.f_lam_tilde,
        &t1.g_lam_tilde,
        stats.min_d,
        stats.max_d,
        stats.inv_r_fro2,
        p_eff,
        eff_cond_lh,
        prob.cond_l_h,
    );
}

use crate::kkt_precomp::higham_gamma_kkt as higham_gamma;

/// Certified square full-rank (`k == n_red`) forward-error bound on `v_hat` solving `A_A^T v = a_c`.
///
/// Directly measures `r_a = A_A^T v_hat - a_c` and propagates Cholesky/MGS-QR factor drift and
/// per-row whitening + equality-elimination drift `eps_a_tot` via Neumann bounds.
fn square_v_err_bound(
    a_u_unit: &[f64],
    cache: &ParentFactorCache,
    add_j: usize,
    v: &[f64],
    v_l1: f64,
    eps_a_tot: f64,
) -> Option<f64> {
    let k = cache.active_ineq.len();
    if k == 0 || v.len() != k || !v_l1.is_finite() || !eps_a_tot.is_finite() || eps_a_tot < 0.0 {
        return None;
    }
    let n_red = k;
    let a_inv = if cache.factor_is_upper {
        if !cache.inv_r_fro2.is_finite() || cache.inv_r_fro2 < 0.0 {
            return None;
        }
        let k_f = k as f64;
        let k_sqrt = k_f.sqrt();
        let inv_r_fro = cache.inv_r_fro2.sqrt();
        let rho_rinv = higham_gamma(k + 2) * k_sqrt * inv_r_fro;
        let delta_qr = 2.0 * higham_gamma(2 * k + 4) * k_sqrt;
        let delta_orth = 4.0 * higham_gamma(2 * k + 4) * k_f;
        if !inv_r_fro.is_finite()
            || !rho_rinv.is_finite()
            || rho_rinv < 0.0
            || rho_rinv >= 0.05
            || !delta_qr.is_finite()
            || !delta_orth.is_finite()
            || delta_orth < 0.0
            || delta_orth >= 0.1
        {
            return None;
        }
        let inv_r_true = inv_r_fro / (1.0 - rho_rinv);
        let sigma_lb = (1.0 - delta_orth).sqrt() - inv_r_true * delta_qr;
        if !inv_r_true.is_finite() || !sigma_lb.is_finite() || sigma_lb <= 0.9 {
            return None;
        }
        inv_r_true / sigma_lb
    } else {
        let delta_chol = 2.0 * (1.0 + cache.gen as f64) * higham_gamma(k + 4) * (k as f64);
        let chol_prod = cache.inv_r_fro2 * delta_chol;
        if !chol_prod.is_finite() || chol_prod < 0.0 || chol_prod >= 0.1 {
            return None;
        }
        (cache.inv_r_fro2 / (1.0 - chol_prod)).sqrt()
    };
    let rho_a = a_inv * (k as f64).sqrt() * eps_a_tot;
    if !a_inv.is_finite() || !rho_a.is_finite() || rho_a < 0.0 || rho_a >= 0.1 {
        return None;
    }
    let row_j = &a_u_unit[add_j * n_red..(add_j + 1) * n_red];
    let mut ra_sq = 0.0f64;
    for col in 0..n_red {
        let mut s = -row_j[col];
        for r in 0..k {
            s = fmadd(a_u_unit[cache.active_ineq[r] * n_red + col], v[r], s);
        }
        ra_sq = fmadd(s, s, ra_sq);
    }
    if !ra_sq.is_finite() {
        return None;
    }
    let r_a_l2 = ra_sq.sqrt();
    let err_v =
        (a_inv / (1.0 - rho_a)) * (r_a_l2 + (higham_gamma(k + 2) + eps_a_tot) * (1.0 + v_l1));
    (err_v.is_finite() && err_v >= 0.0).then_some(err_v)
}

/// Certified exact `f64` dual-cone upper bound on `max_{theta in F} (c · theta + delta0)`.
///
/// Row `k_f` is the active facet row `r_f < m_poly`, whose multiplier `y[k_f]` is **SIGN-FREE**
/// and contributes `y[k_f] * b_{r_f} + |y[k_f]| * e_{r_f}` (exact for both `y[k_f] >= 0` and
/// `y[k_f] < 0` since `|a_{r_f} · theta - b_{r_f}| <= e_{r_f}` on `F`). Every other row `t != k_f`
/// must satisfy `y[t] >= 0.0`. Any residual `e = c - sum_t y_t a_t` is bounded over `[bx_lo, bx_hi]`
/// with conservative rounding guard `gamma = (p + 8) * f64::EPSILON`.
#[allow(clippy::too_many_arguments)]
fn eval_facet_vtx_ub(
    mws: &crate::minrep::MinrepWorkspace,
    p: usize,
    rows: &[usize],
    y: &[f64],
    k_f: usize,
    c: &[f64],
    delta0: f64,
    bx_lo: &[f64; 32],
    bx_hi: &[f64; 32],
) -> Option<(f64, [f64; 32], f64)> {
    let fv = &mws.final_vtx;
    let m_poly = fv.m_poly;
    let n_terms = rows.len();
    if p == 0 || p > 32 || n_terms == 0 || y.len() != n_terms || k_f >= n_terms || c.len() != p {
        return None;
    }
    let gamma = ((p + 8) as f64) * f64::EPSILON;
    let mut sum_ya = [0.0f64; 32];
    let mut abs_col = [0.0f64; 32];
    for j in 0..p {
        let cj = c[j];
        if !cj.is_finite() {
            return None;
        }
        abs_col[j] = cj.abs();
    }
    if !delta0.is_finite() {
        return None;
    }
    let mut dual_val = delta0;
    let mut dual_abs = delta0.abs();
    for t in 0..n_terms {
        let yt = y[t];
        if !yt.is_finite() {
            return None;
        }
        if t != k_f && yt < 0.0 {
            return None;
        }
        if yt == 0.0 {
            continue;
        }
        let r = rows[t];
        let ay = yt.abs();
        if r < m_poly {
            let ar = &mws.a_flat[r * p..(r + 1) * p];
            let br = mws.b_flat[r];
            let er = mws.row_err_flat[r];
            if !br.is_finite() || !er.is_finite() {
                return None;
            }
            let er_pos = er.max(0.0);
            // Explicit `+|y[k_f]| * e_f` (and `y[t] * e_t == |y[t]| * e_t` for `t != k_f`).
            dual_val = fmadd(yt, br, dual_val);
            dual_val = fmadd(ay, er_pos, dual_val);
            dual_abs = fmadd(ay, br.abs() + er_pos, dual_abs);
            for j in 0..p {
                let aj = ar[j];
                if !aj.is_finite() {
                    return None;
                }
                sum_ya[j] = fmadd(yt, aj, sum_ya[j]);
                abs_col[j] = fmadd(ay, aj.abs(), abs_col[j]);
            }
        } else {
            if !fv.has_unit_box || t == k_f {
                return None;
            }
            let o = r - m_poly;
            if o >= 2 * p {
                return None;
            }
            let dim = o >> 1;
            let is_pos = (o & 1) == 0;
            let br = if is_pos {
                fv.cert_ub[dim]
            } else {
                -fv.cert_lb[dim]
            };
            if !br.is_finite() {
                return None;
            }
            dual_val = fmadd(yt, br, dual_val);
            dual_abs = fmadd(ay, br.abs(), dual_abs);
            if is_pos {
                sum_ya[dim] += yt;
            } else {
                sum_ya[dim] -= yt;
            }
            abs_col[dim] += ay;
        }
    }
    let eps_dual = gamma * dual_abs;
    let mut e_vec = [0.0f64; 32];
    let mut e_l1 = 0.0f64;
    let mut res_ub = 0.0f64;
    let mut res_abs = 0.0f64;
    for j in 0..p {
        let ej = c[j] - sum_ya[j];
        if !ej.is_finite() {
            return None;
        }
        e_vec[j] = ej;
        e_l1 += ej.abs();
        let tj = if ej >= 0.0 {
            ej * bx_hi[j]
        } else {
            ej * bx_lo[j]
        };
        let rj = bx_lo[j].abs().max(bx_hi[j].abs());
        let err_j = gamma * abs_col[j] * rj;
        res_ub += tj + err_j;
        res_abs += tj.abs() + err_j;
    }
    let ub = dual_val + res_ub + eps_dual + gamma * res_abs;
    (ub.is_finite() && e_l1.is_finite()).then_some((ub, e_vec, e_l1))
}

/// Exact Facet-Vertex Dual-Cone ratio dominance certifier (`neg_cnt == 0` + 1-step `f32` IR,
/// and `neg_cnt == 1` 1-step `U` repair along edge `d = -bt[s*][..][k_neg]` + 1-step basis IR).
#[allow(clippy::too_many_arguments)]
fn try_certify_facet_vtx_dual_cone(
    mws: &crate::minrep::MinrepWorkspace,
    p: usize,
    on_f_mask: u8,
    kf_by_slot: &[u8; crate::minrep::FINAL_VTX_CAP],
    c: &[f64],
    delta0: f64,
    sc_l1_cone: f64,
    margin_kkt: f64,
) -> bool {
    let fv = &mws.final_vtx;
    let m_poly = fv.m_poly;
    if p == 0 || p > 32 || on_f_mask == 0 || !margin_kkt.is_finite() || !sc_l1_cone.is_finite() {
        return false;
    }

    let mut bx_lo = [0.0f64; 32];
    let mut bx_hi = [0.0f64; 32];
    let mut r_max = 1.0f64;
    for j in 0..p {
        let (lo, hi) = if fv.has_unit_box
            && fv.cert_lb[j].is_finite()
            && fv.cert_ub[j].is_finite()
            && fv.cert_lb[j] <= fv.cert_ub[j]
        {
            (fv.cert_lb[j], fv.cert_ub[j])
        } else {
            if !fv.unit_cert_bnd.is_finite() || fv.unit_cert_bnd <= 0.0 {
                return false;
            }
            (-fv.unit_cert_bnd, fv.unit_cert_bnd)
        };
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return false;
        }
        bx_lo[j] = lo;
        bx_hi[j] = hi;
        r_max = r_max.max(lo.abs()).max(hi.abs());
    }
    let margin_eff = if r_max > 1.0 {
        margin_kkt * r_max
    } else {
        margin_kkt
    };
    if !margin_eff.is_finite() {
        return false;
    }

    // Pick `s* = argmax_{s in on_f_mask} (c · x_theta[s] + delta0)`.
    let mut best_s = usize::MAX;
    let mut best_score = f64::NEG_INFINITY;
    let mut mask = on_f_mask;
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut sc = delta0;
        for j in 0..p {
            sc = fmadd(c[j], fv.x_theta[s][j] as f64, sc);
        }
        if sc.is_finite() && sc > best_score {
            best_score = sc;
            best_s = s;
        }
    }
    if best_s == usize::MAX || best_score > 1e-3 * sc_l1_cone {
        return false;
    }

    let k_f = kf_by_slot[best_s] as usize;
    let mut c32 = [0.0f32; 32];
    for j in 0..p {
        c32[j] = c[j] as f32;
    }
    let mut yhat = [0.0f32; 32];
    let mut yhat_inf = 0.0f32;
    for k in 0..p {
        let mut sum = 0.0f32;
        for j in 0..p {
            sum = fmadd_f32(fv.bt(best_s, j, k), c32[j], sum);
        }
        if !sum.is_finite() {
            return false;
        }
        yhat[k] = sum;
        yhat_inf = yhat_inf.max(sum.abs());
    }

    let neg_thr = -5e-4_f32 * yhat_inf.max(1.0_f32);
    let mut neg_cnt = 0usize;
    let mut k_neg = usize::MAX;
    for k in 0..p {
        if k == k_f {
            continue;
        }
        if yhat[k] < neg_thr {
            neg_cnt += 1;
            k_neg = k;
        }
    }
    if neg_cnt > 1 {
        return false;
    }

    let mut rows = [0usize; 33];
    for k in 0..p {
        rows[k] = fv.basis[best_s][k] as usize;
    }
    let mut y = [0.0f64; 33];

    if neg_cnt == 0 {
        for k in 0..p {
            y[k] = if k == k_f {
                yhat[k] as f64
            } else {
                (yhat[k] as f64).max(0.0)
            };
        }
        let Some((ub, e_vec, e_l1)) =
            eval_facet_vtx_ub(mws, p, &rows[..p], &y[..p], k_f, c, delta0, &bx_lo, &bx_hi)
        else {
            return false;
        };
        if ub < -margin_eff {
            return true;
        }
        if e_l1 > 1e-11 && ub - e_l1 * r_max < -margin_eff {
            let mut y_ir = [0.0f64; 32];
            for k in 0..p {
                let mut dy = 0.0f32;
                for j in 0..p {
                    dy = fmadd_f32(fv.bt(best_s, j, k), e_vec[j] as f32, dy);
                }
                if !dy.is_finite() {
                    return false;
                }
                let val = y[k] + (dy as f64);
                y_ir[k] = if k == k_f { val } else { val.max(0.0) };
            }
            if let Some((ub_ir, _, _)) = eval_facet_vtx_ub(
                mws,
                p,
                &rows[..p],
                &y_ir[..p],
                k_f,
                c,
                delta0,
                &bx_lo,
                &bx_hi,
            ) {
                return ub_ir < -margin_eff;
            }
        }
        return false;
    }

    // Case `neg_cnt == 1` (`k_neg != k_f`): 1-step `U` repair along edge `d = -bt[s*][..][k_neg]`.
    let mut d_edge = [0.0f32; 32];
    for j in 0..p {
        d_edge[j] = -fv.bt(best_s, j, k_neg);
    }
    let in_basis = |r_cand: usize| -> bool {
        for k in 0..p {
            if rows[k] == r_cand {
                return true;
            }
        }
        false
    };
    let mut best_r = usize::MAX;
    let mut best_ratio = f32::INFINITY;
    for &r in &mws.kept {
        if r >= m_poly || in_basis(r) {
            continue;
        }
        let ar = &mws.a_flat[r * p..(r + 1) * p];
        let mut ad = 0.0f32;
        let mut ax = 0.0f32;
        for j in 0..p {
            let aj = ar[j] as f32;
            ad = fmadd_f32(aj, d_edge[j], ad);
            ax = fmadd_f32(aj, fv.x_theta[best_s][j], ax);
        }
        if ad > 1e-6_f32 && ad.is_finite() && ax.is_finite() {
            let sr = ((mws.b_flat[r] as f32) - ax).max(0.0_f32);
            let ratio = sr / ad;
            if ratio.is_finite() && ratio < best_ratio {
                best_ratio = ratio;
                best_r = r;
            }
        }
    }
    if fv.has_unit_box {
        for side in 0..2 * p {
            let r_box = m_poly + side;
            if in_basis(r_box) {
                continue;
            }
            let dim = side >> 1;
            let is_pos = (side & 1) == 0;
            let ad = if is_pos { d_edge[dim] } else { -d_edge[dim] };
            if ad > 1e-6_f32 && ad.is_finite() {
                let br = if is_pos {
                    fv.cert_ub[dim] as f32
                } else {
                    (-fv.cert_lb[dim]) as f32
                };
                let ax = if is_pos {
                    fv.x_theta[best_s][dim]
                } else {
                    -fv.x_theta[best_s][dim]
                };
                let sr = (br - ax).max(0.0_f32);
                let ratio = sr / ad;
                if ratio.is_finite() && ratio < best_ratio {
                    best_ratio = ratio;
                    best_r = r_box;
                }
            }
        }
    }
    if best_r == usize::MAX {
        return false;
    }

    // Compute `u = -B_{s*}^{-T} a_{r*}`.
    let mut u = [0.0f32; 32];
    if best_r < m_poly {
        let ar = &mws.a_flat[best_r * p..(best_r + 1) * p];
        for k in 0..p {
            let mut sum = 0.0f32;
            for j in 0..p {
                sum = fmadd_f32(fv.bt(best_s, j, k), ar[j] as f32, sum);
            }
            if !sum.is_finite() {
                return false;
            }
            u[k] = -sum;
        }
    } else {
        let o = best_r - m_poly;
        let dim = o >> 1;
        let sgn = if (o & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        for k in 0..p {
            let uk = -sgn * fv.bt(best_s, dim, k);
            if !uk.is_finite() {
                return false;
            }
            u[k] = uk;
        }
    }
    if !(u[k_neg] > 1e-6_f32 && u[k_neg].is_finite()) {
        return false;
    }
    let lam = (-(yhat[k_neg] as f64)) / (u[k_neg] as f64);
    if !lam.is_finite() || lam <= 0.0 {
        return false;
    }
    rows[p] = best_r;
    for k in 0..p {
        if k == k_neg {
            y[k] = 0.0;
        } else {
            let val = fmadd(lam, u[k] as f64, yhat[k] as f64);
            y[k] = if k == k_f { val } else { val.max(0.0) };
        }
    }
    y[p] = lam;

    let Some((ub, e_vec, e_l1)) = eval_facet_vtx_ub(
        mws,
        p,
        &rows[..p + 1],
        &y[..p + 1],
        k_f,
        c,
        delta0,
        &bx_lo,
        &bx_hi,
    ) else {
        return false;
    };
    if ub < -margin_eff {
        return true;
    }
    if e_l1 > 1e-11 && ub - e_l1 * r_max < -margin_eff {
        let mut y_ir = [0.0f64; 33];
        for k in 0..p {
            let mut dy = 0.0f32;
            for j in 0..p {
                dy = fmadd_f32(fv.bt(best_s, j, k), e_vec[j] as f32, dy);
            }
            if !dy.is_finite() {
                return false;
            }
            let val = y[k] + (dy as f64);
            y_ir[k] = if k == k_f { val } else { val.max(0.0) };
        }
        y_ir[p] = lam;
        if let Some((ub_ir, _, _)) = eval_facet_vtx_ub(
            mws,
            p,
            &rows[..p + 1],
            &y_ir[..p + 1],
            k_f,
            c,
            delta0,
            &bx_lo,
            &bx_hi,
        ) {
            return ub_ir < -margin_eff;
        }
    }
    false
}

/// Zero-LP Columbano-Fukuda-Jones `(p-1)`-dimensional ratio-test partner filter on `clean_nondegen_facet`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prune_dominated_drops_by_ratio_with_whiten(
    prob: &NormalizedProblem<'_>,
    pre_opt: Option<&crate::kkt::ProblemKktPrecomp>,
    a_u_unit: &[f64],
    cache: &ParentFactorCache,
    cur_key: &ActiveSetKey,
    add_j: usize,
    drops: &mut SmallDrops,
    f_a: &[f64],
    f_b: f64,
    theta_c: &[f64],
    theta_f_opt: Option<&[f64]>,
    facets: &crate::minrep::FacetBatch,
    f_idx: usize,
    cached_v: Option<&SmallV>,
    minrep_ws_opt: Option<&crate::minrep::MinrepWorkspace>,
    sys_row_err_opt: Option<&[f64]>,
    mut cached_drop_raw_opt: Option<&mut [u8]>,
) -> usize {
    let (k, n_red, p) = (cache.active_ineq.len(), prob.n_red, prob.p_eff);
    let n_drops = drops.len();
    let eff_cond_lh = pre_opt.map_or_else(|| prob.cond_l_h.max(1.0), |pre| pre.eff_cond_lh(prob));
    if !cache.valid
        || cache.parent_key != *cur_key
        || !FactorReusePolicy::can_cache_fresh(
            cache.factor_is_upper,
            cache.min_d,
            cache.inv_r_fro2,
            eff_cond_lh,
            prob.cond_l_h,
        )
        || n_red == 0
        || n_drops < 2
        || k < 2
        || p < 2
        || cache.l_a.len() < k * k
        || cache.g_lam_tilde.len() < k
        || cache.f_lam_tilde.len() < k * p
        || a_u_unit.len() != prob.m_ineq * n_red
        || add_j >= prob.m_ineq
        || theta_c.len() != p
        || f_a.len() != p
        || !f_b.is_finite()
        || !f_a.iter().all(|v| v.is_finite())
    {
        return 0;
    }
    let mut p_stack = [0.0f64; 48];
    let mut p_heap = Vec::new();
    let p_buf: &mut [f64] = if p <= 16 {
        &mut p_stack[..3 * p]
    } else {
        p_heap.resize(3 * p, 0.0);
        &mut p_heap[..]
    };
    let (th0, p_rest) = p_buf.split_at_mut(p);
    let (lo_b, hi_b) = p_rest.split_at_mut(p);

    // Heuristic O(p) point `th0` on/near facet `f_idx` (used ONLY to select `win0`;
    // all certification bounds below are global over the facet and independent of `th0`!).
    let mut th0_ok = false;
    if let Some(tf) = theta_f_opt {
        if tf.len() == p && tf.iter().all(|v| v.is_finite()) {
            th0.copy_from_slice(tf);
            th0_ok = true;
        }
    }
    if !th0_ok {
        if let Some(wf) = facets.witness(f_idx) {
            if wf.len() == p {
                let dist = f_b - (0..p).fold(0.0f64, |s, d| fmadd(f_a[d], theta_c[d], s));
                let v_w = (0..p).fold(0.0f64, |s, d| fmadd(f_a[d], wf[d], s)) - f_b;
                if dist.is_finite() && v_w.is_finite() && dist > 0.0 && v_w > 0.0 {
                    let t = dist / (dist + v_w);
                    if t.is_finite() {
                        let omt = 1.0 - t;
                        let mut all_fin = true;
                        for d in 0..p {
                            let val = fmadd(t, wf[d], omt * theta_c[d]);
                            if !val.is_finite() {
                                all_fin = false;
                                break;
                            }
                            th0[d] = val;
                        }
                        th0_ok = all_fin;
                    }
                }
            }
        }
    }
    if !th0_ok {
        let tj = f_b - (0..p).fold(0.0f64, |s, d| fmadd(f_a[d], theta_c[d], s));
        if !tj.is_finite() {
            return 0;
        }
        for d in 0..p {
            let val = fmadd(tj, f_a[d], theta_c[d]);
            if !val.is_finite() {
                return 0;
            }
            th0[d] = val;
        }
    }

    let mut k_stack = [0.0f64; 96];
    let mut k_heap = Vec::new();
    let v: &[f64] = if let Some(sv) = cached_v.and_then(SmallV::as_slice).filter(|s| s.len() == k) {
        sv
    } else {
        let k_buf: &mut [f64] = if k <= 32 {
            &mut k_stack[..3 * k]
        } else {
            k_heap.resize(3 * k, 0.0);
            &mut k_heap[..]
        };
        let (c, k_rest) = k_buf.split_at_mut(k);
        let (v0, v_mut) = k_rest.split_at_mut(k);
        let row_j = &a_u_unit[add_j * n_red..(add_j + 1) * n_red];
        for r in 0..k {
            let rr = &a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
            c[r] = (0..n_red).fold(0.0f64, |s, col| fmadd(rr[col], row_j[col], s));
        }
        cache.solve_gram(c, v0, v_mut);
        &*v_mut
    };
    let mut v_inf = 0.0f64;
    let mut v_l1 = 0.0f64;
    for &x in v.iter() {
        if !x.is_finite() {
            return 0;
        }
        let ax = x.abs();
        v_inf = v_inf.max(ax);
        v_l1 += ax;
    }
    if !v_inf.is_finite() || !v_l1.is_finite() {
        return 0;
    }
    let eq_drift = if prob.raw.n_eq == 0 {
        0.0
    } else {
        let Some(pre) = pre_opt else {
            return 0;
        };
        let Some(eq) = pre.eq.as_ref() else {
            return 0;
        };
        if prob.raw.n_eq != prob.rank_eq
            || !eq.valid
            || !eq.eq_farkas_drift.is_finite()
            || eq.eq_farkas_drift < 0.0
            || eq.eq_farkas_drift >= 1e-4
        {
            return 0;
        }
        eq.eq_farkas_drift
    };
    let cond_lh = prob.cond_l_h.max(1.0);
    let gen_scale = 1.0 + (cache.gen as f64);
    let dim_fac = 16.0_f64.max((3 * k + n_red + p + 8) as f64);
    let measured_whiten = pre_opt.and_then(|pre| {
        (!pre.h_red_is_diag && pre.whiten_err.valid).then_some((pre, &pre.whiten_err))
    });
    let (c_g_op, err_v_b) = if let Some((_, we)) = measured_whiten {
        let cg = (we.eps_gram * (k as f64).max(1.0))
            .max(we.eps_rhs * (k as f64).sqrt().max(1.0))
            .max(dim_fac * f64::EPSILON)
            + eq_drift;
        let eb = 1e-12 * we.whiten_cond_eff * v_inf.max(1.0);
        (cg, eb)
    } else {
        let cg = dim_fac * f64::EPSILON * cond_lh * cond_lh + eq_drift;
        let eb = 1e-12 * cond_lh * v_inf.max(1.0);
        (cg, eb)
    };
    if !(c_g_op * gen_scale * cache.inv_r_fro2 < 0.05) {
        return 0;
    }
    let amp_c = 1.1 * c_g_op * gen_scale * cache.inv_r_fro2.max(v_l1).max(1.0);
    if !amp_c.is_finite() {
        return 0;
    }
    let err_v_a = amp_c * v_inf.max(1.0);
    if !err_v_a.is_finite() || !err_v_b.is_finite() {
        return 0;
    }
    let err_v_generic = err_v_a.max(err_v_b);
    let err_v = if k == n_red {
        let eps_a_whiten = if let Some(pre) = pre_opt {
            if pre.h_diag_safe {
                higham_gamma(n_red + 6)
            } else if !pre.h_red_is_diag && pre.whiten_err.valid {
                pre.whiten_err.eps_au_max
            } else {
                return 0;
            }
        } else {
            higham_gamma(n_red + 6) * cond_lh
        };
        let Some(err_v_sq) =
            square_v_err_bound(a_u_unit, cache, add_j, v, v_l1, eps_a_whiten + eq_drift)
        else {
            return 0;
        };
        if pre_opt.is_some() {
            err_v_sq
        } else {
            err_v_generic.max(err_v_sq)
        }
    } else {
        err_v_generic
    };
    let min_safe_vr = (1e4 * err_v).max(1e-8 * v_inf.max(1.0));
    if !err_v.is_finite() || !min_safe_vr.is_finite() {
        return 0;
    }
    let Some(alpha_len) = n_drops.checked_mul(p) else {
        return 0;
    };
    let mut alpha_stack = [0.0f64; 32 * 16];
    let mut alpha_heap = Vec::new();
    let alpha: &mut [f64] = if n_drops <= 32 && p <= 16 {
        &mut alpha_stack[..alpha_len]
    } else {
        alpha_heap.resize(alpha_len, 0.0);
        &mut alpha_heap[..]
    };
    let mut beta_stack = [0.0f64; 32];
    let mut beta_heap = Vec::new();
    let beta: &mut [f64] = if n_drops <= 32 {
        &mut beta_stack[..n_drops]
    } else {
        beta_heap.resize(n_drops, 0.0);
        &mut beta_heap[..]
    };
    let mut inv_v_stack = [0.0f64; 32];
    let mut inv_v_heap = Vec::new();
    let inv_v: &mut [f64] = if n_drops <= 32 {
        &mut inv_v_stack[..n_drops]
    } else {
        inv_v_heap.resize(n_drops, 0.0);
        &mut inv_v_heap[..]
    };
    let mut ok_stack = [false; 32];
    let mut ok_heap = Vec::new();
    let ok_r: &mut [bool] = if n_drops <= 32 {
        &mut ok_stack[..n_drops]
    } else {
        ok_heap.resize(n_drops, false);
        &mut ok_heap[..]
    };
    let (mut win0, mut best_phi, mut n_valid, mut max_rel_err) =
        (usize::MAX, f64::INFINITY, 0usize, 0.0f64);
    for idx in 0..n_drops {
        let d_id = drops.get(idx);
        let Some(pos) = cache.active_ineq.iter().position(|&x| x == d_id) else {
            continue;
        };
        let vr = v[pos];
        if !vr.is_finite() || vr <= min_safe_vr {
            continue;
        }
        let inv_vr = 1.0 / vr;
        let bi = cache.g_lam_tilde[pos] * inv_vr;
        if !inv_vr.is_finite() || !bi.is_finite() {
            continue;
        }
        let mut phi = bi;
        let mut all_ad_finite = true;
        let a_row = &mut alpha[idx * p..(idx + 1) * p];
        for d in 0..p {
            let ad = -cache.f_lam_tilde[pos * p + d] * inv_vr;
            if !ad.is_finite() {
                all_ad_finite = false;
                break;
            }
            a_row[d] = ad;
            phi = fmadd(-ad, th0[d], phi);
        }
        if !all_ad_finite || !phi.is_finite() {
            continue;
        }
        let rel_err = err_v * inv_vr;
        if !rel_err.is_finite() {
            continue;
        }
        beta[idx] = bi;
        inv_v[idx] = inv_vr;
        ok_r[idx] = true;
        n_valid += 1;
        max_rel_err = max_rel_err.max(rel_err);
        if phi < best_phi {
            best_phi = phi;
            win0 = idx;
        }
    }
    if n_valid < 2 || win0 == usize::MAX || !max_rel_err.is_finite() {
        return 0;
    }
    let is_drop_visited = |idx: usize, dr_opt: Option<&[u8]>| -> bool {
        dr_opt.is_some_and(|dr| {
            dr.get(idx).copied().is_some_and(|rb| {
                rb != 0
                    && rb != 0xFF
                    && crate::visited::VisitedEntry(rb).state()
                        != crate::visited::CellState::ZeroOrSubEps
            })
        })
    };
    let has_target = (0..n_drops).any(|idx| {
        ok_r[idx] && idx != win0 && !is_drop_visited(idx, cached_drop_raw_opt.as_deref())
    });
    if !has_target {
        return 0;
    }

    let mut max_w_act = 1.0f64;
    let mut lam_all_box = 0.0f64;
    for r in 0..k {
        if let Some((pre, _)) = measured_whiten {
            if let Some(&ws_i) = pre.w_input_scale.get(cache.active_ineq[r]) {
                if !ws_i.is_finite() {
                    return 0;
                }
                max_w_act = max_w_act.max(ws_i);
            }
        }
        let g_r = cache.g_lam_tilde[r];
        if !g_r.is_finite() {
            return 0;
        }
        let mut lb = g_r.abs();
        let row = &cache.f_lam_tilde[r * p..(r + 1) * p];
        for &val in row {
            if !val.is_finite() {
                return 0;
            }
            lb += val.abs();
        }
        lam_all_box += lb;
        if !lam_all_box.is_finite() {
            return 0;
        }
    }
    let err_lam_a = amp_c * (max_w_act + lam_all_box);
    let err_lam_b = 1e-12 * (1.0 + lam_all_box);
    if !err_lam_a.is_finite() || !err_lam_b.is_finite() {
        return 0;
    }
    let err_lam = err_lam_a.max(err_lam_b);
    if !err_lam.is_finite() || err_lam < 0.0 {
        return 0;
    }
    let tau_eff = 1e-8_f64
        .max(100.0 * max_rel_err)
        .max(16.0 * (p as f64) * f64::EPSILON);
    if !tau_eff.is_finite() {
        return 0;
    }
    let aw0 = &alpha[win0 * p..(win0 + 1) * p];
    let bw0 = beta[win0];
    let inv_v_w0 = inv_v[win0];
    let mut alpha_l1_w0 = 0.0f64;
    for &a in aw0 {
        alpha_l1_w0 += a.abs();
    }
    if !inv_v_w0.is_finite() || !alpha_l1_w0.is_finite() {
        return 0;
    }
    let f_err_opt: Option<f64> = minrep_ws_opt
        .and_then(|mws| {
            let r_f = *mws.kept.get(f_idx)?;
            if r_f < mws.orig_rows.len()
                && r_f < mws.row_err_flat.len()
                && mws.orig_rows[r_f] == facets.orig_rows[f_idx]
            {
                let e = mws.row_err_flat[r_f];
                (e.is_finite() && e >= 0.0).then_some(e)
            } else {
                None
            }
        })
        .or_else(|| {
            let orig = *facets.orig_rows.get(f_idx)?;
            let e = *sys_row_err_opt?.get(orig)?;
            (e.is_finite() && e >= 0.0).then_some(e)
        });
    if let Some(f_err) = f_err_opt {
        let init_bnd = match minrep_ws_opt {
            Some(mws) => {
                let b_ws = if mws.max_box_err.is_finite() && mws.max_box_err > 0.0 {
                    1.0 + mws.max_box_err
                } else {
                    1.0
                };
                let b_fv = if mws.final_vtx.len > 0 && mws.final_vtx.unit_cert_bnd.is_finite() {
                    mws.final_vtx.unit_cert_bnd.max(1.0)
                } else {
                    1.0
                };
                b_ws.max(b_fv)
            }
            None => 1.0,
        };
        lo_b.fill(-init_bnd);
        hi_b.fill(init_bnd);

        // Fast zero-division 1-pass axis-aligned facet scan (cheap across all problem sizes).
        for ri in 0..facets.len() {
            let er_opt = minrep_ws_opt
                .and_then(|mws| {
                    let &r_ws = mws.kept.get(ri)?;
                    if r_ws < mws.orig_rows.len()
                        && r_ws < mws.row_err_flat.len()
                        && mws.orig_rows[r_ws] == facets.orig_rows[ri]
                    {
                        let e = mws.row_err_flat[r_ws];
                        e.is_finite().then_some(e.max(0.0))
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    let orig = *facets.orig_rows.get(ri)?;
                    let e = *sys_row_err_opt?.get(orig)?;
                    e.is_finite().then_some(e.max(0.0))
                });
            let Some(er) = er_opt else {
                continue;
            };
            let ar = facets.normal(ri);
            let mut nz_cnt = 0usize;
            let mut nz_d = 0usize;
            let mut rem_small = 0.0f64;
            for d in 0..p {
                let v = ar[d];
                if !v.is_finite() {
                    nz_cnt = 2;
                    break;
                }
                let av = v.abs();
                if av > 1e-12 {
                    nz_cnt += 1;
                    nz_d = d;
                    if nz_cnt > 1 {
                        break;
                    }
                } else if av > 0.0 {
                    rem_small = fmadd(av, lo_b[d].abs().max(hi_b[d].abs()), rem_small);
                }
            }
            if nz_cnt == 1 {
                let ad = ar[nz_d];
                let u64_half = 0.5 * f64::EPSILON;
                let br = facets.rhs[ri];
                let rhs = br
                    + er
                    + 4.0 * u64_half * (br.abs() + er)
                    + rem_small * (1.0 + higham_gamma(p + 4));
                if rhs.is_finite() {
                    let q = rhs / ad;
                    if q.is_finite() {
                        let q_pad = 8.0 * u64_half * (q.abs() + 1.0) + 1e-15;
                        if ad > 0.0 {
                            let ub = q + q_pad;
                            if ub.is_finite() {
                                hi_b[nz_d] = hi_b[nz_d].min(ub);
                            }
                        } else {
                            let lb = q - q_pad;
                            if lb.is_finite() {
                                lo_b[nz_d] = lo_b[nz_d].max(lb);
                            }
                        }
                    }
                }
            }
        }

        // 2-pass strict `f64` interval FBBT across ALL minimal facets + reverse facet equality
        // `-f_a^T theta <= -f_b + f_err`: gated to large problems (`m_ineq > 64 && n_drops >= 6`)
        // so high-dim oblique facets (`m > 64`) get full tightening while small problems
        // (`m <= 64`) pay zero `f64` divisions.
        if prob.m_ineq > 64 && n_drops >= 6 {
            let u64_half = 0.5 * f64::EPSILON;
            let g_p6 = higham_gamma(p + 6);
            let apply_fbbt_ineq = |ar: &[f64],
                                   br: f64,
                                   er: f64,
                                   neg: bool,
                                   lo_b: &mut [f64],
                                   hi_b: &mut [f64]|
             -> bool {
                if !br.is_finite() || !er.is_finite() || er < 0.0 {
                    return true;
                }
                let rhs = if neg { -br + er } else { br + er };
                if !rhs.is_finite() {
                    return true;
                }
                let mut s_min = 0.0f64;
                let mut abs_sum = 0.0f64;
                for j in 0..p {
                    let aj = if neg { -ar[j] } else { ar[j] };
                    if !aj.is_finite() {
                        return true;
                    }
                    let term = if aj >= 0.0 {
                        aj * lo_b[j]
                    } else {
                        aj * hi_b[j]
                    };
                    let mag = aj.abs() * lo_b[j].abs().max(hi_b[j].abs());
                    s_min += term;
                    abs_sum += mag;
                }
                if !s_min.is_finite() || !abs_sum.is_finite() {
                    return true;
                }
                let base_pad = g_p6 * abs_sum + 4.0 * u64_half * (br.abs() + er);
                for d in 0..p {
                    let ad = if neg { -ar[d] } else { ar[d] };
                    let ad_abs = ad.abs();
                    if ad_abs <= 1e-9 {
                        continue;
                    }
                    let term_d = if ad >= 0.0 {
                        ad * lo_b[d]
                    } else {
                        ad * hi_b[d]
                    };
                    let rem_min = s_min - term_d;
                    let rem_pad = base_pad + 4.0 * u64_half * (s_min.abs() + term_d.abs());
                    let rhs_d = (rhs - rem_min) + rem_pad;
                    if !rhs_d.is_finite() {
                        continue;
                    }
                    let q = rhs_d / ad;
                    if !q.is_finite() {
                        continue;
                    }
                    let q_pad = 8.0 * u64_half * (q.abs() + 1.0) + 1e-15;
                    if ad > 0.0 {
                        let ub = q + q_pad;
                        if ub.is_finite() && ub < hi_b[d] {
                            hi_b[d] = ub;
                        }
                    } else {
                        let lb = q - q_pad;
                        if lb.is_finite() && lb > lo_b[d] {
                            lo_b[d] = lb;
                        }
                    }
                    if lo_b[d] > hi_b[d] {
                        return false;
                    }
                }
                true
            };

            for _pass in 0..2 {
                if !apply_fbbt_ineq(f_a, f_b, f_err, true, lo_b, hi_b) {
                    return 0;
                }
                for ri in 0..facets.len() {
                    let er_opt = minrep_ws_opt
                        .and_then(|mws| {
                            let &r_ws = mws.kept.get(ri)?;
                            if r_ws < mws.orig_rows.len()
                                && r_ws < mws.row_err_flat.len()
                                && mws.orig_rows[r_ws] == facets.orig_rows[ri]
                            {
                                let e = mws.row_err_flat[r_ws];
                                e.is_finite().then_some(e.max(0.0))
                            } else {
                                None
                            }
                        })
                        .or_else(|| {
                            let orig = *facets.orig_rows.get(ri)?;
                            let e = *sys_row_err_opt?.get(orig)?;
                            e.is_finite().then_some(e.max(0.0))
                        });
                    let Some(er) = er_opt else {
                        continue;
                    };
                    if !apply_fbbt_ineq(facets.normal(ri), facets.rhs[ri], er, false, lo_b, hi_b) {
                        return 0;
                    }
                }
            }
        }
        for d in 0..p {
            if !lo_b[d].is_finite() || !hi_b[d].is_finite() || lo_b[d] > hi_b[d] {
                return 0;
            }
        }
    }

    let mut vtx_ctx_lazy: Option<
        Option<(
            &crate::minrep::MinrepWorkspace,
            u8,
            [u8; crate::minrep::FINAL_VTX_CAP],
        )>,
    > = None;
    let mut pruned = 0usize;
    let mut write = 0usize;
    for idx in 0..n_drops {
        let mut kill = false;
        let d_id = drops.get(idx);
        let skip_already_visited = is_drop_visited(idx, cached_drop_raw_opt.as_deref());
        if ok_r[idx] && idx != win0 && !skip_already_visited {
            let ai = &alpha[idx * p..(idx + 1) * p];
            let (mut alpha_l1_i, mut gam) = (0.0f64, 0.0f64);
            let mut finite_ok = true;
            for d in 0..p {
                let cdd = ai[d] - aw0[d];
                if !cdd.is_finite() {
                    finite_ok = false;
                    break;
                }
                alpha_l1_i += ai[d].abs();
                gam = fmadd(f_a[d], cdd, gam);
            }
            if finite_ok && alpha_l1_i.is_finite() && gam.is_finite() {
                let sc_l1_base = 1.0 + bw0.abs() + beta[idx].abs() + alpha_l1_w0 + alpha_l1_i;
                let inv_v_idx = inv_v[idx];
                let aabb_killed = if let Some(f_err) = f_err_opt {
                    let mut boxhi = 0.0f64;
                    let mut box_ok = true;
                    for d in 0..p {
                        let cdd = ai[d] - aw0[d];
                        let vp = fmadd(-gam, f_a[d], cdd);
                        if !vp.is_finite() {
                            box_ok = false;
                            break;
                        }
                        boxhi += if vp >= 0.0 {
                            vp * hi_b[d]
                        } else {
                            vp * lo_b[d]
                        };
                    }
                    let dp = fmadd(gam, f_b, bw0 - beta[idx]);
                    let sc_l1 = sc_l1_base + (gam * f_b).abs();
                    let margin = tau_eff * sc_l1 + err_lam * (inv_v_w0 + inv_v_idx);
                    let sum_hi = dp + boxhi + gam.abs() * f_err;
                    box_ok
                        && boxhi.is_finite()
                        && dp.is_finite()
                        && sc_l1.is_finite()
                        && inv_v_idx.is_finite()
                        && margin.is_finite()
                        && sum_hi.is_finite()
                        && sum_hi < -margin
                } else {
                    false
                };
                if aabb_killed {
                    kill = true;
                } else if p <= 32 && inv_v_idx.is_finite() {
                    let vtx_ref = vtx_ctx_lazy.get_or_insert_with(|| {
                        minrep_ws_opt.and_then(|mws| {
                            let fv = &mws.final_vtx;
                            if fv.len == 0
                                || fv.p as usize != p
                                || !(2..=crate::minrep::MAX_P_F32).contains(&p)
                            {
                                return None;
                            }
                            let r_f = *mws.kept.get(f_idx)?;
                            if r_f >= fv.m_poly
                                || fv.m_poly * p > mws.a_flat.len()
                                || fv.m_poly > mws.b_flat.len()
                                || fv.m_poly > mws.row_err_flat.len()
                            {
                                return None;
                            }
                            let af_ws = &mws.a_flat[r_f * p..(r_f + 1) * p];
                            if (mws.b_flat[r_f] - f_b).abs() > 1e-12
                                || (0..p).any(|d| (af_ws[d] - f_a[d]).abs() > 1e-12)
                            {
                                return None;
                            }
                            let mut on_f_mask = 0u8;
                            let mut kf_by_slot = [0u8; crate::minrep::FINAL_VTX_CAP];
                            let r_f_u16 = r_f as u16;
                            let n_vtx = (fv.len as usize).min(crate::minrep::FINAL_VTX_CAP);
                            for s in 0..n_vtx {
                                for k_slot in 0..p {
                                    if fv.basis[s][k_slot] == r_f_u16 {
                                        on_f_mask |= 1u8 << s;
                                        kf_by_slot[s] = k_slot as u8;
                                        break;
                                    }
                                }
                            }
                            (on_f_mask != 0).then_some((mws, on_f_mask, kf_by_slot))
                        })
                    });
                    if let Some((mws, on_f_mask, ref kf_by_slot)) = *vtx_ref {
                        let mut c_diff = [0.0f64; 32];
                        for d in 0..p {
                            c_diff[d] = ai[d] - aw0[d];
                        }
                        let delta0 = bw0 - beta[idx];
                        let margin_kkt = tau_eff * sc_l1_base + err_lam * (inv_v_w0 + inv_v_idx);
                        if delta0.is_finite()
                            && margin_kkt.is_finite()
                            && try_certify_facet_vtx_dual_cone(
                                mws,
                                p,
                                on_f_mask,
                                kf_by_slot,
                                &c_diff[..p],
                                delta0,
                                sc_l1_base,
                                margin_kkt,
                            )
                        {
                            kill = true;
                        }
                    }
                }
            }
        }
        if kill {
            pruned += 1;
        } else {
            drops.set(write, d_id);
            if let Some(ref mut dr) = cached_drop_raw_opt {
                if write < dr.len() && idx < dr.len() {
                    dr[write] = dr[idx];
                }
            }
            write += 1;
        }
    }
    drops.truncate(write);
    pruned
}

/// Pure ordering (zero pruning!) of candidate `drops` by exact 1-exchange ratio
/// `tilde_lam_d(theta_f) / v_d` ascending for `v_d > err_v`, placing the true covering neighbor first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sort_drops_by_exact_ratio_at_theta_f(
    prob: &NormalizedProblem<'_>,
    pre: &crate::kkt::ProblemKktPrecomp,
    cache: &ParentFactorCache,
    cur_key: &ActiveSetKey,
    add_j: usize,
    theta_f: &[f64],
    drops: &mut SmallDrops,
    cached_v: Option<&SmallV>,
) -> bool {
    let (k, n_red, p) = (cache.active_ineq.len(), prob.n_red, prob.p_eff);
    if drops.len() <= 1
        || !cache.valid
        || cache.parent_key != *cur_key
        || !FactorReusePolicy::can_cache_fresh(
            cache.factor_is_upper,
            cache.min_d,
            cache.inv_r_fro2,
            pre.eff_cond_lh(prob),
            prob.cond_l_h,
        )
        || n_red == 0
        || k < 2
        || theta_f.len() != p
        || cache.l_a.len() < k * k
        || cache.g_lam_tilde.len() < k
        || cache.f_lam_tilde.len() < k * p
        || pre.a_u_unit.len() != prob.m_ineq * n_red
        || add_j >= prob.m_ineq
    {
        return false;
    }
    let mut k_stack = [0.0f64; 96];
    let mut k_heap = Vec::new();
    let v: &[f64] = if let Some(sv) = cached_v.and_then(SmallV::as_slice).filter(|s| s.len() == k) {
        sv
    } else {
        let k_buf: &mut [f64] = if k <= 32 {
            &mut k_stack[..3 * k]
        } else {
            k_heap.resize(3 * k, 0.0);
            &mut k_heap[..]
        };
        let (c, k_rest) = k_buf.split_at_mut(k);
        let (v0, v_mut) = k_rest.split_at_mut(k);
        let row_j = &pre.a_u_unit[add_j * n_red..(add_j + 1) * n_red];
        for r in 0..k {
            let rr =
                &pre.a_u_unit[cache.active_ineq[r] * n_red..(cache.active_ineq[r] + 1) * n_red];
            c[r] = (0..n_red).fold(0.0f64, |s, col| fmadd(rr[col], row_j[col], s));
        }
        cache.solve_gram(c, v0, v_mut);
        &*v_mut
    };
    let mut v_inf = 0.0f64;
    let mut v_l1 = 0.0f64;
    for &x in v.iter() {
        if !x.is_finite() {
            return false;
        }
        let ax = x.abs();
        v_inf = v_inf.max(ax);
        v_l1 += ax;
    }
    if !v_inf.is_finite() || !v_l1.is_finite() {
        return false;
    }
    let cond_lh = prob.cond_l_h.max(1.0);
    let eq_drift = if prob.raw.n_eq == 0 {
        0.0
    } else if prob.raw.n_eq == prob.rank_eq {
        pre.eq
            .as_ref()
            .filter(|eq| eq.valid && eq.eq_farkas_drift.is_finite() && eq.eq_farkas_drift >= 0.0)
            .map_or(0.0, |eq| eq.eq_farkas_drift)
    } else {
        0.0
    };
    let err_v = if k == n_red {
        let eps_a_whiten = if pre.h_diag_safe {
            higham_gamma(n_red + 6)
        } else if !pre.h_red_is_diag && pre.whiten_err.valid {
            pre.whiten_err.eps_au_max
        } else {
            higham_gamma(n_red + 6) * cond_lh
        };
        square_v_err_bound(
            &pre.a_u_unit,
            cache,
            add_j,
            v,
            v_l1,
            eps_a_whiten + eq_drift,
        )
        .unwrap_or_else(|| (1e-10 * cache.inv_r_fro2 * v_inf.max(1.0)).max(1e-10))
    } else {
        let gen_scale = 1.0 + (cache.gen as f64);
        let dim_fac = 16.0_f64.max((3 * k + n_red + p + 8) as f64);
        let c_g_op = if !pre.h_red_is_diag && pre.whiten_err.valid {
            (pre.whiten_err.eps_gram * (k as f64).max(1.0))
                .max(pre.whiten_err.eps_rhs * (k as f64).sqrt().max(1.0))
                .max(dim_fac * f64::EPSILON)
                + eq_drift
        } else {
            dim_fac * f64::EPSILON * cond_lh * cond_lh + eq_drift
        };
        (c_g_op * gen_scale * cache.inv_r_fro2.max(v_l1).max(1.0) * v_inf.max(1.0)).max(1e-10)
    };
    if !err_v.is_finite() {
        return false;
    }

    let n_drops = drops.len();
    let mut key_stack = [(0usize, 2u8, f64::INFINITY); 32];
    let mut key_heap = Vec::new();
    let keys: &mut [(usize, u8, f64)] = if n_drops <= 32 {
        &mut key_stack[..n_drops]
    } else {
        key_heap.resize(n_drops, (0usize, 2u8, f64::INFINITY));
        &mut key_heap[..]
    };
    for idx in 0..n_drops {
        let d_id = drops.get(idx);
        let entry = if let Some(pos) = cache.active_ineq.iter().position(|&x| x == d_id) {
            let lam_f = cache.g_lam_tilde[pos]
                + neumaier_dot(&cache.f_lam_tilde[pos * p..(pos + 1) * p], theta_f);
            let vd = v[pos];
            if vd > err_v && lam_f.is_finite() {
                let ratio = lam_f / vd;
                if ratio.is_finite() {
                    (d_id, 0u8, ratio)
                } else {
                    (d_id, 1u8, lam_f.abs())
                }
            } else if lam_f.is_finite() {
                (d_id, 1u8, lam_f.abs())
            } else {
                (d_id, 2u8, f64::INFINITY)
            }
        } else {
            (d_id, 2u8, f64::INFINITY)
        };
        keys[idx] = entry;
    }
    keys.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)));
    for (idx, &(d_id, _, _)) in keys.iter().enumerate() {
        drops.set(idx, d_id);
    }
    true
}

pub(crate) fn screen_inactive_add_for_parent_into(
    prob: &NormalizedProblem<'_>,
    ws: &KktWorkspace,
    cur_key: &ActiveSetKey,
    add_j: usize,
    out: &mut SmallDrops,
    out_v: Option<&mut SmallV>,
) -> InactiveAddScreenCode {
    if !ws.parent_cache.valid || ws.parent_cache.parent_key != *cur_key {
        out.clear();
        if let Some(sv) = out_v {
            sv.valid = false;
        }
        return InactiveAddScreenCode::None;
    }
    let pre = &*ws.pre;
    let eq_farkas_drift = if prob.raw.n_eq > 0 {
        if prob.raw.n_eq != prob.rank_eq {
            out.clear();
            if let Some(sv) = out_v {
                sv.valid = false;
            }
            return InactiveAddScreenCode::None;
        }
        match pre.eq.as_ref() {
            Some(eq)
                if eq.valid
                    && eq.eq_farkas_drift.is_finite()
                    && eq.eq_farkas_drift >= 0.0
                    && eq.eq_farkas_drift < 1e-4 =>
            {
                eq.eq_farkas_drift
            }
            _ => {
                out.clear();
                if let Some(sv) = out_v {
                    sv.valid = false;
                }
                return InactiveAddScreenCode::None;
            }
        }
    } else {
        0.0
    };
    let eps_a_whiten_opt = if pre.h_diag_safe {
        Some(higham_gamma(prob.n_red + 6))
    } else if !pre.h_red_is_diag && pre.whiten_err.valid {
        Some(pre.whiten_err.eps_au_max)
    } else {
        None
    };
    screen_inactive_add_into(
        prob,
        pre.eff_cond_lh(prob),
        pre.whiten_c_w(prob) + eq_farkas_drift,
        eq_farkas_drift,
        eps_a_whiten_opt,
        &pre.a_u_unit,
        &pre.a_u_norms,
        &pre.w_input_scale,
        &pre.w_const_unit,
        &pre.w_th_norms,
        &ws.parent_cache,
        add_j,
        out,
        out_v,
    )
}

#[cfg(test)]
pub fn screen_inactive_add_for_parent(
    prob: &NormalizedProblem<'_>,
    ws: &KktWorkspace,
    cur_key: &ActiveSetKey,
    add_j: usize,
) -> InactiveAddScreen {
    let mut out = SmallDrops::new();
    match screen_inactive_add_for_parent_into(prob, ws, cur_key, add_j, &mut out, None) {
        InactiveAddScreenCode::None => InactiveAddScreen::None,
        InactiveAddScreenCode::FarkasPrimalInfeasible => InactiveAddScreen::FarkasPrimalInfeasible,
        InactiveAddScreenCode::KeepDrops { pruned } => InactiveAddScreen::KeepDrops {
            survivors: out.to_vec(),
            pruned,
        },
    }
}

#[cfg(test)]
mod facet_vtx_dual_cone_tests {
    use super::*;
    use crate::minrep::{FinalVtxPool, MinrepWorkspace, FINAL_VTX_CAP};
    use empqp_core::lp::{DualSimplexLp, LpStatus};

    fn inv3(b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
            - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
        assert!(det.abs() > 1e-12, "singular test basis");
        let id = 1.0 / det;
        [
            [
                (b[1][1] * b[2][2] - b[1][2] * b[2][1]) * id,
                (b[0][2] * b[2][1] - b[0][1] * b[2][2]) * id,
                (b[0][1] * b[1][2] - b[0][2] * b[1][1]) * id,
            ],
            [
                (b[1][2] * b[2][0] - b[1][0] * b[2][2]) * id,
                (b[0][0] * b[2][2] - b[0][2] * b[2][0]) * id,
                (b[0][2] * b[1][0] - b[0][0] * b[1][2]) * id,
            ],
            [
                (b[1][0] * b[2][1] - b[1][1] * b[2][0]) * id,
                (b[0][1] * b[2][0] - b[0][0] * b[2][1]) * id,
                (b[0][0] * b[1][1] - b[0][1] * b[1][0]) * id,
            ],
        ]
    }

    fn lp_max_on_facet(
        a_rows: &[[f64; 3]],
        b_rows: &[f64],
        r_f: usize,
        c: [f64; 3],
        delta0: f64,
    ) -> f64 {
        let p = 3usize;
        let mut lp_a = Vec::new();
        let mut lp_b = Vec::new();
        for i in 0..a_rows.len() {
            lp_a.extend_from_slice(&a_rows[i]);
            lp_b.push(b_rows[i]);
        }
        // Equality `a_{r_f} · theta = b_{r_f}` via reverse inequality `-a_{r_f} · theta <= -b_{r_f}`.
        for j in 0..p {
            lp_a.push(-a_rows[r_f][j]);
        }
        lp_b.push(-b_rows[r_f]);
        // Unit box `[-1, 1]^3`.
        for j in 0..p {
            for sgn in [1.0f64, -1.0f64] {
                for d in 0..p {
                    lp_a.push(if d == j { sgn } else { 0.0 });
                }
                lp_b.push(1.0);
            }
        }
        let c_neg = [-c[0], -c[1], -c[2]];
        let mut lp = DualSimplexLp::empty();
        lp.reset_in_place(p, &c_neg, &lp_a, &lp_b);
        let res = lp.solve();
        assert_eq!(res.status, LpStatus::Optimal);
        -res.objective + delta0
    }

    #[test]
    fn test_facet_vtx_dual_cone_negative_ykf_error_guard() {
        let p = 3usize;
        let mut mws = MinrepWorkspace::new();
        mws.a_flat = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        mws.b_flat = vec![0.5, 0.5, 0.5];
        mws.row_err_flat = vec![0.0, 0.0, 0.0];
        mws.kept = vec![0, 1, 2];

        let mut fv = FinalVtxPool {
            len: 1,
            p: 3,
            has_unit_box: true,
            m_poly: 3,
            unit_cert_bnd: 1.0,
            ..FinalVtxPool::default()
        };
        fv.basis[0][0] = 0;
        fv.basis[0][1] = 1;
        fv.basis[0][2] = 2;
        fv.x_theta[0][0] = 0.5;
        fv.x_theta[0][1] = 0.5;
        fv.x_theta[0][2] = 0.5;
        for j in 0..3 {
            fv.bt_inline[0][j][j] = 1.0;
            fv.cert_lb[j] = -1.0;
            fv.cert_ub[j] = 1.0;
        }
        mws.final_vtx = fv;

        let c = [-2.0f64, 0.0, 0.0];
        let delta0 = 0.999;
        let kf_by_slot = [0u8; FINAL_VTX_CAP];
        let margin_kkt = 1e-6;
        let sc_l1 = 1.0 + 2.0 + 0.999;

        // 1) `e_f == 0.0`: certifies `ub = -1e-3 < -1e-6`!
        assert!(
            try_certify_facet_vtx_dual_cone(
                &mws,
                p,
                1u8,
                &kf_by_slot,
                &c,
                delta0,
                sc_l1,
                margin_kkt,
            ),
            "expected dual-cone cert to pass when e_f == 0"
        );

        // 2) `e_f == 1e-3`: `y_{k_f} = -2.0 < 0` gives `+|y_{k_f}| * e_f = +2e-3`, raising `ub` to `+1e-3 > 0`!
        mws.row_err_flat[0] = 1e-3;
        let mut bx_lo = [0.0f64; 32];
        let mut bx_hi = [0.0f64; 32];
        for j in 0..3 {
            bx_lo[j] = -1.0;
            bx_hi[j] = 1.0;
        }
        let (ub, _, _) = eval_facet_vtx_ub(
            &mws,
            p,
            &[0, 1, 2],
            &[-2.0, 0.0, 0.0],
            0,
            &c,
            delta0,
            &bx_lo,
            &bx_hi,
        )
        .unwrap();
        assert!(
            ub >= 9.9e-4,
            "expected explicit +|y_kf|*e_f to raise ub to >= +1e-3, got {ub}"
        );
        assert!(
            !try_certify_facet_vtx_dual_cone(
                &mws,
                p,
                1u8,
                &kf_by_slot,
                &c,
                delta0,
                sc_l1,
                margin_kkt,
            ),
            "MUST NOT falsely prune when y_kf < 0 and +|y_kf|*e_f pushes ub above boundary"
        );
    }

    #[test]
    fn test_facet_vtx_dual_cone_u_repair_vs_lp_oracle() {
        let s3 = 3.0f64.sqrt();
        let s5 = 5.0f64.sqrt();
        let s2 = 2.0f64.sqrt();
        let a_rows: [[f64; 3]; 5] = [
            [1.0 / s3, 1.0 / s3, 1.0 / s3],
            [1.0 / s5, -2.0 / s5, 0.0],
            [0.0, 1.0 / s5, -2.0 / s5],
            [-1.0 / s2, 0.0, 1.0 / s2],
            [0.0, -1.0 / s2, -1.0 / s2],
        ];
        let b_rows: [f64; 5] = [0.5 / s3, 0.4 / s5, 0.4 / s5, 0.2 / s2, 0.6 / s2];

        let b_mat = [a_rows[0], a_rows[1], a_rows[2]];
        let b_inv = inv3(b_mat);
        let mut x0 = [0.0f64; 3];
        for j in 0..3 {
            for k in 0..3 {
                x0[j] += b_inv[j][k] * b_rows[k];
            }
        }
        for r in 3..5 {
            let dot = a_rows[r][0] * x0[0] + a_rows[r][1] * x0[1] + a_rows[r][2] * x0[2];
            assert!(dot < b_rows[r] - 1e-3, "v0 must be feasible for r={r}");
        }

        // Exact optimal cone `{r0, r2, r3}` gives `neg_cnt == 1` (`k_neg == 1`) in basis `{r0, r1, r2}`.
        let mut c = [0.0f64; 3];
        for j in 0..3 {
            c[j] = 0.4 * a_rows[0][j] + 0.8 * a_rows[3][j] + 1.5 * a_rows[2][j];
        }
        let mut yhat_check = [0.0f64; 3];
        for k in 0..3 {
            for j in 0..3 {
                yhat_check[k] += b_inv[j][k] * c[j];
            }
        }
        assert!(
            yhat_check[1] < -0.1 && yhat_check[2] > 0.0,
            "expected neg_cnt == 1 at k=1, got yhat={yhat_check:?}"
        );

        let exact_max_c = lp_max_on_facet(&a_rows, &b_rows, 0, c, 0.0);

        let mut mws = MinrepWorkspace::new();
        for row in &a_rows {
            mws.a_flat.extend_from_slice(row);
        }
        mws.b_flat = b_rows.to_vec();
        mws.row_err_flat = vec![0.0; 5];
        mws.kept = vec![0, 1, 2, 3, 4];

        let mut fv = FinalVtxPool {
            len: 1,
            p: 3,
            has_unit_box: true,
            m_poly: 5,
            unit_cert_bnd: 1.0,
            ..FinalVtxPool::default()
        };
        fv.basis[0][0] = 0;
        fv.basis[0][1] = 1;
        fv.basis[0][2] = 2;
        for j in 0..3 {
            fv.x_theta[0][j] = x0[j] as f32;
            fv.cert_lb[j] = -1.0;
            fv.cert_ub[j] = 1.0;
            for k in 0..3 {
                fv.bt_inline[0][j][k] = b_inv[j][k] as f32;
            }
        }
        mws.final_vtx = fv;

        let kf_by_slot = [0u8; FINAL_VTX_CAP];
        let margin_kkt = 1e-6;

        // Strictly dominated (`exact_max = -0.05 < -margin_kkt`): 1-step U repair MUST certify!
        let delta_dom = -exact_max_c - 0.05;
        let lp_dom = lp_max_on_facet(&a_rows, &b_rows, 0, c, delta_dom);
        assert!(lp_dom < -0.049 && lp_dom > -0.051);
        let sc_dom = 1.0 + delta_dom.abs() + c.iter().map(|x| x.abs()).sum::<f64>();
        assert!(
            try_certify_facet_vtx_dual_cone(
                &mws,
                3,
                1u8,
                &kf_by_slot,
                &c,
                delta_dom,
                sc_dom,
                margin_kkt,
            ),
            "1-step U repair must certify strictly dominated oblique drop (LP oracle = {lp_dom})"
        );

        // NOT dominated (`exact_max = +0.02 > 0`): MUST refuse!
        let delta_undom = -exact_max_c + 0.02;
        let lp_undom = lp_max_on_facet(&a_rows, &b_rows, 0, c, delta_undom);
        assert!(lp_undom > 0.019);
        let sc_undom = 1.0 + delta_undom.abs() + c.iter().map(|x| x.abs()).sum::<f64>();
        assert!(
            !try_certify_facet_vtx_dual_cone(
                &mws,
                3,
                1u8,
                &kf_by_slot,
                &c,
                delta_undom,
                sc_undom,
                margin_kkt,
            ),
            "1-step U repair must refuse non-dominated oblique drop (LP oracle = {lp_undom})"
        );
    }
}
