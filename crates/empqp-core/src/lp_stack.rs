//! Zero-allocation stack-resident Phase-II Dual Simplex primitives (`StackDualSimplex64` and
//! `StackDualSimplex32`) for bounded dense linear programs `max dir^T x  s.t.  A x <= b`
//! (`d <= STACK_LP_MAX_D`).
//!
//! # Architectural Boundary
//! Pure mathematical stateless LP engines with zero heap allocation and zero offline/problem-specific
//! semantics. Callers supply constraints `A` (`m x d`) and `b` (`m`) with trailing box constraints
//! and independently verify `f64` weak-duality certificates from the extracted dual multipliers.

use crate::cpu::fmadd;
#[cfg(target_arch = "x86_64")]
use crate::cpu::CpuTier;

/// Maximum LP dimension supported by [`StackDualSimplex64`] (stack `inv_b` is `32 * 32 * 8 = 8 KiB`).
pub const STACK_LP_MAX_D: usize = 32;

/// Terminal outcome of [`StackDualSimplex64::run_phase2`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StackLpOutcome {
    /// No primal violation exceeded threshold (`sl >= -1e-9` for all non-basic rows).
    Optimal,
    /// Caller's `early_stop` callback returned `true` during iteration.
    EarlyStopped,
    /// Dual ray unbounded or numerical failure (no positive pivot / non-finite intermediate).
    DualUnbounded,
    /// Reached `max_iters` without optimality or early stop; basis remains dual-feasible.
    MaxIters,
}

/// Reusable zero-allocation stack Phase-II Dual Simplex workspace (`d <= 32`).
#[derive(Clone, Debug)]
pub struct StackDualSimplex64 {
    d: usize,
    basis: [usize; STACK_LP_MAX_D],
    inv_b: [f64; STACK_LP_MAX_D * STACK_LP_MAX_D],
    y_b: [f64; STACK_LP_MAX_D],
    x: [f64; STACK_LP_MAX_D],
    u: [f64; STACK_LP_MAX_D],
    in_bas: [u64; 4],
}

impl Default for StackDualSimplex64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl StackDualSimplex64 {
    /// Create a zeroed reusable stack simplex workspace.
    #[inline]
    pub fn new() -> Self {
        Self {
            d: 0,
            basis: [0usize; STACK_LP_MAX_D],
            inv_b: [0.0f64; STACK_LP_MAX_D * STACK_LP_MAX_D],
            y_b: [0.0f64; STACK_LP_MAX_D],
            x: [0.0f64; STACK_LP_MAX_D],
            u: [0.0f64; STACK_LP_MAX_D],
            in_bas: [0u64; 4],
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.d
    }

    #[inline]
    pub fn basis(&self) -> &[usize] {
        &self.basis[..self.d]
    }

    #[inline]
    pub fn x(&self) -> &[f64] {
        &self.x[..self.d]
    }

    #[inline]
    pub fn y_b(&self) -> &[f64] {
        &self.y_b[..self.d]
    }

    #[inline]
    pub fn inv_b(&self) -> &[f64] {
        &self.inv_b[..self.d * self.d]
    }

    #[inline]
    fn set_in_bas(&mut self, i: usize) {
        if i < 256 {
            self.in_bas[i >> 6] |= 1u64 << (i & 63);
        }
    }

    #[inline]
    fn clear_in_bas(&mut self, i: usize) {
        if i < 256 {
            self.in_bas[i >> 6] &= !(1u64 << (i & 63));
        }
    }

    #[inline]
    fn is_in_bas(&self, i: usize) -> bool {
        if i < 256 {
            (self.in_bas[i >> 6] & (1u64 << (i & 63))) != 0
        } else {
            self.basis[..self.d].contains(&i)
        }
    }

    #[inline]
    fn recompute_x(&mut self, lp_b: &[f64]) {
        let d = self.d;
        self.x[..d].fill(0.0);
        for s in 0..d {
            let bs = lp_b[self.basis[s]];
            if bs != 0.0 {
                let row = &self.inv_b[s * d..(s + 1) * d];
                for j in 0..d {
                    self.x[j] = fmadd(row[j], bs, self.x[j]);
                }
            }
        }
    }

    /// Initialize a Phase-II dual-feasible corner basis for `max dir^T x  s.t.  lp_a * x <= lp_b`,
    /// where rows `box_base + 2*k` and `box_base + 2*k + 1` encode `+x_k <= ub_k` and `-x_k <= -lb_k`.
    pub fn init_dir_box(&mut self, d: usize, box_base: usize, dir: &[f64], lp_b: &[f64]) {
        assert!((1..=STACK_LP_MAX_D).contains(&d));
        assert!(dir.len() >= d && box_base + 2 * d <= lp_b.len());
        self.d = d;
        self.inv_b[..d * d].fill(0.0);
        self.in_bas = [0u64; 4];
        for k in 0..d {
            let (sgn, off) = if dir[k] >= 0.0 {
                (1.0, 0usize)
            } else {
                (-1.0, 1usize)
            };
            let br = box_base + 2 * k + off;
            self.basis[k] = br;
            self.inv_b[k * d + k] = sgn;
            self.x[k] = sgn * lp_b[br];
            self.set_in_bas(br);
            self.y_b[k] = dir[k].abs() + 1e-7 * ((k + 1) as f64);
        }
    }

    /// Initialize a Phase-II dual-feasible Chebyshev ball basis in `d = pf + 1` dimensions
    /// (`max x[pf]  s.t.  lp_a * x <= lp_b`), where rows `box_base + 2*k` and `box_base + 2*k + 1`
    /// encode `+x_k + x[pf] <= hi_k` and `-x_k + x[pf] <= -lo_k`, with `k0 < pf` the chosen split axis.
    pub fn init_cheb_box(&mut self, pf: usize, box_base: usize, k0: usize, lp_b: &[f64]) {
        let d = pf + 1;
        assert!(pf >= 1 && d <= STACK_LP_MAX_D && k0 < pf && box_base + 2 * pf <= lp_b.len());
        self.d = d;
        self.inv_b[..d * d].fill(0.0);
        self.in_bas = [0u64; 4];
        self.basis[0] = box_base + 2 * k0;
        self.basis[1] = box_base + 2 * k0 + 1;
        self.inv_b[k0] = 0.5;
        self.inv_b[pf] = 0.5;
        self.inv_b[d + k0] = -0.5;
        self.inv_b[d + pf] = 0.5;
        self.y_b[0] = 0.5;
        self.y_b[1] = 0.5;
        let mut slot = 2usize;
        for k in 0..pf {
            if k != k0 {
                self.basis[slot] = box_base + 2 * k;
                self.inv_b[k] = -0.5;
                self.inv_b[d + k] = -0.5;
                self.inv_b[slot * d + k] = 1.0;
                self.y_b[slot] = 1e-8 * ((slot - 1) as f64);
                slot += 1;
            }
        }
        for s in 0..d {
            self.set_in_bas(self.basis[s]);
        }
        self.recompute_x(lp_b);
    }

    /// Run Phase-II Dual Simplex iterations up to `max_iters`, invoking `early_stop(self)` at the
    /// start of each iteration so callers may terminate early upon independent dual certification.
    pub fn run_phase2<F>(
        &mut self,
        lp_a: &[f64],
        lp_b: &[f64],
        m_lp: usize,
        max_iters: usize,
        mut early_stop: F,
    ) -> StackLpOutcome
    where
        F: FnMut(&Self) -> bool,
    {
        let d = self.d;
        assert!((1..=STACK_LP_MAX_D).contains(&d));
        assert!(m_lp <= lp_b.len() && lp_a.len() >= m_lp * d);
        if !self.x[..d].iter().all(|v| v.is_finite())
            || !self.y_b[..d].iter().all(|v| v.is_finite())
        {
            return StackLpOutcome::DualUnbounded;
        }
        for _it in 0..max_iters {
            if early_stop(self) {
                return StackLpOutcome::EarlyStopped;
            }
            let (mut enter, mut worst_sl) = (usize::MAX, -1e-9_f64);
            for i in 0..m_lp {
                if self.is_in_bas(i) {
                    continue;
                }
                let row = &lp_a[i * d..(i + 1) * d];
                let sl = lp_b[i] - (0..d).fold(0.0, |s, j| fmadd(row[j], self.x[j], s));
                if !sl.is_finite() {
                    return StackLpOutcome::DualUnbounded;
                }
                if sl < worst_sl {
                    worst_sl = sl;
                    enter = i;
                }
            }
            if enter == usize::MAX {
                return StackLpOutcome::Optimal;
            }
            let a_ent = &lp_a[enter * d..(enter + 1) * d];
            let (mut leave, mut min_rat) = (usize::MAX, f64::INFINITY);
            for s in 0..d {
                let us = (0..d).fold(0.0, |acc, j| fmadd(self.inv_b[s * d + j], a_ent[j], acc));
                if !us.is_finite() {
                    return StackLpOutcome::DualUnbounded;
                }
                self.u[s] = us;
                if us > 1e-11 {
                    let rat = self.y_b[s].max(0.0) / us;
                    if rat < min_rat - 1e-13
                        || ((rat - min_rat).abs() <= 1e-13
                            && leave != usize::MAX
                            && self.basis[s] < self.basis[leave])
                    {
                        min_rat = rat;
                        leave = s;
                    }
                }
            }
            if leave == usize::MAX || !min_rat.is_finite() {
                return StackLpOutcome::DualUnbounded;
            }
            let inv_piv = 1.0 / self.u[leave];
            if !inv_piv.is_finite() {
                return StackLpOutcome::DualUnbounded;
            }
            for j in 0..d {
                let v = self.inv_b[leave * d + j] * inv_piv;
                if !v.is_finite() {
                    return StackLpOutcome::DualUnbounded;
                }
                self.inv_b[leave * d + j] = v;
            }
            for r in 0..d {
                if r != leave && self.u[r] != 0.0 {
                    let ur = self.u[r];
                    for j in 0..d {
                        let lv = self.inv_b[leave * d + j];
                        let nv = fmadd(-ur, lv, self.inv_b[r * d + j]);
                        if !nv.is_finite() {
                            return StackLpOutcome::DualUnbounded;
                        }
                        self.inv_b[r * d + j] = nv;
                    }
                    let yr = fmadd(-ur, min_rat, self.y_b[r]);
                    if !yr.is_finite() {
                        return StackLpOutcome::DualUnbounded;
                    }
                    self.y_b[r] = yr.max(0.0);
                }
            }
            self.y_b[leave] = min_rat;
            let old_b = self.basis[leave];
            self.clear_in_bas(old_b);
            self.set_in_bas(enter);
            self.basis[leave] = enter;
            self.recompute_x(lp_b);
            if !self.x[..d].iter().all(|v| v.is_finite()) {
                return StackLpOutcome::DualUnbounded;
            }
        }
        StackLpOutcome::MaxIters
    }

    /// Extract non-negative basis-slot dual multipliers for objective direction `dir` (`B^{-1} dir`),
    /// falling back to the perturbed basis multipliers `y_b` if unperturbed multipliers dip below
    /// `-neg_tol`. Returns `false` if any extracted multiplier is non-finite.
    pub fn extract_basis_dual_for_dir(
        &self,
        dir: &[f64],
        neg_tol: f64,
        out_y_basis: &mut [f64],
    ) -> bool {
        let d = self.d;
        assert!((1..=STACK_LP_MAX_D).contains(&d) && dir.len() >= d && out_y_basis.len() >= d);
        let mut y_unp = [0.0f64; STACK_LP_MAX_D];
        for s in 0..d {
            y_unp[s] = (0..d).fold(0.0, |acc, j| fmadd(self.inv_b[s * d + j], dir[j], acc));
        }
        let use_unp = (0..d).all(|s| y_unp[s].is_finite() && y_unp[s] >= -neg_tol);
        for s in 0..d {
            let v = if use_unp { y_unp[s] } else { self.y_b[s] };
            if !v.is_finite() {
                return false;
            }
            out_y_basis[s] = v.max(0.0);
        }
        true
    }

    /// Scatter extracted non-negative dual multipliers for `dir` into row-indexed slice `out_y`.
    /// Returns `false` if any multiplier is non-finite or a basis row index exceeds `out_y.len()`.
    pub fn extract_dual_for_dir(&self, dir: &[f64], neg_tol: f64, out_y: &mut [f64]) -> bool {
        let d = self.d;
        let mut y_bas = [0.0f64; STACK_LP_MAX_D];
        if !self.extract_basis_dual_for_dir(dir, neg_tol, &mut y_bas[..d]) {
            return false;
        }
        out_y.fill(0.0);
        for s in 0..d {
            let bi = self.basis[s];
            if bi >= out_y.len() {
                return false;
            }
            out_y[bi] += y_bas[s];
        }
        true
    }
}

/// Maximum constraint rows supported by [`StackDualSimplex32`] (8 AVX2 lanes x 8 blocks).
pub const STACK_LP32_MAX_M: usize = 64;
/// Maximum LP dimension supported by [`StackDualSimplex32`] (4 AVX2 tiles x 8 lanes = 32).
pub const STACK_LP32_MAX_D: usize = STACK_LP_MAX_D;

/// 32-byte-aligned 64-element `f32` column buffer for AVX2 aligned loads/stores.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct AlignedF32x64(pub [f32; STACK_LP32_MAX_M]);

impl Default for AlignedF32x64 {
    #[inline]
    fn default() -> Self {
        Self([0.0f32; STACK_LP32_MAX_M])
    }
}

/// 32-byte-aligned 32-element `f32` basis buffer for AVX2 aligned loads/stores (`TILES in 1..=4`).
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct AlignedF32x32(pub [f32; STACK_LP32_MAX_D]);

impl Default for AlignedF32x32 {
    #[inline]
    fn default() -> Self {
        Self([0.0f32; STACK_LP32_MAX_D])
    }
}

/// Terminal outcome of [`StackDualSimplex32`] Phase-II Dual Simplex iterations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DualSimplex32Out {
    /// No non-basic primal violation exceeded `-1e-5`.
    Optimal,
    /// Objective variable reached or dropped below `r_stop`.
    EarlyStop,
    /// Reached `max_iters`; basis remains dual-feasible for caller weak-duality certification.
    MaxIters,
    /// Dual ray unbounded or numerical failure (`NaN` / non-finite intermediate / zero pivot).
    Failed,
}

/// Zero-allocation SoA `f32` Phase-II Dual Simplex workspace (`d <= 32`, `m_lp <= 64`)
/// with const-generic tiled AVX2+FMA (`TILES in 1..=4`) and portable scalar paths.
///
/// # Zero-Trust Note
/// All `f32` outputs MUST be independently certified in `f64` weak-duality arithmetic by callers.
#[derive(Clone, Debug)]
pub struct StackDualSimplex32 {
    pub a_cols: [AlignedF32x64; STACK_LP32_MAX_D],
    pub b_col: AlignedF32x64,
    pub mask_col: AlignedF32x64,
    pub bt_var: [AlignedF32x32; STACK_LP32_MAX_D],
    pub y_b: AlignedF32x32,
    pub x: [f32; STACK_LP32_MAX_D],
    pub basis: [usize; STACK_LP32_MAX_D],
    pub d: usize,
    pub m_lp: usize,
    pub n_blks: usize,
}

impl Default for StackDualSimplex32 {
    #[inline]
    fn default() -> Self {
        Self {
            a_cols: [AlignedF32x64::default(); STACK_LP32_MAX_D],
            b_col: AlignedF32x64::default(),
            mask_col: AlignedF32x64::default(),
            bt_var: [AlignedF32x32::default(); STACK_LP32_MAX_D],
            y_b: AlignedF32x32::default(),
            x: [0.0f32; STACK_LP32_MAX_D],
            basis: [0usize; STACK_LP32_MAX_D],
            d: 0,
            m_lp: 0,
            n_blks: 0,
        }
    }
}

impl StackDualSimplex32 {
    /// Create a zeroed reusable `f32` stack simplex workspace.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Load row-major `lp_a` (`m_lp x d`) and `lp_b` (`m_lp`) into padded SoA `f32` columns once.
    #[inline]
    pub fn load_dir_problem(&mut self, lp_a: &[f64], lp_b: &[f64], m_lp: usize, d: usize) {
        assert!(
            (1..=STACK_LP32_MAX_D).contains(&d)
                && m_lp <= STACK_LP32_MAX_M
                && lp_b.len() >= m_lp
                && lp_a.len() >= m_lp * d
        );
        self.d = d;
        self.m_lp = m_lp;
        let m_pad = (m_lp + 7) & !7;
        self.n_blks = m_pad >> 3;
        for j in 0..d {
            let col = &mut self.a_cols[j].0;
            for i in 0..m_lp {
                col[i] = lp_a[i * d + j] as f32;
            }
            col[m_lp..m_pad].fill(0.0);
        }
        for i in 0..m_lp {
            self.b_col.0[i] = lp_b[i] as f32;
        }
        self.b_col.0[m_lp..m_pad].fill(0.0);
    }

    /// Solve `max dir^T x  s.t.  lp_a * x <= lp_b` in `f32` from the loaded box corner `box_base`.
    /// Returns `Some(primal_obj_f64)` ONLY when `f32` Dual Simplex reaches `Optimal` (`worst_sl >= -1e-5`)
    /// with finite duals written into `out_y[..d]`; returns `None` on `MaxIters` or failure so callers
    /// fall back cleanly to `StackDualSimplex64` without emitting loose bounds.
    pub fn solve_dir_box_f32(
        &mut self,
        box_base: usize,
        dir: &[f64],
        max_iters: usize,
        out_y: &mut [f64; STACK_LP_MAX_D],
    ) -> Option<f64> {
        let (d, m_lp, m_pad) = (self.d, self.m_lp, self.n_blks << 3);
        assert!(
            (1..=STACK_LP32_MAX_D).contains(&d)
                && dir.len() >= d
                && box_base + 2 * d <= m_lp
                && m_lp <= STACK_LP32_MAX_M
        );
        self.mask_col.0[..m_lp].fill(0.0);
        self.mask_col.0[m_lp..m_pad].fill(f32::INFINITY);
        let clear_len = (d + 7) & !7;
        for j in 0..d {
            self.bt_var[j].0[..clear_len].fill(0.0);
        }
        self.y_b.0[..clear_len].fill(0.0);
        let mut dir_f32 = [0.0f32; STACK_LP32_MAX_D];
        for k in 0..d {
            let dk = dir[k] as f32;
            if !dk.is_finite() {
                return None;
            }
            dir_f32[k] = dk;
            let (sgn, off) = if dk >= 0.0 {
                (1.0f32, 0usize)
            } else {
                (-1.0f32, 1usize)
            };
            let br = box_base + 2 * k + off;
            self.basis[k] = br;
            self.mask_col.0[br] = f32::INFINITY;
            self.bt_var[k].0[k] = sgn;
            self.x[k] = sgn * self.b_col.0[br];
            self.y_b.0[k] = dk.abs() + 1e-6 * ((k + 1) as f32);
        }
        if !matches!(
            self.run_phase2_dispatch::<false>(max_iters, f32::NEG_INFINITY),
            DualSimplex32Out::Optimal
        ) {
            return None;
        }
        let mut y_unp = [0.0f32; STACK_LP32_MAX_D];
        let mut use_unp = true;
        for s in 0..d {
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += self.bt_var[j].0[s] * dir_f32[j];
            }
            if !acc.is_finite() || acc < -1e-4 {
                use_unp = false;
                break;
            }
            y_unp[s] = acc.max(0.0);
        }
        let mut primal_obj = 0.0f64;
        for s in 0..d {
            let v = if use_unp { y_unp[s] } else { self.y_b.0[s] };
            if !v.is_finite() {
                return None;
            }
            out_y[s] = (v as f64).max(0.0);
            primal_obj = fmadd(dir[s], self.x[s] as f64, primal_obj);
        }
        primal_obj.is_finite().then_some(primal_obj)
    }

    /// Run Phase-II Dual Simplex on preloaded `a_cols[0..pf][0..n_active]` & `b_col[0..n_active]`
    /// by appending the `2 * pf` Chebyshev box rows `[box_lo, box_hi]` in place (`d = pf + 1 <= 32`).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_cheb_box_preloaded_f32(
        &mut self,
        n_active: usize,
        pf: usize,
        box_lo: &[f64],
        box_hi: &[f64],
        r_stop: f32,
        max_iters: usize,
    ) -> DualSimplex32Out {
        let d = pf + 1;
        let m_lp = n_active + 2 * pf;
        assert!(
            pf >= 1
                && d <= STACK_LP32_MAX_D
                && m_lp <= STACK_LP32_MAX_M
                && box_lo.len() >= pf
                && box_hi.len() >= pf
        );
        self.d = d;
        self.m_lp = m_lp;
        let m_pad = (m_lp + 7) & !7;
        self.n_blks = m_pad >> 3;

        for j in 0..pf {
            self.a_cols[j].0[n_active..m_pad].fill(0.0);
        }
        let use_avx2 = {
            #[cfg(target_arch = "x86_64")]
            {
                CpuTier::active() >= CpuTier::Avx2Fma
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        if !use_avx2 {
            self.a_cols[pf].0[..m_lp].fill(1.0);
            self.a_cols[pf].0[m_lp..m_pad].fill(0.0);
        }

        let (mut k0, mut min_w) = (0usize, f64::INFINITY);
        for k in 0..pf {
            let w = box_hi[k] - box_lo[k];
            if w < min_w {
                min_w = w;
                k0 = k;
            }
            let r_hi = n_active + 2 * k;
            let r_lo = r_hi + 1;
            self.a_cols[k].0[r_hi] = 1.0;
            self.a_cols[k].0[r_lo] = -1.0;
            self.b_col.0[r_hi] = box_hi[k] as f32;
            self.b_col.0[r_lo] = (-box_lo[k]) as f32;
        }
        self.b_col.0[m_lp..m_pad].fill(0.0);
        self.mask_col.0[..m_lp].fill(0.0);
        self.mask_col.0[m_lp..m_pad].fill(f32::INFINITY);

        let clear_len = (d + 7) & !7;
        for j in 0..d {
            self.bt_var[j].0[..clear_len].fill(0.0);
        }
        self.y_b.0[..clear_len].fill(0.0);
        let b0 = n_active + 2 * k0;
        let b1 = b0 + 1;
        self.basis[0] = b0;
        self.basis[1] = b1;
        self.mask_col.0[b0] = f32::INFINITY;
        self.mask_col.0[b1] = f32::INFINITY;
        self.bt_var[k0].0[0] = 0.5;
        self.bt_var[k0].0[1] = -0.5;
        self.bt_var[pf].0[0] = 0.5;
        self.bt_var[pf].0[1] = 0.5;
        self.y_b.0[0] = 0.5;
        self.y_b.0[1] = 0.5;
        let r0 = 0.5 * (self.b_col.0[b0] + self.b_col.0[b1]);
        self.x[k0] = 0.5 * (self.b_col.0[b0] - self.b_col.0[b1]);
        self.x[pf] = r0;
        let mut slot = 2usize;
        for k in 0..pf {
            if k != k0 {
                let br = n_active + 2 * k;
                self.basis[slot] = br;
                self.mask_col.0[br] = f32::INFINITY;
                self.bt_var[k].0[0] = -0.5;
                self.bt_var[k].0[1] = -0.5;
                self.bt_var[k].0[slot] = 1.0;
                self.y_b.0[slot] = 1e-6 * ((slot - 1) as f32);
                self.x[k] = self.b_col.0[br] - r0;
                slot += 1;
            }
        }
        self.run_phase2_dispatch::<true>(max_iters, r_stop)
    }

    #[inline]
    fn recompute_x_f32(&mut self) {
        let d = self.d;
        let mut b_bas = [0.0f32; STACK_LP32_MAX_D];
        for s in 0..d {
            b_bas[s] = self.b_col.0[self.basis[s]];
        }
        for j in 0..d {
            let mut acc = 0.0f32;
            let col = &self.bt_var[j].0;
            for s in 0..d {
                acc += col[s] * b_bas[s];
            }
            self.x[j] = acc;
        }
    }

    #[inline]
    fn run_phase2_dispatch<const IS_CHEB: bool>(
        &mut self,
        max_iters: usize,
        r_stop: f32,
    ) -> DualSimplex32Out {
        #[cfg(target_arch = "x86_64")]
        {
            if CpuTier::active() >= CpuTier::Avx2Fma {
                return match (self.d + 7) >> 3 {
                    1 => unsafe { self.run_phase2_avx2_tiled::<1, IS_CHEB>(max_iters, r_stop) },
                    2 => unsafe { self.run_phase2_avx2_tiled::<2, IS_CHEB>(max_iters, r_stop) },
                    3 => unsafe { self.run_phase2_avx2_tiled::<3, IS_CHEB>(max_iters, r_stop) },
                    _ => unsafe { self.run_phase2_avx2_tiled::<4, IS_CHEB>(max_iters, r_stop) },
                };
            }
        }
        self.run_phase2_scalar(max_iters, r_stop)
    }

    fn run_phase2_scalar(&mut self, max_iters: usize, r_stop: f32) -> DualSimplex32Out {
        let (d, m_lp) = (self.d, self.m_lp);
        let obj_idx = d - 1;
        let mut u = [0.0f32; STACK_LP32_MAX_D];
        for it in 0..max_iters {
            for j in 0..d {
                if !self.x[j].is_finite() {
                    return DualSimplex32Out::Failed;
                }
            }
            if self.x[obj_idx] <= r_stop {
                return DualSimplex32Out::EarlyStop;
            }
            let (mut enter, mut worst_sl) = (usize::MAX, -1e-5_f32);
            for i in 0..m_lp {
                if self.mask_col.0[i] != 0.0 {
                    continue;
                }
                let mut sl = self.b_col.0[i];
                for j in 0..d {
                    sl -= self.a_cols[j].0[i] * self.x[j];
                }
                if !sl.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                if sl < worst_sl {
                    worst_sl = sl;
                    enter = i;
                }
            }
            if enter == usize::MAX {
                return DualSimplex32Out::Optimal;
            }
            u[..d].fill(0.0);
            for j in 0..d {
                let aej = self.a_cols[j].0[enter];
                if aej != 0.0 {
                    let col = &self.bt_var[j].0;
                    for s in 0..d {
                        u[s] += col[s] * aej;
                    }
                }
            }
            let (mut leave, mut min_rat) = (usize::MAX, f32::INFINITY);
            for s in 0..d {
                let us = u[s];
                if !us.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                if us > 1e-6 {
                    let rat = self.y_b.0[s].max(0.0) / us;
                    if rat < min_rat - 1e-7
                        || ((rat - min_rat).abs() <= 1e-7
                            && leave != usize::MAX
                            && self.basis[s] < self.basis[leave])
                    {
                        min_rat = rat;
                        leave = s;
                    }
                }
            }
            if leave == usize::MAX || !min_rat.is_finite() {
                return DualSimplex32Out::Failed;
            }
            let inv_piv = 1.0f32 / u[leave];
            if !inv_piv.is_finite() {
                return DualSimplex32Out::Failed;
            }
            for j in 0..d {
                let col = &mut self.bt_var[j].0;
                let piv_j = col[leave] * inv_piv;
                if !piv_j.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                for s in 0..d {
                    col[s] -= u[s] * piv_j;
                }
                col[leave] = piv_j;
                self.x[j] += worst_sl * piv_j;
            }
            for s in 0..d {
                self.y_b.0[s] = (self.y_b.0[s] - u[s] * min_rat).max(0.0);
            }
            self.y_b.0[leave] = min_rat;
            let old_b = self.basis[leave];
            self.mask_col.0[old_b] = 0.0;
            self.mask_col.0[enter] = f32::INFINITY;
            self.basis[leave] = enter;
            if (it & 15) == 15 {
                self.recompute_x_f32();
            }
            if !self.x[obj_idx].is_finite() {
                return DualSimplex32Out::Failed;
            }
        }
        DualSimplex32Out::MaxIters
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn run_phase2_avx2_tiled<const TILES: usize, const IS_CHEB: bool>(
        &mut self,
        max_iters: usize,
        r_stop: f32,
    ) -> DualSimplex32Out {
        use std::arch::x86_64::*;

        debug_assert!((1..=4).contains(&TILES) && (1..=TILES * 8).contains(&self.d));
        let d = self.d.min(TILES * 8);
        let n_blks = self.n_blks.min(STACK_LP32_MAX_M >> 3);
        let m_lp = self.m_lp.min(STACK_LP32_MAX_M);
        let obj_idx = d - 1;
        let n_cols = if IS_CHEB { obj_idx } else { d };
        let zero = _mm256_setzero_ps();
        let eps_u = _mm256_set1_ps(1e-6);
        let one_v = _mm256_set1_ps(1.0);
        let inf_v = _mm256_set1_ps(f32::INFINITY);
        let sign_mask = _mm256_set1_ps(-0.0);

        for it in 0..max_iters {
            let x_obj = self.x[obj_idx];
            if !x_obj.is_finite() {
                return DualSimplex32Out::Failed;
            }
            let xr_v = _mm256_set1_ps(x_obj);
            let mut x_splat = [[zero; 8]; TILES];
            for j in 0..n_cols {
                let xj = self.x[j];
                if !xj.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                x_splat[j >> 3][j & 7] = _mm256_set1_ps(xj);
            }
            if x_obj <= r_stop {
                return DualSimplex32Out::EarlyStop;
            }

            let (mut enter, mut worst_sl) = (usize::MAX, -1e-5_f32);
            let mut worst_v = _mm256_set1_ps(worst_sl);
            let mut nan_v = zero;
            let b_ptr = self.b_col.0.as_ptr();
            let m_ptr = self.mask_col.0.as_ptr();
            for blk in 0..n_blks {
                let off = blk << 3;
                let mv = _mm256_load_ps(m_ptr.add(off));
                let mut sl = _mm256_load_ps(b_ptr.add(off));
                if IS_CHEB {
                    // Column `pf` is identically `1.0` on all active/box rows.
                    sl = _mm256_sub_ps(sl, xr_v);
                }
                for j in 0..n_cols {
                    let aj = _mm256_load_ps(self.a_cols[j].0.as_ptr().add(off));
                    sl = _mm256_fnmadd_ps(aj, x_splat[j >> 3][j & 7], sl);
                }
                let is_nb = _mm256_cmp_ps::<_CMP_EQ_OQ>(mv, zero);
                let abs_sl = _mm256_andnot_ps(sign_mask, sl);
                let nb_bad = _mm256_and_ps(is_nb, _mm256_cmp_ps::<_CMP_NLT_UQ>(abs_sl, inf_v));
                nan_v = _mm256_or_ps(nan_v, nb_bad);
                sl = _mm256_blendv_ps(inf_v, sl, is_nb);
                let cmp = _mm256_cmp_ps::<_CMP_LT_OQ>(sl, worst_v);
                if _mm256_movemask_ps(cmp) != 0 {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), sl);
                    for lane in 0..8 {
                        if tmp[lane] < worst_sl {
                            worst_sl = tmp[lane];
                            enter = off + lane;
                        }
                    }
                    worst_v = _mm256_set1_ps(worst_sl);
                }
            }
            if _mm256_movemask_ps(nan_v) != 0 {
                return DualSimplex32Out::Failed;
            }
            if enter == usize::MAX {
                return DualSimplex32Out::Optimal;
            }
            if enter >= m_lp || !worst_sl.is_finite() {
                return DualSimplex32Out::Failed;
            }

            let mut u_tiles = [zero; TILES];
            if IS_CHEB {
                let ptr = self.bt_var[obj_idx].0.as_ptr();
                for t in 0..TILES {
                    u_tiles[t] = _mm256_load_ps(ptr.add(t << 3));
                }
            }
            for j in 0..n_cols {
                let aej = self.a_cols[j].0[enter];
                if aej != 0.0 {
                    let s_aej = _mm256_set1_ps(aej);
                    let ptr = self.bt_var[j].0.as_ptr();
                    for t in 0..TILES {
                        u_tiles[t] =
                            _mm256_fmadd_ps(_mm256_load_ps(ptr.add(t << 3)), s_aej, u_tiles[t]);
                    }
                }
            }

            let mut u_arr = [[0.0f32; 8]; TILES];
            let mut rat_arr = [[0.0f32; 8]; TILES];
            let mut yb_tiles = [zero; TILES];
            let yb_rptr = self.y_b.0.as_ptr();
            let mut any_pos = 0i32;
            let mut any_nan = 0i32;
            for t in 0..TILES {
                let off = t << 3;
                let ut = u_tiles[t];
                _mm256_storeu_ps(u_arr[t].as_mut_ptr(), ut);
                any_nan |= _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(ut, ut));
                let pm = _mm256_cmp_ps::<_CMP_GT_OQ>(ut, eps_u);
                any_pos |= _mm256_movemask_ps(pm);
                let ybt = _mm256_load_ps(yb_rptr.add(off));
                yb_tiles[t] = ybt;
                let safe_u = _mm256_blendv_ps(one_v, ut, pm);
                let rt =
                    _mm256_blendv_ps(inf_v, _mm256_div_ps(_mm256_max_ps(ybt, zero), safe_u), pm);
                _mm256_storeu_ps(rat_arr[t].as_mut_ptr(), rt);
            }
            if any_nan != 0 || any_pos == 0 {
                return DualSimplex32Out::Failed;
            }

            let (mut leave, mut min_rat) = (usize::MAX, f32::INFINITY);
            for s in 0..d {
                if !u_arr[s >> 3][s & 7].is_finite() {
                    return DualSimplex32Out::Failed;
                }
                let rat = rat_arr[s >> 3][s & 7];
                if rat < min_rat - 1e-7
                    || (rat.is_finite()
                        && (rat - min_rat).abs() <= 1e-7
                        && leave != usize::MAX
                        && self.basis[s] < self.basis[leave])
                {
                    min_rat = rat;
                    leave = s;
                }
            }
            if leave == usize::MAX || !min_rat.is_finite() {
                return DualSimplex32Out::Failed;
            }
            let inv_piv = 1.0f32 / u_arr[leave >> 3][leave & 7];
            if !inv_piv.is_finite() {
                return DualSimplex32Out::Failed;
            }
            for j in 0..d {
                let piv_j = self.bt_var[j].0[leave] * inv_piv;
                if !piv_j.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                let ptr = self.bt_var[j].0.as_mut_ptr();
                let sp = _mm256_set1_ps(piv_j);
                for t in 0..TILES {
                    let off = t << 3;
                    let upd = _mm256_fnmadd_ps(u_tiles[t], sp, _mm256_load_ps(ptr.add(off)));
                    _mm256_store_ps(ptr.add(off), upd);
                }
                self.bt_var[j].0[leave] = piv_j;
                self.x[j] += worst_sl * piv_j;
            }
            let sm = _mm256_set1_ps(min_rat);
            let yb_wptr = self.y_b.0.as_mut_ptr();
            for t in 0..TILES {
                let off = t << 3;
                let ybu = _mm256_max_ps(_mm256_fnmadd_ps(u_tiles[t], sm, yb_tiles[t]), zero);
                _mm256_store_ps(yb_wptr.add(off), ybu);
            }
            self.y_b.0[leave] = min_rat;
            let old_b = self.basis[leave];
            self.mask_col.0[old_b] = 0.0;
            self.mask_col.0[enter] = f32::INFINITY;
            self.basis[leave] = enter;
            if (it & 15) == 15 {
                self.recompute_x_f32();
            }
            if !self.x[obj_idx].is_finite() {
                return DualSimplex32Out::Failed;
            }
        }
        DualSimplex32Out::MaxIters
    }
}
