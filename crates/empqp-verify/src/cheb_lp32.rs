//! Implicit-box SoA `f32` Phase-II Dual Simplex (`n_active <= 128`, `d <= 32`) dedicated to
//! pairwise overlap separation in [`crate::bvh_overlap`].
//!
//! # Zero-Trust Invariant
//! All `f32` primal/dual iterates are untrusted candidate hints; callers MUST certify every
//! separation bound in exact `f64` weak-duality arithmetic before accepting separation.

#[cfg(target_arch = "x86_64")]
use empqp_core::cpu::CpuTier;
use empqp_core::lp_stack::{DualSimplex32Out, STACK_LP32_MAX_D};

/// Maximum active non-box constraint rows stored in [`FastChebSimplex32`].
pub(crate) const FAST_LP32_MAX_M: usize = 128;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct AlignedF32x128(pub(crate) [f32; FAST_LP32_MAX_M]);

impl Default for AlignedF32x128 {
    #[inline]
    fn default() -> Self {
        Self([0.0f32; FAST_LP32_MAX_M])
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct AlignedF32x32(pub(crate) [f32; STACK_LP32_MAX_D]);

impl Default for AlignedF32x32 {
    #[inline]
    fn default() -> Self {
        Self([0.0f32; STACK_LP32_MAX_D])
    }
}

/// Implicit-box SoA `f32` Phase-II Dual Simplex (`n_active <= 128`, `d <= 32`).
///
/// Coordinate box bounds `[lo, hi]` (`+x_k + r <= hi_k`, `-x_k + r <= -lo_k`) are priced
/// implicitly in `O(pf)` via `b_box` + `box_in_bas: u64` instead of occupying `2 * pf` dense
/// columns in `a_cols`, preserving full 128 active-row capacity at any `pf <= 31`. Tiny
/// `1e-10 * slot` dual tie-breaking + relative ratio test + Bland entering switch at `it >= 24`
/// prevents degenerate cycling well below `r_thresh = 1e-7`.
pub(crate) struct FastChebSimplex32 {
    pub(crate) a_cols: [AlignedF32x128; STACK_LP32_MAX_D],
    pub(crate) b_col: AlignedF32x128,
    mask_col: AlignedF32x128,
    b_box: [f32; 2 * STACK_LP32_MAX_D],
    box_in_bas: u64,
    pub(crate) bt_var: [AlignedF32x32; STACK_LP32_MAX_D],
    pub(crate) y_b: AlignedF32x32,
    pub(crate) x: [f32; STACK_LP32_MAX_D],
    pub(crate) basis: [usize; STACK_LP32_MAX_D],
    d: usize,
    n_active: usize,
    n_blks: usize,
}

impl FastChebSimplex32 {
    pub(crate) fn new_boxed() -> Box<Self> {
        Box::new(Self {
            a_cols: [AlignedF32x128::default(); STACK_LP32_MAX_D],
            b_col: AlignedF32x128::default(),
            mask_col: AlignedF32x128::default(),
            b_box: [0.0f32; 2 * STACK_LP32_MAX_D],
            box_in_bas: 0,
            bt_var: [AlignedF32x32::default(); STACK_LP32_MAX_D],
            y_b: AlignedF32x32::default(),
            x: [0.0f32; STACK_LP32_MAX_D],
            basis: [0usize; STACK_LP32_MAX_D],
            d: 0,
            n_active: 0,
            n_blks: 0,
        })
    }

    #[inline]
    fn row_rhs(&self, ri: usize) -> f32 {
        if ri < self.n_active {
            self.b_col.0[ri]
        } else {
            self.b_box[ri - self.n_active]
        }
    }

    #[inline]
    fn mark_row_mask(&mut self, ri: usize, in_bas: bool) {
        if ri < self.n_active {
            self.mask_col.0[ri] = if in_bas { f32::INFINITY } else { 0.0 };
        } else {
            let bit = 1u64 << (ri - self.n_active);
            if in_bas {
                self.box_in_bas |= bit;
            } else {
                self.box_in_bas &= !bit;
            }
        }
    }

    #[inline]
    fn recompute_x(&mut self) {
        let d = self.d;
        let mut b_bas = [0.0f32; STACK_LP32_MAX_D];
        for s in 0..d {
            b_bas[s] = self.row_rhs(self.basis[s]);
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

    /// Implicit `O(pf)` pricing over the `2 * pf` coordinate box bounds `[lo, hi]`.
    /// Returns `false` if any non-finite slack is encountered.
    #[inline]
    fn price_implicit_box(
        &self,
        pf: usize,
        n_act: usize,
        xr: f32,
        bland: bool,
        enter: &mut usize,
        worst_sl: &mut f32,
    ) -> bool {
        if bland && *enter != usize::MAX {
            return true;
        }
        for k in 0..pf {
            let xk = self.x[k];
            let bi_hi = 2 * k;
            if (self.box_in_bas & (1u64 << bi_hi)) == 0 {
                let sl = self.b_box[bi_hi] - xk - xr;
                if !sl.is_finite() {
                    return false;
                }
                if sl < *worst_sl {
                    *worst_sl = sl;
                    *enter = n_act + bi_hi;
                    if bland {
                        return true;
                    }
                }
            }
            let bi_lo = bi_hi + 1;
            if (self.box_in_bas & (1u64 << bi_lo)) == 0 {
                let sl = self.b_box[bi_lo] + xk - xr;
                if !sl.is_finite() {
                    return false;
                }
                if sl < *worst_sl {
                    *worst_sl = sl;
                    *enter = n_act + bi_lo;
                    if bland {
                        return true;
                    }
                }
            }
        }
        true
    }

    #[inline]
    fn pick_better_ratio(&self, s: usize, rat: f32, leave: &mut usize, min_rat: &mut f32) {
        let tol_r = if min_rat.is_finite() {
            1e-5 * *min_rat
        } else {
            0.0
        };
        if rat < *min_rat - tol_r
            || (rat.is_finite()
                && min_rat.is_finite()
                && (rat - *min_rat).abs() <= tol_r
                && *leave != usize::MAX
                && self.basis[s] < self.basis[*leave])
        {
            *min_rat = rat;
            *leave = s;
        }
    }

    pub(crate) fn solve_cheb_box_preloaded_f32(
        &mut self,
        n_active: usize,
        pf: usize,
        box_lo: &[f64],
        box_hi: &[f64],
        r_stop: f32,
        max_iters: usize,
    ) -> DualSimplex32Out {
        let d = pf + 1;
        debug_assert!(pf >= 1 && d <= STACK_LP32_MAX_D && n_active <= FAST_LP32_MAX_M);
        self.d = d;
        self.n_active = n_active;
        let m_pad = (n_active + 7) & !7;
        self.n_blks = m_pad >> 3;

        if n_active < m_pad {
            for j in 0..pf {
                self.a_cols[j].0[n_active..m_pad].fill(0.0);
            }
            self.b_col.0[n_active..m_pad].fill(0.0);
        }
        self.mask_col.0[..n_active].fill(0.0);
        self.mask_col.0[n_active..m_pad].fill(f32::INFINITY);

        let (mut k0, mut min_w) = (0usize, f64::INFINITY);
        for k in 0..pf {
            let w = box_hi[k] - box_lo[k];
            if w < min_w {
                min_w = w;
                k0 = k;
            }
            self.b_box[2 * k] = box_hi[k] as f32;
            self.b_box[2 * k + 1] = (-box_lo[k]) as f32;
        }
        self.box_in_bas = 0;

        let clear_len = (d + 7) & !7;
        for j in 0..d {
            self.bt_var[j].0[..clear_len].fill(0.0);
        }
        self.y_b.0[..clear_len].fill(0.0);
        let b0 = n_active + 2 * k0;
        let b1 = b0 + 1;
        self.basis[0] = b0;
        self.basis[1] = b1;
        self.box_in_bas |= (1u64 << (2 * k0)) | (1u64 << (2 * k0 + 1));
        self.bt_var[k0].0[0] = 0.5;
        self.bt_var[k0].0[1] = -0.5;
        self.bt_var[pf].0[0] = 0.5;
        self.bt_var[pf].0[1] = 0.5;
        self.y_b.0[0] = 0.5;
        self.y_b.0[1] = 0.5;
        let r0 = 0.5 * (self.b_box[2 * k0] + self.b_box[2 * k0 + 1]);
        self.x[k0] = 0.5 * (self.b_box[2 * k0] - self.b_box[2 * k0 + 1]);
        self.x[pf] = r0;
        let mut slot = 2usize;
        for k in 0..pf {
            if k != k0 {
                self.basis[slot] = n_active + 2 * k;
                self.box_in_bas |= 1u64 << (2 * k);
                self.bt_var[k].0[0] = -0.5;
                self.bt_var[k].0[1] = -0.5;
                self.bt_var[k].0[slot] = 1.0;
                self.y_b.0[slot] = 1e-10 * ((slot - 1) as f32);
                self.x[k] = self.b_box[2 * k] - r0;
                slot += 1;
            }
        }
        self.continue_phase2(r_stop, max_iters)
    }

    #[inline]
    pub(crate) fn continue_phase2(&mut self, r_stop: f32, max_iters: usize) -> DualSimplex32Out {
        #[cfg(target_arch = "x86_64")]
        {
            if CpuTier::active() >= CpuTier::Avx2Fma {
                return match (self.d + 7) >> 3 {
                    1 => unsafe { self.run_phase2_avx2::<1>(max_iters, r_stop) },
                    2 => unsafe { self.run_phase2_avx2::<2>(max_iters, r_stop) },
                    3 => unsafe { self.run_phase2_avx2::<3>(max_iters, r_stop) },
                    _ => unsafe { self.run_phase2_avx2::<4>(max_iters, r_stop) },
                };
            }
        }
        self.run_phase2_scalar(max_iters, r_stop)
    }

    fn run_phase2_scalar(&mut self, max_iters: usize, r_stop: f32) -> DualSimplex32Out {
        let (d, n_act) = (self.d, self.n_active);
        let pf = d - 1;
        let mut u = [0.0f32; STACK_LP32_MAX_D];
        for it in 0..max_iters {
            for j in 0..d {
                if !self.x[j].is_finite() {
                    return DualSimplex32Out::Failed;
                }
            }
            if self.x[pf] <= r_stop {
                return DualSimplex32Out::EarlyStop;
            }
            let bland = it >= 24;
            let (mut enter, mut worst_sl) = (usize::MAX, -1e-5_f32);
            let xr = self.x[pf];
            for i in 0..n_act {
                if self.mask_col.0[i] != 0.0 {
                    continue;
                }
                let mut sl = self.b_col.0[i] - xr;
                for j in 0..pf {
                    sl -= self.a_cols[j].0[i] * self.x[j];
                }
                if !sl.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                if sl < worst_sl {
                    worst_sl = sl;
                    enter = i;
                    if bland {
                        break;
                    }
                }
            }
            if !self.price_implicit_box(pf, n_act, xr, bland, &mut enter, &mut worst_sl) {
                return DualSimplex32Out::Failed;
            }
            if enter == usize::MAX {
                return DualSimplex32Out::Optimal;
            }
            u[..d].copy_from_slice(&self.bt_var[pf].0[..d]);
            if enter < n_act {
                for j in 0..pf {
                    let aej = self.a_cols[j].0[enter];
                    if aej != 0.0 {
                        let col = &self.bt_var[j].0;
                        for s in 0..d {
                            u[s] += col[s] * aej;
                        }
                    }
                }
            } else {
                let bi = enter - n_act;
                let col = &self.bt_var[bi >> 1].0;
                if (bi & 1) == 0 {
                    for s in 0..d {
                        u[s] += col[s];
                    }
                } else {
                    for s in 0..d {
                        u[s] -= col[s];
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
                    self.pick_better_ratio(s, rat, &mut leave, &mut min_rat);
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
            self.mark_row_mask(old_b, false);
            self.mark_row_mask(enter, true);
            self.basis[leave] = enter;
            if (it & 15) == 15 {
                self.recompute_x();
            }
            if !self.x[pf].is_finite() {
                return DualSimplex32Out::Failed;
            }
        }
        DualSimplex32Out::MaxIters
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn run_phase2_avx2<const TILES: usize>(
        &mut self,
        max_iters: usize,
        r_stop: f32,
    ) -> DualSimplex32Out {
        use std::arch::x86_64::*;

        let d = self.d.min(TILES * 8);
        let n_blks = self.n_blks.min(FAST_LP32_MAX_M >> 3);
        let n_act = self.n_active.min(FAST_LP32_MAX_M);
        let pf = d - 1;
        let zero = _mm256_setzero_ps();
        let eps_u = _mm256_set1_ps(1e-6);
        let one_v = _mm256_set1_ps(1.0);
        let inf_v = _mm256_set1_ps(f32::INFINITY);
        let sign_mask = _mm256_set1_ps(-0.0);

        for it in 0..max_iters {
            let x_obj = self.x[pf];
            if !x_obj.is_finite() {
                return DualSimplex32Out::Failed;
            }
            if x_obj <= r_stop {
                return DualSimplex32Out::EarlyStop;
            }
            let xr_v = _mm256_set1_ps(x_obj);
            let mut x_splat = [[zero; 8]; TILES];
            for j in 0..pf {
                let xj = self.x[j];
                if !xj.is_finite() {
                    return DualSimplex32Out::Failed;
                }
                x_splat[j >> 3][j & 7] = _mm256_set1_ps(xj);
            }

            let bland = it >= 24;
            let (mut enter, mut worst_sl) = (usize::MAX, -1e-5_f32);
            let mut worst_v = _mm256_set1_ps(worst_sl);
            let mut nan_v = zero;
            let b_ptr = self.b_col.0.as_ptr();
            let m_ptr = self.mask_col.0.as_ptr();
            for blk in 0..n_blks {
                let off = blk << 3;
                let mv = _mm256_load_ps(m_ptr.add(off));
                let mut sl = _mm256_sub_ps(_mm256_load_ps(b_ptr.add(off)), xr_v);
                for j in 0..pf {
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
                            if bland {
                                break;
                            }
                        }
                    }
                    if bland && enter != usize::MAX {
                        break;
                    }
                    worst_v = _mm256_set1_ps(worst_sl);
                }
            }
            if _mm256_movemask_ps(nan_v) != 0
                || !self.price_implicit_box(pf, n_act, x_obj, bland, &mut enter, &mut worst_sl)
            {
                return DualSimplex32Out::Failed;
            }
            if enter == usize::MAX {
                return DualSimplex32Out::Optimal;
            }
            if enter >= n_act + 2 * pf || !worst_sl.is_finite() {
                return DualSimplex32Out::Failed;
            }

            let mut u_tiles = [zero; TILES];
            let pf_ptr = self.bt_var[pf].0.as_ptr();
            for t in 0..TILES {
                u_tiles[t] = _mm256_load_ps(pf_ptr.add(t << 3));
            }
            if enter < n_act {
                for j in 0..pf {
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
            } else {
                let bi = enter - n_act;
                let ptr = self.bt_var[bi >> 1].0.as_ptr();
                if (bi & 1) == 0 {
                    for t in 0..TILES {
                        u_tiles[t] = _mm256_add_ps(u_tiles[t], _mm256_load_ps(ptr.add(t << 3)));
                    }
                } else {
                    for t in 0..TILES {
                        u_tiles[t] = _mm256_sub_ps(u_tiles[t], _mm256_load_ps(ptr.add(t << 3)));
                    }
                }
            }

            let mut u_arr = [[0.0f32; 8]; TILES];
            let mut rat_arr = [[0.0f32; 8]; TILES];
            let mut yb_tiles = [zero; TILES];
            let yb_rptr = self.y_b.0.as_ptr();
            let (mut any_pos, mut any_nan) = (0i32, 0i32);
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
                self.pick_better_ratio(s, rat_arr[s >> 3][s & 7], &mut leave, &mut min_rat);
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
            self.mark_row_mask(old_b, false);
            self.mark_row_mask(enter, true);
            self.basis[leave] = enter;
            if (it & 15) == 15 {
                self.recompute_x();
            }
            if !self.x[pf].is_finite() {
                return DualSimplex32Out::Failed;
            }
        }
        DualSimplex32Out::MaxIters
    }
}
