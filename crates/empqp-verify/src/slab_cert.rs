//! Dominant arrangement hyperplane selector and weak-duality `k`-DOP slab certifier.
//!
//! # Architectural Boundary
//! Accelerates [`crate::bvh_overlap`] on high-region-count polyhedral partitions by selecting shared
//! non-axis hyperplane directions across the region arrangement and computing certified upper/lower
//! directional bounds via [`empqp_core::lp_stack::StackDualSimplex32`] backed by exact IEEE-754
//! `f64` weak-duality certification (`certify_dir_upper_from_basis`) and `f64`
//! `StackDualSimplex64` / `DualSimplexLp` fallbacks.
//!
//! # Zero-Trust Invariant
//! No uncertified `f32` bound ever leaves this module: every slab bound is certified directly on
//! the exact `f64` constraints via non-negative dual multipliers `y >= 0`.

use std::collections::HashMap;
use std::time::Instant;

use empqp_core::cpu::fmadd;
use empqp_core::lp::{
    ChebStatus, DualSimplexLp, LpStatus, StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D,
};
use empqp_core::lp_stack::{StackDualSimplex32, STACK_LP32_MAX_D, STACK_LP32_MAX_M};

use crate::geometry::{proj_dir_coord, NormalizedRegion, RawNormDomain};

pub(crate) const MAX_AXIS_D: usize = STACK_LP_MAX_D - 1;
pub(crate) const MAX_EXT_D: usize = 64;

/// Exact `f64` Gaussian elimination with partial pivoting solving `B^T y = rhs` (`d <= 32`)
/// where row `s` of `B` is given by `row_fn(s, j) = B_{s, j}` -> `mat[j * d + s] = B_{s, j}`.
pub(crate) fn solve_small_linear_f64(
    mat: &mut [f64; STACK_LP32_MAX_D * STACK_LP32_MAX_D],
    rhs: &mut [f64; STACK_LP32_MAX_D],
    d: usize,
    out: &mut [f64],
) -> bool {
    debug_assert!((1..=STACK_LP32_MAX_D).contains(&d) && out.len() >= d);
    for col in 0..d {
        let (mut piv_r, mut max_a) = (col, mat[col * d + col].abs());
        for r in (col + 1)..d {
            let v = mat[r * d + col].abs();
            if v > max_a {
                max_a = v;
                piv_r = r;
            }
        }
        if !max_a.is_finite() || max_a <= 1e-13 {
            return false;
        }
        if piv_r != col {
            for k in col..d {
                mat.swap(col * d + k, piv_r * d + k);
            }
            rhs.swap(col, piv_r);
        }
        let inv_p = 1.0 / mat[col * d + col];
        for r in (col + 1)..d {
            let fac = mat[r * d + col] * inv_p;
            if fac != 0.0 {
                for k in (col + 1)..d {
                    mat[r * d + k] = fmadd(-fac, mat[col * d + k], mat[r * d + k]);
                }
                rhs[r] = fmadd(-fac, rhs[col], rhs[r]);
            }
        }
    }
    for r in (0..d).rev() {
        let mut s = rhs[r];
        for k in (r + 1)..d {
            s = fmadd(-mat[r * d + k], out[k], s);
        }
        let v = s / mat[r * d + r];
        if !v.is_finite() {
            return false;
        }
        out[r] = v;
    }
    true
}

#[derive(Default)]
pub(crate) struct SlabTightenScratch {
    lp_a: Vec<f64>,
    lp_b: Vec<f64>,
    c_vec: Vec<f64>,
    y_buf: Vec<f64>,
    stack_lp: StackDualSimplex64,
    lp32: StackDualSimplex32,
}

/// Pick up to `k_max` dominant non-axis hyperplane normals (`||v||_2 >= 1.0`) from `regions` + diagonals.
/// Clusters exact shared arrangement hyperplanes (`|cos| > 0.9999`, up to 4,096 buckets over up to
/// 4,096 sampled regions) so distinct near-parallel arrangement hyperplanes (e.g. 2-5 deg apart)
/// never blur together and remain eligible for exact 3-way BVH splits, followed by angularly spread
/// fill rounds and coordinate-pair diagonals for `pf <= 6`.
pub(crate) fn select_dominant_slab_dirs(
    dom: &RawNormDomain,
    regions: &[NormalizedRegion],
    k_max: usize,
) -> Vec<[f64; MAX_EXT_D]> {
    let (p, pf, nr) = (dom.p, dom.free_dims.len(), regions.len());
    if k_max == 0 || !(2..=MAX_AXIS_D).contains(&pf) {
        return Vec::new();
    }
    let mut buckets: Vec<([f64; MAX_EXT_D], u32)> = Vec::with_capacity(512);
    let mut g_proj = [0.0f64; MAX_EXT_D];
    let mut g_n2 = 0.0f64;
    for k in 0..pf {
        let gk = proj_dir_coord(dom.free_dims[k]);
        g_proj[k] = gk;
        g_n2 = fmadd(gk, gk, g_n2);
    }
    // Two unit vectors with `u · v > 0.9999` satisfy `||u - v||_2 < 0.0142`, so their 1D projection
    // onto `g_proj` differs by `< 0.0142 * ||g_proj||_2`. Checking bins `{b-1, b, b+1}` gives exact
    // `O(1)` lookup with zero boundary splits instead of an `O(4096)` linear scan!
    let inv_bin_w = 1.0 / (0.015 * g_n2.sqrt()).max(1e-4);
    let mut grid: HashMap<i64, Vec<usize>> = HashMap::with_capacity(512);
    let n_samp = nr.min(4096);
    for s in 0..n_samp {
        let ri = if nr <= 4096 {
            s
        } else {
            ((s as u64).wrapping_mul(2_654_435_761) % (nr as u64)) as usize
        };
        let reg = &regions[ri];
        for i in 0..reg.q {
            if !reg.valid_row[i] {
                continue;
            }
            let row = &reg.unit_a[i * p..(i + 1) * p];
            let (mut uf, mut n2, mut max_a) = ([0.0f64; MAX_EXT_D], 0.0f64, 0.0f64);
            for (k, &fj) in dom.free_dims.iter().enumerate() {
                uf[k] = row[fj];
                n2 = fmadd(uf[k], uf[k], n2);
            }
            if n2 < 0.25 {
                continue;
            }
            let inv = 1.0 / (n2.sqrt() * (1.0 - 1e-14));
            for v in &mut uf[..pf] {
                *v *= inv;
                max_a = max_a.max(v.abs());
            }
            if max_a > 0.995 {
                continue;
            }
            if let Some(fk) = (0..pf).find(|&k| uf[k].abs() > 1e-6) {
                if uf[fk] < 0.0 {
                    for v in &mut uf[..pf] {
                        *v = -*v;
                    }
                }
            }
            let pv = (0..pf).fold(0.0f64, |s, k| fmadd(g_proj[k], uf[k], s));
            let bin = (pv * inv_bin_w).floor() as i64;
            let mut matched = None;
            'probe: for db in -1..=1 {
                if let Some(idxs) = grid.get(&(bin + db)) {
                    for &bi in idxs {
                        let bv = &buckets[bi].0;
                        if (0..pf).fold(0.0, |s, k| fmadd(bv[k], uf[k], s)).abs() > 0.9999 {
                            matched = Some(bi);
                            break 'probe;
                        }
                    }
                }
            }
            if let Some(bi) = matched {
                buckets[bi].1 += 1;
            } else if buckets.len() < 4096 {
                let bi = buckets.len();
                buckets.push((uf, 1));
                grid.entry(bin).or_default().push(bi);
            }
        }
    }
    buckets.sort_by_key(|b| std::cmp::Reverse(b.1));

    let mut chosen: Vec<[f64; MAX_EXT_D]> = Vec::with_capacity(k_max);
    let try_push = |chosen: &mut Vec<[f64; MAX_EXT_D]>, cand: [f64; MAX_EXT_D], cos_lim: f64| {
        if chosen.len() < k_max
            && chosen
                .iter()
                .all(|w| (0..pf).fold(0.0, |s, k| fmadd(w[k], cand[k], s)).abs() < cos_lim)
        {
            chosen.push(cand);
        }
    };
    // Round 1: high-frequency exact shared arrangement hyperplanes (allows distinct planes >= ~1.8 deg apart).
    let r1_min_cnt = ((n_samp / 64) as u32).max(4);
    for &(uf, cnt) in &buckets {
        if cnt < r1_min_cnt {
            break;
        }
        try_push(&mut chosen, uf, 0.9995);
        if chosen.len() >= k_max {
            break;
        }
    }
    // Round 2: angularly diverse normals from medium-frequency buckets.
    if chosen.len() < k_max {
        let r2_limit = (4 * k_max).min(buckets.len());
        for &(uf, cnt) in &buckets[..r2_limit] {
            if cnt < 2 {
                break;
            }
            try_push(&mut chosen, uf, 0.96);
            if chosen.len() >= k_max {
                break;
            }
        }
    }
    // Round 3: fill remaining slots with distinct normals (`|cos| < 0.99`).
    if chosen.len() < k_max {
        for &(uf, cnt) in &buckets {
            if pf > 6 && cnt < 2 {
                break;
            }
            try_push(&mut chosen, uf, 0.99);
            if chosen.len() >= k_max {
                break;
            }
        }
    }
    if pf <= 6 && chosen.len() < k_max {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2 / (1.0 - 1e-14);
        for a in 0..pf {
            for b in (a + 1)..pf {
                for sgn in [-1.0f64, 1.0] {
                    let mut d = [0.0f64; MAX_EXT_D];
                    d[a] = inv_s2;
                    d[b] = sgn * inv_s2;
                    try_push(&mut chosen, d, 0.99);
                    if chosen.len() >= k_max {
                        break;
                    }
                }
                if chosen.len() >= k_max {
                    break;
                }
            }
            if chosen.len() >= k_max {
                break;
            }
        }
    }
    debug_assert!(chosen.iter().all(|v| {
        let n2 = (0..pf).fold(0.0f64, |s, k| fmadd(v[k], v[k], s));
        n2 >= (1.0 - 1e-12) * (1.0 - 1e-12)
    }));
    chosen
}

/// Zero-allocation stack Phase-II Dual Simplex (`d <= STACK_LP_MAX_D`, 0 Phase-I pivots from box corner `sgn(dir)`).
/// Outputs the `d` basis-slot dual multipliers directly into `out_y_bas[..d]` (no dense scatter).
fn solve_dir_dual_stack_fast(
    stack_lp: &mut StackDualSimplex64,
    lp_a: &[f64],
    lp_b: &[f64],
    m_lp: usize,
    box_base: usize,
    d: usize,
    dir: &[f64],
    out_y_bas: &mut [f64; STACK_LP_MAX_D],
) -> bool {
    stack_lp.init_dir_box(d, box_base, dir, lp_b);
    if matches!(
        stack_lp.run_phase2(lp_a, lp_b, m_lp, 48, |_| false),
        StackLpOutcome::DualUnbounded
    ) {
        return false;
    }
    stack_lp.extract_basis_dual_for_dir(dir, 1e-9, &mut out_y_bas[..d])
}

/// Zero-allocation weak-duality upper bound certifier over the `d <= STACK_LP_MAX_D` basis slots
/// `(basis[0..d], y_bas[0..d])`: certifies `dir^T x <= ub` over `{x in [lo_f, hi_f] : lp_a * x <= lp_b}`.
pub(crate) fn certify_dir_upper_from_basis(
    lp_a: &[f64],
    lp_b: &[f64],
    basis: &[usize],
    y_bas: &[f64],
    d: usize,
    dir: &[f64],
    lo_f: &[f64],
    hi_f: &[f64],
) -> Option<(f64, f64)> {
    debug_assert!(d <= STACK_LP_MAX_D);
    let (mut g, mut g_abs, mut ub, mut ub_abs) = (
        [0.0f64; STACK_LP_MAX_D],
        [0.0f64; STACK_LP_MAX_D],
        0.0f64,
        0.0f64,
    );
    let m_lp = lp_b.len();
    for s in 0..d {
        let yi_raw = y_bas[s];
        if !yi_raw.is_finite() {
            return None;
        }
        let yi = yi_raw.max(0.0);
        if yi == 0.0 {
            continue;
        }
        let ri = basis[s];
        if ri >= m_lp {
            return None;
        }
        let yb = yi * lp_b[ri];
        ub += yb;
        ub_abs += yb.abs();
        let row = &lp_a[ri * d..(ri + 1) * d];
        for k in 0..d {
            let t = yi * row[k];
            g[k] += t;
            g_abs[k] += t.abs();
        }
    }
    let gam = ((d + 4) as f64) * 1.2e-16;
    let mut corr = gam * ub_abs + 1e-12 * (1.0 + ub_abs);
    let mut res_pen = 0.0f64;
    for k in 0..d {
        let (rk, mk) = (dir[k] - g[k], lo_f[k].abs().max(hi_f[k].abs()));
        let pen = (rk * lo_f[k]).max(rk * hi_f[k]);
        res_pen += pen.max(0.0);
        corr += pen + (gam * (g_abs[k] + rk.abs()) + 5.0e-16 * (dir[k].abs() + g[k].abs())) * mk;
    }
    (ub + corr).is_finite().then_some((ub + corr, res_pen))
}

/// Polish `f32` basis multipliers to exact 53-bit `f64` by solving `B^T y = dir` (`d <= 32`).
pub(crate) fn polish_dir_basis_f64(
    lp_a: &[f64],
    basis: &[usize],
    d: usize,
    dir: &[f64],
    out_y: &mut [f64; STACK_LP_MAX_D],
) -> bool {
    if d > STACK_LP32_MAX_D {
        return false;
    }
    let mut mat = [0.0f64; STACK_LP32_MAX_D * STACK_LP32_MAX_D];
    let mut rhs = [0.0f64; STACK_LP32_MAX_D];
    for s in 0..d {
        let row = &lp_a[basis[s] * d..(basis[s] + 1) * d];
        for j in 0..d {
            mat[j * d + s] = row[j];
        }
    }
    rhs[..d].copy_from_slice(&dir[..d]);
    if !solve_small_linear_f64(&mut mat, &mut rhs, d, &mut out_y[..d]) {
        return false;
    }
    for v in &mut out_y[..d] {
        *v = v.max(0.0);
    }
    true
}

/// Dense weak-duality upper bound certifier for fallback `DualSimplexLp` (`pf > STACK_LP_MAX_D` or stack LP miss).
fn certify_dir_upper_from_dense_dual(
    lp_a: &[f64],
    lp_b: &[f64],
    y: &[f64],
    d: usize,
    dir: &[f64],
    lo_f: &[f64],
    hi_f: &[f64],
) -> Option<f64> {
    let mut g_stack = [0.0f64; STACK_LP_MAX_D];
    let mut g_abs_stack = [0.0f64; STACK_LP_MAX_D];
    let mut g_heap: Vec<f64>;
    let mut g_abs_heap: Vec<f64>;
    let (g, g_abs): (&mut [f64], &mut [f64]) = if d <= STACK_LP_MAX_D {
        (&mut g_stack[..d], &mut g_abs_stack[..d])
    } else {
        g_heap = vec![0.0f64; d];
        g_abs_heap = vec![0.0f64; d];
        (&mut g_heap[..], &mut g_abs_heap[..])
    };
    let (mut ub, mut ub_abs) = (0.0f64, 0.0f64);
    for (i, &yi_raw) in y.iter().enumerate() {
        let yi = yi_raw.max(0.0);
        if yi == 0.0 || !yi.is_finite() {
            continue;
        }
        let yb = yi * lp_b[i];
        ub += yb;
        ub_abs += yb.abs();
        let row = &lp_a[i * d..(i + 1) * d];
        for k in 0..d {
            let t = yi * row[k];
            g[k] += t;
            g_abs[k] += t.abs();
        }
    }
    let gam = ((y.len() + 4) as f64) * 1.2e-16;
    let mut corr = gam * ub_abs + 1e-12 * (1.0 + ub_abs);
    for k in 0..d {
        let (rk, mk) = (dir[k] - g[k], lo_f[k].abs().max(hi_f[k].abs()));
        corr += (rk * lo_f[k]).max(rk * hi_f[k])
            + (gam * (g_abs[k] + rk.abs()) + 5.0e-16 * (dir[k].abs() + g[k].abs())) * mk;
    }
    (ub + corr).is_finite().then_some(ub + corr)
}

#[allow(clippy::too_many_arguments)]
fn certify_dir_f32_with_f64_fallback(
    sc: &mut SlabTightenScratch,
    active_m_lp: usize,
    active_box_base: usize,
    pf: usize,
    dir: &[f64],
    out_lo: &[f64],
    out_hi: &[f64],
    use_lp32: bool,
    y_bas: &mut [f64; STACK_LP_MAX_D],
) -> Option<f64> {
    if use_lp32 {
        if let Some(p_obj) = sc.lp32.solve_dir_box_f32(active_box_base, dir, 48, y_bas) {
            if let Some((mut ub, pen)) = certify_dir_upper_from_basis(
                &sc.lp_a,
                &sc.lp_b,
                &sc.lp32.basis[..pf],
                &y_bas[..pf],
                pf,
                dir,
                out_lo,
                out_hi,
            ) {
                if (pen > 1e-6 || ub > p_obj + 1e-4)
                    && polish_dir_basis_f64(&sc.lp_a, &sc.lp32.basis[..pf], pf, dir, y_bas)
                {
                    if let Some((ub_p, _)) = certify_dir_upper_from_basis(
                        &sc.lp_a,
                        &sc.lp_b,
                        &sc.lp32.basis[..pf],
                        &y_bas[..pf],
                        pf,
                        dir,
                        out_lo,
                        out_hi,
                    ) {
                        ub = ub.min(ub_p);
                    }
                }
                if ub <= p_obj + 1e-4 {
                    return Some(ub);
                }
                // If duality gap still exceeds 1e-4, refine via exact `f64` stack simplex and take min.
                if solve_dir_dual_stack_fast(
                    &mut sc.stack_lp,
                    &sc.lp_a,
                    &sc.lp_b,
                    active_m_lp,
                    active_box_base,
                    pf,
                    dir,
                    y_bas,
                ) {
                    if let Some((ub64, _)) = certify_dir_upper_from_basis(
                        &sc.lp_a,
                        &sc.lp_b,
                        sc.stack_lp.basis(),
                        &y_bas[..pf],
                        pf,
                        dir,
                        out_lo,
                        out_hi,
                    ) {
                        return Some(ub.min(ub64));
                    }
                }
                return Some(ub);
            }
        }
    }
    if solve_dir_dual_stack_fast(
        &mut sc.stack_lp,
        &sc.lp_a,
        &sc.lp_b,
        active_m_lp,
        active_box_base,
        pf,
        dir,
        y_bas,
    ) {
        return certify_dir_upper_from_basis(
            &sc.lp_a,
            &sc.lp_b,
            sc.stack_lp.basis(),
            &y_bas[..pf],
            pf,
            dir,
            out_lo,
            out_hi,
        )
        .map(|(ub, _)| ub);
    }
    None
}

pub(crate) fn tighten_region_aabb_certified(
    dom: &RawNormDomain,
    reg: &mut NormalizedRegion,
    deadline: Option<Instant>,
    lp_fb: &mut DualSimplexLp,
) {
    let pf = dom.free_dims.len();
    if pf == 0 {
        return;
    }
    let (mut lo_out, mut hi_out, mut sc) =
        (vec![0.0; pf], vec![0.0; pf], SlabTightenScratch::default());
    tighten_region_with_slabs(
        dom,
        reg,
        &[],
        true,
        deadline,
        lp_fb,
        &mut sc,
        &mut lo_out,
        &mut hi_out,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tighten_region_with_slabs(
    dom: &RawNormDomain,
    reg: &mut NormalizedRegion,
    slab_dirs: &[[f64; MAX_EXT_D]],
    do_lp: bool,
    deadline: Option<Instant>,
    lp_fb: &mut DualSimplexLp,
    sc: &mut SlabTightenScratch,
    out_lo: &mut [f64],
    out_hi: &mut [f64],
) {
    let (p, pf) = (dom.p, dom.free_dims.len());
    for (k, &oj) in dom.free_dims.iter().enumerate() {
        out_lo[k] = reg.aabb_lo[oj];
        out_hi[k] = reg.aabb_hi[oj];
    }
    for (m, v) in slab_dirs.iter().enumerate() {
        out_lo[pf + m] = (0..pf)
            .map(|k| (v[k] * out_lo[k]).min(v[k] * out_hi[k]))
            .sum::<f64>()
            - 1e-12;
        out_hi[pf + m] = (0..pf)
            .map(|k| (v[k] * out_lo[k]).max(v[k] * out_hi[k]))
            .sum::<f64>()
            + 1e-12;
    }
    if !do_lp || pf == 0 || reg.cheb_lp.status != ChebStatus::Optimal {
        return;
    }

    let r_lo = reg.cheb_lp.r_lower_64.max(0.0);
    sc.lp_a.clear();
    sc.lp_b.clear();
    // Absorb pure axis-aligned halfspaces (`+-e_k <= b`) directly into `[out_lo, out_hi]` so
    // `2 * pf` unit-box rows from `a_reg` never bloat `m_lp` past `STACK_LP32_MAX_M = 64`!
    let mut push_non_axis_row = |row: &[f64],
                                 inv: f64,
                                 bv: f64,
                                 aabb_lo: &mut [f64],
                                 aabb_hi: &mut [f64],
                                 out_lo: &mut [f64],
                                 out_hi: &mut [f64]| {
        let mut nz_k = usize::MAX;
        let mut nz_val = 0.0f64;
        let mut is_axis = true;
        for (k, &oj) in dom.free_dims.iter().enumerate() {
            let v = row[oj] * inv;
            if v != 0.0 {
                if nz_k == usize::MAX {
                    nz_k = k;
                    nz_val = v;
                } else {
                    is_axis = false;
                    break;
                }
            }
        }
        if is_axis {
            if nz_k != usize::MAX && nz_val.abs() > 1e-14 {
                let bnd = bv / nz_val;
                if bnd.is_finite() {
                    let oj = dom.free_dims[nz_k];
                    let pad = 1e-12 * (1.0 + bnd.abs());
                    if nz_val > 0.0 {
                        let nh = (bnd + pad).max(out_lo[nz_k]);
                        if nh < out_hi[nz_k] {
                            out_hi[nz_k] = nh;
                            aabb_hi[oj] = nh;
                        }
                    } else {
                        let nl = (bnd - pad).min(out_hi[nz_k]);
                        if nl > out_lo[nz_k] {
                            out_lo[nz_k] = nl;
                            aabb_lo[oj] = nl;
                        }
                    }
                }
            }
            return;
        }
        for &oj in &dom.free_dims {
            sc.lp_a.push(row[oj] * inv);
        }
        sc.lp_b.push(bv);
    };
    for i in 0..reg.q {
        if reg.valid_row[i] {
            push_non_axis_row(
                &reg.unit_a[i * p..(i + 1) * p],
                1.0,
                reg.unit_b[i],
                &mut reg.aabb_lo,
                &mut reg.aabb_hi,
                out_lo,
                out_hi,
            );
        }
    }
    for i in 0..dom.n_ath {
        let inv = 1.0 / dom.ath_norms[i];
        push_non_axis_row(
            &dom.ath_norm[i * p..(i + 1) * p],
            inv,
            dom.bth_norm[i] * inv,
            &mut reg.aabb_lo,
            &mut reg.aabb_hi,
            out_lo,
            out_hi,
        );
    }
    let box_base = sc.lp_b.len();
    for k in 0..pf {
        for &(sgn, bnd) in &[(1.0f64, out_hi[k]), (-1.0, -out_lo[k])] {
            for col in 0..pf {
                sc.lp_a.push(if col == k { sgn } else { 0.0 });
            }
            sc.lp_b.push(bnd);
        }
    }
    let m_lp = sc.lp_b.len();
    sc.c_vec.resize(pf, 0.0);
    let mut y_bas = [0.0f64; STACK_LP_MAX_D];
    let use_lp32_aabb = pf <= STACK_LP32_MAX_D && m_lp <= STACK_LP32_MAX_M;
    if use_lp32_aabb {
        sc.lp32.load_dir_problem(&sc.lp_a, &sc.lp_b, m_lp, pf);
    }
    let aabb_gap_tol = (0.1 * r_lo).clamp(1e-5, 1e-3);

    for fj in 0..pf {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return;
        }
        let (oj, c_fj) = (dom.free_dims[fj], reg.cheb_lp.center[dom.free_dims[fj]]);
        for &is_up in &[true, false] {
            let need = if is_up {
                out_hi[fj] - (c_fj + r_lo) > aabb_gap_tol
            } else {
                (c_fj - r_lo) - out_lo[fj] > aabb_gap_tol
            };
            if !need {
                continue;
            }
            sc.c_vec.fill(0.0);
            sc.c_vec[fj] = if is_up { 1.0 } else { -1.0 };
            let ub_opt = if pf <= STACK_LP_MAX_D {
                let mut c_tmp = [0.0f64; STACK_LP_MAX_D];
                c_tmp[fj] = if is_up { 1.0 } else { -1.0 };
                certify_dir_f32_with_f64_fallback(
                    sc,
                    m_lp,
                    box_base,
                    pf,
                    &c_tmp[..pf],
                    &out_lo[..pf],
                    &out_hi[..pf],
                    use_lp32_aabb,
                    &mut y_bas,
                )
            } else {
                for v in &mut sc.c_vec {
                    *v = -*v;
                }
                lp_fb.reset_in_place(pf, &sc.c_vec, &sc.lp_a, &sc.lp_b);
                lp_fb.set_deadline(deadline);
                let cert = lp_fb.solve();
                for v in &mut sc.c_vec {
                    *v = -*v;
                }
                if cert.status == LpStatus::Optimal && cert.y.len() == m_lp {
                    sc.y_buf.resize(m_lp, 0.0);
                    sc.y_buf.copy_from_slice(&cert.y);
                    certify_dir_upper_from_dense_dual(
                        &sc.lp_a,
                        &sc.lp_b,
                        &sc.y_buf,
                        pf,
                        &sc.c_vec,
                        &out_lo[..pf],
                        &out_hi[..pf],
                    )
                } else {
                    None
                }
            };
            if let Some(ub) = ub_opt {
                if is_up {
                    let cl = ub.max(c_fj + r_lo).max(out_lo[fj]);
                    if cl < out_hi[fj] {
                        out_hi[fj] = cl;
                        reg.aabb_hi[oj] = cl;
                        sc.lp_b[box_base + 2 * fj] = cl;
                        if use_lp32_aabb {
                            sc.lp32.b_col.0[box_base + 2 * fj] = cl as f32;
                        }
                    }
                } else {
                    let cl = (-ub).min(c_fj - r_lo).min(out_hi[fj]);
                    if cl > out_lo[fj] {
                        out_lo[fj] = cl;
                        reg.aabb_lo[oj] = cl;
                        sc.lp_b[box_base + 2 * fj + 1] = -cl;
                        if use_lp32_aabb {
                            sc.lp32.b_col.0[box_base + 2 * fj + 1] = (-cl) as f32;
                        }
                    }
                }
            }
        }
    }

    if pf > MAX_AXIS_D || slab_dirs.is_empty() {
        return;
    }

    // Cull rows already redundant on the tightened coordinate AABB `[out_lo, out_hi]` before running
    // the `2 * k_max` oblique slab LPs (dropping constraints strictly preserves outer-bound soundness).
    let mut active_n = 0usize;
    for i in 0..box_base {
        let src = i * pf;
        let (mut max_act, mut abs_sum) = (0.0f64, 0.0f64);
        for k in 0..pf {
            let a = sc.lp_a[src + k];
            let (p1, p2) = (a * out_lo[k], a * out_hi[k]);
            max_act += p1.max(p2);
            abs_sum += a.abs() * out_lo[k].abs().max(out_hi[k].abs());
        }
        let bi = sc.lp_b[i];
        if max_act <= bi - 1e-12 * (1.0 + bi.abs() + abs_sum) {
            continue;
        }
        if active_n != i {
            sc.lp_a.copy_within(src..src + pf, active_n * pf);
            sc.lp_b[active_n] = bi;
        }
        active_n += 1;
    }
    sc.lp_a.truncate(active_n * pf);
    sc.lp_b.truncate(active_n);
    let active_box_base = active_n;
    for k in 0..pf {
        for &(sgn, bnd) in &[(1.0f64, out_hi[k]), (-1.0, -out_lo[k])] {
            for col in 0..pf {
                sc.lp_a.push(if col == k { sgn } else { 0.0 });
            }
            sc.lp_b.push(bnd);
        }
    }
    let active_m_lp = sc.lp_b.len();
    let use_lp32_slab = active_n > 0 && pf <= STACK_LP32_MAX_D && active_m_lp <= STACK_LP32_MAX_M;
    if use_lp32_slab {
        sc.lp32
            .load_dir_problem(&sc.lp_a, &sc.lp_b, active_m_lp, pf);
    }

    let row_err_gam = ((pf + 4) as f64) * 2.0e-16;
    let slab_gap_tol = (0.2 * r_lo).clamp(2e-5, 1e-3);
    let skip_osc_tol = (0.05 * r_lo).clamp(1e-6, 1e-4);
    let mut neg_v = [0.0f64; MAX_EXT_D];

    for (m, v) in slab_dirs.iter().enumerate() {
        if (m & 7) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
            return;
        }
        let vc: f64 = (0..pf).fold(0.0, |s, k| {
            fmadd(v[k], reg.cheb_lp.center[dom.free_dims[k]], s)
        });
        let (mut lo_m, mut hi_m, mut box_abs) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..pf {
            let (p1, p2) = (v[k] * out_lo[k], v[k] * out_hi[k]);
            lo_m += p1.min(p2);
            hi_m += p1.max(p2);
            box_abs += v[k].abs() * out_lo[k].abs().max(out_hi[k].abs());
        }
        let box_pad = 1e-12 * (1.0 + box_abs);
        lo_m -= box_pad;
        hi_m += box_pad;

        let (mut skip_pos_lp, mut skip_neg_lp) = (active_n == 0, active_n == 0);
        for i in 0..active_n {
            let (row, bi) = (&sc.lp_a[i * pf..(i + 1) * pf], sc.lp_b[i]);
            let dot = (0..pf).fold(0.0, |s, k| fmadd(row[k], v[k], s));
            if dot > 0.98 {
                let (mut rem_max, mut rem_osc, mut sum_abs_dm) = (0.0f64, 0.0f64, 0.0f64);
                for k in 0..pf {
                    let dk = v[k] - row[k];
                    let (p1, p2) = (dk * out_lo[k], dk * out_hi[k]);
                    rem_max += p1.max(p2);
                    rem_osc += dk.abs() * (out_hi[k] - out_lo[k]);
                    sum_abs_dm +=
                        (v[k].abs() + row[k].abs()) * out_lo[k].abs().max(out_hi[k].abs());
                }
                let err_1row =
                    row_err_gam * (1.0 + bi.abs() + sum_abs_dm) + 1e-12 * (1.0 + bi.abs());
                let ub1 = bi + rem_max + err_1row;
                hi_m = hi_m.min(ub1);
                if dot > 0.999 && rem_osc < skip_osc_tol {
                    skip_pos_lp = true;
                }
            } else if dot < -0.98 {
                let (mut rem_max, mut rem_osc, mut sum_abs_dm) = (0.0f64, 0.0f64, 0.0f64);
                for k in 0..pf {
                    let dk = -v[k] - row[k];
                    let (p1, p2) = (dk * out_lo[k], dk * out_hi[k]);
                    rem_max += p1.max(p2);
                    rem_osc += dk.abs() * (out_hi[k] - out_lo[k]);
                    sum_abs_dm +=
                        (v[k].abs() + row[k].abs()) * out_lo[k].abs().max(out_hi[k].abs());
                }
                let err_1row =
                    row_err_gam * (1.0 + bi.abs() + sum_abs_dm) + 1e-12 * (1.0 + bi.abs());
                let ubn = bi + rem_max + err_1row;
                lo_m = lo_m.max(-ubn);
                if dot < -0.999 && rem_osc < skip_osc_tol {
                    skip_neg_lp = true;
                }
            }
        }

        if !skip_pos_lp && hi_m - (vc + r_lo) > slab_gap_tol {
            if let Some(ub) = certify_dir_f32_with_f64_fallback(
                sc,
                active_m_lp,
                active_box_base,
                pf,
                &v[..pf],
                &out_lo[..pf],
                &out_hi[..pf],
                use_lp32_slab,
                &mut y_bas,
            ) {
                hi_m = hi_m.min(ub);
            }
        }

        if !skip_neg_lp && (vc - r_lo) - lo_m > slab_gap_tol {
            for k in 0..pf {
                neg_v[k] = -v[k];
            }
            if let Some(ub) = certify_dir_f32_with_f64_fallback(
                sc,
                active_m_lp,
                active_box_base,
                pf,
                &neg_v[..pf],
                &out_lo[..pf],
                &out_hi[..pf],
                use_lp32_slab,
                &mut y_bas,
            ) {
                lo_m = lo_m.max(-ub);
            }
        }
        out_hi[pf + m] = hi_m.max(vc + r_lo).max(lo_m);
        out_lo[pf + m] = lo_m.min(vc - r_lo).min(out_hi[pf + m]);
    }
}
