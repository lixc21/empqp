//! Exact Farkas strict-interior isolation certificates and sound static stabbing WCET bounds
//! (shared across CPU evaluator, `empqp-codegen-c`, and `empqp-cuda`).

use empqp_core::cpu::fmadd;
use empqp_core::lp_stack::{StackDualSimplex64, StackLpOutcome, STACK_LP_MAX_D};

use super::geometry::{CenteredHalfspaces, RegionAabbBounds};

/// Provable strict-interior isolation report & sound static stabbing WCET bounds.
#[derive(Clone, Debug)]
pub struct IsolationReport {
    /// `region_isolated[r] == true` iff every `q_hat` in `AABB(r)` with `viol(r) < strict_cutoff`
    /// is provably rejected (`viol(r2) > tol`) by every other region `r2 != r`.
    pub region_isolated: Vec<bool>,
    pub n_isolated: usize,
    pub strict_cutoff: f64,
    pub worst_case_stabbing_regions: usize,
    pub worst_case_halfspace_dots: usize,
}

impl IsolationReport {
    /// Pack [`Self::region_isolated`] into a 1-bit-per-region LSB-first byte slice
    /// directly consumable by `empqp-codegen-c` and `empqp-cuda`.
    pub fn pack_bits(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; self.region_isolated.len().div_ceil(8)];
        for (r, &iso) in self.region_isolated.iter().enumerate() {
            if iso {
                bytes[r >> 3] |= 1u8 << (r & 7);
            }
        }
        bytes
    }
}

#[inline]
fn boxes_intersect(a_lo: &[f64], a_hi: &[f64], b_lo: &[f64], b_hi: &[f64]) -> bool {
    for j in 0..a_lo.len() {
        if a_hi[j] < b_lo[j] || b_hi[j] < a_lo[j] {
            return false;
        }
    }
    true
}

/// Certified Check-3 LP/Farkas separation proof over `I = AABB(r1) ∩ AABB(r2)`.
#[allow(clippy::too_many_arguments)]
pub fn lp_certify_pair_disjoint_farkas(
    p: usize,
    tol: f64,
    actual_buf: f64,
    gamma: f64,
    i_lo: &[f64],
    i_hi: &[f64],
    a1: &[f64],
    b1: &[f64],
    a2: &[f64],
    b2: &[f64],
    sim: &mut StackDualSimplex64,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
) -> bool {
    let d = p + 1;
    let k1 = b1.len();
    let k2 = b2.len();
    if d > STACK_LP_MAX_D || k1 == 0 || k2 == 0 {
        return false;
    }
    let mut inter_lo = [0.0f64; STACK_LP_MAX_D];
    let mut inter_hi = [0.0f64; STACK_LP_MAX_D];
    let mut best_k0 = 0usize;
    let mut best_span = -1.0f64;
    let box_widen = (0.1 * actual_buf).clamp(1e-7, 1e-4);
    for j in 0..p {
        inter_lo[j] = i_lo[j] - box_widen;
        inter_hi[j] = i_hi[j] + box_widen;
        let sp = inter_hi[j] - inter_lo[j];
        if sp > best_span {
            best_span = sp;
            best_k0 = j;
        }
    }

    let m_lp = k1 + k2 + 2 * p;
    lp_a.clear();
    lp_b.clear();
    lp_a.reserve(m_lp * d);
    lp_b.reserve(m_lp);

    for h1 in 0..k1 {
        let row = &a1[h1 * p..(h1 + 1) * p];
        let bv = b1[h1];
        let mut mag = bv.abs();
        for j in 0..p {
            mag = fmadd(row[j].abs(), inter_lo[j].abs().max(inter_hi[j].abs()), mag);
        }
        lp_a.extend_from_slice(row);
        lp_a.push(1.0);
        lp_b.push(bv - tol - actual_buf + 4.0 * gamma * mag);
    }
    for h2 in 0..k2 {
        let row = &a2[h2 * p..(h2 + 1) * p];
        let bv = b2[h2];
        let mut mag = bv.abs();
        for j in 0..p {
            mag = fmadd(row[j].abs(), inter_lo[j].abs().max(inter_hi[j].abs()), mag);
        }
        lp_a.extend_from_slice(row);
        lp_a.push(1.0);
        lp_b.push(bv + tol + 4.0 * gamma * mag);
    }
    let box_base = k1 + k2;
    for j in 0..p {
        let off = lp_a.len();
        lp_a.resize(off + d, 0.0);
        lp_a[off + j] = 1.0;
        lp_a[off + p] = 1.0;
        lp_b.push(inter_hi[j]);

        let off2 = lp_a.len();
        lp_a.resize(off2 + d, 0.0);
        lp_a[off2 + j] = -1.0;
        lp_a[off2 + p] = 1.0;
        lp_b.push(-inter_lo[j]);
    }

    let mut dir = [0.0f64; STACK_LP_MAX_D];
    dir[p] = 1.0;
    let mut y_buf = [0.0f64; STACK_LP_MAX_D];
    sim.init_cheb_box(p, box_base, best_k0, lp_b);
    let early_thresh = -(0.05 * actual_buf).max(1e-8);
    let outcome = sim.run_phase2(lp_a, lp_b, m_lp, 64, |s| s.x()[p] < early_thresh);
    if !matches!(
        outcome,
        StackLpOutcome::Optimal | StackLpOutcome::EarlyStopped | StackLpOutcome::MaxIters
    ) {
        return false;
    }
    if !sim.extract_basis_dual_for_dir(&dir[..d], 1e-10, &mut y_buf[..d]) {
        return false;
    }

    let basis = sim.basis();
    let eps_scale = ((d + 4) as f64) * 4.0 * f64::EPSILON;
    let mut rhs_sum = 0.0f64;
    let mut rhs_abs = 0.0f64;
    let mut s_col_sum = 0.0f64;
    for s in 0..d {
        let ys = y_buf[s];
        if !(ys.is_finite() && ys >= 0.0) {
            return false;
        }
        let bs = lp_b[basis[s]];
        rhs_sum = fmadd(ys, bs, rhs_sum);
        rhs_abs = fmadd(ys, bs.abs(), rhs_abs);
        s_col_sum = fmadd(ys, lp_a[basis[s] * d + p], s_col_sum);
    }
    if !(s_col_sum.is_finite() && (s_col_sum - 1.0).abs() < 1e-6) {
        return false;
    }
    let mut upper = rhs_sum + eps_scale * rhs_abs;
    for k in 0..p {
        let mut a_comb = 0.0f64;
        let mut a_abs = 0.0f64;
        for s in 0..d {
            let ys = y_buf[s];
            let aik = lp_a[basis[s] * d + k];
            a_comb = fmadd(ys, aik, a_comb);
            a_abs = fmadd(ys, aik.abs(), a_abs);
        }
        let neg_res = -a_comb;
        let max_term = (neg_res * inter_lo[k]).max(neg_res * inter_hi[k]);
        let max_abs_x = inter_lo[k].abs().max(inter_hi[k].abs());
        upper += max_term + eps_scale * a_abs * max_abs_x;
    }
    upper.is_finite() && upper < -1e-12
}

/// Prove whether two regions `(r1, r2)` are strictly separated over their intersection box
/// `I = AABB(r1) ∩ AABB(r2)` using 3-stage check: single-facet -> pairwise opposite-facet -> Farkas LP.
#[allow(clippy::too_many_arguments)]
pub fn regions_provably_separated(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    r1: usize,
    r2: usize,
    tol: f64,
    actual_buf: f64,
    gamma: f64,
    sim: &mut StackDualSimplex64,
    lp_a: &mut Vec<f64>,
    lp_b: &mut Vec<f64>,
    lp_budget: &mut usize,
    i_lo: &mut [f64],
    i_hi: &mut [f64],
) -> bool {
    let p = centered.p;
    let r1_lo = &aabb.lo[r1 * p..(r1 + 1) * p];
    let r1_hi = &aabb.hi[r1 * p..(r1 + 1) * p];
    let r2_lo = &aabb.lo[r2 * p..(r2 + 1) * p];
    let r2_hi = &aabb.hi[r2 * p..(r2 + 1) * p];
    for j in 0..p {
        let lo = r1_lo[j].max(r2_lo[j]);
        let hi = r1_hi[j].min(r2_hi[j]);
        if lo > hi {
            return true;
        }
        i_lo[j] = lo;
        i_hi[j] = hi;
    }
    let (a1, b1) = centered.region_norm_halfspaces(r1);
    let (a2, b2) = centered.region_norm_halfspaces(r2);
    let k1 = b1.len();
    let k2 = b2.len();
    if k2 == 0 {
        return false;
    }

    // 1a. Single-halfspace of r2 strictly rejects all of I.
    for h2 in 0..k2 {
        let beta2 = b2[h2];
        if !beta2.is_finite() {
            continue;
        }
        let row2 = &a2[h2 * p..(h2 + 1) * p];
        let mut min_dot2 = 0.0f64;
        let mut mag2 = beta2.abs();
        for j in 0..p {
            let u2 = row2[j];
            min_dot2 += if u2 >= 0.0 {
                u2 * i_lo[j]
            } else {
                u2 * i_hi[j]
            };
            mag2 = fmadd(u2.abs(), i_lo[j].abs().max(i_hi[j].abs()), mag2);
        }
        let min_viol2 = min_dot2 - beta2;
        let err2 = 4.0 * gamma * mag2;
        if min_viol2.is_finite() && err2.is_finite() && min_viol2 > tol + err2 {
            return true;
        }
    }

    // 1b. Single-halfspace of r1 proves no point of I lies in r1's strict interior.
    let strict_lim = -tol - actual_buf;
    for h1 in 0..k1 {
        let beta1 = b1[h1];
        if !beta1.is_finite() {
            continue;
        }
        let row1 = &a1[h1 * p..(h1 + 1) * p];
        let mut min_dot1 = 0.0f64;
        let mut mag1 = beta1.abs();
        for j in 0..p {
            let u1 = row1[j];
            min_dot1 += if u1 >= 0.0 {
                u1 * i_lo[j]
            } else {
                u1 * i_hi[j]
            };
            mag1 = fmadd(u1.abs(), i_lo[j].abs().max(i_hi[j].abs()), mag1);
        }
        let min_viol1 = min_dot1 - beta1;
        let err1 = 4.0 * gamma * mag1;
        if min_viol1.is_finite() && err1.is_finite() && min_viol1 > strict_lim + err1 {
            return true;
        }
    }

    // 2. Pairwise opposite-facet separation over I.
    if k1 > 0 && k1.saturating_mul(k2) <= 4096 {
        for h1 in 0..k1 {
            let beta1 = b1[h1];
            if !beta1.is_finite() {
                continue;
            }
            let row1 = &a1[h1 * p..(h1 + 1) * p];
            let mut mag1 = beta1.abs();
            for j in 0..p {
                mag1 = fmadd(row1[j].abs(), i_lo[j].abs().max(i_hi[j].abs()), mag1);
            }
            if !mag1.is_finite() {
                continue;
            }
            for h2 in 0..k2 {
                let beta2 = b2[h2];
                if !beta2.is_finite() {
                    continue;
                }
                let row2 = &a2[h2 * p..(h2 + 1) * p];
                let mut min_w = 0.0f64;
                let mut mag2 = beta2.abs();
                for j in 0..p {
                    let w = row1[j] + row2[j];
                    min_w += if w >= 0.0 { w * i_lo[j] } else { w * i_hi[j] };
                    mag2 = fmadd(row2[j].abs(), i_lo[j].abs().max(i_hi[j].abs()), mag2);
                }
                let delta = min_w - (beta1 + beta2);
                let err_bound = 4.0 * gamma * (mag1 + mag2);
                if delta.is_finite() && err_bound.is_finite() && delta + actual_buf > err_bound {
                    return true;
                }
            }
        }
    }

    // 3. Weak-duality-certified Farkas LP separation.
    if *lp_budget > 0 && k1 > 0 {
        *lp_budget -= 1;
        return lp_certify_pair_disjoint_farkas(
            p, tol, actual_buf, gamma, i_lo, i_hi, a1, b1, a2, b2, sim, lp_a, lp_b,
        );
    }
    false
}

/// Certify strict-interior isolation and sound stabbing WCET bounds for all regions.
///
/// Optional `actual_buf_override` allows `empqp-codegen-c` to specify its exact `eps_buf`
/// (e.g. `2e-6.max(tol * 10.0)` for C99 `F64` targets) instead of the default buffer.
pub fn certify_region_isolation_farkas(
    centered: &CenteredHalfspaces,
    aabb: &RegionAabbBounds,
    tol: f64,
    is_f32_target: bool,
    actual_buf_override: Option<f64>,
) -> IsolationReport {
    let nr = centered.n_regions;
    let p = centered.p;
    let eps_buf = actual_buf_override.unwrap_or_else(|| {
        if is_f32_target {
            2.0e-3_f64.max(tol * 10.0)
        } else {
            1.0e-9_f64.max(tol * 1.0e-6)
        }
    });
    let strict_cutoff = -tol - eps_buf;
    let actual_buf = ((-strict_cutoff) - tol).max(0.0);
    let u_eps = if is_f32_target { 1e-6 } else { 1e-15 };
    let gamma = ((p + 4) as f64) * u_eps;

    if nr == 0 {
        return IsolationReport {
            region_isolated: Vec::new(),
            n_isolated: 0,
            strict_cutoff,
            worst_case_stabbing_regions: 0,
            worst_case_halfspace_dots: 0,
        };
    }

    // Sort regions by ascending axis-0 lower bound sweep-and-prune for O(nr log nr + overlaps).
    let mut sweep_order: Vec<usize> = (0..nr).collect();
    sweep_order.sort_unstable_by(|&a, &b| {
        aabb.lo[a * p]
            .total_cmp(&aabb.lo[b * p])
            .then_with(|| a.cmp(&b))
    });

    // Build overlapping candidate pairs via exact axis-0 sweep-line.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nr];
    let mut active: Vec<usize> = Vec::with_capacity(64);
    for &r in &sweep_order {
        let r_lo0 = aabb.lo[r * p];
        active.retain(|&prev| aabb.hi[prev * p] >= r_lo0);
        let r_lo = &aabb.lo[r * p..(r + 1) * p];
        let r_hi = &aabb.hi[r * p..(r + 1) * p];
        for &other in &active {
            if boxes_intersect(
                r_lo,
                r_hi,
                &aabb.lo[other * p..(other + 1) * p],
                &aabb.hi[other * p..(other + 1) * p],
            ) {
                adj[r].push(other);
                adj[other].push(r);
            }
        }
        active.push(r);
    }

    // Prioritize largest-volume regions for bounded Farkas LP budget.
    let mut cert_order: Vec<usize> = (0..nr).collect();
    cert_order.sort_unstable_by(|&a, &b| {
        centered.norm_cheb_radii[b]
            .total_cmp(&centered.norm_cheb_radii[a])
            .then_with(|| a.cmp(&b))
    });

    let mut region_isolated = vec![false; nr];
    let mut n_isolated = 0usize;
    let mut worst_stab_regs = 0usize;
    let mut worst_stab_hs = 0usize;
    let mut lp_budget = (nr.saturating_mul(48)).clamp(50_000, 400_000);
    let mut sim = StackDualSimplex64::new();
    let mut lp_a = Vec::new();
    let mut lp_b = Vec::new();
    let mut i_lo = vec![0.0f64; p];
    let mut i_hi = vec![0.0f64; p];
    let buf_ok = actual_buf > 0.0 && actual_buf.is_finite();

    for &r in &cert_order {
        let r_lo = &aabb.lo[r * p..(r + 1) * p];
        let r_hi = &aabb.hi[r * p..(r + 1) * p];
        let r_finite =
            (0..p).all(|j| r_lo[j].is_finite() && r_hi[j].is_finite() && r_lo[j] <= r_hi[j]);
        let r_hs = (centered.hs_offsets[r + 1] - centered.hs_offsets[r]) as usize;
        let mut stab_regs = 1usize;
        let mut stab_hs = r_hs;
        let mut iso = buf_ok && r_finite;

        for &r2 in &adj[r] {
            let k2 = (centered.hs_offsets[r2 + 1] - centered.hs_offsets[r2]) as usize;
            stab_regs = stab_regs.saturating_add(1);
            stab_hs = stab_hs.saturating_add(k2);
            if iso
                && !regions_provably_separated(
                    centered,
                    aabb,
                    r,
                    r2,
                    tol,
                    actual_buf,
                    gamma,
                    &mut sim,
                    &mut lp_a,
                    &mut lp_b,
                    &mut lp_budget,
                    &mut i_lo,
                    &mut i_hi,
                )
            {
                iso = false;
            }
        }
        region_isolated[r] = iso;
        if iso {
            n_isolated += 1;
        }
        worst_stab_regs = worst_stab_regs.max(stab_regs);
        worst_stab_hs = worst_stab_hs.max(stab_hs);
    }

    IsolationReport {
        region_isolated,
        n_isolated,
        strict_cutoff,
        worst_case_stabbing_regions: worst_stab_regs,
        worst_case_halfspace_dots: worst_stab_hs,
    }
}
