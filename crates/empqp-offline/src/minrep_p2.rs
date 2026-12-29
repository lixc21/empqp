//! Exact planar (`p == 2`) minimal H-representation via dual polar convex hull.
//!
//! # Architectural Boundary
//! Computes the minimal facet subset of a 2D critical region `{ theta in R^2 : A theta <= b }`
//! containing an interior center `cur_theta` (`min_s_64 >= 1e-10`) in `O(m log m)` time with zero LP
//! solves. Maps centered halfspaces `a_i^T x <= s_i` to polar points `u_i = a_i / s_i`, builds the
//! counter-clockwise upper/lower hull via Andrew's monotone chain with error-free `two_prod`/`two_sum`
//! orientation predicates, and certifies every redundant and kept constraint with `f64` dual/primal witnesses.
//!
//! # Primary Entry Point
//! - [`run_minrep_p2_polar_ws`]: Executes polar hull extraction in-place on [`MinrepWorkspace`]; returns
//!   `true` when every non-hull and hull constraint is certified, or `false` to defer cleanly to Clarkson.

use empqp_core::cpu::fmadd;
use empqp_core::eft::{two_prod, two_sum};
use empqp_core::linalg::neumaier_dot;

use crate::minrep::{
    certify_dual_ub_basis, fill_batch_from_kept, verify_strict_witness_ws, MinrepWorkspace, Pt2,
    RowState,
};

#[inline]
fn cross_eft(ox: f64, oy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
    let dx1 = ax - ox;
    let dy1 = ay - oy;
    let dx2 = bx - ox;
    let dy2 = by - oy;
    let (p1, e1) = two_prod(dx1, dy2);
    let (p2, e2) = two_prod(dy1, dx2);
    let (s, es) = two_sum(p1, -p2);
    let mag = (dx1 * dy2).abs() + (dy1 * dx2).abs();
    (s + (es + e1 - e2), mag)
}

#[inline]
fn intersect_lines_2d(a1: &[f64], s1: f64, a2: &[f64], s2: f64) -> Option<[f64; 2]> {
    let (det, mag) = cross_eft(0.0, 0.0, a1[0], a1[1], a2[0], a2[1]);
    if !det.is_finite() || det.abs() <= 1e-12 * mag.max(1.0) {
        return None;
    }
    let (nx, _) = cross_eft(0.0, 0.0, s1, a1[1], s2, a2[1]);
    let (ny, _) = cross_eft(0.0, 0.0, a1[0], s1, a2[0], s2);
    let y0 = nx / det;
    let y1 = ny / det;
    if y0.is_finite() && y1.is_finite() {
        Some([y0, y1])
    } else {
        None
    }
}

#[inline]
fn push_monotone_pt(chain: &mut Vec<Pt2>, pt: Pt2) -> bool {
    while chain.len() >= 2 {
        let o = chain[chain.len() - 2];
        let a = chain[chain.len() - 1];
        let (c, _) = cross_eft(o.x, o.y, a.x, a.y, pt.x, pt.y);
        if !c.is_finite() {
            return false;
        }
        if c <= 0.0 {
            chain.pop();
        } else {
            break;
        }
    }
    chain.push(pt);
    true
}

pub(crate) fn run_minrep_p2_polar_ws(
    ws: &mut MinrepWorkspace,
    m: usize,
    outer_box_bound: f64,
    r_c: f64,
) -> bool {
    if m < 3 {
        return false;
    }

    ws.p2_pts.clear();
    ws.p2_orig_pts.clear();
    for i in 0..m {
        let si = ws.slacks_64[i];
        if !si.is_finite() || si < 1e-10 {
            return false;
        }
        let ux = ws.a_flat[2 * i] / si;
        let uy = ws.a_flat[2 * i + 1] / si;
        if !ux.is_finite() || !uy.is_finite() {
            return false;
        }
        let pt = Pt2 {
            x: ux,
            y: uy,
            idx: i,
        };
        ws.p2_pts.push(pt);
        ws.p2_orig_pts.push(pt);
    }

    ws.p2_pts
        .sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    for w in ws.p2_pts.windows(2) {
        let scale = 1.0 + w[0].x.abs() + w[0].y.abs();
        if (w[1].x - w[0].x).abs() <= 1e-13 * scale && (w[1].y - w[0].y).abs() <= 1e-13 * scale {
            return false;
        }
    }

    ws.p2_lower.clear();
    for i in 0..m {
        let pt = ws.p2_pts[i];
        if !push_monotone_pt(&mut ws.p2_lower, pt) {
            return false;
        }
    }
    ws.p2_upper.clear();
    for i in (0..m).rev() {
        let pt = ws.p2_pts[i];
        if !push_monotone_pt(&mut ws.p2_upper, pt) {
            return false;
        }
    }
    ws.p2_lower.pop();
    ws.p2_upper.pop();
    ws.p2_lower.extend_from_slice(&ws.p2_upper);
    let k = ws.p2_lower.len();
    if k < 3 {
        return false;
    }

    ws.p2_edge_dets.clear();
    for e in 0..k {
        let ua = ws.p2_lower[e];
        let ub = ws.p2_lower[(e + 1) % k];
        let (det, mag) = cross_eft(0.0, 0.0, ua.x, ua.y, ub.x, ub.y);
        if !det.is_finite() || det <= 1e-12 * mag.max(1e-30) {
            return false;
        }
        ws.p2_edge_dets.push(det);
    }

    ws.deferred[..m].fill(0);
    for e in 0..k {
        ws.deferred[ws.p2_lower[e].idx] = 1;
    }

    let mut all_non_hull_certified = true;
    for r in 0..m {
        if ws.deferred[r] != 0 || ws.state[r] != RowState::Unknown {
            continue;
        }
        let ur = ws.p2_orig_pts[r];
        let sr = ws.slacks_64[r];
        let mut certified = false;
        for e in 0..k {
            let ua = ws.p2_lower[e];
            let ub = ws.p2_lower[(e + 1) % k];
            let det = ws.p2_edge_dets[e];
            let (c1, _) = cross_eft(0.0, 0.0, ur.x, ur.y, ub.x, ub.y);
            let (c2, _) = cross_eft(0.0, 0.0, ua.x, ua.y, ur.x, ur.y);
            if c1 < -1e-11 * det || c2 < -1e-11 * det {
                continue;
            }
            let ia = ua.idx;
            let ib = ub.idx;
            let ya = (c1 / det).max(0.0) * (sr / ws.slacks_64[ia]);
            let yb = (c2 / det).max(0.0) * (sr / ws.slacks_64[ib]);
            if !ya.is_finite() || !yb.is_finite() {
                continue;
            }
            if certify_dual_ub_basis(
                &[ia, ib],
                &ws.a_flat,
                &ws.b_flat,
                &ws.row_err_flat,
                m,
                2,
                None,
                outer_box_bound,
                r,
                &[ya, yb],
            )
            .is_some_and(|ub_val| ub_val <= 0.0)
            {
                certified = true;
                break;
            }
        }
        if certified {
            ws.state[r] = RowState::Redundant;
            ws.skip_mask[r] = 1;
        } else {
            all_non_hull_certified = false;
        }
    }
    ws.deferred[..m].fill(0);

    let r_eff = r_c.max(1e-13);
    let cx = ws.cur_theta[0];
    let cy = ws.cur_theta[1];
    let mut all_hull_certified = true;
    for pos in 0..k {
        let prev = ws.p2_lower[(pos + k - 1) % k].idx;
        let cur = ws.p2_lower[pos].idx;
        let next = ws.p2_lower[(pos + 1) % k].idx;
        let v_l_opt = intersect_lines_2d(
            &ws.a_flat[2 * prev..2 * prev + 2],
            ws.slacks_64[prev],
            &ws.a_flat[2 * cur..2 * cur + 2],
            ws.slacks_64[cur],
        );
        let v_r_opt = intersect_lines_2d(
            &ws.a_flat[2 * cur..2 * cur + 2],
            ws.slacks_64[cur],
            &ws.a_flat[2 * next..2 * next + 2],
            ws.slacks_64[next],
        );
        let (Some(v_l), Some(v_r)) = (v_l_opt, v_r_opt) else {
            all_hull_certified = false;
            continue;
        };
        let mid = [cx + 0.5 * (v_l[0] + v_r[0]), cy + 0.5 * (v_l[1] + v_r[1])];
        let mut min_other = f64::INFINITY;
        for e in 0..k {
            let h_idx = ws.p2_lower[e].idx;
            if h_idx == cur {
                continue;
            }
            let sl = ws.b_flat[h_idx] - neumaier_dot(&ws.a_flat[2 * h_idx..2 * h_idx + 2], &mid);
            if !sl.is_finite() || sl <= 0.0 {
                min_other = 0.0;
                break;
            }
            min_other = min_other.min(sl);
        }
        if !min_other.is_finite() || min_other <= 0.0 {
            all_hull_certified = false;
            continue;
        }
        let eps = (0.1 * min_other).min(0.25 * r_eff);
        let theta_w = [
            fmadd(eps, ws.a_flat[2 * cur], mid[0]),
            fmadd(eps, ws.a_flat[2 * cur + 1], mid[1]),
        ];
        if verify_strict_witness_ws(&ws.a_flat, &ws.b_flat, &ws.state[..m], m, 2, cur, &theta_w) {
            ws.state[cur] = RowState::Kept;
            ws.kept.push(cur);
            ws.witness_flat[2 * cur..2 * cur + 2].copy_from_slice(&theta_w);
            ws.has_witness[cur] = 1;
        } else {
            all_hull_certified = false;
        }
    }

    if !all_non_hull_certified || !all_hull_certified {
        return false;
    }
    fill_batch_from_kept(ws, 2, 0);
    true
}
