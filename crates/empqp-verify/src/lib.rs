//! Independent explicit solution verifier and cross-solver auditor (`empqp-verify`).
//!
//! # Architectural Boundary
//! Certifies [`ExplicitSolution`] tables directly against `&MpqpRaw` with zero dependency on
//! `empqp-offline`. Executes a five-stage verification pipeline:
//! 1. Structural, CSR, finiteness, diagnostic-invariant, and `ExplicitAuxData` checks ([`structural`]),
//! 2. Normalized domain/region geometry and H-rep Chebyshev ball consistency ([`geometry`]),
//! 3. Original-coordinate pointwise and full-ball (`<= 1e-9`) affine KKT verification ([`kkt`]),
//! 4. Certified `k`-DOP BVH pairwise distinct-law overlap auditing across all convex classes ([`bvh_overlap`], [`slab_cert`]),
//! 5. Global uncovered-domain gap auditing via outward facet rays and Halton probes ([`gap_audit`], [`gap_witness`]).
//!
//! # Key Types & Entry Points
//! - [`verify_solution`] & [`verify_solution_with_config`]: Run the complete independent verification pipeline
//!   and return a [`VerifyReport`] with deterministic [`VerifyStatus`] priority.
//! - [`certify_large_witnesses`], [`audit_external_tier_a`], [`compute_tier_b_distinct_laws`], &
//!   [`build_fair_audit_row`]: Cross-solver completeness and optimality auditing ([`fair_audit`]).

pub mod bvh_overlap;
mod cheb_lp32;
pub mod fair_audit;
pub mod gap_audit;
pub mod gap_witness;
pub mod geometry;
pub mod kkt;
pub(crate) mod slab_cert;
pub mod structural;
pub mod types;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use empqp_core::lp::ChebStatus;
use empqp_core::types::{ExplicitSolution, MpqpRaw, MpqpRawView, SolveStatus};

pub use fair_audit::{
    audit_external_tier_a, build_fair_audit_row, certify_large_witnesses,
    compute_tier_b_distinct_laws,
};
use types::{merge_accs_into_report, LocalVerifyAcc};
pub use types::{
    AuditStatus, CertifiedWitness, ExternalRegion, ExternalTable, FairAuditRow, TierAMiss,
    TierAMissKind, TierAResult, TierBResult, VerifyConfig, VerifyReport, VerifyStatus,
    WitnessCertificationSummary,
};

/// Verify an `ExplicitSolution` against `&MpqpRaw` using default `VerifyConfig`.
pub fn verify_solution(raw: &MpqpRaw, sol: &ExplicitSolution) -> VerifyReport {
    verify_solution_with_config(raw, sol, &VerifyConfig::default())
}

/// Verify an `ExplicitSolution` against a borrowed [`MpqpRawView`] using default `VerifyConfig`.
pub fn verify_solution_view(raw: MpqpRawView<'_>, sol: &ExplicitSolution) -> VerifyReport {
    verify_solution_view_with_config(raw, sol, &VerifyConfig::default())
}

/// Independently verify an `ExplicitSolution` against a borrowed [`MpqpRawView`] under `config`.
pub fn verify_solution_view_with_config(
    raw: MpqpRawView<'_>,
    sol: &ExplicitSolution,
    config: &VerifyConfig,
) -> VerifyReport {
    let owned = raw.to_owned_raw();
    verify_solution_with_config(&owned, sol, config)
}

/// Independently verify an `ExplicitSolution` against `&MpqpRaw` under `config`.
pub fn verify_solution_with_config(
    raw: &MpqpRaw,
    sol: &ExplicitSolution,
    config: &VerifyConfig,
) -> VerifyReport {
    let t0 = Instant::now();
    let deadline = config.max_time_secs.and_then(|t| {
        if !t.is_finite() {
            return None;
        }
        if t > 0.0 {
            Duration::try_from_secs_f64(t)
                .ok()
                .and_then(|d| t0.checked_add(d))
        } else {
            Some(t0)
        }
    });
    let mut report = VerifyReport::default();

    // 1) Structural, dimensional, CSR, bounds, flags, and ExplicitAuxData checks.
    structural::validate_structure(raw, sol, config, &mut report);
    if report.structural_errors > 0 {
        report.finalize(t0.elapsed().as_secs_f64());
        return report;
    }

    if sol.status != SolveStatus::Solved {
        report.structural_errors += 1;
        report.push_reason(
            format!(
                "[status] solution status is {:?} (verify_solution expects SolveStatus::Solved)",
                sol.status
            ),
            config.max_fail_reasons,
        );
        report.finalize(t0.elapsed().as_secs_f64());
        return report;
    }

    // 2) Direct raw parameter normalization `(c, s)`, normalized `K_norm`, and sparse raw precomp.
    let dom = geometry::RawNormDomain::from_raw(raw);
    let pre = kkt::VerifyRawPrecomp::from_raw(raw, &dom.s);
    let strict_convex = geometry::is_strictly_convex_raw(raw);
    let eff_threads = config.effective_threads();
    let nr = sol.n_regions;

    // 3) Build normalized H-reps + exact independent Chebyshev balls, verify KKT + ball-wide affine KKT,
    //    and verify H-rep / interior consistency for EVERY region (unified zero-alloc helper for 1T & MT).
    let mut regions = if nr < 64 || eff_threads <= 1 {
        let mut regs = Vec::with_capacity(nr);
        let mut sc = kkt::Stage23Scratch::new(raw.n, raw.m, dom.p, dom.n_ath);
        let mut kkt_out = kkt::RegionKktAudit::empty_with_cap(raw.n, raw.m, dom.p);
        let mut theta_c_norm = vec![0.0f64; dom.p];
        let mut acc = LocalVerifyAcc::default();
        let mut tmp_rep = VerifyReport::default();
        let remaining_cap = config
            .max_fail_reasons
            .saturating_sub(report.fail_reasons.len());
        for r in 0..nr {
            if (r & 15) == 0 && deadline.is_some_and(|dl| Instant::now() >= dl) {
                merge_accs_into_report(vec![acc], &mut report, config.max_fail_reasons);
                report.unresolved_gaps += 1;
                report.push_reason(
                    format!("[timeout] verification max_time_secs reached at region {r}/{nr}"),
                    config.max_fail_reasons,
                );
                report.finalize(t0.elapsed().as_secs_f64());
                return report;
            }
            let Some(reg) = verify_single_region(
                raw,
                &pre,
                sol,
                &dom,
                r,
                strict_convex,
                config,
                deadline,
                remaining_cap,
                &mut sc,
                &mut kkt_out,
                &mut theta_c_norm,
                &mut tmp_rep,
                &mut acc,
            ) else {
                merge_accs_into_report(vec![acc], &mut report, config.max_fail_reasons);
                report.unresolved_gaps += 1;
                report.push_reason(
                    format!("[timeout] verification max_time_secs reached at region {r}/{nr}"),
                    config.max_fail_reasons,
                );
                report.finalize(t0.elapsed().as_secs_f64());
                return report;
            };
            regs.push(reg);
        }
        merge_accs_into_report(vec![acc], &mut report, config.max_fail_reasons);
        regs
    } else {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            report.unresolved_gaps += 1;
            report.push_reason(
                format!("[timeout] verification max_time_secs reached at region 0/{nr}"),
                config.max_fail_reasons,
            );
            report.finalize(t0.elapsed().as_secs_f64());
            return report;
        }
        let chunk = (nr / (eff_threads * 8)).clamp(16, 256);
        let n_workers = eff_threads.min(nr.div_ceil(chunk)).max(1);
        let next_start = AtomicUsize::new(0);
        let timed_out = AtomicBool::new(false);
        let remaining_cap = config
            .max_fail_reasons
            .saturating_sub(report.fail_reasons.len());
        let dom_ref = &dom;
        let pre_ref = &pre;
        let next_start_ref = &next_start;
        let timed_out_ref = &timed_out;

        let (worker_outputs, stage3_panicked): (
            Vec<(
                Vec<(usize, Vec<geometry::NormalizedRegion>)>,
                LocalVerifyAcc,
            )>,
            bool,
        ) = std::thread::scope(|scope| {
            let run_worker = || {
                let mut chunks_out: Vec<(usize, Vec<geometry::NormalizedRegion>)> = Vec::new();
                let mut sc = kkt::Stage23Scratch::new(raw.n, raw.m, dom_ref.p, dom_ref.n_ath);
                let mut kkt_out = kkt::RegionKktAudit::empty_with_cap(raw.n, raw.m, dom_ref.p);
                let mut theta_c_norm = vec![0.0f64; dom_ref.p];
                let mut acc = LocalVerifyAcc::default();
                let mut tmp_rep = VerifyReport::default();
                loop {
                    if timed_out_ref.load(Ordering::Relaxed) {
                        break;
                    }
                    let start = next_start_ref.fetch_add(chunk, Ordering::Relaxed);
                    if start >= nr {
                        break;
                    }
                    let end = (start + chunk).min(nr);
                    let mut local_regs = Vec::with_capacity(end - start);
                    for (local_i, r) in (start..end).enumerate() {
                        if (local_i & 15) == 0 {
                            if timed_out_ref.load(Ordering::Relaxed) {
                                break;
                            }
                            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                                timed_out_ref.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        let Some(reg) = verify_single_region(
                            raw,
                            pre_ref,
                            sol,
                            dom_ref,
                            r,
                            strict_convex,
                            config,
                            deadline,
                            remaining_cap,
                            &mut sc,
                            &mut kkt_out,
                            &mut theta_c_norm,
                            &mut tmp_rep,
                            &mut acc,
                        ) else {
                            timed_out_ref.store(true, Ordering::Relaxed);
                            break;
                        };
                        local_regs.push(reg);
                    }
                    if !local_regs.is_empty() {
                        chunks_out.push((start, local_regs));
                    }
                }
                (chunks_out, acc)
            };
            let mut handles = Vec::with_capacity(n_workers);
            for _ in 0..n_workers {
                if let Ok(h) = std::thread::Builder::new()
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, run_worker)
                {
                    handles.push(h);
                }
            }
            let mut outs = Vec::with_capacity(handles.len().max(1));
            let mut panicked = false;
            if handles.is_empty() {
                outs.push(run_worker());
            } else {
                for h in handles {
                    match h.join() {
                        Ok(out) => outs.push(out),
                        Err(_) => panicked = true,
                    }
                }
            }
            (outs, panicked)
        });

        let mut all_chunks: Vec<(usize, Vec<geometry::NormalizedRegion>)> = Vec::new();
        let mut accs = Vec::with_capacity(worker_outputs.len());
        for (chunks_out, acc) in worker_outputs {
            all_chunks.extend(chunks_out);
            accs.push(acc);
        }
        merge_accs_into_report(accs, &mut report, config.max_fail_reasons);

        if stage3_panicked {
            report.unresolved_gaps += 1;
            report.push_reason(
                "[internal] stage-3 region audit worker terminated unexpectedly".to_string(),
                config.max_fail_reasons,
            );
            report.finalize(t0.elapsed().as_secs_f64());
            return report;
        }

        if timed_out.load(Ordering::Relaxed) {
            report.unresolved_gaps += 1;
            report.push_reason(
                format!("[timeout] verification max_time_secs reached during region audit ({nr} regions)"),
                config.max_fail_reasons,
            );
            report.finalize(t0.elapsed().as_secs_f64());
            return report;
        }

        all_chunks.sort_by_key(|(start, _)| *start);
        let mut regs = Vec::with_capacity(nr);
        for (start, chunk_regs) in all_chunks {
            debug_assert_eq!(regs.len(), start);
            regs.extend(chunk_regs);
        }
        debug_assert_eq!(regs.len(), nr);
        regs
    };

    // 4) Distinct-law pairwise overlap detection across all convex problem classes
    //    (both strictly convex mpQP and canonical minimum-norm PSD-QP / mpLP).
    let shared_bvh = bvh_overlap::audit_strict_convex_overlaps_mut(
        raw,
        sol,
        &dom,
        &mut regions,
        config,
        eff_threads,
        deadline,
        &mut report,
    );

    // 5) Global uncovered-domain gap audit (`>= min_norm_radius`), reusing the certified multi-slab BVH!
    if config.gap_audit_enabled && !deadline.is_some_and(|dl| Instant::now() >= dl) {
        gap_audit::audit_uncovered_gaps_with_bvh(
            raw,
            sol,
            &dom,
            &regions,
            shared_bvh.as_ref(),
            strict_convex,
            config,
            eff_threads,
            deadline,
            &mut report,
        );
    } else if config.gap_audit_enabled && deadline.is_some_and(|dl| Instant::now() >= dl) {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[timeout] verification max_time_secs reached before gap audit".to_string(),
            config.max_fail_reasons,
        );
    } else if regions.is_empty() && !dom.empty_domain {
        report.unresolved_gaps += 1;
        report.push_reason(
            "[coverage] Solved solution has 0 regions while gap audit is disabled".to_string(),
            config.max_fail_reasons,
        );
    }

    report.finalize(t0.elapsed().as_secs_f64());
    report
}

/// Unified zero-allocation per-region Stage 2 (Cheb) + Stage 3 (KKT) + Stage 2c (H-rep/interior)
/// audit helper shared by 1T and MT paths. Returns `None` iff wall-clock `deadline` elapsed.
#[allow(clippy::too_many_arguments)]
fn verify_single_region(
    raw: &MpqpRaw,
    pre: &kkt::VerifyRawPrecomp,
    sol: &ExplicitSolution,
    dom: &geometry::RawNormDomain,
    r: usize,
    strict_convex: bool,
    config: &VerifyConfig,
    deadline: Option<Instant>,
    remaining_cap: usize,
    sc: &mut kkt::Stage23Scratch,
    kkt_out: &mut kkt::RegionKktAudit,
    theta_c_norm: &mut [f64],
    tmp_rep: &mut VerifyReport,
    acc: &mut LocalVerifyAcc,
) -> Option<geometry::NormalizedRegion> {
    let (a_orig, b_orig) = sol.region_halfspaces(r);
    let reg = geometry::NormalizedRegion::build_with_scratch(dom, a_orig, b_orig, deadline, sc);
    if reg.cheb_lp.status == ChebStatus::NumericalError
        && deadline.is_some_and(|dl| Instant::now() >= dl)
    {
        return None;
    }

    let theta_c_orig = sol.region_cheb_center(r);
    dom.orig_to_norm_into(theta_c_orig, theta_c_norm);
    let mut r_check = reg
        .cheb_lp
        .r_lower_64
        .max(0.0)
        .min(sol.cheb_radii_norm[r].max(0.0));
    // On extreme off-center narrow domains (|theta_c_orig| >> s_j), IEEE-754 f64 quantization of
    // the stored original-coordinate center `theta_c_orig` shifts `theta_c_norm` by up to
    // `~0.5 * eps * |theta_c_orig| / s_j`. Cap `r_check` to the actual inscribed radius around
    // `theta_c_norm` within that quantization bound so the audited ball never protrudes outside
    // the region's own halfspaces while leaving O(1)-scaled checks unchanged (`< 1e-14`).
    let mut coord_quant_sq = 0.0f64;
    for &j in &dom.free_dims {
        if dom.s[j] > 0.0 {
            let q = (0.5 * f64::EPSILON * theta_c_orig[j].abs()) / dom.s[j];
            if q.is_finite() {
                coord_quant_sq += q * q;
            }
        }
    }
    let coord_quant_norm = coord_quant_sq.sqrt();
    if coord_quant_norm > 0.0 && coord_quant_norm.is_finite() {
        let p = dom.p;
        let mut r_at_center = r_check;
        for &j in &dom.free_dims {
            r_at_center = r_at_center.min(1.0 - theta_c_norm[j].abs());
        }
        for i in 0..reg.unit_b.len() {
            if !reg.valid_row[i] {
                continue;
            }
            let margin = structural::eft_affine_sub(
                reg.unit_b[i],
                &reg.unit_a[i * p..(i + 1) * p],
                theta_c_norm,
            );
            r_at_center = r_at_center.min(margin);
        }
        for i in 0..dom.n_ath {
            let margin = structural::eft_affine_sub(
                dom.bth_norm[i],
                &dom.ath_norm[i * p..(i + 1) * p],
                theta_c_norm,
            );
            r_at_center = r_at_center.min(margin);
        }
        if r_at_center.is_finite()
            && r_at_center >= 0.5 * r_check
            && r_at_center < r_check
            && (r_check - r_at_center) <= 2.0 * coord_quant_norm
        {
            r_check = r_at_center;
        }
    }
    kkt::verify_region_kkt_and_ball_with_scratch(
        raw,
        pre,
        sol,
        r,
        &dom.c,
        &dom.s,
        theta_c_norm,
        theta_c_orig,
        r_check,
        config.kkt_tol,
        config.ball_kkt_tol,
        strict_convex,
        config.check_aux_data,
        sc,
        kkt_out,
    );
    acc.record_kkt_err(kkt_out.max_err);
    if !kkt_out.passed {
        acc.kkt_failures += 1;
        if let Some(reason) = &kkt_out.fail_reason {
            acc.push_tagged_reason((r, 0), format!("[kkt] {reason}"), remaining_cap);
        }
    }

    tmp_rep.interior_failures = 0;
    tmp_rep.hrep_mismatches = 0;
    tmp_rep.fail_reasons.clear();
    geometry::audit_region_hrep_and_interior_with_scratch(
        raw, pre, sol, dom, &reg, kkt_out, r, config, true, sc, tmp_rep,
    );
    acc.interior_failures += tmp_rep.interior_failures;
    acc.hrep_mismatches += tmp_rep.hrep_mismatches;
    for (sub_i, reason) in tmp_rep.fail_reasons.drain(..).enumerate() {
        acc.push_tagged_reason((r, sub_i + 1), reason, remaining_cap);
    }
    Some(reg)
}
