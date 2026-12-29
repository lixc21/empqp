//! Shared preprocessing, 106-bit EFT centering, certified LP-AABBs, canonical facet dedup,
//! equality-eliminated Schur KKT core, offline law audit/polish, and Farkas isolation.
//!
//! # Architectural Boundary
//! Single Source of Truth consumed by `empqp-online` (`ExactSearchIndex`, `ExplicitEvaluator`,
//! `HybridEvaluator`), `empqp-codegen-c`, and `empqp-cuda`. Contains **zero `unsafe` code** and
//! reuses `empqp-core`'s LP, EFT, and linear algebra primitives without duplicating solvers.

#![forbid(unsafe_code)]

use empqp_core::types::{ExplicitSolution, MpqpRaw};

mod active_sets;
mod audit_polish;
mod geometry;
mod isolation;
mod lu_banach;
mod schur_core;
mod verify;

#[cfg(test)]
mod tests;

pub use active_sets::{ActiveSetStorage, CompactActiveSets};
pub use audit_polish::{polish_solution_laws_in_place, RawLawAudit};
pub use geometry::{
    certified_dual_upper_bound, exact_pow2_scale, fbbt_tighten_norm, lp_certified_max_support,
    normalize_halfspace_row_eft, CanonicalPartition, CanonicalPlane, CenteredHalfspaces,
    RegionAabbBounds, RegionFacetRef, SupportLpScratch,
};
pub use isolation::{
    certify_region_isolation_farkas, lp_certify_pair_disjoint_farkas, regions_provably_separated,
    IsolationReport,
};
#[cfg(test)]
pub(crate) use lu_banach::banach_certify_lu_ir;
pub(crate) use lu_banach::{
    banach_certify_lu_ir_full, degen_cone_lp_max_iters, lu_cert_bounds, matrix_inf_norm,
    LU_IR_BANACH_FAST_MAX_ITERS, LU_IR_BANACH_FAST_RHO_MAX, LU_IR_BANACH_MAX_ITERS,
    LU_IR_BANACH_RHO_MAX, LU_IR_CERT_RHO_MAX,
};
pub use schur_core::{QueryKktCache, SchurQpCore};

/// Hard original-space KKT certification threshold (`<= 1e-9`).
pub const INDEX_KKT_CERT_TOL: f64 = 1e-9;

/// Shared preprocessed partition bundle built ONCE and reused across `ExactSearchIndex`,
/// `ExplicitEvaluator`, `empqp-codegen-c`, and `empqp-cuda` (zero redundant centering/LP-AABBs).
#[derive(Clone, Debug)]
pub struct PreprocessedPartition {
    pub centered: CenteredHalfspaces,
    pub aabb: RegionAabbBounds,
    pub qp_core: Option<SchurQpCore>,
    pub active_sets: CompactActiveSets,
    pub audit: RawLawAudit,
}

impl PreprocessedPartition {
    /// Run single-pass EFT centering, Schur core setup, active-set compression, law audit/polish
    /// (with parallel offline Banach LDLT pre-certification), and certified LP-AABB tightening.
    pub fn build(
        sol: &ExplicitSolution,
        raw: Option<&MpqpRaw>,
        tol: f64,
        collect_extreme_verts: bool,
        threads: usize,
    ) -> Result<Self, String> {
        let nr = sol.n_regions;
        if sol.active_offsets.len() != nr + 1 {
            return Err(format!(
                "active_offsets len {} != n_regions + 1 ({})",
                sol.active_offsets.len(),
                nr + 1
            ));
        }
        if sol.active_offsets[0] != 0 {
            return Err(format!(
                "active_offsets[0] = {} != 0",
                sol.active_offsets[0]
            ));
        }
        let na = sol.active_indices.len();
        for r in 0..nr {
            let a0 = sol.active_offsets[r];
            let a1 = sol.active_offsets[r + 1];
            if a1 < a0 || (a1 as usize) > na || a1 > (usize::MAX as u64) {
                return Err(format!(
                    "malformed active_offsets at region {r}: [{a0}, {a1}) (active_indices={na})"
                ));
            }
        }
        if sol.active_offsets[nr] as usize != na {
            return Err(format!(
                "active_offsets[{nr}] = {} != active_indices.len() ({na})",
                sol.active_offsets[nr]
            ));
        }
        let centered = CenteredHalfspaces::build(sol, raw, threads)?;
        let qp_core = raw.and_then(SchurQpCore::try_from_raw);
        let is_eq_vec: Option<Vec<bool>> = raw.map(|r| {
            let mut v = vec![false; r.m];
            for &ei in &r.eq {
                if (ei as usize) < r.m {
                    v[ei as usize] = true;
                }
            }
            v
        });
        let mut active_sets = CompactActiveSets::build(sol, is_eq_vec.as_deref());
        let audit = RawLawAudit::run_with_banach_precert(
            sol,
            qp_core.as_ref(),
            2e-11,
            threads,
            Some(&mut active_sets),
        );
        if let Some(qp) = qp_core.as_ref() {
            active_sets.populate_lu_banach_cert_bits(qp, threads);
        }
        let aabb =
            RegionAabbBounds::build(&centered, tol.max(1e-9), collect_extreme_verts, threads);
        Ok(Self {
            centered,
            aabb,
            qp_core,
            active_sets,
            audit,
        })
    }
}
