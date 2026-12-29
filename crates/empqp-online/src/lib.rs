//! Online fixed-parameter QP/LP/PSD-QP solver and unified explicit lookup index (`empqp-online`).
//!
//! # Architectural Boundary
//! Provides the core online runtime engines for parametric quadratic and linear optimization:
//! 1. [`index::ExactSearchIndex`]: Unified pure-deterministic explicit
//!    point-location index (`ParetoSlim`, `MaxSpeed`, `TondelOhdd`, `UltraSlim`) directly consumed
//!    by `ExplicitEvaluator`, `HybridEvaluator`, `empqp-codegen-c`, and `empqp-cuda`.
//! 2. [`OnlineSolver`]: Standalone active-set QP, canonical minimum-norm LP, and proximal-polished
//!    PSD-QP solver used for direct online control, offline seed/ray-rescue queries, and gap verification.
//! 3. [`ExplicitEvaluator`] & [`HybridEvaluator`]: High-level explicit and Top-K hybrid evaluators
//!    supporting 106-bit EFT alignment, zero-allocation single/batch evaluation, `std::thread::scope`
//!    parallel batches, and configurable fallback policies.
//! 4. [`CertifiedActiveSetTree`] (`cert_tree`): Certified shallow hybrid active-set tree combining
//!    deduplicated pre-factored `LDL^T` leaves, stack-allocated DAQP online refinement, sound
//!    offline iteration/FLOP complexity certification, and zero-trust KKT verification.
//!
//! # Key Types & Entry Points
//! - [`ExactSearchIndex`], [`IndexBuildConfig`], [`IndexMode`], [`IndexMemoryReport`],
//!   [`StaticWcetBounds`], [`IndexWorkspace`], [`IndexHitTier`], [`IndexEvalResult`]: Unified index API.
//! - [`CertifiedActiveSetTree`], [`HybridTreeConfig`], [`HybridTreeBuildReport`],
//!   [`CertEvalWorkspace`], [`DaqpQueryStats`], & [`BatchEvalSummary`]: Certified tree API.
//! - [`OnlineSolver`], [`OnlineWorkspace`], [`OnlineSolution`], & [`OnlineStatus`]: Fixed-parameter solver API.
//! - [`ExplicitEvaluator`], [`EvalPrecision`], [`EvalOutcome`], [`EvalResult`], [`BatchEvalResult`],
//!   [`EvalStatus`], [`FallbackPolicy`], & [`REGION_NONE`]: Explicit lookup table evaluator API.
//! - [`compute_online_kkt_jacobian_from_active`] & [`identify_secondary_min_norm_rows`]: Canonical
//!   online KKT primal sensitivity for active-set QP, degenerate PSD-QP, and pure mpLP solutions.
//!
//! # Quick Start
//!
//! ```
//! use empqp_core::types::{
//!     ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveStatus, R_MIN,
//! };
//! use empqp_online::{EvalStatus, ExplicitEvaluator, OnlineSolver, OnlineStatus, OnlineWorkspace};
//!
//! // min 0.5 * 2 * z^2 - 2 * theta * z  s.t.  -0.5 <= z <= 0.5,  theta in [-1, 1]
//! let raw = MpqpRaw {
//!     n: 1,
//!     m: 2,
//!     p: 1,
//!     k_th: 0,
//!     n_eq: 0,
//!     flags: 1,
//!     h: vec![2.0],
//!     f: vec![0.0],
//!     f_th: vec![-2.0],
//!     a: vec![1.0, -1.0],
//!     b: vec![0.5, 0.5],
//!     b_th: vec![0.0, 0.0],
//!     thmin: vec![-1.0],
//!     thmax: vec![1.0],
//!     ath: Vec::new(),
//!     bth: Vec::new(),
//!     eq: Vec::new(),
//!     meta_json: String::new(),
//! };
//!
//! // 1. Direct fixed-parameter active-set solve:
//! let online = OnlineSolver::from_raw(&raw).expect("valid strictly convex QP");
//! let res = online.solve_at(&[0.8]);
//! assert_eq!(res.status, OnlineStatus::Optimal);
//! assert!((res.z[0] - 0.5).abs() < 1e-12);
//!
//! // 2. Explicit point-location lookup over the 3-region partition:
//! let sol = ExplicitSolution {
//!     status: SolveStatus::Solved,
//!     problem_class: ProblemClass::StrictConvexQp,
//!     n: 1,
//!     m: 2,
//!     p: 1,
//!     min_norm_radius: R_MIN,
//!     theta_center: vec![0.0],
//!     theta_scale: vec![1.0],
//!     n_regions: 3,
//!     region_halfspace_offsets: vec![0, 2, 4, 6],
//!     a_reg: vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
//!     b_reg: vec![1.0, -0.5, 0.5, 0.5, -0.5, 1.0],
//!     cheb_centers: vec![-0.75, 0.0, 0.75],
//!     cheb_radii_norm: vec![0.25, 0.5, 0.25],
//!     region_flags: vec![0, 0, 0],
//!     active_offsets: vec![0, 1, 1, 2],
//!     active_indices: vec![1, 0],
//!     f_z: vec![0.0, 1.0, 0.0],
//!     g_z: vec![-0.5, 0.0, 0.5],
//!     aux: None,
//!     diagnostics: SolveDiagnostics::default(),
//! };
//! let eval = ExplicitEvaluator::from_table(sol, Some(online));
//! let mut z = [0.0; 1];
//! let mut ws = OnlineWorkspace::new(1, 2);
//! let out = eval.evaluate_into(&[0.25], &mut z, &mut ws);
//! assert_eq!(out.status, EvalStatus::HitExplicit);
//! assert!((z[0] - 0.25).abs() < 1e-12);
//! ```

pub mod cert_tree;
pub mod evaluator;
mod evaluator_simd;
#[forbid(unsafe_code)]
pub mod hybrid;
pub mod index;
mod kkt_subproblem;
pub mod sensitivity;
pub mod solver;
mod solver_psd;

#[cfg(test)]
mod tests;

pub use cert_tree::{
    BatchEvalSummary, CertEvalWorkspace, CertifiedActiveSetTree, DaqpQueryStats,
    HybridTreeBuildReport, HybridTreeConfig,
};
pub use empqp_core::types::{EvalStatus, FallbackPolicy};
pub use evaluator::{
    BatchEvalResult, EvalOutcome, EvalPrecision, EvalResult, ExplicitEvaluator, REGION_NONE,
};
pub use hybrid::{
    estimate_explicit_solution_bytes, truncate_top_k_solution,
    truncate_top_k_solution_with_ranking, HybridBatchResult, HybridEvaluator, HybridMemoryReport,
    HybridOutcome, HybridPath, HybridResult, HybridStats, HybridWorkspace, TopKRanking,
};
pub use index::{
    EvalResult as IndexEvalResult, ExactSearchIndex, IndexBuildConfig, IndexHitTier,
    IndexMemoryReport, IndexMode, IndexWorkspace, StaticWcetBounds,
};
pub use sensitivity::{compute_online_kkt_jacobian_from_active, identify_secondary_min_norm_rows};
pub use solver::{OnlineSolution, OnlineSolver, OnlineStatus, OnlineWorkspace};
