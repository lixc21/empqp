//! Certified `f64` / 106-bit EFT explicit mpQP and mpLP enumeration engine with portable runtime SIMD acceleration (`empqp-offline`).
//!
//! # Architectural Boundary
//! Computes certified `f64` / 106-bit EFT polyhedral critical-region partitions and piecewise-affine
//! primal/dual optimizer laws over normalized parameter domains `[-1, 1]^p` down to Chebyshev cutoff
//! radius `R_MIN = 1e-7`, accelerated by runtime-dispatched SIMD (`Avx512`, `Avx2Fma`, `Neon`, `Scalar`).
//! Combines whitened Cholesky/MGS-QR and unwhitened Householder QR + EFT-IR KKT solvers, mixed-precision
//! Chebyshev ball screening, minimal H-representation (`minrep`) facet extraction, and geometric
//! neighbor-graph exploration with outward ray-shooting rescue across degenerate ridges.
//!
//! # Primary Types & Entry Points
//! - [`solve_explicit`], [`solve_with_settings`], [`solve_with_settings_prof`], [`solve_with_sink`]:
//!   Top-level explicit enumeration entry points producing [`ExplicitSolution`] or streaming into a [`RegionSink`].
//! - [`FacetBatch`] and [`MinrepWorkspace`]: Reusable Structure-of-Arrays workspace and CSR facet batch
//!   for polyhedral redundancy elimination (`minrep`).
//! - [`PhaseProfiler`], [`PhaseBucket`], [`PhaseStats`]: Cycle-level phase instrumentation (enabled via `--features prof`).
//!
//! # Quick Start
//!
//! ```
//! use empqp_offline::{solve_with_settings, MpqpRaw, SolveSettings, SolveStatus};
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
//! let sol = solve_with_settings(&raw, &SolveSettings::default());
//! assert_eq!(sol.status, SolveStatus::Solved);
//! assert_eq!(sol.n_regions, 3);
//! assert!(sol.diagnostics.max_kkt_residual <= 1e-9);
//! ```

pub mod aux_data;
pub mod domain_decomp;
pub mod engine;
mod farkas_clause;
pub mod graph;
mod graph_expand;
pub mod kkt;
mod kkt_cover;
mod kkt_dd;
mod kkt_lazy;
mod kkt_mgs_qr;
mod kkt_polish;
pub(crate) mod kkt_precomp;
mod kkt_rank1;
pub mod kkt_tier2;
mod kkt_tier2_solve;
mod kkt_witness;
pub mod minrep;
#[cfg(target_arch = "x86_64")]
mod minrep_avx2;
#[cfg(target_arch = "x86_64")]
mod minrep_f32;
mod minrep_f64;
mod minrep_p2;
mod mt;
pub mod presolve;
pub mod prof;
pub mod psd;
mod ray_rescue;
pub mod sinks;
mod steal_pool;
pub mod symmetry;
pub mod visited;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_adv;

pub use aux_data::{
    compute_explicit_aux, compute_explicit_aux_with_deadline, estimate_explicit_aux_bytes,
};
pub use empqp_core::types::{
    ActiveSetKey, ExplicitAuxData, ExplicitSolution, MpqpRaw, MpqpRawView, OutputMap,
    OutputOptions, ProblemClass, RegionFlags, RegionSink, RegionView, ResourceLimits,
    SolveDiagnostics, SolveSettings, SolveStatus, BENCHMARK_RADIUS, R_MIN,
};
pub use engine::{
    solve_explicit, solve_explicit_view, solve_with_settings, solve_with_settings_prof,
    solve_with_settings_prof_view, solve_with_settings_view, solve_with_sink, solve_with_sink_prof,
    solve_with_sink_prof_view, solve_with_sink_view,
};
pub use minrep::{FacetBatch, MinrepWorkspace};
pub use prof::{PhaseBucket, PhaseProfiler, PhaseStats};
pub use sinks::{BoundaryOnlySink, CountOnlySink, FullExplicitSink, LipschitzSink};
pub use visited::{CellState, LocalVisited};
