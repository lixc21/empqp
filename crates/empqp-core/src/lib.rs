//! Core numerical linear algebra, LP, EFT, problem normalization, and serialization crate for `empQP`.
//!
//! # Architectural Boundary
//! Zero external crate dependencies, zero `-C target-cpu=native`, and zero platform C math runtime
//! (`fma` / `fmaf`) imports. Provides the shared mathematical primitives, data structures, and
//! runtime-dispatched SIMD kernels consumed by offline enumeration, online evaluation, and verification.
//!
//! # Primary Modules & Exports
//! - [`types`] & [`io`]: Problem (`MpqpRaw`) and solution (`ExplicitSolution`) schemas and binary formats.
//! - [`problem`]: Equality elimination, Cholesky whitening, and normalized parameter scaling.
//! - [`eft`] & [`linalg`]: Error-free transformations (106-bit EFT-IR), Cholesky, SVD, and QR factorizations.
//! - [`lp`], [`cheb_lp`], & [`lp_f32`]: Dual Simplex and mixed-precision `f32`/`f64` Chebyshev ball LP solvers.
//! - [`cpu`], [`simd`], & [`simd_soa`]: Runtime ISA dispatch and 64-byte-aligned SoA kernels.

pub mod active_set;
pub mod cheb_lp;
pub mod cpu;
pub mod eft;
pub mod eft_cert;
pub mod io;
pub mod linalg;
pub mod lp;
mod lp_basis;
pub mod lp_f32;
#[cfg(target_arch = "x86_64")]
mod lp_f32_avx2;
pub mod lp_stack;
pub mod problem;
pub mod simd;
#[cfg(target_arch = "aarch64")]
mod simd_neon;
pub mod simd_soa;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd_x86;
pub mod types;

#[cfg(test)]
mod tests;

pub use cpu::{fmadd, fmadd_f32, AlignedVec, CpuTier, CACHE_LINE_ALIGN};
pub use eft::{
    compute_mutex_partners, dyadic_mul_canonical, dyadic_sum_is_strictly_positive, eft_affine_eval,
    eft_affine_sub, eft_dot, eft_dot_value, eft_kkt_residual, exact_antiparallel_normals,
    exact_collinear_normals, f64_dyadic_parts, quick_two_sum, scaled_linear_residual,
    solve_kkt_eft_ir, two_prod, two_sum, EftIrResult, EFT_IR_ACCEPT, EFT_IR_EARLY_EXIT,
};
pub use io::{
    crc32_ieee, EMPSOL10_HEADER_SIZE, EMPSOL10_MAGIC, EMPSOL10_VERSION, FLAG_HAS_EQ,
    FLAG_HAS_POLYHEDRAL_THETA, FLAG_POINT_SYMMETRIC, FLAG_ROW_MAJOR, FLAG_STRICT_CONVEX,
    MPQPBIN_KNOWN_FLAGS_MASK,
};
pub use linalg::{
    cert_below_from_y_f64, cert_below_from_y_f64_ws, cholesky_lower, cholesky_solve,
    cholesky_solve_in_place, estimate_cond2_from_chol, estimate_cond2_l, inv_l_fro2, jacobi_svd,
    neumaier_dot, neumaier_dot_with_err, pivoted_qr, pivoted_qr_into, pivoted_qr_or_licq,
    pivoted_qr_or_licq_into, qr_apply_qt, qr_extract_q, qr_rank_and_rcond, qr_solve_ls,
    qr_solve_ls_into, solve_lower_in_place, solve_unwhitened_kkt_eft_ir,
    solve_upper_from_lower_t_in_place, svd_solve_min_norm, symmetric_eig_minmax, verify_kkt_orig,
    verify_kkt_orig_view, verify_kkt_orig_view_ws, verify_kkt_orig_ws, JacobiSvd, KktResiduals,
    PivotedQr, RowEquilibratedKktSolver,
};
pub use lp::{
    solve_chebyshev_ball_lp, solve_fixed_lp, solve_fixed_lp_with_deadline, CenterVec, ChebLpResult,
    ChebStatus, DualSimplexLp, LpCert, LpStatus, StackDualSimplex64, StackLpOutcome,
    STACK_LP_MAX_D,
};
pub use lp_f32::{
    solve_chebyshev_ball_lp_f32, solve_chebyshev_ball_lp_fast, solve_chebyshev_ball_lp_fast_opts,
    solve_chebyshev_ball_lp_fast_trailing_box, ChebLpF32Warm, ChebLpScratch,
};
pub use problem::{classify_problem_with_chol, NormalizedProblem};
pub use simd::{
    align_up, build_kkt_rows_f64_batch_opts, price_max_f32, price_max_f32_with_tier,
    ray_shoot_certified_f32, ray_shoot_certified_f32_with_tier, ray_shoot_f64,
    ray_shoot_f64_with_tier, ComponentwiseRowErr, HalfspaceSoA, KktRowOutOpts, RayCertF32,
    RayShootResult, SimdFloat, LANE_ALIGN,
};
pub use types::{
    ActiveSetBitIter, ActiveSetKey, EvalStatus, ExplicitAuxData, ExplicitSolution, FallbackPolicy,
    MpqpRaw, MpqpRawView, OutputMap, OutputOptions, ProblemClass, RegionFlags, RegionSink,
    RegionView, ResourceLimits, SolveDiagnostics, SolveSettings, SolveStatus, BENCHMARK_RADIUS,
    R_MIN, R_MIN_FLOOR,
};
