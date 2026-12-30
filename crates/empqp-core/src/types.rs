//! Core public data structures, status codes, and binary serialization for `empqp`.
//!
//! # Architectural Boundary
//! Defines the foundational problem, configuration, solution, and streaming-sink types shared across
//! `empqp-core`, `empqp-online`, `empqp-offline`, `empqp-verify`, and `empqp-cli`. Encapsulates raw
//! quadratic/linear program inputs (`MpqpRaw`) with binary `.mpqpbin` I/O, explicit polyhedral lookup
//! tables (`ExplicitSolution`, `ExplicitAuxData`), and online evaluation policies (`FallbackPolicy`, `EvalStatus`).
//!
//! # Primary Types & Entry Points
//! - [`MpqpRaw`]: Unnormalized mpQP / mpLP problem specification with `.mpqpbin` reader/writer,
//!   objective evaluator (`eval_objective`), and primal feasibility check (`max_primal_violation`).
//! - [`SolveSettings`], [`ResourceLimits`], [`OutputOptions`], [`SolveDiagnostics`]: Offline solver configuration
//!   and telemetry anchored at [`R_MIN`] (`1e-7`) and [`BENCHMARK_RADIUS`] (`1e-6`).
//! - [`ExplicitSolution`], [`RegionView`], [`RegionSink`]: Compact CSR explicit critical-region partition and laws.
//! - [`FallbackPolicy`] and [`EvalStatus`]: Point-location policy and status descriptors for `empqp-online`.

use std::fmt;

use crate::cpu::fmadd;
use crate::eft::{eft_affine_eval, eft_dot, two_prod, two_sum};

/// Default normalized Chebyshev radius cutoff (`R_MIN = 1e-7`).
pub const R_MIN: f64 = 1e-7;

/// Hard numerical lower bound for explicit user-supplied `min_norm_radius` (`1e-10`).
pub const R_MIN_FLOOR: f64 = 1e-10;

/// Standard benchmark-aligned normalized Chebyshev radius (`1e-6`).
pub const BENCHMARK_RADIUS: f64 = 1e-6;

/// Classification of an mpQP / mpLP problem after validation and shared Cholesky analysis.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ProblemClass {
    StrictConvexQp = 0,
    PositiveSemidefiniteQp = 1,
    LinearProgram = 2,
    NonConvex = 3,
    Infeasible = 4,
    EmptyParameterDomain = 5,
    Unbounded = 6,
}

impl ProblemClass {
    #[inline]
    pub fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::StrictConvexQp),
            1 => Some(Self::PositiveSemidefiniteQp),
            2 => Some(Self::LinearProgram),
            3 => Some(Self::NonConvex),
            4 => Some(Self::Infeasible),
            5 => Some(Self::EmptyParameterDomain),
            6 => Some(Self::Unbounded),
            _ => None,
        }
    }
}

/// Terminal status of an explicit or online solve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    Solved,
    Infeasible,
    EmptyParameterDomain,
    NonConvex,
    Unbounded,
    InvalidInput,
    TimeLimitReached,
    RegionLimitReached,
    MemoryLimitReached,
    NumericalError { reason: String },
}

impl SolveStatus {
    #[inline]
    pub fn code(&self) -> u8 {
        match self {
            Self::Solved => 0,
            Self::Infeasible => 1,
            Self::EmptyParameterDomain => 2,
            Self::NonConvex => 3,
            Self::Unbounded => 4,
            Self::InvalidInput => 5,
            Self::TimeLimitReached => 6,
            Self::RegionLimitReached => 7,
            Self::MemoryLimitReached => 8,
            Self::NumericalError { .. } => 9,
        }
    }

    pub fn from_code(code: u8, reason: Option<String>) -> Option<Self> {
        match code {
            0 => Some(Self::Solved),
            1 => Some(Self::Infeasible),
            2 => Some(Self::EmptyParameterDomain),
            3 => Some(Self::NonConvex),
            4 => Some(Self::Unbounded),
            5 => Some(Self::InvalidInput),
            6 => Some(Self::TimeLimitReached),
            7 => Some(Self::RegionLimitReached),
            8 => Some(Self::MemoryLimitReached),
            9 => Some(Self::NumericalError {
                reason: reason.unwrap_or_default(),
            }),
            _ => None,
        }
    }
}

impl fmt::Display for SolveStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Solved => write!(f, "Solved"),
            Self::Infeasible => write!(f, "Infeasible"),
            Self::EmptyParameterDomain => write!(f, "EmptyParameterDomain"),
            Self::NonConvex => write!(f, "NonConvex"),
            Self::Unbounded => write!(f, "Unbounded"),
            Self::InvalidInput => write!(f, "InvalidInput"),
            Self::TimeLimitReached => write!(f, "TimeLimitReached"),
            Self::RegionLimitReached => write!(f, "RegionLimitReached"),
            Self::MemoryLimitReached => write!(f, "MemoryLimitReached"),
            Self::NumericalError { reason } => write!(f, "NumericalError({reason})"),
        }
    }
}

/// Optional deterministic resource caps for explicit enumeration.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResourceLimits {
    pub max_regions: Option<usize>,
    pub max_time_secs: Option<f64>,
    pub max_memory_bytes: Option<usize>,
}

impl ResourceLimits {
    pub fn validate(&self) -> Result<(), SolveStatus> {
        if let Some(t) = self.max_time_secs {
            if !t.is_finite() || t <= 0.0 {
                return Err(SolveStatus::InvalidInput);
            }
        }
        Ok(())
    }
}

/// Linear output projection `y*(theta) = C z*(theta) + d`.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputMap {
    pub ny: usize,
    /// Row-major `ny x n`.
    pub c: Vec<f64>,
    /// Length `ny`.
    pub d: Vec<f64>,
}

impl OutputMap {
    pub fn validate(&self, n: usize) -> Result<(), String> {
        if self.ny == 0 {
            return Err("OutputMap ny must be >= 1".to_string());
        }
        let expected_c = self
            .ny
            .checked_mul(n)
            .ok_or_else(|| "OutputMap ny * n overflow".to_string())?;
        if self.c.len() != expected_c {
            return Err(format!(
                "OutputMap C length {} != ny*n ({expected_c})",
                self.c.len()
            ));
        }
        if self.d.len() != self.ny {
            return Err(format!(
                "OutputMap d length {} != ny ({})",
                self.d.len(),
                self.ny
            ));
        }
        if self.c.iter().any(|v| !v.is_finite()) || self.d.iter().any(|v| !v.is_finite()) {
            return Err("OutputMap contains non-finite values".to_string());
        }
        Ok(())
    }
}

/// Controls which explicit law/auxiliary outputs are materialized.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputOptions {
    pub compute_primal_laws: bool,
    pub compute_duals: bool,
    pub compute_value_fn: bool,
    pub output_map: Option<OutputMap>,
}

impl Default for OutputOptions {
    fn default() -> Self {
        Self {
            compute_primal_laws: true,
            compute_duals: false,
            compute_value_fn: false,
            output_map: None,
        }
    }
}

/// Official `empQP 1.0` solver configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveSettings {
    /// Minimum normalized Chebyshev radius (`>= R_MIN_FLOOR = 1e-10`, finite; default `R_MIN = 1e-7`).
    pub min_norm_radius: f64,
    /// Number of worker threads (`1` = deterministic single-thread path).
    pub threads: usize,
    pub limits: ResourceLimits,
    pub output: OutputOptions,
    /// Per-leaf visited budget for density-adaptive cooperative coarse-leaf domain decomposition:
    /// `0` = automatic (active when `max_memory_bytes > 0 && (sink.is_count_only() || sink.is_lipschitz_only())`,
    /// using a single coarse leaf capped at `0.55 * max_memory_bytes` shared by all threads; monolithic otherwise);
    /// `> 0` = force domain decomposition at this per-leaf visited budget.
    pub decomp_budget: usize,
    /// When `false` (default in `v1.0.1`), critical regions whose certified Chebyshev radius interval
    /// `[r_lower, r_upper]` straddles `min_norm_radius` after 106-bit `Dd` tightening continue safely
    /// (keep-biased if KKT `<= 1e-9` with positive nominal radius, or demoted to `Thin`/`ZeroOrSubEps`
    /// if nominal radius `<= 0`) and are counted in `SolveDiagnostics::n_ambiguous_radius_*`.
    /// Set `true` to restore `v1.0.0` strict fail-closed `NumericalError` on ambiguous `r_cut` intervals.
    pub strict_radius_cut: bool,
}

impl Default for SolveSettings {
    fn default() -> Self {
        Self {
            min_norm_radius: R_MIN,
            threads: 1,
            limits: ResourceLimits::default(),
            output: OutputOptions::default(),
            decomp_budget: 0,
            strict_radius_cut: false,
        }
    }
}

impl SolveSettings {
    #[inline]
    pub fn with_min_radius(min_norm_radius: f64) -> Self {
        Self {
            min_norm_radius,
            ..Self::default()
        }
    }

    #[inline]
    pub fn benchmark() -> Self {
        Self::with_min_radius(BENCHMARK_RADIUS)
    }

    pub fn validate(&self) -> Result<(), SolveStatus> {
        if !self.min_norm_radius.is_finite() || self.min_norm_radius < R_MIN_FLOOR {
            return Err(SolveStatus::InvalidInput);
        }
        if self.threads == 0 {
            return Err(SolveStatus::InvalidInput);
        }
        self.limits.validate()?;
        Ok(())
    }
}

/// Per-region provenance and degeneracy bitflags in [`ExplicitSolution::region_flags`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RegionFlags(pub u32);

impl RegionFlags {
    pub const USED_QR_PROTECTION: u32 = 1 << 0;
    pub const IS_DEGENERATE_PRIMAL: u32 = 1 << 1;
    pub const IS_DEGENERATE_DUAL: u32 = 1 << 2;
    pub const IS_RADIUS_LOWER_BOUND: u32 = 1 << 3;
    pub const ALL_VALID_MASK: u32 = Self::USED_QR_PROTECTION
        | Self::IS_DEGENERATE_PRIMAL
        | Self::IS_DEGENERATE_DUAL
        | Self::IS_RADIUS_LOWER_BOUND;

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn is_valid_bits(bits: u32) -> bool {
        (bits & !Self::ALL_VALID_MASK) == 0
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.0 & mask) == mask
    }

    #[inline]
    pub fn insert(&mut self, mask: u32) {
        debug_assert!(Self::is_valid_bits(mask));
        self.0 |= mask;
    }
}

/// Borrowed view of a single emitted critical region passed to a `RegionSink`.
#[derive(Clone, Copy, Debug)]
pub struct RegionView<'a> {
    pub region_idx: usize,
    pub active_set: &'a [u32],
    pub n_facets: usize,
    /// Normalized-coordinate halfspaces `A_norm theta_norm <= b_norm` (`n_facets * p`).
    pub a_norm: &'a [f64],
    pub b_norm: &'a [f64],
    /// Original-coordinate halfspaces `A_orig theta <= b_orig` (`n_facets * p`).
    pub a_orig: &'a [f64],
    pub b_orig: &'a [f64],
    /// Normalized Chebyshev center (`p`).
    pub cheb_center_norm: &'a [f64],
    /// Original-coordinate Chebyshev center (`p`).
    pub cheb_center_orig: &'a [f64],
    /// Certified normalized Chebyshev radius.
    pub cheb_radius_norm: f64,
    /// Optional primal affine law `z*(theta) = F_z theta + g_z` in original coords (`n * p`, `n`).
    pub f_z: Option<&'a [f64]>,
    pub g_z: Option<&'a [f64]>,
    pub flags: RegionFlags,
}

/// Constant-memory aggregated Lipschitz summary for streaming / domain-decomposed reduction.
///
/// Tracks worst-case induced matrix norms (`L2` spectral, `L1` max-col-sum, `Linf` max-row-sum,
/// and Frobenius) of the primal law `F_z` (or projected `C * F_z` / row sub-slice `F_z[rows, :]`),
/// together with the worst-case witness (`cheb_center_orig` and `active_set`) achieving `max_spectral_norm`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LipschitzSummary {
    pub n_regions: usize,
    pub max_spectral_norm: f64,
    pub max_frobenius_norm: f64,
    pub max_l1_norm: f64,
    pub max_linf_norm: f64,
    pub worst_region_idx: Option<usize>,
    pub worst_cheb_center_orig: Vec<f64>,
    pub worst_active_set: Vec<u32>,
}

/// Streaming sink receiving kept critical regions during enumeration.
pub trait RegionSink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus>;

    /// Current retained heap bytes in the sink (used for `max_memory_bytes` enforcement).
    fn current_bytes(&self) -> usize {
        0
    }

    /// Estimated heap bytes retained per emitted region (used for `max_memory_bytes` enforcement).
    fn extra_bytes_per_region(&self, _n: usize, _p: usize, _n_facets: usize) -> usize {
        0
    }

    /// True when the sink only aggregates region counts / radius bounds and does not inspect
    /// facet halfspaces (`a_norm`/`b_norm`/`a_orig`/`b_orig`) or primal laws.
    fn is_count_only(&self) -> bool {
        false
    }

    /// True when the sink implements bulk summary ingestion via [`Self::accept_count_summary`].
    fn supports_count_summary(&self) -> bool {
        false
    }

    /// Optional constant-memory bulk commit hook for count-only sinks (returns `true` if handled).
    #[allow(clippy::too_many_arguments)]
    fn accept_count_summary(
        &mut self,
        _n_regions: usize,
        _total_halfspaces: usize,
        _total_active: usize,
        _min_radius_norm: f64,
        _max_radius_norm: f64,
        _n_qr_protected: usize,
    ) -> bool {
        false
    }

    /// True when the sink only aggregates constant-memory streaming Lipschitz bounds (`max_R ||F_R||_2`)
    /// and does not retain per-region halfspaces or laws.
    fn is_lipschitz_only(&self) -> bool {
        false
    }

    /// True when the sink implements bulk summary ingestion via [`Self::accept_lipschitz_summary`].
    fn supports_lipschitz_summary(&self) -> bool {
        false
    }

    /// Optional output projection `y* = C z* + d` applied before computing streaming Lipschitz norms
    /// (`||C F_z||` instead of `||F_z||`).
    fn lipschitz_output_map(&self) -> Option<&OutputMap> {
        None
    }

    /// Optional primal row sub-slice indices (e.g. `u0` rows `[0..nu]`) applied before computing
    /// streaming Lipschitz norms (`||F_z[rows, :]||`), avoiding matrix multiplication overhead when
    /// only a subset of primal outputs is needed.
    fn lipschitz_row_indices(&self) -> Option<&[usize]> {
        None
    }

    /// Constant-memory bulk commit hook for Lipschitz-only sinks (returns `true` if handled).
    fn accept_lipschitz_summary(
        &mut self,
        _n_regions: usize,
        _max_spectral_norm: f64,
        _max_frobenius_norm: f64,
        _worst_region_idx: Option<usize>,
    ) -> bool {
        false
    }

    /// Rich constant-memory bulk commit hook for Lipschitz-only sinks including `L1`, `Linf`,
    /// and worst-case witness (`cheb_center_orig`, `active_set`).
    fn accept_lipschitz_summary_ex(&mut self, summary: &LipschitzSummary) -> bool {
        self.accept_lipschitz_summary(
            summary.n_regions,
            summary.max_spectral_norm,
            summary.max_frobenius_norm,
            summary.worst_region_idx,
        )
    }

    /// Record monotone-maximum Lipschitz bounds observed prior to a transactional split or timeout
    /// rollback so partial progress (`max_L2`) is never lost.
    fn observe_lipschitz_bound(&mut self, _max_spectral_norm: f64, _max_frobenius_norm: f64) {}

    /// Rich monotone-maximum Lipschitz observation hook including `L1`, `Linf`, and worst witness.
    fn observe_lipschitz_bound_ex(&mut self, summary: &LipschitzSummary) {
        self.observe_lipschitz_bound(summary.max_spectral_norm, summary.max_frobenius_norm);
    }

    /// Current live maximum spectral norm `max_L2` observed so far, if tracked by this sink.
    fn live_max_l2(&self) -> Option<f64> {
        None
    }
}

/// Optional explicit auxiliary laws: active duals, exact piecewise-quadratic value function,
/// and projected linear outputs `y*(theta) = C z*(theta) + d`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExplicitAuxData {
    pub has_duals: bool,
    /// CSR offsets (`n_regions + 1`) into `dual_indices`, `dual_f`, `dual_g`.
    pub dual_offsets: Vec<u64>,
    pub dual_indices: Vec<u32>,
    /// Row-major `[total_active_duals * p]`.
    pub dual_f: Vec<f64>,
    /// Length `total_active_duals`.
    pub dual_g: Vec<f64>,

    pub has_value_fn: bool,
    /// Piecewise-quadratic `V*(theta) = 0.5 theta^T Q_R theta + c_R^T theta + d_R`.
    /// Stored as `[n_regions * p * p]` row-major symmetric blocks.
    pub val_q: Vec<f64>,
    /// Stored as `[n_regions * p]`.
    pub val_c: Vec<f64>,
    /// Stored as `[n_regions]`.
    pub val_d: Vec<f64>,

    pub has_output_map: bool,
    pub ny: usize,
    /// Stored as `[n_regions * ny * p]` row-major.
    pub out_f: Vec<f64>,
    /// Stored as `[n_regions * ny]`.
    pub out_g: Vec<f64>,
}

impl ExplicitAuxData {
    /// Evaluate `V*(theta) = 0.5 theta^T Q_R theta + c_R^T theta + d_R` for `region_idx`
    /// using 106-bit EFT accumulation to prevent catastrophic cancellation on off-center domains.
    pub fn eval_value(&self, region_idx: usize, theta: &[f64]) -> Option<f64> {
        if !self.has_value_fn || region_idx >= self.val_d.len() {
            return None;
        }
        let p = theta.len();
        let pp = p.checked_mul(p)?;
        let q_start = region_idx.checked_mul(pp)?;
        let c_start = region_idx.checked_mul(p)?;
        if q_start + pp > self.val_q.len() || c_start + p > self.val_c.len() {
            return None;
        }
        let q_mat = &self.val_q[q_start..q_start + pp];
        let c_vec = &self.val_c[c_start..c_start + p];
        let mut sum_hi = self.val_d[region_idx];
        let mut sum_lo = 0.0f64;
        for i in 0..p {
            let (qt_hi, qt_lo) = eft_dot(&q_mat[i * p..(i + 1) * p], theta);
            let (p_hi, p_lo) = two_prod(0.5 * theta[i], qt_hi);
            let (s_next, e1) = two_sum(sum_hi, p_hi);
            sum_hi = s_next;
            sum_lo += e1 + p_lo + (0.5 * theta[i]) * qt_lo;
        }
        let (lin_hi, lin_lo) = eft_dot(c_vec, theta);
        let (s_next, e2) = two_sum(sum_hi, lin_hi);
        sum_hi = s_next;
        sum_lo += e2 + lin_lo;
        Some(if !sum_hi.is_finite() {
            sum_hi
        } else {
            sum_hi + sum_lo
        })
    }

    /// Evaluate projected output `y*(theta) = out_F_R theta + out_g_R` into `out` (length `ny`).
    pub fn eval_output(&self, region_idx: usize, theta: &[f64], out: &mut [f64]) -> bool {
        if !self.has_output_map || self.ny == 0 || out.len() != self.ny {
            return false;
        }
        let n_regions = self.out_g.len() / self.ny;
        if region_idx >= n_regions {
            return false;
        }
        let p = theta.len();
        let Some(f_stride) = self.ny.checked_mul(p) else {
            return false;
        };
        let Some(f_start) = region_idx.checked_mul(f_stride) else {
            return false;
        };
        let Some(f_end) = f_start.checked_add(f_stride) else {
            return false;
        };
        let Some(g_start) = region_idx.checked_mul(self.ny) else {
            return false;
        };
        let Some(g_end) = g_start.checked_add(self.ny) else {
            return false;
        };
        if f_end > self.out_f.len() || g_end > self.out_g.len() {
            return false;
        }
        for i in 0..self.ny {
            let row = &self.out_f[f_start + i * p..f_start + (i + 1) * p];
            out[i] = eft_affine_eval(self.out_g[g_start + i], row, theta);
        }
        true
    }
}

/// Clean 1.0 diagnostic counters collected during a solve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SolveDiagnostics {
    pub n_regions: usize,
    pub n_candidates_checked: usize,
    pub n_lp_calls: usize,
    pub n_thin_traversed: usize,
    pub n_zero_vol_skipped: usize,
    pub n_licq: usize,
    /// Number of `r_cut`-straddling regions safely kept (keep-biased, KKT `<= 1e-9`) when
    /// `SolveSettings::strict_radius_cut == false`.
    pub n_ambiguous_radius_kept: usize,
    /// Number of `r_cut`-straddling sub-cutoff/zero-nominal regions safely demoted to `Thin`/`ZeroOrSubEps`
    /// when `SolveSettings::strict_radius_cut == false`.
    pub n_ambiguous_radius_thin: usize,
    pub n_qr_protected: usize,
    pub n_eft_ir_calls: usize,
    pub n_ray_rescues: usize,
    pub n_ray_probes: usize,
    /// Hard invariant: MUST always be 0 (probing `< r_cut` is forbidden).
    pub inward_probes: usize,
    /// Hard invariant: MUST always be 0 (`ST_ZERO_OR_SUB_EPS` is never expanded).
    pub zero_vol_expanded: usize,
    pub facet_anchor_lp_fallbacks: usize,
    pub max_kkt_residual: f64,
    pub solve_time_secs: f64,
    pub cpu_tier_used: String,
}

/// SoA explicit mpQP / mpLP solution in original parameter and decision coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct ExplicitSolution {
    pub status: SolveStatus,
    pub problem_class: ProblemClass,
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub min_norm_radius: f64,
    /// Affine parameter normalization `theta = theta_center + theta_scale .* theta_norm`.
    /// `theta_scale[j] == 0.0` indicates a fixed parameter coordinate.
    pub theta_center: Vec<f64>,
    pub theta_scale: Vec<f64>,

    pub n_regions: usize,
    /// CSR offsets (`n_regions + 1`) into `a_reg` (row stride `p`) and `b_reg`.
    pub region_halfspace_offsets: Vec<u64>,
    /// Original-coordinate halfspace normals `[n_halfspaces * p]` row-major.
    pub a_reg: Vec<f64>,
    /// Original-coordinate halfspace RHS `[n_halfspaces]`.
    pub b_reg: Vec<f64>,
    /// Original-coordinate Chebyshev centers `[n_regions * p]`.
    pub cheb_centers: Vec<f64>,
    /// Normalized-coordinate Chebyshev radii `[n_regions]`.
    pub cheb_radii_norm: Vec<f64>,
    /// Clean `RegionFlags` bitmask per region `[n_regions]`.
    pub region_flags: Vec<u32>,

    /// Active-set CSR offsets (`n_regions + 1`) and 0-based constraint indices.
    pub active_offsets: Vec<u64>,
    pub active_indices: Vec<u32>,

    /// Primal affine laws `z*(theta) = F_z theta + g_z` in original coords.
    /// Empty when `OutputOptions::compute_primal_laws == false`.
    pub f_z: Vec<f64>,
    pub g_z: Vec<f64>,

    pub aux: Option<ExplicitAuxData>,
    pub diagnostics: SolveDiagnostics,
}

impl ExplicitSolution {
    #[inline]
    pub fn n_halfspaces(&self) -> usize {
        self.b_reg.len()
    }

    #[inline]
    pub fn has_primal_laws(&self) -> bool {
        self.n_regions > 0
            && self.f_z.len() == self.n_regions * self.n * self.p
            && self.g_z.len() == self.n_regions * self.n
    }

    /// Borrow `(a_slice, b_slice)` for region `r`.
    #[inline]
    pub fn region_halfspaces(&self, r: usize) -> (&[f64], &[f64]) {
        let s = self.region_halfspace_offsets[r] as usize;
        let e = self.region_halfspace_offsets[r + 1] as usize;
        (&self.a_reg[s * self.p..e * self.p], &self.b_reg[s..e])
    }

    #[inline]
    pub fn region_active_set(&self, r: usize) -> &[u32] {
        let s = self.active_offsets[r] as usize;
        let e = self.active_offsets[r + 1] as usize;
        &self.active_indices[s..e]
    }

    #[inline]
    pub fn region_cheb_center(&self, r: usize) -> &[f64] {
        &self.cheb_centers[r * self.p..(r + 1) * self.p]
    }

    /// Borrow `(F_z, g_z)` for region `r` if primal laws are stored.
    #[inline]
    pub fn region_law(&self, r: usize) -> Option<(&[f64], &[f64])> {
        if !self.has_primal_laws() || r >= self.n_regions {
            return None;
        }
        let np = self.n * self.p;
        Some((
            &self.f_z[r * np..(r + 1) * np],
            &self.g_z[r * self.n..(r + 1) * self.n],
        ))
    }

    /// Evaluate primal affine law `z = F_z theta + g_z` for region `r` into `out`
    /// using 106-bit EFT accumulation to prevent catastrophic cancellation on off-center domains.
    pub fn eval_primal(&self, r: usize, theta: &[f64], out: &mut [f64]) -> bool {
        if theta.len() != self.p || out.len() != self.n {
            return false;
        }
        let Some((fz, gz)) = self.region_law(r) else {
            return false;
        };
        for i in 0..self.n {
            let row = &fz[i * self.p..(i + 1) * self.p];
            out[i] = eft_affine_eval(gz[i], row, theta);
        }
        true
    }
}

/// Zero-copy borrowed view of an unnormalized mpQP / mpLP problem (`MpqpRaw` without `meta_json`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MpqpRawView<'a> {
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub k_th: usize,
    pub n_eq: usize,
    pub flags: u32,
    /// `(n, n)` row-major Hessian `H`.
    pub h: &'a [f64],
    /// `(n,)` linear cost `f`.
    pub f: &'a [f64],
    /// `(n, p)` row-major cross-cost `F_theta`.
    pub f_th: &'a [f64],
    /// `(m, n)` row-major constraint matrix `A`.
    pub a: &'a [f64],
    /// `(m,)` constraint RHS `b`.
    pub b: &'a [f64],
    /// `(m, p)` row-major parametric RHS `B`.
    pub b_th: &'a [f64],
    /// `(p,)` parameter lower bounds.
    pub thmin: &'a [f64],
    /// `(p,)` parameter upper bounds.
    pub thmax: &'a [f64],
    /// `(p, k_th)` row-major: column `c` is normal `a_{theta,c}` (`A_theta^T`).
    pub ath: &'a [f64],
    /// `(k_th,)` parameter polytope RHS.
    pub bth: &'a [f64],
    /// `(n_eq,)` 0-based strictly ascending equality constraint row indices.
    pub eq: &'a [u32],
}

impl<'a> MpqpRawView<'a> {
    /// Exact symmetric Hessian entry `0.5 * (H[i, j] + H[j, i])` (overflow-safe).
    #[inline]
    pub fn h_sym(&self, i: usize, j: usize) -> f64 {
        let a = self.h[i * self.n + j];
        let b = self.h[j * self.n + i];
        if a == b {
            a
        } else {
            0.5 * a + 0.5 * b
        }
    }

    /// Evaluate original quadratic objective `0.5 z^T H z + (f + F_theta * theta)^T z`.
    pub fn eval_objective(&self, z: &[f64], theta: &[f64]) -> f64 {
        assert_eq!(z.len(), self.n, "z length mismatch");
        assert_eq!(theta.len(), self.p, "theta length mismatch");
        let n = self.n;
        let p = self.p;
        let mut sum_hi = 0.0f64;
        let mut sum_lo = 0.0f64;
        for i in 0..n {
            let mut hz_hi = 0.0f64;
            let mut hz_lo = 0.0f64;
            for j in 0..n {
                let (pr, er) = two_prod(self.h_sym(i, j), z[j]);
                let (sn, q) = two_sum(hz_hi, pr);
                hz_hi = sn;
                hz_lo += q + er;
            }
            if hz_hi.is_finite() && hz_lo.is_finite() {
                let (nh, nl) = two_sum(hz_hi, hz_lo);
                hz_hi = nh;
                hz_lo = nl;
            } else if !hz_hi.is_finite() {
                hz_lo = 0.0;
            } else {
                hz_hi = hz_lo;
                hz_lo = 0.0;
            }
            let (q_hi, q_lo) = two_prod(0.5 * z[i], hz_hi);
            let (s1, e1) = two_sum(sum_hi, q_hi);
            sum_hi = s1;
            sum_lo += e1 + q_lo + (0.5 * z[i]) * hz_lo;

            let c_i = eft_affine_eval(self.f[i], &self.f_th[i * p..(i + 1) * p], theta);
            let (l_hi, l_lo) = two_prod(c_i, z[i]);
            let (s2, e2) = two_sum(sum_hi, l_hi);
            sum_hi = s2;
            sum_lo += e2 + l_lo;
        }
        if !sum_hi.is_finite() {
            sum_hi
        } else {
            sum_hi + sum_lo
        }
    }

    /// Maximum primal constraint violation at `(z, theta)` with zero heap allocations.
    pub fn max_primal_violation(&self, z: &[f64], theta: &[f64]) -> f64 {
        assert_eq!(z.len(), self.n, "z length mismatch");
        assert_eq!(theta.len(), self.p, "theta length mismatch");
        let mut eq_ptr = 0usize;
        let mut max_v = 0.0f64;
        for i in 0..self.m {
            while eq_ptr < self.eq.len() && (self.eq[eq_ptr] as usize) < i {
                eq_ptr += 1;
            }
            let is_eq = eq_ptr < self.eq.len() && (self.eq[eq_ptr] as usize) == i;
            let mut az = 0.0f64;
            for j in 0..self.n {
                az = fmadd(self.a[i * self.n + j], z[j], az);
            }
            let mut rhs = self.b[i];
            for j in 0..self.p {
                rhs = fmadd(self.b_th[i * self.p + j], theta[j], rhs);
            }
            let viol = if is_eq {
                (az - rhs).abs()
            } else {
                (az - rhs).max(0.0)
            };
            if viol > max_v {
                max_v = viol;
            }
        }
        max_v
    }

    /// Build exact unreduced KKT matrix `K_B = [H, A_B^T; A_B, 0]` (`(n + k) x (n + k)`).
    pub fn build_kkt_matrix(&self, rows: &[usize]) -> Vec<f64> {
        let n = self.n;
        let k = rows.len();
        let d = n + k;
        let mut mat = vec![0.0f64; d * d];
        for i in 0..n {
            for j in 0..n {
                mat[i * d + j] = self.h_sym(i, j);
            }
        }
        for (ri, &row_idx) in rows.iter().enumerate() {
            for j in 0..n {
                let v = self.a[row_idx * n + j];
                mat[j * d + (n + ri)] = v;
                mat[(n + ri) * d + j] = v;
            }
        }
        mat
    }

    /// Validate matrix dimensions, finiteness, and `eq` invariants without copying data.
    pub fn validate_structure(&self) -> Result<(), String> {
        if self.n == 0 || self.p == 0 {
            return Err(format!("invalid dimensions n={}, p={}", self.n, self.p));
        }
        if self.n_eq != self.eq.len() || self.n_eq > self.m {
            return Err(format!(
                "invalid n_eq={} (eq.len()={}, m={})",
                self.n_eq,
                self.eq.len(),
                self.m
            ));
        }
        let check_len = |name: &str, got: usize, a: usize, b: usize| -> Result<(), String> {
            let exp = a
                .checked_mul(b)
                .ok_or_else(|| format!("{name} size overflow ({a} * {b})"))?;
            if got != exp {
                return Err(format!("{name} length {got} != expected {exp}"));
            }
            Ok(())
        };
        check_len("h", self.h.len(), self.n, self.n)?;
        check_len("f", self.f.len(), self.n, 1)?;
        check_len("f_th", self.f_th.len(), self.n, self.p)?;
        check_len("a", self.a.len(), self.m, self.n)?;
        check_len("b", self.b.len(), self.m, 1)?;
        check_len("b_th", self.b_th.len(), self.m, self.p)?;
        check_len("thmin", self.thmin.len(), self.p, 1)?;
        check_len("thmax", self.thmax.len(), self.p, 1)?;
        check_len("ath", self.ath.len(), self.p, self.k_th)?;
        check_len("bth", self.bth.len(), self.k_th, 1)?;

        let all_finite = self.h.iter().all(|v| v.is_finite())
            && self.f.iter().all(|v| v.is_finite())
            && self.f_th.iter().all(|v| v.is_finite())
            && self.a.iter().all(|v| v.is_finite())
            && self.b.iter().all(|v| v.is_finite())
            && self.b_th.iter().all(|v| v.is_finite())
            && self.thmin.iter().all(|v| v.is_finite())
            && self.thmax.iter().all(|v| v.is_finite())
            && self.ath.iter().all(|v| v.is_finite())
            && self.bth.iter().all(|v| v.is_finite());
        if !all_finite {
            return Err("MpqpRaw contains non-finite f64 values".to_string());
        }

        for i in 0..self.eq.len() {
            let idx = self.eq[i] as usize;
            if idx >= self.m {
                return Err(format!("eq[{i}]={idx} >= m ({})", self.m));
            }
            if i > 0 && self.eq[i] <= self.eq[i - 1] {
                return Err(format!(
                    "eq indices must be strictly ascending: eq[{i}]={} <= eq[{}]={}",
                    self.eq[i],
                    i - 1,
                    self.eq[i - 1]
                ));
            }
        }
        Ok(())
    }

    /// Materialize an owned [`MpqpRaw`] copy (with empty `meta_json`).
    pub fn to_owned_raw(&self) -> MpqpRaw {
        MpqpRaw {
            n: self.n,
            m: self.m,
            p: self.p,
            k_th: self.k_th,
            n_eq: self.n_eq,
            flags: self.flags,
            h: self.h.to_vec(),
            f: self.f.to_vec(),
            f_th: self.f_th.to_vec(),
            a: self.a.to_vec(),
            b: self.b.to_vec(),
            b_th: self.b_th.to_vec(),
            thmin: self.thmin.to_vec(),
            thmax: self.thmax.to_vec(),
            ath: self.ath.to_vec(),
            bth: self.bth.to_vec(),
            eq: self.eq.to_vec(),
            meta_json: String::new(),
        }
    }
}

impl<'a> From<&'a MpqpRaw> for MpqpRawView<'a> {
    #[inline]
    fn from(raw: &'a MpqpRaw) -> Self {
        raw.as_view()
    }
}

/// Raw bit-exact mpQP / mpLP problem matching `.mpqpbin` v1.
#[derive(Clone, Debug, PartialEq)]
pub struct MpqpRaw {
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub k_th: usize,
    pub n_eq: usize,
    pub flags: u32,
    /// `(n, n)` row-major Hessian `H`.
    pub h: Vec<f64>,
    /// `(n,)` linear cost `f`.
    pub f: Vec<f64>,
    /// `(n, p)` row-major cross-cost `F_theta`.
    pub f_th: Vec<f64>,
    /// `(m, n)` row-major constraint matrix `A`.
    pub a: Vec<f64>,
    /// `(m,)` constraint RHS `b`.
    pub b: Vec<f64>,
    /// `(m, p)` row-major parametric RHS `B`.
    pub b_th: Vec<f64>,
    /// `(p,)` parameter lower bounds.
    pub thmin: Vec<f64>,
    /// `(p,)` parameter upper bounds.
    pub thmax: Vec<f64>,
    /// `(p, k_th)` row-major: column `c` is normal `a_{theta,c}` (`A_theta^T`).
    pub ath: Vec<f64>,
    /// `(k_th,)` parameter polytope RHS.
    pub bth: Vec<f64>,
    /// `(n_eq,)` 0-based strictly ascending equality constraint row indices.
    pub eq: Vec<u32>,
    pub meta_json: String,
}

impl MpqpRaw {
    /// Borrow a zero-copy [`MpqpRawView`] over this owned problem.
    #[inline]
    pub fn as_view(&self) -> MpqpRawView<'_> {
        MpqpRawView {
            n: self.n,
            m: self.m,
            p: self.p,
            k_th: self.k_th,
            n_eq: self.n_eq,
            flags: self.flags,
            h: &self.h,
            f: &self.f,
            f_th: &self.f_th,
            a: &self.a,
            b: &self.b,
            b_th: &self.b_th,
            thmin: &self.thmin,
            thmax: &self.thmax,
            ath: &self.ath,
            bth: &self.bth,
            eq: &self.eq,
        }
    }

    /// Exact symmetric Hessian entry `0.5 * (H[i, j] + H[j, i])` (overflow-safe).
    #[inline]
    pub fn h_sym(&self, i: usize, j: usize) -> f64 {
        self.as_view().h_sym(i, j)
    }

    /// Evaluate original quadratic objective `0.5 z^T H z + (f + F_theta * theta)^T z`.
    #[inline]
    pub fn eval_objective(&self, z: &[f64], theta: &[f64]) -> f64 {
        self.as_view().eval_objective(z, theta)
    }

    /// Maximum primal constraint violation at `(z, theta)` with zero heap allocations.
    #[inline]
    pub fn max_primal_violation(&self, z: &[f64], theta: &[f64]) -> f64 {
        self.as_view().max_primal_violation(z, theta)
    }

    /// Build exact unreduced KKT matrix `K_B = [H, A_B^T; A_B, 0]` (`(n + k) x (n + k)`).
    #[inline]
    pub fn build_kkt_matrix(&self, rows: &[usize]) -> Vec<f64> {
        self.as_view().build_kkt_matrix(rows)
    }

    /// Validate matrix dimensions, finiteness, and `eq` invariants without copying data.
    #[inline]
    pub fn validate_structure(&self) -> Result<(), String> {
        self.as_view().validate_structure()
    }
}

/// Evaluation fallback policy for `ExplicitEvaluator`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FallbackPolicy {
    ExplicitOnly,
    NearestRegion,
    AllowOnlineFallback,
}

/// Result status for `ExplicitEvaluator::evaluate`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EvalStatus {
    HitExplicit,
    HitNearestRegion,
    HitOnlineFallback,
    OutOfDomain,
    Infeasible,
    NumericalError,
}

pub use crate::active_set::{ActiveSetBitIter, ActiveSetKey};
