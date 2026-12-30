//! Freestanding zero-heap static explicit C99 code generator (`empqp-codegen-c`).
//!
//! # Architectural Boundary
//! Compiles certified explicit mpQP / mpLP polyhedral lookup tables ([`ExplicitSolution`]) into
//! self-contained, zero-heap, zero-`libm`, zero-recursion ISO C99 `.h` and `.c` source files
//! backed directly by the shared preprocessing and index primitives in
//! [`empqp_online::index`] (`preprocess` + `tondel_ohdd`).
//!
//! Supports three deterministic point-location backends via [`CodegenIndexMode`]:
//! - [`CodegenIndexMode::FastBst`] (default): ultra-fast law-deduplicated zero-backtracking
//!   BST/DAG with zero leaf halfspace checks, pre-denormalized physical-coordinate tables,
//!   direct inline branch-compiled C99 for small/medium trees, and automatic out-of-domain
//!   extrapolation.
//! - [`CodegenIndexMode::TondelOhdd`]: zero-backtracking Tøndel Oblique Hyperplane Decision
//!   Diagram (`6 B`/`12 B` global plane dictionary, bounded `for` loop, full halfspace checks).
//! - [`CodegenIndexMode::Bvh`]: static DFS-preorder Binned-SAH flat-array BVH with full
//!   certified halfspace checks.
//!
//! # Primary Types & Entry Points
//! - [`CodegenOptions`], [`CodegenIndexMode`], [`CodegenBoundaryPolicy`], [`OhddCodegenConfig`],
//!   & [`ScalarType`]: Configures C symbol namespace (`prefix`), compute & storage precision,
//!   search index backend, boundary policy (`Auto`/`Strict`/`Extrapolate`/`ClampDomain`),
//!   optional output row projection (`output_indices`), output clipping & verified saturation
//!   pruning, single-header emission, and static assertions.
//! - [`GeneratedCode`] & [`WcetReport`]: Generated `.h`/`.c` sources paired with exact static Flash
//!   (`.rodata`) breakdown, deterministic stack RAM estimate, tree depth, and provably sound WCET FLOPs.
//! - [`generate_c99`] & [`write_c99_files`]: In-memory and filesystem C99 code generation entry points.

pub mod bvh;
pub mod emit;
mod emit_fast_bst;
pub mod fast_bst;
pub mod ohdd;
pub mod wcet;

#[cfg(test)]
mod tests;

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use empqp_core::types::ExplicitSolution;
pub use empqp_online::index::tondel_ohdd::{OhddLayoutOrder, OhddSplitObjective};
pub use empqp_online::{EvalStatus, ExplicitEvaluator};

pub use wcet::{
    WcetReport, BVH_STACK_CAP, META_STRUCT_BYTES, OHDD_MAX_DEPTH_LIMIT,
    OHDD_MAX_DUAL_BRANCHES_LIMIT,
};

/// Default C symbol namespace prefix.
pub const DEFAULT_PREFIX: &str = "empqp_ctrl";

/// Default normalized boundary tolerance for `F64` (`double`), matching `ExplicitEvaluator::new`.
pub const DEFAULT_TOL_F64: f64 = 1.0e-7;

/// Default normalized boundary tolerance for `F32` (`float`), accounting for 24-bit mantissa rounding.
pub const DEFAULT_TOL_F32: f64 = 1.0e-5;

/// Default maximum regions per BVH leaf node, matching `ExplicitEvaluator`.
pub const DEFAULT_MAX_BVH_LEAF_SIZE: usize = 8;

/// Default L_inf tolerance for deduplicating projected affine control laws in [`CodegenIndexMode::FastBst`].
pub const DEFAULT_LAW_DEDUP_TOL: f64 = 1.0e-9;

/// Default internal node threshold for direct inline branch-compiled C99 in [`CodegenIndexMode::FastBst`].
pub const DEFAULT_INLINE_NODE_LIMIT: usize = 128;

/// Default hard cap on internal decision DAG nodes during [`CodegenIndexMode::FastBst`] construction.
pub const DEFAULT_FAST_BST_MAX_NODES: usize = 500_000;

/// Target IEEE-754 floating-point type for emitted C99 code.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// 64-bit IEEE-754 `double` with lossless `{:.17e}` literals.
    #[default]
    F64,
    /// 32-bit IEEE-754 `float` with lossless `{:.9e}f` literals (`-Wdouble-promotion` clean).
    F32,
}

impl ScalarType {
    /// C99 scalar type keyword.
    #[inline]
    pub const fn c_type(self) -> &'static str {
        match self {
            Self::F64 => "double",
            Self::F32 => "float",
        }
    }

    /// Size of one scalar element in bytes.
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 => 4,
        }
    }

    /// Bit width of one scalar element (`64` or `32`).
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::F64 => 64,
            Self::F32 => 32,
        }
    }
}

/// Point-location index structure emitted into static C99 `.rodata`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodegenIndexMode {
    /// Ultra-fast law-deduplicated zero-backtracking BST/DAG with zero leaf halfspace checks,
    /// pre-denormalized physical-coordinate tables, direct inline branch-compiled C99 for
    /// small/medium trees, and automatic out-of-domain extrapolation (default).
    #[default]
    FastBst,
    /// Static DFS-preorder Binned-SAH flat-array BVH with full certified halfspace checks.
    Bvh,
    /// Zero-backtracking Tøndel Oblique Hyperplane Decision Diagram (`TondelOhdd`) with
    /// `6 B`/`12 B` global plane dictionary and strict hard real-time bounded traversal.
    TondelOhdd,
}

/// Out-of-domain and boundary evaluation policy for emitted C99 controllers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodegenBoundaryPolicy {
    /// Mode-appropriate default: [`Self::Extrapolate`] for [`CodegenIndexMode::FastBst`],
    /// [`Self::Strict`] for [`CodegenIndexMode::TondelOhdd`] and [`CodegenIndexMode::Bvh`].
    #[default]
    Auto,
    /// Check domain box and leaf halfspaces; fail closed with zeroed output and
    /// `EMPQP_CG_OUT_OF_DOMAIN` / `EMPQP_CG_NOT_FOUND`.
    ///
    /// Supported only with [`CodegenIndexMode::TondelOhdd`] and [`CodegenIndexMode::Bvh`]
    /// (rejected during validation for [`CodegenIndexMode::FastBst`], which omits per-leaf
    /// halfspace checks for maximum throughput).
    Strict,
    /// Remove outer domain box check; on [`CodegenIndexMode::FastBst`] zero leaf verification;
    /// on [`CodegenIndexMode::TondelOhdd`] / [`CodegenIndexMode::Bvh`] fall back to the
    /// minimum-violation region in leaf / nearest region so out-of-domain queries smoothly
    /// extrapolate rather than returning zero.
    Extrapolate,
    /// Clamp each `theta[j]` into `[dom_lo[j], dom_hi[j]]` before lookup.
    ClampDomain,
}

impl CodegenBoundaryPolicy {
    /// Resolve [`Self::Auto`] into a concrete boundary policy for `mode`.
    #[inline]
    pub const fn resolve(self, mode: CodegenIndexMode) -> Self {
        match self {
            Self::Auto => match mode {
                CodegenIndexMode::FastBst => Self::Extrapolate,
                CodegenIndexMode::TondelOhdd | CodegenIndexMode::Bvh => Self::Strict,
            },
            other => other,
        }
    }
}

/// Tuning parameters for [`CodegenIndexMode::TondelOhdd`] static C99 emission.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OhddCodegenConfig {
    /// Hyperplane split scoring objective (default: [`OhddSplitObjective::SahBal`]).
    pub objective: OhddSplitObjective,
    /// Internal node memory layout order (default: [`OhddLayoutOrder::Veb`]).
    pub layout: OhddLayoutOrder,
    /// Maximum critical regions per OHDD leaf (default: `4`).
    pub max_leaf: usize,
    /// Maximum tree/DAG depth (`0` => auto-selected, capped at [`OHDD_MAX_DEPTH_LIMIT`]).
    pub max_depth: usize,
    /// Hard cap on OHDD internal nodes during build (default: `500_000`).
    pub max_nodes: usize,
    /// Enable top-down 128-bit Zobrist subset DAG memoization during `TondelOhdd` build
    /// (default: `false`).
    ///
    /// Note: `empqp-codegen-c` ALWAYS runs exact bottom-up leaf/subtree DAG compaction regardless
    /// of this flag. Leaving `enable_dag = false` preserves Stage-4 LP path-cut clipping and
    /// path-implied halfspace stripping, which typically yields smaller Flash, fewer nodes, and
    /// lower WCET than `enable_dag = true` on oblique MPC polytopes (setting `true` disables
    /// Stage-4 path-cut clipping in `empqp-online` so subtrees depend solely on region subsets).
    pub enable_dag: bool,
    /// Maximum alternate dual-branch leaves explored on primary-leaf miss
    /// (`0` => strict zero-backtrack single root-to-leaf walk with zero stack array; default `0`).
    pub max_dual_branches: usize,
    /// Dual-branch boundary guard `eps_frag` used when `max_dual_branches > 0`
    /// (`0.0` => auto-calibrated from scalar precision, dimension `p`, and `tol`).
    pub eps_frag: f64,
}

impl Default for OhddCodegenConfig {
    fn default() -> Self {
        Self {
            objective: OhddSplitObjective::SahBal,
            layout: OhddLayoutOrder::Veb,
            max_leaf: 4,
            max_depth: 0,
            max_nodes: 500_000,
            enable_dag: false,
            max_dual_branches: 0,
            eps_frag: 0.0,
        }
    }
}

impl OhddCodegenConfig {
    /// Set split scoring objective.
    pub fn with_objective(mut self, objective: OhddSplitObjective) -> Self {
        self.objective = objective;
        self
    }

    /// Set internal node memory layout order.
    pub fn with_layout(mut self, layout: OhddLayoutOrder) -> Self {
        self.layout = layout;
        self
    }

    /// Set maximum critical regions per OHDD leaf (`>= 1`).
    pub fn with_max_leaf(mut self, max_leaf: usize) -> Self {
        self.max_leaf = max_leaf;
        self
    }

    /// Set maximum OHDD depth (`0` for auto, or `1..=OHDD_MAX_DEPTH_LIMIT`).
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set hard internal node cap during build (`>= 1`).
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Enable or disable 128-bit Zobrist subset DAG merging.
    pub fn with_enable_dag(mut self, enable_dag: bool) -> Self {
        self.enable_dag = enable_dag;
        self
    }

    /// Set maximum alternate dual-branch leaves (`0` for strict zero-backtrack).
    pub fn with_max_dual_branches(mut self, max_dual_branches: usize) -> Self {
        self.max_dual_branches = max_dual_branches;
        self
    }

    /// Override boundary guard `eps_frag` (`0.0` for auto-calibrated).
    pub fn with_eps_frag(mut self, eps_frag: f64) -> Self {
        self.eps_frag = eps_frag;
        self
    }
}

/// Configuration options for static C99 code generation.
#[derive(Clone, Debug, PartialEq)]
pub struct CodegenOptions {
    /// C symbol namespace matching `[A-Za-z][A-Za-z0-9_]*` with no trailing `_`, no `__`,
    /// no ISO C99 keywords, and not `"empqp_cg"` (case-insensitive); default `"empqp_ctrl"`.
    ///
    /// When linking multiple generated controllers into one C99 translation unit, their
    /// `prefix.to_ascii_uppercase()` values must be distinct to prevent header-guard and
    /// macro collisions.
    pub prefix: String,
    /// Floating-point compute precision of the emitted C99 controller (default: [`ScalarType::F64`]).
    pub scalar: ScalarType,
    /// Point-location index structure to emit (default: [`CodegenIndexMode::FastBst`]).
    pub index_mode: CodegenIndexMode,
    /// Tuning parameters for [`CodegenIndexMode::TondelOhdd`].
    pub ohdd: OhddCodegenConfig,
    /// Optional subset/permutation of primal output indices to emit (e.g., `Some(vec![0, 1])`
    /// for first-step MPC control `u_0*` only). `None` emits all `n` primal decision rows `z*`.
    pub output_indices: Option<Vec<usize>>,
    /// Emit ISO C99 compile-time typedef static assertions for type widths and stack/depth bounds.
    pub emit_static_asserts: bool,
    /// Optional override for the normalized `[-1, 1]^p` halfspace membership tolerance.
    /// `None` selects `1e-7` for `F64` and `1e-5` for `F32` (or `F32` table storage).
    pub tol_override: Option<f64>,
    /// Maximum critical regions stored in a single BVH leaf node (default: `8`).
    pub max_bvh_leaf_size: usize,
    /// Out-of-domain and boundary handling policy (default: [`CodegenBoundaryPolicy::Auto`]).
    pub boundary_policy: CodegenBoundaryPolicy,
    /// Optional Flash table storage precision (`None` => same as `scalar`; `Some(ScalarType::F32)`
    /// with `scalar = F64` stores lookup tables in `float` while computing in `double`).
    pub storage_scalar: Option<ScalarType>,
    /// Optional per-output lower clip bounds (length `n_out`; `-inf` for unbounded below).
    pub output_clip_min: Option<Vec<f64>>,
    /// Optional per-output upper clip bounds (length `n_out`; `+inf` for unbounded above).
    pub output_clip_max: Option<Vec<f64>>,
    /// Drop constant/saturated regions (`||F_out||_inf <= law_dedup_tol`) in [`CodegenIndexMode::FastBst`]
    /// when output clipping is enabled, ONLY after verifying mathematical equivalence across all
    /// original regions (default: `false`).
    pub clip_prune_saturated: bool,
    /// L_inf tolerance for deduplicating projected affine laws in [`CodegenIndexMode::FastBst`]
    /// (default: `1e-9`).
    pub law_dedup_tol: f64,
    /// Maximum internal nodes for direct inline branch-compiled C99 in [`CodegenIndexMode::FastBst`]
    /// (default: `128`; `0` forces the table-driven loop).
    pub inline_node_limit: usize,
    /// Hard cap on internal decision DAG nodes built in [`CodegenIndexMode::FastBst`]
    /// (default: `500_000`; exceeding this limit fails closed with
    /// [`CodegenError::FastBstSeparationFailed`]).
    pub fast_bst_max_nodes: usize,
    /// When `true`, `header_h` is a standalone single-header C99/C++ file containing both
    /// declarations and `#ifdef <UPPER>_IMPLEMENTATION`-guarded implementation, while `source_c`
    /// defines `<UPPER>_IMPLEMENTATION` and includes `<prefix>.h` (default: `false`).
    pub single_header: bool,
}

impl Default for CodegenOptions {
    fn default() -> Self {
        Self {
            prefix: DEFAULT_PREFIX.to_string(),
            scalar: ScalarType::F64,
            index_mode: CodegenIndexMode::FastBst,
            ohdd: OhddCodegenConfig::default(),
            output_indices: None,
            emit_static_asserts: true,
            tol_override: None,
            max_bvh_leaf_size: DEFAULT_MAX_BVH_LEAF_SIZE,
            boundary_policy: CodegenBoundaryPolicy::Auto,
            storage_scalar: None,
            output_clip_min: None,
            output_clip_max: None,
            clip_prune_saturated: false,
            law_dedup_tol: DEFAULT_LAW_DEDUP_TOL,
            inline_node_limit: DEFAULT_INLINE_NODE_LIMIT,
            fast_bst_max_nodes: DEFAULT_FAST_BST_MAX_NODES,
            single_header: false,
        }
    }
}

impl CodegenOptions {
    /// Set C symbol namespace prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Set emitted C99 compute scalar precision (`F64` or `F32`).
    pub fn with_scalar(mut self, scalar: ScalarType) -> Self {
        self.scalar = scalar;
        self
    }

    /// Set emitted point-location index backend (`FastBst`, `Bvh`, or `TondelOhdd`).
    pub fn with_index_mode(mut self, index_mode: CodegenIndexMode) -> Self {
        self.index_mode = index_mode;
        self
    }

    /// Set [`CodegenIndexMode::TondelOhdd`] tuning parameters.
    pub fn with_ohdd_config(mut self, ohdd: OhddCodegenConfig) -> Self {
        self.ohdd = ohdd;
        self
    }

    /// Project emitted affine laws to selected primal output row indices.
    pub fn with_output_indices(mut self, indices: Vec<usize>) -> Self {
        self.output_indices = Some(indices);
        self
    }

    /// Enable or disable ISO C99 compile-time static assertions.
    pub fn with_static_asserts(mut self, emit: bool) -> Self {
        self.emit_static_asserts = emit;
        self
    }

    /// Override normalized `[-1, 1]^p` halfspace boundary membership tolerance.
    pub fn with_tol_override(mut self, tol: f64) -> Self {
        self.tol_override = Some(tol);
        self
    }

    /// Set maximum critical regions per BVH leaf node (`>= 1`).
    pub fn with_max_bvh_leaf_size(mut self, leaf_size: usize) -> Self {
        self.max_bvh_leaf_size = leaf_size;
        self
    }

    /// Set out-of-domain and boundary handling policy.
    pub fn with_boundary_policy(mut self, policy: CodegenBoundaryPolicy) -> Self {
        self.boundary_policy = policy;
        self
    }

    /// Set Flash lookup-table storage scalar precision (e.g., `ScalarType::F32` with `F64` compute).
    pub fn with_storage_scalar(mut self, storage_scalar: ScalarType) -> Self {
        self.storage_scalar = Some(storage_scalar);
        self
    }

    /// Set per-output lower clip bounds (`-inf` for unbounded entries).
    pub fn with_output_clip_min(mut self, min: Vec<f64>) -> Self {
        self.output_clip_min = Some(min);
        self
    }

    /// Set per-output upper clip bounds (`+inf` for unbounded entries).
    pub fn with_output_clip_max(mut self, max: Vec<f64>) -> Self {
        self.output_clip_max = Some(max);
        self
    }

    /// Set both per-output lower and upper clip bounds.
    pub fn with_output_clip(mut self, min: Vec<f64>, max: Vec<f64>) -> Self {
        self.output_clip_min = Some(min);
        self.output_clip_max = Some(max);
        self
    }

    /// Enable or disable verified constant/saturated region pruning in [`CodegenIndexMode::FastBst`].
    pub fn with_clip_prune_saturated(mut self, prune: bool) -> Self {
        self.clip_prune_saturated = prune;
        self
    }

    /// Set projected affine law deduplication tolerance (`>= 0.0`) for [`CodegenIndexMode::FastBst`].
    pub fn with_law_dedup_tol(mut self, tol: f64) -> Self {
        self.law_dedup_tol = tol;
        self
    }

    /// Set internal-node limit for direct inline branch-compiled C99 (`0` forces table-driven loop).
    pub fn with_inline_node_limit(mut self, limit: usize) -> Self {
        self.inline_node_limit = limit;
        self
    }

    /// Set hard internal-node cap during [`CodegenIndexMode::FastBst`] construction (`>= 1`).
    pub fn with_fast_bst_max_nodes(mut self, max_nodes: usize) -> Self {
        self.fast_bst_max_nodes = max_nodes;
        self
    }

    /// Enable or disable standalone single-header C99/C++ emission (`#ifdef <UPPER>_IMPLEMENTATION`).
    pub fn with_single_header(mut self, single_header: bool) -> Self {
        self.single_header = single_header;
        self
    }

    /// Effective Flash table storage scalar type.
    #[inline]
    pub const fn effective_storage_scalar(&self) -> ScalarType {
        match self.storage_scalar {
            Some(s) => s,
            None => self.scalar,
        }
    }

    /// Resolved boundary policy (`Strict`, `Extrapolate`, or `ClampDomain`).
    #[inline]
    pub const fn effective_boundary_policy(&self) -> CodegenBoundaryPolicy {
        self.boundary_policy.resolve(self.index_mode)
    }

    /// Effective normalized halfspace membership tolerance for this configuration.
    #[inline]
    pub fn effective_tol(&self) -> f64 {
        self.tol_override
            .unwrap_or(match (self.scalar, self.effective_storage_scalar()) {
                (ScalarType::F64, ScalarType::F64) => DEFAULT_TOL_F64,
                _ => DEFAULT_TOL_F32,
            })
    }

    /// Validate all codegen options prior to preparing index tables.
    pub fn validate(&self) -> Result<(), CodegenError> {
        validate_prefix(&self.prefix)?;
        if self.max_bvh_leaf_size == 0 {
            return Err(CodegenError::InvalidOption(
                "max_bvh_leaf_size must be >= 1".into(),
            ));
        }
        if let Some(t) = self.tol_override {
            if !t.is_finite() || t < 0.0 {
                return Err(CodegenError::InvalidOption(format!(
                    "tol_override must be finite and non-negative (got {t})"
                )));
            }
        }
        if !self.law_dedup_tol.is_finite() || self.law_dedup_tol < 0.0 {
            return Err(CodegenError::InvalidOption(format!(
                "law_dedup_tol must be finite and non-negative (got {})",
                self.law_dedup_tol
            )));
        }
        if self.index_mode == CodegenIndexMode::FastBst {
            if self.effective_boundary_policy() == CodegenBoundaryPolicy::Strict {
                return Err(CodegenError::InvalidOption(
                    "FastBst omits per-leaf halfspace verification for maximum speed and cannot certify Strict feasibility; use CodegenIndexMode::TondelOhdd or Bvh for Strict, or use Extrapolate / ClampDomain with FastBst".into(),
                ));
            }
            if self.fast_bst_max_nodes == 0 {
                return Err(CodegenError::InvalidOption(
                    "fast_bst_max_nodes must be >= 1".into(),
                ));
            }
        }
        if let Some(st) = self.storage_scalar {
            if self.scalar == ScalarType::F32 && st == ScalarType::F64 {
                return Err(CodegenError::InvalidOption(
                    "storage_scalar (F64) cannot exceed compute scalar (F32)".into(),
                ));
            }
        }
        if let Some(ref mins) = self.output_clip_min {
            for (i, &v) in mins.iter().enumerate() {
                if v.is_nan() || v == f64::INFINITY {
                    return Err(CodegenError::InvalidOption(format!(
                        "output_clip_min[{i}] must be finite or -inf (got {v})"
                    )));
                }
            }
        }
        if let Some(ref maxs) = self.output_clip_max {
            for (i, &v) in maxs.iter().enumerate() {
                if v.is_nan() || v == f64::NEG_INFINITY {
                    return Err(CodegenError::InvalidOption(format!(
                        "output_clip_max[{i}] must be finite or +inf (got {v})"
                    )));
                }
            }
        }
        if self.clip_prune_saturated {
            if self.index_mode != CodegenIndexMode::FastBst {
                return Err(CodegenError::InvalidOption(
                    "clip_prune_saturated is only supported with CodegenIndexMode::FastBst".into(),
                ));
            }
            let has_finite_min = self
                .output_clip_min
                .as_ref()
                .is_some_and(|v| v.iter().any(|x| x.is_finite()));
            let has_finite_max = self
                .output_clip_max
                .as_ref()
                .is_some_and(|v| v.iter().any(|x| x.is_finite()));
            if !has_finite_min && !has_finite_max {
                return Err(CodegenError::InvalidOption(
                    "clip_prune_saturated requires at least one finite output_clip_min or output_clip_max bound".into(),
                ));
            }
        }
        if self.index_mode == CodegenIndexMode::TondelOhdd {
            if self.ohdd.max_leaf == 0 {
                return Err(CodegenError::InvalidOption(
                    "ohdd.max_leaf must be >= 1".into(),
                ));
            }
            if self.ohdd.max_nodes == 0 {
                return Err(CodegenError::InvalidOption(
                    "ohdd.max_nodes must be >= 1".into(),
                ));
            }
            if self.ohdd.max_depth > OHDD_MAX_DEPTH_LIMIT {
                return Err(CodegenError::InvalidOption(format!(
                    "ohdd.max_depth ({}) exceeds OHDD_MAX_DEPTH_LIMIT ({OHDD_MAX_DEPTH_LIMIT})",
                    self.ohdd.max_depth
                )));
            }
            if self.ohdd.max_dual_branches > OHDD_MAX_DUAL_BRANCHES_LIMIT {
                return Err(CodegenError::InvalidOption(format!(
                    "ohdd.max_dual_branches ({}) exceeds OHDD_MAX_DUAL_BRANCHES_LIMIT ({OHDD_MAX_DUAL_BRANCHES_LIMIT})",
                    self.ohdd.max_dual_branches
                )));
            }
            if !self.ohdd.eps_frag.is_finite() || self.ohdd.eps_frag < 0.0 {
                return Err(CodegenError::InvalidOption(format!(
                    "ohdd.eps_frag must be finite and non-negative (got {})",
                    self.ohdd.eps_frag
                )));
            }
        }
        Ok(())
    }
}

/// Generated C99 header/source pair and exact static embedded footprint / WCET report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedCode {
    /// Complete ISO C99 header (`<prefix>.h`).
    pub header_h: String,
    /// Complete ISO C99 implementation (`<prefix>.c`).
    pub source_c: String,
    /// Exact static Flash, Stack, BVH depth, and sound WCET FLOP report.
    pub wcet: WcetReport,
}

/// Errors returned by [`generate_c99`] and [`write_c99_files`].
#[derive(Debug)]
pub enum CodegenError {
    /// C symbol prefix is empty, too long, or violates `[A-Za-z][A-Za-z0-9_]*`.
    InvalidPrefix(String),
    /// One of the [`CodegenOptions`] fields is invalid.
    InvalidOption(String),
    /// `ExplicitSolution` has zero critical regions.
    EmptySolution,
    /// `ExplicitSolution` does not contain materialized primal affine laws (`f_z`, `g_z`).
    MissingPrimalLaws,
    /// `ExplicitSolution` has inconsistent dimensions, CSR offsets, or overflows `u32` indices.
    InvalidDimensions(String),
    /// `output_indices` is empty, contains duplicates, or contains an index `>= sol.n`.
    InvalidOutputIndices(String),
    /// Input solution contains `NaN` or `±Inf`.
    NonFiniteValue { field: &'static str, index: usize },
    /// Emitted normalized constant is non-finite or overflows target scalar range (e.g., `f32::MAX`).
    ScalarOverflow { field: &'static str, value: f64 },
    /// Resulting BVH depth exceeds the fixed C99 traversal stack bound (`BVH_STACK_CAP - 1`).
    BvhDepthExceeded { depth: usize, limit: usize },
    /// Resulting OHDD depth exceeds the static C99 traversal depth bound (`OHDD_MAX_DEPTH_LIMIT`).
    OhddDepthExceeded { depth: usize, limit: usize },
    /// `FastBst` could not completely separate all unique laws into pure single-law leaves
    /// within the depth or node limits (e.g., overlapping regions with distinct laws).
    FastBstSeparationFailed(String),
    /// Filesystem write error in [`write_c99_files`].
    IoError(io::Error),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPrefix(msg) => write!(f, "invalid C99 prefix: {msg}"),
            Self::InvalidOption(msg) => write!(f, "invalid codegen option: {msg}"),
            Self::EmptySolution => write!(
                f,
                "cannot generate C99 for empty ExplicitSolution (0 regions)"
            ),
            Self::MissingPrimalLaws => {
                write!(
                    f,
                    "ExplicitSolution is missing materialized primal laws (f_z, g_z)"
                )
            }
            Self::InvalidDimensions(msg) => write!(f, "invalid ExplicitSolution dimensions: {msg}"),
            Self::InvalidOutputIndices(msg) => write!(f, "invalid output_indices: {msg}"),
            Self::NonFiniteValue { field, index } => {
                write!(f, "non-finite f64 value in {field}[{index}]")
            }
            Self::ScalarOverflow { field, value } => {
                write!(
                    f,
                    "value {value} in {field} overflows target C99 scalar type"
                )
            }
            Self::BvhDepthExceeded { depth, limit } => {
                write!(f, "BVH depth {depth} exceeds static stack limit {limit}")
            }
            Self::OhddDepthExceeded { depth, limit } => {
                write!(f, "OHDD depth {depth} exceeds static limit {limit}")
            }
            Self::FastBstSeparationFailed(msg) => {
                write!(f, "FastBst separation failed: {msg}")
            }
            Self::IoError(err) => write!(f, "filesystem I/O error: {err}"),
        }
    }
}

impl std::error::Error for CodegenError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::IoError(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for CodegenError {
    fn from(err: io::Error) -> Self {
        Self::IoError(err)
    }
}

/// ISO C99 reserved keywords rejected by [`validate_prefix`].
const C99_KEYWORDS: &[&str] = &[
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "_Bool",
    "_Complex",
    "_Imaginary",
];

/// Validate a C99 symbol prefix for ISO C99 §7.1.3 identifier rules (length `1..=64`).
///
/// Enforces:
/// - starts strictly with an ASCII letter `[A-Za-z]` (never `_`);
/// - remaining characters are `[A-Za-z0-9_]`;
/// - no trailing `_` and no consecutive `__`;
/// - not an ISO C99 keyword and not `"empqp_cg"` (case-insensitive).
///
/// Note: when including multiple generated controller headers in a single translation unit,
/// `prefix.to_ascii_uppercase()` must be distinct across all controllers.
pub fn validate_prefix(prefix: &str) -> Result<(), CodegenError> {
    if prefix.is_empty() {
        return Err(CodegenError::InvalidPrefix(
            "prefix must not be empty".into(),
        ));
    }
    if prefix.len() > 64 {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix length {} exceeds 64 characters",
            prefix.len()
        )));
    }
    let bytes = prefix.as_bytes();
    if !bytes[0].is_ascii_alphabetic() {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' must start with an ASCII letter [A-Za-z]"
        )));
    }
    if *bytes.last().unwrap() == b'_' {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' must not end with '_'"
        )));
    }
    for &b in &bytes[1..] {
        if !(b.is_ascii_alphanumeric() || b == b'_') {
            return Err(CodegenError::InvalidPrefix(format!(
                "prefix '{prefix}' contains invalid character '{}'",
                b as char
            )));
        }
    }
    if prefix.contains("__") {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' must not contain reserved '__'"
        )));
    }
    if prefix.eq_ignore_ascii_case("empqp_cg") {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' collides with reserved 'empqp_cg' namespace"
        )));
    }
    if C99_KEYWORDS.contains(&prefix) {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' is a reserved ISO C99 keyword"
        )));
    }
    // Reject ISO C99 §7.26 future library direction reserved identifier prefixes.
    // For §7.26.3 `<errno.h>`, reject explicit errno-style `E`/`e` followed by a digit or
    // uppercase letter (which uppercases into `E[0-9A-Z]*`) as well as exact `"errno"`, while
    // preserving lowercase project prefixes such as default `"empqp_ctrl"` and `"ecu_mpc"`.
    let reserved_c99_726 = (bytes[0].eq_ignore_ascii_case(&b'e')
        && bytes.len() >= 2
        && (bytes[1].is_ascii_digit() || bytes[1].is_ascii_uppercase()))
        || prefix.eq_ignore_ascii_case("errno")
        || prefix.starts_with("str")
        || prefix.starts_with("mem")
        || prefix.starts_with("is")
        || prefix.starts_with("to")
        || (bytes.len() >= 3 && bytes[..3].eq_ignore_ascii_case(b"sig"))
        || prefix.starts_with("int")
        || prefix.starts_with("uint");
    if reserved_c99_726 {
        return Err(CodegenError::InvalidPrefix(format!(
            "prefix '{prefix}' uses an ISO C99 §7.26 reserved library prefix"
        )));
    }
    Ok(())
}

/// Generate self-contained freestanding zero-heap ISO C99 `.h` and `.c` code plus WCET report.
pub fn generate_c99(
    sol: &ExplicitSolution,
    opts: &CodegenOptions,
) -> Result<GeneratedCode, CodegenError> {
    opts.validate()?;
    let prep = bvh::PreparedController::build(sol, opts)?;
    let (header_h, source_c) = emit::emit_c99(&prep, opts)?;
    Ok(GeneratedCode {
        header_h,
        source_c,
        wcet: prep.wcet,
    })
}

/// Generate C99 code and write `<out_dir>/<prefix>.h` and `<out_dir>/<prefix>.c` to disk.
pub fn write_c99_files<P: AsRef<Path>>(
    sol: &ExplicitSolution,
    opts: &CodegenOptions,
    out_dir: P,
) -> Result<GeneratedCode, CodegenError> {
    let generated = generate_c99(sol, opts)?;
    let dir = out_dir.as_ref();
    fs::create_dir_all(dir)?;
    let h_path = dir.join(format!("{}.h", opts.prefix));
    let c_path = dir.join(format!("{}.c", opts.prefix));
    fs::write(h_path, &generated.header_h)?;
    fs::write(c_path, &generated.source_c)?;
    Ok(generated)
}
