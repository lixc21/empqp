//! Freestanding zero-heap static explicit C99 code generator (`empqp-codegen-c`).
//!
//! # Architectural Boundary
//! Compiles certified explicit mpQP / mpLP polyhedral lookup tables ([`ExplicitSolution`]) into
//! self-contained, zero-heap, zero-`libm`, zero-recursion ISO C99 `.h` and `.c` source files
//! backed directly by the shared preprocessing and index primitives in
//! [`empqp_online::index`] (`preprocess` + `tondel_ohdd`).
//!
//! Supports two deterministic point-location backends via [`CodegenIndexMode`]:
//! - [`CodegenIndexMode::Bvh`] (default): static DFS-preorder Binned-SAH flat-array BVH.
//! - [`CodegenIndexMode::TondelOhdd`]: zero-backtracking Tøndel Oblique Hyperplane Decision
//!   Diagram (`12 B` `DictNode12` global plane dictionary, bounded `for` loop, exact static WCET).
//!
//! # Primary Types & Entry Points
//! - [`CodegenOptions`], [`CodegenIndexMode`], [`OhddCodegenConfig`], & [`ScalarType`]: Configures
//!   C symbol namespace (`prefix`), `double` (`F64`) or `float` (`F32`) arithmetic, search index
//!   backend, optional output row projection (`output_indices`, e.g., first-step MPC `u_0*`), ISO
//!   C99 static assertions, normalized boundary tolerance, and leaf capacity.
//! - [`GeneratedCode`] & [`WcetReport`]: Generated `.h`/`.c` sources paired with exact static Flash
//!   (`.rodata`) breakdown, deterministic stack RAM estimate, tree depth, and provably sound WCET FLOPs.
//! - [`generate_c99`] & [`write_c99_files`]: In-memory and filesystem C99 code generation entry points.

pub mod bvh;
pub mod emit;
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
    /// Static DFS-preorder Binned-SAH flat-array BVH (default; 100% backward-compatible).
    #[default]
    Bvh,
    /// Zero-backtracking Tøndel Oblique Hyperplane Decision Diagram (`TondelOhdd`) with
    /// `12 B` `DictNode12` global plane dictionary and strict hard real-time bounded traversal.
    TondelOhdd,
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
    /// Enable sound 128-bit Zobrist subset DAG node/leaf merging (default: `false`, enabling
    /// Stage-4 LP path-cut clipping which yields smaller Flash, tighter WCET, and lower latency;
    /// opt-in `true` for exact subset DAG deduplication).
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
    /// Floating-point precision of the emitted C99 controller (default: [`ScalarType::F64`]).
    pub scalar: ScalarType,
    /// Point-location index structure to emit (default: [`CodegenIndexMode::Bvh`]).
    pub index_mode: CodegenIndexMode,
    /// Tuning parameters for [`CodegenIndexMode::TondelOhdd`].
    pub ohdd: OhddCodegenConfig,
    /// Optional subset/permutation of primal output indices to emit (e.g., `Some(vec![0, 1])`
    /// for first-step MPC control `u_0*` only). `None` emits all `n` primal decision rows `z*`.
    pub output_indices: Option<Vec<usize>>,
    /// Emit ISO C99 compile-time typedef static assertions for type widths and stack/depth bounds.
    pub emit_static_asserts: bool,
    /// Optional override for the normalized `[-1, 1]^p` halfspace membership tolerance.
    /// `None` selects `1e-7` for `F64` and `1e-5` for `F32`.
    pub tol_override: Option<f64>,
    /// Maximum critical regions stored in a single BVH leaf node (default: `8`).
    pub max_bvh_leaf_size: usize,
}

impl Default for CodegenOptions {
    fn default() -> Self {
        Self {
            prefix: DEFAULT_PREFIX.to_string(),
            scalar: ScalarType::F64,
            index_mode: CodegenIndexMode::Bvh,
            ohdd: OhddCodegenConfig::default(),
            output_indices: None,
            emit_static_asserts: true,
            tol_override: None,
            max_bvh_leaf_size: DEFAULT_MAX_BVH_LEAF_SIZE,
        }
    }
}

impl CodegenOptions {
    /// Set C symbol namespace prefix.
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Set emitted C99 scalar precision (`F64` or `F32`).
    pub fn with_scalar(mut self, scalar: ScalarType) -> Self {
        self.scalar = scalar;
        self
    }

    /// Set emitted point-location index backend (`Bvh` or `TondelOhdd`).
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

    /// Effective normalized halfspace membership tolerance for this configuration.
    #[inline]
    pub fn effective_tol(&self) -> f64 {
        self.tol_override.unwrap_or(match self.scalar {
            ScalarType::F64 => DEFAULT_TOL_F64,
            ScalarType::F32 => DEFAULT_TOL_F32,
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
