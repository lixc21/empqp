//! Streaming [`RegionSink`] implementations for explicit table construction and low-memory summaries.
//!
//! # Architectural Boundary
//! Decouples critical-region enumeration from output materialization so callers can collect full CSR
//! lookup tables or compute streaming geometric/Lipschitz statistics in `O(1)` memory under strict
//! byte caps (`max_memory_bytes`).
//!
//! # Key Types
//! - [`FullExplicitSink`]: Accumulates CSR halfspaces, Chebyshev balls, active sets, and optional
//!   primal affine laws, converting into [`ExplicitSolution`] via `into_solution`.
//! - [`CountOnlySink`]: Constant-memory region and facet counter (`n_regions`, `total_facets`, `max_facets`).
//! - [`BoundaryOnlySink`]: Collects normalized and original region halfspaces without storing primal laws.
//! - [`LipschitzSink`]: Constant-memory streaming estimator computing the global primal sensitivity bound
//!   `max_R ||F_R||_2` via [`LipschitzSink::spectral_norm`] (`jacobi_svd`).
//!
//! # Core Functions & Data Flow
//! - [`RegionSink::on_region`] & [`RegionSink::extra_bytes_per_region`]: Invoked once per certified region
//!   view (`RegionView`), enforcing overflow-checked memory budgets before appending region payloads.

use empqp_core::cpu::fmadd;
use empqp_core::linalg::jacobi_svd;
use empqp_core::types::{
    ExplicitAuxData, ExplicitSolution, LipschitzSummary, OutputMap, ProblemClass, RegionFlags,
    RegionSink, RegionView, SolveDiagnostics, SolveStatus,
};

#[derive(Clone, Debug)]
pub struct FullExplicitSink {
    pub n: usize,
    pub m: usize,
    pub p: usize,
    pub compute_primal_laws: bool,
    pub max_memory_bytes: Option<usize>,

    pub n_regions: usize,
    pub region_halfspace_offsets: Vec<u64>,
    pub a_reg: Vec<f64>,
    pub b_reg: Vec<f64>,
    pub cheb_centers: Vec<f64>,
    pub cheb_radii_norm: Vec<f64>,
    pub region_flags: Vec<u32>,
    pub active_offsets: Vec<u64>,
    pub active_indices: Vec<u32>,
    pub f_z: Vec<f64>,
    pub g_z: Vec<f64>,
}

impl FullExplicitSink {
    pub fn new(
        n: usize,
        m: usize,
        p: usize,
        compute_primal_laws: bool,
        max_memory_bytes: Option<usize>,
    ) -> Self {
        Self {
            n,
            m,
            p,
            compute_primal_laws,
            max_memory_bytes,
            n_regions: 0,
            region_halfspace_offsets: vec![0u64],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: Vec::new(),
            cheb_radii_norm: Vec::new(),
            region_flags: Vec::new(),
            active_offsets: vec![0u64],
            active_indices: Vec::new(),
            f_z: Vec::new(),
            g_z: Vec::new(),
        }
    }

    pub fn current_bytes(&self) -> usize {
        let words8 = self.region_halfspace_offsets.len()
            + self.a_reg.len()
            + self.b_reg.len()
            + self.cheb_centers.len()
            + self.cheb_radii_norm.len()
            + self.active_offsets.len()
            + self.f_z.len()
            + self.g_z.len();
        let words4 = self.region_flags.len() + self.active_indices.len();
        words8
            .saturating_mul(8)
            .saturating_add(words4.saturating_mul(4))
    }

    pub fn region_bytes(&self, n_facets: usize, k_active: usize) -> Option<usize> {
        let mut bytes = (28usize).checked_add(self.p.checked_mul(8)?)?;
        bytes = bytes.checked_add(
            n_facets
                .checked_mul(self.p.checked_add(1)?)?
                .checked_mul(8)?,
        )?;
        bytes = bytes.checked_add(k_active.checked_mul(4)?)?;
        if self.compute_primal_laws {
            bytes = bytes.checked_add(
                self.n
                    .checked_mul(self.p)?
                    .checked_add(self.n)?
                    .checked_mul(8)?,
            )?;
        }
        Some(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn into_solution(
        self,
        status: SolveStatus,
        problem_class: ProblemClass,
        min_norm_radius: f64,
        theta_center: Vec<f64>,
        theta_scale: Vec<f64>,
        aux: Option<ExplicitAuxData>,
        diagnostics: SolveDiagnostics,
    ) -> ExplicitSolution {
        ExplicitSolution {
            status,
            problem_class,
            n: self.n,
            m: self.m,
            p: self.p,
            min_norm_radius,
            theta_center,
            theta_scale,
            n_regions: self.n_regions,
            region_halfspace_offsets: self.region_halfspace_offsets,
            a_reg: self.a_reg,
            b_reg: self.b_reg,
            cheb_centers: self.cheb_centers,
            cheb_radii_norm: self.cheb_radii_norm,
            region_flags: self.region_flags,
            active_offsets: self.active_offsets,
            active_indices: self.active_indices,
            f_z: self.f_z,
            g_z: self.g_z,
            aux,
            diagnostics,
        }
    }
}

impl RegionSink for FullExplicitSink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        if let Some(limit) = self.max_memory_bytes {
            let add_bytes = self
                .region_bytes(view.n_facets, view.active_set.len())
                .ok_or(SolveStatus::MemoryLimitReached)?;
            if self
                .current_bytes()
                .checked_add(add_bytes)
                .ok_or(SolveStatus::MemoryLimitReached)?
                > limit
            {
                return Err(SolveStatus::MemoryLimitReached);
            }
        }

        if self.compute_primal_laws {
            if let (Some(fz), Some(gz)) = (view.f_z, view.g_z) {
                self.f_z.extend_from_slice(fz);
                self.g_z.extend_from_slice(gz);
            } else {
                self.f_z.resize(self.f_z.len() + self.n * self.p, 0.0);
                self.g_z.resize(self.g_z.len() + self.n, 0.0);
            }
        }

        self.a_reg.extend_from_slice(view.a_orig);
        self.b_reg.extend_from_slice(view.b_orig);
        self.region_halfspace_offsets.push(self.b_reg.len() as u64);
        self.cheb_centers.extend_from_slice(view.cheb_center_orig);
        self.cheb_radii_norm.push(view.cheb_radius_norm);
        self.region_flags.push(view.flags.bits());
        self.active_indices.extend_from_slice(view.active_set);
        self.active_offsets.push(self.active_indices.len() as u64);
        self.n_regions += 1;
        Ok(())
    }

    fn current_bytes(&self) -> usize {
        FullExplicitSink::current_bytes(self)
    }

    fn extra_bytes_per_region(&self, n: usize, p: usize, n_facets: usize) -> usize {
        let mut bytes = 28usize.saturating_add(p.saturating_mul(8));
        bytes = bytes.saturating_add(
            n_facets
                .saturating_mul(p.saturating_add(1))
                .saturating_mul(8),
        );
        if self.compute_primal_laws {
            bytes = bytes.saturating_add(n.saturating_mul(p.saturating_add(1)).saturating_mul(8));
        }
        bytes
    }
}

#[derive(Clone, Debug)]
pub struct CountOnlySink {
    pub n_regions: usize,
    pub total_halfspaces: usize,
    pub total_active: usize,
    pub min_radius_norm: f64,
    pub max_radius_norm: f64,
    pub n_qr_protected: usize,
}

impl CountOnlySink {
    pub fn new() -> Self {
        Self {
            n_regions: 0,
            total_halfspaces: 0,
            total_active: 0,
            min_radius_norm: f64::INFINITY,
            max_radius_norm: 0.0,
            n_qr_protected: 0,
        }
    }
}

impl Default for CountOnlySink {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionSink for CountOnlySink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        self.n_regions += 1;
        self.total_halfspaces += view.n_facets;
        self.total_active += view.active_set.len();
        self.min_radius_norm = self.min_radius_norm.min(view.cheb_radius_norm);
        self.max_radius_norm = self.max_radius_norm.max(view.cheb_radius_norm);
        if view.flags.contains(RegionFlags::USED_QR_PROTECTION) {
            self.n_qr_protected += 1;
        }
        Ok(())
    }

    fn is_count_only(&self) -> bool {
        true
    }

    fn supports_count_summary(&self) -> bool {
        true
    }

    fn accept_count_summary(
        &mut self,
        n_regions: usize,
        total_halfspaces: usize,
        total_active: usize,
        min_radius_norm: f64,
        max_radius_norm: f64,
        n_qr_protected: usize,
    ) -> bool {
        self.n_regions += n_regions;
        self.total_halfspaces += total_halfspaces;
        self.total_active += total_active;
        self.min_radius_norm = self.min_radius_norm.min(min_radius_norm);
        self.max_radius_norm = self.max_radius_norm.max(max_radius_norm);
        self.n_qr_protected += n_qr_protected;
        true
    }
}

#[derive(Clone, Debug)]
pub struct BoundaryOnlySink {
    pub p: usize,
    pub max_memory_bytes: Option<usize>,
    pub n_regions: usize,
    pub region_halfspace_offsets: Vec<u64>,
    pub a_reg: Vec<f64>,
    pub b_reg: Vec<f64>,
    pub cheb_centers: Vec<f64>,
    pub cheb_radii_norm: Vec<f64>,
    pub region_flags: Vec<u32>,
    pub active_offsets: Vec<u64>,
    pub active_indices: Vec<u32>,
}

impl BoundaryOnlySink {
    pub fn new(p: usize, max_memory_bytes: Option<usize>) -> Self {
        Self {
            p,
            max_memory_bytes,
            n_regions: 0,
            region_halfspace_offsets: vec![0u64],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: Vec::new(),
            cheb_radii_norm: Vec::new(),
            region_flags: Vec::new(),
            active_offsets: vec![0u64],
            active_indices: Vec::new(),
        }
    }

    pub fn current_bytes(&self) -> usize {
        let words8 = self.region_halfspace_offsets.len()
            + self.a_reg.len()
            + self.b_reg.len()
            + self.cheb_centers.len()
            + self.cheb_radii_norm.len()
            + self.active_offsets.len();
        let words4 = self.region_flags.len() + self.active_indices.len();
        words8
            .saturating_mul(8)
            .saturating_add(words4.saturating_mul(4))
    }
}

impl RegionSink for BoundaryOnlySink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        if let Some(limit) = self.max_memory_bytes {
            let add_bytes = 28usize
                .saturating_add(self.p.saturating_mul(8))
                .saturating_add(
                    view.n_facets
                        .saturating_mul(self.p.saturating_add(1))
                        .saturating_mul(8),
                )
                .saturating_add(view.active_set.len().saturating_mul(4));
            if self.current_bytes().saturating_add(add_bytes) > limit {
                return Err(SolveStatus::MemoryLimitReached);
            }
        }
        self.a_reg.extend_from_slice(view.a_orig);
        self.b_reg.extend_from_slice(view.b_orig);
        self.region_halfspace_offsets.push(self.b_reg.len() as u64);
        self.cheb_centers.extend_from_slice(view.cheb_center_orig);
        self.cheb_radii_norm.push(view.cheb_radius_norm);
        self.region_flags.push(view.flags.bits());
        self.active_indices.extend_from_slice(view.active_set);
        self.active_offsets.push(self.active_indices.len() as u64);
        self.n_regions += 1;
        Ok(())
    }

    fn current_bytes(&self) -> usize {
        BoundaryOnlySink::current_bytes(self)
    }

    fn extra_bytes_per_region(&self, _n: usize, p: usize, n_facets: usize) -> usize {
        28usize.saturating_add(p.saturating_mul(8)).saturating_add(
            n_facets
                .saturating_mul(p.saturating_add(1))
                .saturating_mul(8),
        )
    }
}

#[derive(Clone, Debug)]
pub struct LipschitzSink {
    pub n: usize,
    pub p: usize,
    pub n_regions: usize,
    pub max_spectral_norm: f64,
    pub max_frobenius_norm: f64,
    pub max_l1_norm: f64,
    pub max_linf_norm: f64,
    pub min_radius_norm: f64,
    pub worst_region_idx: Option<usize>,
    pub worst_cheb_center_orig: Vec<f64>,
    pub worst_active_set: Vec<u32>,
    pub output_map: Option<OutputMap>,
    pub row_indices: Option<Vec<usize>>,
    proj_scratch: Vec<f64>,
}

#[inline]
pub(crate) fn max_propagate_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

impl LipschitzSink {
    pub fn new(n: usize, p: usize) -> Self {
        Self {
            n,
            p,
            n_regions: 0,
            max_spectral_norm: 0.0,
            max_frobenius_norm: 0.0,
            max_l1_norm: 0.0,
            max_linf_norm: 0.0,
            min_radius_norm: f64::INFINITY,
            worst_region_idx: None,
            worst_cheb_center_orig: Vec::new(),
            worst_active_set: Vec::new(),
            output_map: None,
            row_indices: None,
            proj_scratch: Vec::new(),
        }
    }

    /// Construct a constant-memory Lipschitz sink evaluating norms of the linear output projection
    /// `F_y = C * F_z` (`ny x p`) from `output_map`.
    pub fn with_output_map(n: usize, p: usize, output_map: OutputMap) -> Self {
        let mut s = Self::new(n, p);
        s.output_map = Some(output_map);
        s
    }

    /// Construct a constant-memory Lipschitz sink evaluating norms of the primal row sub-slice
    /// `F_z[row_indices, :]` (`row_indices.len() x p`, e.g. `u0` rows `0..nu`) with zero matrix
    /// multiplication overhead.
    pub fn with_row_indices(n: usize, p: usize, row_indices: Vec<usize>) -> Self {
        debug_assert!(
            row_indices.iter().all(|&r| r < n),
            "LipschitzSink::with_row_indices received out-of-bounds row index >= n ({n})"
        );
        let mut s = Self::new(n, p);
        s.row_indices = Some(row_indices);
        s
    }

    /// Validated constructor for CLI/FFI callers: requires `row_indices` to be non-empty,
    /// deduplicated, and every index `< n`.
    pub fn try_with_row_indices(
        n: usize,
        p: usize,
        row_indices: Vec<usize>,
    ) -> Result<Self, String> {
        if row_indices.is_empty() {
            return Err("LipschitzSink row_indices must be non-empty".to_string());
        }
        let mut seen = std::collections::HashSet::with_capacity(row_indices.len());
        for &r in &row_indices {
            if r >= n {
                return Err(format!(
                    "LipschitzSink row_indices contains out-of-bounds row {r} >= n ({n})"
                ));
            }
            if !seen.insert(r) {
                return Err(format!(
                    "LipschitzSink row_indices contains duplicate row index {r}"
                ));
            }
        }
        let mut s = Self::new(n, p);
        s.row_indices = Some(row_indices);
        Ok(s)
    }

    pub fn spectral_norm(mat: &[f64], rows: usize, cols: usize) -> f64 {
        let Some(len) = rows.checked_mul(cols) else {
            return 0.0;
        };
        if len == 0 || mat.len() < len {
            return 0.0;
        }
        let slice = &mat[..len];
        let mut a_inf = 0.0f64;
        for &v in slice {
            let av = v.abs();
            if av.is_nan() {
                return f64::NAN;
            }
            if av > a_inf {
                a_inf = av;
            }
        }
        if a_inf == 0.0 || !a_inf.is_finite() {
            return a_inf;
        }
        if rows == 1 || cols == 1 {
            return crate::kkt::overflow_safe_l2(slice);
        }
        if rows >= cols {
            let scaled: Vec<f64> = slice.iter().map(|&v| v / a_inf).collect();
            let s0 = jacobi_svd(&scaled, rows, cols)
                .s
                .first()
                .copied()
                .unwrap_or(0.0);
            s0 * a_inf
        } else {
            let mut mt = vec![0.0f64; len];
            for i in 0..rows {
                for j in 0..cols {
                    mt[j * rows + i] = slice[i * cols + j] / a_inf;
                }
            }
            let s0 = jacobi_svd(&mt, cols, rows)
                .s
                .first()
                .copied()
                .unwrap_or(0.0);
            s0 * a_inf
        }
    }

    /// Compute `(spectral_l2, frobenius, induced_l1, induced_linf)` for row-major `rows x cols`
    /// matrix `mat`, where `induced_l1 = max_j sum_i |M_ij|` and `induced_linf = max_i sum_j |M_ij|`.
    pub fn matrix_norms(mat: &[f64], rows: usize, cols: usize) -> (f64, f64, f64, f64) {
        let Some(len) = rows.checked_mul(cols) else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        if len == 0 || mat.len() < len {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let slice = &mat[..len];
        let mut linf = 0.0f64;
        for i in 0..rows {
            let row = &slice[i * cols..(i + 1) * cols];
            let mut rsum = 0.0f64;
            for &v in row {
                rsum += v.abs();
            }
            if rsum.is_nan() || rsum > linf {
                linf = rsum;
            }
        }
        if linf.is_nan() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        let mut l1 = 0.0f64;
        for j in 0..cols {
            let mut csum = 0.0f64;
            for i in 0..rows {
                csum += slice[i * cols + j].abs();
            }
            if csum.is_nan() || csum > l1 {
                l1 = csum;
            }
        }
        let fro = crate::kkt::overflow_safe_l2(slice);
        let spec = if rows == 1 || cols == 1 {
            fro
        } else {
            Self::spectral_norm(slice, rows, cols)
        };
        (spec, fro, l1, linf)
    }

    /// Compute `(spectral_l2, frobenius)` of the projected slope matrix `F_y = C * F_z` (`ny x p`).
    pub fn spectral_norm_projected(fz: &[f64], n: usize, p: usize, om: &OutputMap) -> (f64, f64) {
        let (spec, fro, _, _) = Self::matrix_norms_projected(fz, n, p, om);
        (spec, fro)
    }

    /// Compute `(spectral_l2, frobenius, induced_l1, induced_linf)` of `F_y = C * F_z` (`ny x p`).
    pub fn matrix_norms_projected(
        fz: &[f64],
        n: usize,
        p: usize,
        om: &OutputMap,
    ) -> (f64, f64, f64, f64) {
        let mut buf = Vec::new();
        Self::matrix_norms_with_filter_ws(fz, n, p, Some(om), None, &mut buf)
    }

    /// Compute `(spectral_l2, frobenius, induced_l1, induced_linf)` of primal row sub-slice
    /// `F_z[rows, :]` (`rows.len() x p`).
    pub fn matrix_norms_rows(
        fz: &[f64],
        n: usize,
        p: usize,
        rows: &[usize],
    ) -> (f64, f64, f64, f64) {
        let mut buf = Vec::new();
        Self::matrix_norms_with_filter_ws(fz, n, p, None, Some(rows), &mut buf)
    }

    /// Reusable-buffer norm evaluation supporting optional `OutputMap` projection (takes precedence)
    /// or `row_indices` sub-slice with zero per-region heap allocations after warmup.
    pub(crate) fn matrix_norms_with_filter_ws(
        fz: &[f64],
        n: usize,
        p: usize,
        output_map: Option<&OutputMap>,
        row_indices: Option<&[usize]>,
        scratch: &mut Vec<f64>,
    ) -> (f64, f64, f64, f64) {
        if n == 0 || p == 0 || fz.len() < n * p {
            return (0.0, 0.0, 0.0, 0.0);
        }
        if let Some(om) = output_map {
            let ny = om.ny;
            if ny == 0 || om.c.len() < ny * n {
                return (0.0, 0.0, 0.0, 0.0);
            }
            scratch.resize(ny * p, 0.0);
            for i in 0..ny {
                let c_row = &om.c[i * n..(i + 1) * n];
                let out_row = &mut scratch[i * p..(i + 1) * p];
                out_row.fill(0.0);
                for k in 0..n {
                    let cik = c_row[k];
                    if cik == 0.0 {
                        continue;
                    }
                    let fz_row = &fz[k * p..(k + 1) * p];
                    for j in 0..p {
                        out_row[j] = fmadd(cik, fz_row[j], out_row[j]);
                    }
                }
            }
            Self::matrix_norms(&scratch[..ny * p], ny, p)
        } else if let Some(rows) = row_indices {
            if rows.is_empty() {
                return (0.0, 0.0, 0.0, 0.0);
            }
            scratch.clear();
            scratch.reserve(rows.len().saturating_mul(p));
            let mut valid_rows = 0usize;
            for &r in rows {
                if r < n {
                    scratch.extend_from_slice(&fz[r * p..(r + 1) * p]);
                    valid_rows += 1;
                }
            }
            Self::matrix_norms(scratch, valid_rows, p)
        } else {
            Self::matrix_norms(fz, n, p)
        }
    }
}

impl RegionSink for LipschitzSink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        self.n_regions += 1;
        if view.cheb_radius_norm < self.min_radius_norm {
            self.min_radius_norm = view.cheb_radius_norm;
        }
        if let Some(fz) = view.f_z {
            let (spec, fro, l1, linf) = Self::matrix_norms_with_filter_ws(
                fz,
                self.n,
                self.p,
                self.output_map.as_ref(),
                self.row_indices.as_deref(),
                &mut self.proj_scratch,
            );
            self.max_frobenius_norm = max_propagate_nan(self.max_frobenius_norm, fro);
            self.max_l1_norm = max_propagate_nan(self.max_l1_norm, l1);
            self.max_linf_norm = max_propagate_nan(self.max_linf_norm, linf);
            let strictly_better = spec.is_nan() || spec > self.max_spectral_norm;
            let tie_fills_missing_idx = !strictly_better
                && self.worst_region_idx.is_none()
                && spec >= self.max_spectral_norm;
            if strictly_better || tie_fills_missing_idx {
                self.max_spectral_norm = max_propagate_nan(self.max_spectral_norm, spec);
                self.worst_region_idx = Some(view.region_idx);
                self.worst_cheb_center_orig.clear();
                self.worst_cheb_center_orig
                    .extend_from_slice(view.cheb_center_orig);
                self.worst_active_set.clear();
                self.worst_active_set.extend_from_slice(view.active_set);
            }
        }
        Ok(())
    }

    fn is_lipschitz_only(&self) -> bool {
        true
    }

    fn supports_lipschitz_summary(&self) -> bool {
        true
    }

    fn lipschitz_output_map(&self) -> Option<&OutputMap> {
        self.output_map.as_ref()
    }

    fn lipschitz_row_indices(&self) -> Option<&[usize]> {
        self.row_indices.as_deref()
    }

    fn accept_lipschitz_summary(
        &mut self,
        n_regions: usize,
        max_spectral_norm: f64,
        max_frobenius_norm: f64,
        worst_region_idx: Option<usize>,
    ) -> bool {
        let prev_n = self.n_regions;
        self.n_regions = self.n_regions.saturating_add(n_regions);
        if n_regions > 0 {
            self.max_frobenius_norm =
                max_propagate_nan(self.max_frobenius_norm, max_frobenius_norm);
            let resolved_idx = worst_region_idx.map(|local_i| prev_n.saturating_add(local_i));
            let strictly_better =
                max_spectral_norm.is_nan() || max_spectral_norm > self.max_spectral_norm;
            let tie_eps = 1e-12 * (1.0 + self.max_spectral_norm.abs());
            let tie_fills = !strictly_better
                && self.worst_region_idx.is_none()
                && max_spectral_norm + tie_eps >= self.max_spectral_norm;
            if strictly_better {
                self.max_spectral_norm =
                    max_propagate_nan(self.max_spectral_norm, max_spectral_norm);
                self.worst_region_idx = resolved_idx;
                self.worst_cheb_center_orig.clear();
                self.worst_active_set.clear();
            } else if tie_fills {
                self.max_spectral_norm =
                    max_propagate_nan(self.max_spectral_norm, max_spectral_norm);
                self.worst_region_idx = resolved_idx;
            }
        }
        true
    }

    fn accept_lipschitz_summary_ex(&mut self, summary: &LipschitzSummary) -> bool {
        let prev_n = self.n_regions;
        self.n_regions = self.n_regions.saturating_add(summary.n_regions);
        if summary.n_regions > 0 {
            self.max_frobenius_norm =
                max_propagate_nan(self.max_frobenius_norm, summary.max_frobenius_norm);
            self.max_l1_norm = max_propagate_nan(self.max_l1_norm, summary.max_l1_norm);
            self.max_linf_norm = max_propagate_nan(self.max_linf_norm, summary.max_linf_norm);
            let resolved_idx = summary
                .worst_region_idx
                .map(|local_i| prev_n.saturating_add(local_i));
            let strictly_better = summary.max_spectral_norm.is_nan()
                || summary.max_spectral_norm > self.max_spectral_norm;
            let tie_eps = 1e-12 * (1.0 + self.max_spectral_norm.abs());
            let same_observed_witness = self.worst_region_idx.is_none()
                && !self.worst_active_set.is_empty()
                && summary.worst_active_set == self.worst_active_set;
            let tie_fills_witness = !strictly_better
                && (summary.max_spectral_norm + tie_eps >= self.max_spectral_norm
                    || same_observed_witness)
                && (self.worst_region_idx.is_none()
                    || (self.worst_cheb_center_orig.is_empty()
                        && !summary.worst_cheb_center_orig.is_empty()));
            if strictly_better {
                self.max_spectral_norm =
                    max_propagate_nan(self.max_spectral_norm, summary.max_spectral_norm);
                self.worst_region_idx = resolved_idx;
                self.worst_cheb_center_orig.clear();
                self.worst_active_set.clear();
                if !summary.worst_cheb_center_orig.is_empty() {
                    self.worst_cheb_center_orig
                        .extend_from_slice(&summary.worst_cheb_center_orig);
                    self.worst_active_set
                        .extend_from_slice(&summary.worst_active_set);
                }
            } else if tie_fills_witness {
                self.max_spectral_norm =
                    max_propagate_nan(self.max_spectral_norm, summary.max_spectral_norm);
                if self.worst_region_idx.is_none() {
                    self.worst_region_idx = resolved_idx;
                }
                if self.worst_cheb_center_orig.is_empty()
                    && !summary.worst_cheb_center_orig.is_empty()
                {
                    self.worst_cheb_center_orig
                        .extend_from_slice(&summary.worst_cheb_center_orig);
                    self.worst_active_set
                        .extend_from_slice(&summary.worst_active_set);
                }
            }
        }
        true
    }

    fn observe_lipschitz_bound(&mut self, max_spectral_norm: f64, max_frobenius_norm: f64) {
        self.max_frobenius_norm = max_propagate_nan(self.max_frobenius_norm, max_frobenius_norm);
        let strictly_better =
            max_spectral_norm.is_nan() || max_spectral_norm > self.max_spectral_norm;
        if strictly_better {
            self.max_spectral_norm = max_propagate_nan(self.max_spectral_norm, max_spectral_norm);
            self.worst_region_idx = None;
            self.worst_cheb_center_orig.clear();
            self.worst_active_set.clear();
        }
    }

    fn observe_lipschitz_bound_ex(&mut self, summary: &LipschitzSummary) {
        if summary.n_regions == 0
            && summary.max_spectral_norm == 0.0
            && summary.max_frobenius_norm == 0.0
            && summary.max_l1_norm == 0.0
            && summary.max_linf_norm == 0.0
        {
            return;
        }
        self.max_frobenius_norm =
            max_propagate_nan(self.max_frobenius_norm, summary.max_frobenius_norm);
        self.max_l1_norm = max_propagate_nan(self.max_l1_norm, summary.max_l1_norm);
        self.max_linf_norm = max_propagate_nan(self.max_linf_norm, summary.max_linf_norm);
        let strictly_better = summary.max_spectral_norm.is_nan()
            || summary.max_spectral_norm > self.max_spectral_norm;
        let tie_fills_witness = !strictly_better
            && summary.max_spectral_norm >= self.max_spectral_norm
            && self.worst_cheb_center_orig.is_empty()
            && !summary.worst_cheb_center_orig.is_empty();
        if strictly_better {
            self.max_spectral_norm =
                max_propagate_nan(self.max_spectral_norm, summary.max_spectral_norm);
            self.worst_region_idx = None;
            self.worst_cheb_center_orig.clear();
            self.worst_active_set.clear();
            if !summary.worst_cheb_center_orig.is_empty() {
                self.worst_cheb_center_orig
                    .extend_from_slice(&summary.worst_cheb_center_orig);
                self.worst_active_set
                    .extend_from_slice(&summary.worst_active_set);
            }
        } else if tie_fills_witness {
            self.max_spectral_norm =
                max_propagate_nan(self.max_spectral_norm, summary.max_spectral_norm);
            self.worst_cheb_center_orig
                .extend_from_slice(&summary.worst_cheb_center_orig);
            self.worst_active_set
                .extend_from_slice(&summary.worst_active_set);
        }
    }

    fn live_max_l2(&self) -> Option<f64> {
        Some(self.max_spectral_norm)
    }
}
