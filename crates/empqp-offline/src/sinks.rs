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

use empqp_core::linalg::jacobi_svd;
use empqp_core::types::{
    ExplicitAuxData, ExplicitSolution, ProblemClass, RegionFlags, RegionSink, RegionView,
    SolveDiagnostics, SolveStatus,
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
    pub worst_region_idx: Option<usize>,
}

impl LipschitzSink {
    pub fn new(n: usize, p: usize) -> Self {
        Self {
            n,
            p,
            n_regions: 0,
            max_spectral_norm: 0.0,
            max_frobenius_norm: 0.0,
            worst_region_idx: None,
        }
    }

    pub fn spectral_norm(mat: &[f64], rows: usize, cols: usize) -> f64 {
        if rows == 0 || cols == 0 {
            return 0.0;
        }
        if rows == 1 || cols == 1 {
            return mat.iter().map(|v| v * v).sum::<f64>().sqrt();
        }
        if rows >= cols {
            jacobi_svd(mat, rows, cols)
                .s
                .first()
                .copied()
                .unwrap_or(0.0)
        } else {
            let mut mt = vec![0.0f64; cols * rows];
            for i in 0..rows {
                for j in 0..cols {
                    mt[j * rows + i] = mat[i * cols + j];
                }
            }
            jacobi_svd(&mt, cols, rows)
                .s
                .first()
                .copied()
                .unwrap_or(0.0)
        }
    }
}

impl RegionSink for LipschitzSink {
    fn on_region(&mut self, view: &RegionView<'_>) -> Result<(), SolveStatus> {
        self.n_regions += 1;
        if let Some(fz) = view.f_z {
            let fro = fz.iter().map(|v| v * v).sum::<f64>().sqrt();
            self.max_frobenius_norm = self.max_frobenius_norm.max(fro);
            let spec = Self::spectral_norm(fz, self.n, self.p);
            if spec > self.max_spectral_norm || self.worst_region_idx.is_none() {
                self.max_spectral_norm = spec;
                self.worst_region_idx = Some(view.region_idx);
            }
        }
        Ok(())
    }
}
