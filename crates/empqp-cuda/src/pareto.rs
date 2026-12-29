//! Zero-duplication `ExactSearchIndex` GPU packing and multi-stream pinned asynchronous
//! evaluation engine.
//!
//! Consumes [`empqp_online::index::ExactSearchIndex`] read-only views directly (`SuperTree`,
//! `ParetoHotAtlas`, `ColdHrepI8`, `KdopBvh`, `CompactActiveSets`, `SchurQpCore`, and optional
//! `ExactHrepFallback`) with **zero** duplicated LP / BVH / centering / isolation builders.

use std::ffi::c_void;
use std::marker::PhantomData;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use empqp_core::cpu::fmadd;
use empqp_core::eft::{eft_affine_eval, eft_affine_sub, eft_dot_value};
use empqp_core::linalg::cholesky_lower;
use empqp_core::types::EvalStatus;
use empqp_online::index::kdop_bvh::{BvhLeafFilter, BvhQuant};
use empqp_online::index::preprocess::{ActiveSetStorage, SchurQpCore};
use empqp_online::index::ExactSearchIndex;

#[cfg(feature = "cuda")]
use crate::{check_cuda, ffi};
use crate::{
    status_from_u8, CudaBatchOutputF64, CudaError, CudaPod, CudaTiming, DeviceBuffer, REGION_NONE,
};

const BAD_LAW_FLAG_BIT: u32 = 0x8000_0000u32;
const F16_NEG_FOUR_BITS: u16 = 0xC400u16;

/// Maximum primal (`n`) and parameter (`p`) dimension supported by GPU Pareto kernels.
pub const MAX_PARETO_DIM: usize = 32;

/// Maximum active-set cardinality supported by the GPU primal-degenerate certifier (`kMaxDegAct`).
pub const MAX_PARETO_DEG_ACTIVE_SET: usize = 64;

/// Fixed GPU traversal/retry stack capacity for Pass-2 8-way `KdopBvh`.
pub const MAX_PARETO_BVH_STACK_CAP: usize = 256;

/// Maximum batch size accepted by GPU kernels (prevents signed 32-bit `int` CUB/grid overflow).
pub const MAX_PARETO_BATCH_SIZE: usize = (i32::MAX as usize) - 1024;

#[inline]
fn checked_u32(val: usize, name: &str) -> Result<u32, String> {
    u32::try_from(val).map_err(|_| format!("{name}={val} exceeds u32::MAX"))
}

#[cfg(feature = "cuda")]
#[inline]
fn checked_u32_cuda(val: usize, name: &str) -> Result<u32, CudaError> {
    u32::try_from(val)
        .map_err(|_| CudaError::InvalidInput(format!("{name}={val} exceeds u32::MAX")))
}

/// Lightweight defensive consistency check between `SchurQpCore` and `WhitenedLdp`
/// on top of `SchurQpCore::well_conditioned_h` (single source of truth for `H` / `M_e`
/// Banach conditioning and equality projection budgets).
fn schur_ldp_well_conditioned_h(qp: &SchurQpCore, ldp: &WhitenedLdp) -> bool {
    if !qp.well_conditioned_h {
        return false;
    }
    let (n, m, p) = (qp.n, qp.m, qp.p);
    if qp.xe0.len() != n
        || ldp.z_unc_c.len() != n
        || qp.xe.len() != n * p
        || ldp.z_unc_th.len() != n * p
    {
        return false;
    }
    let mut zc_norm = 0.0f64;
    let mut zc_diff = 0.0f64;
    for i in 0..n {
        let zc = ldp.z_unc_c[i];
        let xe = qp.xe0[i];
        if !zc.is_finite() || !xe.is_finite() {
            return false;
        }
        zc_norm = zc_norm.max(zc.abs());
        zc_diff = zc_diff.max((xe - zc).abs());
    }
    if !(zc_diff <= 1.0e-11 * (1.0 + zc_norm)) {
        return false;
    }
    for d in 0..p {
        let mut col_norm = 0.0f64;
        let mut col_diff = 0.0f64;
        for i in 0..n {
            let zt = ldp.z_unc_th[i * p + d];
            let xt = qp.xe[i * p + d];
            if !zt.is_finite() || !xt.is_finite() {
                return false;
            }
            col_norm = col_norm.max(zt.abs());
            col_diff = col_diff.max((xt - zt).abs());
        }
        if !(col_diff <= 1.0e-11 * (1.0 + col_norm)) {
            return false;
        }
    }
    if qp.n_eq > 0 && ldp.n_red > 0 {
        let m_pad = qp.m_pad;
        for i in 0..m {
            if qp.is_eq[i] {
                continue;
            }
            let exact_n2 = ldp.row_norm2_exact[i];
            if exact_n2 > 0.0 {
                let m_diag = qp.m_mat[i * m_pad + i];
                if !exact_n2.is_finite()
                    || !m_diag.is_finite()
                    || (m_diag - exact_n2).abs() > 1.0e-11 * exact_n2
                {
                    return false;
                }
            }
        }
    }
    true
}

/// Exact GPU VRAM breakdown for a [`PackedCudaIndex`] / [`CudaParetoTable`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaIndexMemoryReport {
    pub tree_bytes: usize,
    pub hot_hrep_bytes: usize,
    pub hot_law_bytes: usize,
    pub bvh_bytes: usize,
    pub cold_i8_bytes: usize,
    pub active_sets_bytes: usize,
    pub qp_core_bytes: usize,
    pub exact_hrep_bytes: usize,
    pub total_vram_bytes: usize,
}

/// Detailed GPU-resident stage timing and escalation counters from [`CudaParetoTable`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CudaParetoTiming {
    pub total_ms: f64,
    pub mqps: f64,
    pub route_ms: f64,
    pub sort_ms: f64,
    pub leaf8_hot_ms: f64,
    pub extra_nbr_esc_ms: f64,
    pub p2_trav_ms: f64,
    pub p2_cert_ms: f64,
    pub p2_retry_ms: f64,
    pub n_miss1: u32,
    pub n_esc: u32,
    pub n_p2_miss: u32,
    pub n_p2_retry: u32,
    pub n_warm_hits: u32,
}

/// RAII page-locked (pinned) host buffer (`cudaHostAlloc`) for zero-copy 4-stream PCIe E2E DMA.
pub struct PinnedHostBuffer<T: CudaPod> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: CudaPod + Send> Send for PinnedHostBuffer<T> {}
unsafe impl<T: CudaPod + Sync> Sync for PinnedHostBuffer<T> {}

impl<T: CudaPod> PinnedHostBuffer<T> {
    /// Allocate `len` zero-initialized pinned elements of `T`.
    pub fn alloc_zeroed(len: usize) -> Result<Self, CudaError> {
        #[cfg(feature = "cuda")]
        {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                CudaError::InvalidInput("pinned buffer byte size overflow".into())
            })?;
            let mut raw = std::ptr::null_mut();
            if bytes > 0 {
                check_cuda(unsafe { ffi::empqp_cuda_host_alloc(&mut raw, bytes) })?;
                unsafe {
                    std::ptr::write_bytes(raw as *mut u8, 0, bytes);
                }
            }
            Ok(Self {
                ptr: raw as *mut T,
                len,
                _marker: PhantomData,
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = len;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    /// Allocate a pinned buffer and copy `src` into it.
    pub fn from_slice(src: &[T]) -> Result<Self, CudaError> {
        let mut buf = Self::alloc_zeroed(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(buf)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl<T: CudaPod> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::empqp_cuda_host_free(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Host-packed Pareto-Slim table built directly from [`ExactSearchIndex`].
#[derive(Clone, Debug)]
pub struct PackedCudaIndex {
    pub n: u32,
    pub m: u32,
    pub p: u32,
    pub n_eq: u32,
    pub n_red: u32,
    pub n_pad: u32,
    pub m_pad: u32,
    pub n_regions: u32,

    pub tol_f64: f64,
    pub max_ru_est: f64,
    pub g_max_abs: f64,
    pub g_stat_err: f64,
    pub xe_stat_err: f64,
    pub m_max_abs: f64,
    pub tol_f32: f32,
    pub well_conditioned_ru: bool,
    pub well_conditioned_h: bool,
    pub force_qr: bool,
    pub has_qp_core: bool,
    pub has_exact_hrep: bool,
    pub has_primal_laws: bool,
    pub as_mode: u32,

    pub theta_center_f64: Vec<f64>,
    pub theta_inv_scale_f64: Vec<f64>,
    pub theta_scale_eff_f64: Vec<f64>,
    pub k_th: u32,
    pub dom_lo_f64: Vec<f64>,
    pub dom_hi_f64: Vec<f64>,
    pub ath_rows_f64: Vec<f64>,
    pub bth_vals_f64: Vec<f64>,
    pub ath_inv_norm_box_f64: Vec<f64>,

    // Pass-1 SuperTree
    pub has_super_tree: bool,
    pub super_use_i16: bool,
    pub p1_root: u32,
    pub p1_n_nodes: u32,
    pub p1_n_leaves: u32,
    pub p1_max_super_depth: u32,
    pub s0_hot_cap: u32,
    pub s0_cold_cap: u32,
    pub nbr_flips: u32,
    pub nbr_hot_cap: u32,
    pub nbr_cold_cap: u32,
    pub super_nodes_i16: Vec<u8>,
    pub super_f32_planes: Vec<f32>,
    pub super_f32_meta: Vec<u8>,
    pub super_leaves8: Vec<u32>,
    pub super_leaf_extra_off: Vec<u32>,
    pub super_leaf_hot_end: Vec<u32>,
    pub super_leaf_extra: Vec<u32>,

    // ParetoHotAtlas
    pub k_hot: u32,
    pub k_l3: u32,
    pub hot_n_l3_facets: u32,
    pub hot_warm_compact6: bool,
    pub hot_n_warm_facets: u32,
    pub hot_law_mode: u32,
    pub r1_n_roots: u32,
    pub r1_n_children: u32,
    pub r1_child_stride: u32,
    pub hot_li: Vec<u32>,
    pub hot_orig_reg: Vec<u32>,
    pub hot_l3_hdr: Vec<u32>,
    pub hot_l3_facets_f32: Vec<f32>,
    pub hot_warm_hdr6: Vec<u8>,
    pub hot_warm_facets16: Vec<u8>,
    pub hot_warm_wc_gen: Vec<f32>,
    pub hot_warm_hdr_gen: Vec<u32>,
    pub hot_warm_neg_b_gen: Vec<f32>,
    pub hot_warm_a_i16_gen: Vec<i16>,
    pub hot_laws_f64: Vec<f64>,
    pub r1_reg_meta: Vec<u32>,
    pub r1_root_laws_f64: Vec<f64>,
    pub r1_child_parent: Vec<u32>,
    pub r1_child_data_f64: Vec<f64>,

    // ColdHrepI8 (split 32-bit offset + hot/count metadata + orig_to_li for O(1) warm-start)
    pub cold_enabled: bool,
    pub cold_chunk_shift: u32,
    pub cold_n_chunks: u32,
    pub cold_n_facets: u32,
    pub cold_compact6: bool,
    pub li_cold_off: Vec<u32>,
    pub li_hot_or_nf: Vec<u32>,
    pub orig_to_li: Vec<u32>,
    pub cold_chunk_centers: Vec<f32>,
    pub cold_facets8: Vec<u8>,
    pub cold_neg_b_f16_gen: Vec<u16>,
    pub cold_a_i8_gen: Vec<i8>,

    // Pass-2 KdopBvh
    pub bvh_k: u32,
    pub bvh_kp: u32,
    pub bvh_leaf_k: u32,
    pub bvh_leaf_kp: u32,
    pub bvh_qmode: u32,
    pub bvh_leaf_filter: u32,
    pub bvh_root: u32,
    pub bvh_n_nodes: u32,
    pub bvh_node_stride: u32,
    pub bvh_max_depth: u32,
    pub bvh_n_u8_leaves: u32,
    pub bvh_d_t_f64: Vec<f64>,
    pub bvh_global_lo_pad: Vec<f64>,
    pub bvh_q_scale_pad: Vec<f64>,
    pub bvh_node_buf: Vec<u8>,
    pub bvh_leaf_i16_bounds: Vec<i16>,
    pub bvh_leaf_meta_u8: Vec<u32>,
    pub bvh_leaf_plo_pinv: Vec<f32>,
    pub bvh_leaf_u8_bounds: Vec<u8>,
    pub bvh_leaf_orig_reg: Vec<u32>,

    // Active Sets (reordered by BVH li)
    pub leaf_mask64: Vec<u64>,
    pub leaf_mask128: Vec<u64>,
    pub leaf_as_off: Vec<u32>,
    pub leaf_as_u8: Vec<u8>,
    pub leaf_as_u32: Vec<u32>,
    pub leaf_ldlt_banach_bf16: Vec<u32>,

    // SchurQpCore + Whitened LDP
    pub h_f64: Vec<f64>,
    pub f0_f64: Vec<f64>,
    pub f_f64: Vec<f64>,
    pub a_f64: Vec<f64>,
    pub b0_f64: Vec<f64>,
    pub b_f64: Vec<f64>,
    pub eq: Vec<u32>,
    pub is_eq: Vec<i32>,
    pub m_f64: Vec<f64>,
    pub g_f64: Vec<f64>,
    pub xe0_f64: Vec<f64>,
    pub xe_f64: Vec<f64>,
    pub ru0_f64: Vec<f64>,
    pub ru_t_f64: Vec<f64>,
    pub lame0_f64: Vec<f64>,
    pub lame_f64: Vec<f64>,
    pub me_inv_ae_hinv_at: Vec<f64>,
    pub a_u_f64: Vec<f64>,
    pub w0_f64: Vec<f64>,
    pub w_th_f64: Vec<f64>,
    pub row_norm_f64: Vec<f64>,
    pub z_unc_c_f64: Vec<f64>,
    pub z_unc_th_f64: Vec<f64>,
    pub t_u_f64: Vec<f64>,
    pub m_f32: Vec<f32>,
    pub ru0_f32: Vec<f32>,
    pub ru_t_f32: Vec<f32>,

    // Exact Centered f64 H-rep Fallback (only when has_qp_core == false)
    pub exact_hs_offsets: Vec<u64>,
    pub exact_a_hat_f64: Vec<f64>,
    pub exact_b_hat_f64: Vec<f64>,
    pub exact_f_z_f64: Vec<f64>,
    pub exact_g_z_f64: Vec<f64>,
}

struct WhitenedLdp {
    n_red: usize,
    a_u: Vec<f64>,
    w0: Vec<f64>,
    w_th: Vec<f64>,
    row_norm: Vec<f64>,
    row_norm2_exact: Vec<f64>,
    z_unc_c: Vec<f64>,
    z_unc_th: Vec<f64>,
    t_u: Vec<f64>,
    force_qr: bool,
}

/// Build equality-eliminated whitened LDP matrices directly from `SchurQpCore::raw` for
/// in-register GPU `f64` vertex-LU (`k == n_red`) and unsquared 2-pass MGS2 QR certification.
fn build_whitened_ldp(qp: &SchurQpCore) -> Result<WhitenedLdp, String> {
    let raw = &qp.raw;
    let (n, m, p, n_eq) = (raw.n, raw.m, raw.p, raw.n_eq);
    if n_eq > n {
        return Err(format!("invalid n_eq={n_eq} > n={n}"));
    }
    let n_red = n - n_eq;

    let mut q2 = vec![0.0f64; n * n_red];
    let mut z0_c = vec![0.0f64; n];
    let mut z0_th = vec![0.0f64; n * p];

    if n_eq == 0 {
        for i in 0..n {
            q2[i * n_red + i] = 1.0;
        }
    } else {
        // 2-pass MGS QR of A_eq^T (n x n_eq)
        let mut q1 = vec![0.0f64; n * n_eq];
        let mut r_mat = vec![0.0f64; n_eq * n_eq];
        for col in 0..n_eq {
            let r_idx = raw.eq[col] as usize;
            for i in 0..n {
                q1[i * n_eq + col] = raw.a[r_idx * n + i];
            }
            for _pass in 0..2 {
                for prev in 0..col {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot = fmadd(q1[i * n_eq + prev], q1[i * n_eq + col], dot);
                    }
                    r_mat[prev * n_eq + col] += dot;
                    for i in 0..n {
                        q1[i * n_eq + col] = fmadd(-dot, q1[i * n_eq + prev], q1[i * n_eq + col]);
                    }
                }
            }
            let mut nrm2 = 0.0f64;
            for i in 0..n {
                let v = q1[i * n_eq + col];
                nrm2 = fmadd(v, v, nrm2);
            }
            let nrm = nrm2.sqrt();
            if !(nrm > 1e-15 && nrm.is_finite()) {
                return Err("singular equality constraint block in LDP builder".into());
            }
            r_mat[col * n_eq + col] = nrm;
            let inv = 1.0 / nrm;
            for i in 0..n {
                q1[i * n_eq + col] *= inv;
            }
        }

        let solve_rt = |rhs: &[f64], y: &mut [f64]| {
            for i in 0..n_eq {
                let mut s = rhs[i];
                for j in 0..i {
                    s = fmadd(-r_mat[j * n_eq + i], y[j], s);
                }
                y[i] = s / r_mat[i * n_eq + i];
            }
        };

        let mut rhs = vec![0.0f64; n_eq];
        let mut y = vec![0.0f64; n_eq];
        for e in 0..n_eq {
            rhs[e] = raw.b[raw.eq[e] as usize];
        }
        solve_rt(&rhs, &mut y);
        for i in 0..n {
            for e in 0..n_eq {
                z0_c[i] = fmadd(q1[i * n_eq + e], y[e], z0_c[i]);
            }
        }
        for d in 0..p {
            for e in 0..n_eq {
                rhs[e] = raw.b_th[(raw.eq[e] as usize) * p + d];
            }
            solve_rt(&rhs, &mut y);
            for i in 0..n {
                for e in 0..n_eq {
                    z0_th[i * p + d] = fmadd(q1[i * n_eq + e], y[e], z0_th[i * p + d]);
                }
            }
        }

        // Complete orthonormal basis Q2 (n x n_red) for null(A_eq)
        let mut got = 0usize;
        let mut v = vec![0.0f64; n];
        for e_i in 0..n {
            if got >= n_red {
                break;
            }
            v.fill(0.0);
            v[e_i] = 1.0;
            for _pass in 0..2 {
                for c in 0..n_eq {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot = fmadd(q1[i * n_eq + c], v[i], dot);
                    }
                    for i in 0..n {
                        v[i] = fmadd(-dot, q1[i * n_eq + c], v[i]);
                    }
                }
                for c in 0..got {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot = fmadd(q2[i * n_red + c], v[i], dot);
                    }
                    for i in 0..n {
                        v[i] = fmadd(-dot, q2[i * n_red + c], v[i]);
                    }
                }
            }
            let mut n2 = 0.0f64;
            for i in 0..n {
                n2 = fmadd(v[i], v[i], n2);
            }
            if n2 > 1e-8 {
                let inv = 1.0 / n2.sqrt();
                for i in 0..n {
                    q2[i * n_red + got] = v[i] * inv;
                }
                got += 1;
            }
        }
        if got != n_red {
            return Err(format!("nullspace completion found {got} != n_red={n_red}"));
        }
    }

    // Step 2: H_red = Q2^T H Q2, Cholesky L_H, Linv = L_H^{-1}, T_u = Q2 * Linv^T
    let mut t_u = vec![0.0f64; n * n_red];
    let mut l_inv = vec![0.0f64; n_red * n_red];
    let mut q2_t = vec![0.0f64; n_red * n];
    for r in 0..n {
        for k in 0..n_red {
            q2_t[k * n + r] = q2[r * n_red + k];
        }
    }
    let mut z_unc_c = z0_c.clone();
    let mut z_unc_th = z0_th.clone();

    if n_red > 0 {
        let mut h_rows = vec![0.0f64; n * n];
        for r in 0..n {
            for c in 0..n {
                h_rows[r * n + c] = raw.h_sym(r, c);
            }
        }
        let mut hq2 = vec![0.0f64; n * n_red];
        for i in 0..n {
            for j in 0..n_red {
                let mut s = 0.0f64;
                for k in 0..n {
                    s = fmadd(h_rows[i * n + k], q2[k * n_red + j], s);
                }
                hq2[i * n_red + j] = s;
            }
        }
        let mut h_red = vec![0.0f64; n_red * n_red];
        for i in 0..n_red {
            for j in 0..n_red {
                let mut s = 0.0f64;
                for k in 0..n {
                    s = fmadd(q2[k * n_red + i], hq2[k * n_red + j], s);
                }
                h_red[i * n_red + j] = s;
            }
        }
        let mut lh = vec![0.0f64; n_red * n_red];
        cholesky_lower(&h_red, n_red, &mut lh)
            .map_err(|_| "Cholesky failed on reduced Hessian H_red".to_string())?;

        for col in 0..n_red {
            for i in col..n_red {
                let mut s = if i == col { 1.0 } else { 0.0 };
                for k in col..i {
                    s = fmadd(-lh[i * n_red + k], l_inv[k * n_red + col], s);
                }
                l_inv[i * n_red + col] = s / lh[i * n_red + i];
            }
        }
        for i in 0..n {
            for j in 0..n_red {
                let mut s = 0.0f64;
                for k in 0..=j {
                    s = fmadd(q2[i * n_red + k], l_inv[j * n_red + k], s);
                }
                t_u[i * n_red + j] = s;
            }
        }

        // Compute f_red = Q2^T (f + H z0_c) and f_red_th = Q2^T (F + H z0_th) with 106-bit EFT
        // so large equality offsets cancelling against f / H z0 do not lose sign or precision.
        let mut hz_c = vec![0.0f64; n];
        for r in 0..n {
            hz_c[r] = eft_affine_eval(raw.f[r], &h_rows[r * n..(r + 1) * n], &z0_c);
        }
        let mut f_red = vec![0.0f64; n_red];
        for i in 0..n_red {
            f_red[i] = eft_dot_value(&q2_t[i * n..(i + 1) * n], &hz_c);
        }
        let mut f_red_th = vec![0.0f64; n_red * p];
        let mut z0_col = vec![0.0f64; n];
        let mut hz_th = vec![0.0f64; n];
        for d in 0..p {
            for c in 0..n {
                z0_col[c] = z0_th[c * p + d];
            }
            for r in 0..n {
                hz_th[r] =
                    eft_affine_eval(raw.f_th[r * p + d], &h_rows[r * n..(r + 1) * n], &z0_col);
            }
            for i in 0..n_red {
                f_red_th[i * p + d] = eft_dot_value(&q2_t[i * n..(i + 1) * n], &hz_th);
            }
        }

        let mut us = vec![0.0f64; n_red];
        let mut us_th = vec![0.0f64; n_red * p];
        for i in 0..n_red {
            for k in 0..=i {
                us[i] = fmadd(-l_inv[i * n_red + k], f_red[k], us[i]);
                for d in 0..p {
                    us_th[i * p + d] =
                        fmadd(-l_inv[i * n_red + k], f_red_th[k * p + d], us_th[i * p + d]);
                }
            }
        }
        for i in 0..n {
            for j in 0..n_red {
                z_unc_c[i] = fmadd(t_u[i * n_red + j], us[j], z_unc_c[i]);
                for d in 0..p {
                    z_unc_th[i * p + d] =
                        fmadd(t_u[i * n_red + j], us_th[j * p + d], z_unc_th[i * p + d]);
                }
            }
        }
    }

    // Step 3: Row-L2-normalized A_u, w0, W_th (orthogonal nullspace zeroing decoupled from kappa(H),
    // and 106-bit EFT RHS shifts b - A z_unc).
    let mut a_u = vec![0.0f64; m * n_red];
    let mut w0 = vec![0.0f64; m];
    let mut w_th = vec![0.0f64; m * p];
    let mut row_norm = vec![1.0f64; m];
    let mut row_norm2_exact = vec![0.0f64; m];
    let mut max_rn = 0.0f64;
    let mut v_proj = vec![0.0f64; n_red];
    let mut z_unc_cols = vec![0.0f64; p * n];
    for d in 0..p {
        for c in 0..n {
            z_unc_cols[d * n + c] = z_unc_th[c * p + d];
        }
    }
    for i in 0..m {
        if qp.is_eq[i] {
            continue;
        }
        let a_row = &raw.a[i * n..(i + 1) * n];
        let mut a_norm2 = 0.0f64;
        for &ac in a_row {
            a_norm2 = fmadd(ac, ac, a_norm2);
        }
        let mut q2_n2 = 0.0f64;
        for k in 0..n_red {
            let vk = eft_dot_value(a_row, &q2_t[k * n..(k + 1) * n]);
            v_proj[k] = vk;
            q2_n2 = fmadd(vk, vk, q2_n2);
        }
        let (rn, n2_exact) = if n_eq > 0 && q2_n2 <= 1.0e-27 * a_norm2 {
            for j in 0..n_red {
                a_u[i * n_red + j] = 0.0;
            }
            (1.0, 0.0)
        } else {
            let mut n2 = 0.0f64;
            for j in 0..n_red {
                let s = eft_dot_value(&v_proj[..=j], &l_inv[j * n_red..=j * n_red + j]);
                a_u[i * n_red + j] = s;
                n2 = fmadd(s, s, n2);
            }
            if n2 > f64::MIN_POSITIVE {
                (n2.sqrt(), n2)
            } else {
                for j in 0..n_red {
                    a_u[i * n_red + j] = 0.0;
                }
                (1.0, 0.0)
            }
        };
        row_norm2_exact[i] = n2_exact;
        row_norm[i] = rn;
        if rn > max_rn {
            max_rn = rn;
        }
        let inv = 1.0 / rn;
        for j in 0..n_red {
            a_u[i * n_red + j] *= inv;
        }
        w0[i] = eft_affine_sub(raw.b[i], a_row, &z_unc_c) * inv;
        for d in 0..p {
            w_th[i * p + d] =
                eft_affine_sub(raw.b_th[i * p + d], a_row, &z_unc_cols[d * n..(d + 1) * n]) * inv;
        }
    }

    Ok(WhitenedLdp {
        n_red,
        a_u,
        w0,
        w_th,
        row_norm,
        row_norm2_exact,
        z_unc_c,
        z_unc_th,
        t_u,
        force_qr: max_rn > 5000.0,
    })
}

impl PackedCudaIndex {
    /// Pack an [`ExactSearchIndex`] directly into a zero-duplication Pareto-Slim host layout.
    pub fn from_index(index: &ExactSearchIndex) -> Result<Self, String> {
        let dom = index.domain();
        let (n, m, p, nr) = (dom.n, dom.m, dom.p, dom.n_regions);
        if n == 0 || p == 0 {
            return Err(format!("invalid index dimensions n={n}, p={p}"));
        }
        if n > MAX_PARETO_DIM || p > MAX_PARETO_DIM {
            return Err(format!(
                "unsupported GPU Pareto dimensions n={n}, p={p} (maximum supported: n <= {MAX_PARETO_DIM}, p <= {MAX_PARETO_DIM})"
            ));
        }
        if nr >= 0x7FFF_FFFFusize {
            return Err(format!("n_regions={nr} exceeds GPU u32 indexing limit"));
        }
        let bvh = index
            .kdop_bvh()
            .ok_or_else(|| "ExactSearchIndex has no KdopBvh for GPU Pass-2 fallback".to_string())?;
        if bvh.leaf_orig_reg.len() != nr {
            return Err(format!(
                "KdopBvh leaf_orig_reg len {} != n_regions ({nr})",
                bvh.leaf_orig_reg.len()
            ));
        }
        let max_stack_needed = bvh
            .max_depth
            .checked_mul(7)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| format!("KdopBvh max_depth={} overflow", bvh.max_depth))?;
        if max_stack_needed > MAX_PARETO_BVH_STACK_CAP {
            return Err(format!(
                "KdopBvh max_depth={} requires traversal stack {} > GPU limit {}",
                bvh.max_depth, max_stack_needed, MAX_PARETO_BVH_STACK_CAP
            ));
        }
        let k_th = dom.bth_vals.len();
        if k_th > u32::MAX as usize
            || dom.ath_inv_norm_box.len() != k_th
            || dom.ath_rows.len() != k_th.saturating_mul(p)
        {
            return Err(format!(
                "invalid domain polytope dimensions k_th={k_th}, ath_rows={}, ath_inv_norm_box={}",
                dom.ath_rows.len(),
                dom.ath_inv_norm_box.len()
            ));
        }

        // Build 1.00x orig_r -> bvh_li bijection.
        let mut orig_to_li = vec![u32::MAX; nr];
        for (li, &orig_r) in bvh.leaf_orig_reg.iter().enumerate() {
            let r = orig_r as usize;
            if r >= nr {
                return Err(format!("invalid leaf_orig_reg[{li}]={r} >= nr={nr}"));
            }
            orig_to_li[r] = li as u32;
        }

        let hot = index.hot_atlas();
        let cold = index.cold_hrep_i8();
        let audit_is_bad = index.audit_is_bad();
        let (nbr_flips, s0_hot_cap, s0_cold_cap, nbr_hot_cap, nbr_cold_cap) = index.scan_caps();

        // 1. Pass-1 SuperTree (zero-copy nodes + O(N) orig_r -> bvh_li / hot_slot remapping)
        let (
            has_super_tree,
            super_use_i16,
            p1_root,
            p1_n_nodes,
            p1_n_leaves,
            p1_max_super_depth,
            super_nodes_i16,
            super_f32_planes,
            super_f32_meta,
            super_leaves8,
            super_leaf_extra_off,
            super_leaf_hot_end,
            super_leaf_extra,
        ) = if let Some(st) = index.super_tree() {
            let mut nodes_i16_bytes = Vec::new();
            let mut f32_planes_flat = Vec::new();
            let mut f32_meta_bytes = Vec::new();
            if st.use_i16 {
                nodes_i16_bytes.reserve(st.nodes_i16.len() * 128);
                for nd in st.nodes_i16.iter() {
                    for s in 0..7 {
                        for k in 0..8 {
                            nodes_i16_bytes.extend_from_slice(&nd.hp[s][k].to_ne_bytes());
                        }
                    }
                    nodes_i16_bytes.extend_from_slice(&nd.internal_base.to_ne_bytes());
                    nodes_i16_bytes.extend_from_slice(&nd.leaf_base.to_ne_bytes());
                    nodes_i16_bytes.extend_from_slice(&nd.child_meta);
                }
            } else {
                f32_planes_flat.reserve(st.f32_planes.len() * 8);
                for pl in st.f32_planes.iter() {
                    f32_planes_flat.extend_from_slice(pl);
                }
                f32_meta_bytes.reserve(st.f32_meta.len() * 16);
                for md in st.f32_meta.iter() {
                    f32_meta_bytes.extend_from_slice(&md.internal_base.to_ne_bytes());
                    f32_meta_bytes.extend_from_slice(&md.leaf_base.to_ne_bytes());
                    f32_meta_bytes.extend_from_slice(&md.child_meta);
                }
            }

            let mut leaves8_flat = Vec::with_capacity(st.leaves8.len() * 8);
            for lf in st.leaves8.iter() {
                for &e in &lf.cand {
                    if e == u32::MAX || (e & 0x8000_0000u32) == 0 {
                        leaves8_flat.push(e);
                    } else {
                        let orig_r = (e & 0x7FFF_FFFFu32) as usize;
                        leaves8_flat.push(0x8000_0000u32 | orig_to_li[orig_r]);
                    }
                }
            }

            let mut extra_off = Vec::new();
            let mut hot_end = Vec::new();
            let mut extra_remapped = Vec::new();
            if !st.leaf_extra_off.is_empty() && st.leaf_hot_end.len() == st.leaves8.len() {
                extra_off.extend_from_slice(&st.leaf_extra_off);
                hot_end.extend_from_slice(&st.leaf_hot_end);
                extra_remapped.resize(st.leaf_extra_regs.len(), u32::MAX);
                for lid in 0..st.leaves8.len() {
                    let ex0 = st.leaf_extra_off[lid] as usize;
                    let hend = st.leaf_hot_end[lid] as usize;
                    let ex1 = st.leaf_extra_off[lid + 1] as usize;
                    for ei in ex0..hend {
                        let orig_r = st.leaf_extra_regs[ei] as usize;
                        extra_remapped[ei] = hot.orig_to_slot[orig_r];
                    }
                    for ei in hend..ex1 {
                        let orig_r = st.leaf_extra_regs[ei] as usize;
                        extra_remapped[ei] = orig_to_li[orig_r];
                    }
                }
            }

            (
                true,
                st.use_i16,
                st.root,
                checked_u32(st.num_nodes(), "p1_n_nodes")?,
                checked_u32(st.leaves8.len(), "p1_n_leaves")?,
                checked_u32(st.max_super_depth, "p1_max_super_depth")?,
                nodes_i16_bytes,
                f32_planes_flat,
                f32_meta_bytes,
                leaves8_flat,
                extra_off,
                hot_end,
                extra_remapped,
            )
        } else {
            (
                false,
                true,
                u32::MAX,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        // 2. ParetoHotAtlas (unpack L3 f32 + Warm i16/f32 into coalesced AoS + zero-copy laws)
        let k_hot = hot.k_hot;
        let k_l3 = hot.k_l3.min(k_hot);
        let k_warm = k_hot.saturating_sub(k_l3);
        let mut hot_li = Vec::with_capacity(k_hot);
        let mut hot_orig_reg = Vec::with_capacity(k_hot);
        for s in 0..k_hot {
            let r = hot.orig_reg[s];
            hot_orig_reg.push(r);
            hot_li.push(orig_to_li[r as usize]);
        }

        // L3-Hot f32 AoS `[neg_b, a_0..a_{p-1}]`
        let l3_stride_soa = (p + 1) * 8;
        let mut hot_l3_hdr = Vec::with_capacity(k_l3 * 2);
        let mut hot_l3_facets_f32 = Vec::new();
        let mut hot_n_l3_facets = 0u32;
        for s in 0..k_l3 {
            let orig_r = hot.orig_reg[s] as usize;
            let bad_bit = if audit_is_bad.get(orig_r).copied().unwrap_or(false) {
                BAD_LAW_FLAG_BIT
            } else {
                0u32
            };
            let packed = hot.l3_off_nb[s];
            let nb = (packed & 63u32) as usize;
            let b0 = (packed >> 6) as usize;
            let fac_off = hot_n_l3_facets;
            let mut nf = 0u32;
            for b in 0..nb {
                let blk = &hot.l3_hrep_f32[(b0 + b) * l3_stride_soa..(b0 + b + 1) * l3_stride_soa];
                for l in 0..8 {
                    let neg_b = blk[l];
                    let mut all_zero = true;
                    for j in 0..p {
                        if blk[(1 + j) * 8 + l] != 0.0f32 {
                            all_zero = false;
                            break;
                        }
                    }
                    if all_zero && neg_b == -1.0f32 {
                        continue;
                    }
                    hot_l3_facets_f32.push(neg_b);
                    for j in 0..p {
                        hot_l3_facets_f32.push(blk[(1 + j) * 8 + l]);
                    }
                    nf += 1;
                }
            }
            hot_l3_hdr.push(fac_off);
            hot_l3_hdr.push(nf | bad_bit);
            hot_n_l3_facets = hot_n_l3_facets
                .checked_add(nf)
                .ok_or_else(|| "hot_n_l3_facets overflow".to_string())?;
        }

        // Warm-Hot i16+f32 AoS (compact 16B facets + 32B header for p <= 6; generic for p > 6)
        let hot_warm_compact6 = p <= 6;
        let mut hot_warm_hdr6 = Vec::new();
        let mut hot_warm_facets16 = Vec::new();
        let mut hot_warm_wc_gen = Vec::new();
        let mut hot_warm_hdr_gen = Vec::new();
        let mut hot_warm_neg_b_gen = Vec::new();
        let mut hot_warm_a_i16_gen = Vec::new();
        let mut hot_n_warm_facets = 0u32;
        if k_warm > 0 {
            if hot_warm_compact6 {
                hot_warm_hdr6.reserve(k_warm * 32);
            } else {
                hot_warm_wc_gen.reserve(k_warm * p);
                hot_warm_hdr_gen.reserve(k_warm * 2);
            }
            let mut a_tmp = vec![0i16; p];
            let mut wc_tmp = vec![0.0f32; p];
            for w in 0..k_warm {
                let s = k_l3 + w;
                let orig_r = hot.orig_reg[s] as usize;
                let bad_bit = if audit_is_bad.get(orig_r).copied().unwrap_or(false) {
                    BAD_LAW_FLAG_BIT
                } else {
                    0u32
                };
                let off = (hot.warm_u32_off[w] as usize) * 16;
                let hdr_bytes = &hot.warm_blob[off..off + hot.warm_hdr_bytes];
                for j in 0..p {
                    wc_tmp[j] = f32::from_le_bytes([
                        hdr_bytes[j * 4],
                        hdr_bytes[j * 4 + 1],
                        hdr_bytes[j * 4 + 2],
                        hdr_bytes[j * 4 + 3],
                    ]);
                }
                let nb = u32::from_le_bytes([
                    hdr_bytes[p * 4],
                    hdr_bytes[p * 4 + 1],
                    hdr_bytes[p * 4 + 2],
                    hdr_bytes[p * 4 + 3],
                ]) as usize;

                let fac_off = hot_n_warm_facets;
                let mut nf = 0u32;
                let blk_base = off + hot.warm_hdr_bytes;
                for b in 0..nb {
                    let blk = &hot.warm_blob[blk_base + b * hot.warm_blk_bytes
                        ..blk_base + (b + 1) * hot.warm_blk_bytes];
                    for l in 0..8 {
                        let neg_b = f32::from_le_bytes([
                            blk[l * 4],
                            blk[l * 4 + 1],
                            blk[l * 4 + 2],
                            blk[l * 4 + 3],
                        ]);
                        let mut all_zero = true;
                        for j in 0..p {
                            let ao = 32 + j * 16 + l * 2;
                            let q = i16::from_le_bytes([blk[ao], blk[ao + 1]]);
                            a_tmp[j] = q;
                            if q != 0 {
                                all_zero = false;
                            }
                        }
                        if all_zero && neg_b == -4.0f32 {
                            continue;
                        }
                        if hot_warm_compact6 {
                            hot_warm_facets16.extend_from_slice(&neg_b.to_ne_bytes());
                            for j in 0..6 {
                                let q = if j < p { a_tmp[j] } else { 0i16 };
                                hot_warm_facets16.extend_from_slice(&q.to_ne_bytes());
                            }
                        } else {
                            hot_warm_neg_b_gen.push(neg_b);
                            hot_warm_a_i16_gen.extend_from_slice(&a_tmp);
                        }
                        nf += 1;
                    }
                }
                if hot_warm_compact6 {
                    for j in 0..6 {
                        let v = if j < p { wc_tmp[j] } else { 0.0f32 };
                        hot_warm_hdr6.extend_from_slice(&v.to_ne_bytes());
                    }
                    hot_warm_hdr6.extend_from_slice(&fac_off.to_ne_bytes());
                    hot_warm_hdr6.extend_from_slice(&(nf | bad_bit).to_ne_bytes());
                } else {
                    hot_warm_wc_gen.extend_from_slice(&wc_tmp);
                    hot_warm_hdr_gen.push(fac_off);
                    hot_warm_hdr_gen.push(nf | bad_bit);
                }
                hot_n_warm_facets = hot_n_warm_facets
                    .checked_add(nf)
                    .ok_or_else(|| "hot_n_warm_facets overflow".to_string())?;
            }
        }

        // Hot laws (direct zero-copy layout from ParetoHotAtlas / Rank1LawForest)
        let (
            hot_law_mode,
            r1_n_roots,
            r1_n_children,
            r1_child_stride,
            hot_laws_f64,
            r1_reg_meta,
            r1_root_laws_f64,
            r1_child_parent,
            r1_child_data_f64,
        ) = if let Some(ref r1) = hot.rank1 {
            (
                1u32,
                checked_u32(r1.n_roots, "r1_n_roots")?,
                checked_u32(r1.n_children, "r1_n_children")?,
                checked_u32(r1.child_stride, "r1_child_stride")?,
                Vec::new(),
                r1.reg_meta.to_vec(),
                r1.root_laws.to_vec(),
                r1.child_parent.to_vec(),
                r1.child_data.to_vec(),
            )
        } else {
            (
                0u32,
                0u32,
                0u32,
                0u32,
                hot.laws_f64.to_vec(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        // 3. ColdHrepI8 (indexed directly by BVH li; full 32-bit cold facet offsets)
        let cold_compact6 = p <= 6;
        let mut li_cold_off = vec![0u32; nr];
        let mut li_hot_or_nf = vec![0u32; nr];
        let mut cold_facets8 = Vec::new();
        let mut cold_neg_b_f16_gen = Vec::new();
        let mut cold_a_i8_gen = Vec::new();
        let mut cold_n_facets = 0u32;

        if cold.enabled {
            let mut a_tmp = vec![0i8; p];
            let mut reg_nb = Vec::with_capacity(64);
            let mut reg_a = Vec::with_capacity(64 * p);
            for (li, &orig_u32) in bvh.leaf_orig_reg.iter().enumerate() {
                let r = orig_u32 as usize;
                let hs = hot.orig_to_slot[r];
                if hs != u32::MAX {
                    li_hot_or_nf[li] = 0x8000_0000u32 | hs;
                    continue;
                }
                let mval = cold.reg_meta[r];
                if (mval & 0x8000_0000u32) != 0 {
                    li_hot_or_nf[li] = mval;
                    continue;
                }
                let nb8 = (mval & 15u32) as usize;
                let boff = (mval >> 4) as usize;
                if nb8 == 0 {
                    continue;
                }
                let fac_off = cold_n_facets;
                reg_nb.clear();
                reg_a.clear();
                let mut nf = 0u32;
                for b in 0..nb8 {
                    let blk =
                        &cold.blocks[(boff + b) * cold.blk_bytes..(boff + b + 1) * cold.blk_bytes];
                    for l in 0..8 {
                        let nb_bits = u16::from_le_bytes([blk[l * 2], blk[l * 2 + 1]]);
                        let mut all_zero = true;
                        for j in 0..p {
                            let q = blk[16 + j * 8 + l] as i8;
                            a_tmp[j] = q;
                            if q != 0 {
                                all_zero = false;
                            }
                        }
                        if b + 1 == nb8 && all_zero && nb_bits == F16_NEG_FOUR_BITS {
                            continue;
                        }
                        reg_nb.push(nb_bits);
                        reg_a.extend_from_slice(&a_tmp);
                        nf += 1;
                    }
                }
                if nf > 0 && (nf & 0x8000_0000u32) == 0 {
                    if let Some(next_total) = cold_n_facets.checked_add(nf) {
                        if cold_compact6 {
                            for fi in 0..(nf as usize) {
                                cold_facets8.extend_from_slice(&reg_nb[fi].to_ne_bytes());
                                let row = &reg_a[fi * p..(fi + 1) * p];
                                for j in 0..6 {
                                    let q = if j < p { row[j] as u8 } else { 0u8 };
                                    cold_facets8.push(q);
                                }
                            }
                        } else {
                            cold_neg_b_f16_gen.extend_from_slice(&reg_nb);
                            cold_a_i8_gen.extend_from_slice(&reg_a);
                        }
                        li_cold_off[li] = fac_off;
                        li_hot_or_nf[li] = nf;
                        cold_n_facets = next_total;
                    }
                }
            }
        } else {
            for (li, &orig_u32) in bvh.leaf_orig_reg.iter().enumerate() {
                let hs = hot.orig_to_slot[orig_u32 as usize];
                if hs != u32::MAX {
                    li_hot_or_nf[li] = 0x8000_0000u32 | hs;
                }
            }
        }

        // 4. Pass-2 KdopBvh (zero-copy arrays from ExactSearchIndex::kdop_bvh)
        let bvh_qmode = match bvh.qmode {
            BvhQuant::I16 => 0u32,
            BvhQuant::U8Cw => 1u32,
        };
        let bvh_leaf_filter = match bvh.leaf_filter {
            BvhLeafFilter::None => 0u32,
            BvhLeafFilter::I16Global => 1u32,
            BvhLeafFilter::U8Local => 2u32,
        };
        let mut bvh_leaf_meta_u8 = Vec::with_capacity(bvh.leaf_meta.len() * 4);
        for lm in bvh.leaf_meta.iter() {
            bvh_leaf_meta_u8.push(lm.start);
            bvh_leaf_meta_u8.push(lm.count);
            bvh_leaf_meta_u8.push(lm.plo_off);
            bvh_leaf_meta_u8.push(0u32);
        }

        // 5. Active Sets (reordered into BVH li order; reject k > MAX_PARETO_DEG_ACTIVE_SET upfront)
        let aset = index.active_sets();
        let check_deg_limit = index.qp_core().is_some();
        let (as_mode, leaf_mask64, leaf_mask128, leaf_as_off, leaf_as_u8, leaf_as_u32) = match &aset
            .storage
        {
            ActiveSetStorage::Mask64(v) => {
                let mut out = Vec::with_capacity(nr);
                for &orig_u32 in bvh.leaf_orig_reg.iter() {
                    out.push(v[orig_u32 as usize]);
                }
                (0u32, out, Vec::new(), Vec::new(), Vec::new(), Vec::new())
            }
            ActiveSetStorage::Mask128(v) => {
                let mut out = Vec::with_capacity(nr * 2);
                for &orig_u32 in bvh.leaf_orig_reg.iter() {
                    let r = orig_u32 as usize;
                    let pair = v[r];
                    if check_deg_limit {
                        let k = (pair[0].count_ones() + pair[1].count_ones()) as usize;
                        if k > MAX_PARETO_DEG_ACTIVE_SET {
                            return Err(format!(
                                "region {r} active set size {k} exceeds GPU certifier maximum {MAX_PARETO_DEG_ACTIVE_SET}"
                            ));
                        }
                    }
                    out.push(pair[0]);
                    out.push(pair[1]);
                }
                (1u32, Vec::new(), out, Vec::new(), Vec::new(), Vec::new())
            }
            ActiveSetStorage::PackedU8 { offsets, indices } => {
                let mut off_li = Vec::with_capacity(nr + 1);
                let mut idx_li = Vec::with_capacity(indices.len());
                for &orig_u32 in bvh.leaf_orig_reg.iter() {
                    let r = orig_u32 as usize;
                    let s = offsets[r] as usize;
                    let e = offsets[r + 1] as usize;
                    let k = e.saturating_sub(s);
                    if check_deg_limit && k > MAX_PARETO_DEG_ACTIVE_SET {
                        return Err(format!(
                            "region {r} active set size {k} exceeds GPU certifier maximum {MAX_PARETO_DEG_ACTIVE_SET}"
                        ));
                    }
                    off_li.push(checked_u32(idx_li.len(), "leaf_as_off")?);
                    idx_li.extend_from_slice(&indices[s..e]);
                }
                off_li.push(checked_u32(idx_li.len(), "leaf_as_off")?);
                (2u32, Vec::new(), Vec::new(), off_li, idx_li, Vec::new())
            }
            ActiveSetStorage::PackedU32 { offsets, indices } => {
                let mut off_li = Vec::with_capacity(nr + 1);
                let mut idx_li = Vec::with_capacity(indices.len());
                for &orig_u32 in bvh.leaf_orig_reg.iter() {
                    let r = orig_u32 as usize;
                    let s = offsets[r] as usize;
                    let e = offsets[r + 1] as usize;
                    let k = e.saturating_sub(s);
                    if check_deg_limit && k > MAX_PARETO_DEG_ACTIVE_SET {
                        return Err(format!(
                            "region {r} active set size {k} exceeds GPU certifier maximum {MAX_PARETO_DEG_ACTIVE_SET}"
                        ));
                    }
                    off_li.push(checked_u32(idx_li.len(), "leaf_as_off")?);
                    idx_li.extend_from_slice(&indices[s..e]);
                }
                off_li.push(checked_u32(idx_li.len(), "leaf_as_off")?);
                (3u32, Vec::new(), Vec::new(), off_li, Vec::new(), idx_li)
            }
        };

        // 6. SchurQpCore + Whitened LDP (or ExactHrepFallback if qp_core is None)
        let mut has_qp_core = false;
        let mut well_conditioned_ru = true;
        let mut well_conditioned_h = false;
        let mut max_ru_est = 0.0f64;
        let mut g_max_abs = 0.0f64;
        let mut g_stat_err = f64::INFINITY;
        let mut xe_stat_err = f64::INFINITY;
        let mut m_max_abs = 0.0f64;
        let mut force_qr = false;
        let mut n_eq = 0u32;
        let mut n_red = checked_u32(n, "n_red")?;
        let mut m_pad = checked_u32(
            m.checked_add(3)
                .ok_or_else(|| format!("m={m} padding overflow"))?
                & !3,
            "m_pad",
        )?;
        let mut h_f64 = Vec::new();
        let mut f0_f64 = Vec::new();
        let mut f_f64 = Vec::new();
        let mut a_f64 = Vec::new();
        let mut b0_f64 = Vec::new();
        let mut b_f64 = Vec::new();
        let mut eq = Vec::new();
        let mut is_eq = Vec::new();
        let mut m_f64 = Vec::new();
        let mut g_f64 = Vec::new();
        let mut xe0_f64 = Vec::new();
        let mut xe_f64 = Vec::new();
        let mut ru0_f64 = Vec::new();
        let mut ru_t_f64 = Vec::new();
        let mut lame0_f64 = Vec::new();
        let mut lame_f64 = Vec::new();
        let mut me_inv_ae_hinv_at = Vec::new();
        let mut a_u_f64 = Vec::new();
        let mut w0_f64 = Vec::new();
        let mut w_th_f64 = Vec::new();
        let mut row_norm_f64 = Vec::new();
        let mut z_unc_c_f64 = Vec::new();
        let mut z_unc_th_f64 = Vec::new();
        let mut t_u_f64 = Vec::new();
        let mut m_f32 = Vec::new();
        let mut ru0_f32 = Vec::new();
        let mut ru_t_f32 = Vec::new();

        if let Some(qp) = index.qp_core() {
            let ldp = build_whitened_ldp(qp)?;
            has_qp_core = true;
            well_conditioned_ru = qp.well_conditioned_ru;
            max_ru_est = qp.max_ru_est;
            g_max_abs = qp.g_max_abs;
            g_stat_err = qp.g_stat_err;
            xe_stat_err = qp.xe_stat_err;
            force_qr = ldp.force_qr;
            n_eq = checked_u32(qp.n_eq, "n_eq")?;
            n_red = checked_u32(ldp.n_red, "n_red")?;
            m_pad = checked_u32(qp.m_pad, "m_pad")?;

            h_f64 = Vec::with_capacity(n * n);
            for i in 0..n {
                for j in 0..n {
                    h_f64.push(qp.raw.h_sym(i, j));
                }
            }
            well_conditioned_h = schur_ldp_well_conditioned_h(qp, &ldp);
            f0_f64 = qp.raw.f.clone();
            f_f64 = qp.raw.f_th.clone();
            a_f64 = qp.raw.a.clone();
            b0_f64 = qp.raw.b.clone();
            b_f64 = qp.raw.b_th.clone();
            eq = qp.raw.eq.clone();
            is_eq = qp.is_eq.iter().map(|&b| i32::from(b)).collect();
            m_f64 = qp.m_mat.clone();
            {
                let mut mmax = 0.0f64;
                let m_pad_us = qp.m_pad;
                for i in 0..m {
                    for j in 0..m {
                        let v = qp.m_mat[i * m_pad_us + j].abs();
                        if !v.is_finite() {
                            mmax = f64::INFINITY;
                        } else if mmax.is_finite() && v > mmax {
                            mmax = v;
                        }
                    }
                }
                m_max_abs = mmax;
            }
            g_f64 = qp.g_mat.clone();
            xe0_f64 = qp.xe0.clone();
            xe_f64 = qp.xe.clone();
            ru0_f64 = qp.ru0.clone();
            ru_t_f64 = qp.ru_t.clone();
            lame0_f64 = qp.lame0.clone();
            lame_f64 = qp.lame.clone();
            me_inv_ae_hinv_at = qp.me_inv_ae_hinv_at.clone();
            a_u_f64 = ldp.a_u;
            w0_f64 = ldp.w0;
            w_th_f64 = ldp.w_th;
            row_norm_f64 = ldp.row_norm;
            z_unc_c_f64 = ldp.z_unc_c;
            z_unc_th_f64 = ldp.z_unc_th;
            t_u_f64 = ldp.t_u;
            if m > 0 && m <= 128 && qp.m_pad <= 128 {
                m_f32 = qp.m_mat.iter().map(|&v| v as f32).collect();
                ru0_f32 = qp.ru0.iter().map(|&v| v as f32).collect();
                ru_t_f32 = qp.ru_t.iter().map(|&v| v as f32).collect();
            }
        }

        let (
            has_exact_hrep,
            exact_hs_offsets,
            exact_a_hat_f64,
            exact_b_hat_f64,
            exact_f_z_f64,
            exact_g_z_f64,
        ) = if !has_qp_core {
            if let Some(eh) = index.exact_hrep() {
                (
                    true,
                    eh.hs_offsets.clone(),
                    eh.a_hat.clone(),
                    eh.b_hat.clone(),
                    eh.f_z.clone(),
                    eh.g_z.clone(),
                )
            } else {
                return Err(
                    "ExactSearchIndex has neither SchurQpCore nor ExactHrepFallback".to_string(),
                );
            }
        } else {
            (
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let leaf_ldlt_banach_bf16 =
            if has_qp_core && well_conditioned_ru && aset.ldlt_banach_bf16.len() == nr {
                let mut out = Vec::with_capacity(nr);
                for &orig_u32 in bvh.leaf_orig_reg.iter() {
                    out.push(aset.ldlt_banach_bf16[orig_u32 as usize]);
                }
                out
            } else {
                Vec::new()
            };

        let has_primal_laws =
            !hot_laws_f64.is_empty() || !r1_root_laws_f64.is_empty() || !exact_f_z_f64.is_empty();

        Ok(Self {
            n: checked_u32(n, "n")?,
            m: checked_u32(m, "m")?,
            p: checked_u32(p, "p")?,
            n_eq,
            n_red,
            n_pad: checked_u32(hot.n_pad, "n_pad")?,
            m_pad,
            n_regions: checked_u32(nr, "n_regions")?,
            tol_f64: index.tol(),
            max_ru_est,
            g_max_abs,
            g_stat_err,
            xe_stat_err,
            m_max_abs,
            tol_f32: index.tol() as f32,
            well_conditioned_ru,
            well_conditioned_h,
            force_qr,
            has_qp_core,
            has_exact_hrep,
            has_primal_laws,
            as_mode,
            theta_center_f64: dom.theta_center.clone(),
            theta_inv_scale_f64: dom.inv_scale.clone(),
            theta_scale_eff_f64: dom.scale_eff.clone(),
            k_th: checked_u32(k_th, "k_th")?,
            dom_lo_f64: dom.dom_lo.clone(),
            dom_hi_f64: dom.dom_hi.clone(),
            ath_rows_f64: dom.ath_rows.clone(),
            bth_vals_f64: dom.bth_vals.clone(),
            ath_inv_norm_box_f64: dom.ath_inv_norm_box.clone(),
            has_super_tree,
            super_use_i16,
            p1_root,
            p1_n_nodes,
            p1_n_leaves,
            p1_max_super_depth,
            s0_hot_cap: checked_u32(s0_hot_cap, "s0_hot_cap")?,
            s0_cold_cap: checked_u32(s0_cold_cap, "s0_cold_cap")?,
            nbr_flips: checked_u32(nbr_flips, "nbr_flips")?,
            nbr_hot_cap: checked_u32(nbr_hot_cap, "nbr_hot_cap")?,
            nbr_cold_cap: checked_u32(nbr_cold_cap, "nbr_cold_cap")?,
            super_nodes_i16,
            super_f32_planes,
            super_f32_meta,
            super_leaves8,
            super_leaf_extra_off,
            super_leaf_hot_end,
            super_leaf_extra,
            k_hot: checked_u32(k_hot, "k_hot")?,
            k_l3: checked_u32(k_l3, "k_l3")?,
            hot_n_l3_facets,
            hot_warm_compact6,
            hot_n_warm_facets,
            hot_law_mode,
            r1_n_roots,
            r1_n_children,
            r1_child_stride,
            hot_li,
            hot_orig_reg,
            hot_l3_hdr,
            hot_l3_facets_f32,
            hot_warm_hdr6,
            hot_warm_facets16,
            hot_warm_wc_gen,
            hot_warm_hdr_gen,
            hot_warm_neg_b_gen,
            hot_warm_a_i16_gen,
            hot_laws_f64,
            r1_reg_meta,
            r1_root_laws_f64,
            r1_child_parent,
            r1_child_data_f64,
            cold_enabled: cold.enabled,
            cold_chunk_shift: cold.chunk_shift,
            cold_n_chunks: checked_u32(cold.n_chunks, "cold_n_chunks")?,
            cold_n_facets,
            cold_compact6,
            li_cold_off,
            li_hot_or_nf,
            orig_to_li,
            cold_chunk_centers: cold.chunk_centers.to_vec(),
            cold_facets8,
            cold_neg_b_f16_gen,
            cold_a_i8_gen,
            bvh_k: checked_u32(bvh.k, "bvh_k")?,
            bvh_kp: checked_u32(bvh.kp, "bvh_kp")?,
            bvh_leaf_k: checked_u32(bvh.leaf_k, "bvh_leaf_k")?,
            bvh_leaf_kp: checked_u32(bvh.leaf_kp, "bvh_leaf_kp")?,
            bvh_qmode,
            bvh_leaf_filter,
            bvh_root: bvh.root,
            bvh_n_nodes: checked_u32(bvh.n_nodes, "bvh_n_nodes")?,
            bvh_node_stride: checked_u32(bvh.node_stride_bytes, "bvh_node_stride")?,
            bvh_max_depth: checked_u32(bvh.max_depth, "bvh_max_depth")?,
            bvh_n_u8_leaves: checked_u32(bvh.leaf_meta.len(), "bvh_n_u8_leaves")?,
            bvh_d_t_f64: bvh.d_t_f64.clone(),
            bvh_global_lo_pad: bvh.global_lo_pad.clone(),
            bvh_q_scale_pad: bvh.q_scale_pad.clone(),
            bvh_node_buf: bvh.node_buf.to_vec(),
            bvh_leaf_i16_bounds: bvh.leaf_i16_bounds.to_vec(),
            bvh_leaf_meta_u8,
            bvh_leaf_plo_pinv: bvh.leaf_plo_pinv.to_vec(),
            bvh_leaf_u8_bounds: bvh.leaf_u8_bounds.to_vec(),
            bvh_leaf_orig_reg: bvh.leaf_orig_reg.to_vec(),
            leaf_mask64,
            leaf_mask128,
            leaf_as_off,
            leaf_as_u8,
            leaf_as_u32,
            leaf_ldlt_banach_bf16,
            h_f64,
            f0_f64,
            f_f64,
            a_f64,
            b0_f64,
            b_f64,
            eq,
            is_eq,
            m_f64,
            g_f64,
            xe0_f64,
            xe_f64,
            ru0_f64,
            ru_t_f64,
            lame0_f64,
            lame_f64,
            me_inv_ae_hinv_at,
            a_u_f64,
            w0_f64,
            w_th_f64,
            row_norm_f64,
            z_unc_c_f64,
            z_unc_th_f64,
            t_u_f64,
            m_f32,
            ru0_f32,
            ru_t_f32,
            exact_hs_offsets,
            exact_a_hat_f64,
            exact_b_hat_f64,
            exact_f_z_f64,
            exact_g_z_f64,
        })
    }

    /// Exact device VRAM breakdown across all uploaded Pareto-Slim tiers.
    pub fn memory_report(&self) -> CudaIndexMemoryReport {
        let tree_bytes = self.super_nodes_i16.len()
            + self.super_f32_planes.len() * 4
            + self.super_f32_meta.len()
            + self.super_leaves8.len() * 4
            + self.super_leaf_extra_off.len() * 4
            + self.super_leaf_hot_end.len() * 4
            + self.super_leaf_extra.len() * 4;
        let hot_hrep_bytes = self.hot_li.len() * 4
            + self.hot_orig_reg.len() * 4
            + self.hot_l3_hdr.len() * 4
            + self.hot_l3_facets_f32.len() * 4
            + self.hot_warm_hdr6.len()
            + self.hot_warm_facets16.len()
            + self.hot_warm_wc_gen.len() * 4
            + self.hot_warm_hdr_gen.len() * 4
            + self.hot_warm_neg_b_gen.len() * 4
            + self.hot_warm_a_i16_gen.len() * 2;
        let hot_law_bytes = self.hot_laws_f64.len() * 8
            + self.r1_reg_meta.len() * 4
            + self.r1_root_laws_f64.len() * 8
            + self.r1_child_parent.len() * 4
            + self.r1_child_data_f64.len() * 8;
        let bvh_bytes = self.bvh_d_t_f64.len() * 8
            + self.bvh_global_lo_pad.len() * 8
            + self.bvh_q_scale_pad.len() * 8
            + self.bvh_node_buf.len()
            + self.bvh_leaf_i16_bounds.len() * 2
            + self.bvh_leaf_meta_u8.len() * 4
            + self.bvh_leaf_plo_pinv.len() * 4
            + self.bvh_leaf_u8_bounds.len()
            + self.bvh_leaf_orig_reg.len() * 4;
        // Device uploads pack (li_hot_or_nf, li_cold_off) -> uint2 li_meta (8 B/CR)
        // and orig_to_li -> uint2 orig_warm_meta (8 B/CR) for 1-table O(1) warm-start.
        let cold_i8_bytes = self.li_cold_off.len() * 4
            + self.li_hot_or_nf.len() * 4
            + self.orig_to_li.len() * 8
            + self.cold_chunk_centers.len() * 4
            + self.cold_facets8.len()
            + self.cold_neg_b_f16_gen.len() * 2
            + self.cold_a_i8_gen.len();
        let active_sets_bytes = self.leaf_mask64.len() * 8
            + self.leaf_mask128.len() * 8
            + self.leaf_as_off.len() * 4
            + self.leaf_as_u8.len()
            + self.leaf_as_u32.len() * 4
            + self.leaf_ldlt_banach_bf16.len() * 4;
        let qp_core_bytes = (self.h_f64.len()
            + self.f0_f64.len()
            + self.f_f64.len()
            + self.a_f64.len()
            + self.b0_f64.len()
            + self.b_f64.len()
            + self.m_f64.len()
            + self.g_f64.len()
            + self.xe0_f64.len()
            + self.xe_f64.len()
            + self.ru0_f64.len()
            + self.ru_t_f64.len()
            + self.lame0_f64.len()
            + self.lame_f64.len()
            + self.me_inv_ae_hinv_at.len()
            + self.a_u_f64.len()
            + self.w0_f64.len()
            + self.w_th_f64.len()
            + self.row_norm_f64.len()
            + self.z_unc_c_f64.len()
            + self.z_unc_th_f64.len()
            + self.t_u_f64.len()
            + self.theta_center_f64.len()
            + self.theta_inv_scale_f64.len()
            + self.dom_lo_f64.len()
            + self.dom_hi_f64.len()
            + self.ath_rows_f64.len()
            + self.bth_vals_f64.len()
            + self.ath_inv_norm_box_f64.len())
            * 8
            + (self.eq.len()
                + self.is_eq.len()
                + self.m_f32.len()
                + self.ru0_f32.len()
                + self.ru_t_f32.len())
                * 4;
        let exact_hrep_bytes = self.exact_hs_offsets.len() * 8
            + (self.exact_a_hat_f64.len()
                + self.exact_b_hat_f64.len()
                + self.exact_f_z_f64.len()
                + self.exact_g_z_f64.len())
                * 8;
        let total_vram_bytes = tree_bytes
            + hot_hrep_bytes
            + hot_law_bytes
            + bvh_bytes
            + cold_i8_bytes
            + active_sets_bytes
            + qp_core_bytes
            + exact_hrep_bytes;
        CudaIndexMemoryReport {
            tree_bytes,
            hot_hrep_bytes,
            hot_law_bytes,
            bvh_bytes,
            cold_i8_bytes,
            active_sets_bytes,
            qp_core_bytes,
            exact_hrep_bytes,
            total_vram_bytes,
        }
    }
}

/// GPU-resident Pareto-Slim + 4-stream pinned asynchronous evaluator uploaded directly from
/// [`ExactSearchIndex`].
pub struct CudaParetoTable {
    n: usize,
    m: usize,
    p: usize,
    n_regions: usize,
    vram_bytes: u64,
    report: CudaIndexMemoryReport,
    #[cfg(feature = "cuda")]
    raw: *mut ffi::EmpqpCudaParetoTableRaw,
    #[cfg(feature = "cuda")]
    exec_lock: Mutex<()>,
}

unsafe impl Send for CudaParetoTable {}
unsafe impl Sync for CudaParetoTable {}

#[cfg(feature = "cuda")]
impl Drop for CudaParetoTable {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::empqp_cuda_pareto_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl CudaParetoTable {
    /// Pack an [`ExactSearchIndex`] and upload it to CUDA device `0`.
    pub fn from_index(index: &ExactSearchIndex) -> Result<Self, CudaError> {
        Self::from_index_on_device(index, 0)
    }

    /// Pack an [`ExactSearchIndex`] and upload it to `device_id`.
    pub fn from_index_on_device(
        index: &ExactSearchIndex,
        device_id: i32,
    ) -> Result<Self, CudaError> {
        let packed = PackedCudaIndex::from_index(index).map_err(CudaError::InvalidInput)?;
        Self::from_packed_on_device(&packed, device_id)
    }

    /// Upload a pre-packed [`PackedCudaIndex`] to `device_id`.
    pub fn from_packed_on_device(
        packed: &PackedCudaIndex,
        device_id: i32,
    ) -> Result<Self, CudaError> {
        #[cfg(feature = "cuda")]
        {
            fn ptr_or_null<T>(s: &[T]) -> *const T {
                if s.is_empty() {
                    std::ptr::null()
                } else {
                    s.as_ptr()
                }
            }

            let super_n_extra = checked_u32_cuda(packed.super_leaf_extra.len(), "super_n_extra")?;
            let bvh_leaf_plo_pinv_len =
                checked_u32_cuda(packed.bvh_leaf_plo_pinv.len(), "bvh_leaf_plo_pinv_len")?;
            let leaf_as_n_idx = if packed.as_mode == 2 {
                checked_u32_cuda(packed.leaf_as_u8.len(), "leaf_as_n_idx")?
            } else {
                checked_u32_cuda(packed.leaf_as_u32.len(), "leaf_as_n_idx")?
            };
            let exact_n_hs = checked_u32_cuda(packed.exact_b_hat_f64.len(), "exact_n_hs")?;

            let host = ffi::EmpqpCudaParetoHostRaw {
                n: packed.n,
                m: packed.m,
                p: packed.p,
                n_eq: packed.n_eq,
                n_red: packed.n_red,
                n_pad: packed.n_pad,
                m_pad: packed.m_pad,
                n_regions: packed.n_regions,
                tol_f64: packed.tol_f64,
                max_ru_est: packed.max_ru_est,
                g_max_abs: packed.g_max_abs,
                g_stat_err: packed.g_stat_err,
                xe_stat_err: packed.xe_stat_err,
                m_max_abs: packed.m_max_abs,
                tol_f32: packed.tol_f32,
                well_conditioned_ru: u32::from(packed.well_conditioned_ru),
                well_conditioned_h: u32::from(packed.well_conditioned_h),
                force_qr: u32::from(packed.force_qr),
                has_qp_core: u32::from(packed.has_qp_core),
                has_exact_hrep: u32::from(packed.has_exact_hrep),
                has_primal_laws: u32::from(packed.has_primal_laws),
                as_mode: packed.as_mode,
                theta_center_f64: ptr_or_null(&packed.theta_center_f64),
                theta_inv_scale_f64: ptr_or_null(&packed.theta_inv_scale_f64),
                theta_scale_eff_f64: ptr_or_null(&packed.theta_scale_eff_f64),
                k_th: packed.k_th,
                dom_lo_f64: ptr_or_null(&packed.dom_lo_f64),
                dom_hi_f64: ptr_or_null(&packed.dom_hi_f64),
                ath_rows_f64: ptr_or_null(&packed.ath_rows_f64),
                bth_vals_f64: ptr_or_null(&packed.bth_vals_f64),
                ath_inv_norm_box_f64: ptr_or_null(&packed.ath_inv_norm_box_f64),
                has_super_tree: u32::from(packed.has_super_tree),
                super_use_i16: u32::from(packed.super_use_i16),
                p1_root: packed.p1_root,
                p1_n_nodes: packed.p1_n_nodes,
                p1_n_leaves: packed.p1_n_leaves,
                p1_max_super_depth: packed.p1_max_super_depth,
                s0_hot_cap: packed.s0_hot_cap,
                s0_cold_cap: packed.s0_cold_cap,
                nbr_flips: packed.nbr_flips,
                nbr_hot_cap: packed.nbr_hot_cap,
                nbr_cold_cap: packed.nbr_cold_cap,
                super_n_extra,
                super_nodes_i16: ptr_or_null(&packed.super_nodes_i16),
                super_f32_planes: ptr_or_null(&packed.super_f32_planes),
                super_f32_meta: ptr_or_null(&packed.super_f32_meta),
                super_leaves8: ptr_or_null(&packed.super_leaves8),
                super_leaf_extra_off: ptr_or_null(&packed.super_leaf_extra_off),
                super_leaf_hot_end: ptr_or_null(&packed.super_leaf_hot_end),
                super_leaf_extra: ptr_or_null(&packed.super_leaf_extra),
                k_hot: packed.k_hot,
                k_l3: packed.k_l3,
                hot_n_l3_facets: packed.hot_n_l3_facets,
                hot_warm_compact6: u32::from(packed.hot_warm_compact6),
                hot_n_warm_facets: packed.hot_n_warm_facets,
                hot_law_mode: packed.hot_law_mode,
                r1_n_roots: packed.r1_n_roots,
                r1_n_children: packed.r1_n_children,
                r1_child_stride: packed.r1_child_stride,
                hot_li: ptr_or_null(&packed.hot_li),
                hot_orig_reg: ptr_or_null(&packed.hot_orig_reg),
                hot_l3_hdr: ptr_or_null(&packed.hot_l3_hdr),
                hot_l3_facets_f32: ptr_or_null(&packed.hot_l3_facets_f32),
                hot_warm_hdr6: ptr_or_null(&packed.hot_warm_hdr6),
                hot_warm_facets16: ptr_or_null(&packed.hot_warm_facets16),
                hot_warm_wc_gen: ptr_or_null(&packed.hot_warm_wc_gen),
                hot_warm_hdr_gen: ptr_or_null(&packed.hot_warm_hdr_gen),
                hot_warm_neg_b_gen: ptr_or_null(&packed.hot_warm_neg_b_gen),
                hot_warm_a_i16_gen: ptr_or_null(&packed.hot_warm_a_i16_gen),
                hot_laws_f64: ptr_or_null(&packed.hot_laws_f64),
                r1_reg_meta: ptr_or_null(&packed.r1_reg_meta),
                r1_root_laws_f64: ptr_or_null(&packed.r1_root_laws_f64),
                r1_child_parent: ptr_or_null(&packed.r1_child_parent),
                r1_child_data_f64: ptr_or_null(&packed.r1_child_data_f64),
                cold_enabled: u32::from(packed.cold_enabled),
                cold_chunk_shift: packed.cold_chunk_shift,
                cold_n_chunks: packed.cold_n_chunks,
                cold_n_facets: packed.cold_n_facets,
                cold_compact6: u32::from(packed.cold_compact6),
                li_cold_off: ptr_or_null(&packed.li_cold_off),
                li_hot_or_nf: ptr_or_null(&packed.li_hot_or_nf),
                orig_to_li: ptr_or_null(&packed.orig_to_li),
                cold_chunk_centers: ptr_or_null(&packed.cold_chunk_centers),
                cold_facets8: ptr_or_null(&packed.cold_facets8),
                cold_neg_b_f16_gen: ptr_or_null(&packed.cold_neg_b_f16_gen),
                cold_a_i8_gen: ptr_or_null(&packed.cold_a_i8_gen),
                bvh_k: packed.bvh_k,
                bvh_kp: packed.bvh_kp,
                bvh_leaf_k: packed.bvh_leaf_k,
                bvh_leaf_kp: packed.bvh_leaf_kp,
                bvh_qmode: packed.bvh_qmode,
                bvh_leaf_filter: packed.bvh_leaf_filter,
                bvh_root: packed.bvh_root,
                bvh_n_nodes: packed.bvh_n_nodes,
                bvh_node_stride: packed.bvh_node_stride,
                bvh_max_depth: packed.bvh_max_depth,
                bvh_n_u8_leaves: packed.bvh_n_u8_leaves,
                bvh_leaf_plo_pinv_len,
                bvh_d_t_f64: ptr_or_null(&packed.bvh_d_t_f64),
                bvh_global_lo_pad: ptr_or_null(&packed.bvh_global_lo_pad),
                bvh_q_scale_pad: ptr_or_null(&packed.bvh_q_scale_pad),
                bvh_node_buf: ptr_or_null(&packed.bvh_node_buf),
                bvh_leaf_i16_bounds: ptr_or_null(&packed.bvh_leaf_i16_bounds),
                bvh_leaf_meta_u8: ptr_or_null(&packed.bvh_leaf_meta_u8),
                bvh_leaf_plo_pinv: ptr_or_null(&packed.bvh_leaf_plo_pinv),
                bvh_leaf_u8_bounds: ptr_or_null(&packed.bvh_leaf_u8_bounds),
                bvh_leaf_orig_reg: ptr_or_null(&packed.bvh_leaf_orig_reg),
                leaf_as_n_idx,
                leaf_mask64: ptr_or_null(&packed.leaf_mask64),
                leaf_mask128: ptr_or_null(&packed.leaf_mask128),
                leaf_as_off: ptr_or_null(&packed.leaf_as_off),
                leaf_as_u8: ptr_or_null(&packed.leaf_as_u8),
                leaf_as_u32: ptr_or_null(&packed.leaf_as_u32),
                leaf_ldlt_banach_bf16: ptr_or_null(&packed.leaf_ldlt_banach_bf16),
                h_f64: ptr_or_null(&packed.h_f64),
                f0_f64: ptr_or_null(&packed.f0_f64),
                f_f64: ptr_or_null(&packed.f_f64),
                a_f64: ptr_or_null(&packed.a_f64),
                b0_f64: ptr_or_null(&packed.b0_f64),
                b_f64: ptr_or_null(&packed.b_f64),
                eq: ptr_or_null(&packed.eq),
                is_eq: ptr_or_null(&packed.is_eq),
                m_f64: ptr_or_null(&packed.m_f64),
                g_f64: ptr_or_null(&packed.g_f64),
                xe0_f64: ptr_or_null(&packed.xe0_f64),
                xe_f64: ptr_or_null(&packed.xe_f64),
                ru0_f64: ptr_or_null(&packed.ru0_f64),
                ru_t_f64: ptr_or_null(&packed.ru_t_f64),
                lame0_f64: ptr_or_null(&packed.lame0_f64),
                lame_f64: ptr_or_null(&packed.lame_f64),
                me_inv_ae_hinv_at: ptr_or_null(&packed.me_inv_ae_hinv_at),
                a_u_f64: ptr_or_null(&packed.a_u_f64),
                w0_f64: ptr_or_null(&packed.w0_f64),
                w_th_f64: ptr_or_null(&packed.w_th_f64),
                row_norm_f64: ptr_or_null(&packed.row_norm_f64),
                z_unc_c_f64: ptr_or_null(&packed.z_unc_c_f64),
                z_unc_th_f64: ptr_or_null(&packed.z_unc_th_f64),
                t_u_f64: ptr_or_null(&packed.t_u_f64),
                m_f32: ptr_or_null(&packed.m_f32),
                ru0_f32: ptr_or_null(&packed.ru0_f32),
                ru_t_f32: ptr_or_null(&packed.ru_t_f32),
                exact_n_hs,
                exact_hs_offsets: ptr_or_null(&packed.exact_hs_offsets),
                exact_a_hat_f64: ptr_or_null(&packed.exact_a_hat_f64),
                exact_b_hat_f64: ptr_or_null(&packed.exact_b_hat_f64),
                exact_f_z_f64: ptr_or_null(&packed.exact_f_z_f64),
                exact_g_z_f64: ptr_or_null(&packed.exact_g_z_f64),
            };

            let mut raw = std::ptr::null_mut();
            check_cuda(unsafe { ffi::empqp_cuda_pareto_create(&host, device_id, &mut raw) })?;
            let vram_bytes = unsafe { ffi::empqp_cuda_pareto_vram_bytes(raw) };
            Ok(Self {
                n: packed.n as usize,
                m: packed.m as usize,
                p: packed.p as usize,
                n_regions: packed.n_regions as usize,
                vram_bytes,
                report: packed.memory_report(),
                raw,
                exec_lock: Mutex::new(()),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (packed, device_id);
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }
    #[inline]
    pub fn m(&self) -> usize {
        self.m
    }
    #[inline]
    pub fn p(&self) -> usize {
        self.p
    }
    #[inline]
    pub fn n_regions(&self) -> usize {
        self.n_regions
    }
    #[inline]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
    #[inline]
    pub fn memory_report(&self) -> CudaIndexMemoryReport {
        self.report
    }

    /// Zero-copy GPU-resident `f64` batch evaluation directly on CUDA device pointers (`0` PCIe).
    ///
    /// # Safety
    /// Non-null device pointers must reference valid CUDA allocations on the table's device with
    /// sizes `n_batch * p`, `n_batch * n`, and (if non-null) `n_batch`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_batch_device_ptr_f64(
        &self,
        d_theta: *const f64,
        n_batch: usize,
        d_z_out: *mut f64,
        d_orig_region_opt: *mut u32,
        cuda_stream: *mut c_void,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        self.eval_batch_device_warm_ptr_f64(
            d_theta,
            n_batch,
            std::ptr::null(),
            d_z_out,
            d_orig_region_opt,
            std::ptr::null_mut(),
            cuda_stream,
            record_timing,
        )
    }

    fn validate_device_ptr_args<T>(
        &self,
        n_batch: usize,
        has_prev_or_reg: bool,
        has_jac: bool,
    ) -> Result<(), CudaError> {
        if n_batch > MAX_PARETO_BATCH_SIZE {
            return Err(CudaError::InvalidInput(format!(
                "n_batch={n_batch} exceeds GPU signed-int batch limit {MAX_PARETO_BATCH_SIZE}"
            )));
        }
        let elem = std::mem::size_of::<T>();
        if n_batch
            .checked_mul(self.p)
            .and_then(|v| v.checked_mul(elem))
            .is_none()
            || n_batch
                .checked_mul(self.n)
                .and_then(|v| v.checked_mul(elem))
                .is_none()
            || (has_prev_or_reg && n_batch.checked_mul(std::mem::size_of::<u32>()).is_none())
            || (has_jac
                && n_batch
                    .checked_mul(self.n)
                    .and_then(|v| v.checked_mul(self.p))
                    .and_then(|v| v.checked_mul(elem))
                    .is_none())
        {
            return Err(CudaError::InvalidInput(
                "device batch byte size overflow".into(),
            ));
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn timing_from_raw(raw_t: ffi::EmpqpCudaParetoTimingRaw, n_batch: usize) -> CudaParetoTiming {
        let mqps = if raw_t.total_ms > 0.0 {
            (n_batch as f64) / (raw_t.total_ms * 1.0e3)
        } else {
            0.0
        };
        CudaParetoTiming {
            total_ms: raw_t.total_ms,
            mqps,
            route_ms: raw_t.route_ms,
            sort_ms: raw_t.sort_ms,
            leaf8_hot_ms: raw_t.leaf8_hot_ms,
            extra_nbr_esc_ms: raw_t.extra_nbr_esc_ms,
            p2_trav_ms: raw_t.p2_trav_ms,
            p2_cert_ms: raw_t.p2_cert_ms,
            p2_retry_ms: raw_t.p2_retry_ms,
            n_miss1: raw_t.n_miss1,
            n_esc: raw_t.n_esc,
            n_p2_miss: raw_t.n_p2_miss,
            n_p2_retry: raw_t.n_p2_retry,
            n_warm_hits: raw_t.n_warm_hits,
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_device_warm_ptr_common<T>(
        &self,
        n_batch: usize,
        has_prev_or_reg: bool,
        has_jac: bool,
        record_timing: bool,
        #[cfg(feature = "cuda")] launch: impl FnOnce(*mut ffi::EmpqpCudaParetoTimingRaw) -> i32,
        #[cfg(not(feature = "cuda"))] _launch: impl FnOnce(*mut c_void) -> i32,
    ) -> Result<CudaParetoTiming, CudaError> {
        self.validate_device_ptr_args::<T>(n_batch, has_prev_or_reg, has_jac)?;
        #[cfg(feature = "cuda")]
        {
            let _guard = self
                .exec_lock
                .lock()
                .map_err(|_| CudaError::InvalidInput("pareto exec lock poisoned".into()))?;
            let mut raw_t = ffi::EmpqpCudaParetoTimingRaw::default();
            let t_ptr = if record_timing {
                &mut raw_t as *mut ffi::EmpqpCudaParetoTimingRaw
            } else {
                std::ptr::null_mut()
            };
            check_cuda(launch(t_ptr))?;
            Ok(Self::timing_from_raw(raw_t, n_batch))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = record_timing;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    /// Zero-copy GPU-resident `f64` batch evaluation with optional O(1) warm-start `d_prev_slot_opt`
    /// (previous original region IDs) and optional analytical Jacobian `d_jac_out_opt` (`[B, n, p]`).
    ///
    /// # Safety
    /// Non-null device pointers must reference valid CUDA allocations on the table's device with
    /// matching lengths (`n_batch * p`, `n_batch`, `n_batch * n`, `n_batch`, `n_batch * n * p`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_batch_device_warm_ptr_f64(
        &self,
        d_theta: *const f64,
        n_batch: usize,
        d_prev_slot_opt: *const u32,
        d_z_out: *mut f64,
        d_orig_region_opt: *mut u32,
        d_jac_out_opt: *mut f64,
        cuda_stream: *mut c_void,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        self.eval_device_warm_ptr_common::<f64>(
            n_batch,
            !d_prev_slot_opt.is_null() || !d_orig_region_opt.is_null(),
            !d_jac_out_opt.is_null(),
            record_timing,
            |t_ptr| {
                #[cfg(feature = "cuda")]
                {
                    ffi::empqp_cuda_pareto_eval_device_warm_f64(
                        self.raw,
                        d_theta,
                        n_batch,
                        d_prev_slot_opt,
                        d_z_out,
                        d_orig_region_opt,
                        d_jac_out_opt,
                        cuda_stream,
                        t_ptr,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        d_theta,
                        d_prev_slot_opt,
                        d_z_out,
                        d_orig_region_opt,
                        d_jac_out_opt,
                        cuda_stream,
                        t_ptr,
                    );
                    0
                }
            },
        )
    }

    /// Zero-copy GPU-resident `f32`-I/O batch evaluation (exact internal FP64 certification) with
    /// optional O(1) warm-start `d_prev_slot_opt` and optional analytical Jacobian `d_jac_out_opt`.
    ///
    /// # Safety
    /// Non-null device pointers must reference valid CUDA allocations on the table's device with
    /// matching lengths (`n_batch * p`, `n_batch`, `n_batch * n`, `n_batch`, `n_batch * n * p`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_batch_device_warm_ptr_f32(
        &self,
        d_theta: *const f32,
        n_batch: usize,
        d_prev_slot_opt: *const u32,
        d_z_out: *mut f32,
        d_orig_region_opt: *mut u32,
        d_jac_out_opt: *mut f32,
        cuda_stream: *mut c_void,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        self.eval_device_warm_ptr_common::<f32>(
            n_batch,
            !d_prev_slot_opt.is_null() || !d_orig_region_opt.is_null(),
            !d_jac_out_opt.is_null(),
            record_timing,
            |t_ptr| {
                #[cfg(feature = "cuda")]
                {
                    ffi::empqp_cuda_pareto_eval_device_warm_f32(
                        self.raw,
                        d_theta,
                        n_batch,
                        d_prev_slot_opt,
                        d_z_out,
                        d_orig_region_opt,
                        d_jac_out_opt,
                        cuda_stream,
                        t_ptr,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        d_theta,
                        d_prev_slot_opt,
                        d_z_out,
                        d_orig_region_opt,
                        d_jac_out_opt,
                        cuda_stream,
                        t_ptr,
                    );
                    0
                }
            },
        )
    }

    /// Safe zero-copy GPU-resident `f64` batch evaluation on [`DeviceBuffer`]s using the default
    /// CUDA stream (`0` PCIe).
    pub fn eval_batch_device_buffers_f64(
        &self,
        d_theta: &DeviceBuffer<f64>,
        n_batch: usize,
        d_z: &mut DeviceBuffer<f64>,
        d_reg: Option<&mut DeviceBuffer<u32>>,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        self.eval_batch_device_warm_f64(d_theta, n_batch, None, d_z, d_reg, None, record_timing)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn validate_device_buffers<T: crate::CudaPod>(
        &self,
        d_theta: &DeviceBuffer<T>,
        n_batch: usize,
        d_prev_slot: Option<&DeviceBuffer<u32>>,
        d_z: &mut DeviceBuffer<T>,
        d_reg: Option<&mut DeviceBuffer<u32>>,
        d_jac: Option<&mut DeviceBuffer<T>>,
    ) -> Result<(*const u32, *mut u32, *mut T), CudaError> {
        if n_batch > MAX_PARETO_BATCH_SIZE {
            return Err(CudaError::InvalidInput(format!(
                "n_batch={n_batch} exceeds GPU signed-int batch limit {MAX_PARETO_BATCH_SIZE}"
            )));
        }
        let expected_theta = n_batch
            .checked_mul(self.p)
            .ok_or_else(|| CudaError::InvalidInput("n_batch * p overflow".into()))?;
        if d_theta.len() < expected_theta {
            return Err(CudaError::InvalidInput(format!(
                "d_theta len {} < n_batch * p ({expected_theta})",
                d_theta.len()
            )));
        }
        let expected_z = n_batch
            .checked_mul(self.n)
            .ok_or_else(|| CudaError::InvalidInput("n_batch * n overflow".into()))?;
        if d_z.len() < expected_z {
            return Err(CudaError::InvalidInput(format!(
                "d_z len {} < n_batch * n ({expected_z})",
                d_z.len()
            )));
        }
        let d_prev_ptr = match d_prev_slot {
            Some(p) if p.len() < n_batch => {
                return Err(CudaError::InvalidInput(format!(
                    "d_prev_slot len {} < n_batch ({n_batch})",
                    p.len()
                )));
            }
            Some(p) => p.as_ptr(),
            None => std::ptr::null(),
        };
        let d_reg_ptr = match d_reg {
            Some(r) if r.len() < n_batch => {
                return Err(CudaError::InvalidInput(format!(
                    "d_reg len {} < n_batch ({n_batch})",
                    r.len()
                )));
            }
            Some(r) => r.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        let d_jac_ptr = match d_jac {
            Some(j) => {
                let expected_jac = expected_z
                    .checked_mul(self.p)
                    .ok_or_else(|| CudaError::InvalidInput("n_batch * n * p overflow".into()))?;
                if j.len() < expected_jac {
                    return Err(CudaError::InvalidInput(format!(
                        "d_jac len {} < n_batch * n * p ({expected_jac})",
                        j.len()
                    )));
                }
                j.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        Ok((d_prev_ptr, d_reg_ptr, d_jac_ptr))
    }

    /// Safe zero-copy GPU-resident `f64` batch evaluation on [`DeviceBuffer`]s with optional
    /// warm-start `d_prev_slot` and optional analytical Jacobian `d_jac`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_device_warm_f64(
        &self,
        d_theta: &DeviceBuffer<f64>,
        n_batch: usize,
        d_prev_slot: Option<&DeviceBuffer<u32>>,
        d_z: &mut DeviceBuffer<f64>,
        d_reg: Option<&mut DeviceBuffer<u32>>,
        d_jac: Option<&mut DeviceBuffer<f64>>,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        let (d_prev_ptr, d_reg_ptr, d_jac_ptr) =
            self.validate_device_buffers(d_theta, n_batch, d_prev_slot, d_z, d_reg, d_jac)?;
        unsafe {
            self.eval_batch_device_warm_ptr_f64(
                d_theta.as_ptr(),
                n_batch,
                d_prev_ptr,
                d_z.as_mut_ptr(),
                d_reg_ptr,
                d_jac_ptr,
                std::ptr::null_mut(),
                record_timing,
            )
        }
    }

    /// Safe zero-copy GPU-resident `f32`-I/O batch evaluation on [`DeviceBuffer`]s with optional
    /// warm-start `d_prev_slot` and optional analytical Jacobian `d_jac`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_device_warm_f32(
        &self,
        d_theta: &DeviceBuffer<f32>,
        n_batch: usize,
        d_prev_slot: Option<&DeviceBuffer<u32>>,
        d_z: &mut DeviceBuffer<f32>,
        d_reg: Option<&mut DeviceBuffer<u32>>,
        d_jac: Option<&mut DeviceBuffer<f32>>,
        record_timing: bool,
    ) -> Result<CudaParetoTiming, CudaError> {
        let (d_prev_ptr, d_reg_ptr, d_jac_ptr) =
            self.validate_device_buffers(d_theta, n_batch, d_prev_slot, d_z, d_reg, d_jac)?;
        unsafe {
            self.eval_batch_device_warm_ptr_f32(
                d_theta.as_ptr(),
                n_batch,
                d_prev_ptr,
                d_z.as_mut_ptr(),
                d_reg_ptr,
                d_jac_ptr,
                std::ptr::null_mut(),
                record_timing,
            )
        }
    }

    /// 4-stream pinned double-buffered host-to-device-to-host evaluation returning owned output.
    pub fn eval_batch_host_f64(&self, thetas: &[f64]) -> Result<CudaBatchOutputF64, CudaError> {
        if !thetas.len().is_multiple_of(self.p) {
            return Err(CudaError::InvalidInput(format!(
                "thetas len {} is not a multiple of p={}",
                thetas.len(),
                self.p
            )));
        }
        let n_batch = thetas.len() / self.p;
        let z_len = n_batch
            .checked_mul(self.n)
            .ok_or_else(|| CudaError::InvalidInput("n_batch * n overflow".into()))?;
        let mut z = vec![0.0f64; z_len];
        let mut regions = vec![REGION_NONE; n_batch];
        let mut raw_status = vec![3u8; n_batch];
        let timing = self.eval_batch_host_f64_into(
            thetas,
            &mut z,
            Some(&mut regions),
            Some(&mut raw_status),
        )?;
        let status: Vec<EvalStatus> = raw_status.into_iter().map(status_from_u8).collect();
        Ok(CudaBatchOutputF64 {
            z,
            regions,
            status,
            jacobian: None,
            timing,
        })
    }

    /// Allocation-free 4-stream double-buffered host evaluation on pageable Rust slices.
    pub fn eval_batch_host_f64_into(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f64_common(
            thetas,
            None,
            out_z,
            out_regions,
            out_status_raw,
            None,
            false,
        )
    }

    /// Allocation-free 4-stream host `f64` evaluation with optional warm-start and Jacobian.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_host_warm_f64_into(
        &self,
        thetas: &[f64],
        prev_slots: Option<&[u32]>,
        out_z: &mut [f64],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_jac: Option<&mut [f64]>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f64_common(
            thetas,
            prev_slots,
            out_z,
            out_regions,
            out_status_raw,
            out_jac,
            false,
        )
    }

    /// Allocation-free 4-stream host `f32`-I/O evaluation with optional warm-start and Jacobian.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_host_warm_f32_io_into(
        &self,
        thetas: &[f32],
        prev_slots: Option<&[u32]>,
        out_z: &mut [f32],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_jac: Option<&mut [f32]>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f32_io_common(
            thetas,
            prev_slots,
            out_z,
            out_regions,
            out_status_raw,
            out_jac,
            false,
        )
    }

    /// Zero-memcpy 4-stream asynchronous PCIe E2E evaluation on page-locked [`PinnedHostBuffer`]s.
    pub fn eval_batch_pinned_f64_into(
        &self,
        thetas: &PinnedHostBuffer<f64>,
        out_z: &mut PinnedHostBuffer<f64>,
        out_regions: Option<&mut PinnedHostBuffer<u32>>,
        out_status_raw: Option<&mut PinnedHostBuffer<u8>>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f64_common(
            thetas.as_slice(),
            None,
            out_z.as_mut_slice(),
            out_regions.map(|b| b.as_mut_slice()),
            out_status_raw.map(|b| b.as_mut_slice()),
            None,
            true,
        )
    }

    /// Zero-memcpy 4-stream pinned `f64` evaluation with optional warm-start and Jacobian.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_pinned_warm_f64_into(
        &self,
        thetas: &PinnedHostBuffer<f64>,
        prev_slots: Option<&PinnedHostBuffer<u32>>,
        out_z: &mut PinnedHostBuffer<f64>,
        out_regions: Option<&mut PinnedHostBuffer<u32>>,
        out_status_raw: Option<&mut PinnedHostBuffer<u8>>,
        out_jac: Option<&mut PinnedHostBuffer<f64>>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f64_common(
            thetas.as_slice(),
            prev_slots.map(|b| b.as_slice()),
            out_z.as_mut_slice(),
            out_regions.map(|b| b.as_mut_slice()),
            out_status_raw.map(|b| b.as_mut_slice()),
            out_jac.map(|b| b.as_mut_slice()),
            true,
        )
    }

    /// Zero-memcpy 4-stream asynchronous PCIe E2E evaluation with FP32 I/O and exact FP64 GPU certification.
    pub fn eval_batch_pinned_f32_io_into(
        &self,
        thetas: &PinnedHostBuffer<f32>,
        out_z: &mut PinnedHostBuffer<f32>,
        out_regions: Option<&mut PinnedHostBuffer<u32>>,
        out_status_raw: Option<&mut PinnedHostBuffer<u8>>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f32_io_common(
            thetas.as_slice(),
            None,
            out_z.as_mut_slice(),
            out_regions.map(|b| b.as_mut_slice()),
            out_status_raw.map(|b| b.as_mut_slice()),
            None,
            true,
        )
    }

    /// Zero-memcpy 4-stream pinned `f32`-I/O evaluation with optional warm-start and Jacobian.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batch_pinned_warm_f32_io_into(
        &self,
        thetas: &PinnedHostBuffer<f32>,
        prev_slots: Option<&PinnedHostBuffer<u32>>,
        out_z: &mut PinnedHostBuffer<f32>,
        out_regions: Option<&mut PinnedHostBuffer<u32>>,
        out_status_raw: Option<&mut PinnedHostBuffer<u8>>,
        out_jac: Option<&mut PinnedHostBuffer<f32>>,
    ) -> Result<CudaTiming, CudaError> {
        self.eval_host_f32_io_common(
            thetas.as_slice(),
            prev_slots.map(|b| b.as_slice()),
            out_z.as_mut_slice(),
            out_regions.map(|b| b.as_mut_slice()),
            out_status_raw.map(|b| b.as_mut_slice()),
            out_jac.map(|b| b.as_mut_slice()),
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_host_typed_common<T>(
        &self,
        thetas: &[T],
        prev_slots: Option<&[u32]>,
        out_z: &mut [T],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_jac: Option<&mut [T]>,
        is_pinned: bool,
        #[cfg(feature = "cuda")] launch: impl FnOnce(
            usize,
            *const u32,
            *mut u32,
            *mut u8,
            *mut T,
            u32,
            &mut ffi::EmpqpCudaTimingRaw,
        ) -> i32,
        #[cfg(not(feature = "cuda"))] _launch: impl FnOnce(
            usize,
            *const u32,
            *mut u32,
            *mut u8,
            *mut T,
            u32,
            *mut c_void,
        ) -> i32,
    ) -> Result<CudaTiming, CudaError> {
        if !thetas.len().is_multiple_of(self.p) {
            return Err(CudaError::InvalidInput(format!(
                "thetas len {} is not a multiple of p={}",
                thetas.len(),
                self.p
            )));
        }
        let n_batch = thetas.len() / self.p;
        if n_batch > MAX_PARETO_BATCH_SIZE {
            return Err(CudaError::InvalidInput(format!(
                "n_batch={n_batch} exceeds GPU signed-int batch limit {MAX_PARETO_BATCH_SIZE}"
            )));
        }
        let expected_z = n_batch
            .checked_mul(self.n)
            .ok_or_else(|| CudaError::InvalidInput("n_batch * n overflow".into()))?;
        if out_z.len() != expected_z {
            return Err(CudaError::InvalidInput(format!(
                "out_z len {} != n_batch * n ({expected_z})",
                out_z.len()
            )));
        }
        if prev_slots.is_some_and(|ps| ps.len() != n_batch) {
            return Err(CudaError::InvalidInput("prev_slots len mismatch".into()));
        }
        if out_regions.as_ref().is_some_and(|r| r.len() != n_batch) {
            return Err(CudaError::InvalidInput("out_regions len mismatch".into()));
        }
        if out_status_raw.as_ref().is_some_and(|s| s.len() != n_batch) {
            return Err(CudaError::InvalidInput("out_status len mismatch".into()));
        }
        if let Some(ref j) = out_jac {
            let expected_jac = expected_z
                .checked_mul(self.p)
                .ok_or_else(|| CudaError::InvalidInput("n_batch * n * p overflow".into()))?;
            if j.len() != expected_jac {
                return Err(CudaError::InvalidInput("out_jac len mismatch".into()));
            }
        }
        #[cfg(feature = "cuda")]
        {
            let _guard = self
                .exec_lock
                .lock()
                .map_err(|_| CudaError::InvalidInput("pareto exec lock poisoned".into()))?;
            let mut raw_t = ffi::EmpqpCudaTimingRaw::default();
            let prev_ptr = prev_slots.map_or(std::ptr::null(), |s| s.as_ptr());
            let reg_ptr = out_regions.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let st_ptr = out_status_raw.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let jac_ptr = out_jac.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            check_cuda(launch(
                n_batch,
                prev_ptr,
                reg_ptr,
                st_ptr,
                jac_ptr,
                u32::from(is_pinned),
                &mut raw_t,
            ))?;
            Ok(CudaTiming::from_ms(
                raw_t.h2d_ms,
                raw_t.kernel_ms,
                raw_t.d2h_ms,
                raw_t.total_ms,
                n_batch,
            ))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = is_pinned;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_host_f64_common(
        &self,
        thetas: &[f64],
        prev_slots: Option<&[u32]>,
        out_z: &mut [f64],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_jac: Option<&mut [f64]>,
        is_pinned: bool,
    ) -> Result<CudaTiming, CudaError> {
        let th_ptr = thetas.as_ptr();
        let z_ptr = out_z.as_mut_ptr();
        self.eval_host_typed_common(
            thetas,
            prev_slots,
            out_z,
            out_regions,
            out_status_raw,
            out_jac,
            is_pinned,
            |n_batch, prev_ptr, reg_ptr, st_ptr, jac_ptr, pinned_u32, raw_t| {
                #[cfg(feature = "cuda")]
                unsafe {
                    ffi::empqp_cuda_pareto_eval_host_warm_f64(
                        self.raw, th_ptr, n_batch, prev_ptr, z_ptr, reg_ptr, st_ptr, jac_ptr,
                        pinned_u32, raw_t,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        th_ptr, z_ptr, n_batch, prev_ptr, reg_ptr, st_ptr, jac_ptr, pinned_u32,
                        raw_t,
                    );
                    0
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_host_f32_io_common(
        &self,
        thetas: &[f32],
        prev_slots: Option<&[u32]>,
        out_z: &mut [f32],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_jac: Option<&mut [f32]>,
        is_pinned: bool,
    ) -> Result<CudaTiming, CudaError> {
        let th_ptr = thetas.as_ptr();
        let z_ptr = out_z.as_mut_ptr();
        self.eval_host_typed_common(
            thetas,
            prev_slots,
            out_z,
            out_regions,
            out_status_raw,
            out_jac,
            is_pinned,
            |n_batch, prev_ptr, reg_ptr, st_ptr, jac_ptr, pinned_u32, raw_t| {
                #[cfg(feature = "cuda")]
                unsafe {
                    ffi::empqp_cuda_pareto_eval_host_warm_f32_io(
                        self.raw, th_ptr, n_batch, prev_ptr, z_ptr, reg_ptr, st_ptr, jac_ptr,
                        pinned_u32, raw_t,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        th_ptr, z_ptr, n_batch, prev_ptr, reg_ptr, st_ptr, jac_ptr, pinned_u32,
                        raw_t,
                    );
                    0
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::{
        ExplicitSolution, MpqpRaw, ProblemClass, SolveDiagnostics, SolveStatus,
    };
    use empqp_online::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};

    fn make_2d_box_qp() -> (MpqpRaw, ExplicitSolution) {
        // min 0.5 ||z - theta||^2 s.t. -1 <= z <= 1 on theta in [-2, 2]^2 (9 regions)
        let raw = MpqpRaw {
            n: 2,
            m: 4,
            p: 2,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![1.0, 1.0, 1.0, 1.0],
            b_th: vec![0.0; 8],
            thmin: vec![-2.0, -2.0],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };

        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut hs_off = vec![0u64];
        let mut cheb = Vec::new();
        let mut radii = Vec::new();
        let mut act_off = vec![0u64];
        let mut act_idx = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();

        let segs = [(-2.0, -1.0, -1), (-1.0, 1.0, 0), (1.0, 2.0, 1)];
        for &(x0, x1, sx) in &segs {
            for &(y0, y1, sy) in &segs {
                a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
                b_reg.extend_from_slice(&[-x0, x1, -y0, y1]);
                hs_off.push(b_reg.len() as u64);
                cheb.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
                radii.push(0.25);

                if sx == 1 {
                    act_idx.push(0u32);
                } else if sx == -1 {
                    act_idx.push(1u32);
                }
                if sy == 1 {
                    act_idx.push(2u32);
                } else if sy == -1 {
                    act_idx.push(3u32);
                }
                act_off.push(act_idx.len() as u64);

                let (fx, gx) = if sx == 0 {
                    (1.0, 0.0)
                } else {
                    (0.0, sx as f64)
                };
                let (fy, gy) = if sy == 0 {
                    (1.0, 0.0)
                } else {
                    (0.0, sy as f64)
                };
                f_z.extend_from_slice(&[fx, 0.0, 0.0, fy]);
                g_z.extend_from_slice(&[gx, gy]);
            }
        }

        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 9,
            region_halfspace_offsets: hs_off,
            a_reg,
            b_reg,
            cheb_centers: cheb,
            cheb_radii_norm: radii,
            region_flags: vec![0; 9],
            active_offsets: act_off,
            active_indices: act_idx,
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        (raw, sol)
    }

    #[test]
    fn packed_cuda_index_from_exact_search_index_cross_platform() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build index");
        let packed = crate::PackedCudaTable::from_index(&idx).expect("pack from index");
        assert_eq!(packed.n, 2);
        assert_eq!(packed.m, 4);
        assert_eq!(packed.p, 2);
        assert_eq!(packed.n_regions, 9);
        assert!(packed.has_qp_core);
        assert_eq!(packed.as_mode, 0);
        let rep = packed.memory_report();
        assert!(rep.total_vram_bytes > 0);

        // Also test without MpqpRaw (exact H-rep fallback path)
        let idx_no_raw = ExactSearchIndex::build(&sol, None, &cfg).expect("build index no raw");
        let packed_no_raw = PackedCudaIndex::from_index(&idx_no_raw).expect("pack no raw");
        assert!(!packed_no_raw.has_qp_core);
        assert!(packed_no_raw.has_exact_hrep);
    }

    #[test]
    fn cold_li_split_32bit_offset_and_dim_limit_guards() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build index");
        let packed = PackedCudaIndex::from_index(&idx).expect("pack");
        assert_eq!(packed.li_cold_off.len(), packed.n_regions as usize);
        assert_eq!(packed.li_hot_or_nf.len(), packed.n_regions as usize);
        assert_eq!(packed.orig_to_li.len(), packed.n_regions as usize);

        // Full 32-bit cold offsets well beyond 2^25 never collide with bit-31 hot flags
        // because offset and hot/count live in separate arrays.
        let big_off: u32 = (1u32 << 26) + 123_456;
        let cold_nf: u32 = 96;
        assert_eq!(cold_nf & 0x8000_0000u32, 0);
        assert!(big_off.checked_add(cold_nf).is_some());

        // Dimensions > MAX_PARETO_DIM (32) must be rejected upfront by PackedCudaIndex::from_index.
        let mut sol_big = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 33,
            m: 0,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 0],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.0; 33 * 2],
            g_z: vec![0.0; 33],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_big = ExactSearchIndex::build(&sol_big, None, &cfg).expect("build big n");
        assert!(PackedCudaIndex::from_index(&idx_big).is_err());

        sol_big.n = 2;
        sol_big.p = 33;
        sol_big.theta_center = vec![0.0; 33];
        sol_big.theta_scale = vec![1.0; 33];
        sol_big.cheb_centers = vec![0.0; 33];
        sol_big.f_z = vec![0.0; 2 * 33];
        sol_big.g_z = vec![0.0; 2];
        let idx_big_p = ExactSearchIndex::build(&sol_big, None, &cfg).expect("build big p");
        assert!(PackedCudaIndex::from_index(&idx_big_p).is_err());
    }

    #[test]
    fn test_unconstrained_m0_empty_hrep_cpu_and_gpu() {
        // Unconstrained problem (m == 0) with a single region whose H-rep has 0 halfspaces (h0 == h1)
        // and no MpqpRaw attached must hit on both CPU ExactSearchIndex and GPU CudaParetoTable.
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 0,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 0],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.5, -0.5, 0.25, 2.0],
            g_z: vec![0.1, -0.2],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build m==0 index");
        let mut ws = idx.make_workspace();

        let probes = [
            0.5,
            -0.75, // in-domain
            -1.5,
            1.25, // in-domain
            2.5,
            0.0, // out-of-domain
            f64::NAN,
            0.0, // non-finite
        ];
        let mut z_cpu = [0.0f64; 2];
        for q in 0..2 {
            let th = &probes[q * 2..(q + 1) * 2];
            let res = idx.eval_into(th, &mut z_cpu, &mut ws);
            assert_eq!(res.region_idx, Some(0), "CPU m==0 false miss at q={q}");
            let exp0 = 1.5 * th[0] - 0.5 * th[1] + 0.1;
            let exp1 = 0.25 * th[0] + 2.0 * th[1] - 0.2;
            assert!((z_cpu[0] - exp0).abs() <= 1e-12);
            assert!((z_cpu[1] - exp1).abs() <= 1e-12);
        }
        for q in 2..4 {
            let th = &probes[q * 2..(q + 1) * 2];
            let res = idx.eval_into(th, &mut z_cpu, &mut ws);
            assert_eq!(res.region_idx, None, "CPU m==0 accepted OOD/NaN at q={q}");
        }

        #[cfg(feature = "cuda")]
        {
            let gpu = CudaParetoTable::from_index(&idx).expect("upload m==0 table");
            let out = gpu.eval_batch_host_f64(&probes).expect("eval m==0");
            for q in 0..2 {
                let th = &probes[q * 2..(q + 1) * 2];
                assert_eq!(
                    out.status[q],
                    EvalStatus::HitExplicit,
                    "GPU m==0 false miss at q={q}"
                );
                assert_eq!(out.regions[q], 0);
                let exp0 = 1.5 * th[0] - 0.5 * th[1] + 0.1;
                let exp1 = 0.25 * th[0] + 2.0 * th[1] - 0.2;
                assert!((out.z[q * 2] - exp0).abs() <= 1e-12);
                assert!((out.z[q * 2 + 1] - exp1).abs() <= 1e-12);
            }
            for q in 2..4 {
                assert_eq!(out.status[q], EvalStatus::OutOfDomain);
                assert_eq!(out.regions[q], REGION_NONE);
                assert_eq!(out.z[q * 2], 0.0);
                assert_eq!(out.z[q * 2 + 1], 0.0);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_primal_degenerate_active_set_k_gt_n_red_matches_cpu() {
        // Primal-degenerate 2D QP (n = 2, n_red = 2) with 3 active constraints meeting at z* = (1, 1):
        //   c0: z0 <= 1,  c1: z1 <= 1,  c2: z0 + z1 <= 2,  c3: -z0 <= 2,  c4: -z1 <= 2
        // For theta in [1.1, 2.0]^2, z*(theta) = (1, 1) with active set {0, 1, 2} (k = 3 > n_red = 2).
        let raw = MpqpRaw {
            n: 2,
            m: 5,
            p: 2,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0, 0.0, // c0: z0 <= 1
                0.0, 1.0, // c1: z1 <= 1
                1.0, 1.0, // c2: z0 + z1 <= 2 (primal-degenerate at (1, 1)!)
                -1.0, 0.0, // c3: -z0 <= 2
                0.0, -1.0, // c4: -z1 <= 2
            ],
            b: vec![1.0, 1.0, 2.0, 2.0, 2.0],
            b_th: vec![0.0; 10],
            thmin: vec![1.1, 1.1],
            thmax: vec![2.0, 2.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 5,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![1.55, 1.55],
            theta_scale: vec![0.45, 0.45],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 4],
            a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            b_reg: vec![-1.1, 2.0, -1.1, 2.0],
            cheb_centers: vec![1.55, 1.55],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 3],
            active_indices: vec![0, 1, 2], // k = 3 > n_red = 2!
            f_z: vec![0.0, 0.0, 0.0, 0.0],
            g_z: vec![1.0, 1.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0); // force exact QP active-set certification on GPU (no hot law shortcut)
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build degen idx");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload degen idx");

        let online = empqp_online::OnlineSolver::from_raw(&raw).expect("online solver");
        let mut online_ws = empqp_online::OnlineWorkspace::new(raw.n, raw.m);

        let queries = vec![1.2, 1.8, 1.9, 1.2, 1.5, 1.5, 1.99, 1.99];
        let out = gpu.eval_batch_host_f64(&queries).expect("gpu eval degen");
        for q in 0..4 {
            let th = &queries[q * 2..(q + 1) * 2];
            let on_res = online.solve_at_into(th, &mut online_ws);
            assert_eq!(
                out.status[q],
                EvalStatus::HitExplicit,
                "GPU missed primal-degenerate k>n_red at q={q}"
            );
            assert_eq!(out.regions[q], 0);
            assert!((out.z[q * 2] - 1.0).abs() <= 1e-11);
            assert!((out.z[q * 2 + 1] - 1.0).abs() <= 1e-11);
            assert!((out.z[q * 2] - on_res.z[0]).abs() <= 1e-11);
            assert!((out.z[q * 2 + 1] - on_res.z[1]).abs() <= 1e-11);
        }

        // Also test Jacobian on the primal-degenerate vertex (dz/dtheta == 0 since vertex is fixed)
        let mut z_buf = vec![0.0f64; 8];
        let mut reg_buf = vec![REGION_NONE; 4];
        let mut jac_buf = vec![99.0f64; 16];
        gpu.eval_batch_host_warm_f64_into(
            &queries,
            None,
            &mut z_buf,
            Some(&mut reg_buf),
            None,
            Some(&mut jac_buf),
        )
        .expect("gpu degen jac");
        for q in 0..4 {
            assert_eq!(reg_buf[q], 0);
            for k in 0..4 {
                assert!(jac_buf[q * 4 + k].abs() <= 1e-11);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_rank1_forest_cycle_and_depth_rejected() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build");
        let base = PackedCudaIndex::from_index(&idx).expect("pack");

        // 1. Self-cycle in r1_child_parent: child 0 -> child 0
        let mut cyc = base.clone();
        cyc.hot_law_mode = 1;
        cyc.r1_n_roots = 1;
        cyc.r1_n_children = 1;
        cyc.r1_child_stride = cyc.p + 1 + cyc.n;
        cyc.r1_reg_meta = vec![0u32; cyc.k_hot as usize];
        cyc.r1_root_laws_f64 = vec![0.0; ((cyc.p + 1) * cyc.n_pad) as usize];
        cyc.r1_child_parent = vec![0u32]; // cycle!
        cyc.r1_child_data_f64 = vec![0.0; cyc.r1_child_stride as usize];
        assert!(CudaParetoTable::from_packed_on_device(&cyc, 0).is_err());

        // 2. Depth > 16 chain (17 children pointing to root 0)
        let mut deep = cyc.clone();
        deep.r1_n_children = 17;
        deep.r1_child_parent = (0..17u32)
            .map(|c| if c == 0 { 0x8000_0000u32 } else { c - 1 })
            .collect();
        deep.r1_reg_meta = vec![16u32; deep.k_hot as usize];
        deep.r1_child_data_f64 = vec![0.0; 17 * (deep.r1_child_stride as usize)];
        assert!(CudaParetoTable::from_packed_on_device(&deep, 0).is_err());

        // 3. Out-of-bounds root index
        let mut oob = cyc;
        oob.r1_child_parent = vec![0x8000_0000u32 | 5u32]; // >= r1_n_roots (1)
        assert!(CudaParetoTable::from_packed_on_device(&oob, 0).is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_warm_start_and_jacobian_f64_and_f32() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload");

        // Build a smooth trajectory with repeated region stays + transitions + OOD
        let mut thetas = Vec::new();
        let mut prev_slots = Vec::new();
        let mut expected_z = Vec::new();
        let mut expected_jac = Vec::new();

        // Cold first query + smooth trajectory steps
        let pts: [(f64, f64); 8] = [
            (0.2, -0.3),
            (0.25, -0.28),
            (0.30, -0.25),
            (1.4, 0.2),
            (1.45, 0.25),
            (-1.5, -1.6),
            (-1.45, -1.55),
            (2.5, 0.0), // OOD
        ];
        for &(x, y) in &pts {
            thetas.push(x);
            thetas.push(y);
            if x.abs() <= 2.0 && y.abs() <= 2.0 {
                expected_z.push(x.clamp(-1.0, 1.0));
                expected_z.push(y.clamp(-1.0, 1.0));
                let dfx = if x.abs() < 1.0 { 1.0 } else { 0.0 };
                let dfy = if y.abs() < 1.0 { 1.0 } else { 0.0 };
                expected_jac.extend_from_slice(&[dfx, 0.0, 0.0, dfy]);
            } else {
                expected_z.extend_from_slice(&[0.0, 0.0]);
                expected_jac.extend_from_slice(&[0.0; 4]);
            }
        }
        let nq = pts.len();

        // First run cold to get ground-truth regions
        let cold = gpu.eval_batch_host_f64(&thetas).expect("cold eval");
        prev_slots.push(REGION_NONE);
        for q in 1..nq {
            prev_slots.push(cold.regions[q - 1]);
        }

        // Device FP64 warm-start + Jacobian
        let d_th = DeviceBuffer::from_slice(&thetas).expect("d_th");
        let d_prev = DeviceBuffer::from_slice(&prev_slots).expect("d_prev");
        let mut d_z = DeviceBuffer::<f64>::alloc(nq * 2).expect("d_z");
        let mut d_reg = DeviceBuffer::<u32>::alloc(nq).expect("d_reg");
        let mut d_jac = DeviceBuffer::<f64>::alloc(nq * 4).expect("d_jac");
        let t64 = gpu
            .eval_batch_device_warm_f64(
                &d_th,
                nq,
                Some(&d_prev),
                &mut d_z,
                Some(&mut d_reg),
                Some(&mut d_jac),
                true,
            )
            .expect("warm f64");
        assert!(
            t64.n_warm_hits >= 4,
            "expected warm hits >= 4, got {}",
            t64.n_warm_hits
        );
        let z64 = d_z.to_vec().expect("z64");
        let r64 = d_reg.to_vec().expect("r64");
        let j64 = d_jac.to_vec().expect("j64");
        for q in 0..nq {
            assert_eq!(r64[q], cold.regions[q]);
            for i in 0..2 {
                assert!((z64[q * 2 + i] - expected_z[q * 2 + i]).abs() <= 1e-11);
            }
            for i in 0..4 {
                assert!((j64[q * 4 + i] - expected_jac[q * 4 + i]).abs() <= 1e-11);
            }
        }

        // Device FP32-I/O warm-start + Jacobian
        let thetas_f32: Vec<f32> = thetas.iter().map(|&v| v as f32).collect();
        let d_th32 = DeviceBuffer::from_slice(&thetas_f32).expect("d_th32");
        let mut d_z32 = DeviceBuffer::<f32>::alloc(nq * 2).expect("d_z32");
        let mut d_reg32 = DeviceBuffer::<u32>::alloc(nq).expect("d_reg32");
        let mut d_jac32 = DeviceBuffer::<f32>::alloc(nq * 4).expect("d_jac32");
        let t32 = gpu
            .eval_batch_device_warm_f32(
                &d_th32,
                nq,
                Some(&d_prev),
                &mut d_z32,
                Some(&mut d_reg32),
                Some(&mut d_jac32),
                true,
            )
            .expect("warm f32");
        assert!(t32.n_warm_hits >= 4);
        let z32 = d_z32.to_vec().expect("z32");
        let j32 = d_jac32.to_vec().expect("j32");
        for q in 0..nq {
            for i in 0..2 {
                assert!((z32[q * 2 + i] as f64 - expected_z[q * 2 + i]).abs() <= 1e-5);
            }
            for i in 0..4 {
                assert!((j32[q * 4 + i] as f64 - expected_jac[q * 4 + i]).abs() <= 1e-5);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_pareto_table_matches_exact_search_index_on_gpu() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build index");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload pareto table");

        let mut thetas = Vec::new();
        for ix in 0..25 {
            for iy in 0..25 {
                let x = -1.95 + 3.90 * (ix as f64) / 24.0;
                let y = -1.95 + 3.90 * (iy as f64) / 24.0;
                thetas.push(x);
                thetas.push(y);
            }
        }
        let nq = thetas.len() / 2;
        let out = gpu.eval_batch_host_f64(&thetas).expect("gpu eval");
        assert_eq!(out.z.len(), nq * 2);
        for q in 0..nq {
            let x = thetas[q * 2];
            let y = thetas[q * 2 + 1];
            let exp_x = x.clamp(-1.0, 1.0);
            let exp_y = y.clamp(-1.0, 1.0);
            assert_eq!(out.status[q], EvalStatus::HitExplicit, "miss at q={q}");
            assert!(
                (out.z[q * 2] - exp_x).abs() <= 1e-11 && (out.z[q * 2 + 1] - exp_y).abs() <= 1e-11,
                "z mismatch at q={q}: got ({}, {}), expected ({exp_x}, {exp_y})",
                out.z[q * 2],
                out.z[q * 2 + 1]
            );
        }

        // Also test without MpqpRaw (ExactHrepFallback GPU path)
        let idx_no_raw = ExactSearchIndex::build(&sol, None, &cfg).expect("build index no raw");
        let gpu_no_raw = CudaParetoTable::from_index(&idx_no_raw).expect("upload no raw");
        let out2 = gpu_no_raw
            .eval_batch_host_f64(&thetas)
            .expect("eval no raw");
        for q in 0..nq {
            let x = thetas[q * 2];
            let y = thetas[q * 2 + 1];
            assert_eq!(out2.status[q], EvalStatus::HitExplicit);
            assert!((out2.z[q * 2] - x.clamp(-1.0, 1.0)).abs() <= 1e-11);
            assert!((out2.z[q * 2 + 1] - y.clamp(-1.0, 1.0)).abs() <= 1e-11);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_borderline_5e7_miss_and_zeroed_z() {
        // Borderline gap test: two regions separated by an in-domain gap of 2e-6 on [-2, 2]^2
        // (normalized violation 5e-7 > tol = 1e-8, but <= 1e-6). Querying the gap (0.0, 0.0)
        // reaches `k_s5_p2_retry_exact` on `ExactHrepFallback` and MUST return Miss with
        // strictly zeroed `z` (overwriting stale prior-batch VRAM sentinel values).
        let gap = 1.0e-6f64;
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0,
                1.0, // R0: x in [-2, -1e-6], y in [-2, 2]
                -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R1: x in [+1e-6, 2], y in [-2, 2]
            ],
            b_reg: vec![2.0, -gap, 2.0, 2.0, -gap, 2.0, 2.0, 2.0],
            cheb_centers: vec![-1.0, 0.0, 1.0, 0.0],
            cheb_radii_norm: vec![0.4, 0.4],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            g_z: vec![0.0, 0.0, 0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.tol = 1.0e-8;
        cfg.hot_k = Some(0); // force Pass-2 ExactHrepFallback retry path
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build gap index");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload gap index");

        // Queries: [0] in-domain 5e-7 gap miss, [1] valid hit in R0, [2] OOD 5e-7 outside box
        let queries = vec![0.0, 0.0, -1.0, 0.5, 2.0 + 1.0e-6, 0.0];
        let d_th = crate::DeviceBuffer::from_slice(&queries).expect("d_th");
        // Pre-fill VRAM output with non-zero sentinel to verify zeroing on Miss/OOD.
        let mut d_z = crate::DeviceBuffer::from_slice(&[777.0f64; 6]).expect("d_z");
        let mut d_reg = crate::DeviceBuffer::from_slice(&[42u32; 3]).expect("d_reg");
        unsafe {
            gpu.eval_batch_device_ptr_f64(
                d_th.as_ptr(),
                3,
                d_z.as_mut_ptr(),
                d_reg.as_mut_ptr(),
                std::ptr::null_mut(),
                false,
            )
            .expect("eval gap");
        }
        let z = d_z.to_vec().expect("d2h z");
        let reg = d_reg.to_vec().expect("d2h reg");

        assert_eq!(reg[0], REGION_NONE, "5e-7 gap falsely accepted!");
        assert_eq!(z[0], 0.0, "stale z[0] leaked on gap miss");
        assert_eq!(z[1], 0.0, "stale z[1] leaked on gap miss");

        assert_eq!(reg[1], 0, "valid interior R0 missed");
        assert!((z[2] - (-1.0)).abs() <= 1e-12 && (z[3] - 0.5).abs() <= 1e-12);

        assert_eq!(reg[2], REGION_NONE, "5e-7 OOD falsely accepted!");
        assert_eq!(z[4], 0.0, "stale z[4] leaked on OOD miss");
        assert_eq!(z[5], 0.0, "stale z[5] leaked on OOD miss");

        // Also verify nr == 0 table zeros stale VRAM cleanly.
        let sol_empty = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 0,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 0,
            region_halfspace_offsets: vec![0],
            a_reg: Vec::new(),
            b_reg: Vec::new(),
            cheb_centers: Vec::new(),
            cheb_radii_norm: Vec::new(),
            region_flags: Vec::new(),
            active_offsets: vec![0],
            active_indices: Vec::new(),
            f_z: Vec::new(),
            g_z: Vec::new(),
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_empty = ExactSearchIndex::build(&sol_empty, None, &cfg).expect("build empty");
        let gpu_empty = CudaParetoTable::from_index(&idx_empty).expect("upload empty");
        let mut d_z_e = crate::DeviceBuffer::from_slice(&[999.0f64; 6]).expect("d_z_e");
        let mut d_r_e = crate::DeviceBuffer::from_slice(&[7u32; 3]).expect("d_r_e");
        unsafe {
            gpu_empty
                .eval_batch_device_ptr_f64(
                    d_th.as_ptr(),
                    3,
                    d_z_e.as_mut_ptr(),
                    d_r_e.as_mut_ptr(),
                    std::ptr::null_mut(),
                    false,
                )
                .expect("eval empty");
        }
        let z_e = d_z_e.to_vec().expect("d2h z_e");
        let r_e = d_r_e.to_vec().expect("d2h r_e");
        assert!(r_e.iter().all(|&r| r == REGION_NONE));
        assert!(z_e.iter().all(|&v| v == 0.0));

        // Also verify ExactHrepFallback without primal laws fails closed (miss + zeroed z).
        let mut packed_no_laws = PackedCudaIndex::from_index(&idx).expect("pack gap");
        packed_no_laws.exact_f_z_f64.clear();
        packed_no_laws.exact_g_z_f64.clear();
        let gpu_nl =
            CudaParetoTable::from_packed_on_device(&packed_no_laws, 0).expect("upload no laws");
        let mut d_z_nl = crate::DeviceBuffer::from_slice(&[888.0f64; 6]).expect("d_z_nl");
        let mut d_r_nl = crate::DeviceBuffer::from_slice(&[3u32; 3]).expect("d_r_nl");
        unsafe {
            gpu_nl
                .eval_batch_device_ptr_f64(
                    d_th.as_ptr(),
                    3,
                    d_z_nl.as_mut_ptr(),
                    d_r_nl.as_mut_ptr(),
                    std::ptr::null_mut(),
                    false,
                )
                .expect("eval no laws");
        }
        let z_nl = d_z_nl.to_vec().expect("d2h z_nl");
        let r_nl = d_r_nl.to_vec().expect("d2h r_nl");
        assert!(r_nl.iter().all(|&r| r == REGION_NONE));
        assert!(z_nl.iter().all(|&v| v == 0.0));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_nan_inf_fail_closed_zeroed_z() {
        // NaN / ±Inf / f32-overflow queries must fail closed as OutOfDomain with zeroed z.
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx_qp = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build qp");
        let idx_hr = ExactSearchIndex::build(&sol, None, &cfg).expect("build hr");
        let gpu_qp = CudaParetoTable::from_index(&idx_qp).expect("upload qp");
        let gpu_hr = CudaParetoTable::from_index(&idx_hr).expect("upload hr");

        let bad_q = vec![
            f64::NAN,
            0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            1.0e40,
            1.0e40,
            0.25,
            -0.25,
        ];
        let d_th = crate::DeviceBuffer::from_slice(&bad_q).expect("d_th");
        for gpu in [&gpu_qp, &gpu_hr] {
            let mut d_z = crate::DeviceBuffer::from_slice(&[-555.0f64; 10]).expect("d_z");
            let mut d_reg = crate::DeviceBuffer::from_slice(&[9u32; 5]).expect("d_reg");
            unsafe {
                gpu.eval_batch_device_ptr_f64(
                    d_th.as_ptr(),
                    5,
                    d_z.as_mut_ptr(),
                    d_reg.as_mut_ptr(),
                    std::ptr::null_mut(),
                    false,
                )
                .expect("eval bad_q");
            }
            let z = d_z.to_vec().expect("d2h z");
            let reg = d_reg.to_vec().expect("d2h reg");
            for q in 0..4 {
                assert_eq!(reg[q], REGION_NONE, "non-finite query {q} accepted!");
                assert_eq!(z[q * 2], 0.0, "non-zero z on non-finite query {q}");
                assert_eq!(z[q * 2 + 1], 0.0, "non-zero z on non-finite query {q}");
            }
            assert_ne!(reg[4], REGION_NONE, "valid query missed");
            assert!((z[8] - 0.25).abs() <= 1e-12 && (z[9] - (-0.25)).abs() <= 1e-12);

            let out = gpu.eval_batch_host_f64(&bad_q).expect("host eval bad_q");
            for q in 0..4 {
                assert_eq!(out.status[q], EvalStatus::OutOfDomain);
                assert_eq!(out.regions[q], REGION_NONE);
                assert_eq!(out.z[q * 2], 0.0);
                assert_eq!(out.z[q * 2 + 1], 0.0);
            }
            assert_eq!(out.status[4], EvalStatus::HitExplicit);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_u8cw_u8local_narrow_leaf_no_false_miss() {
        // Narrow U8Cw + U8Local leaf with span ~ 2e-6 near x = 0.500001 must hit 100%
        // without f64 -> f32 cancellation loss.
        let lo0 = 0.500_000_0f64;
        let mid = 0.500_001_0f64;
        let hi1 = 0.500_002_0f64;
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-9,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 2,
            region_halfspace_offsets: vec![0, 4, 8],
            a_reg: vec![
                -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R0: x in [0.500000, 0.500001]
                -1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, // R1: x in [0.500001, 0.500002]
            ],
            b_reg: vec![-lo0, mid, 1.0, 1.0, -mid, hi1, 1.0, 1.0],
            cheb_centers: vec![0.5 * (lo0 + mid), 0.0, 0.5 * (mid + hi1), 0.0],
            cheb_radii_norm: vec![5.0e-7, 5.0e-7],
            region_flags: vec![0, 0],
            active_offsets: vec![0, 0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0],
            g_z: vec![0.0, 0.0, -0.5, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.bvh_quant = Some(BvhQuant::U8Cw);
        cfg.bvh_leaf_filter = Some(BvhLeafFilter::U8Local);
        cfg.kdop_k = 16;
        cfg.hot_k = Some(0); // force every query through Pass-2 U8Cw/U8Local BVH!
        cfg.tol = 1.0e-9;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, None, &cfg).expect("build u8 narrow");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload u8 narrow");

        let probes = vec![
            lo0 + 1.0e-8,
            0.1,
            mid - 1.0e-8,
            -0.3,
            mid + 1.0e-8,
            0.4,
            hi1 - 1.0e-8,
            -0.7,
        ];
        let out = gpu.eval_batch_host_f64(&probes).expect("eval u8 narrow");
        let want_reg = [0u32, 0u32, 1u32, 1u32];
        for q in 0..4 {
            assert_eq!(
                out.status[q],
                EvalStatus::HitExplicit,
                "U8Cw/U8Local false miss at probe {q} (x={})",
                probes[q * 2]
            );
            assert_eq!(out.regions[q], want_reg[q]);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_box_and_polyhedral_ood_matches_cpu() {
        // Both box OOD (2.0005, 0.0) and polyhedral A_th theta <= b_th OOD (x + y <= 1.2)
        // must return OutOfDomain/Miss with zeroed z, matching CPU ExactSearchIndex 100%, across
        // BOTH direct-BVH (nr=9) and SuperTree (nr=100) pipelines.
        let (mut raw, sol) = make_2d_box_qp();
        raw.k_th = 1;
        raw.ath = vec![1.0, 1.0];
        raw.bth = vec![1.2];

        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build poly dom");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload poly dom");

        let pts = vec![
            2.0005, 0.0, // box OOD
            -2.0005, 0.0, // box OOD
            0.8, 0.8, // in box [-2,2]^2 AND inside a CR, but violates x + y <= 1.2!
            0.5, 0.5, // strictly in box and polyhedral domain (x + y = 1.0 <= 1.2)
            -1.5, -1.5, // strictly in box and polyhedral domain (x + y = -3.0 <= 1.2)
        ];
        let mut ws = idx.make_workspace();
        let out = gpu.eval_batch_host_f64(&pts).expect("gpu eval poly dom");
        let mut z_cpu = [0.0f64; 2];
        for q in 0..5 {
            let th = &pts[q * 2..(q + 1) * 2];
            let cpu_res = idx.eval_into(th, &mut z_cpu, &mut ws);
            match cpu_res.region_idx {
                Some(r) => {
                    assert_eq!(out.status[q], EvalStatus::HitExplicit, "miss at q={q}");
                    assert_eq!(out.regions[q], r as u32);
                    assert!((out.z[q * 2] - z_cpu[0]).abs() <= 1e-11);
                    assert!((out.z[q * 2 + 1] - z_cpu[1]).abs() <= 1e-11);
                }
                None => {
                    assert_eq!(
                        out.status[q],
                        EvalStatus::OutOfDomain,
                        "GPU accepted OOD query q={q} ({th:?})!"
                    );
                    assert_eq!(out.regions[q], REGION_NONE);
                    assert_eq!(out.z[q * 2], 0.0);
                    assert_eq!(out.z[q * 2 + 1], 0.0);
                }
            }
        }

        // Also exercise SuperTree path (nr = 100 > 64) with box + polyhedral OOD!
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut hs_off = vec![0u64];
        let mut cheb = Vec::new();
        let mut radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let w = 0.4f64; // 10x10 grid on [-2, 2]^2
        for ix in 0..10 {
            for iy in 0..10 {
                let x0 = -2.0 + (ix as f64) * w;
                let x1 = x0 + w;
                let y0 = -2.0 + (iy as f64) * w;
                let y1 = y0 + w;
                a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
                b_reg.extend_from_slice(&[-x0, x1, -y0, y1]);
                hs_off.push(b_reg.len() as u64);
                cheb.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
                radii.push(0.1);
                f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                g_z.extend_from_slice(&[0.0, 0.0]);
            }
        }
        let sol100 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 100,
            region_halfspace_offsets: hs_off,
            a_reg,
            b_reg,
            cheb_centers: cheb,
            cheb_radii_norm: radii,
            region_flags: vec![0; 100],
            active_offsets: vec![0; 101],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg100 = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg100.n_offline_probes = 4096;
        cfg100.threads = 1;
        let idx100 = ExactSearchIndex::build(&sol100, None, &cfg100).expect("build 100");
        assert!(
            idx100.super_tree().is_some(),
            "expected SuperTree on nr=100"
        );
        let mut packed100 = PackedCudaIndex::from_index(&idx100).expect("pack 100");
        // Attach polyhedral domain cut x + y <= 1.2 directly onto packed100 to test SuperTree Stage-1!
        packed100.k_th = 1;
        packed100.ath_rows_f64 = vec![1.0, 1.0];
        packed100.bth_vals_f64 = vec![1.2];
        packed100.ath_inv_norm_box_f64 = vec![1.0 / (2.0 * (2.0f64).sqrt())];
        let gpu100 = CudaParetoTable::from_packed_on_device(&packed100, 0).expect("upload 100");
        let out100 = gpu100.eval_batch_host_f64(&pts).expect("eval 100");
        assert_eq!(out100.status[0], EvalStatus::OutOfDomain);
        assert_eq!(out100.status[1], EvalStatus::OutOfDomain);
        assert_eq!(out100.status[2], EvalStatus::OutOfDomain);
        assert_eq!(out100.z[4], 0.0);
        assert_eq!(out100.z[5], 0.0);
        assert_eq!(out100.status[3], EvalStatus::HitExplicit);
        assert_eq!(out100.status[4], EvalStatus::HitExplicit);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_malformed_c_abi_dimensions_rejected() {
        // Malformed PackedCudaIndex / C-ABI dimensions must fail cleanly.
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build");
        let base = PackedCudaIndex::from_index(&idx).expect("pack");

        // 1. n_eq > n
        let mut bad = base.clone();
        bad.n_eq = bad.n + 1;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 2. n_red != n - n_eq
        let mut bad = base.clone();
        bad.n_red = bad.n + 1;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 3. Invalid bvh_kp (not in {8, 16, 32, 48, 64})
        let mut bad = base.clone();
        bad.bvh_kp = 12;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 4. bvh_leaf_kp > bvh_kp
        let mut bad = base.clone();
        bad.bvh_leaf_kp = bad.bvh_kp + 8;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 5. k_l3 > k_hot
        let mut bad = base.clone();
        bad.k_l3 = bad.k_hot + 1;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 6. hot_warm_compact6 == true with p > 6
        let mut bad = base.clone();
        bad.p = 8;
        bad.hot_warm_compact6 = true;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 7. bvh_max_depth exceeding GPU stack limit (7 * depth + 1 > 256 => depth > 36)
        let mut bad = base.clone();
        bad.bvh_max_depth = 37;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 8. count > 0 with null pointer (empty Vec while n_regions > 0)
        let mut bad = base.clone();
        bad.bvh_leaf_orig_reg.clear();
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 9. Invalid cold_chunk_shift >= 32 and out-of-range cold_n_chunks rejected
        let mut bad = base.clone();
        bad.cold_chunk_shift = 32;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        let mut bad = base.clone();
        bad.cold_enabled = true;
        bad.cold_chunk_shift = 0;
        bad.cold_n_chunks = bad.n_regions - 1;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 10. SuperTree with active root but zero nodes or leaves rejected
        let mut bad = base.clone();
        bad.has_super_tree = true;
        bad.p1_root = 0;
        bad.p1_n_nodes = 0;
        bad.p1_n_leaves = 1;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        let mut bad = base.clone();
        bad.has_super_tree = true;
        bad.p1_root = 0;
        bad.p1_n_nodes = 1;
        bad.p1_n_leaves = 0;
        assert!(CudaParetoTable::from_packed_on_device(&bad, 0).is_err());

        // 11. n_batch > MAX_PARETO_BATCH_SIZE in eval_batch_device_ptr_f64
        let gpu = CudaParetoTable::from_packed_on_device(&base, 0).expect("valid upload");
        let res = unsafe {
            gpu.eval_batch_device_ptr_f64(
                std::ptr::null(),
                MAX_PARETO_BATCH_SIZE + 1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                false,
            )
        };
        assert!(res.is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_duplicate_collinear_nnls_and_neq_eq_n_active_ineq() {
        // Test 1: Duplicate & near-collinear primal-degenerate constraints forcing Step 2b NNLS.
        // min 0.5 ||z - theta||^2 s.t.
        //   c0:  z0 <= 0                       (normal (1, 0))
        //   c1:  z0 <= 0                       (exact duplicate of c0)
        //   c2:  z0 + 1e-13 * z1 <= 0          (near-collinear with c0 -> !full_rank in QR)
        //   c3:  0.6 * z0 + 0.8 * z1 <= 0      (normal (0.6, 0.8))
        //   c4:  0.6 * z0 + (0.8 + 1e-13) * z1 <= 0 (near-collinear with c3)
        //   c5: -0.6 * z0 + 0.8 * z1 <= 0      (normal (-0.6, 0.8))
        //   c6: -z0 <= 5, c7: -z1 <= 5
        // For theta = (-0.1, 1.0) and (0.0, 1.0): z* = (0, 0) lies in positive cone of {c3, c5},
        // whereas pivoted QR Step 1 picks {c0, c3} whose basis dual has mu_0 < 0 (Step 2a fails),
        // forcing Step 2b Lawson-Hanson NNLS across duplicate/collinear active set {0..5}!
        let raw_nnls = MpqpRaw {
            n: 2,
            m: 8,
            p: 2,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0,
                0.0, // c0
                1.0,
                0.0, // c1 (exact duplicate)
                1.0,
                1.0e-13, // c2 (near-collinear)
                0.6,
                0.8, // c3
                0.6,
                0.8 + 1.0e-13, // c4 (near-collinear)
                -0.6,
                0.8, // c5
                -1.0,
                0.0, // c6
                0.0,
                -1.0, // c7
            ],
            b: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0],
            b_th: vec![0.0; 16],
            thmin: vec![-0.4, 0.6],
            thmax: vec![0.4, 1.4],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_nnls = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 8,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 1.0],
            theta_scale: vec![0.4, 0.4],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 4],
            a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            b_reg: vec![0.4, 0.4, -0.6, 1.4],
            cheb_centers: vec![0.0, 1.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 6],
            active_indices: vec![0, 1, 2, 3, 4, 5],
            f_z: vec![0.0; 4],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx_nnls =
            ExactSearchIndex::build(&sol_nnls, Some(&raw_nnls), &cfg).expect("build nnls");
        let gpu_nnls = CudaParetoTable::from_index(&idx_nnls).expect("upload nnls");

        let q_nnls = vec![-0.1, 1.0, 0.0, 1.0, -0.35, 1.2, 0.25, 0.9];
        let out_nnls = gpu_nnls.eval_batch_host_f64(&q_nnls).expect("eval nnls");
        for q in 0..4 {
            assert_eq!(
                out_nnls.status[q],
                EvalStatus::HitExplicit,
                "collinear/duplicate NNLS missed at q={q}"
            );
            assert_eq!(out_nnls.regions[q], 0);
            assert!(out_nnls.z[q * 2].abs() <= 1e-11);
            assert!(out_nnls.z[q * 2 + 1].abs() <= 1e-11);
        }

        // Test 2: n_eq == n (n_red == 0) with boundary-active inequality (k = 1 >= 1).
        // Equalities: z0 = theta0, z1 = theta1 (n_eq = 2 == n = 2, n_red = 0).
        // Inequality c2: z0 + z1 <= theta0 + theta1 (active identically on the equality manifold!).
        let raw_eq = MpqpRaw {
            n: 2,
            m: 3,
            p: 2,
            n_eq: 2,
            k_th: 0,
            flags: 0,
            h: vec![2.0, 0.2, 0.2, 1.5],
            f: vec![0.1, -0.2],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![
                1.0, 0.0, // eq 0: z0 = theta0
                0.0, 1.0, // eq 1: z1 = theta1
                1.0, 1.0, // ineq 2: z0 + z1 <= theta0 + theta1 (active everywhere!)
            ],
            b: vec![0.0, 0.0, 0.0],
            b_th: vec![
                1.0, 0.0, // eq 0 rhs
                0.0, 1.0, // eq 1 rhs
                1.0, 1.0, // ineq 2 rhs
            ],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let sol_eq = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 3,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 4],
            a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            b_reg: vec![1.0, 1.0, 1.0, 1.0],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![2], // k = 1 active inequality with n_red == 0!
            f_z: vec![1.0, 0.0, 0.0, 1.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_eq = ExactSearchIndex::build(&sol_eq, Some(&raw_eq), &cfg).expect("build n_eq==n");
        let gpu_eq = CudaParetoTable::from_index(&idx_eq).expect("upload n_eq==n");
        let q_eq = vec![0.25, -0.75, -0.5, 0.4, 0.9, 0.9];
        let mut z_eq = vec![0.0f64; 6];
        let mut reg_eq = vec![REGION_NONE; 3];
        let mut jac_eq = vec![0.0f64; 12];
        gpu_eq
            .eval_batch_host_warm_f64_into(
                &q_eq,
                None,
                &mut z_eq,
                Some(&mut reg_eq),
                None,
                Some(&mut jac_eq),
            )
            .expect("eval n_eq==n");
        for q in 0..3 {
            assert_eq!(reg_eq[q], 0, "n_eq==n with active ineq missed at q={q}");
            assert!((z_eq[q * 2] - q_eq[q * 2]).abs() <= 1e-11);
            assert!((z_eq[q * 2 + 1] - q_eq[q * 2 + 1]).abs() <= 1e-11);
            assert!((jac_eq[q * 4] - 1.0).abs() <= 1e-11);
            assert!(jac_eq[q * 4 + 1].abs() <= 1e-11);
            assert!(jac_eq[q * 4 + 2].abs() <= 1e-11);
            assert!((jac_eq[q * 4 + 3] - 1.0).abs() <= 1e-11);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_supertree_warm_start_100pct_and_mixed_miss_sort() {
        // 10x10 grid (nr = 100 > 64 => SuperTree enabled) with partial hot_k so both hot & cold
        // regions are exercised under warm-start (100% hit, partial miss > 4096 triggering CUB sort,
        // and wrong-region prev_slot false-positive fallback).
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut hs_off = vec![0u64];
        let mut cheb = Vec::new();
        let mut radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let w = 0.4f64;
        for ix in 0..10 {
            for iy in 0..10 {
                let x0 = -2.0 + (ix as f64) * w;
                let x1 = x0 + w;
                let y0 = -2.0 + (iy as f64) * w;
                let y1 = y0 + w;
                a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
                b_reg.extend_from_slice(&[-x0, x1, -y0, y1]);
                hs_off.push(b_reg.len() as u64);
                cheb.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
                radii.push(0.1);
                let rid = (ix * 10 + iy) as f64;
                f_z.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                g_z.extend_from_slice(&[rid * 0.01, -rid * 0.01]);
            }
        }
        let sol100 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![2.0, 2.0],
            n_regions: 100,
            region_halfspace_offsets: hs_off,
            a_reg,
            b_reg,
            cheb_centers: cheb,
            cheb_radii_norm: radii,
            region_flags: vec![0; 100],
            active_offsets: vec![0; 101],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(60); // 60 hot + 40 cold regions
        cfg.n_offline_probes = 4096;
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol100, None, &cfg).expect("build 100");
        assert!(idx.super_tree().is_some());
        let gpu = CudaParetoTable::from_index(&idx).expect("upload 100");

        let nq = 6000usize;
        let mut thetas = Vec::with_capacity(nq * 2);
        for q in 0..nq {
            let ix = q % 10;
            let iy = (q / 10) % 10;
            thetas.push(-2.0 + (ix as f64 + 0.5) * w);
            thetas.push(-2.0 + (iy as f64 + 0.5) * w);
        }
        let d_th = DeviceBuffer::from_slice(&thetas).expect("d_th");
        let mut d_z_cold = DeviceBuffer::<f64>::alloc(nq * 2).expect("d_z_cold");
        let mut d_r_cold = DeviceBuffer::<u32>::alloc(nq).expect("d_r_cold");
        let _ = gpu
            .eval_batch_device_buffers_f64(&d_th, nq, &mut d_z_cold, Some(&mut d_r_cold), true)
            .expect("cold");
        let z_cold = d_z_cold.to_vec().expect("z_cold");
        let r_cold = d_r_cold.to_vec().expect("r_cold");

        // 1. 100% accurate prev_slot (covers both hot & cold O(1) hits -> 0 warm misses!)
        let d_prev_exact = DeviceBuffer::from_slice(&r_cold).expect("d_prev_exact");
        let mut d_z_w = DeviceBuffer::<f64>::alloc(nq * 2).expect("d_z_w");
        let mut d_r_w = DeviceBuffer::<u32>::alloc(nq).expect("d_r_w");
        let t_exact = gpu
            .eval_batch_device_warm_f64(
                &d_th,
                nq,
                Some(&d_prev_exact),
                &mut d_z_w,
                Some(&mut d_r_w),
                None,
                true,
            )
            .expect("warm exact");
        assert_eq!(t_exact.n_warm_hits as usize, nq);
        assert_eq!(t_exact.n_miss1, 0);
        assert_eq!(t_exact.n_p2_miss, 0);
        assert_eq!(d_r_w.to_vec().unwrap(), r_cold);
        assert_eq!(d_z_w.to_vec().unwrap(), z_cold);

        // 2. 5000 intentional warm misses (>= 4096 triggers CUB::SortPairs on compacted subset!)
        let mut prev_mixed = r_cold.clone();
        for q in 0..5000 {
            prev_mixed[q] = (r_cold[q] + 17) % 100;
        }
        let d_prev_mix = DeviceBuffer::from_slice(&prev_mixed).expect("d_prev_mix");
        let t_mix = gpu
            .eval_batch_device_warm_f64(
                &d_th,
                nq,
                Some(&d_prev_mix),
                &mut d_z_w,
                Some(&mut d_r_w),
                None,
                true,
            )
            .expect("warm mix");
        assert_eq!(t_mix.n_warm_hits, 1000);
        assert_eq!(d_r_w.to_vec().unwrap(), r_cold);
        assert_eq!(d_z_w.to_vec().unwrap(), z_cold);
    }

    #[test]
    fn test_active_set_exceeding_max_deg_rejected() {
        // Active set cardinality k = 65 > MAX_PARETO_DEG_ACTIVE_SET (64) with SchurQpCore present
        // must be rejected cleanly at packing time instead of silently failing at GPU runtime.
        let m = 70usize;
        let mut a = Vec::with_capacity(m * 2);
        let mut b = Vec::with_capacity(m);
        for i in 0..m {
            if i < 65 {
                a.extend_from_slice(&[1.0, 0.0]);
                b.push(1.0);
            } else {
                a.extend_from_slice(&[-1.0, 0.0]);
                b.push(5.0);
            }
        }
        let raw = MpqpRaw {
            n: 2,
            m,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0],
            a,
            b,
            b_th: vec![0.0; m],
            thmin: vec![1.5],
            thmax: vec![2.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![2.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-1.5, 2.5],
            cheb_centers: vec![2.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 65],
            active_indices: (0..65u32).collect(),
            f_z: vec![0.0, 0.0],
            g_z: vec![1.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build over-64 idx");
        let err = PackedCudaIndex::from_index(&idx)
            .expect_err("packing k=65 active set with qp_core must return Err");
        assert!(
            err.contains("65") && err.contains("64"),
            "unexpected error message: {err}"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_ill_conditioned_schur_ldlt_and_hessian_kkt() {
        // 1. Algebraic counterexample where Schur LDL^T produces equal pivots D_0 == D_1 == 1e-6
        //    (so naive min_d / max_d == 1.0) despite M_11 = 9e4 + 1e-6 and |L_10| = 3e5:
        //    n=2, m=2, p=1, H=I_2, A=[[1e-3, 0], [-300, 1e-3]], b0=0, B=0, f0=0, F=[-1e-6, -1e-6],
        //    theta in [0.1, 1.0]. Unique exact optimum is z* = (0, 0) with active set {0, 1}.
        let raw = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0e-6, -1.0e-6],
            a: vec![1.0e-3, 0.0, -300.0, 1.0e-3],
            b: vec![0.0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.1],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.55],
            theta_scale: vec![0.45],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.1, 1.0],
            cheb_centers: vec![0.55],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 2],
            active_indices: vec![0, 1],
            f_z: vec![0.0, 0.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build counterexample");
        let packed = PackedCudaIndex::from_index(&idx).expect("pack counterexample");
        assert!(packed.well_conditioned_h, "H=I_2 must be well-conditioned");
        let gpu =
            CudaParetoTable::from_packed_on_device(&packed, 0).expect("upload counterexample");

        let queries: Vec<f64> = (0..19).map(|i| 0.1 + 0.05 * (i as f64)).collect();
        let mut z_out = vec![0.0f64; queries.len() * 2];
        let mut reg_out = vec![REGION_NONE; queries.len()];
        let mut st_out = vec![3u8; queries.len()];
        let mut jac_out = vec![99.0f64; queries.len() * 2];
        gpu.eval_batch_host_warm_f64_into(
            &queries,
            None,
            &mut z_out,
            Some(&mut reg_out),
            Some(&mut st_out),
            Some(&mut jac_out),
        )
        .expect("eval counterexample");

        for (q, &th) in queries.iter().enumerate() {
            assert_eq!(st_out[q], 0, "missed counterexample at q={q}, theta={th}");
            assert_eq!(reg_out[q], 0);
            let zq = &z_out[q * 2..(q + 1) * 2];
            // Exact analytical dual multipliers for A^T lam = -F*th = [1e-6*th, 1e-6*th]
            let lam = [(300.0 + 1.0e-3) * th, 1.0e-3 * th];
            let kkt = empqp_core::linalg::verify_kkt_orig(&raw, &[th], zq, &lam);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "KKT residual {} > 1e-9 at theta={th}, z={zq:?}",
                kkt.max_scaled
            );
            assert!(zq[0].abs() <= 1.0e-12 && zq[1].abs() <= 1.0e-12);
            assert!(jac_out[q * 2].abs() <= 1.0e-12 && jac_out[q * 2 + 1].abs() <= 1.0e-12);
        }

        // 2. Ill-conditioned Hessian kappa(H) = 1e6 > 1e4 must clear well_conditioned_h
        //    so Schur LDL^T cannot bypass d_verify_full_kkt.
        let raw_ill_h = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0e6],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, -1.0e6],
            a: vec![1.0, 0.0, 0.0, 1.0],
            b: vec![0.5, 0.5],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.6],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_ill_h = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![1.05],
            theta_scale: vec![0.45],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.6, 1.5],
            cheb_centers: vec![1.05],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 2],
            active_indices: vec![0, 1],
            f_z: vec![0.0, 0.0],
            g_z: vec![0.5, 0.5],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_ill =
            ExactSearchIndex::build(&sol_ill_h, Some(&raw_ill_h), &cfg).expect("build ill H");
        let packed_ill = PackedCudaIndex::from_index(&idx_ill).expect("pack ill H");
        assert!(
            !packed_ill.well_conditioned_h,
            "kappa(H)=1e6 must set well_conditioned_h=false"
        );
        let gpu_ill = CudaParetoTable::from_packed_on_device(&packed_ill, 0).expect("upload ill H");
        let out_ill = gpu_ill
            .eval_batch_host_f64(&[0.7, 1.0, 1.4])
            .expect("eval ill H");
        for q in 0..3 {
            assert_eq!(out_ill.status[q], EvalStatus::HitExplicit);
            assert!((out_ill.z[q * 2] - 0.5).abs() <= 1e-11);
            assert!((out_ill.z[q * 2 + 1] - 0.5).abs() <= 1e-11);
        }

        // 3. Higher-dimensional bidiagonal L_{i,i-1} = -10, D = I_10 counterexample (k=10):
        //    min_d/max_orig_diag = 1/101 and max|L_ij| = 10, yet ||L^{-1}||_inf > 1e9 (kappa > 1e18)!
        //    Construct A = L (bidiagonal 10x10 with diag 1, subdiag -10), H = I_10, so M = A A^T = L L^T.
        //    With f_th = -A^T * [1, 1, ..., 1]^T and b = 0, exact solution is z* = 0 with lam = theta > 0!
        let k_bd = 10usize;
        let mut h_bd = vec![0.0f64; k_bd * k_bd];
        let mut a_bd = vec![0.0f64; k_bd * k_bd];
        let mut f_th_bd = vec![0.0f64; k_bd];
        for i in 0..k_bd {
            h_bd[i * k_bd + i] = 1.0;
            a_bd[i * k_bd + i] = 1.0;
            if i > 0 {
                a_bd[i * k_bd + (i - 1)] = -10.0;
            }
        }
        // Choose tiny positive lam_exact = 1e-6 * theta so A^T lam_exact = -f_th * theta
        // (keeps well_conditioned_ru == true while M = L L^T has kappa > 1e18!).
        let lam_scale = 1.0e-6f64;
        for j in 0..k_bd {
            let mut s = 0.0f64;
            for i in 0..k_bd {
                s += a_bd[i * k_bd + j] * lam_scale;
            }
            f_th_bd[j] = -s;
        }
        let raw_bd = MpqpRaw {
            n: k_bd,
            m: k_bd,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: h_bd,
            f: vec![0.0; k_bd],
            f_th: f_th_bd,
            a: a_bd,
            b: vec![0.0; k_bd],
            b_th: vec![0.0; k_bd],
            thmin: vec![0.5],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_bd = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: k_bd,
            m: k_bd,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![1.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.5, 1.5],
            cheb_centers: vec![1.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, k_bd as u64],
            active_indices: (0..k_bd as u32).collect(),
            f_z: vec![0.0; k_bd],
            g_z: vec![0.0; k_bd],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_bd = ExactSearchIndex::build(&sol_bd, Some(&raw_bd), &cfg).expect("build bidiag");
        let gpu_bd = CudaParetoTable::from_index(&idx_bd).expect("upload bidiag");
        let th_bd = [0.6, 1.0, 1.4];
        let out_bd = gpu_bd.eval_batch_host_f64(&th_bd).expect("eval bidiag");
        for (q, &th) in th_bd.iter().enumerate() {
            assert_eq!(
                out_bd.status[q],
                EvalStatus::HitExplicit,
                "bidiag missed q={q}"
            );
            let zq = &out_bd.z[q * k_bd..(q + 1) * k_bd];
            let lam = vec![lam_scale * th; k_bd];
            let kkt = empqp_core::linalg::verify_kkt_orig(&raw_bd, &[th], zq, &lam);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "bidiag KKT residual {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            for &zi in zq {
                assert!(zi.abs() <= 1e-12, "bidiag z={zq:?}");
            }
        }

        // 4. Ill-conditioned equality Schur M_e (even with H = I_2) clears well_conditioned_h.
        let raw_ill_me = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            n_eq: 2,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![0.0, 0.0],
            a: vec![1.0, 0.0, 1.0, 1.0e-4],
            b: vec![0.0, 0.0],
            b_th: vec![1.0, 1.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let sol_ill_me = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![1.0, 1.0],
            cheb_centers: vec![0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![1.0, 0.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_me =
            ExactSearchIndex::build(&sol_ill_me, Some(&raw_ill_me), &cfg).expect("build ill Me");
        let packed_me = PackedCudaIndex::from_index(&idx_me).expect("pack ill Me");
        assert!(
            !packed_me.well_conditioned_h,
            "ill-conditioned M_e must clear well_conditioned_h even when H=I_2"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_active_ineq_in_eq_rowspace_rank_zero() {
        // n = 3, n_eq = 1, n_red = 2, p = 2:
        // Equality eq0: z0 = theta0
        // Inequalities:
        //   c1:  z0 <= theta0       (active, normal in row(A_eq) => A_u[1, :] == 0)
        //   c2: -z0 <= -theta0      (active, normal in row(A_eq) => A_u[2, :] == 0)
        //   c3:  z1 <= 10.0         (inactive)
        // Objective: min 0.5*(2 z0^2 + 1.5 z1^2 + 3 z2^2) + [0.1, -0.2, 0.05]^T z
        //            + ([-1, 0; 0, -1.5; 0.6, -0.9] theta)^T z
        // Exact optimum: z0 = theta0, z1 = (0.2 + 1.5*theta1)/1.5, z2 = (-0.05 - 0.6*theta0 + 0.9*theta1)/3.0.
        // Exact Jacobian:
        //   dz0/dth = [1.0,  0.0]
        //   dz1/dth = [0.0,  1.0]
        //   dz2/dth = [-0.2, 0.3]
        // Exercise BOTH k=1 < n_red (active={1}) and k=2 == n_red (active={1, 2}) with hot_k=0!
        let raw = MpqpRaw {
            n: 3,
            m: 4,
            p: 2,
            n_eq: 1,
            k_th: 0,
            flags: 0,
            h: vec![2.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 3.0],
            f: vec![0.1, -0.2, 0.05],
            f_th: vec![-1.0, 0.0, 0.0, -1.5, 0.6, -0.9],
            a: vec![
                1.0, 0.0, 0.0, // eq 0: z0 = theta0
                1.0, 0.0, 0.0, // ineq 1: z0 <= theta0 (in row(A_eq))
                -1.0, 0.0, 0.0, // ineq 2: -z0 <= -theta0 (in row(A_eq))
                0.0, 1.0, 0.0, // ineq 3: z1 <= 10
            ],
            b: vec![0.0, 0.0, 0.0, 10.0],
            b_th: vec![
                1.0, 0.0, // eq 0
                1.0, 0.0, // ineq 1
                -1.0, 0.0, // ineq 2
                0.0, 0.0, // ineq 3
            ],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };

        let expected_jac = [1.0, 0.0, 0.0, 1.0, -0.2, 0.3];
        let queries = vec![-0.7, 0.4, 0.0, 0.0, 0.65, -0.85, 0.95, 0.95];
        let nq = queries.len() / 2;

        for active_set in [vec![1u32], vec![1u32, 2u32]] {
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 3,
                m: 4,
                p: 2,
                min_norm_radius: 1e-7,
                theta_center: vec![0.0, 0.0],
                theta_scale: vec![1.0, 1.0],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 4],
                a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
                b_reg: vec![1.0, 1.0, 1.0, 1.0],
                cheb_centers: vec![0.0, 0.0],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, active_set.len() as u64],
                active_indices: active_set.clone(),
                f_z: expected_jac.to_vec(),
                g_z: vec![0.0, 0.2 / 1.5, -0.05 / 3.0],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
            cfg.hot_k = Some(0);
            cfg.threads = 1;
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build rank0 idx");
            let gpu = CudaParetoTable::from_index(&idx).expect("upload rank0 idx");

            let mut z_out = vec![0.0f64; nq * 3];
            let mut reg_out = vec![REGION_NONE; nq];
            let mut st_out = vec![3u8; nq];
            let mut jac_out = vec![99.0f64; nq * 6];
            gpu.eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                Some(&mut jac_out),
            )
            .expect("eval rank0");

            for q in 0..nq {
                let th0 = queries[q * 2];
                let th1 = queries[q * 2 + 1];
                assert_eq!(
                    st_out[q], 0,
                    "rank==0 active ineq in row(A_eq) missed for act={active_set:?}, q={q}"
                );
                assert_eq!(reg_out[q], 0);
                let exp_z = [
                    th0,
                    (0.2 + 1.5 * th1) / 1.5,
                    (-0.05 - 0.6 * th0 + 0.9 * th1) / 3.0,
                ];
                for i in 0..3 {
                    assert!(
                        (z_out[q * 3 + i] - exp_z[i]).abs() <= 1e-11,
                        "z[{i}] mismatch for act={active_set:?}, q={q}: got {}, want {}",
                        z_out[q * 3 + i],
                        exp_z[i]
                    );
                }
                for j in 0..6 {
                    assert!(
                        (jac_out[q * 6 + j] - expected_jac[j]).abs() <= 1e-11,
                        "jac[{j}] mismatch for act={active_set:?}, q={q}: got {}, want {}",
                        jac_out[q * 6 + j],
                        expected_jac[j]
                    );
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_vertex_lu_reuses_exact_lam_eq() {
        // Equality-constrained Vertex-LU (n=3, n_eq=2, n_red=1, k=1 active ineq) with
        // ill-conditioned H = diag(1, 1e10, 1e10) and M_e = A_e H^{-1} A_e^T (kappa ~ 2e10),
        // while A = [A_eq; A_act] is well-conditioned (|det(A)| = 1).
        // Without passing Vertex-LU's exact `lam_all[0..n_eq]` into `d_verify_full_kkt`,
        // recomputing `lam_eq` through `Me_inv_AeHinvAT` loses ~10 digits and fails KKT.
        // eq0: z0 + z1     = th0
        // eq1: z0 + z2     = th1
        // c2:  z0 + 2 * z1 <= th0 + 0.5 * th1  (active)
        // Unique vertex: z0 = th0 - 0.5*th1, z1 = 0.5*th1, z2 = 1.5*th1 - th0.
        let raw = MpqpRaw {
            n: 3,
            m: 3,
            p: 2,
            n_eq: 2,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0e10, 0.0, 0.0, 0.0, 1.0e10],
            f: vec![0.0, 0.0, 0.0],
            f_th: vec![0.0; 6],
            a: vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 2.0, 0.0],
            b: vec![0.0, 0.0, 0.0],
            b_th: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.5],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 3,
            m: 3,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0, 0.0],
            theta_scale: vec![1.0, 1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 4],
            a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
            b_reg: vec![1.0, 1.0, 1.0, 1.0],
            cheb_centers: vec![0.0, 0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![2],
            f_z: vec![1.0, -0.5, 0.0, 0.5, -1.0, 1.5],
            g_z: vec![0.0, 0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build vlu");
        let gpu = CudaParetoTable::from_index(&idx).expect("upload vlu");

        // Stationarity yields lam_2 = -1e10 * (2*th1 - th0) + z0 > 0 whenever th0 > 2*th1.
        let queries = vec![0.8, 0.2, 0.9, 0.1, 0.6, -0.2];
        let mut z_out = vec![0.0f64; 9];
        let mut reg_out = vec![REGION_NONE; 3];
        let mut jac_out = vec![0.0f64; 18];
        gpu.eval_batch_host_warm_f64_into(
            &queries,
            None,
            &mut z_out,
            Some(&mut reg_out),
            None,
            Some(&mut jac_out),
        )
        .expect("eval vlu");
        let expected_jac = [1.0, -0.5, 0.0, 0.5, -1.0, 1.5];
        for q in 0..3 {
            let th0 = queries[q * 2];
            let th1 = queries[q * 2 + 1];
            assert_eq!(reg_out[q], 0, "Vertex-LU missed at q={q}");
            let exp_z = [th0 - 0.5 * th1, 0.5 * th1, 1.5 * th1 - th0];
            for i in 0..3 {
                assert!(
                    (z_out[q * 3 + i] - exp_z[i]).abs() <= 1e-11,
                    "z[{i}] mismatch at q={q}: got {}, want {}",
                    z_out[q * 3 + i],
                    exp_z[i]
                );
            }
            for j in 0..6 {
                assert!(
                    (jac_out[q * 6 + j] - expected_jac[j]).abs() <= 1e-11,
                    "jac[{j}] mismatch at q={q}: got {}, want {}",
                    jac_out[q * 6 + j],
                    expected_jac[j]
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_eq_nullspace_cancellation_and_compound_conditioning() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        let unit_normals: [([f64; 2], &str); 2] = [
            ([0.6, 0.8], "pythagorean_3_5_4_5"),
            (
                [(1.0f64 / 3.0).sqrt(), (2.0f64 / 3.0).sqrt()],
                "irrational_sqrt_1_3_2_3",
            ),
        ];

        // 1. Non-dyadic unit equality a_e0^T z = 0 plus near-parallel inequality
        //    a_1 = 1e5 * a_e0 + 1e-4 * a_e0_perp <= 0.
        //    The projected diagonal M_11 = a_1^T H_tilde a_1 suffers catastrophic floating-point
        //    cancellation against 1e10 (actual 1e-8 vs corrupted ~2.2e-6), so conditioning guards
        //    must bypass the fast LDL^T path and certify the exact solution.
        for &(ae0, label) in &unit_normals {
            let ae_perp = [-ae0[1], ae0[0]];
            let a1 = [
                1.0e5 * ae0[0] + 1.0e-4 * ae_perp[0],
                1.0e5 * ae0[1] + 1.0e-4 * ae_perp[1],
            ];
            let f_scale = 1.0e-3f64;
            let raw = MpqpRaw {
                n: 2,
                m: 2,
                p: 1,
                n_eq: 1,
                k_th: 0,
                flags: 0,
                h: vec![1.0, 0.0, 0.0, 1.0],
                f: vec![0.0, 0.0],
                f_th: vec![-f_scale * ae_perp[0], -f_scale * ae_perp[1]],
                a: vec![ae0[0], ae0[1], a1[0], a1[1]],
                b: vec![0.0, 0.0],
                b_th: vec![0.0, 0.0],
                thmin: vec![0.1],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: vec![0],
                meta_json: String::new(),
            };
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 2,
                m: 2,
                p: 1,
                min_norm_radius: 1e-7,
                theta_center: vec![0.55],
                theta_scale: vec![0.45],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![-0.1, 1.0],
                cheb_centers: vec![0.55],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 1],
                active_indices: vec![1],
                f_z: vec![0.0, 0.0],
                g_z: vec![0.0, 0.0],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build near-par");
            let packed = PackedCudaIndex::from_index(&idx).expect("pack near-par");
            assert!(
                !packed.well_conditioned_h,
                "{label}: severe nullspace projection cancellation must clear well_conditioned_h"
            );
            let gpu = CudaParetoTable::from_packed_on_device(&packed, 0).expect("upload near-par");

            let queries = [0.15, 0.4, 0.75, 1.0];
            let mut z_out = vec![99.0f64; queries.len() * 2];
            let mut reg_out = vec![REGION_NONE; queries.len()];
            let mut st_out = vec![3u8; queries.len()];
            let mut jac_out = vec![99.0f64; queries.len() * 2];
            gpu.eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                Some(&mut jac_out),
            )
            .expect("eval near-par");

            for (q, &th) in queries.iter().enumerate() {
                assert_eq!(st_out[q], 0, "{label}: missed at q={q}, theta={th}");
                assert_eq!(reg_out[q], 0);
                let zq = &z_out[q * 2..(q + 1) * 2];
                let jq = &jac_out[q * 2..(q + 1) * 2];
                let lam1 = 1.0e4 * f_scale * th;
                let lam_eq = -1.0e5 * lam1;
                let kkt = empqp_core::linalg::verify_kkt_orig(&raw, &[th], zq, &[lam_eq, lam1]);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{label}: KKT residual {} > 1e-9 at theta={th}, z={zq:?}",
                    kkt.max_scaled
                );
                assert!(
                    zq[0].abs() <= 1e-12 && zq[1].abs() <= 1e-12,
                    "{label}: expected exact z=(0,0) at theta={th}, got {zq:?}"
                );
                assert!(
                    jq[0].abs() <= 1e-12 && jq[1].abs() <= 1e-12,
                    "{label}: expected exact jac=(0,0) at theta={th}, got {jq:?}"
                );
            }

            // 3D QR-path variant (n=3, n_eq=1, n_red=2, k=1 < n_red) with free z2*(theta) = theta,
            // testing both non-zero primal solution and non-zero analytical Jacobian via MGS2 QR.
            let raw_3d = MpqpRaw {
                n: 3,
                m: 2,
                p: 1,
                n_eq: 1,
                k_th: 0,
                flags: 0,
                h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                f: vec![0.0, 0.0, 0.0],
                f_th: vec![-f_scale * ae_perp[0], -f_scale * ae_perp[1], -1.0],
                a: vec![ae0[0], ae0[1], 0.0, a1[0], a1[1], 0.0],
                b: vec![0.0, 0.0],
                b_th: vec![0.0, 0.0],
                thmin: vec![0.1],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: vec![0],
                meta_json: String::new(),
            };
            let sol_3d = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 3,
                m: 2,
                p: 1,
                min_norm_radius: 1e-7,
                theta_center: vec![0.55],
                theta_scale: vec![0.45],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![-0.1, 1.0],
                cheb_centers: vec![0.55],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 1],
                active_indices: vec![1],
                f_z: vec![0.0, 0.0, 1.0],
                g_z: vec![0.0, 0.0, 0.0],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let idx_3d = ExactSearchIndex::build(&sol_3d, Some(&raw_3d), &cfg)
                .expect("build near-par 3d qr");
            let packed_3d = PackedCudaIndex::from_index(&idx_3d).expect("pack near-par 3d qr");
            assert!(!packed_3d.well_conditioned_h);
            let gpu_3d =
                CudaParetoTable::from_packed_on_device(&packed_3d, 0).expect("upload 3d qr");

            let mut z3_out = vec![99.0f64; queries.len() * 3];
            let mut reg3_out = vec![REGION_NONE; queries.len()];
            let mut st3_out = vec![3u8; queries.len()];
            let mut jac3_out = vec![99.0f64; queries.len() * 3];
            gpu_3d
                .eval_batch_host_warm_f64_into(
                    &queries,
                    None,
                    &mut z3_out,
                    Some(&mut reg3_out),
                    Some(&mut st3_out),
                    Some(&mut jac3_out),
                )
                .expect("eval 3d qr");
            for (q, &th) in queries.iter().enumerate() {
                assert_eq!(st3_out[q], 0, "{label} 3d qr: missed at q={q}");
                assert_eq!(reg3_out[q], 0);
                let zq = &z3_out[q * 3..(q + 1) * 3];
                let jq = &jac3_out[q * 3..(q + 1) * 3];
                let lam1 = 1.0e4 * f_scale * th;
                let lam_eq = -1.0e5 * lam1;
                let kkt = empqp_core::linalg::verify_kkt_orig(&raw_3d, &[th], zq, &[lam_eq, lam1]);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{label} 3d qr: KKT residual {} > 1e-9 at theta={th}",
                    kkt.max_scaled
                );
                let exp_z = [0.0, 0.0, th];
                let exp_j = [0.0, 0.0, 1.0];
                for i in 0..3 {
                    assert!(
                        (zq[i] - exp_z[i]).abs() <= 1e-9,
                        "{label} 3d qr: z[{i}] mismatch: got {}, want {}",
                        zq[i],
                        exp_z[i]
                    );
                    assert!(
                        (jq[i] - exp_j[i]).abs() <= 1e-9,
                        "{label} 3d qr: jac[{i}] mismatch: got {}, want {}",
                        jq[i],
                        exp_j[i]
                    );
                }
            }
        }

        // 2. Rotated n_eq = 1, n_red = 1 where the active inequality lies completely inside
        //    row(A_eq) (a_1 = 100 * a_e0): must not falsely reject, must have zero domain misses,
        //    and must match the analytical primal solution and Jacobian.
        for &(ae0, label) in &unit_normals {
            let ae_perp = [-ae0[1], ae0[0]];
            let h_diag = [2.0f64, 3.0f64];
            let f0 = [0.2f64, -0.3f64];
            let f_th = [-1.0f64, 0.5, 0.4, -1.2];
            let raw_rot = MpqpRaw {
                n: 2,
                m: 3,
                p: 2,
                n_eq: 1,
                k_th: 0,
                flags: 0,
                h: vec![h_diag[0], 0.0, 0.0, h_diag[1]],
                f: f0.to_vec(),
                f_th: f_th.to_vec(),
                a: vec![
                    ae0[0],
                    ae0[1],
                    100.0 * ae0[0],
                    100.0 * ae0[1],
                    ae_perp[0],
                    ae_perp[1],
                ],
                b: vec![0.0, 0.0, 10.0],
                b_th: vec![1.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                thmin: vec![-1.0, -1.0],
                thmax: vec![1.0, 1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: vec![0],
                meta_json: String::new(),
            };

            let hinv_ae = [ae0[0] / h_diag[0], ae0[1] / h_diag[1]];
            let denom = ae0[0] * hinv_ae[0] + ae0[1] * hinv_ae[1];
            let dlam_dth = [
                -(hinv_ae[0] * f_th[0] + hinv_ae[1] * f_th[2] + 1.0) / denom,
                -(hinv_ae[0] * f_th[1] + hinv_ae[1] * f_th[3]) / denom,
            ];
            let exp_jac = [
                (-f_th[0] - ae0[0] * dlam_dth[0]) / h_diag[0],
                (-f_th[1] - ae0[0] * dlam_dth[1]) / h_diag[0],
                (-f_th[2] - ae0[1] * dlam_dth[0]) / h_diag[1],
                (-f_th[3] - ae0[1] * dlam_dth[1]) / h_diag[1],
            ];
            let lam_c = -(hinv_ae[0] * f0[0] + hinv_ae[1] * f0[1]) / denom;
            let exp_g = [
                (-f0[0] - ae0[0] * lam_c) / h_diag[0],
                (-f0[1] - ae0[1] * lam_c) / h_diag[1],
            ];

            let sol_rot = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 2,
                m: 3,
                p: 2,
                min_norm_radius: 1e-7,
                theta_center: vec![0.0, 0.0],
                theta_scale: vec![1.0, 1.0],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 4],
                a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
                b_reg: vec![1.0, 1.0, 1.0, 1.0],
                cheb_centers: vec![0.0, 0.0],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 1],
                active_indices: vec![1],
                f_z: exp_jac.to_vec(),
                g_z: exp_g.to_vec(),
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let idx_rot =
                ExactSearchIndex::build(&sol_rot, Some(&raw_rot), &cfg).expect("build rot row");
            let packed_rot = PackedCudaIndex::from_index(&idx_rot).expect("pack rot row");
            assert!(
                !packed_rot.well_conditioned_h,
                "{label} rot: active ineq in row(A_eq) must clear well_conditioned_h"
            );
            let gpu_rot =
                CudaParetoTable::from_packed_on_device(&packed_rot, 0).expect("upload rot row");

            let queries = [-0.8, 0.35, 0.0, 0.0, 0.65, -0.7, 0.9, 0.9];
            let nq = queries.len() / 2;
            let mut z_out = vec![99.0f64; nq * 2];
            let mut reg_out = vec![REGION_NONE; nq];
            let mut st_out = vec![3u8; nq];
            let mut jac_out = vec![99.0f64; nq * 4];
            gpu_rot
                .eval_batch_host_warm_f64_into(
                    &queries,
                    None,
                    &mut z_out,
                    Some(&mut reg_out),
                    Some(&mut st_out),
                    Some(&mut jac_out),
                )
                .expect("eval rot row");

            for q in 0..nq {
                let th0 = queries[q * 2];
                let th1 = queries[q * 2 + 1];
                assert_eq!(st_out[q], 0, "{label} rot: false miss at q={q}");
                assert_eq!(reg_out[q], 0);
                let zq = &z_out[q * 2..(q + 1) * 2];
                let lam_eq = lam_c + dlam_dth[0] * th0 + dlam_dth[1] * th1;
                let kkt = empqp_core::linalg::verify_kkt_orig(
                    &raw_rot,
                    &[th0, th1],
                    zq,
                    &[lam_eq, 0.0, 0.0],
                );
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{label} rot: KKT residual {} > 1e-9 at q={q}",
                    kkt.max_scaled
                );
                for i in 0..2 {
                    let want_z = exp_g[i] + exp_jac[i * 2] * th0 + exp_jac[i * 2 + 1] * th1;
                    assert!(
                        (zq[i] - want_z).abs() <= 1e-11,
                        "{label} rot: z[{i}] mismatch at q={q}: got {}, want {want_z}",
                        zq[i]
                    );
                }
                for j in 0..4 {
                    assert!(
                        (jac_out[q * 4 + j] - exp_jac[j]).abs() <= 1e-11,
                        "{label} rot: jac[{j}] mismatch at q={q}: got {}, want {}",
                        jac_out[q * 4 + j],
                        exp_jac[j]
                    );
                }
            }
        }

        // 3. Compound conditioning: individually kappa_inf(H) <= 1e4 and kappa_inf(M_e) <= 1e4,
        //    but kappa_inf(H) * kappa_inf(M_e) > 1e4 must clear well_conditioned_h.
        let make_compound_case = |h11: f64| -> PackedCudaIndex {
            let raw_c = MpqpRaw {
                n: 2,
                m: 2,
                p: 1,
                n_eq: 2,
                k_th: 0,
                flags: 0,
                h: vec![1.0, 0.0, 0.0, h11],
                f: vec![0.0, 0.0],
                f_th: vec![0.0, 0.0],
                a: vec![1.0, 0.0, 0.0, 1.0],
                b: vec![0.0, 0.0],
                b_th: vec![1.0, -1.0],
                thmin: vec![-1.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: vec![0, 1],
                meta_json: String::new(),
            };
            let sol_c = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 2,
                m: 2,
                p: 1,
                min_norm_radius: 1e-7,
                theta_center: vec![0.0],
                theta_scale: vec![1.0],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![1.0, 1.0],
                cheb_centers: vec![0.0],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 0],
                active_indices: Vec::new(),
                f_z: vec![1.0, -1.0],
                g_z: vec![0.0, 0.0],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let idx_c = ExactSearchIndex::build(&sol_c, Some(&raw_c), &cfg).expect("build cmp");
            PackedCudaIndex::from_index(&idx_c).expect("pack cmp")
        };
        let packed_bad_compound = make_compound_case(200.0); // 200 * 200 = 4e4 > 1e4
        assert!(
            !packed_bad_compound.well_conditioned_h,
            "kappa(H)*kappa(M_e) = 4e4 > 1e4 must clear well_conditioned_h"
        );
        let packed_ok_compound = make_compound_case(50.0); // 50 * 50 = 2500 <= 1e4
        assert!(
            packed_ok_compound.well_conditioned_h,
            "kappa(H)*kappa(M_e) = 2500 <= 1e4 should keep well_conditioned_h=true"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_single_leaf_supertree_allowed_and_invalid_rejected() {
        let (raw, sol) = make_2d_box_qp();
        let cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build 2d box");
        let base = PackedCudaIndex::from_index(&idx).expect("pack 2d box");
        assert_eq!(base.k_hot, 9);

        let probes: [f64; 18] = [
            -1.5, -1.5, -1.5, 0.0, -1.5, 1.5, 0.0, -1.5, 0.0, 0.0, 0.0, 1.5, 1.5, -1.5, 1.5, 0.0,
            1.5, 1.5,
        ];
        let nq = probes.len() / 2;
        let d_th = DeviceBuffer::from_slice(&probes).expect("d_th");

        for use_i16 in [true, false] {
            let mut single_leaf = base.clone();
            single_leaf.has_super_tree = true;
            single_leaf.super_use_i16 = use_i16;
            single_leaf.p1_root = 0x8000_0000u32;
            single_leaf.p1_n_nodes = 0;
            single_leaf.p1_n_leaves = 1;
            single_leaf.p1_max_super_depth = 0;
            single_leaf.super_nodes_i16.clear();
            single_leaf.super_f32_planes.clear();
            single_leaf.super_f32_meta.clear();
            single_leaf.super_leaves8 = (0..8u32).collect();
            single_leaf.super_leaf_extra_off = vec![0, 1];
            single_leaf.super_leaf_hot_end = vec![1];
            single_leaf.super_leaf_extra = vec![8];

            let gpu = CudaParetoTable::from_packed_on_device(&single_leaf, 0)
                .expect("valid single-leaf SuperTree must upload");
            let mut d_z = DeviceBuffer::<f64>::alloc(nq * 2).expect("d_z");
            let mut d_reg = DeviceBuffer::<u32>::alloc(nq).expect("d_reg");
            let timing = gpu
                .eval_batch_device_buffers_f64(&d_th, nq, &mut d_z, Some(&mut d_reg), true)
                .expect("device eval single-leaf SuperTree");
            assert_eq!(
                timing.n_p2_miss, 0,
                "single-leaf SuperTree (use_i16={use_i16}) should resolve all 9 regions without Pass-2 misses"
            );
            let z_dev = d_z.to_vec().expect("d2h z");
            let r_dev = d_reg.to_vec().expect("d2h reg");
            for q in 0..nq {
                let x = probes[q * 2];
                let y = probes[q * 2 + 1];
                assert_ne!(r_dev[q], REGION_NONE, "single-leaf miss at q={q}");
                assert!((z_dev[q * 2] - x.clamp(-1.0, 1.0)).abs() <= 1e-11);
                assert!((z_dev[q * 2 + 1] - y.clamp(-1.0, 1.0)).abs() <= 1e-11);
            }
        }

        // Invalid single-leaf / zero-node SuperTree configurations must still be rejected.
        let mut bad_oob_leaf = base.clone();
        bad_oob_leaf.has_super_tree = true;
        bad_oob_leaf.p1_root = 0x8000_0001u32;
        bad_oob_leaf.p1_n_nodes = 0;
        bad_oob_leaf.p1_n_leaves = 1;
        bad_oob_leaf.super_leaves8 = vec![u32::MAX; 8];
        assert!(
            CudaParetoTable::from_packed_on_device(&bad_oob_leaf, 0).is_err(),
            "leaf root index >= p1_n_leaves must be rejected"
        );

        let mut bad_zero_leaves = base.clone();
        bad_zero_leaves.has_super_tree = true;
        bad_zero_leaves.p1_root = 0x8000_0000u32;
        bad_zero_leaves.p1_n_nodes = 0;
        bad_zero_leaves.p1_n_leaves = 0;
        bad_zero_leaves.super_leaves8.clear();
        assert!(
            CudaParetoTable::from_packed_on_device(&bad_zero_leaves, 0).is_err(),
            "SuperTree with p1_n_leaves == 0 must be rejected"
        );

        let mut bad_internal_zero_nodes = base;
        bad_internal_zero_nodes.has_super_tree = true;
        bad_internal_zero_nodes.p1_root = 0;
        bad_internal_zero_nodes.p1_n_nodes = 0;
        bad_internal_zero_nodes.p1_n_leaves = 1;
        bad_internal_zero_nodes.super_leaves8 = vec![u32::MAX; 8];
        assert!(
            CudaParetoTable::from_packed_on_device(&bad_internal_zero_nodes, 0).is_err(),
            "internal root with p1_n_nodes == 0 must be rejected"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_packed_active_set_offset_bounds_and_per_thread_stream() {
        let (raw, sol) = make_2d_box_qp();
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build 2d box");
        let base = PackedCudaIndex::from_index(&idx).expect("pack 2d box");
        let nr = base.n_regions as usize;

        // Convert base Mask64 active sets to PackedU8 (as_mode == 2) and PackedU32 (as_mode == 3)
        // and verify out-of-bounds end offsets (e > leaf_as_n_idx) are rejected upfront.
        let mut valid_off = Vec::with_capacity(nr + 1);
        let mut valid_u8 = Vec::new();
        let mut valid_u32 = Vec::new();
        for li in 0..nr {
            valid_off.push(valid_u8.len() as u32);
            let mut mask = base.leaf_mask64[li];
            while mask != 0 {
                let bit = mask.trailing_zeros();
                valid_u8.push(bit as u8);
                valid_u32.push(bit);
                mask &= mask - 1;
            }
        }
        valid_off.push(valid_u8.len() as u32);

        for as_mode in [2u32, 3u32] {
            let mut valid = base.clone();
            valid.as_mode = as_mode;
            valid.leaf_mask64.clear();
            valid.leaf_as_off = valid_off.clone();
            if as_mode == 2 {
                valid.leaf_as_u8 = valid_u8.clone();
            } else {
                valid.leaf_as_u32 = valid_u32.clone();
            }
            let gpu_ok = CudaParetoTable::from_packed_on_device(&valid, 0)
                .expect("valid packed active-set offsets must upload");
            let out = gpu_ok
                .eval_batch_host_f64(&[-1.5, 0.2, 1.5, -1.6])
                .expect("eval valid packed active sets");
            assert_eq!(out.status[0], EvalStatus::HitExplicit);
            assert_eq!(out.status[1], EvalStatus::HitExplicit);

            let mut bad_oob = valid;
            let last_idx = bad_oob.leaf_as_off.len() - 1;
            bad_oob.leaf_as_off[last_idx] += 1; // e == leaf_as_n_idx + 1, e - s <= kMaxDegAct
            assert!(
                CudaParetoTable::from_packed_on_device(&bad_oob, 0).is_err(),
                "as_mode={as_mode} with leaf_as_off[li+1] > leaf_as_n_idx must be rejected"
            );
        }

        // Cross-thread evaluation using cudaStreamPerThread (handle 0x2) must synchronize safely.
        let gpu = CudaParetoTable::from_packed_on_device(&base, 0).expect("upload base");
        const CUDA_STREAM_PER_THREAD_ADDR: usize = 2;
        let probes_a = [-1.5, -1.5, 0.25, -0.35, 1.5, 1.5];
        let probes_b = [1.4, -1.6, -0.2, 0.4, -1.7, 1.8];
        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| {
                let per_thread_stream = CUDA_STREAM_PER_THREAD_ADDR as *mut c_void;
                let d_th = DeviceBuffer::from_slice(&probes_a).expect("d_th a");
                let mut d_z = DeviceBuffer::<f64>::alloc(probes_a.len()).expect("d_z a");
                let mut d_r = DeviceBuffer::<u32>::alloc(3).expect("d_r a");
                for iter in 0..9 {
                    let record_timing = iter == 8;
                    unsafe {
                        gpu.eval_batch_device_ptr_f64(
                            d_th.as_ptr(),
                            3,
                            d_z.as_mut_ptr(),
                            d_r.as_mut_ptr(),
                            per_thread_stream,
                            record_timing,
                        )
                        .expect("eval per-thread stream a");
                    }
                }
                let z = d_z.to_vec().expect("d2h z a");
                for q in 0..3 {
                    assert!((z[q * 2] - probes_a[q * 2].clamp(-1.0, 1.0)).abs() <= 1e-11);
                    assert!((z[q * 2 + 1] - probes_a[q * 2 + 1].clamp(-1.0, 1.0)).abs() <= 1e-11);
                }
            });
            let h2 = scope.spawn(|| {
                let per_thread_stream = CUDA_STREAM_PER_THREAD_ADDR as *mut c_void;
                let d_th = DeviceBuffer::from_slice(&probes_b).expect("d_th b");
                let mut d_z = DeviceBuffer::<f64>::alloc(probes_b.len()).expect("d_z b");
                let mut d_r = DeviceBuffer::<u32>::alloc(3).expect("d_r b");
                for iter in 0..9 {
                    let record_timing = iter == 8;
                    unsafe {
                        gpu.eval_batch_device_ptr_f64(
                            d_th.as_ptr(),
                            3,
                            d_z.as_mut_ptr(),
                            d_r.as_mut_ptr(),
                            per_thread_stream,
                            record_timing,
                        )
                        .expect("eval per-thread stream b");
                    }
                }
                let z = d_z.to_vec().expect("d2h z b");
                for q in 0..3 {
                    assert!((z[q * 2] - probes_b[q * 2].clamp(-1.0, 1.0)).abs() <= 1e-11);
                    assert!((z[q * 2 + 1] - probes_b[q * 2 + 1].clamp(-1.0, 1.0)).abs() <= 1e-11);
                }
            });
            h1.join().expect("thread a");
            h2.join().expect("thread b");
        });
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_inactive_row_cancellation_no_false_reject_or_accept() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Case 1: Tight inactive row `a_3 = [3000, -1000, -2000]` with zero unconstrained slack
        // `ru_3 = 0` and large cancelling active-multiplier contributions (`abs_sum ~ 2e8`) while
        // `(inv2 / min_d) * (1 + max_abs_ru) ~ 1.1e4 <= 1e5`. Both the exact problem and a
        // `-2e-5` slack drift (which would trigger `s < -1e-5 * (1 + |ru_3|)` without `abs_sum`)
        // must pass with zero misses and `KKT <= 1e-9`.
        let raw = MpqpRaw {
            n: 3,
            m: 4,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0, 0.0],
            f_th: vec![0.0, 0.0, 0.0],
            a: vec![
                16.0, 0.0, 0.0, -16.0, 0.375, 0.0, 0.0, 0.0, -1.0, 3000.0, -1000.0, -2000.0,
            ],
            b: vec![0.0, -288.0, -384.0, 0.0],
            b_th: vec![0.0, -0.375, -0.5, 0.0],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 3,
            m: 4,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.5],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![0.0, 1.0],
            cheb_centers: vec![0.5],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 3],
            active_indices: vec![0, 1, 2],
            f_z: vec![0.0, -1.0, 0.5],
            g_z: vec![0.0, -768.0, 384.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build tight inact");
        let packed = PackedCudaIndex::from_index(&idx).expect("pack tight inact");
        assert!(packed.has_qp_core, "expected SchurQpCore");
        assert!(
            packed.well_conditioned_ru && packed.well_conditioned_h && !packed.force_qr,
            "expected fast Schur path"
        );
        let mut packed_pert = packed.clone();
        packed_pert.ru0_f64[3] = -2.0e-5;

        let queries = [0.0, 0.1, 0.3, 0.7, 1.0];
        for (label, pk) in [("exact", &packed), ("perturbed_ru3", &packed_pert)] {
            let gpu = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload");
            let mut z_out = vec![0.0f64; queries.len() * 3];
            let mut reg_out = vec![REGION_NONE; queries.len()];
            let mut st_out = vec![3u8; queries.len()];
            gpu.eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval tight inact");
            for (q, &th) in queries.iter().enumerate() {
                assert_eq!(st_out[q], 0, "{label}: false miss at q={q}, theta={th}");
                assert_eq!(reg_out[q], 0);
                let zq = &z_out[q * 3..(q + 1) * 3];
                let z_exp = [0.0, -768.0 - th, 384.0 + 0.5 * th];
                let lam01 = (288.0 + 0.375 * th) / 0.140625;
                let lam2 = 384.0 + 0.5 * th;
                let kkt = empqp_core::linalg::verify_kkt_orig(
                    &raw,
                    &[th],
                    zq,
                    &[lam01, lam01, lam2, 0.0],
                );
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{label}: KKT {} > 1e-9 at theta={th}",
                    kkt.max_scaled
                );
                for i in 0..3 {
                    assert!(
                        (zq[i] - z_exp[i]).abs() <= 1.0e-9 * z_exp[i].abs().max(1.0),
                        "{label}: primal[{i}] mismatch got {}, want {}",
                        zq[i],
                        z_exp[i]
                    );
                }
            }
        }

        // Case 2: Violated inactive row `a_2 = [4999, 0], b_2 = -5e-8` where cancelling
        // `M_{0,2} * lam_0 + M_{1,2} * lam_1` rounds `s` to `0.0` in IEEE-754 f64.
        // The `s < -1e-11 + 1e-11 * abs_sum` gate must disable the no-KKT fast bypass and
        // reject the violated candidate via full original-space KKT verification.
        let raw_viol = MpqpRaw {
            n: 2,
            m: 3,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, -2400.0],
            f_th: vec![0.0, 0.0],
            a: vec![12.0, 0.0, -12.0, 0.25, 4999.0, 0.0],
            b: vec![0.0, 0.0, -5.0e-8],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![-1.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_viol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 3,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![1.0, 1.0],
            cheb_centers: vec![0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 2],
            active_indices: vec![0, 1],
            f_z: vec![0.0, 0.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_viol =
            ExactSearchIndex::build(&sol_viol, Some(&raw_viol), &cfg).expect("build viol case");
        let packed_viol = PackedCudaIndex::from_index(&idx_viol).expect("pack viol case");
        assert!(
            packed_viol.has_qp_core
                && packed_viol.well_conditioned_ru
                && packed_viol.well_conditioned_h
                && !packed_viol.force_qr,
            "violated cancellation case must reach fast Schur primal screen"
        );
        let gpu_viol = CudaParetoTable::from_packed_on_device(&packed_viol, 0).expect("upload");

        let probes = [-0.5, 0.0, 0.5];
        let mut z_out = vec![0.0f64; probes.len() * 2];
        let mut reg_out = vec![0u32; probes.len()];
        let mut st_out = vec![0u8; probes.len()];
        gpu_viol
            .eval_batch_host_warm_f64_into(
                &probes,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval viol case");
        for (q, &th) in probes.iter().enumerate() {
            assert_eq!(
                reg_out[q], REGION_NONE,
                "violated inactive row must not be falsely accepted at theta={th}"
            );
            assert_ne!(
                st_out[q], 0,
                "violated inactive row must report miss status at theta={th}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_unit_scale_eq_cascade_and_large_h_early_reject() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Case 1: Unit-scale `n_eq = 2` cascade (`H = 10 I_4`, `delta = 0.1`, `phi = 0.0205`,
        // `lam* = [1, 1e-5]` at `theta = 1`): individual condition numbers pass `<= 1e4` and
        // per-row projection ratio exceeds `1e-2`, but the joint budget `compound_kappa /
        // min_proj_ratio > 1e4` must clear `well_conditioned_h` and escalate cleanly without
        // early rejection.
        let delta = 0.1f64;
        let alpha = 0.105f64;
        let phi = 0.0205f64;
        let a2 = [0.0, 1.0, alpha, 0.0];
        let a3 = [0.0, 1.0, alpha, alpha * phi];
        let f_th: Vec<f64> = (0..4).map(|i| -a2[i] - 1.0e-5 * a3[i]).collect();
        let raw_eq = MpqpRaw {
            n: 4,
            m: 4,
            p: 1,
            n_eq: 2,
            k_th: 0,
            flags: 0,
            h: vec![
                10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0,
            ],
            f: vec![0.0; 4],
            f_th,
            a: vec![
                1.0, 0.0, 0.0, 0.0, 1.0, delta, 0.0, 0.0, a2[0], a2[1], a2[2], a2[3], a3[0], a3[1],
                a3[2], a3[3],
            ],
            b: vec![0.0; 4],
            b_th: vec![0.0; 4],
            thmin: vec![0.5],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let sol_eq = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 4,
            m: 4,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![1.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.5, 1.5],
            cheb_centers: vec![1.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 2],
            active_indices: vec![2, 3],
            f_z: vec![0.0; 4],
            g_z: vec![0.0; 4],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_eq = ExactSearchIndex::build(&sol_eq, Some(&raw_eq), &cfg).expect("build eq cas");
        let packed_eq = PackedCudaIndex::from_index(&idx_eq).expect("pack eq cas");
        assert!(packed_eq.has_qp_core);
        assert!(
            !packed_eq.well_conditioned_h,
            "joint projection budget must clear well_conditioned_h for unit-scale n_eq=2 cascade"
        );
        let gpu_eq = CudaParetoTable::from_packed_on_device(&packed_eq, 0).expect("upload eq cas");

        let queries_eq = [0.5, 0.75, 1.0, 1.25, 1.5];
        let mut z_eq = vec![99.0f64; queries_eq.len() * 4];
        let mut reg_eq = vec![REGION_NONE; queries_eq.len()];
        let mut st_eq = vec![3u8; queries_eq.len()];
        let mut jac_eq = vec![99.0f64; queries_eq.len() * 4];
        gpu_eq
            .eval_batch_host_warm_f64_into(
                &queries_eq,
                None,
                &mut z_eq,
                Some(&mut reg_eq),
                Some(&mut st_eq),
                Some(&mut jac_eq),
            )
            .expect("eval eq cas");
        for (q, &th) in queries_eq.iter().enumerate() {
            assert_eq!(st_eq[q], 0, "eq cascade missed at q={q}, theta={th}");
            assert_eq!(reg_eq[q], 0);
            let zq = &z_eq[q * 4..(q + 1) * 4];
            let jq = &jac_eq[q * 4..(q + 1) * 4];
            let kkt = empqp_core::linalg::verify_kkt_orig(
                &raw_eq,
                &[th],
                zq,
                &[0.0, 0.0, th, 1.0e-5 * th],
            );
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "eq cascade KKT {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            for i in 0..4 {
                assert!(zq[i].abs() <= 1e-11, "eq cascade z[{i}]={}", zq[i]);
                assert!(jq[i].abs() <= 1e-11, "eq cascade jac[{i}]={}", jq[i]);
            }
        }

        // Also verify Schur `xe0` / `xe` mismatch against orthonormal nullspace `z_unc` clears
        // `schur_ldp_well_conditioned_h`.
        let (raw_box, _) = make_2d_box_qp();
        let qp_box = SchurQpCore::try_from_raw(&raw_box).expect("box qp core");
        let ldp_box = build_whitened_ldp(&qp_box).expect("box ldp");
        assert!(schur_ldp_well_conditioned_h(&qp_box, &ldp_box));
        let mut qp_bad_xe = qp_box;
        qp_bad_xe.xe0[0] += 1.0e-9;
        assert!(
            !schur_ldp_well_conditioned_h(&qp_bad_xe, &ldp_box),
            "xe0 deviation > 1e-11 * (1 + ||z_unc||) must clear well_conditioned_h"
        );

        // Case 2: Large `H = 1e6 * I_2` with small `min_d ~ 4.2e-10` and `cond_ratio >= 1e-4`.
        // Scale-aware multiplier tolerance and error-amplification gating must prevent premature
        // rejection when a small negative perturbed LDLT multiplier (`~ -5e-5`) has tiny scaled
        // dual residual (`5e-5 / 1e6 = 5e-11 <= 1e-9`).
        let raw_lh = MpqpRaw {
            n: 2,
            m: 2,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0e6, 0.0, 0.0, 1.0e6],
            f: vec![-1.0, 0.0],
            f_th: vec![-1.0, -2.05e-7],
            a: vec![1.0, 0.0, 1.0, 2.05e-2],
            b: vec![0.0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.0],
            thmax: vec![1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_lh = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![0.5],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![0.0, 1.0],
            cheb_centers: vec![0.5],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 2],
            active_indices: vec![0, 1],
            f_z: vec![0.0, 0.0],
            g_z: vec![0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_lh = ExactSearchIndex::build(&sol_lh, Some(&raw_lh), &cfg).expect("build large H");
        let packed_lh = PackedCudaIndex::from_index(&idx_lh).expect("pack large H");
        assert!(
            packed_lh.has_qp_core
                && packed_lh.well_conditioned_ru
                && packed_lh.well_conditioned_h
                && !packed_lh.force_qr
        );

        let mut packed_lh_pert = packed_lh.clone();
        packed_lh_pert.ru0_f64[1] += 4.2025e-10 * 5.0e-5;

        let queries_lh = [0.0, 0.25, 0.5, 1.0];
        for (tag, pk) in [("exact", &packed_lh), ("perturbed_ru", &packed_lh_pert)] {
            let gpu_lh = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload large H");
            let mut z_lh = vec![99.0f64; queries_lh.len() * 2];
            let mut reg_lh = vec![REGION_NONE; queries_lh.len()];
            let mut st_lh = vec![3u8; queries_lh.len()];
            gpu_lh
                .eval_batch_host_warm_f64_into(
                    &queries_lh,
                    None,
                    &mut z_lh,
                    Some(&mut reg_lh),
                    Some(&mut st_lh),
                    None,
                )
                .expect("eval large H");
            for (q, &th) in queries_lh.iter().enumerate() {
                assert_eq!(st_lh[q], 0, "large H ({tag}) missed at q={q}, theta={th}");
                assert_eq!(reg_lh[q], 0);
                let zq = &z_lh[q * 2..(q + 1) * 2];
                let lam1 = 1.0e-5 * th;
                let lam0 = 1.0 + th - lam1;
                let kkt = empqp_core::linalg::verify_kkt_orig(&raw_lh, &[th], zq, &[lam0, lam1]);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "large H ({tag}) KKT {} > 1e-9 at theta={th}",
                    kkt.max_scaled
                );
                assert!(zq[0].abs() <= 1e-11 && zq[1].abs() <= 1e-11);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_high_kappa_h_small_angle_normal_preserved() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Case 1: `kappa(H) = 1e12` (`H = diag(1, 1e-10, 100)`) with a valid `1e-7` angle
        // inequality normal `a_1 = [1, 0, 1e-7]` relative to equality `a_0 = [1, 0, 0]`.
        // Orthogonal-nullspace zeroing must remain independent of `kappa(H)` and preserve `a_1`.
        let raw_small_angle = MpqpRaw {
            n: 3,
            m: 2,
            p: 1,
            n_eq: 1,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0e-10, 0.0, 0.0, 0.0, 100.0],
            f: vec![0.0, 0.0, 0.0],
            f_th: vec![0.0, 0.0, -100.0],
            a: vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0e-7],
            b: vec![0.0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.5],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        let sol_small_angle = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 3,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![1.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.5, 1.5],
            cheb_centers: vec![1.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![1],
            f_z: vec![0.0, 0.0, 0.0],
            g_z: vec![0.0, 0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_sa = ExactSearchIndex::build(&sol_small_angle, Some(&raw_small_angle), &cfg)
            .expect("build small-angle high-kappa");
        let packed_sa = PackedCudaIndex::from_index(&idx_sa).expect("pack small-angle high-kappa");
        assert!(packed_sa.has_qp_core);
        let au1_norm2 = packed_sa.a_u_f64[2] * packed_sa.a_u_f64[2]
            + packed_sa.a_u_f64[3] * packed_sa.a_u_f64[3];
        assert!(
            (au1_norm2 - 1.0).abs() <= 1e-12,
            "small-angle normal under kappa(H)=1e12 must not be zeroed, ||a_u[1]||^2={au1_norm2}"
        );
        let gpu_sa = CudaParetoTable::from_packed_on_device(&packed_sa, 0).expect("upload sa");

        let queries = [0.5, 0.8, 1.0, 1.5];
        let mut z_out = vec![99.0f64; queries.len() * 3];
        let mut reg_out = vec![REGION_NONE; queries.len()];
        let mut st_out = vec![3u8; queries.len()];
        gpu_sa
            .eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval sa");
        for (q, &th) in queries.iter().enumerate() {
            assert_eq!(st_out[q], 0, "small-angle high-kappa missed at theta={th}");
            assert_eq!(reg_out[q], 0);
            let zq = &z_out[q * 3..(q + 1) * 3];
            let lam1 = 1.0e9 * th;
            let kkt =
                empqp_core::linalg::verify_kkt_orig(&raw_small_angle, &[th], zq, &[-lam1, lam1]);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "small-angle high-kappa KKT {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            for &zi in zq {
                assert!(zi.abs() <= 1e-11, "expected z*=0, got {zq:?}");
            }
        }

        // Case 2a: Direct `build_whitened_ldp` check for orthogonal row `a_1 = [0, 0, 1]` under
        // `H = diag(1, 1e-15, 1e12)` (condition number `1e27`), ensuring `a_u[1]` is preserved.
        let mut qp_orth_direct =
            SchurQpCore::try_from_raw(&raw_small_angle).expect("base qp for direct ldp");
        qp_orth_direct.raw.h = vec![1.0, 0.0, 0.0, 0.0, 1.0e-15, 0.0, 0.0, 0.0, 1.0e12];
        qp_orth_direct.raw.a = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let ldp_orth = build_whitened_ldp(&qp_orth_direct).expect("build ldp kappa 1e27");
        let orth_norm2 = ldp_orth.a_u[2] * ldp_orth.a_u[2] + ldp_orth.a_u[3] * ldp_orth.a_u[3];
        assert!(
            (orth_norm2 - 1.0).abs() <= 1e-12,
            "orthogonal row under H=diag(1,1e-15,1e12) must not be zeroed, ||a_u[1]||^2={orth_norm2}"
        );
        assert!(
            (ldp_orth.row_norm2_exact[1] - 1.0e-12).abs() <= 1.0e-24,
            "unexpected whitened norm2 {}",
            ldp_orth.row_norm2_exact[1]
        );

        // Case 2b: Full GPU end-to-end verification for an orthogonal row `a_1 = [0, 0, 1]` under
        // the same `kappa(H) = 1e27` (`H = diag(1, 1e-13, 1e14)` where `SchurQpCore` builds).
        let raw_orth_gpu = MpqpRaw {
            n: 3,
            m: 2,
            p: 1,
            n_eq: 1,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0e-13, 0.0, 0.0, 0.0, 1.0e14],
            f: vec![0.0, 0.0, 0.0],
            f_th: vec![0.0, 0.0, -1.0e14],
            a: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            b: vec![0.0, 0.0],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.5],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        let idx_orth = ExactSearchIndex::build(&sol_small_angle, Some(&raw_orth_gpu), &cfg)
            .expect("build orth kappa 1e27");
        let packed_orth = PackedCudaIndex::from_index(&idx_orth).expect("pack orth kappa 1e27");
        assert!(packed_orth.has_qp_core);
        let au1_orth_n2 = packed_orth.a_u_f64[2] * packed_orth.a_u_f64[2]
            + packed_orth.a_u_f64[3] * packed_orth.a_u_f64[3];
        assert!(
            (au1_orth_n2 - 1.0).abs() <= 1e-12,
            "orthogonal row must remain unit-normalized, got {au1_orth_n2}"
        );
        let gpu_orth = CudaParetoTable::from_packed_on_device(&packed_orth, 0).expect("upload");
        z_out.fill(99.0);
        reg_out.fill(REGION_NONE);
        st_out.fill(3);
        gpu_orth
            .eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval orth");
        for (q, &th) in queries.iter().enumerate() {
            assert_eq!(st_out[q], 0, "orthogonal kappa 1e27 missed at theta={th}");
            assert_eq!(reg_out[q], 0);
            let zq = &z_out[q * 3..(q + 1) * 3];
            let kkt =
                empqp_core::linalg::verify_kkt_orig(&raw_orth_gpu, &[th], zq, &[0.0, 1.0e14 * th]);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "orthogonal kappa 1e27 KKT {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            for &zi in zq {
                assert!(zi.abs() <= 1e-11, "expected z*=0, got {zq:?}");
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_whitened_rhs_eft_large_offset_cancellation() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Case 1: Large offset `b_0 = b_1 = 1e9` with `f = [0, 0, -5e-8]`, `f_th = [0, 0, 1e-8]`.
        // Naive 53-bit `b_1 - dot(a_1, z_unc_c)` absorbs `5e-8` into the 1e9 ULP grid (`w0 = 0`)
        // and flips sign for `theta > 0`; 106-bit `eft_affine_sub` preserves `w0[1] = -5e-8`.
        let raw_w0 = MpqpRaw {
            n: 3,
            m: 2,
            p: 1,
            n_eq: 1,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0, -5.0e-8],
            f_th: vec![0.0, 0.0, 1.0e-8],
            a: vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            b: vec![1.0e9, 1.0e9],
            b_th: vec![0.0, 0.0],
            thmin: vec![0.0],
            thmax: vec![4.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0],
            meta_json: String::new(),
        };
        let sol_w0 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 3,
            m: 2,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![2.0],
            theta_scale: vec![2.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![0.0, 4.0],
            cheb_centers: vec![2.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![1],
            f_z: vec![0.0, 0.0, 0.0],
            g_z: vec![1.0e9, 0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_w0 = ExactSearchIndex::build(&sol_w0, Some(&raw_w0), &cfg).expect("build eft w0");
        let packed_w0 = PackedCudaIndex::from_index(&idx_w0).expect("pack eft w0");
        assert!(packed_w0.has_qp_core);
        assert!(
            packed_w0.w0_f64[1] < -4.9e-8 && (packed_w0.w0_f64[1] + 5.0e-8).abs() <= 1.0e-18,
            "106-bit EFT must preserve exact sign and value of w0[1] = -5e-8, got {:e}",
            packed_w0.w0_f64[1]
        );
        let gpu_w0 = CudaParetoTable::from_packed_on_device(&packed_w0, 0).expect("upload eft w0");

        let queries = [0.0, 0.5, 1.5, 2.5, 3.5, 4.0];
        let mut z_out = vec![99.0f64; queries.len() * 3];
        let mut reg_out = vec![REGION_NONE; queries.len()];
        let mut st_out = vec![3u8; queries.len()];
        gpu_w0
            .eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval eft w0");
        for (q, &th) in queries.iter().enumerate() {
            assert_eq!(st_out[q], 0, "eft w0 missed at q={q}, theta={th}");
            assert_eq!(reg_out[q], 0);
            let zq = &z_out[q * 3..(q + 1) * 3];
            let lam1 = (5.0 - th) * 1.0e-8;
            let lam0 = -1.0e9 - lam1;
            let kkt = empqp_core::linalg::verify_kkt_orig(&raw_w0, &[th], zq, &[lam0, lam1]);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "eft w0 KKT {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            assert!(
                (zq[0] - 1.0e9).abs() <= 1e-6 && zq[1].abs() <= 1e-12 && zq[2].abs() <= 1e-12,
                "eft w0 unexpected primal solution {zq:?} at theta={th}"
            );
        }

        // Case 2: Large cancelling `H * z0` in `f_red = Q2^T (f + H z0)` with `b_0 = b_1 = 1e9`,
        // `f = [0, 0, -5e-8, 0]`, `f_th = [0, 0, 1e-8, -1e4]` (`n = 4, n_eq = 2, n_red = 2, k = 1`,
        // exercising the whitened-LDP MGS2 QR path). Naive 53-bit `f + H z0` swallows `-5e-8` into
        // `1e9 - 1e9 = 0`; 106-bit `eft_affine_eval` preserves `f_red` and `w0[2]` across `[0, 4]`.
        let raw_fred = MpqpRaw {
            n: 4,
            m: 3,
            p: 1,
            n_eq: 2,
            k_th: 0,
            flags: 0,
            h: vec![
                2.0, 0.0, 1.0, 0.0, 0.0, 2.0, -1.0, 0.0, 1.0, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0e4,
            ],
            f: vec![0.0, 0.0, -5.0e-8, 0.0],
            f_th: vec![0.0, 0.0, 1.0e-8, -1.0e4],
            a: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            b: vec![1.0e9, 1.0e9, 0.0],
            b_th: vec![0.0, 0.0, 0.0],
            thmin: vec![0.0],
            thmax: vec![4.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: vec![0, 1],
            meta_json: String::new(),
        };
        let sol_fred = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 4,
            m: 3,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![2.0],
            theta_scale: vec![2.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![0.0, 4.0],
            cheb_centers: vec![2.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![2],
            f_z: vec![0.0, 0.0, 0.0, 1.0],
            g_z: vec![1.0e9, 1.0e9, 0.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_fred =
            ExactSearchIndex::build(&sol_fred, Some(&raw_fred), &cfg).expect("build eft f_red");
        let packed_fred = PackedCudaIndex::from_index(&idx_fred).expect("pack eft f_red");
        assert!(packed_fred.has_qp_core);
        let expected_w0_2 = -2.5e-8 * 2.0f64.sqrt();
        assert!(
            packed_fred.w0_f64[2] < -3.0e-8
                && (packed_fred.w0_f64[2] - expected_w0_2).abs() <= 1.0e-18,
            "106-bit EFT f_red must preserve w0[2] = {expected_w0_2:e}, got {:e}",
            packed_fred.w0_f64[2]
        );
        let gpu_fred =
            CudaParetoTable::from_packed_on_device(&packed_fred, 0).expect("upload eft f_red");

        let mut z_fred = vec![99.0f64; queries.len() * 4];
        reg_out.fill(REGION_NONE);
        st_out.fill(3);
        gpu_fred
            .eval_batch_host_warm_f64_into(
                &queries,
                None,
                &mut z_fred,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval eft f_red");
        for (q, &th) in queries.iter().enumerate() {
            assert_eq!(st_out[q], 0, "eft f_red missed at q={q}, theta={th}");
            assert_eq!(reg_out[q], 0);
            let zq = &z_fred[q * 4..(q + 1) * 4];
            let lam2 = (5.0 - th) * 1.0e-8;
            let kkt =
                empqp_core::linalg::verify_kkt_orig(&raw_fred, &[th], zq, &[-2.0e9, -2.0e9, lam2]);
            assert!(
                kkt.max_scaled <= 1.0e-9,
                "eft f_red KKT {} > 1e-9 at theta={th}",
                kkt.max_scaled
            );
            assert!(
                (zq[0] - 1.0e9).abs() <= 1e-6
                    && (zq[1] - 1.0e9).abs() <= 1e-6
                    && zq[2].abs() <= 1e-12
                    && (zq[3] - th).abs() <= 1e-11,
                "eft f_red unexpected primal solution {zq:?} at theta={th}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_fast_kkt_bypass_complementarity_and_unconstrained_cancellation() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Case 1: Complementarity counterexamples with small Hessian (`H = 0.01 I_2` and
        // `H = 1e-4 I_2` variants) and large active multipliers (`lam* ~ 9800`) where
        // `cond_ratio >= 1e-4` and `max_lam < 1e4` satisfy the Schur LDLT fast-trust checks,
        // but `comp_ub = max_lam * prim_act_ub / (1 + ||H||_inf)` exceeds the no-KKT bypass
        // threshold. The GPU certifier must disable the bypass, run full KKT verification,
        // and escalate to exact vertex-LU when Schur slack is perturbed.
        let comp_cases = [
            ("h_0.01_a_0.73", 0.01f64, 0.73f64, 9800.0f64),
            ("h_1e-4_a_0.073", 1.0e-4f64, 0.073f64, 9800.0f64),
            ("h_1e-4_a_0.73", 1.0e-4f64, 0.73f64, 98.0f64),
        ];
        for (tag, h_diag, a_scale, lam_base) in comp_cases {
            let eps_a = 0.0101f64;
            let a00 = a_scale;
            let a01 = a_scale * eps_a;
            let a10 = -a_scale;
            let a11 = a_scale * eps_a;
            let inv_h = 1.0 / h_diag;
            let m00 = inv_h * (a00 * a00 + a01 * a01);
            let m01 = inv_h * (a00 * a10 + a01 * a11);
            let m_row_sum = m00 + m01;
            let b0 = -m_row_sum * lam_base;
            let b_th = -m_row_sum;
            let raw = MpqpRaw {
                n: 2,
                m: 2,
                p: 1,
                n_eq: 0,
                k_th: 0,
                flags: 0,
                h: vec![h_diag, 0.0, 0.0, h_diag],
                f: vec![0.0, 0.0],
                f_th: vec![0.0, 0.0],
                a: vec![a00, a01, a10, a11],
                b: vec![b0, b0],
                b_th: vec![b_th, b_th],
                thmin: vec![0.0],
                thmax: vec![1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let z_slope_1 = -inv_h * (a01 + a11);
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 2,
                m: 2,
                p: 1,
                min_norm_radius: 1e-7,
                theta_center: vec![0.5],
                theta_scale: vec![0.5],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![0.0, 1.0],
                cheb_centers: vec![0.5],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 2],
                active_indices: vec![0, 1],
                f_z: vec![0.0, z_slope_1],
                g_z: vec![0.0, z_slope_1 * lam_base],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let idx = ExactSearchIndex::build(&sol, Some(&raw), &cfg).expect("build comp case");
            let packed = PackedCudaIndex::from_index(&idx).expect("pack comp case");
            assert!(
                packed.has_qp_core
                    && packed.well_conditioned_ru
                    && packed.well_conditioned_h
                    && !packed.force_qr,
                "{tag}: expected well-conditioned Schur fast path preconditions"
            );

            // Perturbed Schur slack would violate complementarity if the no-KKT bypass fired,
            // while full KKT + vertex-LU escalation must recover exact original KKT <= 1e-9.
            let mut packed_pert = packed.clone();
            packed_pert.ru0_f64[0] += 1.0e-7;

            let queries = [0.0, 0.5, 1.0];
            for (sub, pk) in [("exact", &packed), ("perturbed_ru0", &packed_pert)] {
                let gpu = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload comp");
                let mut z_out = vec![99.0f64; queries.len() * 2];
                let mut reg_out = vec![REGION_NONE; queries.len()];
                let mut st_out = vec![3u8; queries.len()];
                gpu.eval_batch_host_warm_f64_into(
                    &queries,
                    None,
                    &mut z_out,
                    Some(&mut reg_out),
                    Some(&mut st_out),
                    None,
                )
                .expect("eval comp");
                for (q, &th) in queries.iter().enumerate() {
                    assert_eq!(st_out[q], 0, "{tag}/{sub} missed at theta={th}");
                    assert_eq!(reg_out[q], 0);
                    let zq = &z_out[q * 2..(q + 1) * 2];
                    let lam = lam_base + th;
                    let kkt = empqp_core::linalg::verify_kkt_orig(&raw, &[th], zq, &[lam, lam]);
                    assert!(
                        kkt.max_scaled <= 1.0e-9,
                        "{tag}/{sub} KKT {} > 1e-9 at theta={th}",
                        kkt.max_scaled
                    );
                    let z1_true = z_slope_1 * lam;
                    assert!(
                        zq[0].abs() <= 1e-7 && (zq[1] - z1_true).abs() <= 1e-7,
                        "{tag}/{sub} unexpected primal {zq:?} vs [0, {z1_true}] at theta={th}"
                    );
                }
            }
        }

        // Case 2: Unconstrained coordinate large cancellation (`x_1` unconstrained with
        // `f_1 = -1e10, F_1 = +1e10` cancelling at `theta = 1`, while active `x_0 <= 0` has tiny
        // multiplier `lam_0 = 1e-4`). Even with `well_conditioned_ru` forced true on the device
        // table, the GPU certifier must independently block the no-KKT bypass via `max_x_abs_sum`
        // and `xe_stat_err`, verify full KKT, and reject corrupted unconstrained primal tables.
        let raw_unc = MpqpRaw {
            n: 2,
            m: 1,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![-1.0e-4, -1.0e10],
            f_th: vec![0.0, 1.0e10],
            a: vec![1.0, 0.0],
            b: vec![0.0],
            b_th: vec![0.0],
            thmin: vec![0.5],
            thmax: vec![1.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol_unc = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 1,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![1.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-0.5, 1.5],
            cheb_centers: vec![1.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 1],
            active_indices: vec![0],
            f_z: vec![0.0, -1.0e10],
            g_z: vec![0.0, 1.0e10],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx_unc = ExactSearchIndex::build(&sol_unc, Some(&raw_unc), &cfg).expect("build unc");
        let mut packed_unc = PackedCudaIndex::from_index(&idx_unc).expect("pack unc");
        assert!(packed_unc.has_qp_core && packed_unc.well_conditioned_h && !packed_unc.force_qr);
        // Force `well_conditioned_ru = true` to verify GPU independent interception regardless
        // of host conditioning flags.
        packed_unc.well_conditioned_ru = true;

        let queries_unc = [0.75, 1.0, 1.25];

        // 2a: Exact table with forced `well_conditioned_ru` certifies cleanly (KKT <= 1e-9).
        // 2b: Perturbed `xe0[1]` with intact `z_unc_c` must bypass-block, fail LDLT KKT, and
        //     escalate to QR to recover exact `z*` (KKT <= 1e-9).
        let mut packed_unc_pert = packed_unc.clone();
        packed_unc_pert.xe0_f64[1] += 1.0e-5;
        for (sub, pk) in [("exact", &packed_unc), ("perturbed_xe0", &packed_unc_pert)] {
            let gpu = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload unc");
            let mut z_out = vec![99.0f64; queries_unc.len() * 2];
            let mut reg_out = vec![REGION_NONE; queries_unc.len()];
            let mut st_out = vec![3u8; queries_unc.len()];
            gpu.eval_batch_host_warm_f64_into(
                &queries_unc,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval unc");
            for (q, &th) in queries_unc.iter().enumerate() {
                assert_eq!(st_out[q], 0, "unc/{sub} missed at theta={th}");
                assert_eq!(reg_out[q], 0);
                let zq = &z_out[q * 2..(q + 1) * 2];
                let kkt = empqp_core::linalg::verify_kkt_orig(&raw_unc, &[th], zq, &[1.0e-4]);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "unc/{sub} KKT {} > 1e-9 at theta={th}",
                    kkt.max_scaled
                );
            }
        }

        // 2c: Corrupt both `xe0[1]` and `z_unc_c[1]` so neither LDLT nor QR satisfies stationarity
        //     at `theta = 1.0` (`stat_rel ~ 3.3e-6 > 1e-9`). GPU must independently reject.
        let mut packed_unc_bad = packed_unc.clone();
        packed_unc_bad.xe0_f64[1] += 1.0e-5;
        packed_unc_bad.z_unc_c_f64[1] += 1.0e-5;
        let gpu_bad =
            CudaParetoTable::from_packed_on_device(&packed_unc_bad, 0).expect("upload unc bad");
        let mut z_bad = vec![99.0f64; 2];
        let mut reg_bad = vec![0u32; 1];
        let mut st_bad = vec![0u8; 1];
        gpu_bad
            .eval_batch_host_warm_f64_into(
                &[1.0],
                None,
                &mut z_bad,
                Some(&mut reg_bad),
                Some(&mut st_bad),
                None,
            )
            .expect("eval unc bad");
        assert_eq!(
            reg_bad[0], REGION_NONE,
            "corrupted unconstrained primal must be rejected rather than accepted via fast bypass"
        );
        assert_ne!(st_bad[0], 0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_pre_cancellation_ru_scale_avoids_spurious_early_reject() {
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        let n = 10usize;
        let p = 2usize;
        let lam_true = vec![0.1f64; n];
        // Queries along the cancellation diagonal `theta_0 == theta_1` where `b_th * theta = 0`
        // exactly, so `z* = 0` and `lam* = [0.1; 10]` remain optimal while pre-cancellation
        // `|130 * th_0| + |-130 * th_1| = 260 * t` grows up to `260`.
        let queries_with_zero = [
            0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 0.85, 0.85, 1.0, 1.0,
        ];
        let queries_cancel_only = [0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 0.85, 0.85, 1.0, 1.0];

        let make_bidiag = |a_scale: f64| -> (MpqpRaw, ExplicitSolution) {
            let mut h = vec![0.0f64; n * n];
            let mut a = vec![0.0f64; n * n];
            for i in 0..n {
                h[i * n + i] = 1.0;
                a[i * n + i] = a_scale;
                if i > 0 {
                    a[i * n + (i - 1)] = -1.35 * a_scale;
                }
            }
            let mut f = vec![0.0f64; n];
            for i in 0..n {
                for j in 0..n {
                    f[j] -= a[i * n + j] * lam_true[i];
                }
            }
            let mut b_th = vec![0.0f64; n * p];
            for i in 0..n {
                b_th[i * p] = 130.0;
                b_th[i * p + 1] = -130.0;
            }
            let raw = MpqpRaw {
                n,
                m: n,
                p,
                n_eq: 0,
                k_th: 0,
                flags: 0,
                h,
                f,
                f_th: vec![0.0; n * p],
                a,
                b: vec![0.0; n],
                b_th,
                thmin: vec![0.0, 0.0],
                thmax: vec![1.0, 1.0],
                ath: Vec::new(),
                bth: Vec::new(),
                eq: Vec::new(),
                meta_json: String::new(),
            };
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n,
                m: n,
                p,
                min_norm_radius: 1e-7,
                theta_center: vec![0.5, 0.5],
                theta_scale: vec![0.5, 0.5],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 4],
                a_reg: vec![-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0],
                b_reg: vec![0.0, 1.0, 0.0, 1.0],
                cheb_centers: vec![0.5, 0.5],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, n as u64],
                active_indices: (0..n as u32).collect(),
                f_z: vec![0.0; n * p],
                g_z: vec![0.0; n],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            (raw, sol)
        };

        // Case 1: 10D bidiagonal `A = 1e-6 * L` with cancelling `b_th = [130, -130]` at
        // `theta = [1, 1]` (`cond_ratio ~ 1.19e-4 >= 1e-4`, `min_d = 1e-12`, `l_inv_ub ~ 54.6`).
        // Verify zero domain misses and KKT <= 1e-9 across Stage 4/5 both with domain box
        // (`max_ru_est`) and without domain box (per-query pre-cancellation `ru_abs_i`).
        let (raw_small, sol_small) = make_bidiag(1.0e-6);
        let idx_small =
            ExactSearchIndex::build(&sol_small, Some(&raw_small), &cfg).expect("build bidiag");
        let packed_small = PackedCudaIndex::from_index(&idx_small).expect("pack bidiag");
        assert!(
            packed_small.has_qp_core
                && packed_small.well_conditioned_ru
                && packed_small.well_conditioned_h
                && !packed_small.force_qr
        );
        let mut packed_small_nobox = packed_small.clone();
        packed_small_nobox.dom_lo_f64.clear();
        packed_small_nobox.dom_hi_f64.clear();

        // Case 2: 10D bidiagonal `A = 0.25 * L` (`err_amp ~ 4.77e4 <= 1e5`) with cancelling
        // `b_th = [130, -130]` and perturbed `ru0[9]` so LDLT fails KKT (`> 1e-6`). Post-cancel
        // `|ru_i| ~ 0` would satisfy `err_amp * (1 + |ru_i|) <= 1e5`, whereas pre-cancellation
        // `ru_scale >= 260` raises the product above `1e5` and disables early rejection; Stage 4/5
        // must recover the exact primal solution with zero domain misses and KKT <= 1e-9.
        let (raw_med, sol_med) = make_bidiag(0.25);
        let idx_med =
            ExactSearchIndex::build(&sol_med, Some(&raw_med), &cfg).expect("build bidiag med");
        let mut packed_med = PackedCudaIndex::from_index(&idx_med).expect("pack bidiag med");
        assert!(
            packed_med.has_qp_core
                && packed_med.well_conditioned_ru
                && packed_med.well_conditioned_h
                && !packed_med.force_qr
        );
        packed_med.ru0_f64[n - 1] += 5.0e-5;
        let mut packed_med_nobox = packed_med.clone();
        packed_med_nobox.dom_lo_f64.clear();
        packed_med_nobox.dom_hi_f64.clear();

        let recover_bidiag_lam = |raw: &MpqpRaw, a_scale: f64, zq: &[f64]| -> Vec<f64> {
            let mut lam = vec![0.0f64; n];
            for i in (0..n).rev() {
                let mut rhs = -(zq[i] + raw.f[i]);
                if i + 1 < n {
                    rhs -= (-1.35 * a_scale) * lam[i + 1];
                }
                lam[i] = rhs / a_scale;
            }
            lam
        };

        for (tag, a_scale, raw, pk, queries) in [
            (
                "bidiag_1e-6_box",
                1.0e-6f64,
                &raw_small,
                &packed_small,
                &queries_with_zero[..],
            ),
            (
                "bidiag_1e-6_nobox",
                1.0e-6f64,
                &raw_small,
                &packed_small_nobox,
                &queries_with_zero[..],
            ),
            (
                "bidiag_0.25_pert_box",
                0.25f64,
                &raw_med,
                &packed_med,
                &queries_with_zero[..],
            ),
            (
                "bidiag_0.25_pert_nobox",
                0.25f64,
                &raw_med,
                &packed_med_nobox,
                &queries_cancel_only[..],
            ),
        ] {
            let nq = queries.len() / p;
            let d_th = DeviceBuffer::from_slice(queries).expect("d_th");
            let d_prev = DeviceBuffer::from_slice(&vec![0u32; nq]).expect("d_prev");
            let gpu = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload bidiag");

            // Cold Pass-2 path (Stage 4/5) and warm-start escalation path must both certify every
            // cancelling query with zero domain misses and original KKT <= 1e-9.
            for use_warm in [false, true] {
                let mut d_z = DeviceBuffer::<f64>::alloc(nq * n).expect("d_z");
                let mut d_reg = DeviceBuffer::<u32>::alloc(nq).expect("d_reg");
                let timing = gpu
                    .eval_batch_device_warm_f64(
                        &d_th,
                        nq,
                        use_warm.then_some(&d_prev),
                        &mut d_z,
                        Some(&mut d_reg),
                        None,
                        true,
                    )
                    .expect("device eval bidiag");
                assert!(
                    timing.n_p2_retry <= nq as u32,
                    "{tag} (warm={use_warm}): invalid retry count {}",
                    timing.n_p2_retry
                );
                let z_dev = d_z.to_vec().expect("z_dev");
                let reg_dev = d_reg.to_vec().expect("reg_dev");
                for q in 0..nq {
                    let th = &queries[q * p..(q + 1) * p];
                    assert_eq!(
                        reg_dev[q], 0,
                        "{tag} (warm={use_warm}): device missed at q={q}, theta={th:?}"
                    );
                    let zq = &z_dev[q * n..(q + 1) * n];
                    let lam_rec = recover_bidiag_lam(raw, a_scale, zq);
                    let kkt = empqp_core::linalg::verify_kkt_orig(raw, th, zq, &lam_rec);
                    assert!(
                        kkt.max_scaled <= 1.0e-9,
                        "{tag} (warm={use_warm}): device KKT {} > 1e-9 at q={q}, theta={th:?}",
                        kkt.max_scaled
                    );
                    if (th[0] - 1.0).abs() < 1e-12 || a_scale >= 0.1 {
                        let kkt_true = empqp_core::linalg::verify_kkt_orig(raw, th, zq, &lam_true);
                        assert!(
                            kkt_true.max_scaled <= 1.0e-9,
                            "{tag} (warm={use_warm}): exact-escalation KKT {} > 1e-9 at theta={th:?}",
                            kkt_true.max_scaled
                        );
                        for &zi in zq {
                            assert!(
                                zi.abs() <= 1.0e-9,
                                "{tag} (warm={use_warm}): expected z*=0, got {zq:?} at theta={th:?}"
                            );
                        }
                    }
                }
            }

            let mut z_host = vec![99.0f64; nq * n];
            let mut reg_host = vec![REGION_NONE; nq];
            let mut st_host = vec![3u8; nq];
            gpu.eval_batch_host_warm_f64_into(
                queries,
                None,
                &mut z_host,
                Some(&mut reg_host),
                Some(&mut st_host),
                None,
            )
            .expect("host eval bidiag");
            for q in 0..nq {
                let th = &queries[q * p..(q + 1) * p];
                assert_eq!(st_host[q], 0, "{tag}: host missed at q={q}, theta={th:?}");
                assert_eq!(reg_host[q], 0);
                let zq = &z_host[q * n..(q + 1) * n];
                let lam_rec = recover_bidiag_lam(raw, a_scale, zq);
                let kkt = empqp_core::linalg::verify_kkt_orig(raw, th, zq, &lam_rec);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{tag}: host KKT {} > 1e-9 at q={q}, theta={th:?}",
                    kkt.max_scaled
                );
                if (th[0] - 1.0).abs() < 1e-12 || a_scale >= 0.1 {
                    let kkt_true = empqp_core::linalg::verify_kkt_orig(raw, th, zq, &lam_true);
                    assert!(
                        kkt_true.max_scaled <= 1.0e-9,
                        "{tag}: exact-escalation host KKT {} > 1e-9 at theta={th:?}",
                        kkt_true.max_scaled
                    );
                    for &zi in zq {
                        assert!(
                            zi.abs() <= 1.0e-9,
                            "{tag}: expected host z*=0, got {zq:?} at theta={th:?}"
                        );
                    }
                }
            }
        }
    }

    /// Build an 18D strictly convex mpQP (`n = 18`, `m = 18`, `p = 6`) where `A` is dense unit
    /// lower-triangular with `A[i, j] = +0.7` (`j < i`), so Higham's M-matrix bound explodes
    /// (`cond_raw ~ 1.5e-9 < 2e-4`) while exact Banach certification proves `cond_ratio >= 1e-4`
    /// and `inv_norm_ub <= 10.0`. Exercises `kMaxN = 20`, `kMaxP = 6`, and offline Banach BF16.
    fn make_18d_banach_precert_qp() -> (MpqpRaw, ExplicitSolution) {
        let n = 18usize;
        let m = 18usize;
        let p = 6usize;
        let mut h = vec![0.0f64; n * n];
        let mut a = vec![0.0f64; m * n];
        for i in 0..n {
            h[i * n + i] = 1.0;
            a[i * n + i] = 1.0;
            for j in 0..i {
                a[i * n + j] = 0.7;
            }
        }
        let mut f = vec![0.0f64; n];
        let mut f_th = vec![0.0f64; n * p];
        for j in 0..n {
            let mut col_sum = 0.0f64;
            for i in 0..m {
                col_sum += a[i * n + j];
            }
            f[j] = -0.2 * col_sum;
            f_th[j * p..(j + 1) * p].fill(-0.01 * col_sum);
        }
        let mut a_reg = vec![0.0f64; 2 * p * p];
        let b_reg = vec![1.0f64; 2 * p];
        for d in 0..p {
            a_reg[(2 * d) * p + d] = -1.0;
            a_reg[(2 * d + 1) * p + d] = 1.0;
        }
        let raw = MpqpRaw {
            n,
            m,
            p,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h,
            f,
            f_th,
            a,
            b: vec![0.0; m],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 1,
            region_halfspace_offsets: vec![0, (2 * p) as u64],
            a_reg,
            b_reg,
            cheb_centers: vec![0.0; p],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, m as u64],
            active_indices: (0..m as u32).collect(),
            f_z: vec![0.0; n * p],
            g_z: vec![0.0; n],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        (raw, sol)
    }

    #[test]
    fn test_stationarity_bounds_passthrough_and_banach_bf16_packing() {
        use empqp_online::index::preprocess::CompactActiveSets;

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // 1. Well-conditioned 2D box: stationarity bounds pass through directly and Banach BF16 stays 0 B.
        let (raw_box, sol_box) = make_2d_box_qp();
        let idx_box = ExactSearchIndex::build(&sol_box, Some(&raw_box), &cfg).expect("build box");
        let qp_box = idx_box.qp_core().expect("box qp core");
        let packed_box = PackedCudaIndex::from_index(&idx_box).expect("pack box");
        assert_eq!(packed_box.well_conditioned_h, qp_box.well_conditioned_h);
        assert_eq!(packed_box.max_ru_est, qp_box.max_ru_est);
        assert_eq!(packed_box.g_max_abs, qp_box.g_max_abs);
        assert_eq!(packed_box.g_stat_err, qp_box.g_stat_err);
        assert_eq!(packed_box.xe_stat_err, qp_box.xe_stat_err);
        assert!(
            packed_box.leaf_ldlt_banach_bf16.is_empty(),
            "well-conditioned 2D partition must allocate 0 B for leaf_ldlt_banach_bf16"
        );

        // 2. 18D dense lower-triangular QP: M-matrix overestimates, offline Banach BF16 triggers
        //    and packs cleanly into `leaf_ldlt_banach_bf16` (4 B/CR) in BVH leaf order.
        let (raw18, sol18) = make_18d_banach_precert_qp();
        let idx18 = ExactSearchIndex::build(&sol18, Some(&raw18), &cfg).expect("build 18d");
        let qp18 = idx18.qp_core().expect("18d qp core");
        let packed18 = PackedCudaIndex::from_index(&idx18).expect("pack 18d");
        assert!(packed18.well_conditioned_ru && packed18.well_conditioned_h);
        assert_eq!(packed18.g_max_abs, qp18.g_max_abs);
        assert_eq!(packed18.g_stat_err, qp18.g_stat_err);
        assert_eq!(packed18.xe_stat_err, qp18.xe_stat_err);
        assert_eq!(packed18.leaf_ldlt_banach_bf16.len(), 1);
        let hint = packed18.leaf_ldlt_banach_bf16[0];
        let (cond_lb, inv_ub) = CompactActiveSets::decode_ldlt_banach_bf16(hint)
            .expect("18d dense L must receive valid BF16 Banach certificate");
        assert!(
            cond_lb >= 1.0e-4 && inv_ub.is_finite() && inv_ub > 0.0 && inv_ub < 20.0,
            "unexpected 18d Banach bounds: cond_lb={cond_lb:e}, inv_ub={inv_ub:e}"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_stationarity_bounds_fail_closed_and_banach_bf16_gpu_cert() {
        use empqp_online::index::preprocess::CompactActiveSets;

        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0);
        cfg.threads = 1;

        // Part A: Stationarity-bound fail-closed validation (NaN / Inf / negative) and falsifiable
        // symmetrization deviation bound `2 * N * g_stat_err * g_max_abs * lam_l1`.
        let (raw_box, sol_box) = make_2d_box_qp();
        let idx_box = ExactSearchIndex::build(&sol_box, Some(&raw_box), &cfg).expect("build box");
        let base_box = PackedCudaIndex::from_index(&idx_box).expect("pack box");
        assert!(base_box.well_conditioned_ru && base_box.well_conditioned_h);

        let probes_box = [-1.5, -1.5, -1.5, 0.2, 0.0, 0.0, 1.5, -0.3, 1.5, 1.5];
        let nq_box = probes_box.len() / 2;
        let cases: [(&str, fn(&mut PackedCudaIndex)); 5] = [
            ("nan_g_stat_err", |p| p.g_stat_err = f64::NAN),
            ("inf_xe_stat_err", |p| p.xe_stat_err = f64::INFINITY),
            ("neg_g_max_abs", |p| p.g_max_abs = -1.0),
            ("neg_g_stat_err", |p| p.g_stat_err = -1.0e-12),
            ("sym_bound_blocks_corrupted_g", |p| {
                // `stat_ub = 1.5e-10 / 2 = 7.5e-11 <= 2.5e-10` still passes, while the
                // symmetrization term `2 * 2 * 1.5e-10 * 1.0 * lam_l1 >= 3.0e-10 > 2.5e-10`
                // forces full KKT verification and vertex-LU recovery of corrupted `g_f64[0]`.
                p.g_stat_err = 1.5e-10;
                p.g_f64[0] += 1.0e-3;
            }),
        ];
        for (tag, mutate) in cases {
            let mut pk = base_box.clone();
            mutate(&mut pk);
            let gpu = CudaParetoTable::from_packed_on_device(&pk, 0).expect("upload mutated stat");
            let mut z_out = vec![99.0f64; nq_box * 2];
            let mut reg_out = vec![REGION_NONE; nq_box];
            let mut st_out = vec![3u8; nq_box];
            gpu.eval_batch_host_warm_f64_into(
                &probes_box,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                None,
            )
            .expect("eval mutated stat");
            for q in 0..nq_box {
                assert_eq!(st_out[q], 0, "{tag}: missed at q={q}");
                let th0 = probes_box[q * 2];
                let th1 = probes_box[q * 2 + 1];
                let exp0 = th0.clamp(-1.0, 1.0);
                let exp1 = th1.clamp(-1.0, 1.0);
                assert!(
                    (z_out[q * 2] - exp0).abs() <= 1e-11
                        && (z_out[q * 2 + 1] - exp1).abs() <= 1e-11,
                    "{tag}: wrong z at q={q}: got ({}, {}), want ({exp0}, {exp1})",
                    z_out[q * 2],
                    z_out[q * 2 + 1]
                );
            }
        }

        // Part B: 18D Banach BF16 3-state GPU pre-certification + kMaxN=20 + kMaxP=6 +
        // 48-query Stage-5 24-bit Morton sort (`n_miss > 32`) + blk=32 shared Top-K.
        let (raw18, sol18) = make_18d_banach_precert_qp();
        let idx18 = ExactSearchIndex::build(&sol18, Some(&raw18), &cfg).expect("build 18d");
        let packed18 = PackedCudaIndex::from_index(&idx18).expect("pack 18d");
        assert_eq!(packed18.leaf_ldlt_banach_bf16.len(), 1);

        let nq18 = 48usize;
        let mut queries18 = Vec::with_capacity(nq18 * 6);
        for q in 0..nq18 {
            for d in 0..6 {
                let s = (((q * 7 + d * 13) % 41) as f64) / 20.0 - 1.0;
                queries18.push(s.clamp(-0.95, 0.95));
            }
        }
        let d_th18 = DeviceBuffer::from_slice(&queries18).expect("d_th18");

        let mut pk_uncert = packed18.clone();
        pk_uncert.leaf_ldlt_banach_bf16[0] = CompactActiveSets::BANACH_BF16_UNCERTIFIED;
        let mut pk_not_comp = packed18.clone();
        pk_not_comp.leaf_ldlt_banach_bf16[0] = CompactActiveSets::BANACH_BF16_NOT_COMPUTED;
        let mut pk_empty = packed18.clone();
        pk_empty.leaf_ldlt_banach_bf16.clear();
        let mut pk_corrupt = packed18.clone();
        pk_corrupt.leaf_ldlt_banach_bf16[0] = 0xBF80_0000u32;

        for (tag, pk) in [
            ("banach_valid_bf16", &packed18),
            ("banach_uncertified", &pk_uncert),
            ("banach_not_computed", &pk_not_comp),
            ("banach_null_table", &pk_empty),
            ("banach_corrupt_bits", &pk_corrupt),
        ] {
            let gpu = CudaParetoTable::from_packed_on_device(pk, 0).expect("upload 18d");
            let mut d_z = DeviceBuffer::<f64>::alloc(nq18 * 18).expect("d_z18");
            let mut d_reg = DeviceBuffer::<u32>::alloc(nq18).expect("d_reg18");
            let timing = gpu
                .eval_batch_device_warm_f64(
                    &d_th18,
                    nq18,
                    None,
                    &mut d_z,
                    Some(&mut d_reg),
                    None,
                    true,
                )
                .expect("eval 18d device");
            assert_eq!(
                timing.n_p2_miss as usize, nq18,
                "{tag}: expected all {nq18} queries to traverse Stage-5 Morton+BVH+Cert"
            );
            let z_vec = d_z.to_vec().expect("z18");
            let reg_vec = d_reg.to_vec().expect("reg18");
            for q in 0..nq18 {
                assert_eq!(reg_vec[q], 0, "{tag}: missed at q={q}");
                let th = &queries18[q * 6..(q + 1) * 6];
                let zq = &z_vec[q * 18..(q + 1) * 18];
                let lam_val = 0.2 + 0.01 * th.iter().sum::<f64>();
                let lam = vec![lam_val; 18];
                let kkt = empqp_core::linalg::verify_kkt_orig(&raw18, th, zq, &lam);
                assert!(
                    kkt.max_scaled <= 1.0e-9,
                    "{tag}: KKT {} > 1e-9 at q={q}",
                    kkt.max_scaled
                );
                for &zi in zq {
                    assert!(zi.abs() <= 1e-10, "{tag}: expected z*=0, got {zi:e}");
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_pareto_boundary_limits_n32_p32_and_active_set_64() {
        // 1. Exact GPU Pareto dimension boundary: n == 32, p == 32 with SchurQpCore.
        let n = MAX_PARETO_DIM;
        let p = MAX_PARETO_DIM;
        let m = 2usize;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            h[i * n + i] = 2.0;
        }
        let mut f_th = vec![0.0f64; n * p];
        for i in 0..n {
            f_th[i * p + i] = -2.0;
        }
        let mut a = vec![0.0f64; m * n];
        a[0] = 1.0;
        a[n] = -1.0;
        let raw32 = MpqpRaw {
            n,
            m,
            p,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h,
            f: vec![0.0; n],
            f_th,
            a,
            b: vec![0.4, 0.4],
            b_th: vec![0.0; m * p],
            thmin: vec![-1.0; p],
            thmax: vec![1.0; p],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        // Region 0: theta_0 in [-0.4, 0.4] (unconstrained, z* = theta)
        // Region 1: theta_0 in [0.4, 1.0] (z_0 = 0.4, z_{1..31} = theta_{1..31})
        // Region 2: theta_0 in [-1.0, -0.4] (z_0 = -0.4, z_{1..31} = theta_{1..31})
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut offsets = vec![0u64];
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        let bands = [
            (-0.4, 0.4, 0usize),
            (0.4, 1.0, 1usize),
            (-1.0, -0.4, 2usize),
        ];
        for &(lo0, hi0, kind) in &bands {
            for j in 0..p {
                let (lo, hi) = if j == 0 { (lo0, hi0) } else { (-1.0, 1.0) };
                let mut r_lo = vec![0.0; p];
                r_lo[j] = -1.0;
                a_reg.extend_from_slice(&r_lo);
                b_reg.push(-lo);
                let mut r_hi = vec![0.0; p];
                r_hi[j] = 1.0;
                a_reg.extend_from_slice(&r_hi);
                b_reg.push(hi);
            }
            offsets.push(b_reg.len() as u64);
            let mut cc = vec![0.0; p];
            cc[0] = 0.5 * (lo0 + hi0);
            cheb_centers.extend_from_slice(&cc);
            cheb_radii.push(0.5 * (hi0 - lo0));
            let mut fz_r = vec![0.0; n * p];
            for i in 0..n {
                if !(i == 0 && kind != 0) {
                    fz_r[i * p + i] = 1.0;
                }
            }
            let mut gz_r = vec![0.0; n];
            if kind == 1 {
                gz_r[0] = 0.4;
            } else if kind == 2 {
                gz_r[0] = -0.4;
            }
            f_z.extend_from_slice(&fz_r);
            g_z.extend_from_slice(&gz_r);
        }
        let sol32 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n,
            m,
            p,
            min_norm_radius: 1e-7,
            theta_center: vec![0.0; p],
            theta_scale: vec![1.0; p],
            n_regions: 3,
            region_halfspace_offsets: offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![0; 3],
            active_offsets: vec![0, 0, 1, 2],
            active_indices: vec![0, 1],
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let mut cfg = IndexBuildConfig::for_mode(IndexMode::ParetoSlim);
        cfg.hot_k = Some(0); // Force Pass-2 SchurQpCore certification at n=32, p=32!
        cfg.threads = 1;
        let idx32 = ExactSearchIndex::build(&sol32, Some(&raw32), &cfg).expect("build 32d");
        let gpu32 = CudaParetoTable::from_index(&idx32).expect("upload 32d");
        let mut probes = Vec::with_capacity(9 * p);
        for (idx_q, th0) in [-0.8, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.5, f64::NAN]
            .iter()
            .enumerate()
        {
            for j in 0..p {
                probes.push(if j == 0 {
                    *th0
                } else {
                    (((idx_q * 7 + j * 11) % 19) as f64 / 10.0) - 0.9
                });
            }
        }
        let mut z_out = vec![0.0f64; 9 * n];
        let mut reg_out = vec![REGION_NONE; 9];
        let mut st_out = vec![3u8; 9];
        let mut jac_out = vec![0.0f64; 9 * n * p];
        gpu32
            .eval_batch_host_warm_f64_into(
                &probes,
                None,
                &mut z_out,
                Some(&mut reg_out),
                Some(&mut st_out),
                Some(&mut jac_out),
            )
            .expect("eval 32d");
        for q in 0..7 {
            assert_eq!(st_out[q], 0, "expected hit at q={q}");
            let th_q = &probes[q * p..(q + 1) * p];
            let z_q = &z_out[q * n..(q + 1) * n];
            let exp0 = th_q[0].clamp(-0.4, 0.4);
            assert!((z_q[0] - exp0).abs() <= 1e-12);
            for i in 1..n {
                assert!((z_q[i] - th_q[i]).abs() <= 1e-12);
            }
        }
        assert_eq!(reg_out[7], REGION_NONE);
        assert_eq!(reg_out[8], REGION_NONE);

        // 2. Exact primal-degenerate active-set boundary: |W_r| == 64 (MAX_PARETO_DEG_ACTIVE_SET).
        let m64 = 68usize;
        let mut a64 = Vec::with_capacity(m64 * 2);
        let mut b64 = Vec::with_capacity(m64);
        for i in 0..m64 {
            if i < MAX_PARETO_DEG_ACTIVE_SET {
                a64.extend_from_slice(&[1.0, 0.0]);
                b64.push(1.0);
            } else {
                a64.extend_from_slice(&[-1.0, 0.0]);
                b64.push(5.0);
            }
        }
        let raw64 = MpqpRaw {
            n: 2,
            m: m64,
            p: 1,
            n_eq: 0,
            k_th: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0],
            a: a64,
            b: b64,
            b_th: vec![0.0; m64],
            thmin: vec![1.5],
            thmax: vec![2.5],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let sol64 = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: m64,
            p: 1,
            min_norm_radius: 1e-7,
            theta_center: vec![2.0],
            theta_scale: vec![0.5],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![-1.0, 1.0],
            b_reg: vec![-1.5, 2.5],
            cheb_centers: vec![2.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, MAX_PARETO_DEG_ACTIVE_SET as u64],
            active_indices: (0..MAX_PARETO_DEG_ACTIVE_SET as u32).collect(),
            f_z: vec![0.0, 0.0],
            g_z: vec![1.0, 0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };
        let idx64 = ExactSearchIndex::build(&sol64, Some(&raw64), &cfg).expect("build |W|=64");
        let gpu64 = CudaParetoTable::from_index(&idx64).expect("upload |W|=64");
        let q64 = [1.6f64, 2.0, 2.4];
        let out64 = gpu64.eval_batch_host_f64(&q64).expect("eval |W|=64");
        for i in 0..3 {
            assert_eq!(out64.status[i], EvalStatus::HitExplicit);
            assert_eq!(out64.regions[i], 0);
            assert!((out64.z[2 * i] - 1.0).abs() <= 1e-12);
            assert!(out64.z[2 * i + 1].abs() <= 1e-12);
        }
    }
}
