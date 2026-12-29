//! GPU-accelerated million-point batch explicit mpQP/mpLP evaluator (`empqp-cuda`).
//!
//! # Architectural Boundary
//! Provides a zero-external-dependency Rust + CUDA evaluation engine mirroring
//! [`empqp_online::ExplicitEvaluator`]'s normalized FBBT + Flat BVH + Halfspace Feasibility +
//! Affine Law mathematics across three precision modes (`F32`, `F64`, and `MixedF32F64`) and
//! two automatically selected GPU execution paths:
//! 1. **Shared-Memory Resident Grid-Stride Kernel**: Loads small/medium explicit tables once per
//!    block into `__shared__` memory (using dynamic opt-in shared memory where supported) to avoid
//!    repeated global table reads and achieve high batch throughput.
//! 2. **Global / L2 Flat-BVH Kernel**: Handles large critical-region tables up to millions of
//!    regions in device VRAM with BVH-leaf-ordered coalesced memory layouts and cooperative shared
//!    I/O tiling.
//!
//! When compiled without `--features cuda` (default on macOS/ARM/CI), all types and host layout
//! builders compile cleanly with zero warnings and GPU entrypoints return
//! [`CudaError::NotBuiltWithCuda`].

pub mod c_api;
mod ffi;
pub mod layout;
pub mod pareto;

use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use empqp_core::types::{EvalStatus, ExplicitSolution};

pub use layout::{CudaPrecision, PackedCudaTable, REGION_NONE};
pub use pareto::{
    CudaIndexMemoryReport, CudaParetoTable, CudaParetoTiming, PackedCudaIndex, PinnedHostBuffer,
};

/// Automatic GPU kernel execution path chosen at table upload time based on device shared memory.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CudaKernelPath {
    /// Entire explicit search table resident in `__shared__` memory with grid-stride loop.
    SharedMemoryResident = 0,
    /// Global/L2-cached flat BVH with cooperative shared-memory I/O tiling.
    GlobalL2FlatBvh = 1,
}

impl CudaKernelPath {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::SharedMemoryResident,
            _ => Self::GlobalL2FlatBvh,
        }
    }
}

/// Hardware summary of a CUDA GPU device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub sm_count: i32,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub max_smem_per_block: i32,
    pub max_smem_optin: i32,
    pub l2_cache_bytes: i32,
    pub total_vram_bytes: u64,
}

/// Detailed H2D / Kernel / D2H timing breakdown returned by GPU batch evaluations.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CudaTiming {
    /// Host-to-device pinned DMA transfer duration (ms; `0.0` for device-pointer zero-copy calls).
    pub h2d_ms: f64,
    /// Pure GPU kernel execution duration measured by CUDA events (ms).
    pub kernel_ms: f64,
    /// Device-to-host pinned DMA transfer duration (ms; `0.0` for device-pointer zero-copy calls).
    pub d2h_ms: f64,
    /// End-to-end wall time including staging copies and synchronization (ms).
    pub total_ms: f64,
    /// Pure GPU kernel throughput (`n_batch / (kernel_ms * 1e-3)`).
    pub kernel_qps_per_sec: f64,
    /// End-to-end throughput (`n_batch / (total_ms * 1e-3)`).
    pub qps_per_sec: f64,
}

impl CudaTiming {
    #[inline]
    pub fn from_ms(
        h2d_ms: f64,
        kernel_ms: f64,
        d2h_ms: f64,
        total_ms: f64,
        n_batch: usize,
    ) -> Self {
        let nb = n_batch as f64;
        let kernel_qps_per_sec = if kernel_ms > 0.0 {
            nb / (kernel_ms * 1.0e-3)
        } else {
            0.0
        };
        let qps_per_sec = if total_ms > 0.0 {
            nb / (total_ms * 1.0e-3)
        } else {
            0.0
        };
        Self {
            h2d_ms,
            kernel_ms,
            d2h_ms,
            total_ms,
            kernel_qps_per_sec,
            qps_per_sec,
        }
    }
}

/// Errors returned by `empqp-cuda` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// Crate was compiled without `--features cuda`.
    NotBuiltWithCuda,
    /// Invalid user argument, dimension mismatch, or precision mismatch.
    InvalidInput(String),
    /// Underlying CUDA runtime error code and diagnostic message.
    CudaRuntime { code: i32, message: String },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBuiltWithCuda => {
                write!(f, "empqp-cuda was built without --features cuda")
            }
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::CudaRuntime { code, message } => {
                write!(f, "CUDA runtime error {code}: {message}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

/// Owned FP32 batch evaluation output returned by [`CudaExplicitTable::eval_batch_host_f32`].
#[derive(Clone, Debug, PartialEq)]
pub struct CudaBatchOutputF32 {
    /// Row-major `[n_batch * n]` primal decision vectors `z*(theta)`.
    pub z: Vec<f32>,
    /// Per-query matched original region index `[n_batch]` (`REGION_NONE` on miss).
    pub regions: Vec<u32>,
    /// Per-query evaluation status `[n_batch]`.
    pub status: Vec<EvalStatus>,
    /// Optional row-major `[n_batch * n * p]` active Jacobian `F_z = dz*/dtheta`.
    pub jacobian: Option<Vec<f32>>,
    /// H2D / Kernel / D2H timing and QPs/s throughput breakdown.
    pub timing: CudaTiming,
}

/// Owned FP64 / Mixed-certified batch output returned by [`CudaExplicitTable::eval_batch_host_f64`].
#[derive(Clone, Debug, PartialEq)]
pub struct CudaBatchOutputF64 {
    /// Row-major `[n_batch * n]` primal decision vectors `z*(theta)`.
    pub z: Vec<f64>,
    /// Per-query matched original region index `[n_batch]` (`REGION_NONE` on miss).
    pub regions: Vec<u32>,
    /// Per-query evaluation status `[n_batch]`.
    pub status: Vec<EvalStatus>,
    /// Optional row-major `[n_batch * n * p]` active Jacobian `F_z = dz*/dtheta`.
    pub jacobian: Option<Vec<f64>>,
    /// H2D / Kernel / D2H timing and QPs/s throughput breakdown.
    pub timing: CudaTiming,
}

/// Decode a raw `u8` GPU status code into [`EvalStatus`].
#[inline]
pub fn status_from_u8(code: u8) -> EvalStatus {
    match code {
        0 => EvalStatus::HitExplicit,
        1 => EvalStatus::HitNearestRegion,
        2 => EvalStatus::HitOnlineFallback,
        3 => EvalStatus::OutOfDomain,
        4 => EvalStatus::Infeasible,
        _ => EvalStatus::NumericalError,
    }
}

#[cfg(feature = "cuda")]
fn check_cuda(code: i32) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe {
        let ptr = ffi::empqp_cuda_error_string(code);
        if ptr.is_null() {
            "unknown CUDA error".to_string()
        } else {
            std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Err(CudaError::CudaRuntime { code, message })
}

/// Returns `true` iff compiled with `--features cuda` and at least one CUDA GPU is visible.
pub fn is_cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        let mut count = 0i32;
        let rc = unsafe { ffi::empqp_cuda_get_device_count(&mut count) };
        rc == 0 && count > 0
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Query the number of visible CUDA devices.
pub fn device_count() -> Result<i32, CudaError> {
    #[cfg(feature = "cuda")]
    {
        let mut count = 0i32;
        check_cuda(unsafe { ffi::empqp_cuda_get_device_count(&mut count) })?;
        Ok(count)
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(CudaError::NotBuiltWithCuda)
    }
}

/// Query hardware properties for CUDA device `device_id`.
pub fn device_info(device_id: i32) -> Result<CudaDeviceInfo, CudaError> {
    #[cfg(feature = "cuda")]
    {
        let mut raw = ffi::EmpqpCudaDeviceInfoRaw {
            name: [0; 256],
            device_id: 0,
            sm_count: 0,
            compute_major: 0,
            compute_minor: 0,
            max_smem_per_block: 0,
            max_smem_optin: 0,
            l2_cache_bytes: 0,
            total_vram_bytes: 0,
        };
        check_cuda(unsafe { ffi::empqp_cuda_get_device_info(device_id, &mut raw) })?;
        let name = unsafe {
            std::ffi::CStr::from_ptr(raw.name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        Ok(CudaDeviceInfo {
            device_id: raw.device_id,
            name,
            sm_count: raw.sm_count,
            compute_major: raw.compute_major,
            compute_minor: raw.compute_minor,
            max_smem_per_block: raw.max_smem_per_block,
            max_smem_optin: raw.max_smem_optin,
            l2_cache_bytes: raw.l2_cache_bytes,
            total_vram_bytes: raw.total_vram_bytes,
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device_id;
        Err(CudaError::NotBuiltWithCuda)
    }
}

/// Synchronize the active CUDA device.
pub fn device_synchronize() -> Result<(), CudaError> {
    #[cfg(feature = "cuda")]
    {
        check_cuda(unsafe { ffi::empqp_cuda_device_sync() })
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err(CudaError::NotBuiltWithCuda)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for plain-old-data numeric types that are sound to initialize from
/// arbitrary zeroed or uninitialized GPU/DMA bit patterns.
pub trait CudaPod: sealed::Sealed + Copy + 'static {}

macro_rules! impl_cuda_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            impl CudaPod for $t {}
        )*
    };
}

impl_cuda_pod!(f32, f64, u8, i8, u16, i16, u32, i32, u64, i64);

/// RAII GPU device buffer for zero-copy Rust tests and VRAM-resident benchmarks.
pub struct DeviceBuffer<T: CudaPod> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: CudaPod> DeviceBuffer<T> {
    /// Allocate `len` uninitialized elements of `T` in GPU VRAM.
    pub fn alloc(len: usize) -> Result<Self, CudaError> {
        #[cfg(feature = "cuda")]
        {
            let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
                CudaError::InvalidInput("device buffer byte size overflow".into())
            })?;
            let mut ptr = std::ptr::null_mut();
            if bytes > 0 {
                check_cuda(unsafe { ffi::empqp_cuda_malloc(&mut ptr, bytes) })?;
            }
            Ok(Self {
                ptr,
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

    /// Allocate and upload a host slice into GPU VRAM.
    pub fn from_slice(src: &[T]) -> Result<Self, CudaError> {
        let buf = Self::alloc(src.len())?;
        buf.copy_from_host(src)?;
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
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    pub fn copy_from_host(&self, src: &[T]) -> Result<(), CudaError> {
        #[cfg(feature = "cuda")]
        {
            if src.len() != self.len {
                return Err(CudaError::InvalidInput(format!(
                    "copy_from_host len {} != device buffer len {}",
                    src.len(),
                    self.len
                )));
            }
            let bytes = self.len * std::mem::size_of::<T>();
            if bytes > 0 {
                check_cuda(unsafe {
                    ffi::empqp_cuda_memcpy_h2d(self.ptr, src.as_ptr() as *const c_void, bytes)
                })?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = src;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), CudaError> {
        #[cfg(feature = "cuda")]
        {
            if dst.len() != self.len {
                return Err(CudaError::InvalidInput(format!(
                    "copy_to_host len {} != device buffer len {}",
                    dst.len(),
                    self.len
                )));
            }
            let bytes = self.len * std::mem::size_of::<T>();
            if bytes > 0 {
                check_cuda(unsafe {
                    ffi::empqp_cuda_memcpy_d2h(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes)
                })?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = dst;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    pub fn to_vec(&self) -> Result<Vec<T>, CudaError>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }
}

impl<T: CudaPod> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::empqp_cuda_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// GPU-resident explicit mpQP/mpLP lookup table with RAII device memory management.
pub struct CudaExplicitTable {
    n: usize,
    p: usize,
    n_regions: usize,
    n_bvh_nodes: usize,
    n_halfspaces: usize,
    precision: CudaPrecision,
    kernel_path: CudaKernelPath,
    has_primal_laws: bool,
    n_isolated_regions: usize,
    max_bvh_depth: u32,
    vram_bytes: u64,
    smem_bytes: u64,
    #[cfg(feature = "cuda")]
    raw: *mut ffi::EmpqpCudaDeviceTable,
    #[cfg(feature = "cuda")]
    host_staging_lock: Mutex<()>,
}

// SAFETY: Device table weights are immutable after upload; host-staged calls serialize mutation of
// cached pinned/device staging buffers via `host_staging_lock`.
unsafe impl Send for CudaExplicitTable {}
unsafe impl Sync for CudaExplicitTable {}

#[cfg(feature = "cuda")]
impl Drop for CudaExplicitTable {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::empqp_cuda_table_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl CudaExplicitTable {
    /// Pack an [`ExplicitSolution`] and upload it to CUDA device `0` with default tolerance.
    pub fn from_solution(
        solution: &ExplicitSolution,
        precision: CudaPrecision,
    ) -> Result<Self, CudaError> {
        Self::from_solution_on_device(solution, precision, precision.default_tol(), 0)
    }

    /// Pack an [`ExplicitSolution`] and upload it to CUDA device `0` with an explicit normalized tolerance.
    pub fn from_solution_with_tol(
        solution: &ExplicitSolution,
        precision: CudaPrecision,
        tol: f64,
    ) -> Result<Self, CudaError> {
        Self::from_solution_on_device(solution, precision, tol, 0)
    }

    /// Pack an [`ExplicitSolution`] and upload it to `device_id` with an explicit normalized tolerance.
    pub fn from_solution_on_device(
        solution: &ExplicitSolution,
        precision: CudaPrecision,
        tol: f64,
        device_id: i32,
    ) -> Result<Self, CudaError> {
        let packed = PackedCudaTable::from_solution(solution, precision, tol)
            .map_err(CudaError::InvalidInput)?;
        Self::from_packed_on_device(&packed, device_id)
    }

    /// Upload a pre-packed [`PackedCudaTable`] to `device_id`.
    pub fn from_packed_on_device(
        packed: &PackedCudaTable,
        device_id: i32,
    ) -> Result<Self, CudaError> {
        #[cfg(feature = "cuda")]
        {
            let slice_or_null_f32 = |v: &[f32]| -> *const f32 {
                if v.is_empty() {
                    std::ptr::null()
                } else {
                    v.as_ptr()
                }
            };
            let slice_or_null_f64 = |v: &[f64]| -> *const f64 {
                if v.is_empty() {
                    std::ptr::null()
                } else {
                    v.as_ptr()
                }
            };
            let slice_or_null_u32 = |v: &[u32]| -> *const u32 {
                if v.is_empty() {
                    std::ptr::null()
                } else {
                    v.as_ptr()
                }
            };

            let host = ffi::EmpqpCudaHostTableRaw {
                n: packed.n,
                p: packed.p,
                n_regions: packed.n_regions,
                n_bvh_nodes: packed.n_bvh_nodes,
                n_internal_nodes: packed.n_internal_nodes,
                n_halfspaces: packed.n_halfspaces,
                precision: packed.precision as u32,
                has_primal_laws: u32::from(packed.has_primal_laws),
                max_bvh_depth: packed.max_bvh_depth,
                tol_f64: packed.tol_f64,
                strict_cutoff_f64: packed.strict_cutoff_f64,
                tol_f32: packed.tol_f32,
                screen_tol_f32: packed.screen_tol_f32,
                strict_cutoff_f32: packed.strict_cutoff_f32,
                theta_center_f64: slice_or_null_f64(&packed.theta_center_f64),
                theta_inv_scale_f64: slice_or_null_f64(&packed.theta_inv_scale_f64),
                theta_center_f32: slice_or_null_f32(&packed.theta_center_f32),
                theta_inv_scale_f32: slice_or_null_f32(&packed.theta_inv_scale_f32),
                bvh_meta: slice_or_null_u32(&packed.bvh_meta),
                reg_hs_start: slice_or_null_u32(&packed.reg_hs_start),
                reg_hs_len_iso: slice_or_null_u32(&packed.reg_hs_len_iso),
                reg_orig_id: slice_or_null_u32(&packed.reg_orig_id),
                bvh_bounds_f32: slice_or_null_f32(&packed.bvh_bounds_f32),
                bvh_slabs_f32: slice_or_null_f32(&packed.bvh_slabs_f32),
                reg_bounds_f32: slice_or_null_f32(&packed.reg_bounds_f32),
                halfspaces_f32: slice_or_null_f32(&packed.halfspaces_f32),
                laws_f32: slice_or_null_f32(&packed.laws_f32),
                bvh_bounds_f64: slice_or_null_f64(&packed.bvh_bounds_f64),
                bvh_slabs_f64: slice_or_null_f64(&packed.bvh_slabs_f64),
                reg_bounds_f64: slice_or_null_f64(&packed.reg_bounds_f64),
                halfspaces_f64: slice_or_null_f64(&packed.halfspaces_f64),
                laws_f64: slice_or_null_f64(&packed.laws_f64),
            };

            let mut raw = std::ptr::null_mut();
            check_cuda(unsafe { ffi::empqp_cuda_table_create(&host, device_id, &mut raw) })?;

            let kernel_path =
                CudaKernelPath::from_u32(unsafe { ffi::empqp_cuda_table_kernel_path(raw) });
            let vram_bytes = unsafe { ffi::empqp_cuda_table_vram_bytes(raw) };
            let smem_bytes = unsafe { ffi::empqp_cuda_table_smem_bytes(raw) };

            Ok(Self {
                n: packed.n as usize,
                p: packed.p as usize,
                n_regions: packed.n_regions as usize,
                n_bvh_nodes: packed.n_bvh_nodes as usize,
                n_halfspaces: packed.n_halfspaces as usize,
                precision: packed.precision,
                kernel_path,
                has_primal_laws: packed.has_primal_laws,
                n_isolated_regions: packed.n_isolated_regions,
                max_bvh_depth: packed.max_bvh_depth,
                vram_bytes,
                smem_bytes,
                raw,
                host_staging_lock: Mutex::new(()),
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
    pub fn p(&self) -> usize {
        self.p
    }

    #[inline]
    pub fn n_regions(&self) -> usize {
        self.n_regions
    }

    #[inline]
    pub fn n_bvh_nodes(&self) -> usize {
        self.n_bvh_nodes
    }

    #[inline]
    pub fn n_halfspaces(&self) -> usize {
        self.n_halfspaces
    }

    #[inline]
    pub fn precision(&self) -> CudaPrecision {
        self.precision
    }

    #[inline]
    pub fn kernel_path(&self) -> CudaKernelPath {
        self.kernel_path
    }

    #[inline]
    pub fn has_primal_laws(&self) -> bool {
        self.has_primal_laws
    }

    #[inline]
    pub fn n_isolated_regions(&self) -> usize {
        self.n_isolated_regions
    }

    #[inline]
    pub fn max_bvh_depth(&self) -> u32 {
        self.max_bvh_depth
    }

    #[inline]
    pub fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    #[inline]
    pub fn smem_bytes(&self) -> u64 {
        self.smem_bytes
    }

    fn validate_host_io_slices<T>(
        &self,
        thetas: &[T],
        out_z: &[T],
        out_regions: &Option<&mut [u32]>,
        out_status_raw: &Option<&mut [u8]>,
        out_fz: &Option<&mut [T]>,
    ) -> Result<usize, CudaError> {
        if !thetas.len().is_multiple_of(self.p) {
            return Err(CudaError::InvalidInput(format!(
                "thetas len {} is not a multiple of p={}",
                thetas.len(),
                self.p
            )));
        }
        let n_batch = thetas.len() / self.p;
        let expected_z = n_batch
            .checked_mul(self.n)
            .ok_or_else(|| CudaError::InvalidInput("n_batch * n overflow".into()))?;
        if out_z.len() != expected_z {
            return Err(CudaError::InvalidInput(format!(
                "out_z len {} != n_batch * n ({expected_z})",
                out_z.len()
            )));
        }
        if let Some(r) = out_regions {
            if r.len() != n_batch {
                return Err(CudaError::InvalidInput("out_regions len mismatch".into()));
            }
        }
        if let Some(s) = out_status_raw {
            if s.len() != n_batch {
                return Err(CudaError::InvalidInput("out_status len mismatch".into()));
            }
        }
        if let Some(fz) = out_fz {
            let expected_fz = expected_z
                .checked_mul(self.p)
                .ok_or_else(|| CudaError::InvalidInput("n_batch * n * p overflow".into()))?;
            if fz.len() != expected_fz {
                return Err(CudaError::InvalidInput("out_fz len mismatch".into()));
            }
        }
        Ok(n_batch)
    }

    fn validate_device_batch_bytes<T>(
        &self,
        n_batch: usize,
        d_region_ids_opt: *mut u32,
        d_fz_out_opt: *mut T,
    ) -> Result<(), CudaError> {
        let elem = std::mem::size_of::<T>();
        if n_batch
            .checked_mul(self.p)
            .and_then(|v| v.checked_mul(elem))
            .is_none()
            || n_batch
                .checked_mul(self.n)
                .and_then(|v| v.checked_mul(elem))
                .is_none()
            || (!d_fz_out_opt.is_null()
                && n_batch
                    .checked_mul(self.n)
                    .and_then(|v| v.checked_mul(self.p))
                    .and_then(|v| v.checked_mul(elem))
                    .is_none())
            || (!d_region_ids_opt.is_null()
                && n_batch.checked_mul(std::mem::size_of::<u32>()).is_none())
        {
            return Err(CudaError::InvalidInput(
                "device batch byte size overflow".into(),
            ));
        }
        Ok(())
    }

    fn eval_batch_host_alloc<T: Copy + Default>(
        &self,
        thetas: &[T],
        with_jacobian: bool,
        run_into: impl FnOnce(
            &[T],
            &mut [T],
            Option<&mut [u32]>,
            Option<&mut [u8]>,
            Option<&mut [T]>,
        ) -> Result<CudaTiming, CudaError>,
    ) -> Result<
        (
            Vec<T>,
            Vec<u32>,
            Vec<EvalStatus>,
            Option<Vec<T>>,
            CudaTiming,
        ),
        CudaError,
    > {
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
        let mut z = vec![T::default(); z_len];
        let mut regions = vec![REGION_NONE; n_batch];
        let mut raw_status = vec![3u8; n_batch];
        let mut fz = if with_jacobian {
            let fz_len = z_len
                .checked_mul(self.p)
                .ok_or_else(|| CudaError::InvalidInput("n_batch * n * p overflow".into()))?;
            Some(vec![T::default(); fz_len])
        } else {
            None
        };
        let timing = run_into(
            thetas,
            &mut z,
            Some(&mut regions),
            Some(&mut raw_status),
            fz.as_deref_mut(),
        )?;
        let status = raw_status.into_iter().map(status_from_u8).collect();
        Ok((z, regions, status, fz, timing))
    }

    /// Evaluate a row-major FP32 host batch `[n_batch * p]` with pinned H2D/D2H staging.
    pub fn eval_batch_host_f32(&self, thetas: &[f32]) -> Result<CudaBatchOutputF32, CudaError> {
        self.eval_batch_host_f32_impl(thetas, false)
    }

    /// Evaluate a row-major FP32 host batch `[n_batch * p]` and export active Jacobians `F_z` `[n_batch * n * p]`.
    pub fn eval_batch_with_jacobian_f32(
        &self,
        thetas: &[f32],
    ) -> Result<CudaBatchOutputF32, CudaError> {
        self.eval_batch_host_f32_impl(thetas, true)
    }

    fn eval_batch_host_f32_impl(
        &self,
        thetas: &[f32],
        with_jacobian: bool,
    ) -> Result<CudaBatchOutputF32, CudaError> {
        if self.precision != CudaPrecision::F32 {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_host_f32 requires CudaPrecision::F32, table is {:?}",
                self.precision
            )));
        }
        let (z, regions, status, jacobian, timing) =
            self.eval_batch_host_alloc(thetas, with_jacobian, |th, oz, r, s, fz| {
                self.eval_batch_host_f32_into_raw(th, oz, r, s, fz)
            })?;
        Ok(CudaBatchOutputF32 {
            z,
            regions,
            status,
            jacobian,
            timing,
        })
    }

    /// Allocation-free FP32 host-staged evaluation writing into caller-provided slices.
    pub fn eval_batch_host_f32_into_raw(
        &self,
        thetas: &[f32],
        out_z: &mut [f32],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_fz: Option<&mut [f32]>,
    ) -> Result<CudaTiming, CudaError> {
        if self.precision != CudaPrecision::F32 {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_host_f32 requires CudaPrecision::F32, table is {:?}",
                self.precision
            )));
        }
        let n_batch =
            self.validate_host_io_slices(thetas, out_z, &out_regions, &out_status_raw, &out_fz)?;
        #[cfg(feature = "cuda")]
        {
            let _guard = self
                .host_staging_lock
                .lock()
                .map_err(|_| CudaError::InvalidInput("host staging lock poisoned".into()))?;
            let mut raw_t = ffi::EmpqpCudaTimingRaw::default();
            let reg_ptr = out_regions.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let st_ptr = out_status_raw.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let fz_ptr = out_fz.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            check_cuda(unsafe {
                ffi::empqp_cuda_eval_batch_host_f32(
                    self.raw,
                    thetas.as_ptr(),
                    n_batch,
                    out_z.as_mut_ptr(),
                    reg_ptr,
                    st_ptr,
                    fz_ptr,
                    &mut raw_t,
                )
            })?;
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
            let _ = n_batch;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    /// Evaluate a row-major FP64 / Mixed-certified host batch `[n_batch * p]` with pinned staging.
    pub fn eval_batch_host_f64(&self, thetas: &[f64]) -> Result<CudaBatchOutputF64, CudaError> {
        self.eval_batch_host_f64_impl(thetas, false)
    }

    /// Evaluate a row-major FP64 / Mixed-certified host batch and export active Jacobians `F_z` `[n_batch * n * p]`.
    pub fn eval_batch_with_jacobian_f64(
        &self,
        thetas: &[f64],
    ) -> Result<CudaBatchOutputF64, CudaError> {
        self.eval_batch_host_f64_impl(thetas, true)
    }

    fn eval_batch_host_f64_impl(
        &self,
        thetas: &[f64],
        with_jacobian: bool,
    ) -> Result<CudaBatchOutputF64, CudaError> {
        if !matches!(
            self.precision,
            CudaPrecision::F64 | CudaPrecision::MixedF32F64
        ) {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_host_f64 requires F64 or MixedF32F64, table is {:?}",
                self.precision
            )));
        }
        let (z, regions, status, jacobian, timing) =
            self.eval_batch_host_alloc(thetas, with_jacobian, |th, oz, r, s, fz| {
                self.eval_batch_host_f64_into_raw(th, oz, r, s, fz)
            })?;
        Ok(CudaBatchOutputF64 {
            z,
            regions,
            status,
            jacobian,
            timing,
        })
    }

    /// Allocation-free FP64 / Mixed-certified host-staged evaluation writing into caller slices.
    pub fn eval_batch_host_f64_into_raw(
        &self,
        thetas: &[f64],
        out_z: &mut [f64],
        out_regions: Option<&mut [u32]>,
        out_status_raw: Option<&mut [u8]>,
        out_fz: Option<&mut [f64]>,
    ) -> Result<CudaTiming, CudaError> {
        if !matches!(
            self.precision,
            CudaPrecision::F64 | CudaPrecision::MixedF32F64
        ) {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_host_f64 requires F64 or MixedF32F64, table is {:?}",
                self.precision
            )));
        }
        let n_batch =
            self.validate_host_io_slices(thetas, out_z, &out_regions, &out_status_raw, &out_fz)?;
        #[cfg(feature = "cuda")]
        {
            let _guard = self
                .host_staging_lock
                .lock()
                .map_err(|_| CudaError::InvalidInput("host staging lock poisoned".into()))?;
            let mut raw_t = ffi::EmpqpCudaTimingRaw::default();
            let reg_ptr = out_regions.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let st_ptr = out_status_raw.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            let fz_ptr = out_fz.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            check_cuda(unsafe {
                ffi::empqp_cuda_eval_batch_host_f64(
                    self.raw,
                    thetas.as_ptr(),
                    n_batch,
                    out_z.as_mut_ptr(),
                    reg_ptr,
                    st_ptr,
                    fz_ptr,
                    &mut raw_t,
                )
            })?;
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
            let _ = n_batch;
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    /// Zero-copy GPU-resident FP32 batch evaluation directly on CUDA device pointers (0 PCIe transfer).
    ///
    /// Pass `record_timing = false` for pure asynchronous launch on `cuda_stream` (ideal for PyTorch /
    /// Isaac Lab / MJX CUDA graphs). Pass `record_timing = true` to measure exact GPU kernel time via
    /// CUDA events and synchronize `cuda_stream`.
    ///
    /// # Safety
    /// All non-null pointers must be valid device allocations on the table's CUDA device with
    /// lengths `[n_batch * p]`, `[n_batch * n]`, `[n_batch]`, `[n_batch]`, and `[n_batch * n * p]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_batch_device_ptr_f32(
        &self,
        d_theta: *const f32,
        n_batch: usize,
        d_z_out: *mut f32,
        d_region_ids_opt: *mut u32,
        d_status_opt: *mut u8,
        d_fz_out_opt: *mut f32,
        cuda_stream: *mut c_void,
        record_timing: bool,
    ) -> Result<CudaTiming, CudaError> {
        if self.precision != CudaPrecision::F32 {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_device_ptr_f32 requires F32, table is {:?}",
                self.precision
            )));
        }
        self.validate_device_batch_bytes(n_batch, d_region_ids_opt, d_fz_out_opt)?;
        #[cfg(feature = "cuda")]
        {
            let mut raw_t = ffi::EmpqpCudaTimingRaw::default();
            let t_ptr = if record_timing {
                &mut raw_t as *mut ffi::EmpqpCudaTimingRaw
            } else {
                std::ptr::null_mut()
            };
            check_cuda(ffi::empqp_cuda_eval_batch_device_f32(
                self.raw,
                d_theta,
                n_batch,
                d_z_out,
                d_region_ids_opt,
                d_status_opt,
                d_fz_out_opt,
                cuda_stream,
                t_ptr,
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
            let _ = (d_theta, d_z_out, d_status_opt, cuda_stream, record_timing);
            Err(CudaError::NotBuiltWithCuda)
        }
    }

    /// Zero-copy GPU-resident FP64 / Mixed-certified batch evaluation directly on CUDA device pointers.
    ///
    /// # Safety
    /// All non-null pointers must be valid device allocations on the table's CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_batch_device_ptr_f64(
        &self,
        d_theta: *const f64,
        n_batch: usize,
        d_z_out: *mut f64,
        d_region_ids_opt: *mut u32,
        d_status_opt: *mut u8,
        d_fz_out_opt: *mut f64,
        cuda_stream: *mut c_void,
        record_timing: bool,
    ) -> Result<CudaTiming, CudaError> {
        if !matches!(
            self.precision,
            CudaPrecision::F64 | CudaPrecision::MixedF32F64
        ) {
            return Err(CudaError::InvalidInput(format!(
                "eval_batch_device_ptr_f64 requires F64 or MixedF32F64, table is {:?}",
                self.precision
            )));
        }
        self.validate_device_batch_bytes(n_batch, d_region_ids_opt, d_fz_out_opt)?;
        #[cfg(feature = "cuda")]
        {
            let mut raw_t = ffi::EmpqpCudaTimingRaw::default();
            let t_ptr = if record_timing {
                &mut raw_t as *mut ffi::EmpqpCudaTimingRaw
            } else {
                std::ptr::null_mut()
            };
            check_cuda(ffi::empqp_cuda_eval_batch_device_f64(
                self.raw,
                d_theta,
                n_batch,
                d_z_out,
                d_region_ids_opt,
                d_status_opt,
                d_fz_out_opt,
                cuda_stream,
                t_ptr,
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
            let _ = (d_theta, d_z_out, d_status_opt, cuda_stream, record_timing);
            Err(CudaError::NotBuiltWithCuda)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empqp_core::types::{ProblemClass, SolveDiagnostics, SolveStatus};

    fn make_synthetic_2d_solution(center_shift: f64, scale: f64) -> ExplicitSolution {
        // 4 quadrants of [center - scale, center + scale]^2:
        // R0: x <= c, y <= c;  R1: x >= c, y <= c;  R2: x <= c, y >= c;  R3: x >= c, y >= c
        // Law on Rk: z0 = (k+1)*theta_0 - 0.5*theta_1 + 0.1*k, z1 = -0.25*theta_0 + (k+2)*theta_1 - 0.3
        let c = center_shift;
        let lo = c - scale;
        let hi = c + scale;
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut offsets = vec![0u64];
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();

        let boxes = [
            (lo, c, lo, c),
            (c, hi, lo, c),
            (lo, c, c, hi),
            (c, hi, c, hi),
        ];

        for (k, &(x0, x1, y0, y1)) in boxes.iter().enumerate() {
            // -x <= -x0, x <= x1, -y <= -y0, y <= y1
            a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
            b_reg.extend_from_slice(&[-x0, x1, -y0, y1]);
            offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
            cheb_radii.push(0.5);

            let kf = k as f64;
            // F_z (n=2, p=2) row-major
            f_z.extend_from_slice(&[kf + 1.0, -0.5, -0.25, kf + 2.0]);
            g_z.extend_from_slice(&[0.1 * kf, -0.3]);
        }

        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1e-7,
            theta_center: vec![c, c],
            theta_scale: vec![scale, scale],
            n_regions: 4,
            region_halfspace_offsets: offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![0u32; 4],
            active_offsets: vec![0, 0, 0, 0, 0],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    #[test]
    fn host_packing_works_cross_platform() {
        let sol = make_synthetic_2d_solution(1.0e5, 2.5);
        for prec in [
            CudaPrecision::F32,
            CudaPrecision::F64,
            CudaPrecision::MixedF32F64,
        ] {
            let packed = PackedCudaTable::from_solution(&sol, prec, prec.default_tol())
                .expect("pack failed");
            assert_eq!(packed.n, 2);
            assert_eq!(packed.p, 2);
            assert_eq!(packed.n_regions, 4);
            assert_eq!(packed.n_isolated_regions, 4);
            assert!(packed.n_bvh_nodes >= 1);
            assert_eq!(packed.n_halfspaces, 16);
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn non_cuda_build_returns_clean_error() {
        let sol = make_synthetic_2d_solution(0.0, 1.0);
        assert!(!is_cuda_available());
        assert_eq!(device_count(), Err(CudaError::NotBuiltWithCuda));
        let err = CudaExplicitTable::from_solution(&sol, CudaPrecision::F32)
            .err()
            .expect("expected NotBuiltWithCuda");
        assert_eq!(err, CudaError::NotBuiltWithCuda);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_synthetic_parity_and_jacobian() {
        use empqp_online::ExplicitEvaluator;

        let sol = make_synthetic_2d_solution(1.0e5, 2.5);
        let cpu = ExplicitEvaluator::new(sol.clone());

        let mut thetas_f64 = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                let ux = -1.1 + 2.2 * (ix as f64 + 0.37) / 20.0;
                let uy = -1.1 + 2.2 * (iy as f64 + 0.61) / 20.0;
                thetas_f64.push(1.0e5 + 2.5 * ux);
                thetas_f64.push(1.0e5 + 2.5 * uy);
            }
        }
        // Include NaN fail-closed case
        thetas_f64.push(f64::NAN);
        thetas_f64.push(1.0e5);

        let cpu_res = cpu.evaluate_batch(&thetas_f64);
        let nq = thetas_f64.len() / 2;

        for prec in [CudaPrecision::F64, CudaPrecision::MixedF32F64] {
            let tbl = CudaExplicitTable::from_solution(&sol, prec).expect("upload");
            assert_eq!(tbl.kernel_path(), CudaKernelPath::SharedMemoryResident);
            let out = tbl.eval_batch_with_jacobian_f64(&thetas_f64).expect("eval");
            let jac = out.jacobian.as_ref().expect("jac");
            for q in 0..nq {
                assert_eq!(out.status[q], cpu_res.status[q], "status mismatch at q={q}");
                assert_eq!(
                    out.regions[q], cpu_res.regions[q],
                    "region mismatch at q={q}"
                );
                for i in 0..2 {
                    let err = (out.z[q * 2 + i] - cpu_res.z[q * 2 + i]).abs();
                    assert!(err <= 1.0e-10, "z err {err} at q={q}, i={i}");
                }
                if out.status[q] == EvalStatus::HitExplicit {
                    let r = out.regions[q] as usize;
                    let (fz_ref, _) = sol.region_law(r).unwrap();
                    for k in 0..4 {
                        let je = (jac[q * 4 + k] - fz_ref[k]).abs();
                        assert!(je <= 1.0e-12, "jac err {je}");
                    }
                }
            }
        }

        // Pure F32 check on unshifted box
        let sol0 = make_synthetic_2d_solution(0.0, 2.5);
        let cpu0 = ExplicitEvaluator::new(sol0.clone());
        let mut th0_f64 = Vec::new();
        let mut th0_f32 = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                let x = -2.4 + 4.8 * (ix as f64 + 0.37) / 20.0;
                let y = -2.4 + 4.8 * (iy as f64 + 0.61) / 20.0;
                th0_f64.extend_from_slice(&[x, y]);
                th0_f32.extend_from_slice(&[x as f32, y as f32]);
            }
        }
        let cpu0_res = cpu0.evaluate_batch(&th0_f64);
        let tbl32 =
            CudaExplicitTable::from_solution(&sol0, CudaPrecision::F32).expect("upload f32");
        assert_eq!(tbl32.kernel_path(), CudaKernelPath::SharedMemoryResident);
        let out32 = tbl32
            .eval_batch_with_jacobian_f32(&th0_f32)
            .expect("eval f32");
        for q in 0..(th0_f32.len() / 2) {
            assert_eq!(out32.status[q], cpu0_res.status[q]);
            for i in 0..2 {
                let err = ((out32.z[q * 2 + i] as f64) - cpu0_res.z[q * 2 + i]).abs();
                assert!(err <= 1.0e-4, "f32 err {err} at q={q}");
            }
        }
    }

    #[test]
    fn extreme_norm_halfspaces_and_subnormal_scale_validation() {
        // Extreme norms (1e200 and 1e-200) must normalize without overflow/underflow or silent drop.
        let mut sol = make_synthetic_2d_solution(0.0, 2.0);
        // Scale region 0, halfspace 0 by 1e200 and halfspace 1 by 1e-200
        sol.a_reg[0] *= 1.0e200;
        sol.a_reg[1] *= 1.0e200;
        sol.b_reg[0] *= 1.0e200;
        sol.a_reg[2] *= 1.0e-200;
        sol.a_reg[3] *= 1.0e-200;
        sol.b_reg[1] *= 1.0e-200;

        for prec in [
            CudaPrecision::F32,
            CudaPrecision::F64,
            CudaPrecision::MixedF32F64,
        ] {
            let packed = PackedCudaTable::from_solution(&sol, prec, prec.default_tol())
                .expect("extreme-norm halfspace pack failed");
            assert_eq!(packed.n_halfspaces, 16);
            assert!(packed.halfspaces_f32.iter().all(|v| v.is_finite()));
            assert!(packed.halfspaces_f64.iter().all(|v| v.is_finite()));
        }

        // True zero-norm infeasible row (0 * theta <= -1.0) must NOT be dropped as trivially satisfied.
        let mut sol_infeas = make_synthetic_2d_solution(0.0, 2.0);
        sol_infeas.a_reg[0] = 0.0;
        sol_infeas.a_reg[1] = 0.0;
        sol_infeas.b_reg[0] = -1.0;
        let packed_inf = PackedCudaTable::from_solution(
            &sol_infeas,
            CudaPrecision::F64,
            CudaPrecision::F64.default_tol(),
        )
        .expect("zero-norm infeasible row should pack cleanly");
        assert_eq!(packed_inf.n_halfspaces, 16);
        assert!(packed_inf.halfspaces_f64[2] < 0.0);

        // Subnormal theta_scale (1 / s = inf) must be rejected in all precisions.
        let mut sol_sub = make_synthetic_2d_solution(0.0, 1.0);
        sol_sub.theta_scale = vec![1.0e-320, 1.0];
        for prec in [
            CudaPrecision::F32,
            CudaPrecision::F64,
            CudaPrecision::MixedF32F64,
        ] {
            assert!(
                PackedCudaTable::from_solution(&sol_sub, prec, prec.default_tol()).is_err(),
                "expected subnormal theta_scale rejection for {prec:?}"
            );
        }

        // Scale whose reciprocal overflows f32::MAX must be rejected in F32 mode, allowed in F64.
        let mut sol_f32_ovf = make_synthetic_2d_solution(0.0, 1.0);
        sol_f32_ovf.theta_scale = vec![1.0e-40, 1.0];
        assert!(PackedCudaTable::from_solution(
            &sol_f32_ovf,
            CudaPrecision::F32,
            CudaPrecision::F32.default_tol()
        )
        .is_err());
        assert!(PackedCudaTable::from_solution(
            &sol_f32_ovf,
            CudaPrecision::F64,
            CudaPrecision::F64.default_tol()
        )
        .is_ok());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_f32_shifted_center_no_bias() {
        use empqp_online::ExplicitEvaluator;

        // Center values that suffer non-trivial f64 -> f32 rounding (~1.5e-3 shift).
        let cx = 100000.123456789f64;
        let cy = -50000.987654321f64;
        let scale = 1.0f64;
        let boxes = [
            (cx - scale, cx, cy - scale, cy),
            (cx, cx + scale, cy - scale, cy),
            (cx - scale, cx, cy, cy + scale),
            (cx, cx + scale, cy, cy + scale),
        ];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut offsets = vec![0u64];
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for (k, &(x0, x1, y0, y1)) in boxes.iter().enumerate() {
            a_reg.extend_from_slice(&[-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0]);
            b_reg.extend_from_slice(&[-x0, x1, -y0, y1]);
            offsets.push(b_reg.len() as u64);
            cheb_centers.extend_from_slice(&[0.5 * (x0 + x1), 0.5 * (y0 + y1)]);
            cheb_radii.push(0.5);
            let kf = k as f64;
            let f00 = kf + 1.0;
            let f01 = -0.5;
            let f10 = -0.25;
            let f11 = kf + 2.0;
            f_z.extend_from_slice(&[f00, f01, f10, f11]);
            // Choose g_z so z(theta) = F_z * (theta - c) + [0.1*k, -0.3] is O(1) near c!
            g_z.push(0.1 * kf - (f00 * cx + f01 * cy));
            g_z.push(-0.3 - (f10 * cx + f11 * cy));
        }
        let sol = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 4,
            p: 2,
            min_norm_radius: 1.0e-7,
            theta_center: vec![cx, cy],
            theta_scale: vec![scale, scale],
            n_regions: 4,
            region_halfspace_offsets: offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![0u32; 4],
            active_offsets: vec![0, 0, 0, 0, 0],
            active_indices: Vec::new(),
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let cpu = ExplicitEvaluator::new(sol.clone());
        let tbl32 =
            CudaExplicitTable::from_solution(&sol, CudaPrecision::F32).expect("upload shifted f32");

        let mut th_f32 = Vec::new();
        let mut th_f64 = Vec::new();
        for ix in 0..20 {
            for iy in 0..20 {
                let dx = -0.9 + 1.8 * (ix as f64 + 0.37) / 20.0;
                let dy = -0.9 + 1.8 * (iy as f64 + 0.61) / 20.0;
                // Stay away from the 0.0 boundary by > 0.02 so both sides are well interior
                if dx.abs() < 0.02 || dy.abs() < 0.02 {
                    continue;
                }
                let x32 = (cx + dx) as f32;
                let y32 = (cy + dy) as f32;
                th_f32.extend_from_slice(&[x32, y32]);
                th_f64.extend_from_slice(&[x32 as f64, y32 as f64]);
            }
        }
        let cpu_res = cpu.evaluate_batch(&th_f64);
        let gpu_res = tbl32
            .eval_batch_host_f32(&th_f32)
            .expect("eval shifted f32");

        let nq = th_f32.len() / 2;
        assert!(nq > 250);
        let mut max_err = 0.0f64;
        for q in 0..nq {
            assert_eq!(
                gpu_res.status[q], cpu_res.status[q],
                "status mismatch at {q}"
            );
            assert_eq!(
                gpu_res.regions[q], cpu_res.regions[q],
                "region mismatch at {q}"
            );
            for i in 0..2 {
                let err = ((gpu_res.z[q * 2 + i] as f64) - cpu_res.z[q * 2 + i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        // Without shifting b_hat/g_norm around (center as f32), max_err would be ~6e-3!
        assert!(
            max_err <= 2.0e-4,
            "shifted F32 bias too large: max_err={max_err:e}"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_multi_table_smem_no_shrinkage() {
        fn make_4d_smem_solution(n_regions: usize) -> ExplicitSolution {
            let p = 4usize;
            let n = 4usize;
            let mut a_reg = Vec::new();
            let mut b_reg = Vec::new();
            let mut offsets = vec![0u64];
            let mut cheb_centers = Vec::new();
            let mut cheb_radii = Vec::new();
            let mut f_z = Vec::new();
            let mut g_z = Vec::new();
            let w = 2.0 / (n_regions as f64);
            for r in 0..n_regions {
                let x0 = -1.0 + (r as f64) * w;
                let x1 = x0 + w;
                let lo = [x0, -1.0, -1.0, -1.0];
                let hi = [x1, 1.0, 1.0, 1.0];
                // 8 tight box faces
                for j in 0..p {
                    let mut row_lo = [0.0f64; 4];
                    row_lo[j] = -1.0;
                    a_reg.extend_from_slice(&row_lo);
                    b_reg.push(-lo[j]);
                    let mut row_hi = [0.0f64; 4];
                    row_hi[j] = 1.0;
                    a_reg.extend_from_slice(&row_hi);
                    b_reg.push(hi[j]);
                }
                // 4 valid diagonal outer constraints (always satisfied on [-1,1]^4) to push SMEM > 48 KiB
                for sgn in [-1.0f64, 1.0f64] {
                    a_reg.extend_from_slice(&[sgn, 1.0, 0.0, 0.0]);
                    b_reg.push(2.5);
                    a_reg.extend_from_slice(&[0.0, 0.0, sgn, 1.0]);
                    b_reg.push(2.5);
                }
                offsets.push(b_reg.len() as u64);
                cheb_centers.extend_from_slice(&[0.5 * (x0 + x1), 0.0, 0.0, 0.0]);
                cheb_radii.push(0.5 * w);

                let rf = (r + 1) as f64;
                for i in 0..n {
                    for j in 0..p {
                        f_z.push(if i == j { 0.01 * rf } else { 0.0 });
                    }
                    g_z.push(0.1 * (i as f64) + 0.001 * rf);
                }
            }
            ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n,
                m: 12,
                p,
                min_norm_radius: 1.0e-7,
                theta_center: vec![0.0; p],
                theta_scale: vec![1.0; p],
                n_regions,
                region_halfspace_offsets: offsets,
                a_reg,
                b_reg,
                cheb_centers,
                cheb_radii_norm: cheb_radii,
                region_flags: vec![0u32; n_regions],
                active_offsets: vec![0u64; n_regions + 1],
                active_indices: Vec::new(),
                f_z,
                g_z,
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            }
        }

        let dev = device_info(0).expect("device_info(0)");
        let max_smem_optin = dev.max_smem_optin.max(dev.max_smem_per_block).max(0) as usize;

        if max_smem_optin >= 96 * 1024 {
            // Ampere / Ada / Hopper (>= 96 KiB opt-in SMEM):
            // Table A (81.64 KiB SMEM) > 48 KiB, Table B (56.91 KiB SMEM) > 48 KiB and smaller than A.
            let sol_big = make_4d_smem_solution(210);
            let sol_small = make_4d_smem_solution(145);

            let tbl_big =
                CudaExplicitTable::from_solution(&sol_big, CudaPrecision::F32).expect("upload big");
            let tbl_small = CudaExplicitTable::from_solution(&sol_small, CudaPrecision::F32)
                .expect("upload small");

            assert_eq!(tbl_big.kernel_path(), CudaKernelPath::SharedMemoryResident);
            assert_eq!(
                tbl_small.kernel_path(),
                CudaKernelPath::SharedMemoryResident
            );
            assert!(
                tbl_big.smem_bytes() > 49_152,
                "expected tbl_big > 48 KiB, got {}",
                tbl_big.smem_bytes()
            );
            assert!(
                tbl_small.smem_bytes() > 49_152 && tbl_small.smem_bytes() < tbl_big.smem_bytes(),
                "expected 48 KiB < small ({}) < big ({})",
                tbl_small.smem_bytes(),
                tbl_big.smem_bytes()
            );

            let q_small: Vec<f32> = sol_small.cheb_centers.iter().map(|&v| v as f32).collect();
            let q_big: Vec<f32> = sol_big.cheb_centers.iter().map(|&v| v as f32).collect();

            // Launch smaller SMEM table first, then larger SMEM table, then smaller again!
            let out_s1 = tbl_small
                .eval_batch_host_f32(&q_small)
                .expect("eval small first");
            let out_b1 = tbl_big
                .eval_batch_host_f32(&q_big)
                .expect("eval big after small (must not shrink SMEM attr)");
            let out_s2 = tbl_small
                .eval_batch_host_f32(&q_small)
                .expect("eval small second");

            for (r, &st) in out_s1.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_s1.regions[r], r as u32);
                assert_eq!(out_s2.regions[r], r as u32);
            }
            for (r, &st) in out_b1.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_b1.regions[r], r as u32);
            }
        } else if max_smem_optin >= 64 * 1024 {
            // Turing (e.g., Tesla T4 sm_75, 64 KiB opt-in SMEM):
            // 1) An 81.64 KiB table (210 regions) exceeds the 64 KiB opt-in budget and must fall back cleanly to GlobalL2FlatBvh.
            // 2) Two tables within (48 KiB, 64 KiB] (56.91 KiB [145 regions] vs 49.92 KiB [130 regions]) still verify monotonic opt-in SMEM non-shrinkage.
            let sol_oversize = make_4d_smem_solution(210);
            let sol_big = make_4d_smem_solution(145);
            let sol_small = make_4d_smem_solution(130);

            let tbl_oversize = CudaExplicitTable::from_solution(&sol_oversize, CudaPrecision::F32)
                .expect("upload oversize");
            let tbl_big =
                CudaExplicitTable::from_solution(&sol_big, CudaPrecision::F32).expect("upload big");
            let tbl_small = CudaExplicitTable::from_solution(&sol_small, CudaPrecision::F32)
                .expect("upload small");

            assert_eq!(tbl_oversize.kernel_path(), CudaKernelPath::GlobalL2FlatBvh);
            assert_eq!(tbl_big.kernel_path(), CudaKernelPath::SharedMemoryResident);
            assert_eq!(
                tbl_small.kernel_path(),
                CudaKernelPath::SharedMemoryResident
            );
            assert!(
                tbl_big.smem_bytes() > 49_152 && tbl_big.smem_bytes() <= max_smem_optin as u64,
                "expected 48 KiB < tbl_big ({}) <= optin ({})",
                tbl_big.smem_bytes(),
                max_smem_optin
            );
            assert!(
                tbl_small.smem_bytes() > 49_152 && tbl_small.smem_bytes() < tbl_big.smem_bytes(),
                "expected 48 KiB < small ({}) < big ({})",
                tbl_small.smem_bytes(),
                tbl_big.smem_bytes()
            );

            let q_over: Vec<f32> = sol_oversize
                .cheb_centers
                .iter()
                .map(|&v| v as f32)
                .collect();
            let q_small: Vec<f32> = sol_small.cheb_centers.iter().map(|&v| v as f32).collect();
            let q_big: Vec<f32> = sol_big.cheb_centers.iter().map(|&v| v as f32).collect();

            let out_s1 = tbl_small
                .eval_batch_host_f32(&q_small)
                .expect("eval small first");
            let out_b1 = tbl_big
                .eval_batch_host_f32(&q_big)
                .expect("eval big after small (must not shrink SMEM attr)");
            let out_o1 = tbl_oversize
                .eval_batch_host_f32(&q_over)
                .expect("eval oversize fallback");
            let out_s2 = tbl_small
                .eval_batch_host_f32(&q_small)
                .expect("eval small second");
            let out_b2 = tbl_big
                .eval_batch_host_f32(&q_big)
                .expect("eval big second");

            for (r, &st) in out_s1.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_s1.regions[r], r as u32);
                assert_eq!(out_s2.regions[r], r as u32);
            }
            for (r, &st) in out_b1.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_b1.regions[r], r as u32);
                assert_eq!(out_b2.regions[r], r as u32);
            }
            for (r, &st) in out_o1.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_o1.regions[r], r as u32);
            }
        } else {
            // Devices without >48 KiB opt-in SMEM must cleanly fall back to GlobalL2FlatBvh.
            let sol_big = make_4d_smem_solution(210);
            let tbl_big =
                CudaExplicitTable::from_solution(&sol_big, CudaPrecision::F32).expect("upload big");
            assert_eq!(tbl_big.kernel_path(), CudaKernelPath::GlobalL2FlatBvh);
            let q_big: Vec<f32> = sol_big.cheb_centers.iter().map(|&v| v as f32).collect();
            let out_b = tbl_big
                .eval_batch_host_f32(&q_big)
                .expect("eval fallback big");
            for (r, &st) in out_b.status.iter().enumerate() {
                assert_eq!(st, EvalStatus::HitExplicit);
                assert_eq!(out_b.regions[r], r as u32);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_f32_shifted_center_extreme_domain_zero_false_oods() {
        // GPU regression: shifted F32 centers where valid queries map outside [-1, 1]
        // in the rounded `c32` coordinate frame must have 0 false OODs.
        let cx_shifted = 100_000.123_456_789_f64;
        let cases: &[(f64, f64, Vec<f32>)] = &[
            (1.0e8 + 3.7, 5.0, vec![100_000_000.0f32, 100_000_008.0f32]),
            (
                cx_shifted,
                1.0,
                vec![
                    (cx_shifted - 0.9995) as f32,
                    (cx_shifted + 0.995) as f32,
                    cx_shifted as f32,
                ],
            ),
            (
                cx_shifted,
                0.01,
                vec![(cx_shifted - 0.008) as f32, (cx_shifted + 0.008) as f32],
            ),
        ];
        for (cx, scale, probes) in cases {
            let lo = *cx - *scale;
            let hi = *cx + *scale;
            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 1,
                m: 2,
                p: 1,
                min_norm_radius: 1.0e-7,
                theta_center: vec![*cx],
                theta_scale: vec![*scale],
                n_regions: 1,
                region_halfspace_offsets: vec![0, 2],
                a_reg: vec![-1.0, 1.0],
                b_reg: vec![-lo, hi],
                cheb_centers: vec![*cx],
                cheb_radii_norm: vec![1.0],
                region_flags: vec![0],
                active_offsets: vec![0, 0],
                active_indices: Vec::new(),
                f_z: vec![1.0],
                g_z: vec![-*cx],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let tbl =
                CudaExplicitTable::from_solution(&sol, CudaPrecision::F32).expect("upload f32");
            let out = tbl.eval_batch_host_f32(probes).expect("eval f32");
            for (q, &st) in out.status.iter().enumerate() {
                assert_eq!(
                    st,
                    EvalStatus::HitExplicit,
                    "false OOD at cx={cx}, scale={scale}, probe={}",
                    probes[q]
                );
                assert_eq!(out.regions[q], 0);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_explicit_zero_regions_all_precisions_fail_closed() {
        let sol_empty = ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 2,
            m: 2,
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
        let th64 = vec![0.0f64, 0.0, 0.5, -0.5];
        let th32 = vec![0.0f32, 0.0, 0.5, -0.5];
        for prec in [
            CudaPrecision::F32,
            CudaPrecision::F64,
            CudaPrecision::MixedF32F64,
        ] {
            let tbl = CudaExplicitTable::from_solution(&sol_empty, prec).expect("upload 0-reg");
            assert_eq!(tbl.n_regions(), 0);
            if prec == CudaPrecision::F32 {
                let out = tbl.eval_batch_with_jacobian_f32(&th32).expect("eval 0-reg");
                assert!(out.regions.iter().all(|&r| r == REGION_NONE));
                assert!(out.status.iter().all(|&s| s == EvalStatus::OutOfDomain));
                assert!(out.z.iter().all(|&v| v == 0.0));
                assert!(out.jacobian.as_ref().unwrap().iter().all(|&v| v == 0.0));
            } else {
                let out = tbl.eval_batch_with_jacobian_f64(&th64).expect("eval 0-reg");
                assert!(out.regions.iter().all(|&r| r == REGION_NONE));
                assert!(out.status.iter().all(|&s| s == EvalStatus::OutOfDomain));
                assert!(out.z.iter().all(|&v| v == 0.0));
                assert!(out.jacobian.as_ref().unwrap().iter().all(|&v| v == 0.0));
            }
        }
    }
}
