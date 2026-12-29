//! Runtime CPU capability detection, portable fused multiply-add helpers, and 64-byte aligned vectors.
//!
//! # Architectural Boundary
//! Provides portable hardware abstraction without `-C target-cpu=native` or external C math library
//! (`ucrtbase!fma` / `fmaf`) dependencies. Runtime ISA selection is cached once per process via
//! [`CpuTier::active`] and honors both `EMPQP_CPU_TIER` and `EMPQP_FORCE_SCALAR` overrides.
//!
//! # Primary Types & Entry Points
//! - [`CpuTier`]: Ordered instruction-set tier (`Scalar`, `Neon`, `Avx2Fma`, `Avx512`).
//! - [`AlignedVec`]: 64-byte cache-line-aligned contiguous buffer backing Structure-of-Arrays (SoA) layouts.
//! - [`fmadd`] / [`fmadd_f32`]: Portable fused multiply-add wrappers emitting plain `a * b + c` when
//!   hardware FMA is not statically enabled on the compilation unit.

use std::alloc::{self, Layout};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::OnceLock;

/// Mandatory alignment for all SIMD buffers and workspace arenas (64 bytes = cache line / AVX-512).
pub const CACHE_LINE_ALIGN: usize = 64;

/// Runtime-dispatched SIMD instruction tier.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuTier {
    Scalar = 0,
    Neon = 1,
    Avx2Fma = 2,
    /// Strictly gated on `avx2 + fma + bmi1 + bmi2 + popcnt + avx512f + avx512vl + avx512dq + avx512bw + avx512vbmi2`.
    Avx512 = 3,
}

impl CpuTier {
    /// Detect native hardware capability at runtime.
    pub fn native() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let has_avx2_fma = std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("popcnt");
            let has_avx512_full = has_avx2_fma
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vbmi2");
            if has_avx512_full {
                return Self::Avx512;
            }
            if has_avx2_fma {
                return Self::Avx2Fma;
            }
            Self::Scalar
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
            Self::Scalar
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::Scalar
        }
    }

    /// Parse an `EMPQP_CPU_TIER` override string (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" => Some(Self::Scalar),
            "neon" => Some(Self::Neon),
            "avx2" | "avx2fma" | "avx2+fma" => Some(Self::Avx2Fma),
            "avx512" | "avx-512" => Some(Self::Avx512),
            _ => None,
        }
    }

    /// Clamp a requested override tier to what the native ISA actually supports.
    pub fn clamp_to_native(requested: Self, native: Self) -> Self {
        match (requested, native) {
            (Self::Scalar, _) => Self::Scalar,
            (Self::Neon, Self::Neon) => Self::Neon,
            (Self::Neon, _) => Self::Scalar,
            (Self::Avx2Fma, Self::Avx2Fma | Self::Avx512) => Self::Avx2Fma,
            (Self::Avx2Fma, _) => Self::Scalar,
            (Self::Avx512, Self::Avx512) => Self::Avx512,
            (Self::Avx512, Self::Avx2Fma) => Self::Avx2Fma,
            (Self::Avx512, _) => Self::Scalar,
        }
    }

    /// Resolve tier from a native tier and optional override string.
    pub fn resolve(native: Self, env_override: Option<&str>) -> Self {
        match env_override.and_then(Self::parse) {
            Some(req) => Self::clamp_to_native(req, native),
            None => native,
        }
    }

    /// Active CPU tier cached for the process lifetime.
    #[inline]
    pub fn active() -> Self {
        static ACTIVE: OnceLock<CpuTier> = OnceLock::new();
        *ACTIVE.get_or_init(|| {
            let force_scalar = std::env::var("EMPQP_FORCE_SCALAR").ok().is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            });
            if force_scalar {
                return Self::Scalar;
            }
            let native = Self::native();
            let env_val = std::env::var("EMPQP_CPU_TIER").ok();
            Self::resolve(native, env_val.as_deref())
        })
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::Avx2Fma => "avx2fma",
            Self::Avx512 => "avx512",
        }
    }
}

impl fmt::Display for CpuTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Portable multiply-add `a * b + c`: uses hardware FMA only when statically enabled
/// (`fma` or `aarch64` `neon`), else `a * b + c` (zero external `ucrtbase!fma` calls).
#[inline(always)]
pub fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        a * b + c
    }
}

/// Portable `f32` multiply-add `a * b + c` (zero external `fmaf` calls).
#[inline(always)]
pub fn fmadd_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        a * b + c
    }
}

/// 64-byte aligned contiguous buffer for workspace arenas and `HalfspaceSoA<F>`.
pub struct AlignedVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedVec<T>` uniquely owns its heap buffer, matching `Vec<T>`.
unsafe impl<T: Copy + Send> Send for AlignedVec<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedVec<T> {}

impl<T: Copy> AlignedVec<T> {
    #[inline]
    const fn effective_align() -> usize {
        let a = std::mem::align_of::<T>();
        if a > CACHE_LINE_ALIGN {
            a
        } else {
            CACHE_LINE_ALIGN
        }
    }

    #[inline]
    fn layout_for(cap: usize) -> Layout {
        assert!(
            std::mem::size_of::<T>() > 0,
            "AlignedVec does not support zero-sized types"
        );
        let bytes = cap
            .checked_mul(std::mem::size_of::<T>())
            .expect("AlignedVec byte capacity overflow");
        Layout::from_size_align(bytes, Self::effective_align()).expect("AlignedVec layout invalid")
    }

    /// Empty aligned vector with zero heap allocation.
    #[inline]
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    /// Empty aligned vector with preallocated 64-byte-aligned capacity.
    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let layout = Self::layout_for(cap);
        // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<T>() > 0`.
        let raw = unsafe { alloc::alloc(layout) } as *mut T;
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        debug_assert_eq!((ptr.as_ptr() as usize) % Self::effective_align(), 0);
        Self { ptr, len: 0, cap }
    }

    /// Allocate `len` elements initialized to `val`.
    pub fn from_elem(val: T, len: usize) -> Self {
        let mut v = Self::with_capacity(len);
        if len > 0 {
            for i in 0..len {
                // SAFETY: `i < len <= cap`, valid aligned allocation.
                unsafe { v.ptr.as_ptr().add(i).write(val) };
            }
            v.len = len;
        }
        v
    }

    /// Copy elements from a slice into a freshly aligned buffer.
    pub fn from_slice(src: &[T]) -> Self {
        let mut v = Self::with_capacity(src.len());
        if !src.is_empty() {
            // SAFETY: non-overlapping, `src.len() <= v.cap`.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), v.ptr.as_ptr(), src.len());
            }
            v.len = src.len();
        }
        v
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
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized elements.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: unique access to `self.len` initialized elements.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Verify 64-byte alignment when heap-allocated.
    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.cap == 0 || (self.ptr.as_ptr() as usize).is_multiple_of(CACHE_LINE_ALIGN)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn reserve(&mut self, additional: usize) {
        let needed = self
            .len
            .checked_add(additional)
            .expect("AlignedVec length overflow");
        if needed <= self.cap {
            return;
        }
        let new_cap = needed.max(self.cap.saturating_mul(2)).max(16);
        let new_layout = Self::layout_for(new_cap);
        // SAFETY: `new_layout.size() > 0`.
        let raw = unsafe { alloc::alloc(new_layout) } as *mut T;
        let new_ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(new_layout));
        if self.len > 0 {
            // SAFETY: copy existing initialized elements to newly allocated buffer.
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
            }
        }
        if self.cap > 0 {
            let old_layout = Self::layout_for(self.cap);
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr() as *mut u8, old_layout);
            }
        }
        self.ptr = new_ptr;
        self.cap = new_cap;
        debug_assert!(self.is_aligned_64());
    }

    pub fn resize(&mut self, new_len: usize, val: T) {
        if new_len > self.len {
            self.reserve(new_len - self.len);
            for i in self.len..new_len {
                // SAFETY: `i < new_len <= self.cap`.
                unsafe { self.ptr.as_ptr().add(i).write(val) };
            }
        }
        self.len = new_len;
    }

    #[inline]
    pub fn push(&mut self, val: T) {
        if self.len == self.cap {
            self.reserve(1);
        }
        // SAFETY: `self.len < self.cap`.
        unsafe { self.ptr.as_ptr().add(self.len).write(val) };
        self.len += 1;
    }

    pub fn extend_from_slice(&mut self, src: &[T]) {
        if src.is_empty() {
            return;
        }
        self.reserve(src.len());
        // SAFETY: non-overlapping and `self.len + src.len() <= self.cap`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
        }
        self.len += src.len();
    }
}

impl<T: Copy + Default> AlignedVec<T> {
    /// Allocate `len` default-initialized elements (64-byte aligned).
    pub fn zeroed(len: usize) -> Self {
        Self::from_elem(T::default(), len)
    }
}

impl<T: Copy> Default for AlignedVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<T: Copy + PartialEq> PartialEq for AlignedVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for AlignedVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

impl<T: Copy> Deref for AlignedVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for AlignedVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout_for(self.cap);
            // SAFETY: `self.ptr` was allocated with `layout`.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]
mod linux_thp {
    use core::ffi::c_void;

    pub const PROT_READ: i32 = 1;
    pub const PROT_WRITE: i32 = 2;
    pub const MAP_PRIVATE: i32 = 0x02;
    pub const MAP_ANONYMOUS: i32 = 0x20;
    pub const MADV_HUGEPAGE: i32 = 14;
    pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;
    pub const THP_THRESHOLD_BYTES: usize = 1024 * 1024;
    pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> i32;
        pub fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
    }
}

/// 64-byte aligned contiguous buffer backed by Linux `2 MiB` transparent hugepages
/// (`mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `madvise(MADV_HUGEPAGE)` BEFORE first fault)
/// for buffers `>= 1 MiB`, and 64-byte aligned heap allocation for smaller buffers or non-Linux.
///
/// Zero external crates; eliminates L2 dTLB page-walk thrashing on multi-hundred-MiB indices.
pub struct HugeVec<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    mmap_bytes: usize,
}

// SAFETY: `HugeVec<T>` uniquely owns its backing buffer, matching `Vec<T>`.
unsafe impl<T: Copy + Send> Send for HugeVec<T> {}
unsafe impl<T: Copy + Sync> Sync for HugeVec<T> {}

impl<T: Copy> HugeVec<T> {
    #[inline]
    const fn effective_align() -> usize {
        let a = std::mem::align_of::<T>();
        if a > CACHE_LINE_ALIGN {
            a
        } else {
            CACHE_LINE_ALIGN
        }
    }

    #[inline]
    fn layout_for(cap: usize) -> Layout {
        assert!(
            std::mem::size_of::<T>() > 0,
            "HugeVec does not support zero-sized types"
        );
        let bytes = cap
            .checked_mul(std::mem::size_of::<T>())
            .expect("HugeVec byte capacity overflow");
        Layout::from_size_align(bytes, Self::effective_align()).expect("HugeVec layout invalid")
    }

    fn alloc_raw(cap: usize) -> (NonNull<T>, usize, usize) {
        let layout = Self::layout_for(cap);
        #[cfg(all(
            target_os = "linux",
            target_pointer_width = "64",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        ))]
        {
            let bytes = layout.size();
            if bytes >= linux_thp::THP_THRESHOLD_BYTES && Self::effective_align() <= 4096 {
                let align_mask = linux_thp::HUGE_PAGE_SIZE - 1;
                if let Some(map_sz) = bytes
                    .checked_add(align_mask)
                    .map(|v| v & !align_mask)
                    .filter(|&sz| sz <= isize::MAX as usize)
                {
                    // SAFETY: anonymous private mapping with `map_sz <= isize::MAX`,
                    // advised MADV_HUGEPAGE before first touch.
                    unsafe {
                        let raw = linux_thp::mmap(
                            ptr::null_mut(),
                            map_sz,
                            linux_thp::PROT_READ | linux_thp::PROT_WRITE,
                            linux_thp::MAP_PRIVATE | linux_thp::MAP_ANONYMOUS,
                            -1,
                            0,
                        );
                        if !raw.is_null() && raw != linux_thp::MAP_FAILED {
                            let _ = linux_thp::madvise(raw, map_sz, linux_thp::MADV_HUGEPAGE);
                            let cap_eff = map_sz / std::mem::size_of::<T>();
                            return (NonNull::new_unchecked(raw as *mut T), cap_eff, map_sz);
                        }
                    }
                }
            }
        }
        // SAFETY: `layout.size() > 0` because `cap > 0` and `size_of::<T>() > 0`.
        let raw = unsafe { alloc::alloc(layout) } as *mut T;
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        debug_assert_eq!((ptr.as_ptr() as usize) % Self::effective_align(), 0);
        (ptr, cap, 0)
    }

    #[inline]
    fn dealloc_raw(ptr: NonNull<T>, cap: usize, mmap_bytes: usize) {
        if cap == 0 {
            return;
        }
        #[cfg(all(
            target_os = "linux",
            target_pointer_width = "64",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        ))]
        if mmap_bytes > 0 {
            // SAFETY: `ptr` was returned by `mmap` with length `mmap_bytes`.
            unsafe {
                let _ = linux_thp::munmap(ptr.as_ptr() as *mut core::ffi::c_void, mmap_bytes);
            }
            return;
        }
        let _ = mmap_bytes;
        let layout = Self::layout_for(cap);
        // SAFETY: `ptr` was allocated via `alloc::alloc(layout)`.
        unsafe {
            alloc::dealloc(ptr.as_ptr() as *mut u8, layout);
        }
    }

    #[inline]
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            mmap_bytes: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let (ptr, cap_eff, mmap_bytes) = Self::alloc_raw(cap);
        Self {
            ptr,
            len: 0,
            cap: cap_eff,
            mmap_bytes,
        }
    }

    pub fn from_elem(val: T, len: usize) -> Self {
        let mut v = Self::with_capacity(len);
        if len > 0 {
            for i in 0..len {
                // SAFETY: `i < len <= v.cap`, valid aligned allocation.
                unsafe { v.ptr.as_ptr().add(i).write(val) };
            }
            v.len = len;
        }
        v
    }

    pub fn from_slice(src: &[T]) -> Self {
        let mut v = Self::with_capacity(src.len());
        if !src.is_empty() {
            // SAFETY: non-overlapping, `src.len() <= v.cap`.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), v.ptr.as_ptr(), src.len());
            }
            v.len = src.len();
        }
        v
    }

    #[inline]
    pub fn from_vec(src: Vec<T>) -> Self {
        Self::from_slice(&src)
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
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is valid for `self.len` initialized elements.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: unique access to `self.len` initialized elements.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.cap == 0 || (self.ptr.as_ptr() as usize).is_multiple_of(CACHE_LINE_ALIGN)
    }
}

impl<T: Copy + Default> HugeVec<T> {
    pub fn zeroed(len: usize) -> Self {
        Self::from_elem(T::default(), len)
    }
}

impl<T: Copy> Default for HugeVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> Clone for HugeVec<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<T: Copy + PartialEq> PartialEq for HugeVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + fmt::Debug> fmt::Debug for HugeVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

impl<T: Copy> Deref for HugeVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for HugeVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for HugeVec<T> {
    fn drop(&mut self) {
        Self::dealloc_raw(self.ptr, self.cap, self.mmap_bytes);
    }
}

#[cfg(test)]
mod huge_vec_tests {
    use super::HugeVec;

    #[test]
    fn test_huge_vec_small_large_and_alignment() {
        let empty: HugeVec<f64> = HugeVec::new();
        assert!(empty.is_empty());

        let small = HugeVec::from_elem(42u32, 1024);
        assert_eq!(small.len(), 1024);
        assert_eq!((small.as_ptr() as usize) % 64, 0);
        assert_eq!(small[0], 42);
        assert_eq!(small[1023], 42);

        // >= 2 MiB exercises Linux mmap + madvise(MADV_HUGEPAGE) path and aligned fallback elsewhere.
        let mut big = HugeVec::<u64>::zeroed(300_000);
        assert_eq!(big.len(), 300_000);
        assert_eq!((big.as_ptr() as usize) % 64, 0);
        big[0] = 0xDEAD_BEEF;
        big[299_999] = 0xCAFE_BABE;
        let cloned = big.clone();
        assert_eq!(cloned[0], 0xDEAD_BEEF);
        assert_eq!(cloned[299_999], 0xCAFE_BABE);
        assert_eq!(big, cloned);
    }

    #[test]
    #[should_panic(expected = "HugeVec layout invalid")]
    fn test_huge_vec_rejects_isize_max_overflow() {
        let _ = HugeVec::<u8>::with_capacity((isize::MAX as usize) + 1);
    }

    #[test]
    #[should_panic(expected = "HugeVec byte capacity overflow")]
    fn test_huge_vec_rejects_byte_mul_overflow() {
        let _ = HugeVec::<u64>::with_capacity((usize::MAX / 4) + 1);
    }
}
