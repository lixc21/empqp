//! 64-byte-aligned Structure-of-Arrays halfspace container and ray-shooting result descriptors.
//!
//! # Architectural Boundary
//! Stores polyhedral halfspace systems `a_i^T x <= b_i` in column-major constraint blocks padded to
//! [`LANE_ALIGN`] (`16` lanes), enabling aligned vector loads across NEON (`4xf32`), AVX2 (`8xf32` /
//! `4xf64`), and AVX-512 (`16xf32`). Enforces a strict finite-tail invariant: padding lanes
//! `[q, align_up(q, 16).min(q_pad))` never contain `NaN` or `+-inf` and always carry `active_mask = 0`.
//!
//! # Primary Types & Entry Points
//! - [`HalfspaceSoA`]: Reusable 64-byte-aligned SoA halfspace container parameterized by [`SimdFloat`].
//! - [`RayShootResult`]: First and second forward intersection distances returned by `f64` ray shooting.
//! - [`RayCertF32`]: Certified `f32` interval ray-shooting result with strict separation guarantees.

use crate::cpu::{fmadd, AlignedVec};

/// Lane alignment in elements covering NEON (4xf32), AVX2 (8xf32), and AVX-512 (16xf32).
pub const LANE_ALIGN: usize = 16;

/// Round `n` up to the next multiple of `align` (must be a power of two).
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (n + (align - 1)) & !(align - 1)
}

/// Scalar floating-point element trait shared by [`HalfspaceSoA`].
pub trait SimdFloat: Copy + Default + PartialOrd + 'static {
    const ZERO: Self;
    const ONE: Self;

    fn is_finite_val(self) -> bool;
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl SimdFloat for f32 {
    const ZERO: Self = 0.0_f32;
    const ONE: Self = 1.0_f32;

    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl SimdFloat for f64 {
    const ZERO: Self = 0.0_f64;
    const ONE: Self = 1.0_f64;

    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// Column-major Structure-of-Arrays container over constraints `a_i^T x <= b_i`, padded to `LANE_ALIGN`.
#[derive(Clone, Debug)]
pub struct HalfspaceSoA<F: SimdFloat> {
    pub q: usize,
    pub q_pad: usize,
    pub p: usize,
    /// `p` contiguous columns, each of length `q_pad`.
    pub a_cols: AlignedVec<F>,
    /// Right-hand sides or centered slacks of length `q_pad`.
    pub b: AlignedVec<F>,
    /// Inverse Euclidean row norms `1 / ||a_i||_2` (or `0.0` if `||a_i||_2 == 0`), length `q_pad`.
    pub norm_inv: AlignedVec<F>,
    /// Source row indices of length `q_pad`.
    pub src_idx: AlignedVec<u32>,
    /// Active lane flags (`1` for valid active rows `[0..q)`, `0` for masked or padding lanes).
    pub active_mask: AlignedVec<u8>,
}

impl<F: SimdFloat> HalfspaceSoA<F> {
    pub fn new() -> Self {
        Self {
            q: 0,
            q_pad: 0,
            p: 0,
            a_cols: AlignedVec::new(),
            b: AlignedVec::new(),
            norm_inv: AlignedVec::new(),
            src_idx: AlignedVec::new(),
            active_mask: AlignedVec::new(),
        }
    }

    /// Reset dimensions `(rows, cols)` for zero-allocation buffer reuse, activating `[0..rows)`
    /// and sealing the SIMD tail `[rows..align_up(rows, 16))` with finite zeros.
    pub fn reset(&mut self, rows: usize, cols: usize) {
        let q_pad = if rows == 0 {
            0
        } else {
            align_up(rows, LANE_ALIGN)
        };
        let needed_a = cols
            .checked_mul(q_pad)
            .expect("HalfspaceSoA cols * q_pad overflow");
        self.q = rows;
        self.q_pad = q_pad;
        self.p = cols;
        self.a_cols.resize(needed_a, F::ZERO);
        self.b.resize(q_pad, F::ZERO);
        self.norm_inv.resize(q_pad, F::ZERO);
        self.src_idx.resize(q_pad, 0);
        self.active_mask.resize(q_pad, 0);
        self.active_mask[..rows].fill(1);
        self.seal_tail();
    }

    /// Ensure capacity for up to `max_rows` rows over `cols` columns without touching `[0..max_rows)`.
    pub fn prepare_warm(&mut self, max_rows: usize, cols: usize) {
        let q_pad = if max_rows == 0 {
            0
        } else {
            align_up(max_rows, LANE_ALIGN)
        };
        let needed_a = cols
            .checked_mul(q_pad)
            .expect("HalfspaceSoA cols * q_pad overflow");
        self.q = 0;
        self.q_pad = q_pad;
        self.p = cols;
        if self.a_cols.len() < needed_a {
            self.a_cols.resize(needed_a, F::ZERO);
        }
        if self.b.len() < q_pad {
            self.b.resize(q_pad, F::ZERO);
        }
        if self.norm_inv.len() < q_pad {
            self.norm_inv.resize(q_pad, F::ZERO);
        }
        if self.src_idx.len() < q_pad {
            self.src_idx.resize(q_pad, 0);
        }
        if self.active_mask.len() < q_pad {
            self.active_mask.resize(q_pad, 0);
        }
    }

    pub fn from_row_major(a: &[F], b: &[F], q: usize, p: usize) -> Self {
        let mut hs = Self::new();
        hs.load_row_major(a, b, q, p);
        hs
    }

    pub fn load_row_major(&mut self, a: &[F], b: &[F], q: usize, p: usize) {
        assert_eq!(a.len(), q * p, "HalfspaceSoA a length mismatch");
        assert_eq!(b.len(), q, "HalfspaceSoA b length mismatch");
        self.reset(q, p);
        let q_pad = self.q_pad;
        for i in 0..q {
            let mut norm2 = 0.0f64;
            for j in 0..p {
                let v = a[i * p + j];
                self.a_cols[j * q_pad + i] = v;
                let vf = v.to_f64();
                norm2 = fmadd(vf, vf, norm2);
            }
            self.b[i] = b[i];
            let nrm = norm2.sqrt();
            self.norm_inv[i] = if nrm > 0.0 {
                F::from_f64(1.0 / nrm)
            } else {
                F::ZERO
            };
            self.src_idx[i] = i as u32;
        }
        self.debug_assert_padding_invariants();
    }

    /// Enforce internal SoA layout invariants prior to SIMD/vectorized slice access.
    #[inline]
    pub fn assert_layout_bounds(&self) {
        assert!(
            self.q <= self.q_pad,
            "HalfspaceSoA q={} > q_pad={}",
            self.q,
            self.q_pad
        );
        assert_eq!(
            self.q_pad % LANE_ALIGN,
            0,
            "HalfspaceSoA q_pad={} unaligned",
            self.q_pad
        );
        let needed_a = self
            .p
            .checked_mul(self.q_pad)
            .expect("HalfspaceSoA p * q_pad overflow");
        assert!(
            self.a_cols.len() >= needed_a,
            "HalfspaceSoA a_cols.len()={} < p * q_pad ({})",
            self.a_cols.len(),
            needed_a
        );
        assert!(
            self.b.len() >= self.q_pad && self.active_mask.len() >= self.q_pad,
            "HalfspaceSoA b/active_mask length < q_pad={}",
            self.q_pad
        );
    }

    #[inline]
    pub fn assert_inv_s_bounds(&self, inv_s: &[f32]) {
        assert!(
            inv_s.len() >= self.q,
            "HalfspaceSoA inv_s.len()={} < q={}",
            inv_s.len(),
            self.q
        );
    }

    /// Overwrite padding lanes `[q..align_up(q, 16).min(q_pad))` with finite neutral zeros.
    pub fn seal_tail(&mut self) {
        let q = self.q;
        let q_pad = self.q_pad;
        let pad_end = align_up(q, LANE_ALIGN).min(q_pad);
        if q >= pad_end {
            return;
        }
        for j in 0..self.p {
            let base = j * q_pad;
            self.a_cols[base + q..base + pad_end].fill(F::ZERO);
        }
        self.b[q..pad_end].fill(F::ZERO);
        self.norm_inv[q..pad_end].fill(F::ZERO);
        self.src_idx[q..pad_end].fill(0);
        self.active_mask[q..pad_end].fill(0);
    }

    #[inline]
    pub fn debug_assert_padding_invariants(&self) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                self.a_cols.is_aligned_64()
                    && self.b.is_aligned_64()
                    && self.norm_inv.is_aligned_64()
            );
            debug_assert!(self.src_idx.is_aligned_64() && self.active_mask.is_aligned_64());
            debug_assert_eq!(self.q_pad % LANE_ALIGN, 0);
            debug_assert!(self.q <= self.q_pad);
            let pad_end = align_up(self.q, LANE_ALIGN).min(self.q_pad);
            for j in 0..self.p {
                let base = j * self.q_pad;
                for i in self.q..pad_end {
                    let v = self.a_cols[base + i];
                    debug_assert!(v.is_finite_val() && v == F::ZERO);
                }
            }
            for i in self.q..pad_end {
                debug_assert!(self.b[i].is_finite_val() && self.b[i] == F::ZERO);
                debug_assert!(self.norm_inv[i].is_finite_val() && self.norm_inv[i] == F::ZERO);
                debug_assert_eq!(self.active_mask[i], 0);
            }
        }
    }
}

impl<F: SimdFloat> Default for HalfspaceSoA<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of forward ray shooting `origin + t * dir` against [`HalfspaceSoA<f64>`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayShootResult {
    pub hit_idx: Option<usize>,
    pub t_min: f64,
    pub second_idx: Option<usize>,
    pub t_second: f64,
}

/// Result of interval-guarded `f32` ray shooting over [`HalfspaceSoA<f32>`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayCertF32 {
    pub certified: bool,
    pub best_row: usize,
    pub best_u: f32,
    pub second_u: f32,
}

impl RayCertF32 {
    #[inline]
    pub const fn uncertified() -> Self {
        Self {
            certified: false,
            best_row: usize::MAX,
            best_u: 0.0,
            second_u: 0.0,
        }
    }
}
