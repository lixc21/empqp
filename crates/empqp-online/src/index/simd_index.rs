//! Isolated runtime-dispatched SIMD kernels & monolithic AVX2 fast paths for [`crate::index`].
//!
//! # Architectural Boundary
//! This is the **ONLY** module inside `crate::index` permitted to contain `unsafe` code (every
//! sibling module carries `#![forbid(unsafe_code)]`). All public entry points validate every slice
//! bound using overflow-checked arithmetic before dispatching on [`CpuTier`] (`Avx2Fma`, `Neon`,
//! or exact `Scalar` fallback, honoring `EMPQP_FORCE_SCALAR=1` and `EMPQP_CPU_TIER`), with:
//! - zero closures inside `#[target_feature]` functions,
//! - zero unprotected `.mul_add(` calls (zero PE/ELF `fma`/`fmaf`/`fmal` runtime imports),
//! - zero `-C target-cpu=native` assumptions (runtime-cached `f16c` dispatch with portable
//!   bit-exact AVX2 integer IEEE-754 `f16 -> f32` fallback),
//! - fail-closed `NaN` semantics across every single screener (`_CMP_NLE_UQ` / `_CMP_NGE_UQ` /
//!   `!(v <= thresh)`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use core::mem::MaybeUninit;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::sync::atomic::{AtomicU8, Ordering};

use empqp_core::cpu::{fmadd, fmadd_f32, CpuTier};

use crate::index::kdop_bvh::KdopBvh;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::index::kdop_bvh::{
    decode_leaf_id, is_leaf_handle, leaf_count_direct, leaf_start_direct, pack_bvh_heap_key,
    BvhLeafFilter, BvhQuant, BVH_FANOUT, EMPTY_CHILD, MAX_KDOP_K,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::index::leaf_store::{
    cold_i8_err_a, l3_eps_accept_reject, warm_eps_accept_reject, ParetoHotAtlas, EXACT_IMMED_EPS,
    MAX_RANK1_DEPTH,
};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::index::{
    t1_hot_bdy_push, EvalResult, ExactSearchIndex, IndexHitTier, IndexWorkspace, QueryVerifyState,
    TIER1_HOT_BDY_CAP,
};

// ---------------------------------------------------------------------------
// 0. Compile-time Eytzinger 3-level SuperNode8 Exit LUTs, F16C Detection & FP16
// ---------------------------------------------------------------------------

const fn make_eytz8_f32_lut() -> [u8; 128] {
    let mut lut = [0u8; 128];
    let mut m = 0usize;
    while m < 128 {
        let c0 = m & 1;
        let n1 = 1 + c0;
        let c1 = (m >> n1) & 1;
        let n2 = 3 + (c0 << 1) + c1;
        let c2 = (m >> n2) & 1;
        lut[m] = ((c0 << 2) | (c1 << 1) | c2) as u8;
        m += 1;
    }
    lut
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const fn make_eytz8_i16_lut() -> [u8; 128] {
    let mut lut = [0u8; 128];
    const BIT_OF: [usize; 7] = [0, 4, 1, 5, 2, 6, 3];
    let mut m = 0usize;
    while m < 128 {
        let c0 = (m >> BIT_OF[0]) & 1;
        let n1 = 1 + c0;
        let c1 = (m >> BIT_OF[n1]) & 1;
        let n2 = 3 + (c0 << 1) + c1;
        let c2 = (m >> BIT_OF[n2]) & 1;
        lut[m] = ((c0 << 2) | (c1 << 1) | c2) as u8;
        m += 1;
    }
    lut
}

const EYTZ8_F32_LUT: [u8; 128] = make_eytz8_f32_lut();
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const EYTZ8_I16_LUT: [u8; 128] = make_eytz8_i16_lut();

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static F16C_CACHE: AtomicU8 = AtomicU8::new(0);

/// Cached runtime detection of hardware `f16c` (`_mm256_cvtph_ps`, 1-cycle FP16 unpack).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_f16c_runtime() -> bool {
    if CpuTier::active() < CpuTier::Avx2Fma {
        return false;
    }
    let v = F16C_CACHE.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let has = std::arch::is_x86_feature_detected!("f16c");
    F16C_CACHE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
    has
}

/// Portable IEEE-754 `f32 -> f16` conversion (saturating overflow to finite `±65504.0`).
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16) & 0x8000u32;
    let exp = ((x >> 23) & 0xFFu32) as i32 - 127 + 15;
    let mant = x & 0x007F_FFFFu32;
    if exp <= 0 {
        if exp < -10 {
            return sign as u16;
        }
        let m = (mant | 0x0080_0000u32) >> (1 - exp) as u32;
        return (sign | ((m + 0x1000u32) >> 13)) as u16;
    }
    if exp >= 31 {
        return (sign | 0x7BFFu32) as u16;
    }
    let res = ((exp as u32) << 10) + ((mant + 0x1000u32) >> 13);
    (sign | if res >= 0x7C00u32 { 0x7BFFu32 } else { res }) as u16
}

/// Portable bit-exact IEEE-754 `f16 -> f32` conversion (normal, subnormal, and zero).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let h32 = h as u32;
    let sign = (h32 & 0x8000u32) << 16;
    let em = h32 & 0x7FFFu32;
    if em < 0x0400u32 {
        let f = f32::from_bits(em | (126u32 << 23)) - 0.5f32;
        return f32::from_bits(f.to_bits() | sign);
    }
    let norm = (em << 13).wrapping_add(112u32 << 23);
    f32::from_bits(norm | sign)
}

/// Safe bounds-checked L1 cache prefetch (`no-op` on `CpuTier::Scalar` or out-of-range index).
#[inline]
pub(crate) fn prefetch_t0<T>(slice: &[T], idx: usize, tier: CpuTier) {
    if idx >= slice.len() {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `idx < slice.len()`, `tier >= Avx2Fma`, and `CpuTier::active() >= Avx2Fma` verified; `_mm_prefetch` is a non-faulting hint.
        unsafe {
            _mm_prefetch(slice.as_ptr().add(idx) as *const i8, _MM_HINT_T0);
        }
        return;
    }
    let _ = tier;
}

/// Safe bounds-checked multi-cache-line prefetch (`n_lines` consecutive 64B lines starting at `idx`).
#[inline]
pub(crate) fn prefetch_lines_t0<T>(slice: &[T], idx: usize, n_lines: usize, tier: CpuTier) {
    if idx >= slice.len() || n_lines == 0 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        let base_ptr = slice.as_ptr();
        let byte_start = idx.saturating_mul(core::mem::size_of::<T>());
        let byte_end = slice.len().saturating_mul(core::mem::size_of::<T>());
        let raw_base = base_ptr as *const i8;
        for line in 0..n_lines {
            let off = byte_start.saturating_add(line * 64);
            if off >= byte_end {
                break;
            }
            // SAFETY: `off < byte_end` guarantees pointer stays inside `slice`; `_mm_prefetch` never faults.
            unsafe {
                _mm_prefetch(raw_base.add(off), _MM_HINT_T0);
            }
        }
        return;
    }
    let _ = tier;
}

// ---------------------------------------------------------------------------
// 1. SuperNode8 Quantized Query Prep & Zero-vphaddd 8-Way Oblique Evaluation
// ---------------------------------------------------------------------------

/// Quantize normalized `q_hat[..p]` (`p <= 7`) to `[i16; 8]` scaled by `16000` with bias lane `7 = 16000`.
/// Bit-exact across AVX2 and Scalar, including deterministic `NaN -> 0` mapping.
#[inline]
pub(crate) fn prep_super_q_i16(q_hat: &[f64], tier: CpuTier) -> [i16; 8] {
    let p = q_hat.len();
    assert!(p <= 7, "SuperNode8 i16 requires p <= 7, got {p}");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; `p <= 7` checked above.
        return unsafe { prep_super_q_i16_avx2(q_hat) };
    }
    let _ = tier;
    prep_super_q_i16_scalar(q_hat)
}

#[inline]
fn prep_super_q_i16_scalar(q_hat: &[f64]) -> [i16; 8] {
    let mut out = [0i16; 8];
    for (j, &qh) in q_hat.iter().enumerate() {
        let xf = qh as f32;
        let vc = if xf.is_nan() {
            0.0f32
        } else {
            xf.clamp(-1.0f32, 1.0f32)
        };
        out[j] = (vc * 16000.0f32).round_ties_even() as i16;
    }
    out[7] = 16000;
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[repr(align(32))]
struct SuperQMaskTable([[u32; 8]; 8]);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
static SUPER_Q_MASK: SuperQMaskTable = SuperQMaskTable([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [!0, 0, 0, 0, 0, 0, 0, 0],
    [!0, !0, 0, 0, 0, 0, 0, 0],
    [!0, !0, !0, 0, 0, 0, 0, 0],
    [!0, !0, !0, !0, 0, 0, 0, 0],
    [!0, !0, !0, !0, !0, 0, 0, 0],
    [!0, !0, !0, !0, !0, !0, 0, 0],
    [!0, !0, !0, !0, !0, !0, !0, 0],
]);

/// Branchless, zero-`memcpy` AVX2 `q_f32[0..p]` -> `[i16; 8]` quantization (`p <= 7`,
/// `q_f32_8` must point to at least 8 initialized `f32`s; `NaN -> 0`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn prep_super_q_i16_avx2_vec(q_f32_8: *const f32, p: usize) -> __m128i {
    let v_raw = _mm256_loadu_ps(q_f32_8);
    let mask = _mm256_load_ps(SUPER_Q_MASK.0.get_unchecked(p).as_ptr() as *const f32);
    let v = _mm256_or_ps(
        _mm256_and_ps(v_raw, mask),
        _mm256_set_ps(1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    );
    let ord = _mm256_cmp_ps(v, v, _CMP_EQ_OQ);
    let v_clean = _mm256_and_ps(v, ord);
    let vc = _mm256_min_ps(
        _mm256_set1_ps(1.0f32),
        _mm256_max_ps(_mm256_set1_ps(-1.0f32), v_clean),
    );
    let vs = _mm256_mul_ps(vc, _mm256_set1_ps(16000.0f32));
    let vi = _mm256_cvtps_epi32(vs);
    _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn prep_super_q_i16_avx2(q_hat: &[f64]) -> [i16; 8] {
    let mut qf = [0.0f32; 8];
    for j in 0..q_hat.len() {
        *qf.get_unchecked_mut(j) = *q_hat.get_unchecked(j) as f32;
    }
    let p16 = prep_super_q_i16_avx2_vec(qf.as_ptr(), q_hat.len());
    let mut out = [0i16; 8];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, p16);
    out
}

/// Evaluate all 7 splits of an `i16` 8-way [`crate::index::supernode::SuperNode8I16`] and return
/// exit child slot `0..8`. Bit-exact across AVX2, NEON, and Scalar!
#[inline]
pub(crate) fn supernode8_i16_eval_child(hp: &[[i16; 8]; 7], q: &[i16; 8], tier: CpuTier) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; fixed-size arrays guarantee 112B & 16B validity.
        return unsafe { supernode8_i16_eval_child_avx2(hp, q) };
    }
    #[cfg(target_arch = "aarch64")]
    if tier >= CpuTier::Neon && CpuTier::active() >= CpuTier::Neon {
        // SAFETY: `tier >= Neon` and `CpuTier::active() >= Neon` verified; fixed-size arrays guarantee bounds.
        return unsafe { supernode8_i16_eval_child_neon(hp, q) };
    }
    let _ = tier;
    supernode8_i16_eval_child_scalar(hp, q)
}

#[inline]
fn supernode8_i16_eval_child_scalar(hp: &[[i16; 8]; 7], q: &[i16; 8]) -> usize {
    let mut dots = [0i32; 7];
    for k in 0..7 {
        let mut s = 0i32;
        for j in 0..8 {
            s += (hp[k][j] as i32) * (q[j] as i32);
        }
        dots[k] = s;
    }
    let c0 = usize::from(dots[0] < 0);
    let n1 = 1 + c0;
    let c1 = usize::from(dots[n1] < 0);
    let n2 = 3 + (c0 << 1) + c1;
    let c2 = usize::from(dots[n2] < 0);
    (c0 << 2) | (c1 << 1) | c2
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn supernode8_i16_eval_q256_avx2(hp_ptr: *const i16, q256: __m256i) -> usize {
    let h01 = _mm256_loadu_si256(hp_ptr as *const __m256i);
    let h23 = _mm256_loadu_si256(hp_ptr.add(16) as *const __m256i);
    let h45 = _mm256_loadu_si256(hp_ptr.add(32) as *const __m256i);
    let h6 = _mm256_zextsi128_si256(_mm_loadu_si128(hp_ptr.add(48) as *const __m128i));

    let p01 = _mm256_madd_epi16(h01, q256);
    let p23 = _mm256_madd_epi16(h23, q256);
    let p45 = _mm256_madd_epi16(h45, q256);
    let p67 = _mm256_madd_epi16(h6, q256);

    // Zero-vphaddd 4-cycle horizontal reduction (lanes: [d0, d2, d4, d6 | d1, d3, d5, 0]).
    let s0123 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(p01, p23),
        _mm256_unpackhi_epi32(p01, p23),
    );
    let s4567 = _mm256_add_epi32(
        _mm256_unpacklo_epi32(p45, p67),
        _mm256_unpackhi_epi32(p45, p67),
    );
    let dots = _mm256_add_epi32(
        _mm256_unpacklo_epi64(s0123, s4567),
        _mm256_unpackhi_epi64(s0123, s4567),
    );
    let mask = (_mm256_movemask_ps(_mm256_castsi256_ps(dots)) as usize) & 127usize;
    *EYTZ8_I16_LUT.get_unchecked(mask) as usize
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn supernode8_i16_eval_child_avx2(hp: &[[i16; 8]; 7], q: &[i16; 8]) -> usize {
    let q128 = _mm_loadu_si128(q.as_ptr() as *const __m128i);
    let q256 = _mm256_broadcastsi128_si256(q128);
    supernode8_i16_eval_q256_avx2(hp.as_ptr() as *const i16, q256)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn supernode8_i16_eval_child_neon(hp: &[[i16; 8]; 7], q: &[i16; 8]) -> usize {
    let q_lo = vld1_s16(q.as_ptr());
    let q_hi = vld1_s16(q.as_ptr().add(4));
    let mut dots = [0i32; 7];
    for k in 0..7 {
        let ptr = hp.get_unchecked(k).as_ptr();
        let prod = vmlal_s16(vmull_s16(vld1_s16(ptr), q_lo), vld1_s16(ptr.add(4)), q_hi);
        dots[k] = vaddvq_s32(prod);
    }
    let c0 = usize::from(dots[0] < 0);
    let n1 = 1 + c0;
    let c1 = usize::from(dots[n1] < 0);
    let n2 = 3 + (c0 << 1) + c1;
    let c2 = usize::from(dots[n2] < 0);
    (c0 << 2) | (c1 << 1) | c2
}

/// Evaluate all 7 splits of an `f32` 8-way SuperNode8 (`b_vec[k] + sum_j neg_a[j][k] * q_f32[j]`).
#[inline]
pub(crate) fn supernode8_f32_eval_child(
    b_vec: &[f32; 8],
    neg_a: &[[f32; 8]],
    q_f32: &[f32],
    tier: CpuTier,
) -> usize {
    let p = q_f32.len();
    assert!(neg_a.len() >= p, "SuperNode8 f32 neg_a slice too short");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; `neg_a.len() >= p` checked above.
        return unsafe { supernode8_f32_eval_child_avx2(b_vec, neg_a, q_f32) };
    }
    #[cfg(target_arch = "aarch64")]
    if tier >= CpuTier::Neon && CpuTier::active() >= CpuTier::Neon {
        // SAFETY: `tier >= Neon` and `CpuTier::active() >= Neon` verified; `neg_a.len() >= p` checked above.
        return unsafe { supernode8_f32_eval_child_neon(b_vec, neg_a, q_f32) };
    }
    let _ = tier;
    supernode8_f32_eval_child_scalar(b_vec, neg_a, q_f32)
}

#[inline]
fn supernode8_f32_eval_child_scalar(b_vec: &[f32; 8], neg_a: &[[f32; 8]], q_f32: &[f32]) -> usize {
    let mut d = *b_vec;
    for (j, &qj) in q_f32.iter().enumerate() {
        let row = &neg_a[j];
        for k in 0..7 {
            d[k] = fmadd_f32(row[k], qj, d[k]);
        }
    }
    let mut mask = 0usize;
    for (k, &dk) in d.iter().enumerate().take(7) {
        if dk.to_bits() & 0x8000_0000u32 != 0 {
            mask |= 1usize << k;
        }
    }
    EYTZ8_F32_LUT[mask] as usize
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn supernode8_f32_eval_planes_avx2(planes_ptr: *const [f32; 8], q_f32: &[f32]) -> usize {
    let mut d = _mm256_loadu_ps((*planes_ptr).as_ptr());
    let p = q_f32.len();
    for j in 0..p {
        let qv = _mm256_set1_ps(*q_f32.get_unchecked(j));
        let av = _mm256_loadu_ps((*planes_ptr.add(1 + j)).as_ptr());
        d = _mm256_fmadd_ps(av, qv, d);
    }
    let mask = (_mm256_movemask_ps(d) as usize) & 127usize;
    *EYTZ8_F32_LUT.get_unchecked(mask) as usize
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn supernode8_f32_eval_child_avx2(
    b_vec: &[f32; 8],
    neg_a: &[[f32; 8]],
    q_f32: &[f32],
) -> usize {
    let mut d = _mm256_loadu_ps(b_vec.as_ptr());
    let p = q_f32.len();
    for j in 0..p {
        let qv = _mm256_set1_ps(*q_f32.get_unchecked(j));
        let av = _mm256_loadu_ps(neg_a.get_unchecked(j).as_ptr());
        d = _mm256_fmadd_ps(av, qv, d);
    }
    let mask = (_mm256_movemask_ps(d) as usize) & 127usize;
    *EYTZ8_F32_LUT.get_unchecked(mask) as usize
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn supernode8_f32_eval_child_neon(
    b_vec: &[f32; 8],
    neg_a: &[[f32; 8]],
    q_f32: &[f32],
) -> usize {
    let mut d0 = vld1q_f32(b_vec.as_ptr());
    let mut d1 = vld1q_f32(b_vec.as_ptr().add(4));
    for j in 0..q_f32.len() {
        let qv = vdupq_n_f32(*q_f32.get_unchecked(j));
        let ptr = neg_a.get_unchecked(j).as_ptr();
        d0 = vfmaq_f32(d0, vld1q_f32(ptr), qv);
        d1 = vfmaq_f32(d1, vld1q_f32(ptr.add(4)), qv);
    }
    let mut out = [0.0f32; 8];
    vst1q_f32(out.as_mut_ptr(), d0);
    vst1q_f32(out.as_mut_ptr().add(4), d1);
    let mut mask = 0usize;
    for k in 0..7 {
        if out[k].to_bits() & 0x8000_0000u32 != 0 {
            mask |= 1usize << k;
        }
    }
    EYTZ8_F32_LUT[mask] as usize
}

// ---------------------------------------------------------------------------
// 2. Sound f64-Projected k-DOP Root Projection, Quantization, Packed Node Test & Leaf Filter
// ---------------------------------------------------------------------------

/// Project normalized `q_hat[..p]` onto `kp` (`8` or multiple of `16`, `<= 64`) directions in
/// full `f64` precision producing `out_y64[..kp]` (eliminates catastrophic `f32` cancellation).
#[inline]
pub(crate) fn kdop_root_project_f64(
    q_hat: &[f64],
    d_t: &[f64],
    kp: usize,
    out_y64: &mut [f64],
    tier: CpuTier,
) {
    let p = q_hat.len();
    assert!(kp == 8 || (kp >= 16 && kp.is_multiple_of(16) && kp <= 64));
    let need = p.checked_mul(kp).expect("kdop_root_project_f64 overflow");
    assert!(d_t.len() >= need && out_y64.len() >= kp);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked lengths asserted above.
        unsafe {
            kdop_root_project_f64_avx2(q_hat, d_t, kp, out_y64);
        }
        return;
    }
    let _ = tier;
    for d in 0..kp {
        let mut acc = 0.0f64;
        for (u, &qu) in q_hat.iter().enumerate() {
            acc = fmadd(d_t[u * kp + d], qu, acc);
        }
        out_y64[d] = acc;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn kdop_root_project_f64_avx2(q_hat: &[f64], d_t: &[f64], kp: usize, out_y64: &mut [f64]) {
    let p = q_hat.len();
    let d_ptr = d_t.as_ptr();
    let o_ptr = out_y64.as_mut_ptr();
    let mut off = 0usize;
    while off < kp {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        for u in 0..p {
            let qu = _mm256_set1_pd(*q_hat.get_unchecked(u));
            let row = d_ptr.add(u * kp + off);
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(row), qu, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(row.add(4)), qu, a1);
        }
        _mm256_storeu_pd(o_ptr.add(off), a0);
        _mm256_storeu_pd(o_ptr.add(off + 4), a1);
        off += 8;
    }
}

/// Quantize `f64` root projections `y64[..kp]` to global `i16` coordinates via cancellation-free
/// `(y64[d] - global_lo[d]) * q_scale[d] - 32500.0` with bit-exact `NaN -> 0` parity.
#[inline]
pub(crate) fn kdop_quantize_y64_i16(
    y64: &[f64],
    global_lo: &[f64],
    q_scale: &[f64],
    kp: usize,
    out_qy: &mut [i16],
    tier: CpuTier,
) {
    assert!(kp == 8 || (kp >= 16 && kp.is_multiple_of(16) && kp <= 64));
    assert!(y64.len() >= kp && global_lo.len() >= kp && q_scale.len() >= kp && out_qy.len() >= kp);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; lengths asserted above.
        unsafe {
            kdop_quantize_y64_i16_avx2(y64, global_lo, q_scale, kp, out_qy);
        }
        return;
    }
    let _ = tier;
    for d in 0..kp {
        let raw = (y64[d] - global_lo[d]) * q_scale[d] - 32_500.0;
        let clean = if raw.is_nan() {
            0.0
        } else {
            raw.clamp(-32_767.0, 32_767.0)
        };
        out_qy[d] = clean.round_ties_even() as i16;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kdop_quantize_y64_i16_avx2(
    y64: &[f64],
    global_lo: &[f64],
    q_scale: &[f64],
    kp: usize,
    out_qy: &mut [i16],
) {
    let y_ptr = y64.as_ptr();
    let lo_ptr = global_lo.as_ptr();
    let sc_ptr = q_scale.as_ptr();
    let o_ptr = out_qy.as_mut_ptr();
    let v_bias = _mm256_set1_pd(32_500.0);
    let vmin = _mm256_set1_pd(-32_767.0);
    let vmax = _mm256_set1_pd(32_767.0);

    let mut d = 0usize;
    while d < kp {
        let r0 = _mm256_sub_pd(
            _mm256_mul_pd(
                _mm256_sub_pd(
                    _mm256_loadu_pd(y_ptr.add(d)),
                    _mm256_loadu_pd(lo_ptr.add(d)),
                ),
                _mm256_loadu_pd(sc_ptr.add(d)),
            ),
            v_bias,
        );
        let r1 = _mm256_sub_pd(
            _mm256_mul_pd(
                _mm256_sub_pd(
                    _mm256_loadu_pd(y_ptr.add(d + 4)),
                    _mm256_loadu_pd(lo_ptr.add(d + 4)),
                ),
                _mm256_loadu_pd(sc_ptr.add(d + 4)),
            ),
            v_bias,
        );
        let c0 = _mm256_min_pd(
            vmax,
            _mm256_max_pd(vmin, _mm256_and_pd(r0, _mm256_cmp_pd(r0, r0, _CMP_EQ_OQ))),
        );
        let c1 = _mm256_min_pd(
            vmax,
            _mm256_max_pd(vmin, _mm256_and_pd(r1, _mm256_cmp_pd(r1, r1, _CMP_EQ_OQ))),
        );
        let i0 = _mm256_cvtpd_epi32(c0);
        let i1 = _mm256_cvtpd_epi32(c1);
        let p16 = _mm_packs_epi32(i0, i1);
        _mm_storeu_si128(o_ptr.add(d) as *mut __m128i, p16);
        d += 8;
    }
}

/// Cancellation-free `f64`-shifted `U8` quantization with sound parent-box early rejection.
/// Returns `false` iff any lane falls strictly outside `[-0.5, 255.5]` or is `NaN`.
#[inline]
fn kdop_quantize_y64_u8_scalar(
    y64: &[f64],
    plo: &[f32],
    pinv: &[f32],
    len: usize,
    out_uq: &mut [u8],
) -> bool {
    for d in 0..len {
        let f = ((y64[d] - plo[d] as f64) as f32) * pinv[d];
        if !(-0.5f32..=255.5f32).contains(&f) {
            return false;
        }
        out_uq[d] = f.round_ties_even().clamp(0.0f32, 255.0f32) as u8;
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn kdop_quantize_y64_u8_avx2(
    y64: *const f64,
    plo: *const f32,
    pinv: *const f32,
    len: usize,
    out_uq: *mut u8,
) -> bool {
    let v_lo_chk = _mm256_set1_ps(-0.5f32);
    let v_hi_chk = _mm256_set1_ps(255.5f32);
    let v0 = _mm256_setzero_ps();
    let v255 = _mm256_set1_ps(255.0f32);
    let mut d = 0usize;
    while d < len {
        let lo0 = _mm256_cvtps_pd(_mm_loadu_ps(plo.add(d)));
        let lo1 = _mm256_cvtps_pd(_mm_loadu_ps(plo.add(d + 4)));
        let diff0 = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_loadu_pd(y64.add(d)), lo0));
        let diff1 = _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_loadu_pd(y64.add(d + 4)), lo1));
        let diff8 = _mm256_insertf128_ps(_mm256_castps128_ps256(diff0), diff1, 1);
        let f = _mm256_mul_ps(diff8, _mm256_loadu_ps(pinv.add(d)));
        let out_m = _mm256_or_ps(
            _mm256_cmp_ps(f, v_lo_chk, _CMP_NGE_UQ),
            _mm256_cmp_ps(f, v_hi_chk, _CMP_NLE_UQ),
        );
        if _mm256_movemask_ps(out_m) != 0 {
            return false;
        }
        let fr = _mm256_round_ps(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let fc = _mm256_min_ps(v255, _mm256_max_ps(v0, fr));
        let iv = _mm256_cvtps_epi32(fc);
        let p16 = _mm_packus_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1));
        let p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(out_uq.add(d) as *mut __m128i, p8);
        d += 8;
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_epi16_avx2(v: __m256i) -> i16 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut m = _mm_min_epi16(lo, hi);
    m = _mm_min_epi16(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
    m = _mm_min_epi16(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
    m = _mm_min_epi16(m, _mm_shufflelo_epi16(m, 0b10_11_00_01));
    _mm_extract_epi16(m, 0) as i16
}

#[inline]
fn read_u32_ne(bytes: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_i16_ne(bytes: &[u8], off: usize) -> i16 {
    i16::from_ne_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_f32_ne(bytes: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn kdop_box_pass_i16_scalar(
    bounds: &[i16],
    qy: &[i16],
    kp: usize,
    compute_pen: bool,
) -> Option<i32> {
    if kp == 8 {
        let mut min_d = i16::MAX;
        for d in 0..8 {
            let dl = qy[d].saturating_sub(bounds[d]);
            let dh = bounds[8 + d].saturating_sub(qy[d]);
            let dm = dl.min(dh);
            if dm < 0 {
                return None;
            }
            if compute_pen && dm < min_d {
                min_d = dm;
            }
        }
        return Some(if compute_pen { min_d as i32 } else { 0 });
    }
    let nch = kp >> 4;
    let mut min_d = i16::MAX;
    for ch in 0..nch {
        let b_off = ch * 32;
        let q_off = ch * 16;
        for t in 0..16 {
            let qv = qy[q_off + t];
            let dl = qv.saturating_sub(bounds[b_off + t]);
            let dh = bounds[b_off + 16 + t].saturating_sub(qv);
            let dm = dl.min(dh);
            if dm < 0 {
                return None;
            }
            if compute_pen && dm < min_d {
                min_d = dm;
            }
        }
    }
    Some(if compute_pen { min_d as i32 } else { 0 })
}

#[inline]
fn kdop_box_pass_u8_scalar(bounds: &[u8], uq: &[u8], kp: usize, compute_pen: bool) -> Option<i32> {
    if kp == 8 {
        let mut min_d = 255u8;
        for d in 0..8 {
            let lo = bounds[d];
            let hi = bounds[8 + d];
            let v = uq[d];
            if v < lo || v > hi {
                return None;
            }
            if compute_pen {
                min_d = min_d.min(v - lo).min(hi - v);
            }
        }
        return Some(if compute_pen { min_d as i32 } else { 0 });
    }
    let nch = kp >> 4;
    let mut min_d = 255u8;
    for ch in 0..nch {
        let b_off = ch * 32;
        let q_off = ch * 16;
        for t in 0..16 {
            let lo = bounds[b_off + t];
            let hi = bounds[b_off + 16 + t];
            let v = uq[q_off + t];
            if v < lo || v > hi {
                return None;
            }
            if compute_pen {
                min_d = min_d.min(v - lo).min(hi - v);
            }
        }
    }
    Some(if compute_pen { min_d as i32 } else { 0 })
}

/// Quantize mean `k-DOP` `i16` box width into a deterministic quarter-octave tightness bonus
/// (`0..=65_536`, `4096` per octave) using IEEE-754 exponent + top 2 mantissa bits.
///
/// Zero `libm` calls, safe clamping on `0`/subnormal/`Inf`/`NaN`, and bit-exact between Scalar
/// and AVX2 because every `sum_wf <= 64 * 65535 = 4_194_240 < 2^24` is exact in `f32`.
#[inline(always)]
fn kdop_tightness_bonus(sum_wf: f32, inv_kp: f32) -> i32 {
    let mean_w = sum_wf * inv_kp;
    if mean_w.is_finite() && mean_w > 0.0 {
        let q_oct = (((mean_w.to_bits() >> 21) & 0x3FFu32) as i32).clamp(508, 572);
        (572 - q_oct) * 1024
    } else {
        0
    }
}

#[inline(always)]
fn finish_order_score_scalar(
    order_mode: u8,
    min_d: i16,
    min_rel: f32,
    sum_rel: f32,
    sum_wf: f32,
    inv_kp: f32,
) -> i32 {
    match order_mode {
        0 => min_d as i32,
        1 => (min_rel * 65536.0) as i32,
        _ => {
            let raw = min_rel * 32768.0 + (sum_rel * inv_kp) * 32768.0;
            let pen_rel = if raw.is_finite() {
                raw.clamp(0.0, 65536.0) as i32
            } else {
                0
            };
            let tight_bonus = kdop_tightness_bonus(sum_wf, inv_kp);
            let eff_tight = if min_rel == 0.0 {
                tight_bonus >> 1
            } else {
                tight_bonus
            };
            pen_rel + eff_tight
        }
    }
}

/// Evaluate per-node local tight slabs for internal node `node_idx`, returning an 8-bit surviving
/// child mask (`bit c == 1` iff child `c` passes all installed slabs).
///
/// Strictly fail-open (`0xFF`) when disabled, uninstalled on `node_idx`, `q_hat.len() < p`, or on
/// non-finite `dy`. Soundly equivalent & box-dominated across AVX2+FMA and Scalar (zero `.mul_add(` -> 0 ELF FMA imports).
#[inline]
pub(crate) fn kdop_test_local_slabs(
    bvh: &KdopBvh,
    node_idx: usize,
    q_hat: &[f64],
    tier: CpuTier,
) -> u8 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `kdop_test_local_slabs_avx2` checks all slice lengths/offsets and uses unaligned loads.
        return unsafe { kdop_test_local_slabs_avx2(bvh, node_idx, q_hat) };
    }
    let _ = tier;
    bvh.test_local_slabs_scalar(node_idx, q_hat)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn kdop_test_local_slabs_avx2(bvh: &KdopBvh, node_idx: usize, q_hat: &[f64]) -> u8 {
    let Some(bytes) = bvh.local_slab_slice(node_idx) else {
        return 0xFF;
    };
    let p = bvh.p;
    if q_hat.len() < p {
        return 0xFF;
    }
    let n_dirs = bvh.local_slab_dirs;
    let stride = bvh.local_slab_stride_bytes;
    let base_off = bvh.local_slab_base_offset();
    let lo_off = bvh.local_slab_lo_offset();
    let hi_off = bvh.local_slab_hi_offset();
    let p_bytes_ok = matches!(p.checked_mul(4), Some(v) if v <= base_off);
    let base_ok = matches!(base_off.checked_add(8), Some(v) if v <= lo_off);
    let lo_ok = matches!(lo_off.checked_add(32), Some(v) if v <= hi_off);
    let hi_ok = matches!(hi_off.checked_add(32), Some(v) if v <= stride);
    let total_ok = matches!(n_dirs.checked_mul(stride), Some(tot) if tot <= bytes.len());
    if n_dirs == 0 || !p_bytes_ok || !base_ok || !lo_ok || !hi_ok || !total_ok {
        return 0xFF;
    }

    let base_ptr = bytes.as_ptr();
    let q_ptr = q_hat.as_ptr();
    let mut mask = 0xFFu8;

    for s in 0..n_dirs {
        let sb = base_ptr.add(s * stride);
        let dot_sd = if p >= 4 {
            let mut acc = _mm256_setzero_pd();
            let mut j = 0usize;
            while j + 4 <= p {
                let vf = _mm_loadu_ps(sb.add(j * 4) as *const f32);
                let vd = _mm256_cvtps_pd(vf);
                let qd = _mm256_loadu_pd(q_ptr.add(j));
                acc = _mm256_fmadd_pd(vd, qd, acc);
                j += 4;
            }
            let hi128 = _mm256_extractf128_pd(acc, 1);
            let lo128 = _mm256_castpd256_pd128(acc);
            let sum128 = _mm_add_pd(lo128, hi128);
            let hi64 = _mm_unpackhi_pd(sum128, sum128);
            let mut sd = _mm_add_sd(sum128, hi64);
            while j < p {
                let vj = core::ptr::read_unaligned(sb.add(j * 4) as *const f32) as f64;
                let qj = *q_ptr.add(j);
                sd = _mm_fmadd_sd(_mm_set_sd(vj), _mm_set_sd(qj), sd);
                j += 1;
            }
            sd
        } else {
            let mut sd = _mm_setzero_pd();
            for j in 0..p {
                let vj = core::ptr::read_unaligned(sb.add(j * 4) as *const f32) as f64;
                let qj = *q_ptr.add(j);
                sd = _mm_fmadd_sd(_mm_set_sd(vj), _mm_set_sd(qj), sd);
            }
            sd
        };
        let dot = _mm_cvtsd_f64(dot_sd);
        let base = core::ptr::read_unaligned(sb.add(base_off) as *const f64);
        let dy = (dot - base) as f32;
        if !dy.is_finite() {
            continue;
        }
        let vdy = _mm256_set1_ps(dy);
        let lo_ptr = sb.add(lo_off) as *const f32;
        let hi_ptr = sb.add(hi_off) as *const f32;
        let rej = _mm256_or_ps(
            _mm256_cmp_ps(vdy, _mm256_loadu_ps(lo_ptr), _CMP_LT_OQ),
            _mm256_cmp_ps(vdy, _mm256_loadu_ps(hi_ptr), _CMP_GT_OQ),
        );
        mask &= !(_mm256_movemask_ps(rej) as u8);
        if mask == 0 {
            return 0;
        }
    }
    mask
}

/// Test all up to 8 children of a packed `I16` BVH internal node (`[children(32B), i16_bounds]`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_test_node_i16_packed(
    node_bytes: &[u8],
    qy: &[i16],
    kp: usize,
    compute_pen: bool,
    order_mode: u8,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
    tier: CpuTier,
) -> usize {
    kdop_test_node_i16_packed_masked(
        node_bytes,
        qy,
        kp,
        compute_pen,
        order_mode,
        0xFF,
        out_ch,
        out_pen,
        tier,
    )
}

/// Test children selected by `slab_mask` (bit `c == 1`) of a packed `I16` BVH internal node,
/// skipping masked-out children without reading their `k-DOP` bounds.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_test_node_i16_packed_masked(
    node_bytes: &[u8],
    qy: &[i16],
    kp: usize,
    compute_pen: bool,
    order_mode: u8,
    slab_mask: u8,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
    tier: CpuTier,
) -> usize {
    assert!(kp == 8 || (kp >= 16 && kp.is_multiple_of(16) && kp <= 64));
    let need = 32usize
        .checked_add(kp.checked_mul(32).expect("kdop_test_node_i16 overflow"))
        .expect("kdop_test_node_i16 overflow");
    assert!(node_bytes.len() >= need && qy.len() >= kp);
    if slab_mask == 0 {
        return 0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked length asserted above.
        return unsafe {
            kdop_test_node_i16_packed_avx2(
                node_bytes.as_ptr(),
                qy.as_ptr(),
                kp,
                compute_pen,
                order_mode,
                slab_mask,
                out_ch,
                out_pen,
            )
        };
    }
    let _ = tier;
    let b_bytes = &node_bytes[32..];
    let mut nhit = 0usize;
    let inv_kp = 1.0f32 / (kp as f32);
    if kp == 8 {
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = read_u32_ne(node_bytes, c * 4);
            if ch_h == u32::MAX {
                break;
            }
            let mut min_d = i16::MAX;
            let mut min_rel = 1.0f32;
            let mut sum_rel = 0.0f32;
            let mut sum_wf = 0.0f32;
            let mut ok = true;
            let off = c * 16;
            for d in 0..8 {
                let lo = read_i16_ne(b_bytes, (off + d) * 2);
                let hi = read_i16_ne(b_bytes, (off + 8 + d) * 2);
                let q = qy[d];
                if q < lo || q > hi {
                    ok = false;
                    break;
                }
                if compute_pen {
                    let dm = q.saturating_sub(lo).min(hi.saturating_sub(q));
                    if order_mode == 0 {
                        if dm < min_d {
                            min_d = dm;
                        }
                    } else {
                        let w = ((hi as i32) - (lo as i32)).max(1) as f32;
                        let r = (dm as f32) / w;
                        if r < min_rel {
                            min_rel = r;
                        }
                        sum_rel += r;
                        sum_wf += w;
                    }
                }
            }
            if ok {
                out_ch[nhit] = ch_h;
                out_pen[nhit] = if compute_pen {
                    finish_order_score_scalar(order_mode, min_d, min_rel, sum_rel, sum_wf, inv_kp)
                } else {
                    0
                };
                nhit += 1;
            }
        }
    } else {
        let nch = kp >> 4;
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = read_u32_ne(node_bytes, c * 4);
            if ch_h == u32::MAX {
                break;
            }
            let mut min_d = i16::MAX;
            let mut min_rel = 1.0f32;
            let mut sum_rel = 0.0f32;
            let mut sum_wf = 0.0f32;
            let mut ok = true;
            'ch_loop: for ch in 0..nch {
                let off = ch * 8 * 32 + c * 32;
                let q_off = ch * 16;
                for t in 0..16 {
                    let qv = qy[q_off + t];
                    let lo = read_i16_ne(b_bytes, (off + t) * 2);
                    let hi = read_i16_ne(b_bytes, (off + 16 + t) * 2);
                    if qv < lo || qv > hi {
                        ok = false;
                        break 'ch_loop;
                    }
                    if compute_pen {
                        let dm = qv.saturating_sub(lo).min(hi.saturating_sub(qv));
                        if order_mode == 0 {
                            if dm < min_d {
                                min_d = dm;
                            }
                        } else {
                            let w = ((hi as i32) - (lo as i32)).max(1) as f32;
                            let r = (dm as f32) / w;
                            if r < min_rel {
                                min_rel = r;
                            }
                            sum_rel += r;
                            sum_wf += w;
                        }
                    }
                }
            }
            if ok {
                out_ch[nhit] = ch_h;
                out_pen[nhit] = if compute_pen {
                    finish_order_score_scalar(order_mode, min_d, min_rel, sum_rel, sum_wf, inv_kp)
                } else {
                    0
                };
                nhit += 1;
            }
        }
    }
    nhit
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rel_stats_i16x16_avx2(lo: __m256i, hi: __m256i, dm: __m256i) -> (__m256, __m256, __m256) {
    let one = _mm256_set1_epi32(1);
    let lo_l = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo));
    let hi_l = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi));
    let dm_l = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(dm));
    let wf_l = _mm256_cvtepi32_ps(_mm256_max_epi32(_mm256_sub_epi32(hi_l, lo_l), one));
    let r_l = _mm256_mul_ps(_mm256_cvtepi32_ps(dm_l), _mm256_rcp_ps(wf_l));

    let lo_h = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo, 1));
    let hi_h = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi, 1));
    let dm_h = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(dm, 1));
    let wf_h = _mm256_cvtepi32_ps(_mm256_max_epi32(_mm256_sub_epi32(hi_h, lo_h), one));
    let r_h = _mm256_mul_ps(_mm256_cvtepi32_ps(dm_h), _mm256_rcp_ps(wf_h));
    (
        _mm256_min_ps(r_l, r_h),
        _mm256_add_ps(r_l, r_h),
        _mm256_add_ps(wf_l, wf_h),
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmin_ps_avx2(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let mut m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    _mm_cvtss_f32(m)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps_avx2(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let mut s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn finish_order_score_avx2(
    order_mode: u8,
    min_rel_v: __m256,
    sum_rel_v: __m256,
    sum_wf_v: __m256,
    inv_kp: f32,
) -> i32 {
    let min_rel = hmin_ps_avx2(min_rel_v);
    match order_mode {
        1 => (min_rel * 65536.0) as i32,
        _ => {
            let raw = min_rel * 32768.0 + (hsum_ps_avx2(sum_rel_v) * inv_kp) * 32768.0;
            let pen_rel = if raw.is_finite() {
                raw.clamp(0.0, 65536.0) as i32
            } else {
                0
            };
            let tight_bonus = kdop_tightness_bonus(hsum_ps_avx2(sum_wf_v), inv_kp);
            let eff_tight = if min_rel == 0.0 {
                tight_bonus >> 1
            } else {
                tight_bonus
            };
            pen_rel + eff_tight
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn kdop_test_node_i16_packed_avx2(
    node_ptr: *const u8,
    q_ptr: *const i16,
    kp: usize,
    compute_pen: bool,
    order_mode: u8,
    slab_mask: u8,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
) -> usize {
    if slab_mask == 0 {
        return 0;
    }
    let ch_ptr = node_ptr as *const u32;
    let b_ptr = node_ptr.add(32) as *const i16;
    let mut nhit = 0usize;
    let inv_kp = 1.0f32 / (kp as f32);
    if kp == 8 {
        let q128 = _mm_loadu_si128(q_ptr as *const __m128i);
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = core::ptr::read_unaligned(ch_ptr.add(c));
            if ch_h == u32::MAX {
                break;
            }
            let bp = b_ptr.add(c * 16);
            let lo = _mm_loadu_si128(bp as *const __m128i);
            let hi = _mm_loadu_si128(bp.add(8) as *const __m128i);
            let dm = _mm_min_epi16(_mm_subs_epi16(q128, lo), _mm_subs_epi16(hi, q128));
            if (_mm_movemask_epi8(dm) as u32 & 0xAAAAu32) == 0 {
                *out_ch.get_unchecked_mut(nhit) = ch_h;
                let pen = if compute_pen {
                    if order_mode != 0 {
                        let one = _mm256_set1_epi32(1);
                        let wf = _mm256_cvtepi32_ps(_mm256_max_epi32(
                            _mm256_sub_epi32(_mm256_cvtepi16_epi32(hi), _mm256_cvtepi16_epi32(lo)),
                            one,
                        ));
                        let rv = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(dm)),
                            _mm256_rcp_ps(wf),
                        );
                        finish_order_score_avx2(order_mode, rv, rv, wf, inv_kp)
                    } else {
                        let mut m = _mm_min_epi16(dm, _mm_shuffle_epi32(dm, 0b01_00_11_10));
                        m = _mm_min_epi16(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
                        m = _mm_min_epi16(m, _mm_shufflelo_epi16(m, 0b10_11_00_01));
                        (_mm_extract_epi16(m, 0) as i16) as i32
                    }
                } else {
                    0
                };
                *out_pen.get_unchecked_mut(nhit) = pen;
                nhit += 1;
            }
        }
        return nhit;
    }
    if kp == 16 {
        let q0 = _mm256_loadu_si256(q_ptr as *const __m256i);
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = core::ptr::read_unaligned(ch_ptr.add(c));
            if ch_h == u32::MAX {
                break;
            }
            let bp = b_ptr.add(c * 32);
            let lo = _mm256_loadu_si256(bp as *const __m256i);
            let hi = _mm256_loadu_si256(bp.add(16) as *const __m256i);
            let dm = _mm256_min_epi16(_mm256_subs_epi16(q0, lo), _mm256_subs_epi16(hi, q0));
            if (_mm256_movemask_epi8(dm) as u32 & 0xAAAA_AAAAu32) == 0 {
                *out_ch.get_unchecked_mut(nhit) = ch_h;
                *out_pen.get_unchecked_mut(nhit) = if compute_pen {
                    if order_mode != 0 {
                        let (mr, sr, sw) = rel_stats_i16x16_avx2(lo, hi, dm);
                        finish_order_score_avx2(order_mode, mr, sr, sw, inv_kp)
                    } else {
                        hmin_epi16_avx2(dm) as i32
                    }
                } else {
                    0
                };
                nhit += 1;
            }
        }
        return nhit;
    }
    let nch = kp >> 4;
    let q0 = _mm256_loadu_si256(q_ptr as *const __m256i);
    let mut cand_c = [0usize; 8];
    let mut cand_dm = [_mm256_setzero_si256(); 8];
    let mut cand_lo = [_mm256_setzero_si256(); 8];
    let mut cand_hi = [_mm256_setzero_si256(); 8];
    let mut ncand = 0usize;
    for c in 0..8 {
        if (slab_mask & (1u8 << c)) == 0 {
            continue;
        }
        if core::ptr::read_unaligned(ch_ptr.add(c)) == u32::MAX {
            break;
        }
        let bp = b_ptr.add(c * 32);
        let lo = _mm256_loadu_si256(bp as *const __m256i);
        let hi = _mm256_loadu_si256(bp.add(16) as *const __m256i);
        let dm = _mm256_min_epi16(_mm256_subs_epi16(q0, lo), _mm256_subs_epi16(hi, q0));
        if (_mm256_movemask_epi8(dm) as u32 & 0xAAAA_AAAAu32) == 0 {
            cand_c[ncand] = c;
            cand_dm[ncand] = dm;
            cand_lo[ncand] = lo;
            cand_hi[ncand] = hi;
            ncand += 1;
        }
    }
    for i in 0..ncand {
        let c = cand_c[i];
        let mut dm_all = cand_dm[i];
        let (mut min_r, mut sum_r, mut sum_w) = if compute_pen && order_mode != 0 {
            rel_stats_i16x16_avx2(cand_lo[i], cand_hi[i], cand_dm[i])
        } else {
            (
                _mm256_set1_ps(1.0),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        };
        let mut ok = true;
        for ch in 1..nch {
            let qv = _mm256_loadu_si256(q_ptr.add(ch * 16) as *const __m256i);
            let bp = b_ptr.add(ch * 8 * 32 + c * 32);
            let lo = _mm256_loadu_si256(bp as *const __m256i);
            let hi = _mm256_loadu_si256(bp.add(16) as *const __m256i);
            let dm = _mm256_min_epi16(_mm256_subs_epi16(qv, lo), _mm256_subs_epi16(hi, qv));
            if (_mm256_movemask_epi8(dm) as u32 & 0xAAAA_AAAAu32) != 0 {
                ok = false;
                break;
            }
            if compute_pen {
                if order_mode != 0 {
                    let (mr, sr, sw) = rel_stats_i16x16_avx2(lo, hi, dm);
                    min_r = _mm256_min_ps(min_r, mr);
                    sum_r = _mm256_add_ps(sum_r, sr);
                    sum_w = _mm256_add_ps(sum_w, sw);
                } else {
                    dm_all = _mm256_min_epi16(dm_all, dm);
                }
            }
        }
        if ok {
            *out_ch.get_unchecked_mut(nhit) = core::ptr::read_unaligned(ch_ptr.add(c));
            *out_pen.get_unchecked_mut(nhit) = if compute_pen {
                if order_mode != 0 {
                    finish_order_score_avx2(order_mode, min_r, sum_r, sum_w, inv_kp)
                } else {
                    hmin_epi16_avx2(dm_all) as i32
                }
            } else {
                0
            };
            nhit += 1;
        }
    }
    nhit
}

/// Filter all items `[start..start+cnt]` in an `I16Global` BVH leaf in ONE batched SIMD call.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_filter_leaf_i16(
    leaf_bounds: &[i16],
    leaf_orig_reg: &[u32],
    start: usize,
    cnt: usize,
    qy: &[i16],
    lkp: usize,
    compute_pen: bool,
    out_reg: &mut [u32; 64],
    out_li: &mut [u32; 64],
    out_pen: &mut [i32; 64],
    tier: CpuTier,
) -> usize {
    assert!(lkp == 8 || (lkp >= 16 && lkp.is_multiple_of(16) && lkp <= 64));
    let end = start
        .checked_add(cnt)
        .expect("kdop_filter_leaf_i16 start+cnt overflow");
    let need = end
        .checked_mul(2 * lkp)
        .expect("kdop_filter_leaf_i16 bounds overflow");
    assert!(
        cnt <= 64 && end <= leaf_orig_reg.len() && leaf_bounds.len() >= need && qy.len() >= lkp
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            kdop_filter_leaf_i16_avx2(
                leaf_bounds.as_ptr(),
                leaf_orig_reg.as_ptr(),
                start,
                cnt,
                qy.as_ptr(),
                lkp,
                compute_pen,
                out_reg,
                out_li,
                out_pen,
            )
        };
    }
    let _ = tier;
    let mut npass = 0usize;
    for li in start..end {
        let b = &leaf_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
        if let Some(pen) = kdop_box_pass_i16_scalar(b, qy, lkp, compute_pen) {
            out_reg[npass] = leaf_orig_reg[li];
            out_li[npass] = li as u32;
            out_pen[npass] = pen;
            npass += 1;
        }
    }
    npass
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn kdop_filter_leaf_i16_avx2(
    b_ptr: *const i16,
    r_ptr: *const u32,
    start: usize,
    cnt: usize,
    q_ptr: *const i16,
    lkp: usize,
    compute_pen: bool,
    out_reg: &mut [u32; 64],
    out_li: &mut [u32; 64],
    out_pen: &mut [i32; 64],
) -> usize {
    let mut npass = 0usize;
    if lkp == 8 {
        let q128 = _mm_loadu_si128(q_ptr as *const __m128i);
        for li in start..(start + cnt) {
            let bp = b_ptr.add(li * 16);
            let lo = _mm_loadu_si128(bp as *const __m128i);
            let hi = _mm_loadu_si128(bp.add(8) as *const __m128i);
            let dm = _mm_min_epi16(_mm_subs_epi16(q128, lo), _mm_subs_epi16(hi, q128));
            if (_mm_movemask_epi8(dm) as u32 & 0xAAAAu32) == 0 {
                *out_reg.get_unchecked_mut(npass) = *r_ptr.add(li);
                *out_li.get_unchecked_mut(npass) = li as u32;
                let pen = if compute_pen {
                    let mut m = _mm_min_epi16(dm, _mm_shuffle_epi32(dm, 0b01_00_11_10));
                    m = _mm_min_epi16(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
                    m = _mm_min_epi16(m, _mm_shufflelo_epi16(m, 0b10_11_00_01));
                    (_mm_extract_epi16(m, 0) as i16) as i32
                } else {
                    0
                };
                *out_pen.get_unchecked_mut(npass) = pen;
                npass += 1;
            }
        }
        return npass;
    }
    if lkp == 16 {
        let q0 = _mm256_loadu_si256(q_ptr as *const __m256i);
        for li in start..(start + cnt) {
            let bp = b_ptr.add(li * 32);
            let lo = _mm256_loadu_si256(bp as *const __m256i);
            let hi = _mm256_loadu_si256(bp.add(16) as *const __m256i);
            let dm = _mm256_min_epi16(_mm256_subs_epi16(q0, lo), _mm256_subs_epi16(hi, q0));
            if (_mm256_movemask_epi8(dm) as u32 & 0xAAAA_AAAAu32) == 0 {
                *out_reg.get_unchecked_mut(npass) = *r_ptr.add(li);
                *out_li.get_unchecked_mut(npass) = li as u32;
                *out_pen.get_unchecked_mut(npass) = if compute_pen {
                    hmin_epi16_avx2(dm) as i32
                } else {
                    0
                };
                npass += 1;
            }
        }
        return npass;
    }
    let nch = lkp >> 4;
    let q0 = _mm256_loadu_si256(q_ptr as *const __m256i);
    for li in start..(start + cnt) {
        let base = b_ptr.add(li * 2 * lkp);
        let lo0 = _mm256_loadu_si256(base as *const __m256i);
        let hi0 = _mm256_loadu_si256(base.add(16) as *const __m256i);
        let mut dm_all = _mm256_min_epi16(_mm256_subs_epi16(q0, lo0), _mm256_subs_epi16(hi0, q0));
        if (_mm256_movemask_epi8(dm_all) as u32 & 0xAAAA_AAAAu32) != 0 {
            continue;
        }
        let mut ok = true;
        for ch in 1..nch {
            let qv = _mm256_loadu_si256(q_ptr.add(ch * 16) as *const __m256i);
            let bp = base.add(ch * 32);
            let lo = _mm256_loadu_si256(bp as *const __m256i);
            let hi = _mm256_loadu_si256(bp.add(16) as *const __m256i);
            let dm = _mm256_min_epi16(_mm256_subs_epi16(qv, lo), _mm256_subs_epi16(hi, qv));
            if (_mm256_movemask_epi8(dm) as u32 & 0xAAAA_AAAAu32) != 0 {
                ok = false;
                break;
            }
            if compute_pen {
                dm_all = _mm256_min_epi16(dm_all, dm);
            }
        }
        if ok {
            *out_reg.get_unchecked_mut(npass) = *r_ptr.add(li);
            *out_li.get_unchecked_mut(npass) = li as u32;
            *out_pen.get_unchecked_mut(npass) = if compute_pen {
                hmin_epi16_avx2(dm_all) as i32
            } else {
                0
            };
            npass += 1;
        }
    }
    npass
}

/// Test all up to 8 children of a packed `U8Cw` BVH internal node
/// (`[children(32B), plo[kp], pinv[kp], u8_bounds(16*kp B)]`) using `f64` root projections `y64`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_test_node_u8_packed(
    node_bytes: &[u8],
    y64: &[f64],
    kp: usize,
    compute_pen: bool,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
    tier: CpuTier,
) -> usize {
    kdop_test_node_u8_packed_masked(
        node_bytes,
        y64,
        kp,
        compute_pen,
        0xFF,
        out_ch,
        out_pen,
        tier,
    )
}

/// Test children selected by `slab_mask` (bit `c == 1`) of a packed `U8Cw` BVH internal node,
/// skipping masked-out children without reading their `k-DOP` bounds.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_test_node_u8_packed_masked(
    node_bytes: &[u8],
    y64: &[f64],
    kp: usize,
    compute_pen: bool,
    slab_mask: u8,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
    tier: CpuTier,
) -> usize {
    assert!(kp == 8 || (kp >= 16 && kp.is_multiple_of(16) && kp <= 64));
    let need = 32usize
        .checked_add(kp.checked_mul(24).expect("kdop_test_node_u8 overflow"))
        .expect("kdop_test_node_u8 overflow");
    assert!(node_bytes.len() >= need && y64.len() >= kp);
    if slab_mask == 0 {
        return 0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked length asserted above.
        return unsafe {
            kdop_test_node_u8_packed_avx2(
                node_bytes.as_ptr(),
                y64.as_ptr(),
                kp,
                compute_pen,
                slab_mask,
                out_ch,
                out_pen,
            )
        };
    }
    let _ = tier;
    let mut plo = [0.0f32; 64];
    let mut pinv = [0.0f32; 64];
    for d in 0..kp {
        plo[d] = read_f32_ne(node_bytes, 32 + d * 4);
        pinv[d] = read_f32_ne(node_bytes, 32 + 4 * kp + d * 4);
    }
    let mut uq = [0u8; 64];
    if !kdop_quantize_y64_u8_scalar(y64, &plo[..kp], &pinv[..kp], kp, &mut uq[..kp]) {
        return 0;
    }
    let b_bytes = &node_bytes[32 + 8 * kp..];
    let mut nhit = 0usize;
    if kp == 8 {
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = read_u32_ne(node_bytes, c * 4);
            if ch_h == u32::MAX {
                break;
            }
            if let Some(pen) =
                kdop_box_pass_u8_scalar(&b_bytes[c * 16..(c + 1) * 16], &uq[..8], 8, compute_pen)
            {
                out_ch[nhit] = ch_h;
                out_pen[nhit] = pen;
                nhit += 1;
            }
        }
    } else {
        let nch = kp >> 4;
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = read_u32_ne(node_bytes, c * 4);
            if ch_h == u32::MAX {
                break;
            }
            let mut pen_all = i32::MAX;
            let mut ok = true;
            for ch in 0..nch {
                let off = ch * 8 * 32 + c * 32;
                match kdop_box_pass_u8_scalar(
                    &b_bytes[off..off + 32],
                    &uq[ch * 16..(ch + 1) * 16],
                    16,
                    compute_pen,
                ) {
                    Some(p_ch) => {
                        if compute_pen && p_ch < pen_all {
                            pen_all = p_ch;
                        }
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                out_ch[nhit] = ch_h;
                out_pen[nhit] = if compute_pen { pen_all } else { 0 };
                nhit += 1;
            }
        }
    }
    nhit
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn kdop_test_node_u8_packed_avx2(
    node_ptr: *const u8,
    y64_ptr: *const f64,
    kp: usize,
    compute_pen: bool,
    slab_mask: u8,
    out_ch: &mut [u32; 8],
    out_pen: &mut [i32; 8],
) -> usize {
    if slab_mask == 0 {
        return 0;
    }
    let ch_ptr = node_ptr as *const u32;
    let plo_ptr = node_ptr.add(32) as *const f32;
    let pinv_ptr = node_ptr.add(32 + 4 * kp) as *const f32;
    let b_ptr = node_ptr.add(32 + 8 * kp);
    let mut uq = [0u8; 64];
    let mut nhit = 0usize;

    if kp == 8 {
        if !kdop_quantize_y64_u8_avx2(y64_ptr, plo_ptr, pinv_ptr, 8, uq.as_mut_ptr()) {
            return 0;
        }
        let uqv = _mm_loadl_epi64(uq.as_ptr() as *const __m128i);
        for c in 0..8 {
            if (slab_mask & (1u8 << c)) == 0 {
                continue;
            }
            let ch_h = core::ptr::read_unaligned(ch_ptr.add(c));
            if ch_h == u32::MAX {
                break;
            }
            let bp = b_ptr.add(c * 16);
            let qlo = _mm_loadl_epi64(bp as *const __m128i);
            let qhi = _mm_loadl_epi64(bp.add(8) as *const __m128i);
            let fail = _mm_or_si128(_mm_subs_epu8(qlo, uqv), _mm_subs_epu8(uqv, qhi));
            if (_mm_cvtsi128_si32(fail) | _mm_extract_epi32(fail, 1)) == 0 {
                *out_ch.get_unchecked_mut(nhit) = ch_h;
                let pen = if compute_pen {
                    let mut dm = _mm_min_epu8(_mm_subs_epu8(uqv, qlo), _mm_subs_epu8(qhi, uqv));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 4));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 2));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 1));
                    _mm_cvtsi128_si32(dm) & 0xFF
                } else {
                    0
                };
                *out_pen.get_unchecked_mut(nhit) = pen;
                nhit += 1;
            }
        }
        return nhit;
    }

    if !kdop_quantize_y64_u8_avx2(y64_ptr, plo_ptr, pinv_ptr, 16, uq.as_mut_ptr()) {
        return 0;
    }
    let uq0 = _mm_loadu_si128(uq.as_ptr() as *const __m128i);
    let nch = kp >> 4;
    let mut cand_c = [0usize; 8];
    let mut cand_dm = [_mm_setzero_si128(); 8];
    let mut ncand = 0usize;
    for c in 0..8 {
        if (slab_mask & (1u8 << c)) == 0 {
            continue;
        }
        if core::ptr::read_unaligned(ch_ptr.add(c)) == u32::MAX {
            break;
        }
        let bp = b_ptr.add(c * 32);
        let qlo = _mm_loadu_si128(bp as *const __m128i);
        let qhi = _mm_loadu_si128(bp.add(16) as *const __m128i);
        let fail = _mm_or_si128(_mm_subs_epu8(qlo, uq0), _mm_subs_epu8(uq0, qhi));
        if _mm_testz_si128(fail, fail) != 0 {
            cand_c[ncand] = c;
            if compute_pen {
                cand_dm[ncand] = _mm_min_epu8(_mm_subs_epu8(uq0, qlo), _mm_subs_epu8(qhi, uq0));
            }
            ncand += 1;
        }
    }
    let mut ch_ready = 1u8;
    for i in 0..ncand {
        let c = cand_c[i];
        let mut dm_all = cand_dm[i];
        let mut ok = true;
        for ch in 1..nch {
            let off_d = ch * 16;
            if (ch_ready & (1u8 << ch)) == 0 {
                if !kdop_quantize_y64_u8_avx2(
                    y64_ptr.add(off_d),
                    plo_ptr.add(off_d),
                    pinv_ptr.add(off_d),
                    16,
                    uq.as_mut_ptr().add(off_d),
                ) {
                    return 0;
                }
                ch_ready |= 1u8 << ch;
            }
            let uqv = _mm_loadu_si128(uq.as_ptr().add(off_d) as *const __m128i);
            let bp = b_ptr.add(ch * 8 * 32 + c * 32);
            let qlo = _mm_loadu_si128(bp as *const __m128i);
            let qhi = _mm_loadu_si128(bp.add(16) as *const __m128i);
            let fail = _mm_or_si128(_mm_subs_epu8(qlo, uqv), _mm_subs_epu8(uqv, qhi));
            if _mm_testz_si128(fail, fail) == 0 {
                ok = false;
                break;
            }
            if compute_pen {
                let dm = _mm_min_epu8(_mm_subs_epu8(uqv, qlo), _mm_subs_epu8(qhi, uqv));
                dm_all = _mm_min_epu8(dm_all, dm);
            }
        }
        if ok {
            *out_ch.get_unchecked_mut(nhit) = core::ptr::read_unaligned(ch_ptr.add(c));
            let pen = if compute_pen {
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 8));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 4));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 2));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 1));
                _mm_cvtsi128_si32(dm_all) & 0xFF
            } else {
                0
            };
            *out_pen.get_unchecked_mut(nhit) = pen;
            nhit += 1;
        }
    }
    nhit
}

/// Filter all items `[start..start+cnt]` in a `U8Local` BVH leaf in ONE batched SIMD call.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn kdop_filter_leaf_u8(
    leaf_bounds: &[u8],
    leaf_orig_reg: &[u32],
    plo: &[f32],
    pinv: &[f32],
    start: usize,
    cnt: usize,
    y64: &[f64],
    lkp: usize,
    compute_pen: bool,
    out_reg: &mut [u32; 64],
    out_li: &mut [u32; 64],
    out_pen: &mut [i32; 64],
    tier: CpuTier,
) -> usize {
    assert!(lkp == 8 || (lkp >= 16 && lkp.is_multiple_of(16) && lkp <= 64));
    let end = start
        .checked_add(cnt)
        .expect("kdop_filter_leaf_u8 start+cnt overflow");
    let need = end
        .checked_mul(2 * lkp)
        .expect("kdop_filter_leaf_u8 bounds overflow");
    assert!(
        cnt <= 64
            && end <= leaf_orig_reg.len()
            && leaf_bounds.len() >= need
            && plo.len() >= lkp
            && pinv.len() >= lkp
            && y64.len() >= lkp
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            kdop_filter_leaf_u8_avx2(
                leaf_bounds.as_ptr(),
                leaf_orig_reg.as_ptr(),
                plo.as_ptr(),
                pinv.as_ptr(),
                start,
                cnt,
                y64.as_ptr(),
                lkp,
                compute_pen,
                out_reg,
                out_li,
                out_pen,
            )
        };
    }
    let _ = tier;
    let mut uq = [0u8; 64];
    if !kdop_quantize_y64_u8_scalar(y64, plo, pinv, lkp, &mut uq[..lkp]) {
        return 0;
    }
    let mut npass = 0usize;
    for li in start..end {
        let b = &leaf_bounds[li * 2 * lkp..(li + 1) * 2 * lkp];
        if let Some(pen) = kdop_box_pass_u8_scalar(b, &uq[..lkp], lkp, compute_pen) {
            out_reg[npass] = leaf_orig_reg[li];
            out_li[npass] = li as u32;
            out_pen[npass] = pen;
            npass += 1;
        }
    }
    npass
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn kdop_filter_leaf_u8_avx2(
    b_ptr: *const u8,
    r_ptr: *const u32,
    plo_ptr: *const f32,
    pinv_ptr: *const f32,
    start: usize,
    cnt: usize,
    y64_ptr: *const f64,
    lkp: usize,
    compute_pen: bool,
    out_reg: &mut [u32; 64],
    out_li: &mut [u32; 64],
    out_pen: &mut [i32; 64],
) -> usize {
    let mut uq = [0u8; 64];
    if !kdop_quantize_y64_u8_avx2(y64_ptr, plo_ptr, pinv_ptr, lkp, uq.as_mut_ptr()) {
        return 0;
    }
    let mut npass = 0usize;
    if lkp == 8 {
        let uqv = _mm_loadl_epi64(uq.as_ptr() as *const __m128i);
        for li in start..(start + cnt) {
            let bp = b_ptr.add(li * 16);
            let qlo = _mm_loadl_epi64(bp as *const __m128i);
            let qhi = _mm_loadl_epi64(bp.add(8) as *const __m128i);
            let fail = _mm_or_si128(_mm_subs_epu8(qlo, uqv), _mm_subs_epu8(uqv, qhi));
            if (_mm_cvtsi128_si32(fail) | _mm_extract_epi32(fail, 1)) == 0 {
                *out_reg.get_unchecked_mut(npass) = *r_ptr.add(li);
                *out_li.get_unchecked_mut(npass) = li as u32;
                let pen = if compute_pen {
                    let mut dm = _mm_min_epu8(_mm_subs_epu8(uqv, qlo), _mm_subs_epu8(qhi, uqv));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 4));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 2));
                    dm = _mm_min_epu8(dm, _mm_srli_si128(dm, 1));
                    _mm_cvtsi128_si32(dm) & 0xFF
                } else {
                    0
                };
                *out_pen.get_unchecked_mut(npass) = pen;
                npass += 1;
            }
        }
        return npass;
    }
    let nch = lkp >> 4;
    let uq0 = _mm_loadu_si128(uq.as_ptr() as *const __m128i);
    for li in start..(start + cnt) {
        let base = b_ptr.add(li * 2 * lkp);
        let qlo0 = _mm_loadu_si128(base as *const __m128i);
        let qhi0 = _mm_loadu_si128(base.add(16) as *const __m128i);
        let fail0 = _mm_or_si128(_mm_subs_epu8(qlo0, uq0), _mm_subs_epu8(uq0, qhi0));
        if _mm_testz_si128(fail0, fail0) == 0 {
            continue;
        }
        let mut dm_all = if compute_pen {
            _mm_min_epu8(_mm_subs_epu8(uq0, qlo0), _mm_subs_epu8(qhi0, uq0))
        } else {
            _mm_setzero_si128()
        };
        let mut ok = true;
        for ch in 1..nch {
            let uqv = _mm_loadu_si128(uq.as_ptr().add(ch * 16) as *const __m128i);
            let bp = base.add(ch * 32);
            let qlo = _mm_loadu_si128(bp as *const __m128i);
            let qhi = _mm_loadu_si128(bp.add(16) as *const __m128i);
            let fail = _mm_or_si128(_mm_subs_epu8(qlo, uqv), _mm_subs_epu8(uqv, qhi));
            if _mm_testz_si128(fail, fail) == 0 {
                ok = false;
                break;
            }
            if compute_pen {
                let dm = _mm_min_epu8(_mm_subs_epu8(uqv, qlo), _mm_subs_epu8(qhi, uqv));
                dm_all = _mm_min_epu8(dm_all, dm);
            }
        }
        if ok {
            *out_reg.get_unchecked_mut(npass) = *r_ptr.add(li);
            *out_li.get_unchecked_mut(npass) = li as u32;
            let pen = if compute_pen {
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 8));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 4));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 2));
                dm_all = _mm_min_epu8(dm_all, _mm_srli_si128(dm_all, 1));
                _mm_cvtsi128_si32(dm_all) & 0xFF
            } else {
                0
            };
            *out_pen.get_unchecked_mut(npass) = pen;
            npass += 1;
        }
    }
    npass
}

// ---------------------------------------------------------------------------
// 3. Hot L3 f32, Warm-Hot i16+f32, and Cold i8+f16 8-Wide H-rep Screeners (NaN Fail-Closed)
// ---------------------------------------------------------------------------

/// Three-state sound 8-wide `f32` H-rep screener (`0 = outside/NaN`, `1 = strictly inside`, `2 = borderline`).
///
/// Layout per block: `(p + 1) * 8` floats `[neg_b[0..8], a_0[0..8], ..., a_{p-1}[0..8]]`.
#[inline]
pub(crate) fn hot_l3_screen_f32(
    hrep_blocks: &[f32],
    n_blk: usize,
    q_f32: &[f32],
    eps_accept: f32,
    eps_reject: f32,
    tier: CpuTier,
) -> u8 {
    let p = q_f32.len();
    let stride = p
        .checked_add(1)
        .and_then(|v| v.checked_mul(8))
        .expect("hot_l3_screen_f32 stride overflow");
    let need = n_blk
        .checked_mul(stride)
        .expect("hot_l3_screen_f32 length overflow");
    assert!(hrep_blocks.len() >= need, "L3 f32 H-rep slice too short");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            hot_l3_screen_f32_avx2(hrep_blocks.as_ptr(), n_blk, q_f32, eps_accept, eps_reject)
        };
    }
    let _ = tier;
    let mut strict = true;
    for b in 0..n_blk {
        let blk = &hrep_blocks[b * stride..(b + 1) * stride];
        let mut acc = [0.0f32; 8];
        acc.copy_from_slice(&blk[..8]);
        for (j, &qj) in q_f32.iter().enumerate() {
            let col = &blk[(1 + j) * 8..(2 + j) * 8];
            for l in 0..8 {
                acc[l] = fmadd_f32(col[l], qj, acc[l]);
            }
        }
        for &v in &acc {
            if !(v <= eps_reject) {
                return 0;
            }
            if !(v <= -eps_accept) {
                strict = false;
            }
        }
    }
    if strict {
        1
    } else {
        2
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hot_l3_screen_f32_avx2(
    ptr: *const f32,
    n_blk: usize,
    q_f32: &[f32],
    eps_accept: f32,
    eps_reject: f32,
) -> u8 {
    let p = q_f32.len();
    let stride = (p + 1) * 8;
    let v_neg_acc = _mm256_set1_ps(-eps_accept);
    let v_rej = _mm256_set1_ps(eps_reject);
    let mut strict = true;
    for b in 0..n_blk {
        let blk = ptr.add(b * stride);
        let mut acc = _mm256_loadu_ps(blk);
        for j in 0..p {
            let qv = _mm256_set1_ps(*q_f32.get_unchecked(j));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(blk.add((1 + j) * 8)), qv, acc);
        }
        // Single-threshold strict check on hit path; `_CMP_NLE_UQ` fails closed on `NaN`!
        if strict {
            if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_neg_acc, _CMP_NLE_UQ)) != 0 {
                if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_rej, _CMP_NLE_UQ)) != 0 {
                    return 0;
                }
                strict = false;
            }
        } else if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_rej, _CMP_NLE_UQ)) != 0 {
            return 0;
        }
    }
    if strict {
        1
    } else {
        2
    }
}

/// Three-state sound 8-wide center-shifted `i16 + f32` Warm-Hot H-rep screener (`0 = outside/NaN`,
/// `1 = strictly inside`, `2 = borderline`).
#[inline]
pub(crate) fn hot_warm_screen_i16_packed(
    warm_blocks: &[u8],
    n_blk: usize,
    dq_scaled: &[f32],
    eps_accept: f32,
    eps_reject: f32,
    tier: CpuTier,
) -> u8 {
    let p = dq_scaled.len();
    let blk_bytes = p
        .checked_mul(2)
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_mul(8))
        .expect("hot_warm_screen_i16_packed blk_bytes overflow");
    let need = n_blk
        .checked_mul(blk_bytes)
        .expect("hot_warm_screen_i16_packed len overflow");
    assert!(
        warm_blocks.len() >= need,
        "Warm-Hot packed i16 H-rep slice too short"
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            hot_warm_screen_i16_packed_avx2(
                warm_blocks.as_ptr(),
                n_blk,
                dq_scaled,
                eps_accept,
                eps_reject,
            )
        };
    }
    let _ = tier;
    let mut strict = true;
    for b in 0..n_blk {
        let blk = &warm_blocks[b * blk_bytes..(b + 1) * blk_bytes];
        let mut acc = [0.0f32; 8];
        for l in 0..8 {
            acc[l] =
                f32::from_le_bytes([blk[l * 4], blk[l * 4 + 1], blk[l * 4 + 2], blk[l * 4 + 3]]);
        }
        for (j, &dqj) in dq_scaled.iter().enumerate() {
            let a_off = 32 + j * 16;
            for l in 0..8 {
                let ai = i16::from_le_bytes([blk[a_off + l * 2], blk[a_off + l * 2 + 1]]) as f32;
                acc[l] = fmadd_f32(ai, dqj, acc[l]);
            }
        }
        for &v in &acc {
            if !(v <= eps_reject) {
                return 0;
            }
            if !(v <= -eps_accept) {
                strict = false;
            }
        }
    }
    if strict {
        1
    } else {
        2
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hot_warm_screen_i16_packed_avx2(
    base_ptr: *const u8,
    n_blk: usize,
    dq_scaled: &[f32],
    eps_accept: f32,
    eps_reject: f32,
) -> u8 {
    let p = dq_scaled.len();
    let blk_bytes = (4 + 2 * p) * 8;
    let v_neg_acc = _mm256_set1_ps(-eps_accept);
    let v_rej = _mm256_set1_ps(eps_reject);
    let mut strict = true;
    for b in 0..n_blk {
        let bp = base_ptr.add(b * blk_bytes);
        let mut acc = _mm256_loadu_ps(bp as *const f32);
        let a_ptr = bp.add(32);
        for j in 0..p {
            let dq = _mm256_set1_ps(*dq_scaled.get_unchecked(j));
            let a16 = _mm_loadu_si128(a_ptr.add(j * 16) as *const __m128i);
            let af = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(a16));
            acc = _mm256_fmadd_ps(af, dq, acc);
        }
        if strict {
            if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_neg_acc, _CMP_NLE_UQ)) != 0 {
                if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_rej, _CMP_NLE_UQ)) != 0 {
                    return 0;
                }
                strict = false;
            }
        } else if _mm256_movemask_ps(_mm256_cmp_ps(acc, v_rej, _CMP_NLE_UQ)) != 0 {
            return 0;
        }
    }
    if strict {
        1
    } else {
        2
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn cvt_f16x8_to_f32x8_avx2(h_ptr: *const u16) -> __m256 {
    let h16 = _mm_loadu_si128(h_ptr as *const __m128i);
    let h32 = _mm256_cvtepu16_epi32(h16);
    let sign = _mm256_slli_epi32(_mm256_and_si256(h32, _mm256_set1_epi32(0x8000)), 16);
    let em = _mm256_and_si256(h32, _mm256_set1_epi32(0x7FFF));
    let is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x0400), em);
    let norm = _mm256_add_epi32(_mm256_slli_epi32(em, 13), _mm256_set1_epi32(112 << 23));
    let sub_f = _mm256_sub_ps(
        _mm256_castsi256_ps(_mm256_or_si256(em, _mm256_set1_epi32(126 << 23))),
        _mm256_set1_ps(0.5f32),
    );
    let mag = _mm256_blendv_epi8(norm, _mm256_castps_si256(sub_f), is_sub);
    _mm256_castsi256_ps(_mm256_or_si256(mag, sign))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
#[inline]
pub(crate) unsafe fn cvt_f16x8_to_f32x8_f16c(h_ptr: *const u16) -> __m256 {
    let h16 = _mm_loadu_si128(h_ptr as *const __m128i);
    _mm256_cvtph_ps(h16)
}

/// Sound conservative 8-wide chunk-centered `i8 + f16` Cold H-rep margin screener:
/// returns `f32::INFINITY` if provably outside or `NaN`, else `max_facet (a_i8^T dq_scaled - b_rel)`.
#[inline]
pub(crate) fn cold_hrep_i8_margin_packed(
    packed_blocks: &[u8],
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
    tier: CpuTier,
) -> f32 {
    let p = dq_scaled.len();
    let blk_bytes = p
        .checked_add(2)
        .and_then(|v| v.checked_mul(8))
        .expect("cold_hrep_i8_margin_packed blk_bytes overflow");
    let need = n_blk
        .checked_mul(blk_bytes)
        .expect("cold_hrep_i8_margin_packed len overflow");
    assert!(
        packed_blocks.len() >= need,
        "Cold packed i8 H-rep slice too short"
    );
    if n_blk == 0 {
        return -1.0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        if has_f16c_runtime() {
            // SAFETY: `tier >= Avx2Fma`, `CpuTier::active() >= Avx2Fma`, and `f16c` verified; checked bounds asserted above.
            return unsafe {
                cold_hrep_i8_margin_packed_f16c(packed_blocks.as_ptr(), n_blk, dq_scaled, err_a)
            };
        }
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            cold_hrep_i8_margin_packed_avx2(packed_blocks.as_ptr(), n_blk, dq_scaled, err_a)
        };
    }
    let _ = tier;
    let mut max_v = f32::NEG_INFINITY;
    for b in 0..n_blk {
        let blk = &packed_blocks[b * blk_bytes..(b + 1) * blk_bytes];
        let mut neg_b = [0.0f32; 8];
        let mut acc = [0.0f32; 8];
        for l in 0..8 {
            let v = f16_to_f32(u16::from_le_bytes([blk[l * 2], blk[l * 2 + 1]]));
            neg_b[l] = v;
            acc[l] = v;
        }
        for (j, &dqj) in dq_scaled.iter().enumerate() {
            let a_off = 16 + j * 8;
            for l in 0..8 {
                let ai = (blk[a_off + l] as i8) as f32;
                acc[l] = fmadd_f32(ai, dqj, acc[l]);
            }
        }
        for l in 0..8 {
            let lim = fmadd_f32(neg_b[l].abs(), 6.5e-4f32, err_a);
            if !(acc[l] <= lim) {
                return f32::INFINITY;
            }
            if acc[l] > max_v {
                max_v = acc[l];
            }
        }
    }
    max_v
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cold_hrep_i8_margin_packed_avx2(
    base_ptr: *const u8,
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
) -> f32 {
    let p = dq_scaled.len();
    let blk_bytes = (2 + p) * 8;
    let v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let v_65e4 = _mm256_set1_ps(6.5e-4f32);
    let v_err_a = _mm256_set1_ps(err_a);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    for b in 0..n_blk {
        let bp = base_ptr.add(b * blk_bytes);
        let neg_b = cvt_f16x8_to_f32x8_avx2(bp as *const u16);
        let mut acc = neg_b;
        let a_ptr = bp.add(16);
        for j in 0..p {
            let dq = _mm256_set1_ps(*dq_scaled.get_unchecked(j));
            let a8 = _mm_loadl_epi64(a_ptr.add(j * 8) as *const __m128i);
            let af = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
            acc = _mm256_fmadd_ps(af, dq, acc);
        }
        let lim = _mm256_fmadd_ps(_mm256_and_ps(neg_b, v_abs), v_65e4, v_err_a);
        if _mm256_movemask_ps(_mm256_cmp_ps(acc, lim, _CMP_NLE_UQ)) != 0 {
            return f32::INFINITY;
        }
        vmax = _mm256_max_ps(vmax, acc);
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    _mm_cvtss_f32(m1)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn cold_hrep_i8_margin_packed_f16c(
    base_ptr: *const u8,
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
) -> f32 {
    let p = dq_scaled.len();
    let blk_bytes = (2 + p) * 8;
    let v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let v_65e4 = _mm256_set1_ps(6.5e-4f32);
    let v_err_a = _mm256_set1_ps(err_a);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    for b in 0..n_blk {
        let bp = base_ptr.add(b * blk_bytes);
        let neg_b = cvt_f16x8_to_f32x8_f16c(bp as *const u16);
        let mut acc = neg_b;
        let a_ptr = bp.add(16);
        for j in 0..p {
            let dq = _mm256_set1_ps(*dq_scaled.get_unchecked(j));
            let a8 = _mm_loadl_epi64(a_ptr.add(j * 8) as *const __m128i);
            let af = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
            acc = _mm256_fmadd_ps(af, dq, acc);
        }
        let lim = _mm256_fmadd_ps(_mm256_and_ps(neg_b, v_abs), v_65e4, v_err_a);
        if _mm256_movemask_ps(_mm256_cmp_ps(acc, lim, _CMP_NLE_UQ)) != 0 {
            return f32::INFINITY;
        }
        vmax = _mm256_max_ps(vmax, acc);
    }
    let hi = _mm256_extractf128_ps(vmax, 1);
    let lo = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    _mm_cvtss_f32(m1)
}

/// Sound conservative 8-wide chunk-centered `i8 + f16` Cold H-rep screener (`false` = outside or `NaN`).
/// Runtime-dispatches hardware F16C `_mm256_cvtph_ps` when supported, else portable AVX2 integer unpack.
#[inline]
pub(crate) fn cold_hrep_i8_pass_packed(
    packed_blocks: &[u8],
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
    tier: CpuTier,
) -> bool {
    let p = dq_scaled.len();
    let blk_bytes = p
        .checked_add(2)
        .and_then(|v| v.checked_mul(8))
        .expect("cold_hrep_i8_pass_packed blk_bytes overflow");
    let need = n_blk
        .checked_mul(blk_bytes)
        .expect("cold_hrep_i8_pass_packed len overflow");
    assert!(
        packed_blocks.len() >= need,
        "Cold packed i8 H-rep slice too short"
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        if has_f16c_runtime() {
            // SAFETY: `tier >= Avx2Fma`, `CpuTier::active() >= Avx2Fma`, and `f16c` verified at runtime; checked bounds asserted above.
            return unsafe {
                cold_hrep_i8_pass_packed_f16c(packed_blocks.as_ptr(), n_blk, dq_scaled, err_a)
            };
        }
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked bounds asserted above.
        return unsafe {
            cold_hrep_i8_pass_packed_avx2(packed_blocks.as_ptr(), n_blk, dq_scaled, err_a)
        };
    }
    let _ = tier;
    for b in 0..n_blk {
        let blk = &packed_blocks[b * blk_bytes..(b + 1) * blk_bytes];
        let mut neg_b = [0.0f32; 8];
        let mut acc = [0.0f32; 8];
        for l in 0..8 {
            let v = f16_to_f32(u16::from_le_bytes([blk[l * 2], blk[l * 2 + 1]]));
            neg_b[l] = v;
            acc[l] = v;
        }
        for (j, &dqj) in dq_scaled.iter().enumerate() {
            let a_off = 16 + j * 8;
            for l in 0..8 {
                let ai = (blk[a_off + l] as i8) as f32;
                acc[l] = fmadd_f32(ai, dqj, acc[l]);
            }
        }
        for l in 0..8 {
            let lim = fmadd_f32(neg_b[l].abs(), 6.5e-4f32, err_a);
            if !(acc[l] <= lim) {
                return false;
            }
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cold_hrep_i8_pass_packed_avx2(
    base_ptr: *const u8,
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
) -> bool {
    let p = dq_scaled.len();
    let blk_bytes = (2 + p) * 8;
    let v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let v_65e4 = _mm256_set1_ps(6.5e-4f32);
    let v_err_a = _mm256_set1_ps(err_a);
    for b in 0..n_blk {
        let bp = base_ptr.add(b * blk_bytes);
        let neg_b = cvt_f16x8_to_f32x8_avx2(bp as *const u16);
        let mut acc = neg_b;
        let a_ptr = bp.add(16);
        for j in 0..p {
            let dq = _mm256_set1_ps(*dq_scaled.get_unchecked(j));
            let a8 = _mm_loadl_epi64(a_ptr.add(j * 8) as *const __m128i);
            let af = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
            acc = _mm256_fmadd_ps(af, dq, acc);
        }
        let lim = _mm256_fmadd_ps(_mm256_and_ps(neg_b, v_abs), v_65e4, v_err_a);
        if _mm256_movemask_ps(_mm256_cmp_ps(acc, lim, _CMP_NLE_UQ)) != 0 {
            return false;
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn cold_hrep_i8_pass_packed_f16c(
    base_ptr: *const u8,
    n_blk: usize,
    dq_scaled: &[f32],
    err_a: f32,
) -> bool {
    let p = dq_scaled.len();
    let blk_bytes = (2 + p) * 8;
    let v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let v_65e4 = _mm256_set1_ps(6.5e-4f32);
    let v_err_a = _mm256_set1_ps(err_a);
    for b in 0..n_blk {
        let bp = base_ptr.add(b * blk_bytes);
        let neg_b = cvt_f16x8_to_f32x8_f16c(bp as *const u16);
        let mut acc = neg_b;
        let a_ptr = bp.add(16);
        for j in 0..p {
            let dq = _mm256_set1_ps(*dq_scaled.get_unchecked(j));
            let a8 = _mm_loadl_epi64(a_ptr.add(j * 8) as *const __m128i);
            let af = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a8));
            acc = _mm256_fmadd_ps(af, dq, acc);
        }
        let lim = _mm256_fmadd_ps(_mm256_and_ps(neg_b, v_abs), v_65e4, v_err_a);
        if _mm256_movemask_ps(_mm256_cmp_ps(acc, lim, _CMP_NLE_UQ)) != 0 {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 4. Transposed f64 Affine Law Evaluation, Rank-1 AXPY, & Schur Residual/Screen
// ---------------------------------------------------------------------------

/// Evaluate transposed `f64` law `out_z[i] = law[i] + sum_j law[(1 + j) * n_pad + i] * theta[j]`.
/// Enforces `n_pad >= n && n_pad % 4 == 0` with overflow-checked bounds.
#[inline]
pub(crate) fn eval_law_transposed_f64(
    law: &[f64],
    n: usize,
    n_pad: usize,
    theta: &[f64],
    out_z: &mut [f64],
    tier: CpuTier,
) {
    let p = theta.len();
    let need = p
        .checked_add(1)
        .and_then(|v| v.checked_mul(n_pad))
        .expect("eval_law_transposed_f64 length overflow");
    assert!(
        n_pad >= n && n_pad.is_multiple_of(4) && law.len() >= need && out_z.len() >= n,
        "transposed law slice mismatch (n={n}, n_pad={n_pad}, p={p}, law_len={})",
        law.len()
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; `n_pad % 4 == 0` and checked bounds asserted above.
        unsafe {
            eval_law_transposed_f64_avx2(law.as_ptr(), n, n_pad, theta, out_z.as_mut_ptr());
        }
        return;
    }
    let _ = tier;
    for i in 0..n {
        let mut acc = law[i];
        for (j, &tj) in theta.iter().enumerate() {
            acc = fmadd(law[(1 + j) * n_pad + i], tj, acc);
        }
        out_z[i] = acc;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_law_transposed_f64_avx2(
    l_ptr: *const f64,
    n: usize,
    n_pad: usize,
    theta: &[f64],
    o_ptr: *mut f64,
) {
    let p = theta.len();
    let mut i = 0usize;
    while i < n {
        let mut acc = _mm256_loadu_pd(l_ptr.add(i));
        for j in 0..p {
            let tv = _mm256_set1_pd(*theta.get_unchecked(j));
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(l_ptr.add((1 + j) * n_pad + i)), tv, acc);
        }
        if i + 4 <= n {
            _mm256_storeu_pd(o_ptr.add(i), acc);
        } else {
            let mut tmp = [0.0f64; 4];
            _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
            let rem = n - i;
            *o_ptr.add(i) = tmp[0];
            if rem >= 2 {
                *o_ptr.add(i + 1) = tmp[1];
                if rem >= 3 {
                    *o_ptr.add(i + 2) = tmp[2];
                }
            }
        }
        i += 4;
    }
}

/// Dense partial-pivoted `LU` factorization in-place (`d x d` row-major `f64`),
/// AVX2+FMA vectorized row elimination with zero per-row `vzeroupper` overhead.
#[inline]
pub(crate) fn pivoted_lu_factor_f64(
    lu: &mut [f64],
    piv: &mut [usize],
    d: usize,
    piv_tol: f64,
    tier: CpuTier,
) -> bool {
    let d2 = d
        .checked_mul(d)
        .expect("pivoted_lu_factor_f64 d*d overflow");
    assert!(
        lu.len() >= d2 && piv.len() >= d,
        "pivoted_lu_factor_f64 slice too short (d={d}, lu_len={}, piv_len={})",
        lu.len(),
        piv.len()
    );
    if d == 0 {
        return true;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `lu.len() >= d * d` and `piv.len() >= d` asserted above.
        return unsafe {
            pivoted_lu_factor_f64_avx2(lu.as_mut_ptr(), piv.as_mut_ptr(), d, piv_tol)
        };
    }
    let _ = tier;
    for c in 0..d {
        let mut best = c;
        let mut maxv = lu[c * d + c].abs();
        if !maxv.is_finite() {
            return false;
        }
        for i in (c + 1)..d {
            let v = lu[i * d + c].abs();
            if !v.is_finite() {
                return false;
            }
            if v > maxv {
                maxv = v;
                best = i;
            }
        }
        if !(maxv > 0.0 && maxv >= piv_tol && maxv.is_finite()) {
            return false;
        }
        if best != c {
            piv.swap(c, best);
            for j in 0..d {
                lu.swap(c * d + j, best * d + j);
            }
        }
        // Fail closed if any entry in the pivot row `U[c, c..d]` is NaN/Inf (even if `mult == 0`).
        for j in (c + 1)..d {
            if !lu[c * d + j].is_finite() {
                return false;
            }
        }
        let inv = 1.0 / lu[c * d + c];
        if !inv.is_finite() {
            return false;
        }
        for i in (c + 1)..d {
            let mult = lu[i * d + c] * inv;
            lu[i * d + c] = mult;
            if mult == 0.0 {
                continue;
            }
            for j in (c + 1)..d {
                lu[i * d + j] = fmadd(-mult, lu[c * d + j], lu[i * d + j]);
            }
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn pivoted_lu_factor_f64_avx2(
    lu: *mut f64,
    piv: *mut usize,
    d: usize,
    piv_tol: f64,
) -> bool {
    for c in 0..d {
        let mut best = c;
        let mut maxv = (*lu.add(c * d + c)).abs();
        if !maxv.is_finite() {
            return false;
        }
        for i in (c + 1)..d {
            let v = (*lu.add(i * d + c)).abs();
            if !v.is_finite() {
                return false;
            }
            if v > maxv {
                maxv = v;
                best = i;
            }
        }
        if !(maxv > 0.0 && maxv >= piv_tol && maxv.is_finite()) {
            return false;
        }
        if best != c {
            let pt = *piv.add(c);
            *piv.add(c) = *piv.add(best);
            *piv.add(best) = pt;
            let rc = lu.add(c * d);
            let rb = lu.add(best * d);
            let mut j = 0usize;
            while j + 4 <= d {
                let vc = _mm256_loadu_pd(rc.add(j));
                let vb = _mm256_loadu_pd(rb.add(j));
                _mm256_storeu_pd(rc.add(j), vb);
                _mm256_storeu_pd(rb.add(j), vc);
                j += 4;
            }
            while j < d {
                let tmp = *rc.add(j);
                *rc.add(j) = *rb.add(j);
                *rb.add(j) = tmp;
                j += 1;
            }
        }
        let inv = 1.0 / *lu.add(c * d + c);
        if !inv.is_finite() {
            return false;
        }
        let rc = lu.add(c * d);
        // Fail closed if any entry in the pivot row `U[c, c+1..d]` is NaN/Inf (even if `mult == 0`).
        {
            let v_abs_mask =
                _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFu64 as i64));
            let v_inf = _mm256_set1_pd(f64::INFINITY);
            let mut jf = c + 1;
            while jf + 4 <= d {
                let vc = _mm256_loadu_pd(rc.add(jf));
                let bad = _mm256_cmp_pd(_mm256_and_pd(vc, v_abs_mask), v_inf, _CMP_NLT_UQ);
                if _mm256_movemask_pd(bad) != 0 {
                    return false;
                }
                jf += 4;
            }
            while jf < d {
                if !(*rc.add(jf)).is_finite() {
                    return false;
                }
                jf += 1;
            }
        }
        for i in (c + 1)..d {
            let ri = lu.add(i * d);
            let mult = *ri.add(c) * inv;
            *ri.add(c) = mult;
            if mult == 0.0 {
                continue;
            }
            let vm = _mm256_set1_pd(-mult);
            let mut j = c + 1;
            while j + 4 <= d {
                let vr = _mm256_loadu_pd(ri.add(j));
                let vc = _mm256_loadu_pd(rc.add(j));
                _mm256_storeu_pd(ri.add(j), _mm256_fmadd_pd(vm, vc, vr));
                j += 4;
            }
            while j < d {
                let a = _mm_set_sd(-mult);
                let b = _mm_set_sd(*rc.add(j));
                let cur = _mm_set_sd(*ri.add(j));
                *ri.add(j) = _mm_cvtsd_f64(_mm_fmadd_sd(a, b, cur));
                j += 1;
            }
        }
    }
    true
}

/// Fused 106-bit EFT matrix-vector residual `res[i] = rhs[i] - dot(kmat[i], x)` for `d x d` saddle IR.
/// Executes all `d` rows inside a single AVX2+FMA entry (zero per-row `vzeroupper`, zero `.mul_add`).
#[inline]
pub(crate) fn eft_matvec_res(
    d: usize,
    rhs: &[f64],
    kmat: &[f64],
    x: &[f64],
    res: &mut [f64],
    tier: CpuTier,
) -> f64 {
    let d2 = d.checked_mul(d).expect("eft_matvec_res d*d overflow");
    assert!(
        rhs.len() >= d && kmat.len() >= d2 && x.len() >= d && res.len() >= d,
        "eft_matvec_res slice too short (d={d})"
    );
    if d == 0 {
        return 0.0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `rhs, x, res` have len >= d and `kmat` has len >= d * d asserted above.
        return unsafe {
            eft_matvec_res_avx2(d, rhs.as_ptr(), kmat.as_ptr(), x.as_ptr(), res.as_mut_ptr())
        };
    }
    let _ = tier;
    let mut max_r = 0.0f64;
    for i in 0..d {
        let r = empqp_core::eft::eft_affine_sub(rhs[i], &kmat[i * d..(i + 1) * d], &x[..d]);
        res[i] = r;
        if !r.is_finite() {
            max_r = f64::INFINITY;
        } else {
            let ar = r.abs();
            if ar > max_r {
                max_r = ar;
            }
        }
    }
    max_r
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eft_matvec_res_avx2(
    d: usize,
    rhs: *const f64,
    kmat: *const f64,
    x: *const f64,
    res: *mut f64,
) -> f64 {
    let mut max_r = 0.0f64;
    let mut h_buf = [0.0f64; 4];
    let mut r_buf = [0.0f64; 4];
    for i in 0..d {
        let row = kmat.add(i * d);
        let mut p = *rhs.add(i);
        let mut s = 0.0f64;
        let mut j = 0usize;
        while j + 4 <= d {
            let va = _mm256_loadu_pd(row.add(j));
            let vx = _mm256_loadu_pd(x.add(j));
            let vh = _mm256_mul_pd(va, vx);
            let vr = _mm256_fmsub_pd(va, vx, vh);
            _mm256_storeu_pd(h_buf.as_mut_ptr(), vh);
            _mm256_storeu_pd(r_buf.as_mut_ptr(), vr);
            for l in 0..4 {
                let hl = h_buf[l];
                let rl = if hl.is_finite() { r_buf[l] } else { 0.0 };
                let nh = -hl;
                let sum = p + nh;
                let bb = sum - p;
                let err = (p - (sum - bb)) + (nh - bb);
                p = sum;
                s += err - rl;
            }
            j += 4;
        }
        while j < d {
            let a = *row.add(j);
            let xv = *x.add(j);
            let h = a * xv;
            let r = if h.is_finite() {
                _mm_cvtsd_f64(_mm_fmsub_sd(_mm_set_sd(a), _mm_set_sd(xv), _mm_set_sd(h)))
            } else {
                0.0
            };
            let nh = -h;
            let sum = p + nh;
            let bb = sum - p;
            let err = (p - (sum - bb)) + (nh - bb);
            p = sum;
            s += err - r;
            j += 1;
        }
        let rv = p + s;
        *res.add(i) = rv;
        if !rv.is_finite() {
            max_r = f64::INFINITY;
        } else {
            let ar = rv.abs();
            if ar > max_r {
                max_r = ar;
            }
        }
    }
    max_r
}

/// Vectorized `dst[i] += alpha * u[i]` for Rank-1 law forest updates.
#[inline]
pub(crate) fn axpy_f64(dst: &mut [f64], u: &[f64], alpha: f64, tier: CpuTier) {
    let n = dst.len();
    assert!(u.len() >= n, "axpy u slice too short");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; `u.len() >= n` checked above.
        unsafe {
            axpy_f64_avx2(dst.as_mut_ptr(), u.as_ptr(), n, alpha);
        }
        return;
    }
    let _ = tier;
    for i in 0..n {
        dst[i] = fmadd(u[i], alpha, dst[i]);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_f64_avx2(d_ptr: *mut f64, u_ptr: *const f64, n: usize, alpha: f64) {
    let va = _mm256_set1_pd(alpha);
    let mut i = 0usize;
    while i + 4 <= n {
        let cur = _mm256_loadu_pd(d_ptr.add(i));
        let uv = _mm256_loadu_pd(u_ptr.add(i));
        _mm256_storeu_pd(d_ptr.add(i), _mm256_fmadd_pd(uv, va, cur));
        i += 4;
    }
    while i < n {
        let cur = _mm_set_sd(*d_ptr.add(i));
        let uv = _mm_set_sd(*u_ptr.add(i));
        let av = _mm_set_sd(alpha);
        *d_ptr.add(i) = _mm_cvtsd_f64(_mm_fmadd_sd(uv, av, cur));
        i += 1;
    }
}

/// Compute unconstrained Schur slack `ru = ru0 + Ru_T^T * theta` (and optional `f32` copy + 1-cycle
/// violation bitmasks for `m <= 128`, fail-closed on `NaN`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn compute_ru_and_viol_mask(
    ru0: &[f64],
    ru_t: &[f64],
    is_eq: &[bool],
    th: &[f64],
    m: usize,
    m_pad: usize,
    m_pad8: usize,
    ru_out: &mut [f64],
    mut ru_f_out: Option<&mut [f32]>,
    viol_loose: &mut [u64; 2],
    viol_strict: &mut [u64; 2],
    tier: CpuTier,
) {
    let p = th.len();
    let need_ru_t = p
        .checked_mul(m_pad)
        .expect("compute_ru_and_viol_mask ru_t overflow");
    assert!(
        m_pad >= m
            && m_pad.is_multiple_of(4)
            && ru0.len() >= m_pad
            && ru_t.len() >= need_ru_t
            && ru_out.len() >= m_pad
            && is_eq.len() >= m
    );
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; checked lengths asserted above.
        unsafe {
            compute_ru_avx2(ru0, ru_t, th, m_pad, ru_out);
        }
    } else {
        compute_ru_scalar(ru0, ru_t, th, m_pad, ru_out);
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = tier;
        compute_ru_scalar(ru0, ru_t, th, m_pad, ru_out);
    }

    if let Some(ref mut rf) = ru_f_out {
        assert!(rf.len() >= m_pad8);
        for i in 0..m {
            rf[i] = ru_out[i] as f32;
        }
        for slot in rf.iter_mut().take(m_pad8).skip(m) {
            *slot = 1.0f32;
        }
    }

    if m <= 128 {
        let mut vl0 = 0u64;
        let mut vl1 = 0u64;
        let mut vs0 = 0u64;
        let mut vs1 = 0u64;
        let lim0 = m.min(64);
        for i in 0..lim0 {
            if is_eq[i] {
                continue;
            }
            let r = ru_out[i];
            if r.is_nan() {
                vl0 |= 1u64 << i;
                vs0 |= 1u64 << i;
                continue;
            }
            let tol = 1e-5 * (1.0 + r.abs());
            if r <= tol {
                vl0 |= 1u64 << i;
            }
            if r < -tol {
                vs0 |= 1u64 << i;
            }
        }
        for i in 64..m {
            if is_eq[i] {
                continue;
            }
            let r = ru_out[i];
            if r.is_nan() {
                vl1 |= 1u64 << (i - 64);
                vs1 |= 1u64 << (i - 64);
                continue;
            }
            let tol = 1e-5 * (1.0 + r.abs());
            if r <= tol {
                vl1 |= 1u64 << (i - 64);
            }
            if r < -tol {
                vs1 |= 1u64 << (i - 64);
            }
        }
        *viol_loose = [vl0, vl1];
        *viol_strict = [vs0, vs1];
    } else {
        *viol_loose = [!0u64, !0u64];
        *viol_strict = [0u64, 0u64];
    }
}

#[inline]
fn compute_ru_scalar(ru0: &[f64], ru_t: &[f64], th: &[f64], m_pad: usize, ru_out: &mut [f64]) {
    ru_out[..m_pad].copy_from_slice(&ru0[..m_pad]);
    for (d, &td) in th.iter().enumerate() {
        let row = &ru_t[d * m_pad..(d + 1) * m_pad];
        for j in 0..m_pad {
            ru_out[j] = fmadd(row[j], td, ru_out[j]);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_ru_avx2(ru0: &[f64], ru_t: &[f64], th: &[f64], m_pad: usize, ru_out: &mut [f64]) {
    let p = th.len();
    let r0_ptr = ru0.as_ptr();
    let rt_ptr = ru_t.as_ptr();
    let out_ptr = ru_out.as_mut_ptr();
    let mut j = 0usize;
    while j < m_pad {
        let mut v = _mm256_loadu_pd(r0_ptr.add(j));
        for d in 0..p {
            let td = _mm256_set1_pd(*th.get_unchecked(d));
            v = _mm256_fmadd_pd(_mm256_loadu_pd(rt_ptr.add(d * m_pad + j)), td, v);
        }
        _mm256_storeu_pd(out_ptr.add(j), v);
        j += 4;
    }
}

/// Compute unconstrained Schur slack `ru[j] = ru0[j] + sum_{d=0}^{p-1} ru_t[d * m_pad + j] * theta[d]`
/// for `j < m` with fused `ru_inf = max_{j < m} |ru[j]|` and finiteness check (no violation masks).
///
/// Returns `Some(ru_inf)` iff every live entry `ru_out[0..m]` is finite; returns `None` on any
/// `NaN` or `±Inf` in `0..m` (ignoring padding lanes `m..m_pad`).
#[inline]
pub(crate) fn compute_ru_only_f64(
    ru0: &[f64],
    ru_t: &[f64],
    m: usize,
    m_pad: usize,
    theta: &[f64],
    ru_out: &mut [f64],
    tier: CpuTier,
) -> Option<f64> {
    let p = theta.len();
    let need_ru_t = p
        .checked_mul(m_pad)
        .expect("compute_ru_only_f64 ru_t overflow");
    assert!(
        m_pad >= m
            && m_pad.is_multiple_of(4)
            && ru0.len() >= m_pad
            && ru_t.len() >= need_ru_t
            && ru_out.len() >= m_pad
    );
    if m == 0 {
        for slot in &mut ru_out[..m_pad] {
            *slot = 0.0;
        }
        return Some(0.0);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `m_pad >= m`, `m_pad % 4 == 0`, and all slice lengths verified above.
        return unsafe { compute_ru_only_f64_avx2(ru0, ru_t, m, m_pad, theta, ru_out) };
    }
    let _ = tier;
    compute_ru_only_f64_scalar(ru0, ru_t, m, m_pad, theta, ru_out)
}

#[inline]
fn compute_ru_only_f64_scalar(
    ru0: &[f64],
    ru_t: &[f64],
    m: usize,
    m_pad: usize,
    theta: &[f64],
    ru_out: &mut [f64],
) -> Option<f64> {
    let mut ru_inf = 0.0f64;
    let mut all_finite = true;
    for j in 0..m {
        let mut v = ru0[j];
        for (d, &td) in theta.iter().enumerate() {
            v = fmadd(ru_t[d * m_pad + j], td, v);
        }
        ru_out[j] = v;
        if !v.is_finite() {
            all_finite = false;
        } else {
            let av = v.abs();
            if av > ru_inf {
                ru_inf = av;
            }
        }
    }
    for slot in &mut ru_out[m..m_pad] {
        *slot = 0.0;
    }
    all_finite.then_some(ru_inf)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_ru_only_f64_avx2(
    ru0: &[f64],
    ru_t: &[f64],
    m: usize,
    m_pad: usize,
    theta: &[f64],
    ru_out: &mut [f64],
) -> Option<f64> {
    let p = theta.len();
    let r0_ptr = ru0.as_ptr();
    let rt_ptr = ru_t.as_ptr();
    let out_ptr = ru_out.as_mut_ptr();
    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFi64));
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let mut vmax = _mm256_setzero_pd();
    // Track any NaN or ±Inf monotonically (`_mm256_max_pd` can drop an earlier NaN on x86).
    let mut nonfinite = _mm256_setzero_pd();

    let m_vec = m & !3;
    let mut j = 0usize;
    while j + 8 <= m_vec {
        let mut v0 = _mm256_loadu_pd(r0_ptr.add(j));
        let mut v1 = _mm256_loadu_pd(r0_ptr.add(j + 4));
        for d in 0..p {
            let td = _mm256_set1_pd(*theta.get_unchecked(d));
            let rrow = rt_ptr.add(d * m_pad + j);
            v0 = _mm256_fmadd_pd(_mm256_loadu_pd(rrow), td, v0);
            v1 = _mm256_fmadd_pd(_mm256_loadu_pd(rrow.add(4)), td, v1);
        }
        _mm256_storeu_pd(out_ptr.add(j), v0);
        _mm256_storeu_pd(out_ptr.add(j + 4), v1);
        let av0 = _mm256_and_pd(v0, abs_mask);
        let av1 = _mm256_and_pd(v1, abs_mask);
        nonfinite = _mm256_or_pd(nonfinite, _mm256_cmp_pd(av0, pos_inf, _CMP_NLT_UQ));
        nonfinite = _mm256_or_pd(nonfinite, _mm256_cmp_pd(av1, pos_inf, _CMP_NLT_UQ));
        vmax = _mm256_max_pd(vmax, av0);
        vmax = _mm256_max_pd(vmax, av1);
        j += 8;
    }
    while j < m_vec {
        let mut v = _mm256_loadu_pd(r0_ptr.add(j));
        for d in 0..p {
            let td = _mm256_set1_pd(*theta.get_unchecked(d));
            v = _mm256_fmadd_pd(_mm256_loadu_pd(rt_ptr.add(d * m_pad + j)), td, v);
        }
        _mm256_storeu_pd(out_ptr.add(j), v);
        let av = _mm256_and_pd(v, abs_mask);
        nonfinite = _mm256_or_pd(nonfinite, _mm256_cmp_pd(av, pos_inf, _CMP_NLT_UQ));
        vmax = _mm256_max_pd(vmax, av);
        j += 4;
    }

    let mut tail_ok = true;
    let mut tail_max = 0.0f64;
    if m_vec < m {
        let mut v = _mm256_loadu_pd(r0_ptr.add(m_vec));
        for d in 0..p {
            let td = _mm256_set1_pd(*theta.get_unchecked(d));
            v = _mm256_fmadd_pd(_mm256_loadu_pd(rt_ptr.add(d * m_pad + m_vec)), td, v);
        }
        _mm256_storeu_pd(out_ptr.add(m_vec), v);
        for idx in m_vec..m {
            let val = *out_ptr.add(idx);
            if !val.is_finite() {
                tail_ok = false;
            } else {
                let av = val.abs();
                if av > tail_max {
                    tail_max = av;
                }
            }
        }
    }
    for idx in m..m_pad {
        *out_ptr.add(idx) = 0.0;
    }

    if !tail_ok || _mm256_movemask_pd(nonfinite) != 0 {
        return None;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), vmax);
    let mut ru_inf = tail_max;
    for &lane in &tmp {
        if lane > ru_inf {
            ru_inf = lane;
        }
    }
    Some(ru_inf)
}

/// Vectorized Schur slack evaluation:
/// `slacks_out[j] = ru[j] + sum_{r=0}^{k-1} m_mat[act[r] * m_pad + j] * lam[r]` for `j < m`.
///
/// Uses full 4-wide/8-wide AVX2 FMA across padded `0..((m + 3) & !3)` when `ru.len() >= m_pad`
/// and `slacks_out.len() >= m_pad`, and safely handles unpadded `len >= m` slices via FMA tail.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn schur_slacks_f64(
    ru: &[f64],
    m_mat: &[f64],
    m: usize,
    m_pad: usize,
    act: &[u16],
    lam: &[f64],
    slacks_out: &mut [f64],
    tier: CpuTier,
) {
    let k = act.len();
    assert!(
        m_pad >= m
            && m_pad.is_multiple_of(4)
            && ru.len() >= m
            && slacks_out.len() >= m
            && lam.len() >= k
    );
    if m == 0 {
        return;
    }
    for &a in act {
        let need = (a as usize)
            .checked_add(1)
            .and_then(|v| v.checked_mul(m_pad))
            .expect("schur_slacks_f64 index overflow");
        assert!(need <= m_mat.len());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `m_pad >= m`, `m_pad % 4 == 0`, `ru`/`slacks_out`/`lam` lengths, and every
        // `act[r]` row bound in `m_mat` verified above.
        unsafe {
            schur_slacks_f64_avx2(ru, m_mat, m, m_pad, act, lam, slacks_out);
        }
        return;
    }
    let _ = tier;
    schur_slacks_f64_scalar(ru, m_mat, m, m_pad, act, lam, slacks_out);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn schur_slacks_f64_scalar(
    ru: &[f64],
    m_mat: &[f64],
    m: usize,
    m_pad: usize,
    act: &[u16],
    lam: &[f64],
    slacks_out: &mut [f64],
) {
    let k = act.len();
    if k == 0 {
        slacks_out[..m].copy_from_slice(&ru[..m]);
        return;
    }
    for j in 0..m {
        let mut s = ru[j];
        for r in 0..k {
            s = fmadd(m_mat[(act[r] as usize) * m_pad + j], lam[r], s);
        }
        slacks_out[j] = s;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn schur_slacks_f64_avx2(
    ru: &[f64],
    m_mat: &[f64],
    m: usize,
    m_pad: usize,
    act: &[u16],
    lam: &[f64],
    slacks_out: &mut [f64],
) {
    let k = act.len();
    if k == 0 {
        slacks_out[..m].copy_from_slice(&ru[..m]);
        return;
    }
    let ru_ptr = ru.as_ptr();
    let m_ptr = m_mat.as_ptr();
    let out_ptr = slacks_out.as_mut_ptr();
    let padded_io = ru.len() >= m_pad && slacks_out.len() >= m_pad;
    let vec_lim = if padded_io { (m + 3) & !3 } else { m & !3 };

    let mut j = 0usize;
    while j + 8 <= vec_lim {
        let mut s0 = _mm256_loadu_pd(ru_ptr.add(j));
        let mut s1 = _mm256_loadu_pd(ru_ptr.add(j + 4));
        for r in 0..k {
            let row = m_ptr.add((*act.get_unchecked(r) as usize) * m_pad + j);
            let lv = _mm256_set1_pd(*lam.get_unchecked(r));
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(row), lv, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(row.add(4)), lv, s1);
        }
        _mm256_storeu_pd(out_ptr.add(j), s0);
        _mm256_storeu_pd(out_ptr.add(j + 4), s1);
        j += 8;
    }
    while j < vec_lim {
        let mut s = _mm256_loadu_pd(ru_ptr.add(j));
        for r in 0..k {
            let row = m_ptr.add((*act.get_unchecked(r) as usize) * m_pad + j);
            let lv = _mm256_set1_pd(*lam.get_unchecked(r));
            s = _mm256_fmadd_pd(_mm256_loadu_pd(row), lv, s);
        }
        _mm256_storeu_pd(out_ptr.add(j), s);
        j += 4;
    }
    while j < m {
        let mut s = _mm_set_sd(*ru_ptr.add(j));
        for r in 0..k {
            let mv = _mm_set_sd(*m_ptr.add((*act.get_unchecked(r) as usize) * m_pad + j));
            let lv = _mm_set_sd(*lam.get_unchecked(r));
            s = _mm_fmadd_sd(mv, lv, s);
        }
        *out_ptr.add(j) = _mm_cvtsd_f64(s);
        j += 1;
    }
}

/// Vectorized `f64` Schur primal check `s = ru + sum_i M[act[i], :] * lam[i] >= 0`.
/// Returns `0 = provably violated`, `1 = strictly feasible (>= -1e-11)`, `2 = borderline/non-finite`
/// (deferring to exact KKT verification rather than rejecting on cancellation, multiplier error
/// amplification, Schur matrix formation error, or overflow).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn schur_primal_screen_f64(
    ru: &[f64],
    m_mat: &[f64],
    m_pad: usize,
    act: &[u32],
    lam: &[f64],
    lam_err_ub: f64,
    m_form_err_scale: f64,
    a_row_l1: &[f64],
    tier: CpuTier,
) -> u8 {
    let k = act.len();
    assert!(
        m_pad.is_multiple_of(4) && ru.len() >= m_pad && a_row_l1.len() >= m_pad && lam.len() >= k
    );
    for &a in act {
        let need = (a as usize)
            .checked_add(1)
            .and_then(|v| v.checked_mul(m_pad))
            .expect("schur_primal_screen_f64 index overflow");
        assert!(need <= m_mat.len());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; every `act[i]` and `a_row_l1` checked above.
        return unsafe {
            schur_primal_screen_f64_avx2(
                ru,
                m_mat,
                m_pad,
                act,
                lam,
                lam_err_ub,
                m_form_err_scale,
                a_row_l1,
            )
        };
    }
    let _ = tier;
    let mut strict = true;
    for j in 0..m_pad {
        let r = ru[j];
        let mut s = r;
        for i in 0..k {
            s = fmadd(m_mat[(act[i] as usize) * m_pad + j], lam[i], s);
        }
        if !(s >= -1e-11 && s.is_finite()) {
            if !(s >= -1e-5 * (1.0 + r.abs())) {
                let mut abs_sum = r.abs();
                let mut m_col_l1 = 0.0f64;
                for i in 0..k {
                    let mv = m_mat[(act[i] as usize) * m_pad + j];
                    abs_sum += (mv * lam[i]).abs();
                    m_col_l1 += mv.abs();
                }
                let a_l1 = a_row_l1[j];
                if s.is_finite()
                    && abs_sum.is_finite()
                    && m_col_l1.is_finite()
                    && lam_err_ub.is_finite()
                    && lam_err_ub >= 0.0
                    && m_form_err_scale.is_finite()
                    && m_form_err_scale >= 0.0
                    && a_l1.is_finite()
                    && a_l1 >= 0.0
                {
                    let tol_abs = -1e-5 * (1.0 + r.abs())
                        - 1e-11 * abs_sum
                        - lam_err_ub * m_col_l1
                        - m_form_err_scale * a_l1;
                    if tol_abs.is_finite() && !(s >= tol_abs) {
                        return 0;
                    }
                }
            }
            strict = false;
        }
    }
    if strict {
        1
    } else {
        2
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn schur_primal_screen_f64_avx2(
    ru: &[f64],
    m_mat: &[f64],
    m_pad: usize,
    act: &[u32],
    lam: &[f64],
    lam_err_ub: f64,
    m_form_err_scale: f64,
    a_row_l1: &[f64],
) -> u8 {
    let k = act.len();
    let ru_ptr = ru.as_ptr();
    let m_ptr = m_mat.as_ptr();
    let a_l1_ptr = a_row_l1.as_ptr();
    let abs_m = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFi64));
    let ones = _mm256_set1_pd(1.0);
    let loose_eps = _mm256_set1_pd(-1e-5);
    let strict_eps = _mm256_set1_pd(-1e-11);
    let pos_inf = _mm256_set1_pd(f64::INFINITY);
    let mut strict = true;
    let mut j = 0usize;
    while j < m_pad {
        let r = _mm256_loadu_pd(ru_ptr.add(j));
        let mut s = r;
        for i in 0..k {
            let row = m_ptr.add((*act.get_unchecked(i) as usize) * m_pad + j);
            let lv = _mm256_set1_pd(*lam.get_unchecked(i));
            s = _mm256_fmadd_pd(_mm256_loadu_pd(row), lv, s);
        }
        // Trigger slow path on `s < strict_eps`, `NaN`, or `+Inf` (IEEE-754 FMA can turn
        // `fma(-1e200, 1e200, +Inf)` into `+Inf` rather than `NaN`; never return `1` on `+Inf`).
        let non_strict = _mm256_or_pd(
            _mm256_cmp_pd(s, strict_eps, _CMP_NGE_UQ),
            _mm256_cmp_pd(s, pos_inf, _CMP_EQ_OQ),
        );
        if _mm256_movemask_pd(non_strict) != 0 {
            let ltol = _mm256_mul_pd(loose_eps, _mm256_add_pd(ones, _mm256_and_pd(r, abs_m)));
            let lmask = _mm256_movemask_pd(_mm256_cmp_pd(s, ltol, _CMP_NGE_UQ));
            if lmask != 0 {
                let mut s_arr = [0.0f64; 4];
                let mut r_arr = [0.0f64; 4];
                _mm256_storeu_pd(s_arr.as_mut_ptr(), s);
                _mm256_storeu_pd(r_arr.as_mut_ptr(), r);
                for lane in 0..4 {
                    if (lmask & (1 << lane)) != 0 {
                        let col = j + lane;
                        let sl = s_arr[lane];
                        let rl = r_arr[lane];
                        let mut abs_sum = rl.abs();
                        let mut m_col_l1 = 0.0f64;
                        for i in 0..k {
                            let mv = *m_ptr.add((*act.get_unchecked(i) as usize) * m_pad + col);
                            let lv = *lam.get_unchecked(i);
                            abs_sum += (mv * lv).abs();
                            m_col_l1 += mv.abs();
                        }
                        let a_l1 = *a_l1_ptr.add(col);
                        if sl.is_finite()
                            && abs_sum.is_finite()
                            && m_col_l1.is_finite()
                            && lam_err_ub.is_finite()
                            && lam_err_ub >= 0.0
                            && m_form_err_scale.is_finite()
                            && m_form_err_scale >= 0.0
                            && a_l1.is_finite()
                            && a_l1 >= 0.0
                        {
                            let tol_abs = -1e-5 * (1.0 + rl.abs())
                                - 1e-11 * abs_sum
                                - lam_err_ub * m_col_l1
                                - m_form_err_scale * a_l1;
                            if tol_abs.is_finite() && !(sl >= tol_abs) {
                                return 0;
                            }
                        }
                    }
                }
            }
            strict = false;
        }
        j += 4;
    }
    if strict {
        1
    } else {
        2
    }
}

/// Fast `f32` Schur primal prefilter (`false` = provably violated with bounded rounding,
/// multiplier error, and Schur matrix formation error; returns `true` to defer to exact `f64`
/// verification on cancellation, error amplification, or non-finite values).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn schur_primal_screen_f32(
    ru_f: &[f32],
    m_f32: &[f32],
    m_pad8: usize,
    act: &[u32],
    lam: &[f32],
    lam_err_ub: f32,
    m_form_err_scale: f32,
    a_row_l1_f32: &[f32],
    tier: CpuTier,
) -> bool {
    let k = act.len();
    assert!(
        m_pad8.is_multiple_of(8)
            && ru_f.len() >= m_pad8
            && a_row_l1_f32.len() >= m_pad8
            && lam.len() >= k
    );
    for &a in act {
        let need = (a as usize)
            .checked_add(1)
            .and_then(|v| v.checked_mul(m_pad8))
            .expect("schur_primal_screen_f32 index overflow");
        assert!(need <= m_f32.len());
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified; every `act[i]` and `a_row_l1_f32` checked above.
        return unsafe {
            schur_primal_screen_f32_avx2(
                ru_f,
                m_f32,
                m_pad8,
                act,
                lam,
                lam_err_ub,
                m_form_err_scale,
                a_row_l1_f32,
            )
        };
    }
    let _ = tier;
    for j in 0..m_pad8 {
        let r = ru_f[j];
        let mut s = r;
        for i in 0..k {
            s = fmadd_f32(m_f32[(act[i] as usize) * m_pad8 + j], lam[i], s);
        }
        if !(s >= -2e-2f32 * (1.0f32 + r.abs())) {
            let mut abs_sum = r.abs();
            let mut m_col_l1 = 0.0f32;
            for i in 0..k {
                let mv = m_f32[(act[i] as usize) * m_pad8 + j];
                abs_sum += (mv * lam[i]).abs();
                m_col_l1 += mv.abs();
            }
            let a_l1 = a_row_l1_f32[j];
            if !s.is_finite()
                || !abs_sum.is_finite()
                || !m_col_l1.is_finite()
                || !lam_err_ub.is_finite()
                || lam_err_ub < 0.0
                || !m_form_err_scale.is_finite()
                || m_form_err_scale < 0.0
                || !a_l1.is_finite()
                || a_l1 < 0.0
            {
                return true;
            }
            let tol_abs = -2e-2f32 * (1.0f32 + r.abs())
                - 1e-4f32 * abs_sum
                - lam_err_ub * m_col_l1
                - m_form_err_scale * a_l1;
            if !tol_abs.is_finite() {
                return true;
            }
            if !(s >= tol_abs) {
                return false;
            }
        }
    }
    true
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn schur_primal_screen_f32_avx2(
    ru_f: &[f32],
    m_f32: &[f32],
    m_pad8: usize,
    act: &[u32],
    lam: &[f32],
    lam_err_ub: f32,
    m_form_err_scale: f32,
    a_row_l1_f32: &[f32],
) -> bool {
    let k = act.len();
    let ru_ptr = ru_f.as_ptr();
    let m_ptr = m_f32.as_ptr();
    let a_l1_ptr = a_row_l1_f32.as_ptr();
    let abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let ones = _mm256_set1_ps(1.0f32);
    let nege = _mm256_set1_ps(-2e-2f32);
    let mut j = 0usize;
    while j < m_pad8 {
        let r = _mm256_loadu_ps(ru_ptr.add(j));
        let mut s = r;
        for i in 0..k {
            let row = m_ptr.add((*act.get_unchecked(i) as usize) * m_pad8 + j);
            let lv = _mm256_set1_ps(*lam.get_unchecked(i));
            s = _mm256_fmadd_ps(_mm256_loadu_ps(row), lv, s);
        }
        let tol = _mm256_mul_ps(nege, _mm256_add_ps(ones, _mm256_and_ps(r, abs_m)));
        let mask = _mm256_movemask_ps(_mm256_cmp_ps(s, tol, _CMP_NGE_UQ));
        if mask != 0 {
            let mut s_arr = [0.0f32; 8];
            let mut r_arr = [0.0f32; 8];
            _mm256_storeu_ps(s_arr.as_mut_ptr(), s);
            _mm256_storeu_ps(r_arr.as_mut_ptr(), r);
            for lane in 0..8 {
                if (mask & (1 << lane)) != 0 {
                    let col = j + lane;
                    let sl = s_arr[lane];
                    let rl = r_arr[lane];
                    let mut abs_sum = rl.abs();
                    let mut m_col_l1 = 0.0f32;
                    for i in 0..k {
                        let mv = *m_ptr.add((*act.get_unchecked(i) as usize) * m_pad8 + col);
                        let lv = *lam.get_unchecked(i);
                        abs_sum += (mv * lv).abs();
                        m_col_l1 += mv.abs();
                    }
                    let a_l1 = *a_l1_ptr.add(col);
                    if !sl.is_finite()
                        || !abs_sum.is_finite()
                        || !m_col_l1.is_finite()
                        || !lam_err_ub.is_finite()
                        || lam_err_ub < 0.0
                        || !m_form_err_scale.is_finite()
                        || m_form_err_scale < 0.0
                        || !a_l1.is_finite()
                        || a_l1 < 0.0
                    {
                        return true;
                    }
                    let tol_abs = -2e-2f32 * (1.0f32 + rl.abs())
                        - 1e-4f32 * abs_sum
                        - lam_err_ub * m_col_l1
                        - m_form_err_scale * a_l1;
                    if !tol_abs.is_finite() {
                        return true;
                    }
                    if !(sl >= tol_abs) {
                        return false;
                    }
                }
            }
        }
        j += 8;
    }
    true
}

// ---------------------------------------------------------------------------
// 5. Monolithic AVX2+FMA Single-Query, 12-Way AMAC Batch & Fused Tier-2 BVH
//    (Zero per-step `call`, zero `vzeroupper`, zero `memcpy@PLT`, zero `memset`)
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn prefetch_hot_hrep_inline(hot: &ParetoHotAtlas, slot: usize) {
    if slot < hot.k_l3 {
        let pk = *hot.l3_off_nb.get_unchecked(slot);
        if (pk & 63) == 0 || hot.l3_hrep_f32.is_empty() {
            return;
        }
        let b0 = (pk >> 6) as usize;
        let stride = (hot.p + 1) * 8;
        let byte_off = b0 * stride * 4;
        let total_bytes = hot.l3_hrep_f32.len() * 4;
        if byte_off < total_bytes {
            let rem_bytes = total_bytes - byte_off;
            let ptr = (hot.l3_hrep_f32.as_ptr() as *const i8).add(byte_off);
            _mm_prefetch(ptr, _MM_HINT_T0);
            if rem_bytes > 64 {
                _mm_prefetch(ptr.add(64), _MM_HINT_T0);
            }
        }
    } else if slot < hot.k_hot {
        let off = (*hot.warm_u32_off.get_unchecked(slot - hot.k_l3) as usize) * 16;
        let total_bytes = hot.warm_blob.len();
        if off < total_bytes {
            let rem_bytes = total_bytes - off;
            let ptr = (hot.warm_blob.as_ptr() as *const i8).add(off);
            _mm_prefetch(ptr, _MM_HINT_T0);
            if rem_bytes > 64 {
                _mm_prefetch(ptr.add(64), _MM_HINT_T0);
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn prefetch_hot_law_inline(hot: &ParetoHotAtlas, slot: usize) {
    if !hot.laws_f64.is_empty() {
        let stride = (hot.p + 1) * hot.n_pad;
        let byte_off = slot * stride * 8;
        let total_bytes = hot.laws_f64.len() * 8;
        if byte_off < total_bytes {
            let rem_bytes = total_bytes - byte_off;
            let ptr = (hot.laws_f64.as_ptr() as *const i8).add(byte_off);
            _mm_prefetch(ptr, _MM_HINT_T0);
            if rem_bytes > 64 {
                _mm_prefetch(ptr.add(64), _MM_HINT_T0);
            }
        }
    } else if let Some(r1) = hot.rank1.as_ref() {
        let m = *r1.reg_meta.get_unchecked(slot);
        if (m & 0x8000_0000u32) != 0 {
            let ri = (m & 0x7FFF_FFFFu32) as usize;
            let stride = (r1.p + 1) * r1.n_pad;
            let byte_off = ri * stride * 8;
            let total_bytes = r1.root_laws.len() * 8;
            if byte_off < total_bytes {
                let rem_bytes = total_bytes - byte_off;
                let ptr = (r1.root_laws.as_ptr() as *const i8).add(byte_off);
                _mm_prefetch(ptr, _MM_HINT_T0);
                if rem_bytes > 64 {
                    _mm_prefetch(ptr.add(64), _MM_HINT_T0);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_rank1_child_chain_avx2(
    r1: &crate::index::leaf_store::Rank1LawForest,
    m0: u32,
    theta: &[f64],
    z_out: &mut [f64],
) {
    let (n, p, n_pad) = (r1.n, r1.p, r1.n_pad);
    let cols = p + 1;
    let law_stride = cols * n_pad;
    let mut chain = [0usize; MAX_RANK1_DEPTH];
    let mut clen = 0usize;
    let mut cur = m0;
    while (cur & 0x8000_0000u32) == 0 && clen < MAX_RANK1_DEPTH {
        *chain.get_unchecked_mut(clen) = cur as usize;
        clen += 1;
        cur = *r1.child_parent.get_unchecked(cur as usize);
    }
    let ri = (cur & 0x7FFF_FFFFu32) as usize;
    eval_law_transposed_f64_avx2(
        r1.root_laws.as_ptr().add(ri * law_stride),
        n,
        n_pad,
        theta.get_unchecked(..p),
        z_out.as_mut_ptr(),
    );
    let cstride = r1.child_stride;
    let cd_base = r1.child_data.as_ptr();
    let mut k = clen;
    while k > 0 {
        k -= 1;
        let cid = *chain.get_unchecked(k);
        let cd = cd_base.add(cid * cstride);
        let mut alpha = *cd.add(p);
        for j in 0..p {
            let a = _mm_set_sd(*cd.add(j));
            let b = _mm_set_sd(*theta.get_unchecked(j));
            let c = _mm_set_sd(alpha);
            alpha = _mm_cvtsd_f64(_mm_fmadd_sd(a, b, c));
        }
        axpy_f64_avx2(z_out.as_mut_ptr(), cd.add(cols), n, alpha);
    }
}

/// Guaranteed-inline transposed `f64` hot-law evaluation (`FullF64` + `Rank1` root hits execute
/// with ZERO `call` and ZERO `vzeroupper`; only `Rank1` child chains branch out-of-line).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! eval_hot_law_fast_avx2 {
    ($hot:expr, $slot:expr, $theta:expr, $z_out:expr) => {{
        let (n_l, p_l, n_pad_l) = ($hot.n, $hot.p, $hot.n_pad);
        let law_stride = (p_l + 1) * n_pad_l;
        let th_p = $theta.get_unchecked(..p_l);
        if !$hot.laws_f64.is_empty() {
            eval_law_transposed_f64_avx2(
                $hot.laws_f64.as_ptr().add($slot * law_stride),
                n_l,
                n_pad_l,
                th_p,
                $z_out.as_mut_ptr(),
            );
        } else if let Some(r1) = $hot.rank1.as_ref() {
            let m0 = *r1.reg_meta.get_unchecked($slot);
            if (m0 & 0x8000_0000u32) != 0 {
                let ri = (m0 & 0x7FFF_FFFFu32) as usize;
                eval_law_transposed_f64_avx2(
                    r1.root_laws.as_ptr().add(ri * law_stride),
                    n_l,
                    n_pad_l,
                    th_p,
                    $z_out.as_mut_ptr(),
                );
            } else {
                eval_rank1_child_chain_avx2(r1, m0, $theta, $z_out);
            }
        }
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eval_hot_law_inline_avx2(
    hot: &ParetoHotAtlas,
    slot: usize,
    theta: &[f64],
    z_out: &mut [f64],
) {
    eval_hot_law_fast_avx2!(hot, slot, theta, z_out);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn screen_warm_slot_avx2(hot: &ParetoHotAtlas, slot: usize, q_f32: &[f32], q_l1: f32) -> u8 {
    let p = hot.p;
    let w = slot - hot.k_l3;
    let off = (*hot.warm_u32_off.get_unchecked(w) as usize) * 16;
    let hdr_ptr = hot.warm_blob.as_ptr().add(off);
    let nb = core::ptr::read_unaligned(hdr_ptr.add(p * 4) as *const u32) as usize;
    if nb == 0 {
        return 2;
    }
    let mut dq_s = [0.0f32; 16];
    let inv32767 = 1.0f32 / 32_767.0f32;
    let mut dq_l1 = 0.0f32;
    for j in 0..p {
        let wcj = core::ptr::read_unaligned(hdr_ptr.add(j * 4) as *const f32);
        let d = *q_f32.get_unchecked(j) - wcj;
        dq_l1 += d.abs();
        *dq_s.get_unchecked_mut(j) = d * inv32767;
    }
    if !dq_l1.is_finite() {
        return 0;
    }
    let (eps_acc, eps_rej) = warm_eps_accept_reject(p, dq_l1, q_l1, hot.tol);
    hot_warm_screen_i16_packed_avx2(
        hdr_ptr.add(hot.warm_hdr_bytes),
        nb,
        dq_s.get_unchecked(..p),
        eps_acc,
        eps_rej,
    )
}

/// Guaranteed-inline L3-Hot `f32` screener + Warm-Hot `i16+f32` dispatch.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! screen_hot_slot_fast_avx2 {
    ($hot:expr, $slot:expr, $q_f32:expr, $q_l1:expr, $l3_eps_acc:expr, $l3_eps_rej:expr) => {{
        let p_s = $hot.p;
        if $slot < $hot.k_l3 {
            let packed = *$hot.l3_off_nb.get_unchecked($slot);
            let nb = (packed & 63) as usize;
            if nb == 0 {
                2u8
            } else {
                let b0 = (packed >> 6) as usize;
                let stride = (p_s + 1) * 8;
                hot_l3_screen_f32_avx2(
                    $hot.l3_hrep_f32.as_ptr().add(b0 * stride),
                    nb,
                    $q_f32.get_unchecked(..p_s),
                    $l3_eps_acc,
                    $l3_eps_rej,
                )
            }
        } else {
            screen_warm_slot_avx2($hot, $slot, $q_f32, $q_l1)
        }
    }};
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn screen_hot_slot_inline_avx2(
    hot: &ParetoHotAtlas,
    slot: usize,
    _q_hat: &[f64],
    q_f32: &[f32],
    q_l1: f32,
    l3_eps_acc: f32,
    l3_eps_rej: f32,
) -> u8 {
    screen_hot_slot_fast_avx2!(hot, slot, q_f32, q_l1, l3_eps_acc, l3_eps_rej)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn prep_query_domain_inline_avx2(
    idx: &ExactSearchIndex,
    theta: &[f64],
    q_hat: &mut [f64; 16],
    q_f32: &mut [f32; 16],
) -> (bool, f32) {
    let dom = &idx.domain;
    let p = dom.p;
    let mut q_l1 = 0.0f32;
    for j in 0..p {
        let v = *theta.get_unchecked(j);
        let lo = *dom.dom_lo_pad.get_unchecked(j);
        let hi = *dom.dom_hi_pad.get_unchecked(j);
        if !(v >= lo && v <= hi) {
            return (false, 0.0);
        }
        let qh = (v - *dom.theta_center.get_unchecked(j)) * *dom.inv_scale.get_unchecked(j);
        let qf = qh as f32;
        if !(qh.is_finite() && qf.is_finite()) {
            return (false, 0.0);
        }
        *q_hat.get_unchecked_mut(j) = qh;
        *q_f32.get_unchecked_mut(j) = qf;
        q_l1 += qf.abs();
    }
    if !dom.bth_vals.is_empty() {
        let n_ath = dom.bth_vals.len();
        let tol = idx.tol.max(0.0);
        for i in 0..n_ath {
            let mut acc = -*dom.bth_vals.get_unchecked(i);
            let row = dom.ath_rows.as_ptr().add(i * p);
            for j in 0..p {
                let a = _mm_set_sd(*row.add(j));
                let b = _mm_set_sd(*theta.get_unchecked(j));
                let c = _mm_set_sd(acc);
                acc = _mm_cvtsd_f64(_mm_fmadd_sd(a, b, c));
            }
            let inv = *dom.ath_inv_norm_box.get_unchecked(i);
            let sc = if inv > 0.0 {
                acc * inv
            } else if acc.is_nan() || acc > 0.0 {
                f64::INFINITY
            } else {
                0.0
            };
            if !(sc <= tol) {
                return (false, 0.0);
            }
        }
    }
    (q_l1.is_finite(), q_l1)
}

/// Guaranteed-inline primary 8-candidate Tier-1 Hot leaf scan (`macro_rules!` bypasses LLVM's
/// refusal to inline non-trivial `#[target_feature]` functions, eliminating per-query `call` +
/// `vzeroupper` in both `eval_single_fast_avx2` and `eval_batch_amac12_avx2`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! check_leaf_primary_hot_avx2 {
    ($idx:expr, $st:expr, $leaf_id:expr, $theta:expr, $q_hat:expr, $q_f32:expr, $q_l1:expr, $z_out:expr) => {{
        let hot = &$idx.hot;
        let p_h = hot.p;
        let (l3_acc, l3_rej) = l3_eps_accept_reject(p_h, $q_l1, hot.tol);
        let cands = &$st.leaves8.get_unchecked($leaf_id).cand;
        let mut bmask = 0u8;
        let mut hit_reg: Option<usize> = None;

        for c in 0..8 {
            let e = *cands.get_unchecked(c);
            if e == u32::MAX || (e & 0x8000_0000u32) != 0 {
                break;
            }
            let slot = e as usize;
            if c == 0 {
                prefetch_hot_law_inline(hot, slot);
            }
            if c + 1 < 8 {
                let e1 = *cands.get_unchecked(c + 1);
                if e1 != u32::MAX && (e1 & 0x8000_0000u32) == 0 {
                    prefetch_hot_hrep_inline(hot, e1 as usize);
                }
            }
            let sc = screen_hot_slot_fast_avx2!(hot, slot, $q_f32, $q_l1, l3_acc, l3_rej);
            if sc == 1 {
                eval_hot_law_fast_avx2!(hot, slot, $theta, $z_out);
                hit_reg = Some(*hot.orig_reg.get_unchecked(slot) as usize);
                bmask = 0;
                break;
            }
            if sc == 2 {
                bmask |= 1u8 << c;
            }
        }
        (hit_reg, bmask)
    }};
}

/// Fused AVX2+FMA(+F16C) Tier-1 miss handler: checks primary hot extras (`Tier1Hot`, capturing
/// `sc == 2` borderline slots under `ExactColdHrepF64`), performs `s0` cold-before-neighbors
/// 2-Stage MLP + ascending-`em` verification under `ExactColdHrepF64` (preserving exact candidate
/// order when disabled for `ParetoSlim`), and falls through directly to fused
/// Tier-2 `KdopBvh` with carried-over `QueryVerifyState` and zero per-candidate `vzeroupper`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! impl_eval_super_leaf_miss_cold_avx2 {
    ($fn_name:ident, $exact_fn:ident, $flush_fn:ident, $scan_leaf_fn:ident, $target:literal, $cold_fn:ident, $t2_fn:ident) => {
        #[inline]
        #[target_feature(enable = $target)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $flush_fn(
            idx: &ExactSearchIndex,
            surv_reg: &[u32],
            has_bvh: bool,
            theta: &[f64],
            q_hat: &[f64],
            q_l1_f64: f64,
            z_out: &mut [f64],
            ws: &mut IndexWorkspace,
            qstate: &mut QueryVerifyState,
            t1_defer_reg: &mut [u32; 32],
            t1_defer_viol: &mut [f64; 32],
            t1_n_defer: &mut usize,
        ) -> Option<usize> {
            let nsurv = surv_reg.len().min(96);
            if nsurv == 0 {
                return None;
            }
            let p = idx.domain.p;
            let exact = &idx.exact_cold_f64;

            // Stage 2a: 2-stage batch MLP prefetch (`reg_cnt`/`reg_off` -> `facet_ids` -> `planes`).
            if nsurv > 1 {
                let mut surv_off: [MaybeUninit<u32>; 96] = MaybeUninit::uninit().assume_init();
                let mut surv_cnt: [MaybeUninit<u16>; 96] = MaybeUninit::uninit().assume_init();
                let ex_rcnt = exact.reg_cnt.as_ptr();
                let ex_roff = exact.reg_off.as_ptr();
                let ex_rcnt_len = exact.reg_cnt.len();
                let ex_roff_len = exact.reg_off.len();
                let ex_fids = exact.facet_ids.as_ptr();
                let ex_fids_len = exact.facet_ids.len();
                let ex_planes = exact.planes.as_ptr();
                let ex_planes_len = exact.planes.len();
                let ex_stride = p + 1;
                for k in 0..nsurv {
                    let r = *surv_reg.get_unchecked(k) as usize;
                    if r < ex_rcnt_len && r < ex_roff_len {
                        let cnt = *ex_rcnt.add(r);
                        let off = *ex_roff.add(r);
                        surv_cnt.get_unchecked_mut(k).write(cnt);
                        surv_off.get_unchecked_mut(k).write(off);
                        if cnt > 0 && (off as usize) < ex_fids_len {
                            _mm_prefetch(ex_fids.add(off as usize) as *const i8, _MM_HINT_T0);
                        }
                    } else {
                        surv_cnt.get_unchecked_mut(k).write(0);
                        surv_off.get_unchecked_mut(k).write(0);
                    }
                }
                for k in 0..nsurv {
                    let cnt = surv_cnt.get_unchecked(k).assume_init() as usize;
                    if cnt > 0 {
                        let off = surv_off.get_unchecked(k).assume_init() as usize;
                        if off < ex_fids_len {
                            let pid0 = (*ex_fids.add(off) & 0x7FFF_FFFFu32) as usize;
                            let p_off0 = pid0.saturating_mul(ex_stride);
                            if p_off0 < ex_planes_len {
                                _mm_prefetch(ex_planes.add(p_off0) as *const i8, _MM_HINT_T0);
                            }
                        }
                        if cnt > 1 && off.saturating_add(1) < ex_fids_len {
                            let pid1 = (*ex_fids.add(off + 1) & 0x7FFF_FFFFu32) as usize;
                            let p_off1 = pid1.saturating_mul(ex_stride);
                            if p_off1 < ex_planes_len {
                                _mm_prefetch(ex_planes.add(p_off1) as *const i8, _MM_HINT_T0);
                            }
                        }
                    }
                }
            }

            // Stage 2b: exact `f64` margin check + ascending-`em` verification (deepest interior FIRST!).
            let mut immed_reg: [MaybeUninit<u32>; 96] = MaybeUninit::uninit().assume_init();
            let mut immed_key: [MaybeUninit<f64>; 96] = MaybeUninit::uninit().assume_init();
            let mut n_immed = 0usize;
            for k in 0..nsurv {
                let r_u32 = *surv_reg.get_unchecked(k);
                let r = r_u32 as usize;
                let em = exact.margin_region(r, q_hat, q_l1_f64);
                if em == f64::INFINITY {
                    ws.t1_rejected.insert(r_u32);
                    continue;
                }
                if em > EXACT_IMMED_EPS {
                    if *t1_n_defer < 32 {
                        *t1_defer_reg.get_unchecked_mut(*t1_n_defer) = r_u32;
                        *t1_defer_viol.get_unchecked_mut(*t1_n_defer) = em;
                        *t1_n_defer += 1;
                        continue;
                    }
                    if has_bvh {
                        let mut worst_i = 0usize;
                        let mut worst_v = *t1_defer_viol.get_unchecked(0);
                        for di in 1..32 {
                            let dv = *t1_defer_viol.get_unchecked(di);
                            if dv > worst_v {
                                worst_v = dv;
                                worst_i = di;
                            }
                        }
                        if em < worst_v {
                            *t1_defer_reg.get_unchecked_mut(worst_i) = r_u32;
                            *t1_defer_viol.get_unchecked_mut(worst_i) = em;
                        }
                        continue;
                    }
                }
                let sort_key = if em == f64::NEG_INFINITY {
                    EXACT_IMMED_EPS
                } else if em.is_nan() {
                    f64::MAX
                } else {
                    em
                };
                immed_reg.get_unchecked_mut(n_immed).write(r_u32);
                immed_key.get_unchecked_mut(n_immed).write(sort_key);
                n_immed += 1;
            }

            if n_immed > 1 {
                for i in 1..n_immed {
                    let vr = immed_reg.get_unchecked(i).assume_init();
                    let vk = immed_key.get_unchecked(i).assume_init();
                    let mut j = i;
                    while j > 0 && immed_key.get_unchecked(j - 1).assume_init() > vk {
                        let pr = immed_reg.get_unchecked(j - 1).assume_init();
                        let pk = immed_key.get_unchecked(j - 1).assume_init();
                        immed_reg.get_unchecked_mut(j).write(pr);
                        immed_key.get_unchecked_mut(j).write(pk);
                        j -= 1;
                    }
                    immed_reg.get_unchecked_mut(j).write(vr);
                    immed_key.get_unchecked_mut(j).write(vk);
                }
            }
            let mut best_kkt = qstate.best_kkt;
            let mut best_reg = qstate.best_reg;
            for i in 0..n_immed {
                let r_u32 = immed_reg.get_unchecked(i).assume_init();
                let r = r_u32 as usize;
                if idx.verify_exact_candidate(
                    r,
                    theta,
                    z_out,
                    ws,
                    qstate,
                    Some(&mut best_kkt),
                    Some(&mut best_reg),
                    true,
                    CpuTier::Avx2Fma,
                ) {
                    return Some(r);
                }
                ws.t1_rejected.insert(r_u32);
            }
            qstate.best_kkt = best_kkt;
            qstate.best_reg = best_reg;
            None
        }

        #[inline]
        #[target_feature(enable = $target)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $scan_leaf_fn(
            idx: &ExactSearchIndex,
            lid: usize,
            bmask: u8,
            cold_cap: usize,
            hot_bdy: &[u32],
            has_bvh: bool,
            theta: &[f64],
            q_hat: &[f64],
            q_f32: &[f32],
            q_l1: f32,
            q_l1_f64: f64,
            z_out: &mut [f64],
            ws: &mut IndexWorkspace,
            qstate: &mut QueryVerifyState,
            cached_cid: &mut u32,
            dq_cold: &mut [f32; 16],
            err_a: &mut f32,
            t1_defer_reg: &mut [u32; 32],
            t1_defer_viol: &mut [f64; 32],
            t1_n_defer: &mut usize,
        ) -> Option<usize> {
            const SURV_CAP: usize = 96;
            let p = idx.domain.p;
            let st = idx.super_tree.as_ref().unwrap_unchecked();
            let hot = &idx.hot;
            let cold = &idx.cold_i8;
            let cold_meta = cold.reg_meta.as_ptr();
            let cold_enabled = cold.enabled;
            let chunk_len = cold.reg_chunk_u16.len();
            let blk_len = cold.blocks.len();
            let exact = &idx.exact_cold_f64;
            let ex_rcnt = exact.reg_cnt.as_ptr();
            let ex_roff = exact.reg_off.as_ptr();
            let ex_rcnt_len = exact.reg_cnt.len();
            let ex_roff_len = exact.reg_off.len();

            let mut surv_reg = [0u32; SURV_CAP];
            let mut nsurv = 0usize;

            // 1. Primary `leaves8[lid]` cold slots + borderline (`sc == 2`) hot slots.
            let cands = &st.leaves8.get_unchecked(lid).cand;
            for c in 0..8 {
                let e = *cands.get_unchecked(c);
                if e == u32::MAX {
                    break;
                }
                let (cid, screen_cold) = if (e & 0x8000_0000u32) != 0 {
                    ((e & 0x7FFF_FFFFu32) as usize, true)
                } else if (bmask & (1u8 << c)) != 0 {
                    (*hot.orig_reg.get_unchecked(e as usize) as usize, false)
                } else {
                    continue;
                };
                if !ws.t1_seen.insert_new(cid as u32) {
                    continue;
                }
                if screen_cold && cold_enabled {
                    let mval = *cold_meta.add(cid);
                    if (mval & 0x8000_0000u32) == 0 {
                        let nb = (mval & 15u32) as usize;
                        if nb != 0 {
                            let ch_id = *cold.reg_chunk_u16.get_unchecked(cid) as u32;
                            if ch_id != *cached_cid {
                                *cached_cid = ch_id;
                                let cc = cold.chunk_centers.as_ptr().add((ch_id as usize) * p);
                                let inv127 = 1.0f32 / 127.0f32;
                                let mut dq_l1 = 0.0f32;
                                for j in 0..p {
                                    let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                    dq_l1 += d.abs();
                                    *dq_cold.get_unchecked_mut(j) = d * inv127;
                                }
                                *err_a = cold_i8_err_a(p, dq_l1, q_l1, cold.tol);
                            }
                            let b0 = (mval >> 4) as usize;
                            if !$cold_fn(
                                cold.blocks.as_ptr().add(b0 * cold.blk_bytes),
                                nb,
                                dq_cold.get_unchecked(..p),
                                *err_a,
                            ) {
                                continue;
                            }
                        }
                    }
                }
                *surv_reg.get_unchecked_mut(nsurv) = cid as u32;
                nsurv += 1;
                if cid < ex_rcnt_len && cid < ex_roff_len {
                    _mm_prefetch(ex_rcnt.add(cid) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(ex_roff.add(cid) as *const i8, _MM_HINT_T0);
                }
            }

            // 2. Borderline (`sc == 2`) hot-extra slots collected on this leaf.
            for &cid_u32 in hot_bdy {
                if !ws.t1_seen.insert_new(cid_u32) {
                    continue;
                }
                let cid = cid_u32 as usize;
                *surv_reg.get_unchecked_mut(nsurv) = cid_u32;
                nsurv += 1;
                if cid < ex_rcnt_len && cid < ex_roff_len {
                    _mm_prefetch(ex_rcnt.add(cid) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(ex_roff.add(cid) as *const i8, _MM_HINT_T0);
                }
            }

            // 3. Cold extra slots (`leaf_extra_regs[c0..lim]`) with chunk+block prefetch pipeline.
            if !st.leaf_extra_off.is_empty() && cold_cap > 0 {
                let c0 = *st.leaf_hot_end.get_unchecked(lid) as usize;
                let c1 = *st.leaf_extra_off.get_unchecked(lid + 1) as usize;
                let lim = c1.min(c0.saturating_add(cold_cap));
                let exr = st.leaf_extra_regs.as_ptr();
                let prime_end = lim.min(c0.saturating_add(4));
                for pi in c0..prime_end {
                    let pc = *exr.add(pi) as usize;
                    _mm_prefetch(cold_meta.add(pc) as *const i8, _MM_HINT_T0);
                    if cold_enabled && pc < chunk_len {
                        _mm_prefetch(cold.reg_chunk_u16.as_ptr().add(pc) as *const i8, _MM_HINT_T0);
                    }
                }
                for ei in c0..lim {
                    if ei + 4 < lim {
                        let pc = *exr.add(ei + 4) as usize;
                        _mm_prefetch(cold_meta.add(pc) as *const i8, _MM_HINT_T0);
                        if cold_enabled && pc < chunk_len {
                            _mm_prefetch(
                                cold.reg_chunk_u16.as_ptr().add(pc) as *const i8,
                                _MM_HINT_T0,
                            );
                        }
                    }
                    if ei + 2 < lim && cold_enabled {
                        let nm = *cold_meta.add(*exr.add(ei + 2) as usize);
                        if (nm & 0x8000_0000u32) == 0 && (nm & 15u32) != 0 {
                            let boff = ((nm >> 4) as usize).saturating_mul(cold.blk_bytes);
                            if boff < blk_len {
                                _mm_prefetch(
                                    cold.blocks.as_ptr().add(boff) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                        }
                    }
                    let cid_u32 = *exr.add(ei);
                    if !ws.t1_seen.insert_new(cid_u32) {
                        continue;
                    }
                    let cid = cid_u32 as usize;
                    if cold_enabled {
                        let mval = *cold_meta.add(cid);
                        if (mval & 0x8000_0000u32) == 0 {
                            let nb = (mval & 15u32) as usize;
                            if nb != 0 {
                                let ch_id = *cold.reg_chunk_u16.get_unchecked(cid) as u32;
                                if ch_id != *cached_cid {
                                    *cached_cid = ch_id;
                                    let cc = cold.chunk_centers.as_ptr().add((ch_id as usize) * p);
                                    let inv127 = 1.0f32 / 127.0f32;
                                    let mut dq_l1 = 0.0f32;
                                    for j in 0..p {
                                        let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                        dq_l1 += d.abs();
                                        *dq_cold.get_unchecked_mut(j) = d * inv127;
                                    }
                                    *err_a = cold_i8_err_a(p, dq_l1, q_l1, cold.tol);
                                }
                                let b0 = (mval >> 4) as usize;
                                if !$cold_fn(
                                    cold.blocks.as_ptr().add(b0 * cold.blk_bytes),
                                    nb,
                                    dq_cold.get_unchecked(..p),
                                    *err_a,
                                ) {
                                    continue;
                                }
                            }
                        }
                    }
                    *surv_reg.get_unchecked_mut(nsurv) = cid_u32;
                    nsurv += 1;
                    if cid < ex_rcnt_len && cid < ex_roff_len {
                        _mm_prefetch(ex_rcnt.add(cid) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(ex_roff.add(cid) as *const i8, _MM_HINT_T0);
                    }
                    if nsurv == SURV_CAP {
                        if let Some(hit) = $flush_fn(
                            idx,
                            surv_reg.get_unchecked(..nsurv),
                            has_bvh,
                            theta,
                            q_hat,
                            q_l1_f64,
                            z_out,
                            ws,
                            qstate,
                            t1_defer_reg,
                            t1_defer_viol,
                            t1_n_defer,
                        ) {
                            return Some(hit);
                        }
                        nsurv = 0;
                    }
                }
            }

            $flush_fn(
                idx,
                surv_reg.get_unchecked(..nsurv),
                has_bvh,
                theta,
                q_hat,
                q_l1_f64,
                z_out,
                ws,
                qstate,
                t1_defer_reg,
                t1_defer_viol,
                t1_n_defer,
            )
        }

        /// Outlined `MaxSpeed` (`exact_cold_f64.enabled`) cold-miss handler:
        /// keeps `$fn_name` (`ParetoSlim` / `UltraSlim` + `s0` hot-extra hits) free of
        /// `MaxSpeed` stack frame bloat, `__rust_probestack`, and register-spill prologues,
        /// while reusing generation-stamped `ws.t1_seen` / `ws.t1_rejected` with O(1) zero-memset
        /// reset on every `MaxSpeed` cold miss.
        #[cold]
        #[inline(never)]
        #[target_feature(enable = $target)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $exact_fn(
            idx: &ExactSearchIndex,
            leaf_id: u32,
            s0_bmask: u8,
            s0_hot_bdy: &[u32],
            theta: &[f64],
            q_hat: &[f64],
            q_f32: &[f32],
            q_l1: f32,
            q_i16: &[i16; 8],
            z_out: &mut [f64],
            ws: &mut IndexWorkspace,
        ) -> EvalResult {
            let p = idx.domain.p;
            let st = idx.super_tree.as_ref().unwrap_unchecked();
            let hot = &idx.hot;
            let (l3_acc, l3_rej) = l3_eps_accept_reject(p, q_l1, hot.tol);

            idx.ensure_workspace_dims(ws);
            let mut q_l1_f64 = 0.0f64;
            for j in 0..p {
                let qh = *q_hat.get_unchecked(j);
                *ws.q_hat.get_unchecked_mut(j) = qh;
                *ws.q_f32.get_unchecked_mut(j) = *q_f32.get_unchecked(j);
                q_l1_f64 += qh.abs();
            }

            let has_bvh = matches!(idx.bvh.as_ref(), Some(b) if b.root != EMPTY_CHILD);
            let mut qstate = QueryVerifyState::new();
            let mut cached_cid = u32::MAX;
            let mut dq_cold = [0.0f32; 16];
            let mut err_a = 0.0f32;
            ws.t1_seen.reset();
            ws.t1_rejected.reset();
            let mut t1_defer_reg = [0u32; 32];
            let mut t1_defer_viol = [0.0f64; 32];
            let mut t1_n_defer = 0usize;

            if leaf_id != u32::MAX {
                if let Some(r) = $scan_leaf_fn(
                    idx,
                    leaf_id as usize,
                    s0_bmask,
                    idx.s0_cold_extra_cap,
                    s0_hot_bdy,
                    has_bvh,
                    theta,
                    q_hat,
                    q_f32,
                    q_l1,
                    q_l1_f64,
                    z_out,
                    ws,
                    &mut qstate,
                    &mut cached_cid,
                    &mut dq_cold,
                    &mut err_a,
                    &mut t1_defer_reg,
                    &mut t1_defer_viol,
                    &mut t1_n_defer,
                ) {
                    return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
                }
            }

            let mut nbr_lids = [u32::MAX; 8];
            let nn = if idx.neighbor_flips > 0 && leaf_id != u32::MAX {
                st.find_neighbor_leaves(
                    leaf_id,
                    q_i16,
                    q_f32,
                    idx.neighbor_flips,
                    &mut nbr_lids,
                    CpuTier::Avx2Fma,
                )
            } else {
                0
            };

            let mut nl_hot_bdy = [0u32; TIER1_HOT_BDY_CAP];
            for ni in 0..nn {
                let nl = *nbr_lids.get_unchecked(ni) as usize;
                let (hit, bm) =
                    check_leaf_primary_hot_avx2!(idx, st, nl, theta, q_hat, q_f32, q_l1, z_out);
                if let Some(r) = hit {
                    return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
                }
                let mut nl_n_bdy = 0usize;
                if !st.leaf_extra_off.is_empty() && idx.nbr_hot_extra_cap > 0 {
                    let ex0 = *st.leaf_extra_off.get_unchecked(nl) as usize;
                    let hend = *st.leaf_hot_end.get_unchecked(nl) as usize;
                    let lim = hend.min(ex0.saturating_add(idx.nbr_hot_extra_cap));
                    let exr = st.leaf_extra_regs.as_ptr();
                    let meta_ptr = idx.cold_i8.reg_meta.as_ptr();
                    for ei in ex0..lim {
                        if ei + 1 < lim {
                            let nm = *meta_ptr.add(*exr.add(ei + 1) as usize);
                            if (nm & 0x8000_0000u32) != 0 {
                                prefetch_hot_hrep_inline(hot, (nm & 0x7FFF_FFFFu32) as usize);
                            }
                        }
                        let cid = *exr.add(ei) as usize;
                        let hslot = (*meta_ptr.add(cid) & 0x7FFF_FFFFu32) as usize;
                        let sc = screen_hot_slot_inline_avx2(
                            hot, hslot, q_hat, q_f32, q_l1, l3_acc, l3_rej,
                        );
                        if sc == 1 {
                            eval_hot_law_inline_avx2(hot, hslot, theta, z_out);
                            return EvalResult::hit(cid, IndexHitTier::Tier1ColdOrNeighbor);
                        }
                        if sc == 2 {
                            t1_hot_bdy_push(&mut nl_hot_bdy, &mut nl_n_bdy, cid as u32);
                        }
                    }
                }
                if let Some(r) = $scan_leaf_fn(
                    idx,
                    nl,
                    bm,
                    idx.nbr_cold_extra_cap,
                    nl_hot_bdy.get_unchecked(..nl_n_bdy),
                    has_bvh,
                    theta,
                    q_hat,
                    q_f32,
                    q_l1,
                    q_l1_f64,
                    z_out,
                    ws,
                    &mut qstate,
                    &mut cached_cid,
                    &mut dq_cold,
                    &mut err_a,
                    &mut t1_defer_reg,
                    &mut t1_defer_viol,
                    &mut t1_n_defer,
                ) {
                    return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
                }
            }

            // After all `s0` + neighbor strict-interior scans miss, verify tightest deferred
            // borderline candidates (up to 8 when BVH is present; all otherwise) in ascending
            // `em` order BEFORE entering Tier-2 BVH (0 WCET increase).
            if t1_n_defer > 0 {
                for i in 1..t1_n_defer {
                    let vr = *t1_defer_reg.get_unchecked(i);
                    let vv = *t1_defer_viol.get_unchecked(i);
                    let mut j = i;
                    while j > 0 && *t1_defer_viol.get_unchecked(j - 1) > vv {
                        *t1_defer_reg.get_unchecked_mut(j) = *t1_defer_reg.get_unchecked(j - 1);
                        *t1_defer_viol.get_unchecked_mut(j) = *t1_defer_viol.get_unchecked(j - 1);
                        j -= 1;
                    }
                    *t1_defer_reg.get_unchecked_mut(j) = vr;
                    *t1_defer_viol.get_unchecked_mut(j) = vv;
                }
                let defer_lim = if has_bvh {
                    t1_n_defer.min(8)
                } else {
                    t1_n_defer
                };
                let mut best_kkt = qstate.best_kkt;
                let mut best_reg = qstate.best_reg;
                for i in 0..defer_lim {
                    let cid_u32 = *t1_defer_reg.get_unchecked(i);
                    let cid = cid_u32 as usize;
                    if idx.verify_exact_candidate(
                        cid,
                        theta,
                        z_out,
                        ws,
                        &mut qstate,
                        Some(&mut best_kkt),
                        Some(&mut best_reg),
                        true,
                        CpuTier::Avx2Fma,
                    ) {
                        return EvalResult::hit(cid, IndexHitTier::Tier1ColdOrNeighbor);
                    }
                    ws.t1_rejected.insert(cid_u32);
                }
                qstate.best_kkt = best_kkt;
                qstate.best_reg = best_reg;
            }
            if has_bvh {
                return $t2_fn(idx, theta, z_out, ws, &mut qstate, true);
            }
            if qstate.best_reg != u32::MAX
                && qstate.best_kkt <= crate::index::preprocess::INDEX_KKT_CERT_TOL
            {
                z_out[..idx.domain.n].copy_from_slice(&ws.best_z[..idx.domain.n]);
                return EvalResult::hit(
                    qstate.best_reg as usize,
                    IndexHitTier::Tier1ColdOrNeighbor,
                );
            }
            EvalResult::miss()
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = $target)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $fn_name(
            idx: &ExactSearchIndex,
            leaf_id: u32,
            s0_bmask: u8,
            theta: &[f64],
            q_hat: &[f64],
            q_f32: &[f32],
            q_l1: f32,
            q_i16: &[i16; 8],
            z_out: &mut [f64],
            ws: &mut IndexWorkspace,
        ) -> EvalResult {
            let p = idx.domain.p;
            let st = idx.super_tree.as_ref().unwrap_unchecked();
            let hot = &idx.hot;
            let exact_enabled = idx.exact_cold_f64.enabled;
            let (l3_acc, l3_rej) = l3_eps_accept_reject(p, q_l1, hot.tol);

            // 1. Primary leaf hot extras (counts as Tier1Hot — matches scalar reference path;
            //    collects up to `TIER1_HOT_BDY_CAP` `sc == 2` borderline slots under ExactColdHrepF64).
            let mut s0_hot_bdy = [0u32; TIER1_HOT_BDY_CAP];
            let mut s0_n_bdy = 0usize;
            if leaf_id != u32::MAX && !st.leaf_extra_off.is_empty() && idx.s0_hot_extra_cap > 0 {
                let lid = leaf_id as usize;
                let ex0 = *st.leaf_extra_off.get_unchecked(lid) as usize;
                let hend = *st.leaf_hot_end.get_unchecked(lid) as usize;
                let lim = hend.min(ex0.saturating_add(idx.s0_hot_extra_cap));
                let exr = st.leaf_extra_regs.as_ptr();
                let meta_ptr = idx.cold_i8.reg_meta.as_ptr();
                for ei in ex0..lim {
                    if ei + 1 < lim {
                        let nm = *meta_ptr.add(*exr.add(ei + 1) as usize);
                        if (nm & 0x8000_0000u32) != 0 {
                            prefetch_hot_hrep_inline(hot, (nm & 0x7FFF_FFFFu32) as usize);
                        }
                    }
                    let cid = *exr.add(ei) as usize;
                    let hslot = (*meta_ptr.add(cid) & 0x7FFF_FFFFu32) as usize;
                    let sc =
                        screen_hot_slot_inline_avx2(hot, hslot, q_hat, q_f32, q_l1, l3_acc, l3_rej);
                    if sc == 1 {
                        eval_hot_law_inline_avx2(hot, hslot, theta, z_out);
                        return EvalResult::hit(cid, IndexHitTier::Tier1Hot);
                    }
                    if exact_enabled && sc == 2 {
                        t1_hot_bdy_push(&mut s0_hot_bdy, &mut s0_n_bdy, cid as u32);
                    }
                }
            }

            // `MaxSpeed` (`exact_cold_f64.enabled`): delegate to outlined `$exact_fn` so `ParetoSlim`
            // keeps a tiny stack frame with zero stack probe and zero `T1RejectedSet` touch.
            if exact_enabled {
                return $exact_fn(
                    idx,
                    leaf_id,
                    s0_bmask,
                    s0_hot_bdy.get_unchecked(..s0_n_bdy),
                    theta,
                    q_hat,
                    q_f32,
                    q_l1,
                    q_i16,
                    z_out,
                    ws,
                );
            }

            // 2. `!exact_cold_f64.enabled` (`ParetoSlim` / `UltraSlim`): preserve exact original
            //    order (all neighbor hots before cold scans) while forwarding `QueryVerifyState`.
            let mut nbr_lids = [u32::MAX; 8];
            let mut nbr_bmasks = [0u8; 8];
            let nn = if idx.neighbor_flips > 0 && leaf_id != u32::MAX {
                st.find_neighbor_leaves(
                    leaf_id,
                    q_i16,
                    q_f32,
                    idx.neighbor_flips,
                    &mut nbr_lids,
                    CpuTier::Avx2Fma,
                )
            } else {
                0
            };

            // 3. Neighbor leaves hot primary + hot extras (all inline AVX2+FMA, 0 vzeroupper!).
            for ni in 0..nn {
                let nl = *nbr_lids.get_unchecked(ni) as usize;
                let (hit, bm) =
                    check_leaf_primary_hot_avx2!(idx, st, nl, theta, q_hat, q_f32, q_l1, z_out);
                if let Some(r) = hit {
                    return EvalResult::hit(r, IndexHitTier::Tier1ColdOrNeighbor);
                }
                *nbr_bmasks.get_unchecked_mut(ni) = bm;
                if !st.leaf_extra_off.is_empty() && idx.nbr_hot_extra_cap > 0 {
                    let ex0 = *st.leaf_extra_off.get_unchecked(nl) as usize;
                    let hend = *st.leaf_hot_end.get_unchecked(nl) as usize;
                    let lim = hend.min(ex0.saturating_add(idx.nbr_hot_extra_cap));
                    let exr = st.leaf_extra_regs.as_ptr();
                    let meta_ptr = idx.cold_i8.reg_meta.as_ptr();
                    for ei in ex0..lim {
                        if ei + 1 < lim {
                            let nm = *meta_ptr.add(*exr.add(ei + 1) as usize);
                            if (nm & 0x8000_0000u32) != 0 {
                                prefetch_hot_hrep_inline(hot, (nm & 0x7FFF_FFFFu32) as usize);
                            }
                        }
                        let cid = *exr.add(ei) as usize;
                        let hslot = (*meta_ptr.add(cid) & 0x7FFF_FFFFu32) as usize;
                        let sc = screen_hot_slot_inline_avx2(
                            hot, hslot, q_hat, q_f32, q_l1, l3_acc, l3_rej,
                        );
                        if sc == 1 {
                            eval_hot_law_inline_avx2(hot, hslot, theta, z_out);
                            return EvalResult::hit(cid, IndexHitTier::Tier1ColdOrNeighbor);
                        }
                    }
                }
            }

            // 4. Prepare workspace once for cold exact verification + Tier-2 fallback.
            idx.ensure_workspace_dims(ws);
            for j in 0..p {
                *ws.q_hat.get_unchecked_mut(j) = *q_hat.get_unchecked(j);
                *ws.q_f32.get_unchecked_mut(j) = *q_f32.get_unchecked(j);
            }

            let mut qstate = QueryVerifyState::new();
            let cold = &idx.cold_i8;
            let cold_meta = cold.reg_meta.as_ptr();
            let cold_enabled = cold.enabled;
            let chunk_len = cold.reg_chunk_u16.len();
            let mut cached_cid = u32::MAX;
            let mut dq_cold = [0.0f32; 16];
            let mut err_a = 0.0f32;

            // Scan primary leaf (slot 0) + neighbor leaves (slots 1..=nn) cold + borderline hot.
            let total_leaves = if leaf_id != u32::MAX { 1 + nn } else { 0 };
            for li_idx in 0..total_leaves {
                let (lid, bmask, cold_cap) = if li_idx == 0 {
                    (leaf_id as usize, s0_bmask, idx.s0_cold_extra_cap)
                } else {
                    (
                        *nbr_lids.get_unchecked(li_idx - 1) as usize,
                        *nbr_bmasks.get_unchecked(li_idx - 1),
                        idx.nbr_cold_extra_cap,
                    )
                };

                let cands = &st.leaves8.get_unchecked(lid).cand;
                for c in 0..8 {
                    let e = *cands.get_unchecked(c);
                    if e == u32::MAX {
                        break;
                    }
                    let (cid, screen_cold) = if (e & 0x8000_0000u32) != 0 {
                        ((e & 0x7FFF_FFFFu32) as usize, true)
                    } else if (bmask & (1u8 << c)) != 0 {
                        (*hot.orig_reg.get_unchecked(e as usize) as usize, false)
                    } else {
                        continue;
                    };
                    if screen_cold && cold_enabled {
                        let mval = *cold_meta.add(cid);
                        if (mval & 0x8000_0000u32) == 0 {
                            let nb = (mval & 15u32) as usize;
                            if nb != 0 {
                                let ch_id = *cold.reg_chunk_u16.get_unchecked(cid) as u32;
                                if ch_id != cached_cid {
                                    cached_cid = ch_id;
                                    let cc = cold.chunk_centers.as_ptr().add((ch_id as usize) * p);
                                    let inv127 = 1.0f32 / 127.0f32;
                                    let mut dq_l1 = 0.0f32;
                                    for j in 0..p {
                                        let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                        dq_l1 += d.abs();
                                        *dq_cold.get_unchecked_mut(j) = d * inv127;
                                    }
                                    err_a = cold_i8_err_a(p, dq_l1, q_l1, cold.tol);
                                }
                                let b0 = (mval >> 4) as usize;
                                if !$cold_fn(
                                    cold.blocks.as_ptr().add(b0 * cold.blk_bytes),
                                    nb,
                                    dq_cold.get_unchecked(..p),
                                    err_a,
                                ) {
                                    continue;
                                }
                            }
                        }
                    }
                    if idx.verify_exact_candidate(
                        cid,
                        theta,
                        z_out,
                        ws,
                        &mut qstate,
                        None,
                        None,
                        true,
                        CpuTier::Avx2Fma,
                    ) {
                        return EvalResult::hit(cid, IndexHitTier::Tier1ColdOrNeighbor);
                    }
                }

                if !st.leaf_extra_off.is_empty() && cold_cap > 0 {
                    let c0 = *st.leaf_hot_end.get_unchecked(lid) as usize;
                    let c1 = *st.leaf_extra_off.get_unchecked(lid + 1) as usize;
                    let lim = c1.min(c0.saturating_add(cold_cap));
                    let exr = st.leaf_extra_regs.as_ptr();
                    for ei in c0..lim {
                        if ei + 2 < lim {
                            let pc = *exr.add(ei + 2) as usize;
                            _mm_prefetch(cold_meta.add(pc) as *const i8, _MM_HINT_T0);
                            if cold_enabled && pc < chunk_len {
                                _mm_prefetch(
                                    cold.reg_chunk_u16.as_ptr().add(pc) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                        }
                        if ei + 1 < lim && cold_enabled {
                            let nm = *cold_meta.add(*exr.add(ei + 1) as usize);
                            if (nm & 0x8000_0000u32) == 0 && (nm & 15u32) != 0 {
                                let b0 = (nm >> 4) as usize;
                                _mm_prefetch(
                                    cold.blocks.as_ptr().add(b0 * cold.blk_bytes) as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                        }
                        let cid = *exr.add(ei) as usize;
                        if cold_enabled {
                            let mval = *cold_meta.add(cid);
                            if (mval & 0x8000_0000u32) == 0 {
                                let nb = (mval & 15u32) as usize;
                                if nb != 0 {
                                    let ch_id = *cold.reg_chunk_u16.get_unchecked(cid) as u32;
                                    if ch_id != cached_cid {
                                        cached_cid = ch_id;
                                        let cc =
                                            cold.chunk_centers.as_ptr().add((ch_id as usize) * p);
                                        let inv127 = 1.0f32 / 127.0f32;
                                        let mut dq_l1 = 0.0f32;
                                        for j in 0..p {
                                            let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                            dq_l1 += d.abs();
                                            *dq_cold.get_unchecked_mut(j) = d * inv127;
                                        }
                                        err_a = cold_i8_err_a(p, dq_l1, q_l1, cold.tol);
                                    }
                                    let b0 = (mval >> 4) as usize;
                                    if !$cold_fn(
                                        cold.blocks.as_ptr().add(b0 * cold.blk_bytes),
                                        nb,
                                        dq_cold.get_unchecked(..p),
                                        err_a,
                                    ) {
                                        continue;
                                    }
                                }
                            }
                        }
                        if idx.verify_exact_candidate(
                            cid,
                            theta,
                            z_out,
                            ws,
                            &mut qstate,
                            None,
                            None,
                            true,
                            CpuTier::Avx2Fma,
                        ) {
                            return EvalResult::hit(cid, IndexHitTier::Tier1ColdOrNeighbor);
                        }
                    }
                }
            }

            if let Some(bvh) = idx.bvh.as_ref() {
                if bvh.root != EMPTY_CHILD {
                    return $t2_fn(idx, theta, z_out, ws, &mut qstate, false);
                }
            }
            if qstate.best_reg != u32::MAX
                && qstate.best_kkt <= crate::index::preprocess::INDEX_KKT_CERT_TOL
            {
                z_out[..idx.domain.n].copy_from_slice(&ws.best_z[..idx.domain.n]);
                return EvalResult::hit(
                    qstate.best_reg as usize,
                    IndexHitTier::Tier1ColdOrNeighbor,
                );
            }
            EvalResult::miss()
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl_eval_super_leaf_miss_cold_avx2!(
    eval_super_leaf_miss_cold_avx2_portable,
    eval_super_leaf_miss_cold_exact_avx2_portable,
    flush_tier1_exact_surv_avx2_portable,
    scan_leaf_cold_exact_avx2_portable,
    "avx2,fma",
    cold_hrep_i8_pass_packed_avx2,
    query_tier2_bvh_avx2_portable
);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl_eval_super_leaf_miss_cold_avx2!(
    eval_super_leaf_miss_cold_avx2_f16c,
    eval_super_leaf_miss_cold_exact_avx2_f16c,
    flush_tier1_exact_surv_avx2_f16c,
    scan_leaf_cold_exact_avx2_f16c,
    "avx2,fma,f16c",
    cold_hrep_i8_pass_packed_f16c,
    query_tier2_bvh_avx2_f16c
);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_super_leaf_miss_cold(
    idx: &ExactSearchIndex,
    leaf_id: u32,
    borderline_mask: u8,
    theta: &[f64],
    q_hat: &[f64],
    q_f32: &[f32],
    q_l1: f32,
    q_i16: &[i16; 8],
    z_out: &mut [f64],
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) -> EvalResult {
    assert!(
        tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma,
        "eval_super_leaf_miss_cold requires active Avx2Fma tier"
    );
    if has_f16c_runtime() {
        // SAFETY: `tier >= Avx2Fma`, `CpuTier::active() >= Avx2Fma`, and `f16c` verified;
        // `p <= 16` and `super_tree` present.
        unsafe {
            eval_super_leaf_miss_cold_avx2_f16c(
                idx,
                leaf_id,
                borderline_mask,
                theta,
                q_hat,
                q_f32,
                q_l1,
                q_i16,
                z_out,
                ws,
            )
        }
    } else {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `p <= 16` and `super_tree` present.
        unsafe {
            eval_super_leaf_miss_cold_avx2_portable(
                idx,
                leaf_id,
                borderline_mask,
                theta,
                q_hat,
                q_f32,
                q_l1,
                q_i16,
                z_out,
                ws,
            )
        }
    }
}

/// Monolithic AVX2+FMA single-query entry (`p <= 16`, SuperTree active): zero `call`, zero
/// `vzeroupper`, zero `memcpy@PLT`, zero `ws` touch on primary Tier-1 Hot hits.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn eval_single_fast_avx2_entry(
    idx: &ExactSearchIndex,
    theta: &[f64],
    z_out: &mut [f64],
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) -> EvalResult {
    assert!(
        tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma,
        "eval_single_fast_avx2_entry requires active Avx2Fma tier"
    );
    let (n, p) = (idx.domain.n, idx.domain.p);
    let st = idx
        .super_tree
        .as_ref()
        .expect("eval_single_fast_avx2_entry requires SuperTree");
    assert!(
        (1..=16).contains(&p) && (!st.use_i16 || p <= 7) && theta.len() >= p && z_out.len() >= n,
        "eval_single_fast_avx2_entry precondition violated"
    );
    // SAFETY: `tier >= CpuTier::Avx2Fma` & `CpuTier::active() >= Avx2Fma` verified;
    // dimensions, slice bounds, `super_tree`, and `use_i16 => p <= 7` asserted above.
    unsafe { eval_single_fast_avx2(idx, theta, z_out, ws, tier) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_single_fast_avx2(
    idx: &ExactSearchIndex,
    theta: &[f64],
    z_out: &mut [f64],
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) -> EvalResult {
    let p = idx.domain.p;
    let mut q_hat = [0.0f64; 16];
    let mut q_f32 = [0.0f32; 16];
    let (ok, q_l1) = prep_query_domain_inline_avx2(idx, theta, &mut q_hat, &mut q_f32);
    if !ok {
        return EvalResult::miss();
    }

    let st = idx.super_tree.as_ref().unwrap_unchecked();
    let q128_saved = if st.use_i16 {
        prep_super_q_i16_avx2_vec(q_f32.as_ptr(), p)
    } else {
        _mm_setzero_si128()
    };
    let leaf_id: u32 = if st.root == u32::MAX {
        u32::MAX
    } else if (st.root & 0x8000_0000u32) != 0 {
        st.root & 0x7FFF_FFFFu32
    } else if st.use_i16 {
        let q256 = _mm256_broadcastsi128_si256(q128_saved);
        let nodes_ptr = st.nodes_i16.as_ptr();
        let mut cur = st.root as usize;
        loop {
            let sn = &*nodes_ptr.add(cur);
            let ch = supernode8_i16_eval_q256_avx2(sn.hp.as_ptr() as *const i16, q256);
            let meta = *sn.child_meta.get_unchecked(ch);
            if (meta & 0x80u8) != 0 {
                break sn.leaf_base + (meta & 0x7Fu8) as u32;
            }
            cur = (sn.internal_base + meta as u32) as usize;
        }
    } else {
        let stride = p + 1;
        let planes_ptr = st.f32_planes.as_ptr();
        let meta_ptr = st.f32_meta.as_ptr();
        let qf_slice = q_f32.get_unchecked(..p);
        let mut cur = st.root as usize;
        loop {
            let ch = supernode8_f32_eval_planes_avx2(planes_ptr.add(cur * stride), qf_slice);
            let m = &*meta_ptr.add(cur);
            let meta = *m.child_meta.get_unchecked(ch);
            if (meta & 0x80u8) != 0 {
                break m.leaf_base + (meta & 0x7Fu8) as u32;
            }
            cur = (m.internal_base + meta as u32) as usize;
        }
    };

    let mut bmask = 0u8;
    let qh_slice = q_hat.get_unchecked(..p);
    let qf_slice = q_f32.get_unchecked(..p);
    if leaf_id != u32::MAX {
        let (hit, bm) = check_leaf_primary_hot_avx2!(
            idx,
            st,
            leaf_id as usize,
            theta,
            qh_slice,
            qf_slice,
            q_l1,
            z_out
        );
        if let Some(r) = hit {
            return EvalResult::hit(r, IndexHitTier::Tier1Hot);
        }
        bmask = bm;
    }

    let mut q_i16 = [0i16; 8];
    if st.use_i16 {
        _mm_storeu_si128(q_i16.as_mut_ptr() as *mut __m128i, q128_saved);
    }
    eval_super_leaf_miss_cold(
        idx, leaf_id, bmask, theta, qh_slice, qf_slice, q_l1, &q_i16, z_out, ws, tier,
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct AmacSlot {
    q_idx: u32,
    id: u32,
    stage: u8, // 0=Empty, 1=Node, 2=Leaf, 3=Eval
    valid: u8,
    _pad: [u8; 2],
    q_l1: f32,
    q_i16: [i16; 8],
    q_f32: [f32; 16],
    q_hat: [f64; 16],
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Default for AmacSlot {
    fn default() -> Self {
        Self {
            q_idx: 0,
            id: u32::MAX,
            stage: 0,
            valid: 0,
            _pad: [0; 2],
            q_l1: 0.0,
            q_i16: [0; 8],
            q_f32: [0.0; 16],
            q_hat: [0.0; 16],
        }
    }
}

/// Guaranteed-inline AMAC slot loader (eliminates `vzeroupper + call amac_load_slot_avx2` on every query!).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! amac_load_slot_inline_avx2 {
    ($idx:expr, $st:expr, $thetas:expr, $n_queries:expr, $p:expr, $use_i16:expr, $stride_f32:expr, $s:expr, $next_i:expr, $active:expr) => {{
        if $next_i >= $n_queries {
            $s.stage = 0;
        } else {
            let q = $next_i;
            $next_i += 1;
            $active += 1;
            $s.q_idx = q as u32;
            let th = $thetas.get_unchecked(q * $p..(q + 1) * $p);
            let (ok, q_l1) = prep_query_domain_inline_avx2($idx, th, &mut $s.q_hat, &mut $s.q_f32);
            if !ok {
                $s.valid = 0;
                $s.id = u32::MAX;
                $s.stage = 3;
            } else {
                $s.valid = 1;
                $s.q_l1 = q_l1;
                if $use_i16 {
                    let q128 = prep_super_q_i16_avx2_vec($s.q_f32.as_ptr(), $p);
                    _mm_storeu_si128($s.q_i16.as_mut_ptr() as *mut __m128i, q128);
                }
                if $st.root == u32::MAX {
                    $s.id = u32::MAX;
                    $s.stage = 3;
                } else if ($st.root & 0x8000_0000u32) != 0 {
                    let lid = $st.root & 0x7FFF_FFFFu32;
                    $s.id = lid;
                    $s.stage = 2;
                    _mm_prefetch(
                        $st.leaves8.as_ptr().add(lid as usize) as *const i8,
                        _MM_HINT_T0,
                    );
                } else {
                    let nid = $st.root;
                    $s.id = nid;
                    $s.stage = 1;
                    if $use_i16 {
                        let ptr = $st.nodes_i16.as_ptr().add(nid as usize) as *const i8;
                        _mm_prefetch(ptr, _MM_HINT_T0);
                        _mm_prefetch(ptr.add(64), _MM_HINT_T0);
                    } else {
                        let ptr =
                            $st.f32_planes.as_ptr().add((nid as usize) * $stride_f32) as *const i8;
                        _mm_prefetch(ptr, _MM_HINT_T0);
                        if $stride_f32 > 2 {
                            _mm_prefetch(ptr.add(64), _MM_HINT_T0);
                        }
                        _mm_prefetch(
                            $st.f32_meta.as_ptr().add(nid as usize) as *const i8,
                            _MM_HINT_T0,
                        );
                    }
                }
            }
        }
    }};
}

/// Monolithic AVX2+FMA 12-way AMAC batched evaluation (`p <= 16`, SuperTree active):
/// zero `call`, zero `vzeroupper`, zero `memcpy@PLT` on Tier-1 Hot hits!
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn eval_batch_amac12_avx2_entry(
    idx: &ExactSearchIndex,
    thetas: &[f64],
    z_all: &mut [f64],
    reg_out: Option<&mut [u32]>,
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) {
    assert!(
        tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma,
        "eval_batch_amac12_avx2_entry requires active Avx2Fma tier"
    );
    let (n, p) = (idx.domain.n, idx.domain.p);
    let st = idx
        .super_tree
        .as_ref()
        .expect("eval_batch_amac12_avx2_entry requires SuperTree");
    assert!(
        (1..=16).contains(&p) && (!st.use_i16 || p <= 7),
        "eval_batch_amac12_avx2_entry dimension precondition violated"
    );
    let n_queries = thetas.len() / p;
    let req_thetas = n_queries
        .checked_mul(p)
        .expect("eval_batch_amac12_avx2_entry thetas overflow");
    let req_z = n_queries
        .checked_mul(n)
        .expect("eval_batch_amac12_avx2_entry z_all overflow");
    assert!(
        n_queries <= u32::MAX as usize && thetas.len() == req_thetas && z_all.len() >= req_z,
        "eval_batch_amac12_avx2_entry slice precondition violated"
    );
    if let Some(ro) = reg_out.as_deref() {
        assert!(ro.len() >= n_queries);
    }
    // SAFETY: `tier >= CpuTier::Avx2Fma` & `CpuTier::active() >= Avx2Fma` verified;
    // slice bounds, `n_queries <= u32::MAX`, `super_tree`, and `use_i16 => p <= 7` asserted above.
    unsafe { eval_batch_amac12_avx2(idx, thetas, z_all, reg_out, ws, tier) }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_batch_amac12_avx2(
    idx: &ExactSearchIndex,
    thetas: &[f64],
    z_all: &mut [f64],
    mut reg_out: Option<&mut [u32]>,
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) {
    const W: usize = 12;
    let (n, p) = (idx.domain.n, idx.domain.p);
    let n_queries = thetas.len() / p;
    let st = idx.super_tree.as_ref().unwrap_unchecked();
    let use_i16 = st.use_i16;
    let stride_f32 = p + 1;

    let mut slots = [AmacSlot::default(); W];
    let mut next_i = 0usize;
    let mut active = 0usize;

    for slot in &mut slots {
        amac_load_slot_inline_avx2!(
            idx, st, thetas, n_queries, p, use_i16, stride_f32, slot, next_i, active
        );
    }

    while active > 0 {
        for slot in &mut slots {
            let stg = slot.stage;
            if stg == 1 {
                let nid = slot.id as usize;
                let (is_leaf, nxt) = if use_i16 {
                    let q128 = _mm_loadu_si128(slot.q_i16.as_ptr() as *const __m128i);
                    let q256 = _mm256_broadcastsi128_si256(q128);
                    let sn = &*st.nodes_i16.as_ptr().add(nid);
                    let ch = supernode8_i16_eval_q256_avx2(sn.hp.as_ptr() as *const i16, q256);
                    let meta = *sn.child_meta.get_unchecked(ch);
                    if (meta & 0x80u8) != 0 {
                        (true, sn.leaf_base + (meta & 0x7Fu8) as u32)
                    } else {
                        (false, sn.internal_base + meta as u32)
                    }
                } else {
                    let ch = supernode8_f32_eval_planes_avx2(
                        st.f32_planes.as_ptr().add(nid * stride_f32),
                        slot.q_f32.get_unchecked(..p),
                    );
                    let m = &*st.f32_meta.as_ptr().add(nid);
                    let meta = *m.child_meta.get_unchecked(ch);
                    if (meta & 0x80u8) != 0 {
                        (true, m.leaf_base + (meta & 0x7Fu8) as u32)
                    } else {
                        (false, m.internal_base + meta as u32)
                    }
                };
                slot.id = nxt;
                if is_leaf {
                    slot.stage = 2;
                    _mm_prefetch(
                        st.leaves8.as_ptr().add(nxt as usize) as *const i8,
                        _MM_HINT_T0,
                    );
                } else if use_i16 {
                    let ptr = st.nodes_i16.as_ptr().add(nxt as usize) as *const i8;
                    _mm_prefetch(ptr, _MM_HINT_T0);
                    _mm_prefetch(ptr.add(64), _MM_HINT_T0);
                } else {
                    let ptr = st.f32_planes.as_ptr().add((nxt as usize) * stride_f32) as *const i8;
                    _mm_prefetch(ptr, _MM_HINT_T0);
                    if stride_f32 > 2 {
                        _mm_prefetch(ptr.add(64), _MM_HINT_T0);
                    }
                    _mm_prefetch(
                        st.f32_meta.as_ptr().add(nxt as usize) as *const i8,
                        _MM_HINT_T0,
                    );
                }
            } else if stg == 2 {
                let cands = &st.leaves8.get_unchecked(slot.id as usize).cand;
                let c0 = *cands.get_unchecked(0);
                if c0 != u32::MAX && (c0 & 0x8000_0000u32) == 0 {
                    prefetch_hot_hrep_inline(&idx.hot, c0 as usize);
                    prefetch_hot_law_inline(&idx.hot, c0 as usize);
                    let c1 = *cands.get_unchecked(1);
                    if c1 != u32::MAX && (c1 & 0x8000_0000u32) == 0 {
                        prefetch_hot_hrep_inline(&idx.hot, c1 as usize);
                    }
                }
                slot.stage = 3;
            } else if stg == 3 {
                let q = slot.q_idx as usize;
                let res_reg: u32 = if slot.valid != 0 {
                    let th = thetas.get_unchecked(q * p..(q + 1) * p);
                    let z_slice = z_all.get_unchecked_mut(q * n..(q + 1) * n);
                    let qh_slice = slot.q_hat.get_unchecked(..p);
                    let qf_slice = slot.q_f32.get_unchecked(..p);
                    let mut bmask = 0u8;
                    let mut found: Option<usize> = None;
                    if slot.id != u32::MAX {
                        let (hit, bm) = check_leaf_primary_hot_avx2!(
                            idx,
                            st,
                            slot.id as usize,
                            th,
                            qh_slice,
                            qf_slice,
                            slot.q_l1,
                            z_slice
                        );
                        found = hit;
                        bmask = bm;
                    }
                    if let Some(r) = found {
                        r as u32
                    } else {
                        let res = eval_super_leaf_miss_cold(
                            idx,
                            slot.id,
                            bmask,
                            th,
                            qh_slice,
                            qf_slice,
                            slot.q_l1,
                            &slot.q_i16,
                            z_slice,
                            ws,
                            tier,
                        );
                        match res.region_idx {
                            Some(r) => r as u32,
                            None => {
                                z_slice.fill(0.0);
                                u32::MAX
                            }
                        }
                    }
                } else {
                    z_all.get_unchecked_mut(q * n..(q + 1) * n).fill(0.0);
                    u32::MAX
                };
                if let Some(ro) = reg_out.as_deref_mut() {
                    *ro.get_unchecked_mut(q) = res_reg;
                }
                active -= 1;
                amac_load_slot_inline_avx2!(
                    idx, st, thetas, n_queries, p, use_i16, stride_f32, slot, next_i, active
                );
            }
        }
    }
}

/// Fused Tier-2 `KdopBvh` + `ParetoHotAtlas` + `ColdHrepI8` AVX2+FMA(+F16C) query entry.
/// Eliminates the `4 KiB` heap + `1.6 KiB` scratch `memset` (`MaybeUninit`) and per-node/leaf `vzeroupper`s.
#[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) fn query_tier2_bvh_avx2_entry(
    idx: &ExactSearchIndex,
    theta: &[f64],
    z_out: &mut [f64],
    ws: &mut IndexWorkspace,
    tier: CpuTier,
) -> EvalResult {
    let mut qstate = QueryVerifyState::new();
    query_tier2_bvh_avx2_entry_with_state(idx, theta, z_out, ws, &mut qstate, false, tier)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) fn query_tier2_bvh_avx2_entry_with_state(
    idx: &ExactSearchIndex,
    theta: &[f64],
    z_out: &mut [f64],
    ws: &mut IndexWorkspace,
    qstate: &mut QueryVerifyState,
    use_t1_rejected: bool,
    tier: CpuTier,
) -> EvalResult {
    assert!(
        tier >= CpuTier::Avx2Fma && CpuTier::active() >= CpuTier::Avx2Fma,
        "query_tier2_bvh_avx2_entry requires active Avx2Fma tier"
    );
    let (n, p) = (idx.domain.n, idx.domain.p);
    assert!(
        p >= 1
            && theta.len() >= p
            && z_out.len() >= n
            && ws.q_hat.len() >= p
            && ws.q_f32.len() >= p,
        "query_tier2_bvh_avx2_entry precondition violated"
    );
    let Some(bvh) = idx.bvh.as_ref() else {
        if qstate.best_reg != u32::MAX
            && qstate.best_kkt <= crate::index::preprocess::INDEX_KKT_CERT_TOL
        {
            z_out[..n].copy_from_slice(&ws.best_z[..n]);
            return EvalResult::hit(qstate.best_reg as usize, IndexHitTier::Tier1ColdOrNeighbor);
        }
        return EvalResult::miss();
    };
    if bvh.root == EMPTY_CHILD || p > 64 {
        return idx.query_tier2_bvh_scalar_fallback_with_state(
            theta,
            z_out,
            ws,
            qstate,
            use_t1_rejected,
            tier,
        );
    }
    if ws.q_hat[..p].iter().any(|v| !v.is_finite()) || ws.q_f32[..p].iter().any(|v| !v.is_finite())
    {
        return EvalResult::miss();
    }
    if tier >= CpuTier::Avx2Fma && has_f16c_runtime() {
        // SAFETY: `tier >= Avx2Fma`, `CpuTier::active() >= Avx2Fma`, and `f16c` verified;
        // `1 <= p <= 64`, `bvh` present, and all slice/workspace preconditions asserted above.
        unsafe { query_tier2_bvh_avx2_f16c(idx, theta, z_out, ws, qstate, use_t1_rejected) }
    } else {
        // SAFETY: `tier >= Avx2Fma` and `CpuTier::active() >= Avx2Fma` verified;
        // `1 <= p <= 64`, `bvh` present, and all slice/workspace preconditions asserted above.
        unsafe { query_tier2_bvh_avx2_portable(idx, theta, z_out, ws, qstate, use_t1_rejected) }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bvh_heap_sift_up_avx2(ptr: *mut u64, mut i: usize) {
    let val = *ptr.add(i);
    while i > 0 {
        let p = (i - 1) >> 2;
        let pv = *ptr.add(p);
        if val <= pv {
            break;
        }
        *ptr.add(i) = pv;
        i = p;
    }
    *ptr.add(i) = val;
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bvh_heap_sift_down_avx2(ptr: *mut u64, n: usize, mut i: usize) {
    let val = *ptr.add(i);
    loop {
        let c = (i << 2) + 1;
        if c >= n {
            break;
        }
        let mut best_c = c;
        let mut best_v = *ptr.add(c);
        if c + 3 < n {
            let v1 = *ptr.add(c + 1);
            if v1 > best_v {
                best_v = v1;
                best_c = c + 1;
            }
            let v2 = *ptr.add(c + 2);
            if v2 > best_v {
                best_v = v2;
                best_c = c + 2;
            }
            let v3 = *ptr.add(c + 3);
            if v3 > best_v {
                best_v = v3;
                best_c = c + 3;
            }
        } else {
            let mut k = c + 1;
            while k < n {
                let vk = *ptr.add(k);
                if vk > best_v {
                    best_v = vk;
                    best_c = k;
                }
                k += 1;
            }
        }
        if val >= best_v {
            break;
        }
        *ptr.add(i) = best_v;
        i = best_c;
    }
    *ptr.add(i) = val;
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! impl_query_tier2_bvh_avx2 {
    ($fn_name:ident, $target:literal, $cold_fn:ident) => {
        #[inline(never)]
        #[target_feature(enable = $target)]
        unsafe fn $fn_name(
            idx: &ExactSearchIndex,
            theta: &[f64],
            z_out: &mut [f64],
            ws: &mut IndexWorkspace,
            qstate: &mut QueryVerifyState,
            use_t1_rejected: bool,
        ) -> EvalResult {
            let bvh = idx.bvh.as_ref().unwrap_unchecked();
            let p = idx.domain.p;
            let mut q_hat = [0.0f64; 64];
            let mut q_f32 = [0.0f32; 64];
            let mut q_l1 = 0.0f32;
            let mut q_l1_f64 = 0.0f64;
            for j in 0..p {
                let qh = *ws.q_hat.get_unchecked(j);
                let qf = *ws.q_f32.get_unchecked(j);
                *q_hat.get_unchecked_mut(j) = qh;
                *q_f32.get_unchecked_mut(j) = qf;
                q_l1 += qf.abs();
                q_l1_f64 += qh.abs();
            }
            if !q_l1.is_finite() || !q_l1_f64.is_finite() {
                if qstate.best_reg != u32::MAX
                    && qstate.best_kkt <= crate::index::preprocess::INDEX_KKT_CERT_TOL
                {
                    z_out[..idx.domain.n].copy_from_slice(&ws.best_z[..idx.domain.n]);
                    return EvalResult::hit(qstate.best_reg as usize, IndexHitTier::Tier2Bvh);
                }
                return EvalResult::miss();
            }

            let mut y64 = [0.0f64; MAX_KDOP_K];
            let mut qy = [0i16; MAX_KDOP_K];
            kdop_root_project_f64_avx2(&q_hat[..p], &bvh.d_t_f64, bvh.kp, &mut y64[..bvh.kp]);
            let need_i16 =
                bvh.qmode == BvhQuant::I16 || bvh.leaf_filter == BvhLeafFilter::I16Global;
            if need_i16 {
                kdop_quantize_y64_i16_avx2(
                    &y64[..bvh.kp],
                    &bvh.global_lo_pad,
                    &bvh.q_scale_pad,
                    bvh.kp,
                    &mut qy[..bvh.kp],
                );
            }

            // Uninitialized 512-entry 4-ary Max-Heap (zero `4 KiB` `memset`!) + seamless `Vec<u64>` spill.
            let mut heap_buf: [MaybeUninit<u64>; 512] = MaybeUninit::uninit().assume_init();
            let mut heap_spill: Vec<u64> = Vec::new();
            let mut heap_len = 1usize;
            let mut heap_spilled = false;
            heap_buf[0].write(bvh.root as u64);

            let mut hit_ch = [0u32; BVH_FANOUT];
            let mut hit_pen = [0i32; BVH_FANOUT];
            let mut pass_reg = [0u32; 64];
            let mut pass_li = [0u32; 64];
            let mut pass_pen = [0i32; 64];

            let mut best_kkt = qstate.best_kkt;
            let mut best_reg = qstate.best_reg;

            let (l3_acc, l3_rej) = l3_eps_accept_reject(p, q_l1, idx.hot.tol);
            let kp = bvh.kp;
            let lkp = bvh.leaf_kp;
            let stride = bvh.node_stride_bytes;
            let nlines = ((stride + 63) >> 6).min(6);
            let order_pen = bvh.order_penetration;
            let use_best_first = order_pen && bvh.qmode == BvhQuant::I16 && bvh.order_mode == 2;
            let has_local_slabs = bvh.has_local_slabs();
            let slab_node_bytes = if has_local_slabs {
                bvh.local_slab_dirs
                    .saturating_mul(bvh.local_slab_stride_bytes)
            } else {
                0
            };
            let slab_nlines = ((slab_node_bytes + 63) >> 6).min(4);
            let mut seq = 0u32;
            let mut dq_cold = [0.0f32; 64];
            let mut defer_reg = [0u32; 64];
            let mut defer_viol = [0.0f64; 64];
            let mut n_defer = 0usize;
            let mut leaves_scanned = 0usize;
            let mut t2_rej: [MaybeUninit<u32>; 64] = MaybeUninit::uninit().assume_init();
            let mut t2_n_rej = 0usize;

            let exact_enabled = idx.exact_cold_f64.enabled;
            let mut surv_reg: [MaybeUninit<u32>; 64] = MaybeUninit::uninit().assume_init();
            let mut surv_cmv: [MaybeUninit<f32>; 64] = MaybeUninit::uninit().assume_init();
            let mut surv_off: [MaybeUninit<u32>; 64] = MaybeUninit::uninit().assume_init();
            let mut surv_cnt: [MaybeUninit<u16>; 64] = MaybeUninit::uninit().assume_init();
            let mut immed_reg: [MaybeUninit<u32>; 64] = MaybeUninit::uninit().assume_init();
            let mut immed_key: [MaybeUninit<f64>; 64] = MaybeUninit::uninit().assume_init();

            while (!heap_spilled && heap_len > 0) || (heap_spilled && !heap_spill.is_empty()) {
                let u_key = if !heap_spilled {
                    let base = heap_buf.as_mut_ptr() as *mut u64;
                    let top = *base;
                    heap_len -= 1;
                    if heap_len > 0 {
                        *base = *base.add(heap_len);
                        bvh_heap_sift_down_avx2(base, heap_len, 0);
                    }
                    top
                } else {
                    let top = *heap_spill.get_unchecked(0);
                    let last = heap_spill.pop().unwrap_unchecked();
                    if !heap_spill.is_empty() {
                        *heap_spill.get_unchecked_mut(0) = last;
                        let n_sp = heap_spill.len();
                        bvh_heap_sift_down_avx2(heap_spill.as_mut_ptr(), n_sp, 0);
                    }
                    top
                };
                let u = u_key as u32;

                // Prefetch new heap top while processing current node/leaf.
                let nxt_opt = if !heap_spilled {
                    if heap_len > 0 {
                        Some((*(heap_buf.as_ptr() as *const u64)) as u32)
                    } else {
                        None
                    }
                } else if !heap_spill.is_empty() {
                    Some((*heap_spill.get_unchecked(0)) as u32)
                } else {
                    None
                };
                if let Some(nxt) = nxt_opt {
                    if is_leaf_handle(nxt) {
                        match bvh.leaf_filter {
                            BvhLeafFilter::U8Local => {
                                let lm = *bvh.leaf_meta.get_unchecked(decode_leaf_id(nxt) as usize);
                                if (lm.plo_off as usize) < bvh.leaf_plo_pinv.len() {
                                    _mm_prefetch(
                                        bvh.leaf_plo_pinv.as_ptr().add(lm.plo_off as usize)
                                            as *const i8,
                                        _MM_HINT_T0,
                                    );
                                }
                                let byte_off = (lm.start as usize) * 2 * lkp;
                                let total_bytes = bvh.leaf_u8_bounds.len();
                                if byte_off < total_bytes {
                                    let rem_bytes = total_bytes - byte_off;
                                    let lp =
                                        (bvh.leaf_u8_bounds.as_ptr() as *const i8).add(byte_off);
                                    _mm_prefetch(lp, _MM_HINT_T0);
                                    if rem_bytes > 64 {
                                        _mm_prefetch(lp.add(64), _MM_HINT_T0);
                                    }
                                }
                            }
                            BvhLeafFilter::I16Global => {
                                let st = leaf_start_direct(nxt) as usize;
                                let byte_off = st * 2 * lkp * 2;
                                let total_bytes = bvh.leaf_i16_bounds.len() * 2;
                                if byte_off < total_bytes {
                                    let rem_bytes = total_bytes - byte_off;
                                    let lp =
                                        (bvh.leaf_i16_bounds.as_ptr() as *const i8).add(byte_off);
                                    _mm_prefetch(lp, _MM_HINT_T0);
                                    if rem_bytes > 64 {
                                        _mm_prefetch(lp.add(64), _MM_HINT_T0);
                                    }
                                    if rem_bytes > 128 {
                                        _mm_prefetch(lp.add(128), _MM_HINT_T0);
                                    }
                                }
                            }
                            BvhLeafFilter::None => {}
                        }
                    } else {
                        let base_p =
                            bvh.node_buf.as_ptr().add((nxt as usize) * stride) as *const i8;
                        for ln in 0..nlines {
                            _mm_prefetch(base_p.add(ln * 64), _MM_HINT_T0);
                        }
                        if has_local_slabs && (nxt as usize) < bvh.local_slab_node_idx.len() {
                            let slab_slot = *bvh.local_slab_node_idx.get_unchecked(nxt as usize);
                            if slab_slot != u32::MAX {
                                let s_off = (slab_slot as usize).saturating_mul(slab_node_bytes);
                                let s_tot = bvh.local_slabs.len();
                                if s_off < s_tot {
                                    let s_rem = s_tot - s_off;
                                    let sp = bvh.local_slabs.as_ptr().add(s_off) as *const i8;
                                    _mm_prefetch(sp, _MM_HINT_T0);
                                    if slab_nlines > 1 && s_rem > 64 {
                                        _mm_prefetch(sp.add(64), _MM_HINT_T0);
                                    }
                                    if slab_nlines > 2 && s_rem > 128 {
                                        _mm_prefetch(sp.add(128), _MM_HINT_T0);
                                    }
                                    if slab_nlines > 3 && s_rem > 192 {
                                        _mm_prefetch(sp.add(192), _MM_HINT_T0);
                                    }
                                }
                            }
                        }
                    }
                }

                if is_leaf_handle(u) {
                    let npass = match bvh.leaf_filter {
                        BvhLeafFilter::U8Local => {
                            let lm = *bvh.leaf_meta.get_unchecked(decode_leaf_id(u) as usize);
                            let pp = bvh.leaf_plo_pinv.as_ptr().add(lm.plo_off as usize);
                            kdop_filter_leaf_u8_avx2(
                                bvh.leaf_u8_bounds.as_ptr(),
                                bvh.leaf_orig_reg.as_ptr(),
                                pp,
                                pp.add(lkp),
                                lm.start as usize,
                                lm.count as usize,
                                y64.as_ptr(),
                                lkp,
                                order_pen,
                                &mut pass_reg,
                                &mut pass_li,
                                &mut pass_pen,
                            )
                        }
                        BvhLeafFilter::I16Global => kdop_filter_leaf_i16_avx2(
                            bvh.leaf_i16_bounds.as_ptr(),
                            bvh.leaf_orig_reg.as_ptr(),
                            leaf_start_direct(u) as usize,
                            leaf_count_direct(u) as usize,
                            qy.as_ptr(),
                            lkp,
                            order_pen,
                            &mut pass_reg,
                            &mut pass_li,
                            &mut pass_pen,
                        ),
                        BvhLeafFilter::None => {
                            let st = leaf_start_direct(u) as usize;
                            let cnt = leaf_count_direct(u) as usize;
                            for i in 0..cnt {
                                *pass_reg.get_unchecked_mut(i) =
                                    *bvh.leaf_orig_reg.get_unchecked(st + i);
                                *pass_li.get_unchecked_mut(i) = (st + i) as u32;
                            }
                            cnt
                        }
                    };

                    if order_pen && npass > 1 && bvh.leaf_filter != BvhLeafFilter::None {
                        for i in 1..npass {
                            let rv = *pass_reg.get_unchecked(i);
                            let lv = *pass_li.get_unchecked(i);
                            let pv = *pass_pen.get_unchecked(i);
                            let mut j = i;
                            while j > 0 && *pass_pen.get_unchecked(j - 1) < pv {
                                *pass_reg.get_unchecked_mut(j) = *pass_reg.get_unchecked(j - 1);
                                *pass_li.get_unchecked_mut(j) = *pass_li.get_unchecked(j - 1);
                                *pass_pen.get_unchecked_mut(j) = *pass_pen.get_unchecked(j - 1);
                                j -= 1;
                            }
                            *pass_reg.get_unchecked_mut(j) = rv;
                            *pass_li.get_unchecked_mut(j) = lv;
                            *pass_pen.get_unchecked_mut(j) = pv;
                        }
                    }

                    if npass == 0 {
                        continue;
                    }
                    leaves_scanned += 1;

                    let mut cached_cid = u32::MAX;
                    let mut err_a = 0.0f32;
                    let cold_meta = idx.cold_i8.reg_meta.as_ptr();

                    if exact_enabled {
                        // Stage 1: batch HotAtlas + ColdHrepI8 screening across leaf items while
                        // prefetching `ExactColdHrepF64` metadata (`reg_cnt`/`reg_off`) for survivors.
                        let exact = &idx.exact_cold_f64;
                        let ex_rcnt = exact.reg_cnt.as_ptr();
                        let ex_roff = exact.reg_off.as_ptr();
                        let ex_rcnt_len = exact.reg_cnt.len();
                        let ex_roff_len = exact.reg_off.len();
                        let mut nsurv = 0usize;

                        for i in 0..npass {
                            let r_u32 = *pass_reg.get_unchecked(i);
                            if use_t1_rejected {
                                if ws.t1_rejected.contains(r_u32) {
                                    continue;
                                }
                            } else if t2_n_rej > 0 {
                                let mut skip = false;
                                for ri in 0..t2_n_rej {
                                    if t2_rej.get_unchecked(ri).assume_init() == r_u32 {
                                        skip = true;
                                        break;
                                    }
                                }
                                if skip {
                                    continue;
                                }
                            }
                            let r = r_u32 as usize;
                            if i + 2 < npass {
                                _mm_prefetch(
                                    cold_meta.add(*pass_reg.get_unchecked(i + 2) as usize)
                                        as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            if i + 1 < npass {
                                let nm = *cold_meta.add(*pass_reg.get_unchecked(i + 1) as usize);
                                if (nm & 0x8000_0000u32) != 0 {
                                    prefetch_hot_hrep_inline(
                                        &idx.hot,
                                        (nm & 0x7FFF_FFFFu32) as usize,
                                    );
                                } else if idx.cold_i8.enabled && (nm & 15u32) != 0 {
                                    let b0 = (nm >> 4) as usize;
                                    let bp =
                                        idx.cold_i8.blocks.as_ptr().add(b0 * idx.cold_i8.blk_bytes);
                                    _mm_prefetch(bp as *const i8, _MM_HINT_T0);
                                }
                            }

                            let mval = *cold_meta.add(r);
                            let mut cold_mv = -1.0f32;
                            if (mval & 0x8000_0000u32) != 0 {
                                let hslot = (mval & 0x7FFF_FFFFu32) as usize;
                                let sc = if p <= 16 {
                                    screen_hot_slot_inline_avx2(
                                        &idx.hot,
                                        hslot,
                                        &q_hat[..p],
                                        &q_f32[..p],
                                        q_l1,
                                        l3_acc,
                                        l3_rej,
                                    )
                                } else {
                                    idx.hot.screen_hrep_3state(
                                        hslot,
                                        &q_hat[..p],
                                        &q_f32[..p],
                                        CpuTier::Avx2Fma,
                                    )
                                };
                                if sc == 1 {
                                    eval_hot_law_inline_avx2(&idx.hot, hslot, theta, z_out);
                                    return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                                }
                                if sc == 0 {
                                    continue;
                                }
                            } else if idx.cold_i8.enabled {
                                let nb = (mval & 15u32) as usize;
                                if nb != 0 {
                                    let cid = *pass_li.get_unchecked(i) >> idx.cold_i8.chunk_shift;
                                    if cid != cached_cid {
                                        cached_cid = cid;
                                        let cc = idx
                                            .cold_i8
                                            .chunk_centers
                                            .as_ptr()
                                            .add((cid as usize) * p);
                                        let inv127 = 1.0f32 / 127.0f32;
                                        let mut dq_l1 = 0.0f32;
                                        for j in 0..p {
                                            let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                            dq_l1 += d.abs();
                                            *dq_cold.get_unchecked_mut(j) = d * inv127;
                                        }
                                        err_a = cold_i8_err_a(p, dq_l1, q_l1, idx.cold_i8.tol);
                                    }
                                    let b0 = (mval >> 4) as usize;
                                    cold_mv = $cold_fn(
                                        idx.cold_i8.blocks.as_ptr().add(b0 * idx.cold_i8.blk_bytes),
                                        nb,
                                        &dq_cold[..p],
                                        err_a,
                                    );
                                    if !(cold_mv < f32::INFINITY) {
                                        continue;
                                    }
                                }
                            }

                            surv_reg.get_unchecked_mut(nsurv).write(r_u32);
                            surv_cmv.get_unchecked_mut(nsurv).write(cold_mv);
                            nsurv += 1;
                            if r < ex_rcnt_len && r < ex_roff_len {
                                _mm_prefetch(ex_rcnt.add(r) as *const i8, _MM_HINT_T0);
                                _mm_prefetch(ex_roff.add(r) as *const i8, _MM_HINT_T0);
                            }
                        }

                        if nsurv > 0 {
                            // Stage 2a: parallel batch prefetch of `facet_ids` and top two tightest
                            // planes `planes[pid0]` + `planes[pid1]` across all survivors.
                            if nsurv > 1 {
                                let ex_fids = exact.facet_ids.as_ptr();
                                let ex_fids_len = exact.facet_ids.len();
                                let ex_planes = exact.planes.as_ptr();
                                let ex_planes_len = exact.planes.len();
                                let ex_stride = p + 1;
                                for k in 0..nsurv {
                                    let r = surv_reg.get_unchecked(k).assume_init() as usize;
                                    if r < ex_rcnt_len && r < ex_roff_len {
                                        let cnt = *ex_rcnt.add(r);
                                        let off = *ex_roff.add(r);
                                        surv_cnt.get_unchecked_mut(k).write(cnt);
                                        surv_off.get_unchecked_mut(k).write(off);
                                        if cnt > 0 && (off as usize) < ex_fids_len {
                                            _mm_prefetch(
                                                ex_fids.add(off as usize) as *const i8,
                                                _MM_HINT_T0,
                                            );
                                        }
                                    } else {
                                        surv_cnt.get_unchecked_mut(k).write(0);
                                        surv_off.get_unchecked_mut(k).write(0);
                                    }
                                }
                                for k in 0..nsurv {
                                    let cnt = surv_cnt.get_unchecked(k).assume_init() as usize;
                                    if cnt > 0 {
                                        let off = surv_off.get_unchecked(k).assume_init() as usize;
                                        if off < ex_fids_len {
                                            let pid0 =
                                                (*ex_fids.add(off) & 0x7FFF_FFFFu32) as usize;
                                            let p_off0 = pid0.saturating_mul(ex_stride);
                                            if p_off0 < ex_planes_len {
                                                _mm_prefetch(
                                                    ex_planes.add(p_off0) as *const i8,
                                                    _MM_HINT_T0,
                                                );
                                            }
                                        }
                                        if cnt > 1 && off.saturating_add(1) < ex_fids_len {
                                            let pid1 =
                                                (*ex_fids.add(off + 1) & 0x7FFF_FFFFu32) as usize;
                                            let p_off1 = pid1.saturating_mul(ex_stride);
                                            if p_off1 < ex_planes_len {
                                                _mm_prefetch(
                                                    ex_planes.add(p_off1) as *const i8,
                                                    _MM_HINT_T0,
                                                );
                                            }
                                        }
                                    }
                                }
                            }

                            // Stage 2b: exact `f64` margin check, collecting immediate survivors and
                            // verifying in ascending `em` order (deepest interior point FIRST!).
                            let mut n_immed = 0usize;
                            for k in 0..nsurv {
                                let r = surv_reg.get_unchecked(k).assume_init() as usize;
                                let cold_mv = surv_cmv.get_unchecked(k).assume_init();
                                let em = exact.margin_region(r, &q_hat[..p], q_l1_f64);
                                if em == f64::INFINITY {
                                    continue;
                                }
                                if em > EXACT_IMMED_EPS && n_defer < 64 {
                                    *defer_reg.get_unchecked_mut(n_defer) = r as u32;
                                    *defer_viol.get_unchecked_mut(n_defer) = em;
                                    n_defer += 1;
                                    continue;
                                }
                                if em == f64::NEG_INFINITY && cold_mv > 0.0 && n_defer < 64 {
                                    *defer_reg.get_unchecked_mut(n_defer) = r as u32;
                                    *defer_viol.get_unchecked_mut(n_defer) = (cold_mv as f64) + 1.0;
                                    n_defer += 1;
                                    continue;
                                }
                                let sort_key = if em == f64::NEG_INFINITY {
                                    if cold_mv > 0.0 {
                                        (cold_mv as f64) + 1.0
                                    } else {
                                        EXACT_IMMED_EPS
                                    }
                                } else if em.is_nan() {
                                    f64::MAX
                                } else {
                                    em
                                };
                                if n_immed < 64 {
                                    immed_reg.get_unchecked_mut(n_immed).write(r as u32);
                                    immed_key.get_unchecked_mut(n_immed).write(sort_key);
                                    n_immed += 1;
                                } else if idx.verify_exact_candidate(
                                    r,
                                    theta,
                                    z_out,
                                    ws,
                                    qstate,
                                    Some(&mut best_kkt),
                                    Some(&mut best_reg),
                                    true,
                                    CpuTier::Avx2Fma,
                                ) {
                                    return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                                }
                            }

                            if n_immed > 1 {
                                for i in 1..n_immed {
                                    let vr = immed_reg.get_unchecked(i).assume_init();
                                    let vk = immed_key.get_unchecked(i).assume_init();
                                    let mut j = i;
                                    while j > 0 && immed_key.get_unchecked(j - 1).assume_init() > vk
                                    {
                                        let pr = immed_reg.get_unchecked(j - 1).assume_init();
                                        let pk = immed_key.get_unchecked(j - 1).assume_init();
                                        immed_reg.get_unchecked_mut(j).write(pr);
                                        immed_key.get_unchecked_mut(j).write(pk);
                                        j -= 1;
                                    }
                                    immed_reg.get_unchecked_mut(j).write(vr);
                                    immed_key.get_unchecked_mut(j).write(vk);
                                }
                            }
                            for i in 0..n_immed {
                                let r = immed_reg.get_unchecked(i).assume_init() as usize;
                                if idx.verify_exact_candidate(
                                    r,
                                    theta,
                                    z_out,
                                    ws,
                                    qstate,
                                    Some(&mut best_kkt),
                                    Some(&mut best_reg),
                                    true,
                                    CpuTier::Avx2Fma,
                                ) {
                                    return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                                }
                            }
                        }
                    } else {
                        for i in 0..npass {
                            let r_u32 = *pass_reg.get_unchecked(i);
                            if use_t1_rejected {
                                if ws.t1_rejected.contains(r_u32) {
                                    continue;
                                }
                            } else if t2_n_rej > 0 {
                                let mut skip = false;
                                for ri in 0..t2_n_rej {
                                    if t2_rej.get_unchecked(ri).assume_init() == r_u32 {
                                        skip = true;
                                        break;
                                    }
                                }
                                if skip {
                                    continue;
                                }
                            }
                            let r = r_u32 as usize;
                            if i + 2 < npass {
                                _mm_prefetch(
                                    cold_meta.add(*pass_reg.get_unchecked(i + 2) as usize)
                                        as *const i8,
                                    _MM_HINT_T0,
                                );
                            }
                            if i + 1 < npass {
                                let nm = *cold_meta.add(*pass_reg.get_unchecked(i + 1) as usize);
                                if (nm & 0x8000_0000u32) != 0 {
                                    prefetch_hot_hrep_inline(
                                        &idx.hot,
                                        (nm & 0x7FFF_FFFFu32) as usize,
                                    );
                                } else if idx.cold_i8.enabled && (nm & 15u32) != 0 {
                                    let b0 = (nm >> 4) as usize;
                                    let bp =
                                        idx.cold_i8.blocks.as_ptr().add(b0 * idx.cold_i8.blk_bytes);
                                    _mm_prefetch(bp as *const i8, _MM_HINT_T0);
                                }
                            }

                            let mval = *cold_meta.add(r);
                            let mut cold_mv = -1.0f32;
                            if (mval & 0x8000_0000u32) != 0 {
                                let hslot = (mval & 0x7FFF_FFFFu32) as usize;
                                let sc = if p <= 16 {
                                    screen_hot_slot_inline_avx2(
                                        &idx.hot,
                                        hslot,
                                        &q_hat[..p],
                                        &q_f32[..p],
                                        q_l1,
                                        l3_acc,
                                        l3_rej,
                                    )
                                } else {
                                    idx.hot.screen_hrep_3state(
                                        hslot,
                                        &q_hat[..p],
                                        &q_f32[..p],
                                        CpuTier::Avx2Fma,
                                    )
                                };
                                if sc == 1 {
                                    eval_hot_law_inline_avx2(&idx.hot, hslot, theta, z_out);
                                    return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                                }
                                if sc == 0 {
                                    continue;
                                }
                            } else if idx.cold_i8.enabled {
                                let nb = (mval & 15u32) as usize;
                                if nb != 0 {
                                    let cid = *pass_li.get_unchecked(i) >> idx.cold_i8.chunk_shift;
                                    if cid != cached_cid {
                                        cached_cid = cid;
                                        let cc = idx
                                            .cold_i8
                                            .chunk_centers
                                            .as_ptr()
                                            .add((cid as usize) * p);
                                        let inv127 = 1.0f32 / 127.0f32;
                                        let mut dq_l1 = 0.0f32;
                                        for j in 0..p {
                                            let d = *q_f32.get_unchecked(j) - *cc.add(j);
                                            dq_l1 += d.abs();
                                            *dq_cold.get_unchecked_mut(j) = d * inv127;
                                        }
                                        err_a = cold_i8_err_a(p, dq_l1, q_l1, idx.cold_i8.tol);
                                    }
                                    let b0 = (mval >> 4) as usize;
                                    cold_mv = $cold_fn(
                                        idx.cold_i8.blocks.as_ptr().add(b0 * idx.cold_i8.blk_bytes),
                                        nb,
                                        &dq_cold[..p],
                                        err_a,
                                    );
                                    if !(cold_mv < f32::INFINITY) {
                                        continue;
                                    }
                                }
                            }
                            if cold_mv > 0.0 && n_defer < 64 {
                                *defer_reg.get_unchecked_mut(n_defer) = r_u32;
                                *defer_viol.get_unchecked_mut(n_defer) = (cold_mv as f64) + 1.0;
                                n_defer += 1;
                                continue;
                            }

                            if idx.verify_exact_candidate(
                                r,
                                theta,
                                z_out,
                                ws,
                                qstate,
                                Some(&mut best_kkt),
                                Some(&mut best_reg),
                                true,
                                CpuTier::Avx2Fma,
                            ) {
                                return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                            }
                        }
                    }

                    // Progressive borderline early verification every 16 visited non-empty leaves.
                    if n_defer > 0 && leaves_scanned.is_multiple_of(16) {
                        for i in 1..n_defer {
                            let vr = *defer_reg.get_unchecked(i);
                            let vv = *defer_viol.get_unchecked(i);
                            let mut j = i;
                            while j > 0 && *defer_viol.get_unchecked(j - 1) > vv {
                                *defer_reg.get_unchecked_mut(j) = *defer_reg.get_unchecked(j - 1);
                                *defer_viol.get_unchecked_mut(j) = *defer_viol.get_unchecked(j - 1);
                                j -= 1;
                            }
                            *defer_reg.get_unchecked_mut(j) = vr;
                            *defer_viol.get_unchecked_mut(j) = vv;
                        }
                        for i in 0..n_defer {
                            let r_u32 = *defer_reg.get_unchecked(i);
                            let r = r_u32 as usize;
                            if idx.verify_exact_candidate(
                                r,
                                theta,
                                z_out,
                                ws,
                                qstate,
                                Some(&mut best_kkt),
                                Some(&mut best_reg),
                                true,
                                CpuTier::Avx2Fma,
                            ) {
                                return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                            }
                            if use_t1_rejected {
                                ws.t1_rejected.insert(r_u32);
                            } else if t2_n_rej < 64 {
                                t2_rej.get_unchecked_mut(t2_n_rej).write(r_u32);
                                t2_n_rej += 1;
                            }
                        }
                        n_defer = 0;
                    }
                    continue;
                }

                let slab_mask = if has_local_slabs {
                    let m = kdop_test_local_slabs_avx2(bvh, u as usize, &q_hat[..p]);
                    if m == 0 {
                        continue;
                    }
                    m
                } else {
                    0xFFu8
                };
                let nb_ptr = bvh.node_buf.as_ptr().add((u as usize) * stride);
                let nhit = match bvh.qmode {
                    BvhQuant::I16 => kdop_test_node_i16_packed_avx2(
                        nb_ptr,
                        qy.as_ptr(),
                        kp,
                        order_pen,
                        bvh.order_mode,
                        slab_mask,
                        &mut hit_ch,
                        &mut hit_pen,
                    ),
                    BvhQuant::U8Cw => kdop_test_node_u8_packed_avx2(
                        nb_ptr,
                        y64.as_ptr(),
                        kp,
                        order_pen,
                        slab_mask,
                        &mut hit_ch,
                        &mut hit_pen,
                    ),
                };
                seq = seq.saturating_add(1);
                for i in 0..nhit {
                    let ch_h = *hit_ch.get_unchecked(i);
                    let pv = *hit_pen.get_unchecked(i);
                    let key = pack_bvh_heap_key(ch_h, pv, use_best_first, seq);
                    if !heap_spilled {
                        if heap_len < 512 {
                            let idx_i = heap_len;
                            heap_buf.get_unchecked_mut(idx_i).write(key);
                            heap_len = idx_i + 1;
                            bvh_heap_sift_up_avx2(heap_buf.as_mut_ptr() as *mut u64, idx_i);
                        } else {
                            heap_spill.reserve(1024);
                            let src = heap_buf.as_ptr() as *const u64;
                            for m in 0..512 {
                                heap_spill.push(*src.add(m));
                            }
                            heap_spill.push(key);
                            let last = heap_spill.len() - 1;
                            bvh_heap_sift_up_avx2(heap_spill.as_mut_ptr(), last);
                            heap_spilled = true;
                            heap_len = 0;
                        }
                    } else {
                        heap_spill.push(key);
                        let last = heap_spill.len() - 1;
                        bvh_heap_sift_up_avx2(heap_spill.as_mut_ptr(), last);
                    }
                }
            }

            if n_defer > 0 {
                // Insertion-sort deferred borderline survivors by ascending violation margin.
                for i in 1..n_defer {
                    let vr = *defer_reg.get_unchecked(i);
                    let vv = *defer_viol.get_unchecked(i);
                    let mut j = i;
                    while j > 0 && *defer_viol.get_unchecked(j - 1) > vv {
                        *defer_reg.get_unchecked_mut(j) = *defer_reg.get_unchecked(j - 1);
                        *defer_viol.get_unchecked_mut(j) = *defer_viol.get_unchecked(j - 1);
                        j -= 1;
                    }
                    *defer_reg.get_unchecked_mut(j) = vr;
                    *defer_viol.get_unchecked_mut(j) = vv;
                }
                for i in 0..n_defer {
                    let r = *defer_reg.get_unchecked(i) as usize;
                    if idx.verify_exact_candidate(
                        r,
                        theta,
                        z_out,
                        ws,
                        qstate,
                        Some(&mut best_kkt),
                        Some(&mut best_reg),
                        true,
                        CpuTier::Avx2Fma,
                    ) {
                        return EvalResult::hit(r, IndexHitTier::Tier2Bvh);
                    }
                }
            }
            qstate.best_kkt = best_kkt;
            qstate.best_reg = best_reg;
            if best_reg != u32::MAX && best_kkt <= crate::index::preprocess::INDEX_KKT_CERT_TOL {
                z_out[..idx.domain.n].copy_from_slice(&ws.best_z[..idx.domain.n]);
                return EvalResult::hit(best_reg as usize, IndexHitTier::Tier2Bvh);
            }
            EvalResult::miss()
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl_query_tier2_bvh_avx2!(
    query_tier2_bvh_avx2_portable,
    "avx2,fma",
    cold_hrep_i8_margin_packed_avx2
);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl_query_tier2_bvh_avx2!(
    query_tier2_bvh_avx2_f16c,
    "avx2,fma,f16c",
    cold_hrep_i8_margin_packed_f16c
);

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::approx_constant)]
    #[test]
    fn test_f16_roundtrip_and_avx2_exact_parity() {
        for &val in &[
            0.0f32, -0.0, 1.0, -1.0, 0.5, -4.0, 1e-4, -1e-4, 1e-6, -1e-6, 3.14159, 65504.0,
            -65504.0,
        ] {
            let h = f32_to_f16(val);
            let rt = f16_to_f32(h);
            assert!(rt.is_finite());
            if val.abs() >= 1e-4 {
                assert!((rt - val).abs() <= 1e-3 * val.abs() + 1e-4);
            }
        }
        // Exhaustive AVX2 & F16C vs scalar check across all finite f16 encodings (excluding NaN/Inf).
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let tier = CpuTier::active();
            if tier >= CpuTier::Avx2Fma {
                let check_f16c = has_f16c_runtime();
                for base in (0u32..65536).step_by(8) {
                    let mut h = [0u16; 8];
                    for lane in 0..8 {
                        let v = (base + lane as u32) as u16;
                        h[lane] = if (v & 0x7C00) == 0x7C00 { 0x7BFF } else { v };
                    }
                    let mut simd_out = [0.0f32; 8];
                    let mut f16c_out = [0.0f32; 8];
                    unsafe {
                        let v = cvt_f16x8_to_f32x8_avx2(h.as_ptr());
                        _mm256_storeu_ps(simd_out.as_mut_ptr(), v);
                        if check_f16c {
                            let vf = cvt_f16x8_to_f32x8_f16c(h.as_ptr());
                            _mm256_storeu_ps(f16c_out.as_mut_ptr(), vf);
                        }
                    }
                    for lane in 0..8 {
                        let sc = f16_to_f32(h[lane]);
                        assert_eq!(
                            simd_out[lane].to_bits(),
                            sc.to_bits(),
                            "f16 decode mismatch for 0x{:04X}: simd={} scalar={}",
                            h[lane],
                            simd_out[lane],
                            sc
                        );
                        if check_f16c {
                            assert_eq!(
                                f16c_out[lane].to_bits(),
                                sc.to_bits(),
                                "f16c decode mismatch for 0x{:04X}: f16c={} scalar={}",
                                h[lane],
                                f16c_out[lane],
                                sc
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_supernode8_i16_avx2_vs_scalar_exact_parity_including_nan() {
        let hp: [[i16; 8]; 7] = [
            [12000, -4000, 3000, -1000, 500, -250, 0, 1500],
            [-8000, 11000, -2000, 4000, -1000, 500, 0, -2200],
            [5000, 5000, -13000, 1000, 2000, -3000, 0, 400],
            [-14000, 2000, 1000, -6000, 3000, 1000, 0, -900],
            [3000, -12000, 7000, 2000, -4000, 1500, 0, 3100],
            [-2000, 4000, 9000, -11000, 1000, -2000, 0, -1700],
            [7000, -3000, -6000, 5000, 10000, -8000, 0, 250],
        ];
        let active = CpuTier::active();
        for s in 0..200u64 {
            let mut qh = [0.0f64; 6];
            for j in 0..6 {
                let x = ((s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(j as u64 * 17))
                    >> 33) as f64
                    / (u32::MAX as f64 / 2.0)
                    - 1.0;
                qh[j] = x;
            }
            let q_act = prep_super_q_i16(&qh, active);
            let q_sca = prep_super_q_i16(&qh, CpuTier::Scalar);
            assert_eq!(q_act, q_sca);
            assert_eq!(
                supernode8_i16_eval_child(&hp, &q_act, active),
                supernode8_i16_eval_child(&hp, &q_sca, CpuTier::Scalar)
            );
        }
        // NaN & Inf parity in prep_super_q_i16 and kdop_quantize_y64_i16.
        let nan_q = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5, -0.5, 0.0];
        let qa = prep_super_q_i16(&nan_q, active);
        let qs = prep_super_q_i16(&nan_q, CpuTier::Scalar);
        assert_eq!(qa, qs);
        assert_eq!(qa[0], 0);
        assert_eq!(qa[1], 16000);
        assert_eq!(qa[2], -16000);

        let y64 = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
        ];
        let glo = [-1.0; 8];
        let qsc = [32_500.0; 8];
        let mut qya = [0i16; 8];
        let mut qys = [0i16; 8];
        kdop_quantize_y64_i16(&y64, &glo, &qsc, 8, &mut qya, active);
        kdop_quantize_y64_i16(&y64, &glo, &qsc, 8, &mut qys, CpuTier::Scalar);
        assert_eq!(qya, qys);
        assert_eq!(qya[0], 0);
    }

    #[test]
    fn test_screeners_fail_closed_on_nan_both_avx2_and_scalar() {
        let active = CpuTier::active();
        let hrep = [0.0f32; 24]; // p=2, n_blk=1, neg_b=0, a=[0, 0]
        for tier in [active, CpuTier::Scalar] {
            // 0.0 * Inf = NaN -> MUST return 0 (outside), NEVER 1!
            assert_eq!(
                hot_l3_screen_f32(&hrep, 1, &[f32::INFINITY, 0.0], 1e-5, 1e-5, tier),
                0
            );
            assert_eq!(
                hot_l3_screen_f32(&hrep, 1, &[f32::NAN, 0.0], 1e-5, 1e-5, tier),
                0
            );
            let warm = [0u8; 64]; // p=2, blk_bytes=(4+4)*8=64
            assert_eq!(
                hot_warm_screen_i16_packed(&warm, 1, &[f32::INFINITY, 0.0], 1e-5, 1e-5, tier),
                0
            );
            let cold = [0u8; 32]; // p=2, blk_bytes=(2+2)*8=32
            assert!(!cold_hrep_i8_pass_packed(
                &cold,
                1,
                &[f32::NAN, 0.0],
                1e-5,
                tier
            ));
            // Schur screeners must never falsely reject or skip exact verification on NaN:
            // f64 downgrades to borderline (2) to trigger exact KKT check, and f32 defers (true).
            let ru = [f64::NAN, 1.0, 1.0, 1.0];
            let a_l1_64 = [0.0f64; 4];
            assert_eq!(
                schur_primal_screen_f64(&ru, &[], 4, &[], &[], 0.0, 0.0, &a_l1_64, tier),
                2
            );
            let ru_f = [f32::NAN; 8];
            let a_l1_32 = [0.0f32; 8];
            assert!(schur_primal_screen_f32(
                &ru_f,
                &[],
                8,
                &[],
                &[],
                0.0,
                0.0,
                &a_l1_32,
                tier
            ));
        }
    }

    #[test]
    #[should_panic]
    fn test_eval_law_transposed_rejects_unpadded_n_pad() {
        let law = [0.0f64; 15]; // n=5, n_pad=5 (NOT multiple of 4!), p=2
        let mut z = [0.0f64; 5];
        eval_law_transposed_f64(&law, 5, 5, &[1.0, 2.0], &mut z, CpuTier::active());
    }

    #[test]
    fn test_prefetch_inline_bounds_and_f16c_scalar_gate() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if CpuTier::active() < CpuTier::Avx2Fma {
                assert!(
                    !has_f16c_runtime(),
                    "has_f16c_runtime() must be false when active tier < Avx2Fma"
                );
                return;
            }
            // Exercise `prefetch_hot_hrep_inline` & `prefetch_hot_law_inline` at exact
            // allocation boundaries: nb==0 with empty l3_hrep_f32, 64B l3 block, and 32B warm_blob.
            let mut hot = ParetoHotAtlas::empty(1, 1, 2, 1e-8);
            hot.k_l3 = 1;
            hot.k_hot = 2;
            hot.l3_off_nb = empqp_core::cpu::HugeVec::from_elem(0u32, 1); // nb == 0, l3_hrep_f32 empty
            hot.warm_u32_off = empqp_core::cpu::HugeVec::from_elem(0u32, 1);
            hot.warm_blob = empqp_core::cpu::HugeVec::from_elem(0u8, 32); // < 64B!
            hot.laws_f64 = empqp_core::cpu::HugeVec::from_elem(0.0f64, 2 * 2 * 4); // 64B per slot
            unsafe {
                prefetch_hot_hrep_inline(&hot, 0);
                prefetch_hot_hrep_inline(&hot, 1);
                prefetch_hot_law_inline(&hot, 0);
                prefetch_hot_law_inline(&hot, 1);
            }
            // Now test nb==1 with exact 64B l3_hrep_f32 (16 f32s, p=1).
            hot.l3_off_nb = empqp_core::cpu::HugeVec::from_elem(1u32, 1);
            hot.l3_hrep_f32 = empqp_core::cpu::HugeVec::from_elem(0.0f32, 16);
            unsafe {
                prefetch_hot_hrep_inline(&hot, 0);
            }
        }
    }

    #[test]
    fn test_all_simd_wrappers_clamp_against_active() {
        use crate::evaluator::EvalPrecision;
        use crate::evaluator_simd::{
            eval_primal_law_simd, region_max_violation_soa, scan_leaf_apollonius_soa,
            ApolloniusScanState,
        };

        // Every `pub(crate)` SIMD dispatch wrapper in `simd_index` (19) and `evaluator_simd` (3)
        // MUST clamp against `CpuTier::active()` so passing `CpuTier::Avx2Fma` / `Avx512` / `Neon`
        // executes cleanly and identically under BOTH default SIMD and `EMPQP_FORCE_SCALAR=1`.
        let tiers = [
            CpuTier::Scalar,
            CpuTier::Neon,
            CpuTier::Avx2Fma,
            CpuTier::Avx512,
        ];

        // 1-2. Prefetch helpers
        let buf = [1.0f64; 16];
        for tier in tiers {
            prefetch_t0(&buf, 0, tier);
            prefetch_lines_t0(&buf, 0, 2, tier);
        }

        // 3-4. SuperNode8 i16 prep & eval
        let qh3 = [0.25f64, -0.5, 0.75];
        let q_i16_ref = prep_super_q_i16(&qh3, CpuTier::Scalar);
        let hp: [[i16; 8]; 7] = [
            [12000, -4000, 3000, 0, 0, 0, 0, 1500],
            [-8000, 11000, -2000, 0, 0, 0, 0, -2200],
            [5000, 5000, -13000, 0, 0, 0, 0, 400],
            [-14000, 2000, 1000, 0, 0, 0, 0, -900],
            [3000, -12000, 7000, 0, 0, 0, 0, 3100],
            [-2000, 4000, 9000, 0, 0, 0, 0, -1700],
            [7000, -3000, -6000, 0, 0, 0, 0, 250],
        ];
        let ch_i16_ref = supernode8_i16_eval_child(&hp, &q_i16_ref, CpuTier::Scalar);

        // 5. SuperNode8 f32 eval
        let b_vec = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, 0.0];
        let neg_a = [
            [1.0f32, -1.0, 0.5, -0.5, 0.25, -0.25, 0.1, 0.0],
            [-0.5f32, 0.75, -1.0, 0.25, -0.5, 0.5, -0.2, 0.0],
        ];
        let q_f32_2 = [0.3f32, -0.4];
        let ch_f32_ref = supernode8_f32_eval_child(&b_vec, &neg_a, &q_f32_2, CpuTier::Scalar);

        // 6-7. k-DOP root projection & i16 quantization
        let qh2 = [0.5f64, -0.25];
        let d_t = [
            1.0, 0.0, 0.7, -0.7, 0.5, -0.5, 0.2, -0.2, // u = 0
            0.0, 1.0, 0.7, 0.7, -0.5, -0.5, 0.8, -0.8, // u = 1
        ];
        let mut y64_ref = [0.0f64; 8];
        kdop_root_project_f64(&qh2, &d_t, 8, &mut y64_ref, CpuTier::Scalar);
        let glo = [-2.0f64; 8];
        let qsc = [16_000.0f64; 8];
        let mut qy_ref = [0i16; 8];
        kdop_quantize_y64_i16(&y64_ref, &glo, &qsc, 8, &mut qy_ref, CpuTier::Scalar);

        // 8-9. k-DOP I16 node test & leaf filter
        let mut node_i16 = vec![0u8; 32 + 8 * 32];
        node_i16[0..4].copy_from_slice(&0u32.to_ne_bytes());
        for c in 1..8 {
            node_i16[c * 4..(c + 1) * 4].copy_from_slice(&u32::MAX.to_ne_bytes());
        }
        for d in 0..8 {
            node_i16[32 + d * 2..32 + (d + 1) * 2].copy_from_slice(&(-32000i16).to_ne_bytes());
            node_i16[32 + (8 + d) * 2..32 + (9 + d) * 2].copy_from_slice(&32000i16.to_ne_bytes());
        }
        let mut ch_ref_i16 = [0u32; 8];
        let mut pen_ref_i16 = [0i32; 8];
        let nhit_i16_ref = kdop_test_node_i16_packed(
            &node_i16,
            &qy_ref,
            8,
            true,
            0,
            &mut ch_ref_i16,
            &mut pen_ref_i16,
            CpuTier::Scalar,
        );
        assert_eq!(nhit_i16_ref, 1);

        let mut leaf_b_i16 = [0i16; 16];
        for d in 0..8 {
            leaf_b_i16[d] = -32000;
            leaf_b_i16[8 + d] = 32000;
        }
        let mut out_reg_ref = [0u32; 64];
        let mut out_li_ref = [0u32; 64];
        let mut out_pen64_ref = [0i32; 64];
        let lf_i16_ref = kdop_filter_leaf_i16(
            &leaf_b_i16,
            &[7u32],
            0,
            1,
            &qy_ref,
            8,
            true,
            &mut out_reg_ref,
            &mut out_li_ref,
            &mut out_pen64_ref,
            CpuTier::Scalar,
        );
        assert_eq!(lf_i16_ref, 1);

        // 10-11. k-DOP U8 node test & leaf filter
        let mut node_u8 = vec![0u8; 32 + 8 * 24];
        node_u8[0..4].copy_from_slice(&3u32.to_ne_bytes());
        for c in 1..8 {
            node_u8[c * 4..(c + 1) * 4].copy_from_slice(&u32::MAX.to_ne_bytes());
        }
        for d in 0..8 {
            node_u8[32 + d * 4..32 + (d + 1) * 4].copy_from_slice(&(-2.0f32).to_ne_bytes());
            node_u8[32 + 32 + d * 4..32 + 32 + (d + 1) * 4].copy_from_slice(&60.0f32.to_ne_bytes());
            node_u8[96 + d] = 0u8;
            node_u8[96 + 8 + d] = 255u8;
        }
        let mut ch_ref_u8 = [0u32; 8];
        let mut pen_ref_u8 = [0i32; 8];
        let nhit_u8_ref = kdop_test_node_u8_packed(
            &node_u8,
            &y64_ref,
            8,
            true,
            &mut ch_ref_u8,
            &mut pen_ref_u8,
            CpuTier::Scalar,
        );
        assert_eq!(nhit_u8_ref, 1);

        let plo_u8 = [-2.0f32; 8];
        let pinv_u8 = [60.0f32; 8];
        let mut leaf_b_u8 = [0u8; 16];
        leaf_b_u8[8..16].fill(255u8);
        let mut out_reg_u8_ref = [0u32; 64];
        let mut out_li_u8_ref = [0u32; 64];
        let mut out_pen_u8_ref = [0i32; 64];
        let lf_u8_ref = kdop_filter_leaf_u8(
            &leaf_b_u8,
            &[9u32],
            &plo_u8,
            &pinv_u8,
            0,
            1,
            &y64_ref,
            8,
            true,
            &mut out_reg_u8_ref,
            &mut out_li_u8_ref,
            &mut out_pen_u8_ref,
            CpuTier::Scalar,
        );
        assert_eq!(lf_u8_ref, 1);

        // 12-14. Hot L3 f32, Warm i16+f32, Cold i8+f16 screeners
        let mut hrep_l3 = [0.0f32; 24];
        hrep_l3[0..8].fill(-1.0);
        let mut warm_blk = [0u8; 64];
        for l in 0..8 {
            warm_blk[l * 4..(l + 1) * 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        }
        let mut cold_blk = [0u8; 32];
        let neg1_f16 = f32_to_f16(-1.0).to_le_bytes();
        for l in 0..8 {
            cold_blk[l * 2..l * 2 + 2].copy_from_slice(&neg1_f16);
        }

        // 15-19. Law eval, AXPY, Schur ru/mask & f64/f32 screeners
        let law = [
            1.0, 2.0, 3.0, 0.0, // g
            0.5, -0.5, 1.0, 0.0, // f[:, 0]
            -1.0, 0.25, 0.5, 0.0, // f[:, 1]
        ];
        let mut z_ref = [0.0f64; 3];
        eval_law_transposed_f64(&law, 3, 4, &qh2, &mut z_ref, CpuTier::Scalar);

        let mut axpy_ref = [1.0, -2.0, 3.0, -4.0, 5.0];
        let axpy_u = [0.5, 1.5, -0.5, 2.0, -1.0];
        axpy_f64(&mut axpy_ref, &axpy_u, 2.5, CpuTier::Scalar);

        let ru0 = [1.0, 2.0, 3.0, 1.0];
        let ru_t = [0.2, -0.1, 0.3, 0.0, -0.4, 0.5, -0.2, 0.0];
        let is_eq = [false; 3];
        let mut ru_ref = [0.0f64; 4];
        let mut ru_f_ref = [0.0f32; 8];
        let mut vl_ref = [0u64; 2];
        let mut vs_ref = [0u64; 2];
        compute_ru_and_viol_mask(
            &ru0,
            &ru_t,
            &is_eq,
            &qh2,
            3,
            4,
            8,
            &mut ru_ref,
            Some(&mut ru_f_ref),
            &mut vl_ref,
            &mut vs_ref,
            CpuTier::Scalar,
        );
        let m_mat = [0.5, 0.25, 0.1, 0.0];
        let m_f32 = [0.5f32, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0];
        let a_l1_64 = [0.0f64; 4];
        let a_l1_32 = [0.0f32; 8];
        let sp64_ref = schur_primal_screen_f64(
            &ru_ref,
            &m_mat,
            4,
            &[0],
            &[0.5],
            0.0,
            0.0,
            &a_l1_64,
            CpuTier::Scalar,
        );
        let sp32_ref = schur_primal_screen_f32(
            &ru_f_ref,
            &m_f32,
            8,
            &[0],
            &[0.5],
            0.0,
            0.0,
            &a_l1_32,
            CpuTier::Scalar,
        );

        // 20-22. `evaluator_simd` wrappers
        let soa_a = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0]; // 4 rows, p=2
        let soa_b = [1.0, 1.0, 1.0, 1.0];
        let soa_inv = [1.0, 1.0, 1.0, 1.0];
        let a_orig = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0];
        let v_soa_ref = region_max_violation_soa(
            &soa_a,
            &soa_b,
            &soa_inv,
            &a_orig,
            &soa_b,
            &soa_inv,
            4,
            &qh2,
            1e-6,
            EvalPrecision::AdaptiveEft106,
            CpuTier::Scalar,
        );
        let f_z = [0.5, -1.0, -0.5, 0.25, 1.0, 0.5];
        let g_z = [1.0, 2.0, 3.0];
        let mut z_law_ref = [0.0f64; 3];
        eval_primal_law_simd(
            &f_z,
            &g_z,
            &qh2,
            3,
            2,
            &mut z_law_ref,
            EvalPrecision::AdaptiveEft106,
            CpuTier::Scalar,
        );
        let centers_soa = [0.0, 0.5, -0.5, 1.0, 0.0, -0.25, 0.25, 1.0]; // 1 blk * p=2 * 4
        let radii_soa = [0.1, 0.2, 0.1, 0.05];
        let kd_order = [0usize, 1, 2, 3];
        let mut ap_ref = ApolloniusScanState::new();
        scan_leaf_apollonius_soa(
            &centers_soa,
            &radii_soa,
            &kd_order,
            0,
            4,
            0,
            &qh2,
            &mut ap_ref,
            CpuTier::Scalar,
        );

        for tier in tiers {
            assert_eq!(prep_super_q_i16(&qh3, tier), q_i16_ref);
            assert_eq!(supernode8_i16_eval_child(&hp, &q_i16_ref, tier), ch_i16_ref);
            assert_eq!(
                supernode8_f32_eval_child(&b_vec, &neg_a, &q_f32_2, tier),
                ch_f32_ref
            );

            let mut y64 = [0.0f64; 8];
            kdop_root_project_f64(&qh2, &d_t, 8, &mut y64, tier);
            for d in 0..8 {
                assert!((y64[d] - y64_ref[d]).abs() < 1e-14);
            }
            let mut qy = [0i16; 8];
            kdop_quantize_y64_i16(&y64_ref, &glo, &qsc, 8, &mut qy, tier);
            assert_eq!(qy, qy_ref);

            let mut ch_i16 = [0u32; 8];
            let mut pen_i16 = [0i32; 8];
            assert_eq!(
                kdop_test_node_i16_packed(
                    &node_i16,
                    &qy_ref,
                    8,
                    true,
                    0,
                    &mut ch_i16,
                    &mut pen_i16,
                    tier
                ),
                nhit_i16_ref
            );
            assert_eq!(ch_i16[0], ch_ref_i16[0]);
            assert_eq!(pen_i16[0], pen_ref_i16[0]);

            let mut out_reg = [0u32; 64];
            let mut out_li = [0u32; 64];
            let mut out_pen64 = [0i32; 64];
            assert_eq!(
                kdop_filter_leaf_i16(
                    &leaf_b_i16,
                    &[7u32],
                    0,
                    1,
                    &qy_ref,
                    8,
                    true,
                    &mut out_reg,
                    &mut out_li,
                    &mut out_pen64,
                    tier
                ),
                lf_i16_ref
            );
            assert_eq!(out_reg[0], out_reg_ref[0]);

            let mut ch_u8 = [0u32; 8];
            let mut pen_u8 = [0i32; 8];
            assert_eq!(
                kdop_test_node_u8_packed(
                    &node_u8,
                    &y64_ref,
                    8,
                    true,
                    &mut ch_u8,
                    &mut pen_u8,
                    tier
                ),
                nhit_u8_ref
            );
            assert_eq!(ch_u8[0], ch_ref_u8[0]);
            assert_eq!(pen_u8[0], pen_ref_u8[0]);

            assert_eq!(
                kdop_filter_leaf_u8(
                    &leaf_b_u8,
                    &[9u32],
                    &plo_u8,
                    &pinv_u8,
                    0,
                    1,
                    &y64_ref,
                    8,
                    true,
                    &mut out_reg,
                    &mut out_li,
                    &mut out_pen64,
                    tier
                ),
                lf_u8_ref
            );
            assert_eq!(out_reg[0], out_reg_u8_ref[0]);

            assert_eq!(
                hot_l3_screen_f32(&hrep_l3, 1, &[0.1, -0.2], 1e-4, 1e-4, tier),
                1
            );
            assert_eq!(
                hot_warm_screen_i16_packed(&warm_blk, 1, &[0.01, -0.02], 1e-4, 1e-4, tier),
                1
            );
            assert!(cold_hrep_i8_pass_packed(
                &cold_blk,
                1,
                &[0.01, -0.02],
                1e-4,
                tier
            ));

            let mut z = [0.0f64; 3];
            eval_law_transposed_f64(&law, 3, 4, &qh2, &mut z, tier);
            for i in 0..3 {
                assert!((z[i] - z_ref[i]).abs() < 1e-14);
            }

            let mut dst = [1.0, -2.0, 3.0, -4.0, 5.0];
            axpy_f64(&mut dst, &axpy_u, 2.5, tier);
            for i in 0..5 {
                assert!((dst[i] - axpy_ref[i]).abs() < 1e-14);
            }

            let mut ru = [0.0f64; 4];
            let mut ru_f = [0.0f32; 8];
            let mut vl = [0u64; 2];
            let mut vs = [0u64; 2];
            compute_ru_and_viol_mask(
                &ru0,
                &ru_t,
                &is_eq,
                &qh2,
                3,
                4,
                8,
                &mut ru,
                Some(&mut ru_f),
                &mut vl,
                &mut vs,
                tier,
            );
            assert_eq!(vl, vl_ref);
            assert_eq!(vs, vs_ref);
            assert_eq!(
                schur_primal_screen_f64(&ru, &m_mat, 4, &[0], &[0.5], 0.0, 0.0, &a_l1_64, tier),
                sp64_ref
            );
            assert_eq!(
                schur_primal_screen_f32(&ru_f, &m_f32, 8, &[0], &[0.5], 0.0, 0.0, &a_l1_32, tier),
                sp32_ref
            );

            let v_soa = region_max_violation_soa(
                &soa_a,
                &soa_b,
                &soa_inv,
                &a_orig,
                &soa_b,
                &soa_inv,
                4,
                &qh2,
                1e-6,
                EvalPrecision::AdaptiveEft106,
                tier,
            );
            assert!((v_soa - v_soa_ref).abs() < 1e-14);

            let mut z_law = [0.0f64; 3];
            eval_primal_law_simd(
                &f_z,
                &g_z,
                &qh2,
                3,
                2,
                &mut z_law,
                EvalPrecision::AdaptiveEft106,
                tier,
            );
            for i in 0..3 {
                assert!((z_law[i] - z_law_ref[i]).abs() < 1e-14);
            }

            let mut ap = ApolloniusScanState::new();
            scan_leaf_apollonius_soa(
                &centers_soa,
                &radii_soa,
                &kd_order,
                0,
                4,
                0,
                &qh2,
                &mut ap,
                tier,
            );
            assert_eq!(ap.best_idx, ap_ref.best_idx);
            assert!((ap.best_dist - ap_ref.best_dist).abs() < 1e-14);

            // 23-26. Low-WCET kernel wrappers (`order_mode=2`, `cold_hrep_i8_margin_packed`,
            //        `pivoted_lu_factor_f64`, `eft_matvec_res`) clamp `CpuTier::active()`.
            let mut ch_o2 = [0u32; 8];
            let mut pen_o2 = [0i32; 8];
            assert_eq!(
                kdop_test_node_i16_packed(
                    &node_i16,
                    &qy_ref,
                    8,
                    true,
                    2,
                    &mut ch_o2,
                    &mut pen_o2,
                    tier
                ),
                nhit_i16_ref
            );
            assert_eq!(ch_o2[0], ch_ref_i16[0]);

            let cm = cold_hrep_i8_margin_packed(&cold_blk, 1, &[0.01, -0.02], 1e-4, tier);
            assert!(cm.is_finite() && cm < 0.0);

            let mut lu_m = [2.0, 1.0, 0.5, 4.0, -1.0, 3.0, 1.0, 2.0, 5.0];
            let mut piv_m = [0, 1, 2];
            assert!(pivoted_lu_factor_f64(&mut lu_m, &mut piv_m, 3, 1e-12, tier));

            let rhs_e = [1.0, 2.0, 3.0];
            let k_e = [2.0, 0.5, -0.25, 0.5, 3.0, 1.0, -0.25, 1.0, 4.0];
            let x_e = [0.25, 0.5, 0.75];
            let mut res_e = [0.0; 3];
            let mr_e = eft_matvec_res(3, &rhs_e, &k_e, &x_e, &mut res_e, tier);
            assert!(mr_e.is_finite());
        }
    }

    #[test]
    fn test_wcet_pivoted_lu_factor_f64_avx2_vs_scalar_parity() {
        let active = CpuTier::active();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f64 = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };

        for &d in &[0usize, 1, 3, 4, 7, 8, 12, 17, 24] {
            let mut a = vec![0.0f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    // Sparse-ish saddle-like structure with some exact zero blocks + diagonal boost
                    a[i * d + j] = if i > d / 2 && j > d / 2 {
                        0.0
                    } else {
                        next_f64()
                    };
                }
                a[i * d + i] += 2.5;
            }
            let mut lu_s = a.clone();
            let mut piv_s: Vec<usize> = (0..d).collect();
            let ok_s = pivoted_lu_factor_f64(&mut lu_s, &mut piv_s, d, 1e-13, CpuTier::Scalar);

            let mut lu_a = a.clone();
            let mut piv_a: Vec<usize> = (0..d).collect();
            let ok_a = pivoted_lu_factor_f64(&mut lu_a, &mut piv_a, d, 1e-13, active);

            assert_eq!(ok_s, ok_a, "factor status mismatch for d={d}");
            assert!(ok_s, "well-conditioned matrix d={d} must factor");
            assert_eq!(piv_s, piv_a, "pivot permutation mismatch for d={d}");
            for idx in 0..d * d {
                assert!(
                    (lu_s[idx] - lu_a[idx]).abs() <= 1e-13,
                    "LU entry mismatch at d={d} idx={idx}: scalar={} active={}",
                    lu_s[idx],
                    lu_a[idx]
                );
            }

            // Reconstruct P*A and L*U and verify ||P*A - L*U||_inf <= 1e-12.
            for i in 0..d {
                for j in 0..d {
                    let mut prod = 0.0f64;
                    let lim = i.min(j);
                    for k in 0..=lim {
                        let l_ik = if k == i { 1.0 } else { lu_a[i * d + k] };
                        prod += l_ik * lu_a[k * d + j];
                    }
                    let pa = a[piv_a[i] * d + j];
                    assert!(
                        (prod - pa).abs() <= 1e-12,
                        "P*A != L*U at d={d} ({i},{j}): diff={}",
                        (prod - pa).abs()
                    );
                }
            }
        }

        // Singular and NaN/Inf matrices MUST fail closed identically across tiers.
        let sing = [1.0, 2.0, 2.0, 4.0];
        let nan_m = [1.0, f64::NAN, 0.0, 1.0];
        let inf_m = [1.0, 0.0, f64::INFINITY, 1.0];
        for mat in [&sing[..], &nan_m[..], &inf_m[..]] {
            for tier in [CpuTier::Scalar, active] {
                let mut lu = mat.to_vec();
                let mut piv = [0usize, 1];
                assert!(!pivoted_lu_factor_f64(&mut lu, &mut piv, 2, 1e-12, tier));
            }
        }
    }

    #[test]
    fn test_wcet_eft_matvec_res_avx2_vs_scalar_parity() {
        let active = CpuTier::active();
        for &d in &[0usize, 1, 3, 4, 5, 7, 8, 13, 16] {
            let mut kmat = vec![0.0f64; d * d];
            let mut x = vec![0.0f64; d];
            let mut rhs = vec![0.0f64; d];
            for i in 0..d {
                x[i] = 1.0 + 1e-8 * ((i + 1) as f64) + 1e-15 * ((i * 7 + 3) as f64);
                for j in 0..d {
                    // Mix large cancelling terms (1e8) with tiny 1e-7 terms to exercise 106-bit EFT!
                    let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                    kmat[i * d + j] = if j < 2 && d >= 2 {
                        sign * 1.0e8 + 1.0e-7 * ((i + j + 1) as f64)
                    } else {
                        sign * (0.37 * ((i + 1) as f64) + 0.19 * ((j + 1) as f64))
                    };
                }
                let exact_dot: f64 = empqp_core::eft::eft_dot_value(&kmat[i * d..(i + 1) * d], &x);
                rhs[i] = exact_dot + 1.25e-14 * ((i + 1) as f64);
            }
            let mut res_s = vec![0.0f64; d];
            let mut res_a = vec![0.0f64; d];
            let max_s = eft_matvec_res(d, &rhs, &kmat, &x, &mut res_s, CpuTier::Scalar);
            let max_a = eft_matvec_res(d, &rhs, &kmat, &x, &mut res_a, active);
            assert!(
                (max_s - max_a).abs() <= 1e-20,
                "max_r mismatch for d={d}: scalar={max_s:e} active={max_a:e}"
            );
            for i in 0..d {
                assert!(
                    (res_s[i] - res_a[i]).abs() <= 1e-20,
                    "res[{i}] mismatch for d={d}: scalar={:e} active={:e}",
                    res_s[i],
                    res_a[i]
                );
            }
        }

        // Non-finite input MUST fail closed (`INFINITY`) on both scalar & active tier.
        let k_nan = [1.0, 0.0, 0.0, 1.0];
        let x_nan = [f64::NAN, 1.0];
        let rhs_ok = [1.0, 1.0];
        for tier in [CpuTier::Scalar, active] {
            let mut out = [0.0; 2];
            let mr = eft_matvec_res(2, &rhs_ok, &k_nan, &x_nan, &mut out, tier);
            assert!(mr == f64::INFINITY);
        }
    }

    #[test]
    fn test_wcet_kdop_order_mode_2_and_cold_margin_parity() {
        let active = CpuTier::active();
        // Test kp = 8, 16, 32, 64 across order_mode = 0, 1, 2 including corner tie-breaking.
        for &kp in &[8usize, 16, 32, 64] {
            let mut node = vec![0u8; 32 + 32 * kp];
            // 3 valid children:
            // c=0: hits boundary on d=0 (dm=0 => min_rel=0), wide interior on d>=1
            // c=1: hits boundary on d=0 (dm=0 => min_rel=0), tight near-boundary on d>=1
            // c=2: strictly outside on d=0
            node[0..4].copy_from_slice(&10u32.to_ne_bytes());
            node[4..8].copy_from_slice(&20u32.to_ne_bytes());
            node[8..12].copy_from_slice(&30u32.to_ne_bytes());
            for c in 3..8 {
                node[c * 4..(c + 1) * 4].copy_from_slice(&u32::MAX.to_ne_bytes());
            }
            let qy = vec![0i16; kp];
            let mut write_bound = |c: usize, d: usize, lo: i16, hi: i16| {
                let b_off = if kp == 8 {
                    32 + (c * 16 + d) * 2
                } else {
                    let ch = d >> 4;
                    let t = d & 15;
                    32 + (ch * 8 * 32 + c * 32 + t) * 2
                };
                let hi_off = b_off + if kp == 8 { 16 } else { 32 };
                node[b_off..b_off + 2].copy_from_slice(&lo.to_ne_bytes());
                node[hi_off..hi_off + 2].copy_from_slice(&hi.to_ne_bytes());
            };
            for d in 0..kp {
                if d == 0 {
                    write_bound(0, d, 0, 10000); // dm = 0 (corner tie!)
                    write_bound(1, d, 0, 10000); // dm = 0 (corner tie!)
                    write_bound(2, d, 100, 10000); // miss (q=0 < 100)
                } else {
                    write_bound(0, d, -5000, 5000); // rel = 0.5
                    write_bound(1, d, -100, 10000); // rel = 100/10100 ~ 0.01
                    write_bound(2, d, -5000, 5000);
                }
            }

            for order_mode in [0u8, 1, 2] {
                let mut ch_s = [0u32; 8];
                let mut pen_s = [0i32; 8];
                let ns = kdop_test_node_i16_packed(
                    &node,
                    &qy,
                    kp,
                    true,
                    order_mode,
                    &mut ch_s,
                    &mut pen_s,
                    CpuTier::Scalar,
                );
                let mut ch_a = [0u32; 8];
                let mut pen_a = [0i32; 8];
                let na = kdop_test_node_i16_packed(
                    &node, &qy, kp, true, order_mode, &mut ch_a, &mut pen_a, active,
                );
                assert_eq!(ns, 2);
                assert_eq!(na, 2);
                assert_eq!(&ch_s[..2], &[10, 20]);
                assert_eq!(&ch_a[..2], &[10, 20]);
                for i in 0..2 {
                    let tol = if order_mode == 0 { 0 } else { 64 };
                    assert!(
                        (pen_s[i] - pen_a[i]).abs() <= tol,
                        "kp={kp} mode={order_mode} pen mismatch: scalar={} active={}",
                        pen_s[i],
                        pen_a[i]
                    );
                }
                if order_mode == 2 {
                    // order_mode=2 MUST break the min_rel==0 corner tie in favor of deeper mean_rel (c=0 > c=1)!
                    assert!(
                        pen_s[0] > pen_s[1] && pen_a[0] > pen_a[1],
                        "order_mode=2 must break min_rel==0 tie: s={:?} a={:?}",
                        &pen_s[..2],
                        &pen_a[..2]
                    );
                }
            }
        }

        // ColdHrepI8 margin screener parity (interior < 0, borderline > 0, rejected = INF, NaN = INF).
        let p = 3usize;
        let blk_bytes = (2 + p) * 8;
        let mut blk = vec![0u8; blk_bytes];
        let b_f16 = f32_to_f16(-0.5).to_le_bytes();
        for l in 0..8 {
            blk[l * 2..l * 2 + 2].copy_from_slice(&b_f16);
        }
        blk[16] = 100i8 as u8; // facet 0: 100 * dq[0] - 0.5 <= err_a
        for &(dq0, expect_finite, expect_pos) in &[
            (0.0f32, true, false),    // acc = -0.5 -> interior (< 0)
            (0.00501f32, true, true), // acc = +0.001 <= err_a=0.02 -> borderline (> 0)
            (0.01f32, false, false),  // acc = +0.5 > err_a -> rejected (INF)
            (f32::NAN, false, false), // NaN -> fail-closed (INF)
        ] {
            let dq = [dq0, 0.0, 0.0];
            let ms = cold_hrep_i8_margin_packed(&blk, 1, &dq, 0.02, CpuTier::Scalar);
            let ma = cold_hrep_i8_margin_packed(&blk, 1, &dq, 0.02, active);
            assert_eq!(ms.is_finite(), expect_finite);
            assert_eq!(ma.is_finite(), expect_finite);
            if expect_finite {
                assert!((ms - ma).abs() < 1e-5, "ms={ms} ma={ma}");
                assert_eq!(ms > 0.0, expect_pos);
                assert_eq!(ma > 0.0, expect_pos);
            } else {
                assert_eq!(ms, f32::INFINITY);
                assert_eq!(ma, f32::INFINITY);
            }
        }
    }

    #[test]
    fn test_wcet_pivoted_lu_zero_piv_tol_and_subnormal() {
        let active = CpuTier::active();
        let zero_pivot = [0.0f64, 0.0, 0.0, 1.0];
        let sing_zero = [1.0f64, 2.0, 2.0, 4.0];
        let subnormal_ovf = [1.0e-320f64, 1.0, 0.0, 1.0];

        for mat in [&zero_pivot[..], &sing_zero[..], &subnormal_ovf[..]] {
            for tier in [CpuTier::Scalar, active] {
                let mut lu = mat.to_vec();
                let mut piv = [0usize, 1];
                assert!(
                    !pivoted_lu_factor_f64(&mut lu, &mut piv, 2, 0.0, tier),
                    "piv_tol=0.0 must reject zero/singular/subnormal-overflow pivot on {tier:?}"
                );
                let mut lu_neg = mat.to_vec();
                let mut piv_neg = [0usize, 1];
                assert!(
                    !pivoted_lu_factor_f64(&mut lu_neg, &mut piv_neg, 2, -1.0, tier),
                    "negative piv_tol must still reject zero/subnormal pivot on {tier:?}"
                );
            }
        }

        // NaN piv_tol must also fail closed even on the identity matrix.
        for tier in [CpuTier::Scalar, active] {
            let mut lu = [1.0f64, 0.0, 0.0, 1.0];
            let mut piv = [0usize, 1];
            assert!(!pivoted_lu_factor_f64(&mut lu, &mut piv, 2, f64::NAN, tier));
        }
    }

    #[test]
    fn test_schur_primal_screen_cancellation_and_nonfinite_parity() {
        let active = CpuTier::active();
        let act = [0u32, 1u32];

        // 1. f32 large-scale cancellation on an inactive column: slight residual (-0.1) from
        //    +1e6 - 1e6 cancellation must pass through to exact f64 (true) on both Scalar and AVX2.
        let mut ru_f = [1.0f32; 8];
        ru_f[3] = -0.1f32;
        let mut m_f32 = [0.0f32; 2 * 8];
        m_f32[3] = 1.0e6f32;
        m_f32[8 + 3] = -1.0e6f32;
        let lam_f = [1.0f32, 1.0f32];
        let a_l1_zero_32 = [0.0f32; 8];
        for tier in [CpuTier::Scalar, active] {
            assert!(
                schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen must defer on large-scale cancellation (tier={tier:?})"
            );
        }

        // 2. f32 overflow to Inf / NaN must defer to exact f64 (true) rather than falsely rejecting.
        let ru_ok_f = [1.0f32; 8];
        let mut m_ovf = [0.0f32; 2 * 8];
        m_ovf[5] = 1.0e30f32;
        m_ovf[8 + 5] = -1.0e30f32;
        let lam_ovf = [1.0e20f32, 1.0e20f32]; // (+Inf) + (-Inf) = NaN in lane 5
        let mut m_neginf = [0.0f32; 2 * 8];
        m_neginf[2] = -1.0e30f32;
        let lam_neginf = [1.0e20f32, 0.0f32]; // -Inf in lane 2
        for tier in [CpuTier::Scalar, active] {
            assert!(
                schur_primal_screen_f32(
                    &ru_ok_f,
                    &m_ovf,
                    8,
                    &act,
                    &lam_ovf,
                    0.0,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen must defer on NaN overflow (tier={tier:?})"
            );
            assert!(
                schur_primal_screen_f32(
                    &ru_ok_f,
                    &m_neginf,
                    8,
                    &act,
                    &lam_neginf,
                    0.0,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen must defer on -Inf overflow (tier={tier:?})"
            );
        }

        // 3. Genuine O(1) violation in f32 is still rejected (false) on both tiers.
        let mut ru_bad_f = [1.0f32; 8];
        ru_bad_f[6] = -1.0f32;
        let m_zero_f = [0.0f32; 2 * 8];
        for tier in [CpuTier::Scalar, active] {
            assert!(
                !schur_primal_screen_f32(
                    &ru_bad_f,
                    &m_zero_f,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen must reject genuine O(1) violation (tier={tier:?})"
            );
        }

        // 4. f64 large-scale cancellation (-1e-4 from +1e12 - 1e12) must downgrade to borderline (2),
        //    never hard-reject (0), while genuine O(1) violation returns 0 and NaN/-Inf returns 2.
        let mut ru64 = [1.0f64; 4];
        ru64[2] = -1.0e-4;
        let mut m64 = [0.0f64; 2 * 4];
        m64[2] = 1.0e12;
        m64[4 + 2] = -1.0e12;
        let lam64 = [1.0f64, 1.0f64];
        let a_l1_zero_64 = [0.0f64; 4];

        let ru64_ok = [1.0f64; 4];
        let mut m64_ovf = [0.0f64; 2 * 4];
        m64_ovf[1] = 1.0e200;
        m64_ovf[4 + 1] = -1.0e200;
        let lam64_ovf = [1.0e200, 1.0e200]; // (+Inf) + (-Inf) = NaN

        let mut ru64_bad = [1.0f64; 4];
        ru64_bad[3] = -1.0;
        let m64_zero = [0.0f64; 2 * 4];

        for tier in [CpuTier::Scalar, active] {
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen must return borderline (2) on large-scale cancellation (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64_ok,
                    &m64_ovf,
                    4,
                    &act,
                    &lam64_ovf,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen must return borderline (2) on NaN overflow (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &[1.0, f64::NEG_INFINITY, 1.0, 1.0],
                    &m64_zero,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen must return borderline (2) on -Inf residual (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &[1.0, f64::INFINITY, 1.0, 1.0],
                    &m64_zero,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen must return borderline (2) on +Inf residual (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64_bad,
                    &m64_zero,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                0,
                "f64 screen must reject genuine O(1) violation (tier={tier:?})"
            );
        }
    }

    #[test]
    fn test_schur_primal_screen_multiplier_error_bound_parity() {
        let active = CpuTier::active();
        let act = [0u32, 1u32];

        // f32: inactive column 4 has large |M[0, 4]| = 1e8 and tiny lam[0] = 0.0, with a
        // negative residual s = -0.2 that exceeds the abs_sum tolerance alone.
        let mut ru_f = [1.0f32; 8];
        ru_f[4] = -0.2f32;
        let mut m_f32 = [0.0f32; 2 * 8];
        m_f32[4] = 1.0e8f32;
        let lam_f = [0.0f32, 1.0f32];
        let a_l1_zero_32 = [0.0f32; 8];

        let mut m_f32_ovf = [0.0f32; 2 * 8];
        m_f32_ovf[4] = 1.0e25f32;

        let mut a_l1_big_32 = [0.0f32; 8];
        a_l1_big_32[4] = 1.0e10f32;
        let mut a_l1_bad_32 = [0.0f32; 8];
        a_l1_bad_32[4] = f32::INFINITY;

        for tier in [CpuTier::Scalar, active] {
            assert!(
                !schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen with zero lam_err_ub must reject -0.2 (tier={tier:?})"
            );
            assert!(
                !schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    1.0e-10f32,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen with insufficient lam_err_ub must still reject (tier={tier:?})"
            );
            assert!(
                schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    1.0e-8f32,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen with sufficient lam_err_ub must defer to f64 (tier={tier:?})"
            );
            for bad_ub in [f32::INFINITY, f32::NAN, -1.0e-6f32] {
                assert!(
                    schur_primal_screen_f32(
                        &ru_f,
                        &m_f32,
                        8,
                        &act,
                        &lam_f,
                        bad_ub,
                        0.0,
                        &a_l1_zero_32,
                        tier
                    ),
                    "f32 screen must fail-open for lam_err_ub={bad_ub:?} (tier={tier:?})"
                );
                assert!(
                    schur_primal_screen_f32(
                        &ru_f,
                        &m_f32,
                        8,
                        &act,
                        &lam_f,
                        0.0,
                        bad_ub,
                        &a_l1_zero_32,
                        tier
                    ),
                    "f32 screen must fail-open for m_form_err_scale={bad_ub:?} (tier={tier:?})"
                );
            }
            assert!(
                schur_primal_screen_f32(
                    &ru_f,
                    &m_f32_ovf,
                    8,
                    &act,
                    &lam_f,
                    1.0e25f32,
                    0.0,
                    &a_l1_zero_32,
                    tier
                ),
                "f32 screen must fail-open when lam_err_ub * m_col_l1 overflows (tier={tier:?})"
            );
            assert!(
                !schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    1.0e-12f32,
                    &a_l1_big_32,
                    tier
                ),
                "f32 screen with insufficient m_form_err_scale * a_row_l1 must still reject (tier={tier:?})"
            );
            assert!(
                schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    1.0e-10f32,
                    &a_l1_big_32,
                    tier
                ),
                "f32 screen with sufficient m_form_err_scale * a_row_l1 must defer to f64 (tier={tier:?})"
            );
            assert!(
                schur_primal_screen_f32(
                    &ru_f,
                    &m_f32,
                    8,
                    &act,
                    &lam_f,
                    0.0,
                    0.0,
                    &a_l1_bad_32,
                    tier
                ),
                "f32 screen must fail-open on non-finite a_row_l1 (tier={tier:?})"
            );
        }

        // f64: inactive column 3 has large |M[0, 3]| = 1e15 and tiny lam[0] = 0.0, with
        // residual s = -0.2 from 1-ULP multiplier amplification or Schur matrix formation error.
        let mut ru64 = [1.0f64; 4];
        ru64[3] = -0.2;
        let mut m64 = [0.0f64; 2 * 4];
        m64[3] = -1.0e15;
        let lam64 = [0.0f64, 1.0f64];
        let a_l1_zero_64 = [0.0f64; 4];

        let mut m64_ovf = [0.0f64; 2 * 4];
        m64_ovf[3] = 1.0e200;

        let mut a_l1_big_64 = [0.0f64; 4];
        a_l1_big_64[3] = 1.0e16;
        let mut a_l1_bad_64 = [0.0f64; 4];
        a_l1_bad_64[3] = f64::NAN;

        for tier in [CpuTier::Scalar, active] {
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                0,
                "f64 screen with zero lam_err_ub must reject -0.2 (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    1.0e-17,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                0,
                "f64 screen with insufficient lam_err_ub must still reject (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    1.0e-15,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen with sufficient lam_err_ub must downgrade to borderline (tier={tier:?})"
            );
            for bad_ub in [f64::INFINITY, f64::NAN, -1.0e-12] {
                assert_eq!(
                    schur_primal_screen_f64(
                        &ru64,
                        &m64,
                        4,
                        &act,
                        &lam64,
                        bad_ub,
                        0.0,
                        &a_l1_zero_64,
                        tier
                    ),
                    2,
                    "f64 screen must downgrade to borderline for lam_err_ub={bad_ub:?} (tier={tier:?})"
                );
                assert_eq!(
                    schur_primal_screen_f64(
                        &ru64,
                        &m64,
                        4,
                        &act,
                        &lam64,
                        0.0,
                        bad_ub,
                        &a_l1_zero_64,
                        tier
                    ),
                    2,
                    "f64 screen must downgrade to borderline for m_form_err_scale={bad_ub:?} (tier={tier:?})"
                );
            }
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64_ovf,
                    4,
                    &act,
                    &lam64,
                    1.0e200,
                    0.0,
                    &a_l1_zero_64,
                    tier
                ),
                2,
                "f64 screen must downgrade to borderline when lam_err_ub * m_col_l1 overflows (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    1.0e-18,
                    &a_l1_big_64,
                    tier
                ),
                0,
                "f64 screen with insufficient m_form_err_scale * a_row_l1 must still reject (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    1.0e-16,
                    &a_l1_big_64,
                    tier
                ),
                2,
                "f64 screen with sufficient m_form_err_scale * a_row_l1 must downgrade to borderline (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(&ru64, &m64, 4, &act, &lam64, 0.0, 0.0, &a_l1_bad_64, tier),
                2,
                "f64 screen must downgrade to borderline on non-finite a_row_l1 (tier={tier:?})"
            );
            assert_eq!(
                schur_primal_screen_f64(
                    &ru64,
                    &m64,
                    4,
                    &act,
                    &lam64,
                    0.0,
                    1.0e300,
                    &a_l1_big_64,
                    tier
                ),
                2,
                "f64 screen must downgrade to borderline when m_form_err_scale * a_row_l1 overflows (tier={tier:?})"
            );
        }
    }

    #[test]
    fn test_best_first_tightness_score_and_avx2_scalar_tier2_equivalence() {
        use crate::index::{ExactSearchIndex, IndexBuildConfig, IndexMode};
        use empqp_core::types::{
            ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus,
        };

        // 1. Safe clamping & monotonicity of `kdop_tightness_bonus` on edge inputs.
        assert_eq!(kdop_tightness_bonus(0.0, 1.0), 0);
        assert_eq!(kdop_tightness_bonus(-1.0, 1.0), 0);
        assert_eq!(kdop_tightness_bonus(f32::NAN, 1.0), 0);
        assert_eq!(kdop_tightness_bonus(f32::INFINITY, 1.0), 0);
        assert_eq!(kdop_tightness_bonus(65_536.0, 1.0), 0);
        assert_eq!(kdop_tightness_bonus(1.0, 1.0), 65_536);
        assert_eq!(kdop_tightness_bonus(1.0e-40, 1.0), 65_536);
        assert!(kdop_tightness_bonus(32.0, 1.0) > kdop_tightness_bonus(24_000.0, 1.0));

        // 2. Boundary-tied (`dm == 0` -> `pen_rel == 0`) tight slender child vs bloated child
        //    across `kp = 8, 16, 32, 64` on BOTH Scalar and AVX2.
        let active = CpuTier::active();
        for &kp in &[8usize, 16, 32, 64] {
            let mut node = vec![0u8; 32 + 32 * kp];
            node[0..4].copy_from_slice(&10u32.to_ne_bytes()); // c=0: bloated box
            node[4..8].copy_from_slice(&20u32.to_ne_bytes()); // c=1: tight slender box
            for c in 2..8 {
                node[c * 4..(c + 1) * 4].copy_from_slice(&u32::MAX.to_ne_bytes());
            }
            let qy = vec![0i16; kp];
            let write_bound = |node: &mut [u8], c: usize, d: usize, lo: i16, hi: i16| {
                let b_off = if kp == 8 {
                    32 + (c * 16 + d) * 2
                } else {
                    let ch = d >> 4;
                    let t = d & 15;
                    32 + (ch * 8 * 32 + c * 32 + t) * 2
                };
                let hi_off = b_off + if kp == 8 { 16 } else { 32 };
                node[b_off..b_off + 2].copy_from_slice(&lo.to_ne_bytes());
                node[hi_off..hi_off + 2].copy_from_slice(&hi.to_ne_bytes());
            };
            for d in 0..kp {
                write_bound(&mut node, 0, d, 0, 24_000); // bloated, dm = 0 -> pen_rel = 0
                write_bound(&mut node, 1, d, 0, 32); // slender, dm = 0 -> pen_rel = 0
            }

            let mut ch_s = [0u32; 8];
            let mut pen_s = [0i32; 8];
            let ns = kdop_test_node_i16_packed(
                &node,
                &qy,
                kp,
                true,
                2,
                &mut ch_s,
                &mut pen_s,
                CpuTier::Scalar,
            );
            let mut ch_a = [0u32; 8];
            let mut pen_a = [0i32; 8];
            let na =
                kdop_test_node_i16_packed(&node, &qy, kp, true, 2, &mut ch_a, &mut pen_a, active);
            assert_eq!(ns, 2);
            assert_eq!(na, 2);
            assert_eq!(&ch_s[..2], &[10, 20]);
            assert_eq!(&ch_a[..2], &[10, 20]);
            assert_eq!(pen_s[0], pen_a[0]);
            assert_eq!(pen_s[1], pen_a[1]);
            // On grazing `min_rel == 0` ties, `tight_bonus` is halved (`>> 1`) so interior
            // subtrees outrank grazing boxes while tight slender children still strongly beat
            // bloated grazing boxes (`22_528 - 3_584 = 18_944 > 15_000`).
            assert_eq!(pen_s[1], kdop_tightness_bonus(32.0, 1.0) >> 1);
            assert!(
                pen_s[1] > pen_s[0] + 15_000,
                "kp={kp}: tight slender child must strongly outrank bloated child on pen_rel=0 tie: {:?}",
                &pen_s[..2]
            );

            // Non-grazing (`min_rel > 0`) keeps full `tight_bonus` and strictly outranks an
            // equal-width grazing (`min_rel == 0`) box on BOTH Scalar and AVX2.
            for d in 0..kp {
                write_bound(&mut node, 0, d, 0, 32); // grazing (`dm = 0` -> `min_rel = 0`, halved bonus)
                write_bound(&mut node, 1, d, -1, 31); // interior (`dm = 1` -> `min_rel > 0`, full bonus)
            }
            let ns2 = kdop_test_node_i16_packed(
                &node,
                &qy,
                kp,
                true,
                2,
                &mut ch_s,
                &mut pen_s,
                CpuTier::Scalar,
            );
            let na2 =
                kdop_test_node_i16_packed(&node, &qy, kp, true, 2, &mut ch_a, &mut pen_a, active);
            assert_eq!(ns2, 2);
            assert_eq!(na2, 2);
            assert!((pen_s[0] - pen_a[0]).abs() <= 64);
            assert!((pen_s[1] - pen_a[1]).abs() <= 64);
            assert!(
                pen_s[1] > pen_s[0] + 20_000 && pen_a[1] > pen_a[0] + 20_000,
                "kp={kp}: interior child must outrank equal-width grazing child: s={:?} a={:?}",
                &pen_s[..2],
                &pen_a[..2]
            );
        }

        // 3. End-to-end Best-First (`order_mode=2`) vs LIFO (`order_mode=0`) equivalence on
        //    BOTH AVX2 and Scalar, exercising BVH leaf-ordered `ExactColdHrepF64` + 2-Stage
        //    batch prefetch + ascending-`em` exact KKT verification.
        let raw = MpqpRaw {
            n: 2,
            m: 4,
            p: 2,
            k_th: 0,
            n_eq: 0,
            flags: 0,
            h: vec![1.0, 0.0, 0.0, 1.0],
            f: vec![0.0, 0.0],
            f_th: vec![-1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0],
            b: vec![0.4, 0.4, 0.4, 0.4],
            b_th: vec![0.0; 8],
            thmin: vec![-1.0, -1.0],
            thmax: vec![1.0, 1.0],
            ath: Vec::new(),
            bth: Vec::new(),
            eq: Vec::new(),
            meta_json: String::new(),
        };
        let intervals = [(-1.0, -0.4), (-0.4, 0.4), (0.4, 1.0)];
        let mut hs_offsets = vec![0u64];
        let mut a_reg = Vec::new();
        let mut b_reg = Vec::new();
        let mut cheb_centers = Vec::new();
        let mut cheb_radii = Vec::new();
        let mut active_offsets = vec![0u64];
        let mut active_indices = Vec::new();
        let mut f_z = Vec::new();
        let mut g_z = Vec::new();
        for (ix, &(lx, hx)) in intervals.iter().enumerate() {
            let lx_f: f64 = lx;
            for (iy, &(ly, hy)) in intervals.iter().enumerate() {
                a_reg.extend_from_slice(&[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
                b_reg.extend_from_slice(&[hx, -lx, hy, -ly]);
                hs_offsets.push(b_reg.len() as u64);
                cheb_centers.extend_from_slice(&[0.5 * (lx + hx), 0.5 * (ly + hy)]);
                cheb_radii.push(0.5 * (hx - lx_f).min(hy - ly));
                if ix == 0 {
                    active_indices.push(1u32);
                } else if ix == 2 {
                    active_indices.push(0u32);
                }
                if iy == 0 {
                    active_indices.push(3u32);
                } else if iy == 2 {
                    active_indices.push(2u32);
                }
                active_offsets.push(active_indices.len() as u64);
                let (fx, gx) = match ix {
                    0 => (0.0, -0.4),
                    1 => (1.0, 0.0),
                    _ => (0.0, 0.4),
                };
                let (fy, gy) = match iy {
                    0 => (0.0, -0.4),
                    1 => (1.0, 0.0),
                    _ => (0.0, 0.4),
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
            theta_scale: vec![1.0, 1.0],
            n_regions: 9,
            region_halfspace_offsets: hs_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm: cheb_radii,
            region_flags: vec![RegionFlags::empty().bits(); 9],
            active_offsets,
            active_indices,
            f_z,
            g_z,
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        };

        let mut cfg_bf = IndexBuildConfig::for_mode(IndexMode::MaxSpeed);
        cfg_bf.hot_k = Some(2);
        cfg_bf.bvh_leaf_size = 2;
        cfg_bf.bvh_order_mode = 2;
        cfg_bf.threads = 1;
        let idx_bf = ExactSearchIndex::build(&sol, Some(&raw), &cfg_bf).expect("build bf");

        let mut cfg_old = cfg_bf.clone();
        cfg_old.bvh_order_mode = 0;
        let idx_old = ExactSearchIndex::build(&sol, Some(&raw), &cfg_old).expect("build old");

        // Single-leaf build forces multi-survivor Stage 2a batch prefetch + Stage 2b ascending-`em` sort!
        let mut cfg_leaf = cfg_bf.clone();
        cfg_leaf.bvh_leaf_size = 9;
        let idx_leaf = ExactSearchIndex::build(&sol, Some(&raw), &cfg_leaf).expect("build leaf");

        let mut ws = idx_bf.make_workspace();
        let pts = [
            [0.0, 0.0],
            [0.4 - 1e-11, 0.4 - 1e-11],
            [0.4 + 1e-10, -0.4 - 1e-10],
            [-0.85, 0.75],
            [0.95, -0.95],
            [-0.4, 0.0],
        ];
        for th in pts {
            let mut z_bf_a = [0.0; 2];
            let mut z_bf_s = [0.0; 2];
            let mut z_old_a = [0.0; 2];
            let mut z_old_s = [0.0; 2];
            let mut z_lf_a = [0.0; 2];
            let r_bf_a = idx_bf.eval_into_with_tier(&th, &mut z_bf_a, &mut ws, active);
            let r_bf_s = idx_bf.eval_into_with_tier(&th, &mut z_bf_s, &mut ws, CpuTier::Scalar);
            let r_old_a = idx_old.eval_into_with_tier(&th, &mut z_old_a, &mut ws, active);
            let r_old_s = idx_old.eval_into_with_tier(&th, &mut z_old_s, &mut ws, CpuTier::Scalar);
            let r_lf_a = idx_leaf.eval_into_with_tier(&th, &mut z_lf_a, &mut ws, active);
            assert!(r_bf_a.region_idx.is_some());
            assert!(r_bf_s.region_idx.is_some());
            assert!(r_old_a.region_idx.is_some());
            assert!(r_old_s.region_idx.is_some());
            assert!(r_lf_a.region_idx.is_some());
            let want = [th[0].clamp(-0.4, 0.4), th[1].clamp(-0.4, 0.4)];
            for z in [z_bf_a, z_bf_s, z_old_a, z_old_s, z_lf_a] {
                assert!(
                    (z[0] - want[0]).abs() < 1e-10 && (z[1] - want[1]).abs() < 1e-10,
                    "th={th:?} got {z:?} want {want:?}"
                );
            }
        }
    }

    #[test]
    fn test_compute_ru_only_and_schur_slacks_avx2_scalar_equiv() {
        let active = CpuTier::active();
        let p = 5usize;
        let theta = [0.7, -1.25, 0.33, -0.8, 1.15];

        for &m in &[0usize, 1, 3, 4, 5, 8, 9, 13, 16] {
            let m_pad = (m + 3) & !3;
            let mut ru0 = vec![f64::NAN; m_pad];
            let mut ru_t = vec![0.0f64; p * m_pad];
            for j in 0..m {
                ru0[j] = 0.25 * (j as f64) - 1.5;
                for d in 0..p {
                    ru_t[d * m_pad + j] = ((j * 7 + d * 13) as f64 * 0.17).sin();
                }
            }

            // Padding slots `m..m_pad` hold `NaN` in `ru0`: live `0..m` must still succeed!
            let mut ru_s = vec![0.0f64; m_pad];
            let mut ru_a = vec![0.0f64; m_pad];
            let inf_s =
                compute_ru_only_f64(&ru0, &ru_t, m, m_pad, &theta, &mut ru_s, CpuTier::Scalar)
                    .expect("scalar compute_ru_only_f64 finite");
            let inf_a = compute_ru_only_f64(&ru0, &ru_t, m, m_pad, &theta, &mut ru_a, active)
                .expect("active compute_ru_only_f64 finite");
            assert!(
                (inf_s - inf_a).abs() <= 1e-13 * (1.0 + inf_s),
                "m={m}: inf_s={inf_s} inf_a={inf_a}"
            );
            for j in 0..m {
                assert!(
                    (ru_s[j] - ru_a[j]).abs() <= 1e-13 * (1.0 + ru_s[j].abs()),
                    "m={m} j={j}: ru_s={} ru_a={}",
                    ru_s[j],
                    ru_a[j]
                );
            }
            for j in m..m_pad {
                assert_eq!(ru_s[j], 0.0, "m={m} pad slot {j} must be zeroed in scalar");
                assert_eq!(ru_a[j], 0.0, "m={m} pad slot {j} must be zeroed in active");
            }

            // Non-finite detection in lane 0 (with finite later lanes!), middle, and tail lane.
            if m > 0 {
                for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    for &bad_idx in &[0usize, m / 2, m - 1] {
                        let mut ru0_bad = ru0.clone();
                        ru0_bad[bad_idx] = bad_val;
                        let mut out_s = vec![0.0f64; m_pad];
                        let mut out_a = vec![0.0f64; m_pad];
                        assert!(
                            compute_ru_only_f64(
                                &ru0_bad,
                                &ru_t,
                                m,
                                m_pad,
                                &theta,
                                &mut out_s,
                                CpuTier::Scalar,
                            )
                            .is_none(),
                            "scalar must reject {bad_val:?} at m={m} idx={bad_idx}"
                        );
                        assert!(
                            compute_ru_only_f64(
                                &ru0_bad, &ru_t, m, m_pad, &theta, &mut out_a, active,
                            )
                            .is_none(),
                            "active must reject {bad_val:?} at m={m} idx={bad_idx}"
                        );
                    }
                }
            }

            // Test `schur_slacks_f64` for k = 0, 1, min(5, m) on both padded and unpadded slices.
            let mut m_mat = vec![0.0f64; m * m_pad];
            for r in 0..m {
                for c in 0..m {
                    m_mat[r * m_pad + c] = ((r * 11 + c * 5) as f64 * 0.23).cos();
                }
            }
            for &k in &[0usize, 1, 5] {
                if k > m {
                    continue;
                }
                let act: Vec<u16> = (0..k).map(|r| ((r * 3) % m) as u16).collect();
                let lam: Vec<f64> = (0..k).map(|r| 0.35 * ((r + 1) as f64)).collect();

                let mut sl_s_pad = vec![0.0f64; m_pad];
                let mut sl_a_pad = vec![0.0f64; m_pad];
                schur_slacks_f64(
                    &ru_s,
                    &m_mat,
                    m,
                    m_pad,
                    &act,
                    &lam,
                    &mut sl_s_pad,
                    CpuTier::Scalar,
                );
                schur_slacks_f64(&ru_s, &m_mat, m, m_pad, &act, &lam, &mut sl_a_pad, active);

                let mut sl_a_unpad = vec![0.0f64; m];
                schur_slacks_f64(
                    &ru_s[..m],
                    &m_mat,
                    m,
                    m_pad,
                    &act,
                    &lam,
                    &mut sl_a_unpad,
                    active,
                );

                for j in 0..m {
                    let tol = 1e-13 * (1.0 + sl_s_pad[j].abs());
                    assert!(
                        (sl_s_pad[j] - sl_a_pad[j]).abs() <= tol,
                        "m={m} k={k} j={j}: pad scalar={} active={}",
                        sl_s_pad[j],
                        sl_a_pad[j]
                    );
                    assert!(
                        (sl_s_pad[j] - sl_a_unpad[j]).abs() <= tol,
                        "m={m} k={k} j={j}: unpad scalar={} active={}",
                        sl_s_pad[j],
                        sl_a_unpad[j]
                    );
                }
            }
        }
    }

    #[test]
    fn test_kdop_test_local_slabs_avx2_vs_scalar_parity() {
        use crate::index::kdop_bvh::{
            BvhLeafFilter, BvhQuant, KdopBounds, KdopBvhConfig, KdopDirectionSelector, MAX_KDOP_K,
        };
        use crate::index::preprocess::{CenteredHalfspaces, RegionAabbBounds};
        use empqp_core::types::{
            ExplicitSolution, ProblemClass, RegionFlags, SolveDiagnostics, SolveStatus,
        };

        let active = CpuTier::active();
        let all_tiers = [
            CpuTier::Scalar,
            CpuTier::Neon,
            CpuTier::Avx2Fma,
            CpuTier::Avx512,
        ];

        // Helper: build an `nr = 64` tilted-needle partition in dimension `p` (`p = 6` or odd `p = 5`)
        // with 30-degree tilt in planes (0,1) and (2,3) and `1e-4` transverse spacing.
        let build_tilted_needles_bvh = |p: usize, qmode: BvhQuant| -> (KdopBvh, Vec<f64>) {
            let gx = 8usize;
            let gy = 8usize;
            let nr = gx * gy;
            let ang = core::f64::consts::FRAC_PI_6;
            let ca = ang.cos();
            let sa = ang.sin();
            let mut basis = vec![vec![0.0f64; p]; p];
            basis[0][0] = ca;
            basis[0][1] = sa;
            basis[1][0] = -sa;
            basis[1][1] = ca;
            basis[2][2] = ca;
            basis[2][3] = sa;
            basis[3][2] = -sa;
            basis[3][3] = ca;
            if p == 5 {
                basis[4][4] = 1.0;
            } else if p >= 6 {
                basis[4][4] = ca;
                basis[4][5] = sa;
                basis[5][4] = -sa;
                basis[5][5] = ca;
            }

            let spacing = 1.0e-4f64;
            let thick = 8.0e-5f64;
            let half_t = 0.5 * thick;
            let mut hs_offsets = vec![0u64];
            let mut a_reg = Vec::with_capacity(nr * 2 * p * p);
            let mut b_reg = Vec::with_capacity(nr * 2 * p);
            let mut cheb_centers = Vec::with_capacity(nr * p);
            let mut cheb_radii = Vec::with_capacity(nr);
            let mut active_offsets = vec![0u64];

            for ix in 0..gx {
                let lo1 = (ix as f64) * spacing;
                let hi1 = lo1 + thick;
                let mid1 = 0.5 * (lo1 + hi1);
                for iy in 0..gy {
                    let lo3 = (iy as f64) * spacing;
                    let hi3 = lo3 + thick;
                    let mid3 = 0.5 * (lo3 + hi3);
                    for d in 0..p {
                        let (lo_d, hi_d) = match d {
                            0 | 2 => (-0.40, 0.40),
                            1 => (lo1, hi1),
                            3 => (lo3, hi3),
                            _ => (-0.30, 0.30),
                        };
                        let u = &basis[d];
                        a_reg.extend_from_slice(u);
                        b_reg.push(hi_d);
                        for &uj in u {
                            a_reg.push(-uj);
                        }
                        b_reg.push(-lo_d);
                    }
                    hs_offsets.push(b_reg.len() as u64);
                    let mut c = vec![0.0f64; p];
                    for j in 0..p {
                        c[j] = mid1 * basis[1][j] + mid3 * basis[3][j];
                    }
                    cheb_centers.extend_from_slice(&c);
                    cheb_radii.push(half_t);
                    active_offsets.push(0u64);
                }
            }

            let sol = ExplicitSolution {
                status: SolveStatus::Solved,
                problem_class: ProblemClass::StrictConvexQp,
                n: 1,
                m: 1,
                p,
                min_norm_radius: 1e-7,
                theta_center: vec![0.0; p],
                theta_scale: vec![1.0; p],
                n_regions: nr,
                region_halfspace_offsets: hs_offsets,
                a_reg,
                b_reg,
                cheb_centers: cheb_centers.clone(),
                cheb_radii_norm: cheb_radii,
                region_flags: vec![RegionFlags::empty().bits(); nr],
                active_offsets,
                active_indices: Vec::new(),
                f_z: vec![0.0; nr * p],
                g_z: vec![0.0; nr],
                aux: None,
                diagnostics: SolveDiagnostics::default(),
            };
            let centered = CenteredHalfspaces::build(&sol, None, 1).expect("centered needles");
            let aabb = RegionAabbBounds::build(&centered, 1e-9, false, 1);
            let kb = KdopBounds::build(
                &centered,
                &aabb,
                p,
                KdopDirectionSelector::AxesOnly,
                1e-9,
                1,
            );
            let leaf_filter = match qmode {
                BvhQuant::I16 => BvhLeafFilter::I16Global,
                BvhQuant::U8Cw => BvhLeafFilter::U8Local,
            };
            let cfg = KdopBvhConfig {
                k_dirs: p,
                direction_selector: KdopDirectionSelector::AxesOnly,
                leaf_size: 2,
                qmode,
                leaf_filter,
                leaf_k: 0,
                order_penetration: true,
                order_mode: 2,
                tol_pad: 1e-9,
                threads: 1,
                local_slab_max_count: 4096,
                local_slab_dirs: 2,
                local_slab_gain_thresh: 0.75,
            };
            (
                KdopBvh::build_with_centered(&kb, Some(&centered), &cfg),
                cheb_centers,
            )
        };

        // Cover 6D needles (even p=6) and odd dimension p=5 across both I16 and U8Cw.
        for &(p, qmode) in &[
            (6usize, BvhQuant::I16),
            (5usize, BvhQuant::I16),
            (5usize, BvhQuant::U8Cw),
        ] {
            let (bvh, centers) = build_tilted_needles_bvh(p, qmode);
            assert!(
                bvh.has_local_slabs(),
                "expected local slabs installed for p={p} qmode={qmode:?}"
            );
            assert_eq!(bvh.local_slab_p_pad2(), (p + 1) & !1);
            assert_eq!(bvh.local_slab_stride_bytes, ((p + 1) & !1) * 4 + 72);

            let mut any_partial = false;
            let mut any_zero = false;

            // 1. Center points, shifted points, and far points across every internal node & tier.
            for r in (0..64).step_by(3) {
                let c0 = &centers[r * p..(r + 1) * p];
                let mut q_far = c0.to_vec();
                q_far[0] += 0.25;
                q_far[1] -= 0.25;
                for q in [c0, q_far.as_slice()] {
                    for u in 0..bvh.n_nodes {
                        let m_s = kdop_test_local_slabs(&bvh, u, q, CpuTier::Scalar);
                        let m_a = kdop_test_local_slabs(&bvh, u, q, active);
                        assert_eq!(
                            m_s, m_a,
                            "local slab mask mismatch p={p} qmode={qmode:?} u={u}: scalar={m_s:#010b} active={m_a:#010b}"
                        );
                        for t in all_tiers {
                            assert_eq!(kdop_test_local_slabs(&bvh, u, q, t), m_s);
                        }
                        if m_s != 0xFF {
                            any_partial = true;
                        }
                        if m_s == 0 {
                            any_zero = true;
                        }
                    }
                }
            }
            assert!(
                any_partial && any_zero,
                "p={p} qmode={qmode:?} must exercise partial & full-node pruning"
            );

            // 2. NaN / ±Inf fail-open invariants (full vector, single lane, short slice, OOB node).
            let q_all_nan = vec![f64::NAN; p];
            let q_all_inf = vec![f64::INFINITY; p];
            let q_all_ninf = vec![f64::NEG_INFINITY; p];
            let mut q_lane_nan = centers[..p].to_vec();
            q_lane_nan[p - 1] = f64::NAN;
            let mut q_lane_inf = centers[..p].to_vec();
            q_lane_inf[0] = f64::INFINITY;
            let q_short = vec![0.0f64; p - 1];

            for u in 0..bvh.n_nodes {
                for q_bad in [&q_all_nan, &q_all_inf, &q_all_ninf, &q_short] {
                    assert_eq!(kdop_test_local_slabs(&bvh, u, q_bad, CpuTier::Scalar), 0xFF);
                    assert_eq!(kdop_test_local_slabs(&bvh, u, q_bad, active), 0xFF);
                }
                for q_mix in [&q_lane_nan, &q_lane_inf] {
                    assert_eq!(
                        kdop_test_local_slabs(&bvh, u, q_mix, CpuTier::Scalar),
                        kdop_test_local_slabs(&bvh, u, q_mix, active),
                        "single-lane non-finite parity mismatch p={p} u={u}"
                    );
                }
            }
            assert_eq!(
                kdop_test_local_slabs(&bvh, bvh.n_nodes + 7, &centers[..p], active),
                0xFF
            );

            // 3. Masked node-test parity (`kdop_test_node_{i16,u8}_packed_masked`) across masks.
            let mut y64 = [0.0f64; MAX_KDOP_K];
            let mut qy = [0i16; MAX_KDOP_K];
            bvh.root_project(&centers[..p], &mut y64, &mut qy, CpuTier::Scalar);
            let nb = &bvh.node_buf[0..bvh.node_stride_bytes];
            for mask in [0x00u8, 0x01, 0x55, 0xAA, 0x0F, 0xFF] {
                let mut ch_s = [0u32; 8];
                let mut pen_s = [0i32; 8];
                let mut ch_a = [0u32; 8];
                let mut pen_a = [0i32; 8];
                let (ns, na) = match qmode {
                    BvhQuant::I16 => (
                        kdop_test_node_i16_packed_masked(
                            nb,
                            &qy[..bvh.kp],
                            bvh.kp,
                            true,
                            2,
                            mask,
                            &mut ch_s,
                            &mut pen_s,
                            CpuTier::Scalar,
                        ),
                        kdop_test_node_i16_packed_masked(
                            nb,
                            &qy[..bvh.kp],
                            bvh.kp,
                            true,
                            2,
                            mask,
                            &mut ch_a,
                            &mut pen_a,
                            active,
                        ),
                    ),
                    BvhQuant::U8Cw => (
                        kdop_test_node_u8_packed_masked(
                            nb,
                            &y64[..bvh.kp],
                            bvh.kp,
                            true,
                            mask,
                            &mut ch_s,
                            &mut pen_s,
                            CpuTier::Scalar,
                        ),
                        kdop_test_node_u8_packed_masked(
                            nb,
                            &y64[..bvh.kp],
                            bvh.kp,
                            true,
                            mask,
                            &mut ch_a,
                            &mut pen_a,
                            active,
                        ),
                    ),
                };
                assert_eq!(
                    ns, na,
                    "masked node test count mismatch p={p} qmode={qmode:?} mask={mask:#04x}"
                );
                assert_eq!(&ch_s[..ns], &ch_a[..na]);
                if mask == 0 {
                    assert_eq!(ns, 0);
                }
            }
        }
    }
}
