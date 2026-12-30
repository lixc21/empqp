//! Binary problem (`.mpqpbin`) and explicit solution (`EMPQPSOL 1.0`) serialization and CRC32 validation.
//!
//! # Architectural Boundary
//! Implements self-contained, zero-dependency binary readers and writers for raw parametric optimization
//! inputs ([`MpqpRaw`]) and certified explicit polyhedral lookup tables ([`ExplicitSolution`]). Enforces
//! strict structural invariants on load: magic bytes, version tags, IEEE 802.3 CRC32 checksums, CSR offset
//! monotonicity, checked slice lengths, finite floating-point payloads, and zeroed reserved header fields.
//!
//! # Key Types & Constants
//! - [`EMPSOL10_MAGIC`] (`b"EMPSOL10"`), [`EMPSOL10_VERSION`] (`1`), [`EMPSOL10_HEADER_SIZE`] (`80`), & [`FLAG_ROW_MAJOR`]:
//!   Wire-format constants for the 80-byte little-endian `EMPQPSOL 1.0` header.
//! - `ByteReader`: Bounds-checked cursor decoding little-endian integers and `f64` vectors without panicking on truncated inputs.
//!
//! # Core Functions & Data Flow
//! - [`MpqpRaw::load_mpqpbin`] & [`MpqpRaw::from_mpqpbin_bytes`]: Parse and structurally validate `.mpqpbin` v1 problem files.
//! - [`ExplicitSolution::save_empqpsol`], [`ExplicitSolution::to_empqpsol_bytes`], [`ExplicitSolution::load_empqpsol`],
//!   and [`ExplicitSolution::from_empqpsol_bytes`]: Serialize and deserialize CSR regions, affine laws, and [`ExplicitAuxData`].
//! - [`crc32_ieee`]: Table-free IEEE 802.3 CRC32 checksum over header and payload bytes.

use std::fs;
use std::path::Path;

use crate::types::{
    ExplicitAuxData, ExplicitSolution, MpqpRaw, ProblemClass, RegionFlags, SolveDiagnostics,
    SolveStatus, R_MIN_FLOOR,
};

pub const FLAG_ROW_MAJOR: u32 = 1 << 0;
pub const FLAG_STRICT_CONVEX: u32 = 1 << 1;
pub const FLAG_POINT_SYMMETRIC: u32 = 1 << 2;
pub const FLAG_HAS_POLYHEDRAL_THETA: u32 = 1 << 3;
pub const FLAG_HAS_EQ: u32 = 1 << 4;
pub const MPQPBIN_KNOWN_FLAGS_MASK: u32 = FLAG_ROW_MAJOR
    | FLAG_STRICT_CONVEX
    | FLAG_POINT_SYMMETRIC
    | FLAG_HAS_POLYHEDRAL_THETA
    | FLAG_HAS_EQ;

/// Official `EMPQPSOL 1.0` magic bytes (`8` bytes).
pub const EMPSOL10_MAGIC: &[u8; 8] = b"EMPSOL10";
pub const EMPSOL10_VERSION: u32 = 1;
pub const EMPSOL10_HEADER_SIZE: usize = 80;

pub const SOL_FLAG_HAS_PRIMAL_LAWS: u16 = 1 << 0;
pub const SOL_FLAG_HAS_DUALS: u16 = 1 << 1;
pub const SOL_FLAG_HAS_VALUE_FN: u16 = 1 << 2;
pub const SOL_FLAG_HAS_OUTPUT_MAP: u16 = 1 << 3;
pub const SOL_FLAG_VALID_MASK: u16 =
    SOL_FLAG_HAS_PRIMAL_LAWS | SOL_FLAG_HAS_DUALS | SOL_FLAG_HAS_VALUE_FN | SOL_FLAG_HAS_OUTPUT_MAP;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    crc32_ieee_update(0xFFFF_FFFFu32, data) ^ 0xFFFF_FFFFu32
}

#[inline]
fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let idx = ((crc ^ (byte as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    crc
}

/// Compute IEEE CRC32 over `[0..68] + [72..80] + payload` (header-without-CRC + payload).
fn empsol10_crc32(raw: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    crc = crc32_ieee_update(crc, &raw[0..68]);
    crc = crc32_ieee_update(crc, &raw[72..EMPSOL10_HEADER_SIZE]);
    crc = crc32_ieee_update(crc, &raw[EMPSOL10_HEADER_SIZE..]);
    !crc
}

// ---------------------------------------------------------------------------
// `.mpqpbin` Version 1 Reader (portable binary mpQP/mpLP problem format)
// ---------------------------------------------------------------------------

impl MpqpRaw {
    /// Load `.mpqpbin` (Version 1) from disk with strict header, overflow, finiteness, and CRC32 checks.
    pub fn load_mpqpbin<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let label = path.as_ref().display().to_string();
        let raw = fs::read(path.as_ref()).map_err(|e| format!("{label}: {e}"))?;
        Self::from_mpqpbin_bytes(&raw, &label)
    }

    /// Parse `.mpqpbin` (Version 1) from an in-memory byte slice.
    pub fn from_mpqpbin_bytes(raw: &[u8], label: &str) -> Result<Self, String> {
        if raw.len() < 64 || &raw[0..8] != b"MPQPBIN\0" {
            return Err(format!("{label}: invalid MPQPBIN magic/header"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        let version = u32_at(8);
        if version != 1 {
            return Err(format!("{label}: unsupported MPQPBIN version {version}"));
        }
        let flags = u32_at(12);
        if (flags & FLAG_ROW_MAJOR) == 0 {
            return Err(format!(
                "{label}: FLAG_ROW_MAJOR bit 0 not set (flags={flags:#x})"
            ));
        }
        if (flags & !MPQPBIN_KNOWN_FLAGS_MASK) != 0 {
            return Err(format!(
                "{label}: unsupported MPQPBIN flags bits set (flags={flags:#x})"
            ));
        }
        let n = u32_at(16) as usize;
        let m = u32_at(20) as usize;
        let p = u32_at(24) as usize;
        let k_th = u32_at(28) as usize;
        let n_eq = u32_at(32) as usize;
        let meta_len = u32_at(36) as usize;
        let stored_crc = u32_at(40);
        let header_size = u32_at(44) as usize;
        let payload_bytes = usize::try_from(u64_at(48))
            .map_err(|_| format!("{label}: payload_bytes exceeds usize"))?;
        if header_size != 64 {
            return Err(format!("{label}: unexpected header_size {header_size}"));
        }
        if raw[56..64].iter().any(|&b| b != 0) {
            return Err(format!(
                "{label}: non-zero reserved bytes in MPQPBIN header"
            ));
        }
        let payload_end = 64usize
            .checked_add(payload_bytes)
            .ok_or_else(|| format!("{label}: payload size overflow"))?;
        let expected_end = payload_end
            .checked_add(meta_len)
            .ok_or_else(|| format!("{label}: total size overflow"))?;
        if raw.len() != expected_end {
            return Err(format!(
                "{label}: file length mismatch ({} != {expected_end})",
                raw.len()
            ));
        }
        if stored_crc != 0 {
            let actual_crc = crc32_ieee(&raw[64..expected_end]);
            if actual_crc != stored_crc {
                return Err(format!(
                    "{label}: CRC32 mismatch (stored={stored_crc:#010x}, actual={actual_crc:#010x})"
                ));
            }
        }
        if n == 0 || p == 0 {
            return Err(format!("{label}: invalid dimensions n={n}, p={p}"));
        }
        if n_eq > m {
            return Err(format!("{label}: n_eq ({n_eq}) > m ({m})"));
        }

        let mut pos = 64usize;
        let mut take_f64 = |cnt: usize| -> Result<Vec<f64>, String> {
            let bytes = cnt
                .checked_mul(8)
                .ok_or_else(|| format!("{label}: f64 byte count overflow"))?;
            let next_pos = pos
                .checked_add(bytes)
                .ok_or_else(|| format!("{label}: payload offset overflow"))?;
            if next_pos > payload_end {
                return Err(format!("{label}: payload overflow at offset {pos}"));
            }
            let mut out = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let v = f64::from_le_bytes(raw[pos + 8 * i..pos + 8 * i + 8].try_into().unwrap());
                if !v.is_finite() {
                    return Err(format!("{label}: non-finite f64 in payload"));
                }
                out.push(v);
            }
            pos = next_pos;
            Ok(out)
        };

        let nn = n
            .checked_mul(n)
            .ok_or_else(|| format!("{label}: n*n overflow"))?;
        let np = n
            .checked_mul(p)
            .ok_or_else(|| format!("{label}: n*p overflow"))?;
        let mn = m
            .checked_mul(n)
            .ok_or_else(|| format!("{label}: m*n overflow"))?;
        let mp = m
            .checked_mul(p)
            .ok_or_else(|| format!("{label}: m*p overflow"))?;
        let pk = p
            .checked_mul(k_th)
            .ok_or_else(|| format!("{label}: p*k_th overflow"))?;

        let h = take_f64(nn)?;
        let f = take_f64(n)?;
        let f_th = take_f64(np)?;
        let a = take_f64(mn)?;
        let b = take_f64(m)?;
        let b_th = take_f64(mp)?;
        let thmin = take_f64(p)?;
        let thmax = take_f64(p)?;
        let ath = take_f64(pk)?;
        let bth = take_f64(k_th)?;

        let eq_bytes = n_eq
            .checked_mul(4)
            .ok_or_else(|| format!("{label}: eq size overflow"))?;
        let eq_end = pos
            .checked_add(eq_bytes)
            .ok_or_else(|| format!("{label}: eq offset overflow"))?;
        if eq_end > payload_end {
            return Err(format!("{label}: truncated eq array"));
        }
        let mut eq = Vec::with_capacity(n_eq);
        for i in 0..n_eq {
            let idx = u32::from_le_bytes(raw[pos + 4 * i..pos + 4 * i + 4].try_into().unwrap());
            if (idx as usize) >= m {
                return Err(format!("{label}: eq index {idx} >= m ({m})"));
            }
            if i > 0 && idx <= eq[i - 1] {
                return Err(format!("{label}: eq indices must be strictly ascending"));
            }
            eq.push(idx);
        }

        let pad_bytes = payload_end - eq_end;
        let expected_pad = (8 - (eq_end % 8)) % 8;
        if pad_bytes != 0
            && (pad_bytes != expected_pad || raw[eq_end..payload_end].iter().any(|&b| b != 0))
        {
            return Err(format!(
                "{label}: unexpected trailing payload bytes (eq_end={eq_end}, payload_end={payload_end})"
            ));
        }

        let meta_json = if meta_len > 0 {
            std::str::from_utf8(&raw[payload_end..expected_end])
                .map_err(|_| format!("{label}: meta_json is not valid UTF-8"))?
                .to_owned()
        } else {
            String::new()
        };

        Ok(Self {
            n,
            m,
            p,
            k_th,
            n_eq,
            flags,
            h,
            f,
            f_th,
            a,
            b,
            b_th,
            thmin,
            thmax,
            ath,
            bth,
            eq,
            meta_json,
        })
    }

    /// Serialize this problem to `.mpqpbin` (Version 1) bytes with strict validation and CRC32.
    pub fn to_mpqpbin_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate_structure()?;
        let n_u32 = u32::try_from(self.n).map_err(|_| "n exceeds u32".to_string())?;
        let m_u32 = u32::try_from(self.m).map_err(|_| "m exceeds u32".to_string())?;
        let p_u32 = u32::try_from(self.p).map_err(|_| "p exceeds u32".to_string())?;
        let k_th_u32 = u32::try_from(self.k_th).map_err(|_| "k_th exceeds u32".to_string())?;
        let n_eq_u32 = u32::try_from(self.n_eq).map_err(|_| "n_eq exceeds u32".to_string())?;
        let meta_bytes = self.meta_json.as_bytes();
        let meta_len_u32 =
            u32::try_from(meta_bytes.len()).map_err(|_| "meta_json exceeds u32".to_string())?;

        let f64_count = self
            .h
            .len()
            .checked_add(self.f.len())
            .and_then(|v| v.checked_add(self.f_th.len()))
            .and_then(|v| v.checked_add(self.a.len()))
            .and_then(|v| v.checked_add(self.b.len()))
            .and_then(|v| v.checked_add(self.b_th.len()))
            .and_then(|v| v.checked_add(self.thmin.len()))
            .and_then(|v| v.checked_add(self.thmax.len()))
            .and_then(|v| v.checked_add(self.ath.len()))
            .and_then(|v| v.checked_add(self.bth.len()))
            .ok_or_else(|| "f64 payload count overflow".to_string())?;
        let f64_bytes = f64_count
            .checked_mul(8)
            .ok_or_else(|| "f64 payload byte overflow".to_string())?;
        let eq_bytes = self
            .eq
            .len()
            .checked_mul(4)
            .ok_or_else(|| "eq payload byte overflow".to_string())?;
        let raw_payload = f64_bytes
            .checked_add(eq_bytes)
            .ok_or_else(|| "payload byte overflow".to_string())?;
        let pad_bytes = (8 - (raw_payload % 8)) % 8;
        let payload_bytes = raw_payload
            .checked_add(pad_bytes)
            .ok_or_else(|| "padded payload byte overflow".to_string())?;
        let payload_bytes_u64 =
            u64::try_from(payload_bytes).map_err(|_| "payload_bytes exceeds u64".to_string())?;
        let total_len = 64usize
            .checked_add(payload_bytes)
            .and_then(|v| v.checked_add(meta_bytes.len()))
            .ok_or_else(|| "mpqpbin total length overflow".to_string())?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&[0u8; 64]);
        let push_f64s = |buf: &mut Vec<u8>, xs: &[f64]| {
            for &v in xs {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_f64s(&mut out, &self.h);
        push_f64s(&mut out, &self.f);
        push_f64s(&mut out, &self.f_th);
        push_f64s(&mut out, &self.a);
        push_f64s(&mut out, &self.b);
        push_f64s(&mut out, &self.b_th);
        push_f64s(&mut out, &self.thmin);
        push_f64s(&mut out, &self.thmax);
        push_f64s(&mut out, &self.ath);
        push_f64s(&mut out, &self.bth);
        for &idx in &self.eq {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        out.resize(64 + payload_bytes, 0u8);
        out.extend_from_slice(meta_bytes);

        let flags = self.flags | FLAG_ROW_MAJOR;
        if (flags & !MPQPBIN_KNOWN_FLAGS_MASK) != 0 {
            return Err(format!(
                "unsupported MPQPBIN flags bits set (flags={flags:#x})"
            ));
        }
        let crc = crc32_ieee(&out[64..]);
        out[0..8].copy_from_slice(b"MPQPBIN\0");
        out[8..12].copy_from_slice(&1u32.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&n_u32.to_le_bytes());
        out[20..24].copy_from_slice(&m_u32.to_le_bytes());
        out[24..28].copy_from_slice(&p_u32.to_le_bytes());
        out[28..32].copy_from_slice(&k_th_u32.to_le_bytes());
        out[32..36].copy_from_slice(&n_eq_u32.to_le_bytes());
        out[36..40].copy_from_slice(&meta_len_u32.to_le_bytes());
        out[40..44].copy_from_slice(&crc.to_le_bytes());
        out[44..48].copy_from_slice(&64u32.to_le_bytes());
        out[48..56].copy_from_slice(&payload_bytes_u64.to_le_bytes());
        out[56..64].fill(0u8);
        Ok(out)
    }

    /// Save this problem to disk in `.mpqpbin` (Version 1) binary format with CRC32.
    pub fn save_mpqpbin<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let bytes = self.to_mpqpbin_bytes()?;
        fs::write(path.as_ref(), bytes).map_err(|e| format!("{}: {e}", path.as_ref().display()))
    }
}

// ---------------------------------------------------------------------------
// Official `EMPQPSOL 1.0` Binary Format (`MAGIC = b"EMPSOL10"`, 80B header)
// ---------------------------------------------------------------------------

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take_u32(&mut self) -> Result<u32, String> {
        let next = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "offset overflow reading u32".to_string())?;
        if next > self.buf.len() {
            return Err("truncated EMPQPSOL payload reading u32".to_string());
        }
        let v = u32::from_le_bytes(self.buf[self.pos..next].try_into().unwrap());
        self.pos = next;
        Ok(v)
    }

    fn take_u64(&mut self) -> Result<u64, String> {
        let next = self
            .pos
            .checked_add(8)
            .ok_or_else(|| "offset overflow reading u64".to_string())?;
        if next > self.buf.len() {
            return Err("truncated EMPQPSOL payload reading u64".to_string());
        }
        let v = u64::from_le_bytes(self.buf[self.pos..next].try_into().unwrap());
        self.pos = next;
        Ok(v)
    }

    fn take_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, String> {
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| "u32 array byte count overflow".to_string())?;
        let next = self
            .pos
            .checked_add(bytes)
            .ok_or_else(|| "offset overflow reading u32 array".to_string())?;
        if next > self.buf.len() {
            return Err("truncated EMPQPSOL payload reading u32 array".to_string());
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = self.pos + 4 * i;
            out.push(u32::from_le_bytes(
                self.buf[off..off + 4].try_into().unwrap(),
            ));
        }
        self.pos = next;
        Ok(out)
    }

    fn take_u64_vec(&mut self, count: usize) -> Result<Vec<u64>, String> {
        let bytes = count
            .checked_mul(8)
            .ok_or_else(|| "u64 array byte count overflow".to_string())?;
        let next = self
            .pos
            .checked_add(bytes)
            .ok_or_else(|| "offset overflow reading u64 array".to_string())?;
        if next > self.buf.len() {
            return Err("truncated EMPQPSOL payload reading u64 array".to_string());
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = self.pos + 8 * i;
            out.push(u64::from_le_bytes(
                self.buf[off..off + 8].try_into().unwrap(),
            ));
        }
        self.pos = next;
        Ok(out)
    }

    fn take_f64_vec(&mut self, count: usize) -> Result<Vec<f64>, String> {
        let bytes = count
            .checked_mul(8)
            .ok_or_else(|| "f64 array byte count overflow".to_string())?;
        let next = self
            .pos
            .checked_add(bytes)
            .ok_or_else(|| "offset overflow reading f64 array".to_string())?;
        if next > self.buf.len() {
            return Err("truncated EMPQPSOL payload reading f64 array".to_string());
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = self.pos + 8 * i;
            let v = f64::from_le_bytes(self.buf[off..off + 8].try_into().unwrap());
            if !v.is_finite() {
                return Err("non-finite f64 in EMPQPSOL payload".to_string());
            }
            out.push(v);
        }
        self.pos = next;
        Ok(out)
    }
}

fn validate_csr(offsets: &[u64], n_rows: usize, total: u64, name: &str) -> Result<(), String> {
    let expected_len = n_rows
        .checked_add(1)
        .ok_or_else(|| format!("{name} CSR size overflow"))?;
    if offsets.len() != expected_len {
        return Err(format!("{name} CSR length mismatch"));
    }
    if offsets[0] != 0 {
        return Err(format!("{name} CSR must start at 0, got {}", offsets[0]));
    }
    for i in 0..n_rows {
        if offsets[i + 1] < offsets[i] {
            return Err(format!("{name} CSR not monotonic at {i}"));
        }
    }
    if offsets[n_rows] != total {
        return Err(format!(
            "{name} CSR terminal offset {} != expected {total}",
            offsets[n_rows]
        ));
    }
    Ok(())
}

fn validate_region_index_slice(
    slice: &[u32],
    m: usize,
    region: usize,
    kind: &str,
    scratch: &mut Vec<u32>,
) -> Result<(), String> {
    for &idx in slice {
        if (idx as usize) >= m {
            return Err(format!("{kind} index {idx} >= m ({m})"));
        }
    }
    if slice.len() <= 32 {
        for (k, &idx) in slice.iter().enumerate() {
            if slice[k + 1..].contains(&idx) {
                return Err(format!("duplicate {kind} index {idx} in region {region}"));
            }
        }
    } else {
        scratch.clear();
        scratch.extend_from_slice(slice);
        scratch.sort_unstable();
        for w in scratch.windows(2) {
            if w[0] == w[1] {
                return Err(format!(
                    "duplicate {kind} index {} in region {region}",
                    w[0]
                ));
            }
        }
    }
    Ok(())
}

fn push_f64_slice(dst: &mut Vec<u8>, slice: &[f64]) -> Result<(), String> {
    for &v in slice {
        if !v.is_finite() {
            return Err("cannot serialize non-finite f64 into EMPQPSOL 1.0".to_string());
        }
        dst.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

impl ExplicitSolution {
    /// Serialize into official `EMPQPSOL 1.0` bytes (`MAGIC = b"EMPSOL10"`, 80B header, IEEE CRC32).
    pub fn to_empqpsol_bytes(&self) -> Result<Vec<u8>, String> {
        if !self.min_norm_radius.is_finite() || self.min_norm_radius < R_MIN_FLOOR {
            return Err(format!(
                "invalid min_norm_radius {} (< R_MIN_FLOOR={R_MIN_FLOOR})",
                self.min_norm_radius
            ));
        }
        let n_u32 = u32::try_from(self.n).map_err(|_| "n exceeds u32")?;
        let m_u32 = u32::try_from(self.m).map_err(|_| "m exceeds u32")?;
        let p_u32 = u32::try_from(self.p).map_err(|_| "p exceeds u32")?;
        if self.n == 0 || self.p == 0 {
            return Err(format!("invalid dimensions n={}, p={}", self.n, self.p));
        }
        let nr = self.n_regions;
        let nh = self.b_reg.len();

        if self.theta_center.len() != self.p || self.theta_scale.len() != self.p {
            return Err("theta_center/theta_scale length != p".to_string());
        }
        if self.theta_scale.iter().any(|&s| !s.is_finite() || s < 0.0) {
            return Err("negative or non-finite theta_scale in ExplicitSolution".to_string());
        }
        validate_csr(&self.region_halfspace_offsets, nr, nh as u64, "halfspace")?;
        let nh_p = nh
            .checked_mul(self.p)
            .ok_or_else(|| "n_halfspaces * p overflow".to_string())?;
        if self.a_reg.len() != nh_p {
            return Err("a_reg length != n_halfspaces * p".to_string());
        }
        let nr_p = nr
            .checked_mul(self.p)
            .ok_or_else(|| "n_regions * p overflow".to_string())?;
        if self.cheb_centers.len() != nr_p
            || self.cheb_radii_norm.len() != nr
            || self.region_flags.len() != nr
        {
            return Err("region metadata length mismatch".to_string());
        }
        if self
            .cheb_radii_norm
            .iter()
            .any(|&r| !r.is_finite() || r < 0.0)
        {
            return Err("negative or non-finite cheb_radii_norm in ExplicitSolution".to_string());
        }
        for &fl in &self.region_flags {
            if !RegionFlags::is_valid_bits(fl) {
                return Err(format!("invalid RegionFlags bits {fl:#x}"));
            }
        }
        validate_csr(
            &self.active_offsets,
            nr,
            self.active_indices.len() as u64,
            "active_set",
        )?;
        for &idx in &self.active_indices {
            if (idx as usize) >= self.m {
                return Err(format!("active index {idx} >= m ({})", self.m));
            }
        }

        let mut sol_flags: u16 = 0;
        let has_primal = if self.f_z.is_empty() && self.g_z.is_empty() {
            false
        } else {
            let nr_np = nr_p
                .checked_mul(self.n)
                .ok_or_else(|| "n_regions * n * p overflow".to_string())?;
            let nr_n = nr
                .checked_mul(self.n)
                .ok_or_else(|| "n_regions * n overflow".to_string())?;
            if nr == 0 || self.f_z.len() != nr_np || self.g_z.len() != nr_n {
                return Err("primal law length mismatch".to_string());
            }
            true
        };
        if has_primal {
            sol_flags |= SOL_FLAG_HAS_PRIMAL_LAWS;
        }
        let mut ny_u32: u32 = 0;
        let mut aux_bytes: usize = 0;
        let add_bytes = |acc: usize, add: usize| -> Result<usize, String> {
            acc.checked_add(add)
                .ok_or_else(|| "EMPQPSOL payload size overflow".to_string())
        };
        let mul_bytes = |cnt: usize, elem: usize| -> Result<usize, String> {
            cnt.checked_mul(elem)
                .ok_or_else(|| "EMPQPSOL payload size overflow".to_string())
        };

        if let Some(aux) = &self.aux {
            if aux.has_duals {
                sol_flags |= SOL_FLAG_HAS_DUALS;
                let nd = aux.dual_indices.len();
                validate_csr(&aux.dual_offsets, nr, nd as u64, "duals")?;
                let nd_p = nd
                    .checked_mul(self.p)
                    .ok_or_else(|| "n_dual_total * p overflow".to_string())?;
                if aux.dual_f.len() != nd_p || aux.dual_g.len() != nd {
                    return Err("dual law length mismatch".to_string());
                }
                for &idx in &aux.dual_indices {
                    if (idx as usize) >= self.m {
                        return Err(format!("dual index {idx} >= m"));
                    }
                }
                aux_bytes = add_bytes(aux_bytes, 8)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(aux.dual_offsets.len(), 8)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nd, 4)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nd_p, 8)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nd, 8)?)?;
            }
            if aux.has_value_fn {
                sol_flags |= SOL_FLAG_HAS_VALUE_FN;
                let nr_pp = nr_p
                    .checked_mul(self.p)
                    .ok_or_else(|| "n_regions * p * p overflow".to_string())?;
                if aux.val_q.len() != nr_pp || aux.val_c.len() != nr_p || aux.val_d.len() != nr {
                    return Err("value_fn length mismatch".to_string());
                }
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nr_pp, 8)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nr_p, 8)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nr, 8)?)?;
            }
            if aux.has_output_map {
                if aux.ny == 0 {
                    return Err("has_output_map set with ny == 0".to_string());
                }
                sol_flags |= SOL_FLAG_HAS_OUTPUT_MAP;
                ny_u32 = u32::try_from(aux.ny).map_err(|_| "ny exceeds u32")?;
                let nr_ny = nr
                    .checked_mul(aux.ny)
                    .ok_or_else(|| "n_regions * ny overflow".to_string())?;
                let nr_ny_p = nr_ny
                    .checked_mul(self.p)
                    .ok_or_else(|| "n_regions * ny * p overflow".to_string())?;
                if aux.out_f.len() != nr_ny_p || aux.out_g.len() != nr_ny {
                    return Err("output_map length mismatch".to_string());
                }
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nr_ny_p, 8)?)?;
                aux_bytes = add_bytes(aux_bytes, mul_bytes(nr_ny, 8)?)?;
            }
        }

        let mut payload_len: usize = 0;
        payload_len = add_bytes(payload_len, mul_bytes(self.p, 16)?)?; // theta_center + theta_scale
        payload_len = add_bytes(
            payload_len,
            mul_bytes(self.region_halfspace_offsets.len(), 8)?,
        )?;
        payload_len = add_bytes(payload_len, mul_bytes(nh_p, 8)?)?;
        payload_len = add_bytes(payload_len, mul_bytes(nh, 8)?)?;
        payload_len = add_bytes(payload_len, mul_bytes(nr_p, 8)?)?;
        payload_len = add_bytes(payload_len, mul_bytes(nr, 8)?)?; // cheb_radii_norm
        payload_len = add_bytes(payload_len, mul_bytes(nr, 4)?)?; // region_flags
        payload_len = add_bytes(payload_len, 8)?; // n_active_total
        payload_len = add_bytes(payload_len, mul_bytes(self.active_offsets.len(), 8)?)?;
        payload_len = add_bytes(payload_len, mul_bytes(self.active_indices.len(), 4)?)?;
        if has_primal {
            payload_len = add_bytes(payload_len, mul_bytes(self.f_z.len(), 8)?)?;
            payload_len = add_bytes(payload_len, mul_bytes(self.g_z.len(), 8)?)?;
        }
        payload_len = add_bytes(payload_len, aux_bytes)?;
        if let SolveStatus::NumericalError { ref reason } = self.status {
            let rb_len = reason.len();
            let _ = u32::try_from(rb_len).map_err(|_| "reason too long")?;
            payload_len = add_bytes(payload_len, 4)?;
            payload_len = add_bytes(payload_len, rb_len)?;
        }

        let total_cap = EMPSOL10_HEADER_SIZE
            .checked_add(payload_len)
            .ok_or_else(|| "EMPQPSOL total size overflow".to_string())?;
        let mut out = Vec::with_capacity(total_cap);
        out.extend_from_slice(EMPSOL10_MAGIC); // 0..8
        out.extend_from_slice(&EMPSOL10_VERSION.to_le_bytes()); // 8..12
        out.extend_from_slice(&(EMPSOL10_HEADER_SIZE as u32).to_le_bytes()); // 12..16
        out.push(self.status.code()); // 16
        out.push(self.problem_class as u8); // 17
        out.extend_from_slice(&sol_flags.to_le_bytes()); // 18..20
        out.extend_from_slice(&n_u32.to_le_bytes()); // 20..24
        out.extend_from_slice(&m_u32.to_le_bytes()); // 24..28
        out.extend_from_slice(&p_u32.to_le_bytes()); // 28..32
        out.extend_from_slice(&ny_u32.to_le_bytes()); // 32..36
        out.extend_from_slice(&(nr as u64).to_le_bytes()); // 36..44
        out.extend_from_slice(&(nh as u64).to_le_bytes()); // 44..52
        out.extend_from_slice(&self.min_norm_radius.to_le_bytes()); // 52..60
        out.extend_from_slice(&(payload_len as u64).to_le_bytes()); // 60..68
        out.extend_from_slice(&0u32.to_le_bytes()); // 68..72 placeholder CRC32
        out.extend_from_slice(&[0u8; 8]); // 72..80 reserved zeros
        debug_assert_eq!(out.len(), EMPSOL10_HEADER_SIZE);

        push_f64_slice(&mut out, &self.theta_center)?;
        push_f64_slice(&mut out, &self.theta_scale)?;
        for &o in &self.region_halfspace_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        push_f64_slice(&mut out, &self.a_reg)?;
        push_f64_slice(&mut out, &self.b_reg)?;
        push_f64_slice(&mut out, &self.cheb_centers)?;
        push_f64_slice(&mut out, &self.cheb_radii_norm)?;
        for &fl in &self.region_flags {
            out.extend_from_slice(&fl.to_le_bytes());
        }
        out.extend_from_slice(&(self.active_indices.len() as u64).to_le_bytes());
        for &o in &self.active_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        for &idx in &self.active_indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
        if has_primal {
            push_f64_slice(&mut out, &self.f_z)?;
            push_f64_slice(&mut out, &self.g_z)?;
        }
        if let Some(aux) = &self.aux {
            if aux.has_duals {
                out.extend_from_slice(&(aux.dual_indices.len() as u64).to_le_bytes());
                for &o in &aux.dual_offsets {
                    out.extend_from_slice(&o.to_le_bytes());
                }
                for &idx in &aux.dual_indices {
                    out.extend_from_slice(&idx.to_le_bytes());
                }
                push_f64_slice(&mut out, &aux.dual_f)?;
                push_f64_slice(&mut out, &aux.dual_g)?;
            }
            if aux.has_value_fn {
                push_f64_slice(&mut out, &aux.val_q)?;
                push_f64_slice(&mut out, &aux.val_c)?;
                push_f64_slice(&mut out, &aux.val_d)?;
            }
            if aux.has_output_map {
                push_f64_slice(&mut out, &aux.out_f)?;
                push_f64_slice(&mut out, &aux.out_g)?;
            }
        }
        if let SolveStatus::NumericalError { ref reason } = self.status {
            let rb = reason.as_bytes();
            let rlen = rb.len() as u32;
            out.extend_from_slice(&rlen.to_le_bytes());
            out.extend_from_slice(rb);
        }
        debug_assert_eq!(out.len(), total_cap);

        let crc = empsol10_crc32(&out);
        out[68..72].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Save official `EMPQPSOL 1.0` file to disk.
    pub fn save_empqpsol<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let bytes = self.to_empqpsol_bytes()?;
        fs::write(path.as_ref(), bytes).map_err(|e| format!("{}: {e}", path.as_ref().display()))
    }

    /// Deserialize official `EMPQPSOL 1.0` bytes with strict CRC32, reserved-zero, flags,
    /// finiteness, overflow, CSR, and bounds validation.
    pub fn from_empqpsol_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < EMPSOL10_HEADER_SIZE {
            return Err("truncated EMPQPSOL 1.0 header".to_string());
        }
        if &raw[0..8] != EMPSOL10_MAGIC {
            return Err("invalid EMPQPSOL 1.0 magic".to_string());
        }
        let u32_at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(raw[o..o + 8].try_into().unwrap());
        let u16_at = |o: usize| u16::from_le_bytes(raw[o..o + 2].try_into().unwrap());

        let version = u32_at(8);
        if version != EMPSOL10_VERSION {
            return Err(format!("unsupported EMPQPSOL version {version}"));
        }
        let header_size = u32_at(12) as usize;
        if header_size != EMPSOL10_HEADER_SIZE {
            return Err(format!("invalid EMPQPSOL header_size {header_size}"));
        }
        if raw[72..80].iter().any(|&b| b != 0) {
            return Err("non-zero reserved bytes in EMPQPSOL 1.0 header".to_string());
        }
        let payload_bytes = usize::try_from(u64_at(60))
            .map_err(|_| "EMPQPSOL payload_bytes exceeds usize".to_string())?;
        let expected_len = EMPSOL10_HEADER_SIZE
            .checked_add(payload_bytes)
            .ok_or_else(|| "EMPQPSOL total size overflow".to_string())?;
        if raw.len() != expected_len {
            return Err(format!(
                "EMPQPSOL length mismatch ({} != {expected_len})",
                raw.len()
            ));
        }

        // Verify IEEE CRC32 over header-without-CRC + payload BEFORE any allocation.
        let stored_crc = u32_at(68);
        let actual_crc = empsol10_crc32(raw);
        if stored_crc != actual_crc {
            return Err(format!(
                "EMPQPSOL CRC32 mismatch (stored={stored_crc:#010x}, actual={actual_crc:#010x})"
            ));
        }

        let status_code = raw[16];
        if status_code > 9 {
            return Err(format!("invalid SolveStatus code {status_code}"));
        }
        let class_code = raw[17];
        let problem_class = ProblemClass::from_u8(class_code)
            .ok_or_else(|| format!("invalid problem_class code {class_code}"))?;
        let sol_flags = u16_at(18);
        if (sol_flags & !SOL_FLAG_VALID_MASK) != 0 {
            return Err(format!("invalid EMPQPSOL flags {sol_flags:#x}"));
        }

        let n = u32_at(20) as usize;
        let m = u32_at(24) as usize;
        let p = u32_at(28) as usize;
        let ny = u32_at(32) as usize;
        let n_regions =
            usize::try_from(u64_at(36)).map_err(|_| "n_regions exceeds usize".to_string())?;
        let n_halfspaces =
            usize::try_from(u64_at(44)).map_err(|_| "n_halfspaces exceeds usize".to_string())?;
        let min_norm_radius = f64::from_le_bytes(raw[52..60].try_into().unwrap());
        if !min_norm_radius.is_finite() || min_norm_radius < R_MIN_FLOOR {
            return Err(format!(
                "invalid min_norm_radius {min_norm_radius} (< R_MIN_FLOOR={R_MIN_FLOOR})"
            ));
        }
        if n == 0 || p == 0 {
            return Err(format!("invalid dimensions n={n}, p={p}"));
        }
        if (sol_flags & SOL_FLAG_HAS_OUTPUT_MAP) == 0 && ny != 0 {
            return Err("non-zero ny without HAS_OUTPUT_MAP flag".to_string());
        }
        if (sol_flags & SOL_FLAG_HAS_OUTPUT_MAP) != 0 && ny == 0 {
            return Err("HAS_OUTPUT_MAP flag set with ny == 0".to_string());
        }

        let mut rd = ByteReader::new(&raw[EMPSOL10_HEADER_SIZE..]);
        let theta_center = rd.take_f64_vec(p)?;
        let theta_scale = rd.take_f64_vec(p)?;
        if theta_scale.iter().any(|&s| !s.is_finite() || s < 0.0) {
            return Err("negative or non-finite theta_scale in EMPQPSOL payload".to_string());
        }

        let nr_plus_1 = n_regions
            .checked_add(1)
            .ok_or_else(|| "n_regions + 1 overflow".to_string())?;
        let region_halfspace_offsets = rd.take_u64_vec(nr_plus_1)?;
        validate_csr(
            &region_halfspace_offsets,
            n_regions,
            n_halfspaces as u64,
            "halfspace",
        )?;

        let nh_p = n_halfspaces
            .checked_mul(p)
            .ok_or_else(|| "n_halfspaces * p overflow".to_string())?;
        let a_reg = rd.take_f64_vec(nh_p)?;
        let b_reg = rd.take_f64_vec(n_halfspaces)?;

        let nr_p = n_regions
            .checked_mul(p)
            .ok_or_else(|| "n_regions * p overflow".to_string())?;
        let cheb_centers = rd.take_f64_vec(nr_p)?;
        let cheb_radii_norm = rd.take_f64_vec(n_regions)?;
        if cheb_radii_norm.iter().any(|&r| !r.is_finite() || r < 0.0) {
            return Err("negative or non-finite cheb_radii_norm in EMPQPSOL payload".to_string());
        }
        let region_flags = rd.take_u32_vec(n_regions)?;
        for &fl in &region_flags {
            if !RegionFlags::is_valid_bits(fl) {
                return Err(format!("invalid RegionFlags {fl:#x} in payload"));
            }
        }

        let n_active_total = usize::try_from(rd.take_u64()?)
            .map_err(|_| "n_active_total exceeds usize".to_string())?;
        let active_offsets = rd.take_u64_vec(nr_plus_1)?;
        validate_csr(
            &active_offsets,
            n_regions,
            n_active_total as u64,
            "active_set",
        )?;
        let active_indices = rd.take_u32_vec(n_active_total)?;
        let mut idx_scratch: Vec<u32> = Vec::new();
        for r in 0..n_regions {
            let a0 = active_offsets[r] as usize;
            let a1 = active_offsets[r + 1] as usize;
            validate_region_index_slice(&active_indices[a0..a1], m, r, "active", &mut idx_scratch)?;
        }

        let (f_z, g_z) = if (sol_flags & SOL_FLAG_HAS_PRIMAL_LAWS) != 0 {
            let nr_np = nr_p
                .checked_mul(n)
                .ok_or_else(|| "n_regions * n * p overflow".to_string())?;
            let nr_n = n_regions
                .checked_mul(n)
                .ok_or_else(|| "n_regions * n overflow".to_string())?;
            (rd.take_f64_vec(nr_np)?, rd.take_f64_vec(nr_n)?)
        } else {
            (Vec::new(), Vec::new())
        };

        let has_duals = (sol_flags & SOL_FLAG_HAS_DUALS) != 0;
        let has_value_fn = (sol_flags & SOL_FLAG_HAS_VALUE_FN) != 0;
        let has_output_map = (sol_flags & SOL_FLAG_HAS_OUTPUT_MAP) != 0;
        let aux = if has_duals || has_value_fn || has_output_map {
            let mut a = ExplicitAuxData {
                has_duals,
                has_value_fn,
                has_output_map,
                ny,
                ..ExplicitAuxData::default()
            };
            if has_duals {
                let nd = usize::try_from(rd.take_u64()?)
                    .map_err(|_| "n_dual_total exceeds usize".to_string())?;
                a.dual_offsets = rd.take_u64_vec(nr_plus_1)?;
                validate_csr(&a.dual_offsets, n_regions, nd as u64, "duals")?;
                a.dual_indices = rd.take_u32_vec(nd)?;
                for r in 0..n_regions {
                    let d0 = a.dual_offsets[r] as usize;
                    let d1 = a.dual_offsets[r + 1] as usize;
                    validate_region_index_slice(
                        &a.dual_indices[d0..d1],
                        m,
                        r,
                        "dual",
                        &mut idx_scratch,
                    )?;
                }
                let nd_p = nd
                    .checked_mul(p)
                    .ok_or_else(|| "n_dual_total * p overflow".to_string())?;
                a.dual_f = rd.take_f64_vec(nd_p)?;
                a.dual_g = rd.take_f64_vec(nd)?;
            }
            if has_value_fn {
                let nr_pp = nr_p
                    .checked_mul(p)
                    .ok_or_else(|| "n_regions * p * p overflow".to_string())?;
                a.val_q = rd.take_f64_vec(nr_pp)?;
                a.val_c = rd.take_f64_vec(nr_p)?;
                a.val_d = rd.take_f64_vec(n_regions)?;
            }
            if has_output_map {
                let nr_ny = n_regions
                    .checked_mul(ny)
                    .ok_or_else(|| "n_regions * ny overflow".to_string())?;
                let nr_ny_p = nr_ny
                    .checked_mul(p)
                    .ok_or_else(|| "n_regions * ny * p overflow".to_string())?;
                a.out_f = rd.take_f64_vec(nr_ny_p)?;
                a.out_g = rd.take_f64_vec(nr_ny)?;
            }
            Some(a)
        } else {
            None
        };

        let reason = if status_code == 9 {
            let rlen = rd.take_u32()? as usize;
            if rlen > rd.remaining() {
                return Err("truncated NumericalError reason".to_string());
            }
            let s = String::from_utf8(rd.buf[rd.pos..rd.pos + rlen].to_vec())
                .map_err(|_| "invalid UTF-8 in NumericalError reason".to_string())?;
            rd.pos += rlen;
            Some(s)
        } else {
            None
        };

        if rd.remaining() != 0 {
            return Err(format!(
                "unexpected trailing bytes in EMPQPSOL payload ({} remaining)",
                rd.remaining()
            ));
        }

        let status = SolveStatus::from_code(status_code, reason)
            .ok_or_else(|| format!("invalid SolveStatus code {status_code}"))?;

        Ok(Self {
            status,
            problem_class,
            n,
            m,
            p,
            min_norm_radius,
            theta_center,
            theta_scale,
            n_regions,
            region_halfspace_offsets,
            a_reg,
            b_reg,
            cheb_centers,
            cheb_radii_norm,
            region_flags,
            active_offsets,
            active_indices,
            f_z,
            g_z,
            aux,
            diagnostics: SolveDiagnostics::default(),
        })
    }

    /// Load official `EMPQPSOL 1.0` file from disk.
    pub fn load_empqpsol<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw =
            fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Self::from_empqpsol_bytes(&raw)
    }
}

#[cfg(test)]
mod io_format_validation_tests {
    use super::*;

    fn minimal_valid_mpqpbin(reserved: [u8; 8]) -> Vec<u8> {
        let mut payload = Vec::new();
        for v in [2.0f64, 0.0, -1.0, 1.0, 0.5, 0.0, -1.0, 1.0] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let crc = crc32_ieee(&payload);
        let mut out = Vec::with_capacity(64 + payload.len());
        out.extend_from_slice(b"MPQPBIN\0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&FLAG_ROW_MAJOR.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // n
        out.extend_from_slice(&1u32.to_le_bytes()); // m
        out.extend_from_slice(&1u32.to_le_bytes()); // p
        out.extend_from_slice(&0u32.to_le_bytes()); // k_th
        out.extend_from_slice(&0u32.to_le_bytes()); // n_eq
        out.extend_from_slice(&0u32.to_le_bytes()); // meta_len
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&64u32.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&reserved);
        out.extend_from_slice(&payload);
        out
    }

    fn minimal_solution() -> ExplicitSolution {
        ExplicitSolution {
            status: SolveStatus::Solved,
            problem_class: ProblemClass::StrictConvexQp,
            n: 1,
            m: 1,
            p: 1,
            min_norm_radius: crate::types::R_MIN,
            theta_center: vec![0.0],
            theta_scale: vec![1.0],
            n_regions: 1,
            region_halfspace_offsets: vec![0, 2],
            a_reg: vec![1.0, -1.0],
            b_reg: vec![1.0, 1.0],
            cheb_centers: vec![0.0],
            cheb_radii_norm: vec![1.0],
            region_flags: vec![0],
            active_offsets: vec![0, 0],
            active_indices: Vec::new(),
            f_z: vec![0.5],
            g_z: vec![0.0],
            aux: None,
            diagnostics: SolveDiagnostics::default(),
        }
    }

    #[test]
    fn mpqpbin_rejects_nonzero_reserved_header_bytes() {
        let ok = minimal_valid_mpqpbin([0u8; 8]);
        assert!(MpqpRaw::from_mpqpbin_bytes(&ok, "ok").is_ok());

        for idx in 0..8 {
            let mut resv = [0u8; 8];
            resv[idx] = 1;
            let bad = minimal_valid_mpqpbin(resv);
            assert!(
                MpqpRaw::from_mpqpbin_bytes(&bad, "bad_resv").is_err(),
                "non-zero reserved byte {idx} must be rejected"
            );
        }
        // All official empqp-bench v1.0 informational flag bits (bits 1..4) must be accepted.
        for extra in [
            FLAG_STRICT_CONVEX,
            FLAG_POINT_SYMMETRIC,
            FLAG_HAS_POLYHEDRAL_THETA,
            FLAG_HAS_EQ,
            MPQPBIN_KNOWN_FLAGS_MASK,
        ] {
            let mut b = minimal_valid_mpqpbin([0u8; 8]);
            let f: u32 = FLAG_ROW_MAJOR | extra;
            b[12..16].copy_from_slice(&f.to_le_bytes());
            let parsed = MpqpRaw::from_mpqpbin_bytes(&b, "known_flags")
                .expect("known MPQPBIN informational flag bits 1..4 must be accepted");
            assert_eq!(parsed.flags, f);
        }
        for unknown in [1u32 << 5, 0x8000_0000] {
            let mut b = minimal_valid_mpqpbin([0u8; 8]);
            let f: u32 = FLAG_ROW_MAJOR | unknown;
            b[12..16].copy_from_slice(&f.to_le_bytes());
            assert!(
                MpqpRaw::from_mpqpbin_bytes(&b, "bad_flags").is_err(),
                "unknown MPQPBIN flags bit {unknown:#x} must be rejected"
            );
        }
    }

    #[test]
    fn empqpsol_rejects_inconsistent_output_map_and_primal_law_lengths() {
        let mut sol = minimal_solution();
        sol.f_z.push(1.0); // mismatched length vs n_regions * n * p
        assert!(sol.to_empqpsol_bytes().is_err());

        let mut sol_ny0 = minimal_solution();
        sol_ny0.aux = Some(ExplicitAuxData {
            has_output_map: true,
            ny: 0,
            ..ExplicitAuxData::default()
        });
        assert!(sol_ny0.to_empqpsol_bytes().is_err());

        // Wire-level: HAS_OUTPUT_MAP set with ny == 0 and valid recomputed CRC32 must be rejected.
        let mut wire = minimal_solution().to_empqpsol_bytes().unwrap();
        let flags = u16::from_le_bytes(wire[18..20].try_into().unwrap()) | SOL_FLAG_HAS_OUTPUT_MAP;
        wire[18..20].copy_from_slice(&flags.to_le_bytes());
        wire[32..36].copy_from_slice(&0u32.to_le_bytes());
        let crc = empsol10_crc32(&wire);
        wire[68..72].copy_from_slice(&crc.to_le_bytes());
        assert!(ExplicitSolution::from_empqpsol_bytes(&wire).is_err());

        // Zero dimensions, negative theta_scale, and negative cheb_radii_norm must be rejected on serialize.
        let mut sol_n0 = minimal_solution();
        sol_n0.n = 0;
        assert!(sol_n0.to_empqpsol_bytes().is_err());

        let mut sol_p0 = minimal_solution();
        sol_p0.p = 0;
        assert!(sol_p0.to_empqpsol_bytes().is_err());

        let mut sol_neg_scale = minimal_solution();
        sol_neg_scale.theta_scale[0] = -1.0;
        assert!(sol_neg_scale.to_empqpsol_bytes().is_err());

        let mut sol_neg_rad = minimal_solution();
        sol_neg_rad.cheb_radii_norm[0] = -0.1;
        assert!(sol_neg_rad.to_empqpsol_bytes().is_err());
    }

    #[test]
    fn mpqpbin_roundtrip_with_eq_polytope_and_meta() {
        let orig = MpqpRaw {
            n: 2,
            m: 3,
            p: 2,
            k_th: 1,
            n_eq: 1,
            flags: FLAG_ROW_MAJOR,
            h: vec![2.0, 0.5, 0.5, 3.0],
            f: vec![0.1, -0.2],
            f_th: vec![1.0, 0.0, 0.0, -1.0],
            a: vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            b: vec![0.5, 1.0, 1.0],
            b_th: vec![0.1, -0.1, 0.2, 0.0, 0.0, 0.3],
            thmin: vec![-2.0, -1.5],
            thmax: vec![2.0, 1.5],
            ath: vec![1.0, 1.0],
            bth: vec![2.5],
            eq: vec![0],
            meta_json: r#"{"name":"roundtrip_test"}"#.to_string(),
        };
        let bytes = orig.to_mpqpbin_bytes().expect("serialize mpqpbin");
        let parsed = MpqpRaw::from_mpqpbin_bytes(&bytes, "rt").expect("parse mpqpbin");
        assert_eq!(parsed, orig);
    }
}
