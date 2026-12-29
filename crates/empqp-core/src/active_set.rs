//! Compact four-tier active-set bitset representation (`U64`, `U128`, `U256`, `Dyn`).
//!
//! # Architectural Boundary
//! Represents subsets of inequality indices `0..m` with inline stack storage up to `m <= 256`
//! and heap-allocated 64-bit word slices for `m > 256`. Provides canonical equality, hashing,
//! lexicographic word ordering, single-bit transitions, and sorted ascending bit iteration
//! without per-query heap allocation.
//!
//! # Key Types
//! - [`ActiveSetKey`]: Four-tier bitset enum (`U64`, `U128`, `U256`, `Dyn`) determined solely by capacity `m`.
//! - [`ActiveSetBitIter`]: Zero-allocation iterator yielding set bit indices in strictly ascending order via `trailing_zeros`.
//!
//! # Core Functions & Data Flow
//! - [`ActiveSetKey::empty`] & [`ActiveSetKey::from_indices`]: Construct empty or populated keys for `m` inequalities.
//! - [`ActiveSetKey::with_inserted`], [`ActiveSetKey::with_removed`], & [`ActiveSetKey::flipped`]:
//!   Immutable 1-bit active-set transitions during neighbor expansion.
//! - [`ActiveSetKey::iter_bits`] & [`ActiveSetKey::write_usize_indices`]: Enumerate active row indices into KKT workspaces.

/// 4-tier compact active-set bitset key (`U64`, `U128`, `U256`, `Dyn`).
///
/// `U128` stores `[lo, hi]` as `[u64; 2]` so `align_of::<ActiveSetKey>() == 8` and
/// `size_of::<ActiveSetKey>() == 40` (eliminating Rust 1.77+ 16-byte `u128` alignment padding).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ActiveSetKey {
    U64(u64),
    U128([u64; 2]),
    U256([u64; 4]),
    Dyn(Box<[u64]>),
}

const _: () = assert!(std::mem::align_of::<ActiveSetKey>() == 8);
const _: () = assert!(std::mem::size_of::<ActiveSetKey>() == 40);

impl ActiveSetKey {
    /// Zero-cost constructor from a `u128` bitmask (`[lo, hi]`).
    #[inline(always)]
    pub const fn from_u128(w: u128) -> Self {
        Self::U128([w as u64, (w >> 64) as u64])
    }

    /// Zero-cost conversion of `U128([lo, hi])` back to `u128`.
    #[inline(always)]
    pub const fn as_u128(&self) -> Option<u128> {
        match *self {
            Self::U128([lo, hi]) => Some((lo as u128) | ((hi as u128) << 64)),
            _ => None,
        }
    }

    /// Construct an empty key sized for `m` inequality constraints.
    #[inline]
    pub fn empty(m: usize) -> Self {
        if m <= 64 {
            Self::U64(0)
        } else if m <= 128 {
            Self::U128([0; 2])
        } else if m <= 256 {
            Self::U256([0; 4])
        } else {
            let words = m.div_ceil(64);
            Self::Dyn(vec![0u64; words].into_boxed_slice())
        }
    }

    pub fn from_indices(m: usize, indices: &[usize]) -> Self {
        let mut key = Self::empty(m);
        for &bit in indices {
            key = key.with_inserted(bit);
        }
        key
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U64(w) => w.count_ones() as usize,
            Self::U128(ws) => (ws[0].count_ones() + ws[1].count_ones()) as usize,
            Self::U256(ws) => ws.iter().map(|w| w.count_ones() as usize).sum(),
            Self::Dyn(ws) => ws.iter().map(|w| w.count_ones() as usize).sum(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn contains(&self, bit: usize) -> bool {
        match self {
            Self::U64(w) => bit < 64 && ((*w >> bit) & 1) != 0,
            Self::U128(ws) => bit < 128 && ((ws[bit >> 6] >> (bit & 63)) & 1) != 0,
            Self::U256(ws) => bit < 256 && ((ws[bit >> 6] >> (bit & 63)) & 1) != 0,
            Self::Dyn(ws) => {
                let word = bit >> 6;
                word < ws.len() && ((ws[word] >> (bit & 63)) & 1) != 0
            }
        }
    }

    #[inline]
    pub fn with_inserted(&self, bit: usize) -> Self {
        match self {
            Self::U64(w) => {
                debug_assert!(bit < 64, "bit {bit} out of range for U64");
                Self::U64(*w | (1u64 << bit))
            }
            Self::U128(ws) => {
                debug_assert!(bit < 128, "bit {bit} out of range for U128");
                let mut next = *ws;
                next[bit >> 6] |= 1u64 << (bit & 63);
                Self::U128(next)
            }
            Self::U256(ws) => {
                debug_assert!(bit < 256, "bit {bit} out of range for U256");
                let mut next = *ws;
                next[bit >> 6] |= 1u64 << (bit & 63);
                Self::U256(next)
            }
            Self::Dyn(ws) => {
                let word = bit >> 6;
                debug_assert!(word < ws.len(), "bit {bit} out of range for Dyn");
                let mut next = ws.clone();
                next[word] |= 1u64 << (bit & 63);
                Self::Dyn(next)
            }
        }
    }

    #[inline]
    pub fn with_removed(&self, bit: usize) -> Self {
        match self {
            Self::U64(w) => {
                debug_assert!(bit < 64, "bit {bit} out of range for U64");
                Self::U64(*w & !(1u64 << bit))
            }
            Self::U128(ws) => {
                debug_assert!(bit < 128, "bit {bit} out of range for U128");
                let mut next = *ws;
                next[bit >> 6] &= !(1u64 << (bit & 63));
                Self::U128(next)
            }
            Self::U256(ws) => {
                debug_assert!(bit < 256, "bit {bit} out of range for U256");
                let mut next = *ws;
                next[bit >> 6] &= !(1u64 << (bit & 63));
                Self::U256(next)
            }
            Self::Dyn(ws) => {
                let word = bit >> 6;
                debug_assert!(word < ws.len(), "bit {bit} out of range for Dyn");
                let mut next = ws.clone();
                next[word] &= !(1u64 << (bit & 63));
                Self::Dyn(next)
            }
        }
    }

    #[inline]
    pub fn flipped(&self, bit: usize) -> Self {
        match self {
            Self::U64(w) => {
                debug_assert!(bit < 64, "bit {bit} out of range for U64");
                Self::U64(*w ^ (1u64 << bit))
            }
            Self::U128(ws) => {
                debug_assert!(bit < 128, "bit {bit} out of range for U128");
                let mut next = *ws;
                next[bit >> 6] ^= 1u64 << (bit & 63);
                Self::U128(next)
            }
            Self::U256(ws) => {
                debug_assert!(bit < 256, "bit {bit} out of range for U256");
                let mut next = *ws;
                next[bit >> 6] ^= 1u64 << (bit & 63);
                Self::U256(next)
            }
            Self::Dyn(ws) => {
                let word = bit >> 6;
                debug_assert!(word < ws.len(), "bit {bit} out of range for Dyn");
                let mut next = ws.clone();
                next[word] ^= 1u64 << (bit & 63);
                Self::Dyn(next)
            }
        }
    }

    #[inline]
    pub fn iter_bits(&self) -> ActiveSetBitIter<'_> {
        match self {
            Self::U64(w) => ActiveSetBitIter {
                words: ActiveSetWords::Inline([*w, 0, 0, 0], 1),
                word_idx: 0,
                cur_word: *w,
            },
            Self::U128(ws) => ActiveSetBitIter {
                words: ActiveSetWords::Inline([ws[0], ws[1], 0, 0], 2),
                word_idx: 0,
                cur_word: ws[0],
            },
            Self::U256(ws) => ActiveSetBitIter {
                words: ActiveSetWords::Inline(*ws, 4),
                word_idx: 0,
                cur_word: ws[0],
            },
            Self::Dyn(ws) => ActiveSetBitIter {
                words: ActiveSetWords::Slice(ws),
                word_idx: 0,
                cur_word: ws.first().copied().unwrap_or(0),
            },
        }
    }

    /// Write set bit indices in strictly ascending order into `out` (zero heap allocations when `out` has capacity).
    #[inline]
    pub fn write_usize_indices(&self, out: &mut Vec<usize>) {
        out.clear();
        match self {
            Self::U64(mut w) => {
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    out.push(tz);
                }
            }
            Self::U128(ws) => {
                let mut lo = ws[0];
                while lo != 0 {
                    let tz = lo.trailing_zeros() as usize;
                    lo &= lo - 1;
                    out.push(tz);
                }
                let mut hi = ws[1];
                while hi != 0 {
                    let tz = hi.trailing_zeros() as usize;
                    hi &= hi - 1;
                    out.push(64 + tz);
                }
            }
            Self::U256(ws) => {
                for (wi, &word) in ws.iter().enumerate() {
                    let mut w = word;
                    let base = wi << 6;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        w &= w - 1;
                        out.push(base + tz);
                    }
                }
            }
            Self::Dyn(ws) => {
                for (wi, &word) in ws.iter().enumerate() {
                    let mut w = word;
                    let base = wi << 6;
                    while w != 0 {
                        let tz = w.trailing_zeros() as usize;
                        w &= w - 1;
                        out.push(base + tz);
                    }
                }
            }
        }
    }

    pub fn to_vec_usize(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.len());
        self.write_usize_indices(&mut out);
        out
    }
}

enum ActiveSetWords<'a> {
    Inline([u64; 4], usize),
    Slice(&'a [u64]),
}

impl<'a> ActiveSetWords<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, n) => *n,
            Self::Slice(s) => s.len(),
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> u64 {
        match self {
            Self::Inline(arr, _) => arr[idx],
            Self::Slice(s) => s[idx],
        }
    }
}

/// Ascending iterator over set bit indices in an `ActiveSetKey`.
pub struct ActiveSetBitIter<'a> {
    words: ActiveSetWords<'a>,
    word_idx: usize,
    cur_word: u64,
}

impl<'a> Iterator for ActiveSetBitIter<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cur_word == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.cur_word = self.words.get(self.word_idx);
        }
        let tz = self.cur_word.trailing_zeros() as usize;
        self.cur_word &= self.cur_word - 1;
        Some((self.word_idx << 6) + tz)
    }
}
