//! Fixed-width 256-bit unsigned integer for exact ROBDD model counting (`#SAT`).
//!
//! Uses four little-endian `u64` limbs (`[u64; 4]`) with checked arithmetic and
//! exact base-10 formatting so 4-argument `i32` domains (`2^128`) never overflow
//! `u128` or lose precision in JSON serialization.

use std::cmp::Ordering;
use std::fmt::{self, Write as _};

/// Exact 256-bit unsigned integer stored in little-endian limb order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct U256(pub [u64; 4]);

impl U256 {
    pub const ZERO: Self = Self([0, 0, 0, 0]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0])
    }

    #[inline]
    pub const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0])
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }

    /// Returns `2^exp` if `exp < 256`, otherwise `None`.
    pub const fn pow2(exp: u32) -> Option<Self> {
        if exp >= 256 {
            return None;
        }
        let mut limbs = [0u64; 4];
        limbs[(exp / 64) as usize] = 1u64 << (exp % 64);
        Some(Self(limbs))
    }

    /// Checked addition returning `None` on overflow past `2^256 - 1`.
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 4];
        let mut carry = 0u64;
        let mut i = 0usize;
        while i < 4 {
            let (s1, c1) = self.0[i].overflowing_add(rhs.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            out[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        if carry != 0 { None } else { Some(Self(out)) }
    }

    /// Checked subtraction returning `None` on underflow (`self < rhs`).
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let mut out = [0u64; 4];
        let mut borrow = 0u64;
        let mut i = 0usize;
        while i < 4 {
            let (d1, b1) = self.0[i].overflowing_sub(rhs.0[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = (b1 as u64) + (b2 as u64);
            i += 1;
        }
        if borrow != 0 { None } else { Some(Self(out)) }
    }

    /// Checked left shift by `shift` bits, returning `None` if any `1` bit would shift past bit 255.
    pub const fn checked_shl(self, shift: u32) -> Option<Self> {
        if self.is_zero() || shift == 0 {
            return Some(self);
        }
        if shift >= 256 {
            return None;
        }
        let limb_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;

        // Verify no non-zero limbs are shifted completely out.
        let mut hi = 4 - limb_shift;
        while hi < 4 {
            if self.0[hi] != 0 {
                return None;
            }
            hi += 1;
        }

        let mut out = [0u64; 4];
        if bit_shift == 0 {
            let mut i = 0usize;
            while i + limb_shift < 4 {
                out[i + limb_shift] = self.0[i];
                i += 1;
            }
            return Some(Self(out));
        }

        // Check top bits of the highest surviving limb for overflow.
        let top_src = 3 - limb_shift;
        if (self.0[top_src] >> (64 - bit_shift)) != 0 {
            return None;
        }

        let mut i = 0usize;
        while i + limb_shift < 4 {
            let lo_part = self.0[i] << bit_shift;
            let hi_part = if i > 0 {
                self.0[i - 1] >> (64 - bit_shift)
            } else {
                0
            };
            out[i + limb_shift] = lo_part | hi_part;
            i += 1;
        }
        Some(Self(out))
    }

    /// Formats the exact unsigned integer in base 10.
    pub fn to_decimal_string(self) -> String {
        const RADIX: u128 = 1_000_000_000;
        if self.is_zero() {
            return "0".to_string();
        }
        let mut limbs = self.0;
        let mut chunks: Vec<u32> = Vec::with_capacity(9);

        while limbs[0] != 0 || limbs[1] != 0 || limbs[2] != 0 || limbs[3] != 0 {
            let mut rem: u128 = 0;
            for idx in (0..4).rev() {
                let cur = (rem << 64) | u128::from(limbs[idx]);
                limbs[idx] = (cur / RADIX) as u64;
                rem = cur % RADIX;
            }
            chunks.push(rem as u32);
        }

        let mut out = String::with_capacity(chunks.len() * 9);
        if let Some(&top) = chunks.last() {
            out.push_str(&top.to_string());
            for &chunk in chunks[..chunks.len() - 1].iter().rev() {
                let _ = write!(&mut out, "{chunk:09}");
            }
        }
        out
    }
}

impl Ord for U256 {
    fn cmp(&self, other: &Self) -> Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&other.0[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }
}

impl PartialOrd for U256 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_decimal_string())
    }
}
