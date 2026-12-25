//! Width-generic bit-precise symbolic integer arithmetic over [`BddManager`].
//!
//! Supports `W = 32` (`i32`) and `W = 64` (`i64`) following WebAssembly core numerical
//! semantics (two's-complement modular wraparound, `count & (W - 1)` shifts/rotates,
//! and `i32` Boolean comparison results).

use crate::bdd::{BddError, BddManager, Edge};

/// Width-generic symbolic word (`bits[0]` = LSB, `bits[W - 1]` = MSB / sign bit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymWord<const W: usize> {
    pub bits: [Edge; W],
}

impl<const W: usize> SymWord<W> {
    pub fn from_const(val: u64) -> Self {
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = if ((val >> i) & 1) != 0 {
                Edge::TRUE
            } else {
                Edge::FALSE
            };
        }
        Self { bits }
    }

    /// Returns the concrete `u64` value if every bit is a constant terminal.
    pub fn as_const(&self) -> Option<u64> {
        let mut acc = 0u64;
        for (i, &bit) in self.bits.iter().enumerate() {
            if bit.is_true() {
                acc |= 1u64 << i;
            } else if !bit.is_false() {
                return None;
            }
        }
        Some(acc)
    }

    /// Builds a 1-bit Boolean `SymWord<W>` (bit 0 = `cond`, upper bits = `FALSE`).
    pub fn from_bool(cond: Edge) -> Self {
        let mut bits = [Edge::FALSE; W];
        bits[0] = cond;
        Self { bits }
    }

    /// Returns `Edge` that is true iff this word is nonzero (`self != 0`).
    pub fn is_nonzero(&self, bdd: &mut BddManager) -> Result<Edge, BddError> {
        let mut acc = Edge::FALSE;
        for &b in &self.bits {
            acc = bdd.or(acc, b)?;
        }
        Ok(acc)
    }

    /// Returns `Edge` that is true iff this word is strictly zero (`self == 0`).
    pub fn is_zero(&self, bdd: &mut BddManager) -> Result<Edge, BddError> {
        Ok(self.is_nonzero(bdd)?.negate())
    }

    /// Returns `Edge` that is true iff any bit above bit 0 is nonzero (`(self & !1) != 0`).
    pub fn has_high_bits(&self, bdd: &mut BddManager) -> Result<Edge, BddError> {
        let mut acc = Edge::FALSE;
        for &b in &self.bits[1..] {
            acc = bdd.or(acc, b)?;
        }
        Ok(acc)
    }

    /// Bitwise `ITE(cond, when_true, when_false)`.
    pub fn select(
        bdd: &mut BddManager,
        cond: Edge,
        when_true: &Self,
        when_false: &Self,
    ) -> Result<Self, BddError> {
        if cond.is_true() {
            return Ok(*when_true);
        }
        if cond.is_false() {
            return Ok(*when_false);
        }
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = bdd.ite(cond, when_true.bits[i], when_false.bits[i])?;
        }
        Ok(Self { bits })
    }

    pub fn bitand(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = bdd.and(self.bits[i], rhs.bits[i])?;
        }
        Ok(Self { bits })
    }

    pub fn bitor(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = bdd.or(self.bits[i], rhs.bits[i])?;
        }
        Ok(Self { bits })
    }

    pub fn bitxor(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = bdd.xor(self.bits[i], rhs.bits[i])?;
        }
        Ok(Self { bits })
    }

    /// Modular two's-complement addition (`wrapping_add`).
    pub fn add(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; W];
        let mut carry = Edge::FALSE;
        for (i, slot) in bits.iter_mut().enumerate() {
            let a = self.bits[i];
            let b = rhs.bits[i];
            let axb = bdd.xor(a, b)?;
            *slot = bdd.xor(axb, carry)?;
            if i + 1 < W {
                let ab = bdd.and(a, b)?;
                let c_axb = bdd.and(carry, axb)?;
                carry = bdd.or(ab, c_axb)?;
            }
        }
        Ok(Self { bits })
    }

    /// Modular two's-complement subtraction (`wrapping_sub` via `a + ~b + 1`).
    pub fn sub(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; W];
        let mut carry = Edge::TRUE;
        for (i, slot) in bits.iter_mut().enumerate() {
            let a = self.bits[i];
            let nb = bdd.not(rhs.bits[i]);
            let axb = bdd.xor(a, nb)?;
            *slot = bdd.xor(axb, carry)?;
            if i + 1 < W {
                let ab = bdd.and(a, nb)?;
                let c_axb = bdd.and(carry, axb)?;
                carry = bdd.or(ab, c_axb)?;
            }
        }
        Ok(Self { bits })
    }

    pub fn eq_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        let mut acc = Edge::TRUE;
        for (&a, &b) in self.bits.iter().zip(rhs.bits.iter()) {
            let same = bdd.xnor(a, b)?;
            acc = bdd.and(acc, same)?;
            if acc.is_false() {
                break;
            }
        }
        Ok(acc)
    }

    pub fn ne_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        Ok(self.eq_edge(bdd, rhs)?.negate())
    }

    /// Unsigned strict less-than (`self <u rhs`).
    /// Computed bottom-up from LSB to MSB so variable ordering stays aligned with carry chains.
    pub fn lt_u_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        let mut lt = Edge::FALSE;
        for (&a, &b) in self.bits.iter().zip(rhs.bits.iter()) {
            // At bit i: if a == b then retain lower-bit lt; else (¬a ∧ b).
            let a_lt_b = bdd.and(a.negate(), b)?;
            let eq = bdd.xnor(a, b)?;
            let keep = bdd.and(eq, lt)?;
            lt = bdd.or(a_lt_b, keep)?;
        }
        Ok(lt)
    }

    pub fn le_u_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        Ok(rhs.lt_u_edge(bdd, self)?.negate())
    }

    pub fn gt_u_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        rhs.lt_u_edge(bdd, self)
    }

    pub fn ge_u_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        Ok(self.lt_u_edge(bdd, rhs)?.negate())
    }

    /// Two's-complement signed strict less-than (`self <s rhs`).
    /// Equivalent to unsigned less-than with both sign bits inverted.
    pub fn lt_s_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        let mut a_adj = *self;
        let mut b_adj = *rhs;
        a_adj.bits[W - 1] = a_adj.bits[W - 1].negate();
        b_adj.bits[W - 1] = b_adj.bits[W - 1].negate();
        a_adj.lt_u_edge(bdd, &b_adj)
    }

    pub fn le_s_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        Ok(rhs.lt_s_edge(bdd, self)?.negate())
    }

    pub fn gt_s_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        rhs.lt_s_edge(bdd, self)
    }

    pub fn ge_s_edge(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Edge, BddError> {
        Ok(self.lt_s_edge(bdd, rhs)?.negate())
    }

    /// Constant left shift with WebAssembly `count & (W - 1)` modular shift amount.
    #[must_use]
    pub fn shl_const(&self, count: u64) -> Self {
        let k = (count as usize) & (W - 1);
        let mut bits = [Edge::FALSE; W];
        bits[k..W].copy_from_slice(&self.bits[..(W - k)]);
        Self { bits }
    }

    /// Constant logical right shift with WebAssembly `count & (W - 1)` modular shift amount.
    #[must_use]
    pub fn shr_u_const(&self, count: u64) -> Self {
        let k = (count as usize) & (W - 1);
        let mut bits = [Edge::FALSE; W];
        bits[..(W - k)].copy_from_slice(&self.bits[k..W]);
        Self { bits }
    }

    /// Constant arithmetic right shift replicating sign bit `bits[W - 1]`.
    #[must_use]
    pub fn shr_s_const(&self, count: u64) -> Self {
        let k = (count as usize) & (W - 1);
        let sign = self.bits[W - 1];
        let mut bits = [sign; W];
        bits[..(W - k)].copy_from_slice(&self.bits[k..W]);
        Self { bits }
    }

    /// Constant left rotation by `count & (W - 1)`.
    #[must_use]
    pub fn rotl_const(&self, count: u64) -> Self {
        let k = (count as usize) & (W - 1);
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = self.bits[(i + W - k) & (W - 1)];
        }
        Self { bits }
    }

    /// Constant right rotation by `count & (W - 1)`.
    #[must_use]
    pub fn rotr_const(&self, count: u64) -> Self {
        let k = (count as usize) & (W - 1);
        let mut bits = [Edge::FALSE; W];
        for (i, slot) in bits.iter_mut().enumerate() {
            *slot = self.bits[(i + k) & (W - 1)];
        }
        Self { bits }
    }

    /// Symbolic left shift (`self << (rhs & (W - 1))`) via `log2(W)`-stage barrel shifter.
    /// Allocates zero BDD nodes when `rhs` is symbolically constant.
    pub fn shl(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        debug_assert!(W.is_power_of_two());
        let stages = W.trailing_zeros() as usize;
        let mut cur = *self;
        for (stage, &bit) in rhs.bits.iter().enumerate().take(stages) {
            if bit.is_false() {
                continue;
            }
            let shifted = cur.shl_const(1u64 << stage);
            cur = Self::select(bdd, bit, &shifted, &cur)?;
        }
        Ok(cur)
    }

    /// Symbolic logical right shift (`self >>u (rhs & (W - 1))`) via `log2(W)`-stage barrel shifter.
    pub fn shr_u(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        debug_assert!(W.is_power_of_two());
        let stages = W.trailing_zeros() as usize;
        let mut cur = *self;
        for (stage, &bit) in rhs.bits.iter().enumerate().take(stages) {
            if bit.is_false() {
                continue;
            }
            let shifted = cur.shr_u_const(1u64 << stage);
            cur = Self::select(bdd, bit, &shifted, &cur)?;
        }
        Ok(cur)
    }

    /// Symbolic arithmetic right shift (`self >>s (rhs & (W - 1))`) via `log2(W)`-stage barrel shifter.
    pub fn shr_s(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        debug_assert!(W.is_power_of_two());
        let stages = W.trailing_zeros() as usize;
        let mut cur = *self;
        for (stage, &bit) in rhs.bits.iter().enumerate().take(stages) {
            if bit.is_false() {
                continue;
            }
            let shifted = cur.shr_s_const(1u64 << stage);
            cur = Self::select(bdd, bit, &shifted, &cur)?;
        }
        Ok(cur)
    }

    /// Symbolic left rotation (`self.rotate_left(rhs & (W - 1))`) via `log2(W)`-stage barrel shifter.
    pub fn rotl(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        debug_assert!(W.is_power_of_two());
        let stages = W.trailing_zeros() as usize;
        let mut cur = *self;
        for (stage, &bit) in rhs.bits.iter().enumerate().take(stages) {
            if bit.is_false() {
                continue;
            }
            let shifted = cur.rotl_const(1u64 << stage);
            cur = Self::select(bdd, bit, &shifted, &cur)?;
        }
        Ok(cur)
    }

    /// Symbolic right rotation (`self.rotate_right(rhs & (W - 1))`) via `log2(W)`-stage barrel shifter.
    pub fn rotr(&self, bdd: &mut BddManager, rhs: &Self) -> Result<Self, BddError> {
        debug_assert!(W.is_power_of_two());
        let stages = W.trailing_zeros() as usize;
        let mut cur = *self;
        for (stage, &bit) in rhs.bits.iter().enumerate().take(stages) {
            if bit.is_false() {
                continue;
            }
            let shifted = cur.rotr_const(1u64 << stage);
            cur = Self::select(bdd, bit, &shifted, &cur)?;
        }
        Ok(cur)
    }
}

impl SymWord<32> {
    /// Creates a symbolic 32-bit function argument using LSB-first interleaved BDD variables.
    pub fn from_arg(
        bdd: &mut BddManager,
        arity: usize,
        arg_index: usize,
    ) -> Result<Self, BddError> {
        let mut bits = [Edge::FALSE; 32];
        for (bit, slot) in bits.iter_mut().enumerate() {
            let var = BddManager::interleaved_var(arity, arg_index, bit);
            *slot = bdd.var(var)?;
        }
        Ok(Self { bits })
    }

    /// Zero-extends `i32` to `i64` (`i64.extend_i32_u`).
    pub fn extend_u64(&self) -> SymWord<64> {
        let mut bits = [Edge::FALSE; 64];
        bits[..32].copy_from_slice(&self.bits);
        SymWord { bits }
    }

    /// Sign-extends `i32` to `i64` (`i64.extend_i32_s`).
    pub fn extend_s64(&self) -> SymWord<64> {
        let sign = self.bits[31];
        let mut bits = [sign; 64];
        bits[..32].copy_from_slice(&self.bits);
        SymWord { bits }
    }
}

impl SymWord<64> {
    /// Wraps `i64` to low 32 bits (`i32.wrap_i64`).
    pub fn wrap_i32(&self) -> SymWord<32> {
        let mut bits = [Edge::FALSE; 32];
        bits.copy_from_slice(&self.bits[..32]);
        SymWord { bits }
    }
}

/// Typed symbolic value on the WebAssembly operand stack or in locals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymValue {
    I32(SymWord<32>),
    I64(SymWord<64>),
}

impl SymValue {
    pub fn select(
        bdd: &mut BddManager,
        cond: Edge,
        when_true: &Self,
        when_false: &Self,
    ) -> Result<Self, BddError> {
        match (when_true, when_false) {
            (Self::I32(a), Self::I32(b)) => Ok(Self::I32(SymWord::select(bdd, cond, a, b)?)),
            (Self::I64(a), Self::I64(b)) => Ok(Self::I64(SymWord::select(bdd, cond, a, b)?)),
            _ => unreachable!("validated Wasm guarantees matching value types at merge/select"),
        }
    }

    pub fn expect_i32(self) -> SymWord<32> {
        match self {
            Self::I32(w) => w,
            Self::I64(_) => unreachable!("validated Wasm guarantees i32 operand"),
        }
    }

    pub fn expect_i64(self) -> SymWord<64> {
        match self {
            Self::I64(w) => w,
            Self::I32(_) => unreachable!("validated Wasm guarantees i64 operand"),
        }
    }
}
