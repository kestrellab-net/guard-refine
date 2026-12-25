//! Complemented-edge Reduced Ordered Binary Decision Diagram (ROBDD) engine.
//!
//! Follows the regular-high-edge canonicalization rules (Brace, Rudell & Bryant 1990 / CUDD):
//! - Terminal `0` (`FALSE`) is stored at node index `0`; `TRUE` is its complement (`Edge(1)`).
//! - Every internal node stores `(var, low, high)` where `high` is ALWAYS regular (non-complemented)
//!   and `low != high`.
//! - Negation `not(e)` is O(1) (`e.0 ^ 1`) with zero node allocation.
//! - Deterministic `node`, `cache`, and `operation` budgets guarantee bounded termination,
//!   returning `Err(BddError::BudgetExceeded)` rather than exhausting memory or returning unsound results.

use std::collections::HashMap;
use std::fmt;

use crate::u256::U256;

/// Opaque ROBDD edge handle. Bit 0 is the complement flag; bits `1..32` store the arena node index.
///
/// Edge handles are strictly manager-local: passing an [`Edge`] created by one [`BddManager`]
/// into a different [`BddManager`] instance is invalid.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Edge(u32);

impl Edge {
    pub const FALSE: Self = Self(0);
    pub const TRUE: Self = Self(1);

    #[inline]
    const fn from_parts(index: u32, complemented: bool) -> Self {
        Self((index << 1) | (complemented as u32))
    }

    #[inline]
    pub const fn index(self) -> usize {
        (self.0 >> 1) as usize
    }

    #[inline]
    pub const fn is_complemented(self) -> bool {
        (self.0 & 1) != 0
    }

    #[inline]
    pub const fn is_const(self) -> bool {
        (self.0 >> 1) == 0
    }

    #[inline]
    pub const fn is_false(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_true(self) -> bool {
        self.0 == 1
    }

    #[inline]
    #[must_use]
    pub const fn regular(self) -> Self {
        Self(self.0 & !1)
    }

    #[inline]
    #[must_use]
    pub const fn negate(self) -> Self {
        Self(self.0 ^ 1)
    }

    #[inline]
    #[must_use]
    pub const fn flip_if(self, cond: bool) -> Self {
        Self(self.0 ^ (cond as u32))
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl fmt::Debug for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_false() {
            write!(f, "Edge(FALSE)")
        } else if self.is_true() {
            write!(f, "Edge(TRUE)")
        } else if self.is_complemented() {
            write!(f, "Edge(!#{})", self.index())
        } else {
            write!(f, "Edge(#{})", self.index())
        }
    }
}

/// Deterministic analysis budgets enforced by [`BddManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BddLimits {
    pub max_nodes: usize,
    pub max_cache_entries: usize,
    pub max_operations: u64,
}

impl Default for BddLimits {
    fn default() -> Self {
        Self {
            max_nodes: 2_000_000,
            max_cache_entries: 4_000_000,
            max_operations: 20_000_000,
        }
    }
}

/// Resource accounting metrics recorded in verification evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BddStats {
    pub nodes_allocated: usize,
    pub operations: u64,
    pub ite_cache_hits: u64,
    pub ite_cache_entries: usize,
    pub cache_evictions: u64,
}

/// Reason a BDD operation failed without producing a verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BddError {
    NodeBudgetExceeded { limit: usize },
    OperationBudgetExceeded { limit: u64 },
    InvalidVariable { var: u16, num_vars: u16 },
    CardinalityOverflow,
}

impl fmt::Display for BddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NodeBudgetExceeded { limit } => {
                write!(f, "ROBDD node budget exceeded (limit: {limit})")
            }
            Self::OperationBudgetExceeded { limit } => {
                write!(f, "ROBDD operation budget exceeded (limit: {limit})")
            }
            Self::InvalidVariable { var, num_vars } => {
                write!(f, "BDD variable {var} out of range (num_vars: {num_vars})")
            }
            Self::CardinalityOverflow => write!(f, "model-count arithmetic overflowed U256"),
        }
    }
}

impl std::error::Error for BddError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Node {
    var: u16,
    low: Edge,
    high: Edge, // Always regular (non-complemented) for non-terminal nodes.
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct IteKey {
    f: Edge,
    g: Edge,
    h: Edge,
}

/// Arena-backed canonical ROBDD manager with complemented edges and LSB-first interleaved variables.
#[derive(Debug)]
pub struct BddManager {
    num_vars: u16,
    limits: BddLimits,
    nodes: Vec<Node>,
    unique: HashMap<Node, u32>,
    ite_cache: HashMap<IteKey, Edge>,
    operations: u64,
    ite_cache_hits: u64,
    cache_evictions: u64,
}

impl BddManager {
    /// Creates a manager over `num_vars` Boolean variables (`0..num_vars`, maximum 255).
    pub fn new(num_vars: u16, limits: BddLimits) -> Self {
        assert!(num_vars <= 255, "BddManager supports at most 255 variables");
        // Terminal node 0 represents FALSE; its var sentinel is num_vars.
        let nodes = vec![Node {
            var: num_vars,
            low: Edge::FALSE,
            high: Edge::FALSE,
        }];
        Self {
            num_vars,
            limits,
            nodes,
            unique: HashMap::new(),
            ite_cache: HashMap::new(),
            operations: 0,
            ite_cache_hits: 0,
            cache_evictions: 0,
        }
    }

    #[inline]
    pub const fn num_vars(&self) -> u16 {
        self.num_vars
    }

    #[inline]
    pub const fn limits(&self) -> BddLimits {
        self.limits
    }

    pub fn stats(&self) -> BddStats {
        BddStats {
            nodes_allocated: self.nodes.len(),
            operations: self.operations,
            ite_cache_hits: self.ite_cache_hits,
            ite_cache_entries: self.ite_cache.len(),
            cache_evictions: self.cache_evictions,
        }
    }

    /// Maps `(arg_index, bit_position)` to LSB-first interleaved variable index:
    /// `var_index = bit * arity + arg_index`.
    #[inline]
    pub const fn interleaved_var(arity: usize, arg_index: usize, bit: usize) -> u16 {
        (bit * arity + arg_index) as u16
    }

    /// Returns a positive literal edge for variable `var`.
    pub fn var(&mut self, var: u16) -> Result<Edge, BddError> {
        if var >= self.num_vars {
            return Err(BddError::InvalidVariable {
                var,
                num_vars: self.num_vars,
            });
        }
        self.mk(var, Edge::FALSE, Edge::TRUE)
    }

    #[inline]
    pub const fn not(&self, e: Edge) -> Edge {
        e.negate()
    }

    /// Interns `(var, low, high)` enforcing:
    /// 1. Strict ROBDD level ordering (`var < low.var` and `var < high.var`).
    /// 2. Redundant-node elimination (`low == high => low`).
    /// 3. Regular-high-edge canonicalization (if `high` is complemented, invert both children and result).
    fn mk(&mut self, var: u16, low: Edge, high: Edge) -> Result<Edge, BddError> {
        if var >= self.num_vars {
            return Err(BddError::InvalidVariable {
                var,
                num_vars: self.num_vars,
            });
        }
        debug_assert!(
            low.index() < self.nodes.len() && high.index() < self.nodes.len(),
            "ROBDD child edge index out of bounds"
        );
        debug_assert!(
            low.is_const() || var < self.nodes[low.index()].var,
            "ROBDD ordering violated on low edge"
        );
        debug_assert!(
            high.is_const() || var < self.nodes[high.index()].var,
            "ROBDD ordering violated on high edge"
        );
        if low == high {
            return Ok(low);
        }

        let (norm_low, norm_high, out_comp) = if high.is_complemented() {
            (low.negate(), high.negate(), true)
        } else {
            (low, high, false)
        };

        let key = Node {
            var,
            low: norm_low,
            high: norm_high,
        };
        if let Some(&idx) = self.unique.get(&key) {
            return Ok(Edge::from_parts(idx, out_comp));
        }

        // Arena index must fit in 31 bits and remain within configured node budget.
        if self.nodes.len() >= self.limits.max_nodes || self.nodes.len() >= (1usize << 30) {
            return Err(BddError::NodeBudgetExceeded {
                limit: self.limits.max_nodes,
            });
        }

        let idx = self.nodes.len() as u32;
        self.nodes.push(key);
        self.unique.insert(key, idx);
        Ok(Edge::from_parts(idx, out_comp))
    }

    #[inline]
    fn node_var(&self, e: Edge) -> u16 {
        self.nodes[e.index()].var
    }

    /// Computes positive and negative cofactors of edge `e` with respect to top variable `var`.
    /// Preserves complement polarity across the edge.
    #[inline]
    fn cofactors(&self, e: Edge, var: u16) -> (Edge, Edge) {
        let n = self.nodes[e.index()];
        if n.var == var {
            let comp = e.is_complemented();
            (n.low.flip_if(comp), n.high.flip_if(comp))
        } else {
            (e, e)
        }
    }

    /// Canonical `ITE(f, g, h)` = `(f ∧ g) ∨ (¬f ∧ h)`.
    pub fn ite(&mut self, mut f: Edge, mut g: Edge, mut h: Edge) -> Result<Edge, BddError> {
        assert!(
            f.index() < self.nodes.len()
                && g.index() < self.nodes.len()
                && h.index() < self.nodes.len(),
            "ROBDD edge index out of bounds for this BddManager"
        );
        // Terminal & absorption base cases.
        if f.is_true() {
            return Ok(g);
        }
        if f.is_false() {
            return Ok(h);
        }
        if g == h {
            return Ok(g);
        }
        if g.is_true() && h.is_false() {
            return Ok(f);
        }
        if g.is_false() && h.is_true() {
            return Ok(f.negate());
        }

        // Simplify shared operands: ITE(f, f, h) = ITE(f, 1, h), etc.
        if g == f {
            g = Edge::TRUE;
        } else if g == f.negate() {
            g = Edge::FALSE;
        }
        if h == f {
            h = Edge::FALSE;
        } else if h == f.negate() {
            h = Edge::TRUE;
        }
        if g == h {
            return Ok(g);
        }

        // Standard triple normalization (Brace, Rudell, Bryant 1990) to increase cache hits:
        // 1. ITE(f, 1, h) == ITE(h, 1, f) -> order by variable / raw id
        if g.is_true()
            && (self.node_var(h) < self.node_var(f)
                || (self.node_var(h) == self.node_var(f) && h.raw() < f.raw()))
        {
            std::mem::swap(&mut f, &mut h);
        }
        // 2. ITE(f, g, 0) == ITE(g, f, 0) -> order by variable / raw id
        if h.is_false()
            && (self.node_var(g) < self.node_var(f)
                || (self.node_var(g) == self.node_var(f) && g.raw() < f.raw()))
        {
            std::mem::swap(&mut f, &mut g);
        }
        // 3. ITE(f, g, 1) == ITE(¬g, ¬f, 1) -> order
        if h.is_true()
            && (self.node_var(g) < self.node_var(f)
                || (self.node_var(g) == self.node_var(f) && g.raw() < f.raw()))
        {
            let nf = f.negate();
            let ng = g.negate();
            f = ng;
            g = nf;
        }
        // 4. ITE(f, 0, h) == ITE(¬h, 0, ¬f) -> order
        if g.is_false()
            && (self.node_var(h) < self.node_var(f)
                || (self.node_var(h) == self.node_var(f) && h.raw() < f.raw()))
        {
            let nf = f.negate();
            let nh = h.negate();
            f = nh;
            h = nf;
        }
        // 5. ITE(f, g, ¬g) == ITE(g, f, ¬f) (XNOR symmetry)
        if h == g.negate()
            && (self.node_var(g) < self.node_var(f)
                || (self.node_var(g) == self.node_var(f) && g.raw() < f.raw()))
        {
            std::mem::swap(&mut f, &mut g);
            h = g.negate();
        }

        // Canonicalize edge polarities on (f, g):
        // - Ensure f is regular: ITE(¬f, g, h) == ITE(f, h, g)
        if f.is_complemented() {
            f = f.negate();
            std::mem::swap(&mut g, &mut h);
        }
        // - Ensure g is regular: ITE(f, ¬g, h) == ¬ITE(f, g, ¬h)
        let mut out_comp = false;
        if g.is_complemented() {
            g = g.negate();
            h = h.negate();
            out_comp = true;
        }

        // Re-check cheap base cases after polarity normalization.
        if g == h {
            return Ok(g.flip_if(out_comp));
        }
        if g.is_true() && h.is_false() {
            return Ok(f.flip_if(out_comp));
        }
        if g.is_false() && h.is_true() {
            return Ok(f.negate().flip_if(out_comp));
        }

        if self.operations >= self.limits.max_operations {
            return Err(BddError::OperationBudgetExceeded {
                limit: self.limits.max_operations,
            });
        }
        self.operations += 1;

        let key = IteKey { f, g, h };
        if let Some(&cached) = self.ite_cache.get(&key) {
            self.ite_cache_hits += 1;
            return Ok(cached.flip_if(out_comp));
        }

        let top = self.node_var(f).min(self.node_var(g)).min(self.node_var(h));

        let (f_lo, f_hi) = self.cofactors(f, top);
        let (g_lo, g_hi) = self.cofactors(g, top);
        let (h_lo, h_hi) = self.cofactors(h, top);

        let low = self.ite(f_lo, g_lo, h_lo)?;
        let high = self.ite(f_hi, g_hi, h_hi)?;
        let res = self.mk(top, low, high)?;

        if self.limits.max_cache_entries > 0 {
            if self.ite_cache.len() >= self.limits.max_cache_entries {
                // Deterministic clear avoids nondeterministic eviction order across platforms.
                self.ite_cache.clear();
                self.cache_evictions += 1;
            }
            self.ite_cache.insert(key, res);
        }

        Ok(res.flip_if(out_comp))
    }

    pub fn and(&mut self, a: Edge, b: Edge) -> Result<Edge, BddError> {
        self.ite(a, b, Edge::FALSE)
    }

    pub fn or(&mut self, a: Edge, b: Edge) -> Result<Edge, BddError> {
        self.ite(a, Edge::TRUE, b)
    }

    pub fn xor(&mut self, a: Edge, b: Edge) -> Result<Edge, BddError> {
        self.ite(a, b.negate(), b)
    }

    pub fn xnor(&mut self, a: Edge, b: Edge) -> Result<Edge, BddError> {
        self.ite(a, b, b.negate())
    }

    pub fn implies(&mut self, a: Edge, b: Edge) -> Result<Edge, BddError> {
        self.ite(a, b, Edge::TRUE)
    }

    /// Evaluates edge `e` concretely on a full Boolean assignment `bits[0..num_vars]`.
    pub fn eval(&self, mut e: Edge, bits: &[bool]) -> bool {
        assert_eq!(bits.len(), usize::from(self.num_vars));
        assert!(
            e.index() < self.nodes.len(),
            "ROBDD edge index out of bounds for this BddManager"
        );
        let mut comp = false;
        while !e.is_const() {
            comp ^= e.is_complemented();
            let node = self.nodes[e.index()];
            e = if bits[usize::from(node.var)] {
                node.high
            } else {
                node.low
            };
        }
        (e.is_true()) ^ comp
    }

    /// Exact number of satisfying assignments in `{0,1}^{num_vars}` (`#SAT`), accounting
    /// explicitly for skipped intermediate levels, skipped root levels, and complemented edges.
    pub fn sat_count(&self, root: Edge) -> Result<U256, BddError> {
        assert!(
            root.index() < self.nodes.len(),
            "ROBDD edge index out of bounds for this BddManager"
        );
        let total_vars = u32::from(self.num_vars);
        let domain = U256::pow2(total_vars).ok_or(BddError::CardinalityOverflow)?;
        if root.is_false() {
            return Ok(U256::ZERO);
        }
        if root.is_true() {
            return Ok(domain);
        }

        // Memo stores exact model count of regular node `idx` over variables `node.var .. num_vars`.
        let mut memo: HashMap<usize, U256> = HashMap::new();
        let regular_sub_count = self.count_regular_subtree(root.index(), &mut memo)?;
        let root_var = u32::from(self.nodes[root.index()].var);
        let regular_total = regular_sub_count
            .checked_shl(root_var)
            .ok_or(BddError::CardinalityOverflow)?;

        if root.is_complemented() {
            domain
                .checked_sub(regular_total)
                .ok_or(BddError::CardinalityOverflow)
        } else {
            Ok(regular_total)
        }
    }

    fn count_regular_subtree(
        &self,
        node_idx: usize,
        memo: &mut HashMap<usize, U256>,
    ) -> Result<U256, BddError> {
        if let Some(&v) = memo.get(&node_idx) {
            return Ok(v);
        }
        let node = self.nodes[node_idx];
        let parent_var = u32::from(node.var);
        let total_vars = u32::from(self.num_vars);

        let branch_count =
            |child: Edge, memo: &mut HashMap<usize, U256>| -> Result<U256, BddError> {
                let rem_vars = total_vars - parent_var - 1;
                let branch_universe = U256::pow2(rem_vars).ok_or(BddError::CardinalityOverflow)?;
                if child.is_false() {
                    return Ok(U256::ZERO);
                }
                if child.is_true() {
                    return Ok(branch_universe);
                }
                let child_node = self.nodes[child.index()];
                let child_var = u32::from(child_node.var);
                let skipped = child_var - parent_var - 1;
                let sub = self.count_regular_subtree(child.index(), memo)?;
                let regular_in_branch = sub
                    .checked_shl(skipped)
                    .ok_or(BddError::CardinalityOverflow)?;
                if child.is_complemented() {
                    branch_universe
                        .checked_sub(regular_in_branch)
                        .ok_or(BddError::CardinalityOverflow)
                } else {
                    Ok(regular_in_branch)
                }
            };

        let lo_c = branch_count(node.low, memo)?;
        let hi_c = branch_count(node.high, memo)?;
        let sum = lo_c
            .checked_add(hi_c)
            .ok_or(BddError::CardinalityOverflow)?;
        memo.insert(node_idx, sum);
        Ok(sum)
    }

    /// Extracts the path-lexicographically minimal satisfying assignment under the declared
    /// variable order (always preferring `0` / low edge whenever satisfiable, assigning `0`
    /// to skipped variables). Returns `None` iff `root == FALSE`.
    pub fn any_sat_min_path(&self, root: Edge) -> Option<Vec<bool>> {
        assert!(
            root.index() < self.nodes.len(),
            "ROBDD edge index out of bounds for this BddManager"
        );
        if root.is_false() {
            return None;
        }
        let mut bits = vec![false; usize::from(self.num_vars)];
        let mut cur = root;
        let mut comp = false;
        while !cur.is_const() {
            comp ^= cur.is_complemented();
            let node = self.nodes[cur.index()];
            let lo = node.low.flip_if(comp);
            let hi = node.high.flip_if(comp);
            // Because ROBDDs are canonical and reduced, an edge is satisfiable iff it is not FALSE.
            if lo.is_false() {
                debug_assert!(
                    !hi.is_false(),
                    "reduced ROBDD node cannot have two FALSE children"
                );
                bits[usize::from(node.var)] = true;
                cur = hi;
                comp = false;
            } else {
                bits[usize::from(node.var)] = false;
                cur = lo;
                comp = false;
            }
        }
        debug_assert!(cur.is_true() ^ comp);
        Some(bits)
    }

    /// Decodes a full LSB-first interleaved Boolean assignment into `arity` 32-bit unsigned arguments.
    pub fn decode_interleaved_i32_args(bits: &[bool], arity: usize) -> Vec<u32> {
        assert_eq!(bits.len(), arity * 32);
        let mut args = vec![0u32; arity];
        for bit in 0..32 {
            for (arg_idx, slot) in args.iter_mut().enumerate() {
                if bits[Self::interleaved_var(arity, arg_idx, bit) as usize] {
                    *slot |= 1u32 << bit;
                }
            }
        }
        args
    }

    /// Encodes `arity` concrete 32-bit arguments into an LSB-first interleaved Boolean vector.
    pub fn encode_interleaved_i32_args(args: &[u32]) -> Vec<bool> {
        let arity = args.len();
        let mut bits = vec![false; arity * 32];
        for bit in 0..32 {
            for (arg_idx, &val) in args.iter().enumerate() {
                bits[Self::interleaved_var(arity, arg_idx, bit) as usize] = ((val >> bit) & 1) != 0;
            }
        }
        bits
    }
}
