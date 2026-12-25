# Supported Semantics & Verification Model (`wasm-i32-pure-v1`)

## 1. Module & Signature Contract

1. Every input `.wasm` artifact is validated completely with `wasmparser::Validator` across standard Core WebAssembly features (including floats, SIMD, multi-value, reference types, bulk memory, extended-const, tail calls, and multi-memory) before decoding. Valid WebAssembly modules containing instructions outside the supported subset therefore fail closed as `unknown` (`exit 2`), while malformed modules fail as `invalid` (`exit 3`).
2. Modules must be core WebAssembly modules with **no imports**, **no start function**, and **no active data or active element segments** (whose initialization may trap during module instantiation). Linker-emitted unused memory, table, global declarations, or passive segments are accepted provided the target export executes no memory or global instructions.
3. The designated exported function must have signature `(i32 × arity) -> i32` with `1 <= arity <= 4`. All artifacts in a `diff` or `compare` invocation must share the exact same arity.

## 2. Supported Instruction Subset

- **Control flow (loop-free structured forward CFG):** `block`, `if`, `else`, `end`, `br`, `br_if`, `return`, `nop`, `drop`, `select` (untyped and `i32`/`i64` typed), `unreachable`. Block signatures (inline or function-type indexed) are restricted to zero parameters and zero or one integer (`i32`/`i64`) result.
- **Locals & constants:** `local.get`, `local.set`, `local.tee`, `i32.const`, `i64.const`.
- **Modular arithmetic & bitwise (`i32` & internal `i64`):** `add`, `sub`, `and`, `or`, `xor`, `eqz`, `eq`, `ne`, `lt_s`, `lt_u`, `gt_s`, `gt_u`, `le_s`, `le_u`, `ge_s`, `ge_u`.
- **Constant & symbolic shifts / rotates (`i32` & `i64`):** `shl`, `shr_s`, `shr_u`, `rotl`, `rotr` via exact $\log_2(W)$-stage symbolic barrel shifters obeying Wasm modular shift-count semantics (`count & (W - 1)`), allocating zero ROBDD nodes when the shift amount is symbolically constant.
- **Width conversions:** `i64.extend_i32_u`, `i64.extend_i32_s`, `i32.wrap_i64`.

All other instructions (`loop`, `br_table`, `call`, `call_indirect`, `memory.*`, `global.*`, `mul`, `div_*`, `rem_*`, floats, SIMD, parameterized/multi-value blocks) fail closed with verdict `unknown` (`exit 2`), reporting the exact opcode and byte offset—including inside syntactically unreachable code.

## 3. Return Modes & Totality

- **Totality:** Any input path reaching `unreachable` disproves totality (`verdict: disproved`, `exit 1`). Traps are never conflated with rejection (`0`).
- **`strict-bool` (default):** Proves `(ret & !1) == 0` on every returning path. Any input returning `ret ∉ {0, 1}` disproves the artifact with a concretely replayed witness.
- **`truthy` (`--return-mode truthy`):** Explicitly normalizes `accept := (ret != 0)`.
- In `compare` mode, `spec` is decoded first, followed by decoding and arity compatibility checks on `before` and `after`; once all three artifacts share a valid signature, `spec` is symbolically lowered and checked for totality and return-mode well-formedness **before** `before` and `after` are lowered. Relational partitions are suppressed whenever any artifact fails well-formedness so a malformed specification is never misreported as a candidate regression or obscured by candidate symbolic resource exhaustion.

## 4. Complemented-Edge ROBDD, Budgets & Concrete Replay

- **Variable order:** `lsb-interleaved:var=bit*arity+arg` (bit 0 of all arguments at top, through bit 31).
- **Canonicalization:** Single terminal node `0` (`FALSE`), `TRUE = !FALSE`, regular-high-edge invariant on all internal nodes, redundant-node elimination (`low == high => low`).
- **Deterministic resource limits:** Enforces explicit caps on ROBDD nodes (`--max-nodes`), ITE operations (`--max-ops`), structured control depth (`--max-depth`), CFG state merges (`--max-merges`), and aggregate live symbolic value slots (`--max-slots`). When the ITE cache reaches `--max-cache`, it is deterministically cleared (`cache_evictions` recorded in the report) so results remain byte-identical across platforms.
- **Partition conservation:** `diff` computes all 4 cells of `(B, P)` and verifies their exact `U256` sum equals `2^(32 * arity)`. `compare` computes all 8 cells of `(B, P, S)` and verifies their exact `U256` sum equals `2^(32 * arity)`.
- **Witnesses:** Extracted as the path-lexicographically minimal satisfying assignment under `lsb-interleaved:var=bit*arity+arg` (preferring `0` on every branched or skipped variable), verified to satisfy the obligation ROBDD edge, replayed bit-for-bit across all 32 return bits via the independent scalar Wasm evaluator, and independently checked against the named concrete obligation before output.
