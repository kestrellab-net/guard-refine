# guard-refine

Offline, bit-precise semantic patch verification for compiled WebAssembly integer predicates using complemented-edge reduced ordered binary decision diagrams (ROBDDs).

## What It Verifies

`guard-refine` checks whether a compiled acceptance predicate agrees with an independently supplied reference specification—or satisfies a directional tightening/relaxation contract against a baseline—across its **entire supported input domain**.

Where dynamic fuzzing and sanitizer replay (`sanitizer-diff`) verify specific observed crash inputs, `guard-refine` exhaustively partitions all $2^{32n}$ possible input combinations ($n \in \{1, 2, 3, 4\}$, up to $2^{128} = 340{,}282{,}366{,}920{,}938{,}463{,}463{,}374{,}607{,}431{,}768{,}211{,}456$ states):

- Catches **remaining security bypasses** (`P ∧ ¬S` — candidate still accepts forbidden inputs).
- Catches **over-restrictive or reject-all patches** (`¬P ∧ S` and `B ∧ S ∧ ¬P` — candidate breaks valid behavior that simplistic regression suites often miss).
- Catches **reachable `unreachable` traps** and **strict-Boolean ABI violations** (`ret ∉ {0, 1}`).
- Replays **every emitted counterexample witness** bit-for-bit across all 32 return bits through an independent concrete scalar Wasm evaluator and re-verifies the concrete obligation before reporting `disproved` (`exit 1`).

## Example Output (`2^96` Exhaustive Domain)

Given a buggy 32-bit quota guard `(used + req) <= limit`, an approved 64-bit widened reference policy `(uint64_t)used + (uint64_t)req <= (uint64_t)limit`, and an over-restrictive off-by-one candidate patch `used <= limit && req < (limit - used)` compiled with `clang-18 --target=wasm32 -O2` (abbreviated summary of the emitted report):

```text
$ guard-refine compare \
    --before quota_baseline.wasm \
    --after quota_over_strict.wasm \
    --spec quota_spec.wasm \
    --export allow

guard-refine 0.1.0

Mode           compare
Profile        wasm-i32-pure-v1 (strict-bool)
Variable order lsb-interleaved:var=bit*arity+arg
Domain         2^96 (79228162514264337593543950336 states)
...
Patch relation                 strict_tightening
Baseline incorrect accepts     26409387504754779196416327680
Baseline incorrect rejects     0
Candidate incorrect accepts    0
Candidate incorrect rejects    9223372039002259456
Lost valid acceptances         9223372039002259456
Corrected rejections           26409387504754779196416327680

Replayed witnesses (2):
  - candidate_incorrect_rejection: args=[0, 0, 0] | before=1 | after=0 | spec=1
  - lost_valid_acceptance: args=[0, 0, 0] | before=1 | after=0 | spec=1

Verdict        disproved (exit 1)
```

Even though the candidate eliminated all **26,409,387,504,754,779,196,416,327,680** overflow bypasses (`incorrect_acceptances = 0`), `guard-refine` proves it breaks **9,223,372,039,002,259,456** valid boundary inputs (`used + req == limit`) and emits concretely replayed counterexample witnesses.

## Architecture (`#![forbid(unsafe_code)]`)

`guard-refine` is implemented in safe Rust (Edition 2024) with no external SMT solver, no embedded Wasm runtime dependency, and no network access:

- **Complemented-edge ROBDD engine (`src/bdd.rs`):** Arena-backed canonical ROBDD with regular-high-edge normalization (Brace, Rudell & Bryant 1990), $O(1)$ negation, LSB-first bit-interleaved ordering (`var = bit * arity + arg`), deterministic node/operation/cache limits, exact skipped-level `#SAT` model counting, and path-lexicographic witness extraction.
- **Exact `U256` arithmetic (`src/u256.rs`):** Stack-allocated four-limb `[u64; 4]` unsigned integer supporting exact decimal counts up to $2^{128}$ (4-argument `i32` predicates) without floating-point or `u128` overflow.
- **Width-generic symbolic bit-vectors (`src/word.rs`):** `SymWord<32>` and internal `SymWord<64>` (`i64.extend_i32_u/s`, `i32.wrap_i64`, modular add/sub, bitwise ops, signed/unsigned comparisons, `eqz`, and constant or symbolic $\log_2(W)$-stage barrel shifts/rotates with Wasm `count & (W - 1)` semantics)—supporting both `uint64_t`-widened C reference policies and dynamic capability-bitmask checks.
- **Loop-free structured Wasm symbolic executor (`src/ingest.rs`, `src/symexec.rs`):** Full `wasmparser` Core WebAssembly validation, active-initializer rejection, strict subset screening (including dead code), forward control-flow lowering (`block`, `if`/`else`, `br`, `br_if`, `return`, `select`, `unreachable`) with explicit control-depth, state-merge, and aggregate live-slot memory budgets, plus complete return/trap domain-coverage verification.
- **Independent concrete scalar evaluator (`src/eval.rs`):** Separate instruction-stream evaluator that replays every counterexample witness across all 32 return bits and re-verifies the concrete obligation before any `disproved` report can be emitted.

Application crate dependencies are strictly limited to `wasmparser`, `serde`, `serde_json`, and `sha2`.

## CLI Usage

Compile C or Rust predicates with optimization enabled (`-O1`, `-O2`, or `-Os`) so locals stay in Wasm registers rather than linear-memory stack slots:

```bash
# Inspect a single compiled predicate for totality, strict-bool compliance, and exact counts
guard-refine inspect --module candidate.wasm --export allow --format json

# 2-artifact relational refinement without a separate reference spec
guard-refine diff \
  --before baseline.wasm \
  --after candidate.wasm \
  --export allow \
  --expect tighten \
  --format json

# 3-artifact policy verification with exact 8-cell (B, P, S) behavioral partition
guard-refine compare \
  --before baseline.wasm \
  --after candidate.wasm \
  --spec policy.wasm \
  --export allow \
  --out report.json
```

### Exit Codes

| Code | Verdict | Meaning |
|---:|---|---|
| `0` | `proved` | All totality, return-mode, and relational obligations proved across the entire domain |
| `1` | `disproved` | Concrete, bit-for-bit scalar-replayed counterexample found (disagreement, reachable trap, or strict-bool violation) |
| `2` | `unknown` | Valid Wasm module uses unsupported semantics (e.g., loops, memory, `mul`, floats, SIMD, active initializers) or exhausted an analysis budget |
| `3` | `invalid` | Malformed Wasm, oversized file (`> 4 MiB`), missing export, incompatible signature/arity, prohibited imports/start, or invalid CLI invocation |
| `4` | `error` | File I/O error, output commit / stdout failure, or internal witness-replay / invariant failure |

## Build, Tests & Fuzzing

```bash
cargo fmt --all -- --check
rustfmt --edition 2024 --check fuzz/fuzz_targets/*.rs
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
```

CI runs four verification lanes:
1. **Rust stable** (`rustfmt` on crate + fuzz targets, `clippy -D warnings`, release unit/property/CLI tests).
2. **Live Clang 18 `wasm32` + WABT `wasm-interp` + GCC 14 / Clang 18 native ELF64 differential E2E** (`tests/e2e/run_e2e.py`): compiles real freestanding C11 guards (3-arg `2^96` quota, 4-arg `2^128` packet/capability window, and 2-arg `2^64` dynamic barrel-shift bitmask), validates every JSON report against `schemas/evidence-v1.schema.json`, replays every witness through both `wasm-interp` and native x86_64 ELF64 binaries, and cross-checks proved patches on a deterministic boundary corpus.
3. **Three `cargo-fuzz` targets** (`wasm_ingest` seeded, `bdd_algebra` with an independent 64-bit truth-table oracle, and `differential` seeded).
4. **Cross-OS Windows verification & Linux/Windows byte-identical JSON diff**.

## Documentation & Limitations

- [Supported Wasm semantics & ROBDD model](docs/semantics.md)
- [Limitations & trust boundaries](docs/limitations.md)
- Related Kestrel Lab repositories: [`sanitizer-diff`](https://github.com/kestrellab-net/sanitizer-diff), [`der-tlv-fuzz`](https://github.com/kestrellab-net/der-tlv-fuzz), [`virtio-desc-audit`](https://github.com/kestrellab-net/virtio-desc-audit).

## Security & Disclosure

Report vulnerabilities per [SECURITY.md](SECURITY.md) or to `security@kestrellab.net` (OpenPGP fingerprint `D55E B86E 6B62 FF84 E148 A2DA 9388 B561 B23F 7B7E`).

## Licence

Apache License 2.0 — see [LICENSE](LICENSE).
