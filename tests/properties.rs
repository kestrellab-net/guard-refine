//! Comprehensive algebraic, bit-vector, structured-CFG, cardinality, and relational property tests.

use guard_refine::bdd::{BddLimits, BddManager, Edge};
use guard_refine::eval::{EvalOutcome, eval_scalar};
use guard_refine::ingest::decode_wasm_predicate;
use guard_refine::refine::{
    DiffExpectation, ObservedRelation, ReturnMode, Verdict, VerifyConfig, compare_wasm, diff_wasm,
    inspect_wasm,
};
use guard_refine::symexec::{SymExecLimits, execute_symbolic};
use guard_refine::u256::U256;
use guard_refine::word::SymWord;
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, DataSection, ElementSection, Elements, ExportKind,
    ExportSection, Function, FunctionSection, Instruction, MemorySection, MemoryType, Module,
    RefType, TableSection, TableType, TypeSection, ValType,
};

fn build_wasm_fn(
    export: &str,
    arity: usize,
    extra_locals: &[(u32, ValType)],
    body: &[Instruction<'_>],
) -> Vec<u8> {
    let mut module = Module::new();

    let mut types = TypeSection::new();
    types
        .ty()
        .function(vec![ValType::I32; arity], vec![ValType::I32]);
    module.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    module.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export(export, ExportKind::Func, 0);
    module.section(&exports);

    let mut codes = CodeSection::new();
    let mut f = Function::new(extra_locals.iter().copied());
    for ins in body {
        f.instruction(ins);
    }
    f.instruction(&Instruction::End);
    codes.function(&f);
    module.section(&codes);

    module.finish()
}

#[test]
fn u256_arithmetic_and_four_arg_tautology() {
    let p128 = U256::pow2(128).unwrap();
    assert_eq!(
        p128.to_decimal_string(),
        "340282366920938463463374607431768211456"
    );
    let p96 = U256::pow2(96).unwrap();
    assert_eq!(p96.to_decimal_string(), "79228162514264337593543950336");
    let one = U256::ONE;
    assert_eq!(
        p128.checked_sub(one).unwrap().to_decimal_string(),
        u128::MAX.to_string()
    );
    assert!(U256::pow2(256).is_none());
    assert!(U256([u64::MAX; 4]).checked_add(U256::ONE).is_none());
    assert!(U256::ZERO.checked_sub(U256::ONE).is_none());

    // 4-argument tautology (const 1) must report exact 2^128 cardinality!
    let taut4 = build_wasm_fn("allow", 4, &[], &[Instruction::I32Const(1)]);
    let rep = inspect_wasm(&taut4, "allow", VerifyConfig::default());
    assert_eq!(rep.verdict, Verdict::Proved);
    assert_eq!(rep.domain_bits, Some(128));
    assert_eq!(
        rep.domain_size.as_deref(),
        Some("340282366920938463463374607431768211456")
    );
    let ins = rep.inspect.unwrap();
    assert_eq!(ins.accept_count, "340282366920938463463374607431768211456");
    assert_eq!(ins.reject_count, "0");
}

#[test]
fn robdd_complemented_edge_algebra_and_skipped_levels() {
    let mut bdd = BddManager::new(6, BddLimits::default());
    let x0 = bdd.var(0).unwrap();
    let x1 = bdd.var(1).unwrap();
    let x3 = bdd.var(3).unwrap();
    let x5 = bdd.var(5).unwrap();

    // Canonicality: De Morgan, double negation, distributivity, XOR identities
    let a = bdd.and(x0, x3).unwrap();
    let b = bdd.or(x1, x5).unwrap();
    let ab = bdd.and(a, b).unwrap();
    let lhs = ab.negate();
    let na = a.negate();
    let nb = b.negate();
    let rhs = bdd.or(na, nb).unwrap();
    assert_eq!(lhs, rhs, "De Morgan must yield identical canonical Edge");
    assert_eq!(lhs.negate().negate(), lhs);

    let x3_or_x5 = bdd.or(x3, x5).unwrap();
    let d1 = bdd.and(x0, x3_or_x5).unwrap();
    let d2 = {
        let p = bdd.and(x0, x3).unwrap();
        let q = bdd.and(x0, x5).unwrap();
        bdd.or(p, q).unwrap()
    };
    assert_eq!(d1, d2, "Distributivity must yield identical canonical Edge");

    let x0_and_x5 = bdd.and(x0, x5).unwrap();
    let x1_xor_x5 = bdd.xor(x1, x5).unwrap();
    // Exhaustive enumeration over all 2^6 = 64 assignments comparing sat_count + eval!
    for &(name, edge) in &[
        ("x5_skipped_top", x5),
        ("not_x5_comp_root", x5.negate()),
        ("x0_and_x5_skipped_mid", x0_and_x5),
        ("not_x0_and_x5", x0_and_x5.negate()),
        ("x1_xor_x5", x1_xor_x5),
        ("de_morgan", lhs),
        ("const_false", Edge::FALSE),
        ("const_true", Edge::TRUE),
    ] {
        let mut brute = 0u64;
        for m in 0u64..64 {
            let bits: Vec<bool> = (0..6).map(|i| ((m >> i) & 1) != 0).collect();
            if bdd.eval(edge, &bits) {
                brute += 1;
            }
        }
        let exact = bdd.sat_count(edge).unwrap();
        assert_eq!(exact, U256::from_u64(brute), "sat_count mismatch on {name}");
        if brute > 0 {
            let w = bdd
                .any_sat_min_path(edge)
                .expect("satisfiable edge needs witness");
            assert!(bdd.eval(edge, &w), "witness must satisfy {name}");
        } else {
            assert!(bdd.any_sat_min_path(edge).is_none());
        }
    }
}

#[test]
fn reduced_domain_exhaustive_word_arithmetic() {
    // Exhaustively check 4-bit operations across all 16x16 = 256 pairs!
    let mut bdd = BddManager::new(8, BddLimits::default());
    let mut a_bits = [Edge::FALSE; 4];
    let mut b_bits = [Edge::FALSE; 4];
    for bit in 0..4 {
        a_bits[bit] = bdd.var((bit * 2) as u16).unwrap();
        b_bits[bit] = bdd.var((bit * 2 + 1) as u16).unwrap();
    }
    let a = SymWord { bits: a_bits };
    let b = SymWord { bits: b_bits };

    let sum = a.add(&mut bdd, &b).unwrap();
    let diff = a.sub(&mut bdd, &b).unwrap();
    let unsigned_lt = a.lt_u_edge(&mut bdd, &b).unwrap();
    let unsigned_le_eq = a.le_u_edge(&mut bdd, &b).unwrap();
    let signed_lt = a.lt_s_edge(&mut bdd, &b).unwrap();
    let signed_le_eq = a.le_s_edge(&mut bdd, &b).unwrap();
    let shl_one = a.shl_const(1);
    let shl_five = a.shl_const(5); // 5 & 3 == 1
    let logical_shr = a.shr_u_const(1);
    let arith_shr = a.shr_s_const(1);
    let rotate_left = a.rotl_const(1);
    let rotate_right = a.rotr_const(1);

    for av in 0u8..16 {
        for bv in 0u8..16 {
            let mut bits = [false; 8];
            for bit in 0..4 {
                bits[bit * 2] = ((av >> bit) & 1) != 0;
                bits[bit * 2 + 1] = ((bv >> bit) & 1) != 0;
            }
            let read4 = |w: &SymWord<4>| -> u8 {
                let mut v = 0u8;
                for (i, &bit_edge) in w.bits.iter().enumerate() {
                    if bdd.eval(bit_edge, &bits) {
                        v |= 1 << i;
                    }
                }
                v
            };
            assert_eq!(read4(&sum), av.wrapping_add(bv) & 0x0f);
            assert_eq!(read4(&diff), av.wrapping_sub(bv) & 0x0f);
            assert_eq!(bdd.eval(unsigned_lt, &bits), av < bv);
            assert_eq!(bdd.eval(unsigned_le_eq, &bits), av <= bv);
            let sa = if (av & 8) != 0 {
                (av as i8) - 16
            } else {
                av as i8
            };
            let sb = if (bv & 8) != 0 {
                (bv as i8) - 16
            } else {
                bv as i8
            };
            assert_eq!(bdd.eval(signed_lt, &bits), sa < sb);
            assert_eq!(bdd.eval(signed_le_eq, &bits), sa <= sb);
            assert_eq!(read4(&shl_one), (av << 1) & 0x0f);
            assert_eq!(read4(&shl_five), (av << 1) & 0x0f);
            assert_eq!(read4(&logical_shr), av >> 1);
            assert_eq!(read4(&arith_shr), ((sa >> 1) as u8) & 0x0f);
            assert_eq!(read4(&rotate_left), ((av << 1) | (av >> 3)) & 0x0f);
            assert_eq!(read4(&rotate_right), ((av >> 1) | (av << 3)) & 0x0f);
        }
    }
}

#[test]
fn quota_check_96bit_proves_widened_i64_spec_and_catches_over_restrictive_patch() {
    // Baseline (BUGGY): (used + req) <= limit in 32-bit wrapping arithmetic!
    // Allows overflow bypass when used + req wraps past 2^32.
    let baseline = build_wasm_fn(
        "allow",
        3,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32Add,
            Instruction::LocalGet(2),
            Instruction::I32LeU,
        ],
    );

    // Reference spec (64-bit widened, overflow-free):
    // (uint64_t)used + (uint64_t)req <= (uint64_t)limit
    let spec = build_wasm_fn(
        "allow",
        3,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::I64ExtendI32U,
            Instruction::LocalGet(1),
            Instruction::I64ExtendI32U,
            Instruction::I64Add,
            Instruction::LocalGet(2),
            Instruction::I64ExtendI32U,
            Instruction::I64LeU,
        ],
    );

    // Correct 32-bit fast-path patch using structured early return (`if (used > limit) return 0; return req <= limit - used;`):
    let fixed = build_wasm_fn(
        "allow",
        3,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(2),
            Instruction::I32GtU,
            Instruction::If(BlockType::Empty),
            Instruction::I32Const(0),
            Instruction::Return,
            Instruction::End,
            Instruction::LocalGet(1),
            Instruction::LocalGet(2),
            Instruction::LocalGet(0),
            Instruction::I32Sub,
            Instruction::I32LeU,
        ],
    );

    // Over-restrictive AI patch: requires used <= limit && req < (limit - used) (off-by-one `<` instead of `<=`)!
    let over_restrictive = build_wasm_fn(
        "allow",
        3,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(2),
            Instruction::I32GtU,
            Instruction::If(BlockType::Empty),
            Instruction::I32Const(0),
            Instruction::Return,
            Instruction::End,
            Instruction::LocalGet(1),
            Instruction::LocalGet(2),
            Instruction::LocalGet(0),
            Instruction::I32Sub,
            Instruction::I32LtU,
        ],
    );

    // Reject-all trivial patch: `return 0;`
    let reject_all = build_wasm_fn("allow", 3, &[], &[Instruction::I32Const(0)]);

    let cfg = VerifyConfig::default();

    // 1. Correct 32-bit fast-path vs 64-bit widened spec -> PROVED over all 2^96 states!
    let rep_ok = compare_wasm(&baseline, &fixed, &spec, "allow", cfg);
    assert_eq!(
        rep_ok.verdict,
        Verdict::Proved,
        "summary: {}",
        rep_ok.summary
    );
    assert_eq!(rep_ok.exit_code, 0);
    assert_eq!(
        rep_ok.domain_size.as_deref(),
        Some("79228162514264337593543950336")
    );
    let c_ok = rep_ok.compare.as_ref().unwrap();
    assert_eq!(c_ok.obligations.candidate_incorrect_acceptances, "0");
    assert_eq!(c_ok.obligations.candidate_incorrect_rejections, "0");
    assert_eq!(c_ok.obligations.lost_valid_acceptances, "0");
    assert_eq!(
        c_ok.observed_patch_relation,
        ObservedRelation::StrictTightening
    );
    assert!(!c_ok.obligations.baseline_already_matched_spec);

    // Exact closed-form verification of wrapping overflow bypass count in [0, 2^32)^3:
    assert_eq!(
        c_ok.obligations.corrected_rejections,
        "26409387504754779196416327680"
    );

    // 2. Over-restrictive off-by-one patch -> DISPROVED with exact count 2^32*(2^32+1)/2 = 9223372039002259456!
    let rep_over = compare_wasm(&baseline, &over_restrictive, &spec, "allow", cfg);
    assert_eq!(rep_over.verdict, Verdict::Disproved);
    assert_eq!(rep_over.exit_code, 1);
    let c_over = rep_over.compare.as_ref().unwrap();
    assert_eq!(c_over.obligations.candidate_incorrect_acceptances, "0");
    assert_eq!(
        c_over.obligations.candidate_incorrect_rejections,
        "9223372039002259456"
    );
    assert_eq!(
        c_over.obligations.lost_valid_acceptances,
        "9223372039002259456"
    );
    assert_eq!(rep_over.witnesses.len(), 2);

    // 3. Reject-all patch -> DISPROVED (cannot satisfy nonempty spec)!
    let rep_rej = compare_wasm(&baseline, &reject_all, &spec, "allow", cfg);
    assert_eq!(rep_rej.verdict, Verdict::Disproved);
    assert_ne!(
        rep_rej
            .compare
            .as_ref()
            .unwrap()
            .obligations
            .candidate_incorrect_rejections,
        "0"
    );

    // 4. 2-artifact diff mode: baseline -> fixed satisfies `tighten`, fails `relax` & `equivalent`,
    //    and swapping (fixed, baseline) yields exact inverse (`StrictRelaxation`)!
    let d_tight = diff_wasm(&baseline, &fixed, "allow", DiffExpectation::Tighten, cfg);
    assert_eq!(d_tight.verdict, Verdict::Proved);
    assert_eq!(
        d_tight.diff.as_ref().unwrap().observed_relation,
        ObservedRelation::StrictTightening
    );

    let d_swap = diff_wasm(&fixed, &baseline, "allow", DiffExpectation::Relax, cfg);
    assert_eq!(d_swap.verdict, Verdict::Proved);
    assert_eq!(
        d_swap.diff.as_ref().unwrap().observed_relation,
        ObservedRelation::StrictRelaxation
    );
    assert_eq!(
        d_tight.diff.as_ref().unwrap().partition.only_before_accepts,
        d_swap.diff.as_ref().unwrap().partition.only_after_accepts
    );

    // 5. Identity comparison produces zero differences (`Equal`)
    let d_id = diff_wasm(&fixed, &fixed, "allow", DiffExpectation::Equivalent, cfg);
    assert_eq!(d_id.verdict, Verdict::Proved);
    assert_eq!(
        d_id.diff.as_ref().unwrap().observed_relation,
        ObservedRelation::Equal
    );
}

#[test]
fn structured_branch_stack_br_if_and_polymorphic_dead_code() {
    // Tests:
    // - Value sitting BELOW block entry stack height preserved across inner `block`/`br_if`/`br`
    // - `br_if` consuming condition while preserving result payload on fallthrough
    // - Dead polymorphic instructions after unconditional `br` / `return`
    let wasm = build_wasm_fn(
        "check",
        2,
        &[(1, ValType::I32)],
        &[
            Instruction::LocalGet(0), // prefix value left on operand stack below block!
            Instruction::Block(BlockType::Result(ValType::I32)),
            Instruction::LocalGet(1),
            Instruction::I32Const(10),
            Instruction::I32LtU,
            Instruction::If(BlockType::Empty),
            Instruction::I32Const(7),
            Instruction::LocalSet(2),
            Instruction::I32Const(100),
            Instruction::LocalGet(0),
            Instruction::I32Const(5),
            Instruction::I32Eq,
            Instruction::BrIf(1), // if arg0 == 5 -> branch out of block with 100; else keep 100 on stack!
            Instruction::I32Const(1),
            Instruction::I32Add, // 101
            Instruction::Br(1),
            // Dead stack-polymorphic code after unconditional `br`:
            Instruction::I32Const(999),
            Instruction::Drop,
            Instruction::End,
            Instruction::I32Const(200),
            Instruction::End,
            // Stack now has [arg0, block_result]; compute (arg0 + block_result + local2) == 105
            Instruction::I32Add,
            Instruction::LocalGet(2),
            Instruction::I32Add,
            Instruction::I32Const(105),
            Instruction::I32Eq,
        ],
    );

    let pred = decode_wasm_predicate(&wasm, "check").unwrap();
    let mut bdd = BddManager::new(64, BddLimits::default());
    let sem = execute_symbolic(&mut bdd, &pred, SymExecLimits::default()).unwrap();
    assert!(sem.trap_cond.is_false());
    assert!(sem.return_cond.is_true());

    // Cross-check symbolic result against independent scalar evaluator on corner & random inputs!
    for &(a, b) in &[
        (5u32, 3u32),      // br_if taken -> 5 + 100 + 7 = 112 != 105 -> 0
        (0, 3),            // br_if not taken -> 0 + 101 + 7 = 108 != 105 -> 0
        (0xffff_fffd, 3),  // wrapping add!
        (5, 10),           // else arm -> 5 + 200 + 0 = 205 != 105 -> 0
        (0xffff_ff9d, 10), // 0xffffff9d + 200 = 101 != 105
        (0xffff_ffa1, 10), // 0xffffffa1 + 200 = 105 -> 1!
        (0xffff_fff6, 0),  // 0xfffffff6 + 101 + 7 = 98
        (0xffff_fffd, 0),  // 0xfffffffd + 101 + 7 = 105 -> 1!
    ] {
        let bits = BddManager::encode_interleaved_i32_args(&[a, b]);
        let sym_accept = bdd.eval(sem.return_word.bits[0], &bits);
        let scalar = eval_scalar(&pred, &[a, b]).unwrap();
        assert_eq!(
            scalar,
            EvalOutcome::Returned(u32::from(sym_accept)),
            "mismatch on ({a:#x}, {b:#x})"
        );
    }

    let rep = inspect_wasm(&wasm, "check", VerifyConfig::default());
    assert_eq!(rep.verdict, Verdict::Proved);
}

#[test]
fn traps_strict_bool_unsupported_and_budget_exhaustion_fail_closed() {
    // 1. Reachable `unreachable` trap MUST disprove totality (exit 1), never count as rejection!
    let trap_wasm = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::I32Const(42),
            Instruction::I32Eq,
            Instruction::If(BlockType::Empty),
            Instruction::Unreachable,
            Instruction::End,
            Instruction::I32Const(0),
        ],
    );
    let rep_trap = inspect_wasm(&trap_wasm, "allow", VerifyConfig::default());
    assert_eq!(rep_trap.verdict, Verdict::Disproved);
    assert_eq!(rep_trap.exit_code, 1);
    assert_eq!(rep_trap.witnesses.len(), 1);
    assert_eq!(rep_trap.witnesses[0].args_u32, vec![42]);
    assert_eq!(rep_trap.witnesses[0].outcomes[0].status, "trapped");

    // 2. Non-Boolean return (`return arg0 & 3`) violates strict-bool (exit 1), passes truthy (exit 0)!
    let non_bool = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::I32Const(3),
            Instruction::I32And,
        ],
    );
    let rep_strict = inspect_wasm(&non_bool, "allow", VerifyConfig::default());
    assert_eq!(rep_strict.verdict, Verdict::Disproved);
    assert_eq!(rep_strict.exit_code, 1);
    assert_eq!(rep_strict.witnesses[0].args_u32, vec![2]);

    let truthy_cfg = VerifyConfig {
        return_mode: ReturnMode::Truthy,
        ..VerifyConfig::default()
    };
    let rep_truthy = inspect_wasm(&non_bool, "allow", truthy_cfg);
    assert_eq!(rep_truthy.verdict, Verdict::Proved);
    assert_eq!(rep_truthy.exit_code, 0);

    // 3. Malformed spec in `compare` MUST report offending_role="spec" and suppress partition!
    let good = build_wasm_fn("allow", 1, &[], &[Instruction::I32Const(0)]);
    let rep_bad_spec = compare_wasm(&good, &good, &non_bool, "allow", VerifyConfig::default());
    assert_eq!(rep_bad_spec.verdict, Verdict::Disproved);
    assert_eq!(rep_bad_spec.offending_role.as_deref(), Some("spec"));
    assert!(rep_bad_spec.compare.is_none());

    // 4. Unsupported instruction (`i32.mul`) even inside dead code returns `unknown` (exit 2)!
    let dead_mul = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::I32Const(0),
            Instruction::Return,
            Instruction::LocalGet(0),
            Instruction::I32Const(3),
            Instruction::I32Mul,
        ],
    );
    let rep_unsup = inspect_wasm(&dead_mul, "allow", VerifyConfig::default());
    assert_eq!(rep_unsup.verdict, Verdict::Unknown);
    assert_eq!(rep_unsup.exit_code, 2);
    assert!(!rep_unsup.evidence_complete);

    // 5. Dynamic symbolic shift (`arg0 << arg1`) is now supported bit-precisely via barrel shifter!
    let dyn_shift = build_wasm_fn(
        "allow",
        2,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32Shl,
            Instruction::I32Eqz,
        ],
    );
    let rep_dyn = inspect_wasm(&dyn_shift, "allow", VerifyConfig::default());
    assert_eq!(rep_dyn.verdict, Verdict::Proved);
    assert_eq!(rep_dyn.exit_code, 0);

    // 6. Core Wasm 1.0 floating-point instruction fails closed as `unknown` (exit 2), NOT `invalid`!
    let float_wasm = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::F32Const(0.0_f32),
            Instruction::Drop,
            Instruction::I32Const(1),
        ],
    );
    let rep_float = inspect_wasm(&float_wasm, "allow", VerifyConfig::default());
    assert_eq!(rep_float.verdict, Verdict::Unknown);
    assert_eq!(rep_float.exit_code, 2);
    assert_eq!(rep_float.artifacts.len(), 1);
    assert!(rep_float.domain_bits.is_none());

    // 7. Exhausted BDD node, operation, state-merge, and live-slot budgets ALL return `unknown` (exit 2)!
    let add_cmp = build_wasm_fn(
        "allow",
        3,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32Add,
            Instruction::LocalGet(2),
            Instruction::I32LeU,
        ],
    );
    let mut tiny_nodes = VerifyConfig::default();
    tiny_nodes.bdd_limits.max_nodes = 128;
    assert_eq!(
        inspect_wasm(&add_cmp, "allow", tiny_nodes).verdict,
        Verdict::Unknown
    );

    let mut tiny_ops = VerifyConfig::default();
    tiny_ops.bdd_limits.max_operations = 32;
    assert_eq!(
        inspect_wasm(&add_cmp, "allow", tiny_ops).verdict,
        Verdict::Unknown
    );

    let mut tiny_slots = VerifyConfig::default();
    tiny_slots.sym_limits.max_live_slots = 2;
    let rep_slots = inspect_wasm(&add_cmp, "allow", tiny_slots);
    assert_eq!(rep_slots.verdict, Verdict::Unknown);
    assert!(
        rep_slots.resources.peak_live_slots >= 3,
        "partial peak_live_slots must be preserved on unknown"
    );

    let branchy = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::I32Const(1),
            Instruction::I32And,
            Instruction::If(BlockType::Result(ValType::I32)),
            Instruction::I32Const(1),
            Instruction::Else,
            Instruction::I32Const(0),
            Instruction::End,
        ],
    );
    let mut tiny_merges = VerifyConfig::default();
    tiny_merges.sym_limits.max_state_merges = 0;
    assert_eq!(
        inspect_wasm(&branchy, "allow", tiny_merges).verdict,
        Verdict::Unknown
    );

    // 8. Spec-first well-formedness precedence: bad `spec` beats candidate node-budget `unknown`!
    let mut spec_first_cfg = VerifyConfig::default();
    spec_first_cfg.bdd_limits.max_nodes = 128;
    let rep_spec_first = compare_wasm(&good, &add_cmp, &non_bool, "allow", spec_first_cfg);
    assert_eq!(rep_spec_first.verdict, Verdict::Invalid); // arity mismatch checked first
    let big_1arg = build_wasm_fn(
        "allow",
        1,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(0),
            Instruction::I32Shl,
            Instruction::I32Eqz,
        ],
    );
    let mut spec_first_1arg = VerifyConfig::default();
    spec_first_1arg.bdd_limits.max_nodes = 40;
    let rep_sf = compare_wasm(&good, &big_1arg, &non_bool, "allow", spec_first_1arg);
    assert_eq!(rep_sf.verdict, Verdict::Disproved);
    assert_eq!(rep_sf.offending_role.as_deref(), Some("spec"));

    // 9. Malformed bytes / arity mismatch return `invalid` (exit 3)!
    let rep_mal = inspect_wasm(b"not wasm", "allow", VerifyConfig::default());
    assert_eq!(rep_mal.verdict, Verdict::Invalid);
    assert_eq!(rep_mal.exit_code, 3);
    assert_eq!(rep_mal.artifacts.len(), 1);
    assert!(rep_mal.artifacts[0].export_name.is_none());

    let one_arg = build_wasm_fn("allow", 1, &[], &[Instruction::I32Const(1)]);
    let two_arg = build_wasm_fn("allow", 2, &[], &[Instruction::I32Const(1)]);
    let rep_arity = diff_wasm(
        &one_arg,
        &two_arg,
        "allow",
        DiffExpectation::Equivalent,
        VerifyConfig::default(),
    );
    assert_eq!(rep_arity.verdict, Verdict::Invalid);
    assert_eq!(rep_arity.exit_code, 3);
}

#[test]
fn active_initializers_rejected_and_passive_segments_accepted() {
    // Active data segment targeting an out-of-bounds offset validates in Wasm but traps on instantiation!
    let mut m_active_data = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32], [ValType::I32]);
    m_active_data.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m_active_data.section(&funcs);
    let mut mems = MemorySection::new();
    mems.memory(MemoryType {
        minimum: 0,
        maximum: Some(0),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    m_active_data.section(&mems);
    let mut exports = ExportSection::new();
    exports.export("allow", ExportKind::Func, 0);
    m_active_data.section(&exports);
    let mut code = CodeSection::new();
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::End);
    code.function(&f);
    m_active_data.section(&code);
    let mut data = DataSection::new();
    data.active(0, &ConstExpr::i32_const(0), [0xde, 0xad]);
    m_active_data.section(&data);
    let bytes_active_data = m_active_data.finish();
    let rep_ad = inspect_wasm(&bytes_active_data, "allow", VerifyConfig::default());
    assert_eq!(rep_ad.verdict, Verdict::Unknown);
    assert_eq!(rep_ad.exit_code, 2);

    // Active element segment also fails closed as `unknown` (exit 2)!
    let mut m_active_elem = Module::new();
    let mut types2 = TypeSection::new();
    types2.ty().function([ValType::I32], [ValType::I32]);
    m_active_elem.section(&types2);
    let mut funcs2 = FunctionSection::new();
    funcs2.function(0);
    m_active_elem.section(&funcs2);
    let mut tables = TableSection::new();
    tables.table(TableType {
        element_type: RefType::FUNCREF,
        minimum: 0,
        maximum: Some(0),
        table64: false,
        shared: false,
    });
    m_active_elem.section(&tables);
    let mut exports2 = ExportSection::new();
    exports2.export("allow", ExportKind::Func, 0);
    m_active_elem.section(&exports2);
    let mut elems = ElementSection::new();
    elems.active(
        Some(0),
        &ConstExpr::i32_const(0),
        Elements::Functions(std::borrow::Cow::Borrowed(&[0u32])),
    );
    m_active_elem.section(&elems);
    let mut code2 = CodeSection::new();
    let mut f2 = Function::new([]);
    f2.instruction(&Instruction::I32Const(1));
    f2.instruction(&Instruction::End);
    code2.function(&f2);
    m_active_elem.section(&code2);
    let bytes_active_elem = m_active_elem.finish();
    let rep_elem = inspect_wasm(&bytes_active_elem, "allow", VerifyConfig::default());
    assert_eq!(rep_elem.verdict, Verdict::Unknown);
    assert_eq!(rep_elem.exit_code, 2);

    // Passive data segment cannot trap during instantiation -> accepted!
    let mut m_passive = Module::new();
    let mut types3 = TypeSection::new();
    types3.ty().function([ValType::I32], [ValType::I32]);
    m_passive.section(&types3);
    let mut funcs3 = FunctionSection::new();
    funcs3.function(0);
    m_passive.section(&funcs3);
    let mut exports3 = ExportSection::new();
    exports3.export("allow", ExportKind::Func, 0);
    m_passive.section(&exports3);
    let mut code3 = CodeSection::new();
    let mut f3 = Function::new([]);
    f3.instruction(&Instruction::I32Const(1));
    f3.instruction(&Instruction::End);
    code3.function(&f3);
    m_passive.section(&code3);
    let mut data3 = DataSection::new();
    data3.passive([1, 2, 3]);
    m_passive.section(&data3);
    let rep_pass = inspect_wasm(&m_passive.finish(), "allow", VerifyConfig::default());
    assert_eq!(rep_pass.verdict, Verdict::Proved);
}

#[test]
fn dynamic_shifts_rotates_signed_i64_if_else_br_function_and_minimality() {
    // 1. Dynamic capability bitmask guard (2^64): `(mask >> (role & 31)) & 1` vs `role < 32 && (mask & (1 << role)) != 0`
    let cap_base = build_wasm_fn(
        "allow",
        2,
        &[],
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32ShrU,
            Instruction::I32Const(1),
            Instruction::I32And,
        ],
    );
    let cap_spec = build_wasm_fn(
        "allow",
        2,
        &[],
        &[
            Instruction::LocalGet(1),
            Instruction::I32Const(32),
            Instruction::I32LtU,
            Instruction::If(BlockType::Result(ValType::I32)),
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32ShrU,
            Instruction::I32Const(1),
            Instruction::I32And,
            Instruction::Else,
            Instruction::I32Const(0),
            Instruction::End,
        ],
    );
    let cap_fixed = build_wasm_fn(
        "allow",
        2,
        &[],
        &[
            Instruction::LocalGet(1),
            Instruction::I32Const(32),
            Instruction::I32GeU,
            Instruction::If(BlockType::Empty),
            Instruction::I32Const(0),
            Instruction::Br(1), // branch directly to implicit function frame!
            Instruction::End,
            Instruction::LocalGet(0),
            Instruction::I32Const(1),
            Instruction::LocalGet(1),
            Instruction::I32Shl,
            Instruction::I32And,
            Instruction::I32Const(0),
            Instruction::I32Ne,
        ],
    );
    let rep_cap = compare_wasm(
        &cap_base,
        &cap_fixed,
        &cap_spec,
        "allow",
        VerifyConfig::default(),
    );
    assert_eq!(rep_cap.verdict, Verdict::Proved);
    assert_eq!(rep_cap.domain_bits, Some(64));

    // 2. Boundary shift/rotate counts (31, 32, 63, 64, 65) + signed i64 extension & comparisons!
    for &shift in &[0i64, 1, 31, 32, 63, 64, 65] {
        let w = build_wasm_fn(
            "allow",
            2,
            &[],
            &[
                Instruction::LocalGet(0),
                Instruction::I64ExtendI32S,
                Instruction::I64Const(shift),
                Instruction::I64ShrS,
                Instruction::I64Const(shift),
                Instruction::I64Rotl,
                Instruction::LocalGet(1),
                Instruction::I64ExtendI32S,
                Instruction::I64Const(shift),
                Instruction::I64Rotr,
                Instruction::I64LtS,
            ],
        );
        let pred = decode_wasm_predicate(&w, "allow").unwrap();
        let mut bdd = BddManager::new(64, BddLimits::default());
        let sem = execute_symbolic(&mut bdd, &pred, SymExecLimits::default()).unwrap();
        for &(a, b) in &[
            (0u32, 0u32),
            (0x8000_0000, 0x7fff_ffff),
            (0xffff_ffff, 0),
            (0x1234_5678, 0x9abc_def0),
        ] {
            let bits = BddManager::encode_interleaved_i32_args(&[a, b]);
            let sym_bit = u32::from(bdd.eval(sem.return_word.bits[0], &bits));
            assert_eq!(
                eval_scalar(&pred, &[a, b]).unwrap(),
                EvalOutcome::Returned(sym_bit),
                "shift/rot/i64 mismatch at shift={shift} a={a:#x} b={b:#x}"
            );
        }
    }

    // 2b. Genuinely SYMBOLIC i64 shift/rotate count (`arg1` extended to i64) vs scalar evaluator!
    for op in [
        Instruction::I64Shl,
        Instruction::I64ShrU,
        Instruction::I64ShrS,
        Instruction::I64Rotl,
        Instruction::I64Rotr,
    ] {
        let w = build_wasm_fn(
            "allow",
            2,
            &[],
            &[
                Instruction::LocalGet(0),
                Instruction::I64ExtendI32S,
                Instruction::LocalGet(1),
                Instruction::I64ExtendI32U,
                op.clone(),
                Instruction::I32WrapI64,
                Instruction::I32Const(1),
                Instruction::I32And,
            ],
        );
        let pred = decode_wasm_predicate(&w, "allow").unwrap();
        let mut bdd = BddManager::new(64, BddLimits::default());
        let sem = execute_symbolic(&mut bdd, &pred, SymExecLimits::default()).unwrap();
        for &(a, shift_u32) in &[
            (0x8000_0001u32, 0u32),
            (0x8000_0001, 1),
            (0x8000_0001, 31),
            (0x8000_0001, 32),
            (0x8000_0001, 63),
            (0x8000_0001, 64),
            (0x8000_0001, 65),
            (0x7fff_fffe, 0xffff_ffff),
        ] {
            let bits = BddManager::encode_interleaved_i32_args(&[a, shift_u32]);
            let sym_bit = u32::from(bdd.eval(sem.return_word.bits[0], &bits));
            assert_eq!(
                eval_scalar(&pred, &[a, shift_u32]).unwrap(),
                EvalOutcome::Returned(sym_bit),
                "symbolic i64 shift/rot mismatch at op={op:?} a={a:#x} shift={shift_u32}"
            );
        }
    }

    // 3. Explicit path-lexicographic minimality verification + exhaustive 4-var ITE truth table!
    let mut bdd = BddManager::new(4, BddLimits::default());
    let v0 = bdd.var(0).unwrap();
    let v1 = bdd.var(1).unwrap();
    let v2 = bdd.var(2).unwrap();
    let v3 = bdd.var(3).unwrap();
    // Formula satisfied by (v0,v1,v2,v3) in {(0,1,0,1), (1,0,0,0), (0,1,1,0)} ->
    // path-lexicographically minimal under v0 < v1 < v2 < v3 MUST be [false, true, false, true]!
    let term_first = {
        let p = bdd.and(v0.negate(), v1).unwrap();
        let q = bdd.and(v2.negate(), v3).unwrap();
        bdd.and(p, q).unwrap()
    };
    let term_second = {
        let p = bdd.and(v0, v1.negate()).unwrap();
        let q = bdd.and(v2.negate(), v3.negate()).unwrap();
        bdd.and(p, q).unwrap()
    };
    let term_third = {
        let p = bdd.and(v0.negate(), v1).unwrap();
        let q = bdd.and(v2, v3.negate()).unwrap();
        bdd.and(p, q).unwrap()
    };
    let term_pair = bdd.or(term_first, term_second).unwrap();
    let union = bdd.or(term_pair, term_third).unwrap();
    assert_eq!(
        bdd.any_sat_min_path(union),
        Some(vec![false, true, false, true])
    );

    // Exhaustive complemented-edge ITE equivalence across all 2^4 = 16 assignments:
    let cond_edge = bdd.xor(v0, v2).unwrap().negate();
    let then_edge = bdd.or(v1.negate(), v3).unwrap().negate();
    let else_edge = bdd.and(v0, v3.negate()).unwrap().negate();
    let ite_edge = bdd.ite(cond_edge, then_edge, else_edge).unwrap();
    for m in 0u8..16 {
        let bits = [(m & 1) != 0, (m & 2) != 0, (m & 4) != 0, (m & 8) != 0];
        let fv = bdd.eval(cond_edge, &bits);
        let gv = bdd.eval(then_edge, &bits);
        let hv = bdd.eval(else_edge, &bits);
        assert_eq!(bdd.eval(ite_edge, &bits), if fv { gv } else { hv });
    }
}
