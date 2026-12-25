#![no_main]

use guard_refine::bdd::{BddLimits, BddManager};
use guard_refine::eval::{EvalOutcome, eval_scalar};
use guard_refine::ingest::decode_wasm_predicate;
use guard_refine::symexec::{SymExecLimits, execute_symbolic};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 16 {
        return;
    }
    let (arg_bytes, wasm_bytes) = data.split_at(16);
    let Ok(pred) = decode_wasm_predicate(wasm_bytes, "allow") else {
        return;
    };
    let mut bdd = BddManager::new(
        (pred.arity * 32) as u16,
        BddLimits {
            max_nodes: 8_192,
            max_cache_entries: 16_384,
            max_operations: 50_000,
        },
    );
    let Ok(sem) = execute_symbolic(
        &mut bdd,
        &pred,
        SymExecLimits {
            max_control_depth: 32,
            max_state_merges: 1_000,
            max_live_slots: 4_096,
        },
    ) else {
        return;
    };

    let mut args = Vec::with_capacity(pred.arity);
    for i in 0..pred.arity {
        let chunk: [u8; 4] = arg_bytes[i * 4..(i + 1) * 4].try_into().unwrap();
        args.push(u32::from_le_bytes(chunk));
    }
    let bits = BddManager::encode_interleaved_i32_args(&args);
    let sym_trap = bdd.eval(sem.trap_cond, &bits);
    let scalar =
        eval_scalar(&pred, &args).expect("scalar eval must succeed on validated predicate");
    match scalar {
        EvalOutcome::Trapped { .. } => assert!(sym_trap),
        EvalOutcome::Returned(raw) => {
            assert!(!sym_trap);
            let mut sym_val = 0u32;
            for bit in 0..32 {
                if bdd.eval(sem.return_word.bits[bit], &bits) {
                    sym_val |= 1u32 << bit;
                }
            }
            assert_eq!(
                sym_val, raw,
                "symbolic and scalar return bits must match exactly"
            );
        }
    }
});
