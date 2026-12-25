#![no_main]

use guard_refine::bdd::BddLimits;
use guard_refine::refine::{VerifyConfig, inspect_wasm};
use guard_refine::symexec::SymExecLimits;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let cfg = VerifyConfig {
        bdd_limits: BddLimits {
            max_nodes: 8_192,
            max_cache_entries: 16_384,
            max_operations: 50_000,
        },
        sym_limits: SymExecLimits {
            max_control_depth: 32,
            max_state_merges: 1_000,
            max_live_slots: 4_096,
        },
        ..VerifyConfig::default()
    };
    let r1 = inspect_wasm(data, "allow", cfg);
    let r2 = inspect_wasm(data, "allow", cfg);
    assert_eq!(r1, r2, "inspect_wasm must be deterministic");
    let j1 = serde_json::to_string(&r1).expect("report must serialize to valid JSON");
    let _: serde_json::Value = serde_json::from_str(&j1).expect("serialized JSON must re-parse");
});
