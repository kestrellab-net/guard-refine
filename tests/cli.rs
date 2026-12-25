//! End-to-end CLI integration tests exercising the compiled `guard-refine` binary.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use wasm_encoder::{
    CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction, Module,
    TypeSection, ValType,
};

fn unique_tmp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "guard_refine_cli_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn build_wasm(export: &str, arity: u32, ops: &[Instruction<'_>]) -> Vec<u8> {
    let mut m = Module::new();
    let mut types = TypeSection::new();
    types
        .ty()
        .function(vec![ValType::I32; arity as usize], [ValType::I32]);
    m.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut exports = ExportSection::new();
    exports.export(export, ExportKind::Func, 0);
    m.section(&exports);

    let mut code = CodeSection::new();
    let mut f = Function::new([]);
    for op in ops {
        f.instruction(op);
    }
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);
    m.finish()
}

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_guard-refine"))
}

#[test]
fn cli_compare_diff_inspect_and_atomic_out_work_end_to_end() {
    let dir = unique_tmp_dir("e2e");

    // 3-arg quota check: baseline (wrapping), spec (i64 widened), fixed (safe), over_strict (< instead of <=)
    let baseline = build_wasm(
        "allow",
        3,
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32Add,
            Instruction::LocalGet(2),
            Instruction::I32LeU,
        ],
    );
    let spec = build_wasm(
        "allow",
        3,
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
    let fixed = build_wasm(
        "allow",
        3,
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(2),
            Instruction::I32LeU,
            Instruction::LocalGet(1),
            Instruction::LocalGet(2),
            Instruction::LocalGet(0),
            Instruction::I32Sub,
            Instruction::I32LeU,
            Instruction::I32And,
        ],
    );
    let over_strict = build_wasm(
        "allow",
        3,
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(2),
            Instruction::I32LeU,
            Instruction::LocalGet(1),
            Instruction::LocalGet(2),
            Instruction::LocalGet(0),
            Instruction::I32Sub,
            Instruction::I32LtU,
            Instruction::I32And,
        ],
    );
    let unsupported = build_wasm(
        "allow",
        3,
        &[
            Instruction::LocalGet(0),
            Instruction::LocalGet(1),
            Instruction::I32Mul,
            Instruction::LocalGet(2),
            Instruction::I32LeU,
        ],
    );

    let p_base = dir.join("base.wasm");
    let p_spec = dir.join("spec.wasm");
    let p_fixed = dir.join("fixed.wasm");
    let p_strict = dir.join("strict.wasm");
    let p_mul = dir.join("mul.wasm");
    let p_out = dir.join("report.json");

    fs::write(&p_base, &baseline).unwrap();
    fs::write(&p_spec, &spec).unwrap();
    fs::write(&p_fixed, &fixed).unwrap();
    fs::write(&p_strict, &over_strict).unwrap();
    fs::write(&p_mul, &unsupported).unwrap();

    // 1. compare PROVED (exit 0) + write --out JSON
    let o1 = bin()
        .args(["compare", "--before"])
        .arg(&p_base)
        .arg("--after")
        .arg(&p_fixed)
        .arg("--spec")
        .arg(&p_spec)
        .args(["--export", "allow", "--format", "json", "--out"])
        .arg(&p_out)
        .output()
        .unwrap();
    assert_eq!(o1.status.code(), Some(0));
    let j1: serde_json::Value = serde_json::from_slice(&o1.stdout).unwrap();
    assert_eq!(j1["verdict"], "proved");
    assert_eq!(j1["domain_bits"], 96);
    assert_eq!(fs::read(&p_out).unwrap(), o1.stdout);

    // 2. compare DISPROVED (exit 1) overwriting existing --out atomically + text format on stdout
    let o2 = bin()
        .args(["compare", "--before"])
        .arg(&p_base)
        .arg("--after")
        .arg(&p_strict)
        .arg("--spec")
        .arg(&p_spec)
        .args(["--export", "allow", "--format", "text", "--out"])
        .arg(&p_out)
        .output()
        .unwrap();
    assert_eq!(o2.status.code(), Some(1));
    let txt = String::from_utf8(o2.stdout).unwrap();
    assert!(txt.contains("9223372039002259456"));
    let j2: serde_json::Value = serde_json::from_slice(&fs::read(&p_out).unwrap()).unwrap();
    assert_eq!(j2["verdict"], "disproved");
    assert_eq!(
        j2["compare"]["obligations"]["candidate_incorrect_rejections"],
        "9223372039002259456"
    );

    // 3. diff PROVED (exit 0)
    let o3 = bin()
        .args(["diff", "--before"])
        .arg(&p_base)
        .arg("--after")
        .arg(&p_fixed)
        .args([
            "--export", "allow", "--expect", "tighten", "--format", "json",
        ])
        .output()
        .unwrap();
    assert_eq!(o3.status.code(), Some(0));
    let j3: serde_json::Value = serde_json::from_slice(&o3.stdout).unwrap();
    assert_eq!(j3["diff"]["observed_relation"], "strict_tightening");

    // 4. inspect UNKNOWN on unsupported instruction (exit 2)
    let o4 = bin()
        .args(["inspect", "--module"])
        .arg(&p_mul)
        .args(["--export", "allow", "--format", "json"])
        .output()
        .unwrap();
    assert_eq!(o4.status.code(), Some(2));
    let j4: serde_json::Value = serde_json::from_slice(&o4.stdout).unwrap();
    assert_eq!(j4["verdict"], "unknown");

    // 5. CLI validation: empty flag, duplicate flag, & --out collision all exit 3 (INVALID)
    let o_empty = bin()
        .args(["inspect", "--module", "", "--export", "allow"])
        .output()
        .unwrap();
    assert_eq!(o_empty.status.code(), Some(3));

    let o_dup = bin()
        .args(["inspect", "--module"])
        .arg(&p_fixed)
        .args([
            "--export",
            "allow",
            "--return-mode",
            "strict-bool",
            "--return-mode",
            "truthy",
        ])
        .output()
        .unwrap();
    assert_eq!(o_dup.status.code(), Some(3));

    let o_collide = bin()
        .args(["inspect", "--module"])
        .arg(&p_fixed)
        .args(["--export", "allow", "--out"])
        .arg(&p_fixed)
        .output()
        .unwrap();
    assert_eq!(o_collide.status.code(), Some(3));

    // Subcommand --help exits 0
    for sub in ["inspect", "diff", "compare"] {
        let oh = bin().args([sub, "--help"]).output().unwrap();
        assert_eq!(oh.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&oh.stdout).contains("USAGE:"));
    }

    // 6. Missing input file with --format json emits valid JSON and exits 4 (ERROR)
    let o_missing = bin()
        .args(["inspect", "--module"])
        .arg(dir.join("does_not_exist.wasm"))
        .args(["--export", "allow", "--format", "json"])
        .output()
        .unwrap();
    assert_eq!(o_missing.status.code(), Some(4));
    let j_miss: serde_json::Value = serde_json::from_slice(&o_missing.stdout).unwrap();
    assert_eq!(j_miss["verdict"], "error");
    assert_eq!(j_miss["exit_code"], 4);

    // 7. Oversized > 4 MiB file with --format json emits valid JSON and exits 3 (INVALID)
    let p_big = dir.join("oversized.wasm");
    fs::write(&p_big, vec![0u8; 4 * 1024 * 1024 + 1]).unwrap();
    let o_big = bin()
        .args(["inspect", "--module"])
        .arg(&p_big)
        .args(["--export", "allow", "--format", "json"])
        .output()
        .unwrap();
    assert_eq!(o_big.status.code(), Some(3));
    let j_big: serde_json::Value = serde_json::from_slice(&o_big.stdout).unwrap();
    assert_eq!(j_big["verdict"], "invalid");
    assert_eq!(j_big["exit_code"], 3);

    // 8. Failed --out (directory path) MUST fail BEFORE writing stdout (exit 4, empty stdout!)
    let o_baddir = bin()
        .args(["inspect", "--module"])
        .arg(&p_fixed)
        .args(["--export", "allow", "--format", "json", "--out"])
        .arg(&dir)
        .output()
        .unwrap();
    assert_eq!(o_baddir.status.code(), Some(4));
    assert_eq!(
        o_baddir.stdout, b"",
        "stdout must stay empty when --out commit fails"
    );

    // 9. Closed stdout pipe (read end dropped BEFORE spawn -> race-free!) exits cleanly with code 4 (NEVER panic exit 101!)
    {
        use std::process::Stdio;
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let status = bin()
            .args(["inspect", "--module"])
            .arg(&p_fixed)
            .args(["--export", "allow", "--format", "json"])
            .stdout(Stdio::from(writer))
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(4));
    }

    // 10. Later CLI read failure preserves already-read artifact SHA-256 identity in JSON!
    let o_partial = bin()
        .args(["diff", "--before"])
        .arg(&p_fixed)
        .arg("--after")
        .arg(dir.join("missing_after.wasm"))
        .args([
            "--export", "allow", "--expect", "tighten", "--format", "json",
        ])
        .output()
        .unwrap();
    assert_eq!(o_partial.status.code(), Some(4));
    let j_part: serde_json::Value = serde_json::from_slice(&o_partial.stdout).unwrap();
    assert_eq!(j_part["verdict"], "error");
    assert_eq!(j_part["artifacts"].as_array().unwrap().len(), 1);
    assert_eq!(j_part["artifacts"][0]["role"], "before");

    let _ = fs::remove_dir_all(&dir);
}
