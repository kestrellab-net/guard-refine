//! Command-line interface for `guard-refine`.
//!
//! Deterministic exit codes:
//! - `0` (`proved`): All totality, return-mode, and relational obligations proved.
//! - `1` (`disproved`): Concrete, scalar-replayed counterexample found.
//! - `2` (`unknown`): Unsupported Wasm semantics or analysis budget exhausted.
//! - `3` (`invalid`): Malformed Wasm, signature/arity mismatch, oversized file, or invalid CLI flags.
//! - `4` (`error`): File I/O failure, broken output pipe, or internal invariant failure.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use guard_refine::bdd::BddLimits;
use guard_refine::ingest::MAX_WASM_BYTES;
use guard_refine::refine::{
    ArtifactSummary, DiffExpectation, ReturnMode, TOOL_NAME, TOOL_VERSION, Verdict,
    VerificationReport, VerifyConfig, compare_wasm, diff_wasm, exit_code, inspect_wasm,
    make_cli_failure_report, render_text_report,
};
use guard_refine::symexec::SymExecLimits;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Text,
    Json,
}

#[derive(Default)]
struct CommonOpts {
    export_name: Option<String>,
    format: Option<OutputFormat>,
    return_mode: Option<ReturnMode>,
    out_path: Option<PathBuf>,
    max_nodes: Option<usize>,
    max_ops: Option<u64>,
    max_cache: Option<usize>,
    max_depth: Option<usize>,
    max_merges: Option<u64>,
    max_slots: Option<usize>,
}

impl CommonOpts {
    fn output_format(&self) -> OutputFormat {
        self.format.unwrap_or(OutputFormat::Text)
    }

    fn verify_config(&self) -> VerifyConfig {
        let mut bdd_limits = BddLimits::default();
        if let Some(v) = self.max_nodes {
            bdd_limits.max_nodes = v;
        }
        if let Some(v) = self.max_ops {
            bdd_limits.max_operations = v;
        }
        if let Some(v) = self.max_cache {
            bdd_limits.max_cache_entries = v;
        }
        let mut sym_limits = SymExecLimits::default();
        if let Some(v) = self.max_depth {
            sym_limits.max_control_depth = v;
        }
        if let Some(v) = self.max_merges {
            sym_limits.max_state_merges = v;
        }
        if let Some(v) = self.max_slots {
            sym_limits.max_live_slots = v;
        }
        VerifyConfig {
            return_mode: self.return_mode.unwrap_or(ReturnMode::StrictBool),
            bdd_limits,
            sym_limits,
        }
    }
}

const USAGE_TEXT: &str = "\
guard-refine — offline, bit-precise semantic patch verifier for compiled WebAssembly guards

USAGE:
  guard-refine inspect --module <M.wasm> --export <name> [OPTIONS]
  guard-refine diff    --before <B.wasm> --after <P.wasm> --export <name>
                       --expect <tighten|relax|equivalent> [OPTIONS]
  guard-refine compare --before <B.wasm> --after <P.wasm> --spec <S.wasm> --export <name> [OPTIONS]

OPTIONS:
  --return-mode <strict-bool|truthy>   Return interpretation (default: strict-bool)
  --format <text|json>                 Output format on stdout (default: text)
  --out <file.json>                    Atomically write structured JSON report to path
  --max-nodes <N>                      Maximum ROBDD nodes (default: 2000000)
  --max-ops <N>                        Maximum ROBDD ITE operations (default: 20000000)
  --max-cache <N>                      Maximum ROBDD ITE cache entries (default: 4000000)
  --max-depth <N>                      Maximum Wasm structured block depth (default: 128)
  --max-merges <N>                     Maximum CFG path-merge operations (default: 100000)
  --max-slots <N>                      Maximum aggregate live symbolic slots (default: 65536)
  --help, -h                           Show this help text
  --version, -v                        Print tool version

EXIT CODES:
  0  proved     All totality, return-mode, and relational obligations proved
  1  disproved  Concrete, scalar-replayed counterexample found
  2  unknown    Unsupported Wasm semantics or resource budget exhausted
  3  invalid    Malformed Wasm, signature/arity mismatch, oversized file, or bad CLI usage
  4  error      I/O error, output failure, or internal invariant error
";

fn write_stdout(text: &str) -> io::Result<()> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()
}

fn write_stderr_line(msg: &str) {
    let _ = writeln!(io::stderr().lock(), "{msg}");
}

fn set_unique<T>(slot: &mut Option<T>, val: T, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate option '{flag}' is not permitted"));
    }
    *slot = Some(val);
    Ok(())
}

fn next_nonempty_os(args: &[OsString], idx: &mut usize, flag: &str) -> Result<OsString, String> {
    *idx += 1;
    let val = args
        .get(*idx)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    if val.is_empty() {
        return Err(format!("value for {flag} must not be empty"));
    }
    Ok(val.clone())
}

fn next_nonempty_str(args: &[OsString], idx: &mut usize, flag: &str) -> Result<String, String> {
    let os = next_nonempty_os(args, idx, flag)?;
    let s = os
        .to_str()
        .ok_or_else(|| format!("value for {flag} must be valid UTF-8"))?;
    Ok(s.to_string())
}

fn parse_u64_flag(args: &[OsString], idx: &mut usize, flag: &str) -> Result<u64, String> {
    let raw = next_nonempty_str(args, idx, flag)?;
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer '{raw}' for {flag}"))
}

fn parse_usize_flag(args: &[OsString], idx: &mut usize, flag: &str) -> Result<usize, String> {
    let raw = next_nonempty_str(args, idx, flag)?;
    raw.parse::<usize>()
        .map_err(|_| format!("invalid integer '{raw}' for {flag}"))
}

enum CommonParse {
    Handled,
    Help,
    Unrecognized,
}

fn parse_common_flag(
    args: &[OsString],
    idx: &mut usize,
    flag: &str,
    opts: &mut CommonOpts,
) -> Result<CommonParse, String> {
    match flag {
        "--help" | "-h" => Ok(CommonParse::Help),
        "--export" => {
            let v = next_nonempty_str(args, idx, flag)?;
            set_unique(&mut opts.export_name, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--format" => {
            let v = next_nonempty_str(args, idx, flag)?;
            let parsed = match v.as_str() {
                "text" => OutputFormat::Text,
                "json" => OutputFormat::Json,
                _ => return Err(format!("unsupported --format '{v}' (expected text|json)")),
            };
            set_unique(&mut opts.format, parsed, flag)?;
            Ok(CommonParse::Handled)
        }
        "--return-mode" => {
            let v = next_nonempty_str(args, idx, flag)?;
            let parsed = match v.as_str() {
                "strict-bool" => ReturnMode::StrictBool,
                "truthy" => ReturnMode::Truthy,
                _ => {
                    return Err(format!(
                        "unsupported --return-mode '{v}' (expected strict-bool|truthy)"
                    ));
                }
            };
            set_unique(&mut opts.return_mode, parsed, flag)?;
            Ok(CommonParse::Handled)
        }
        "--out" => {
            let v = next_nonempty_os(args, idx, flag)?;
            set_unique(&mut opts.out_path, PathBuf::from(v), flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-nodes" => {
            let v = parse_usize_flag(args, idx, flag)?;
            if v < 2 {
                return Err("--max-nodes must be >= 2".to_string());
            }
            set_unique(&mut opts.max_nodes, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-ops" => {
            let v = parse_u64_flag(args, idx, flag)?;
            set_unique(&mut opts.max_ops, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-cache" => {
            let v = parse_usize_flag(args, idx, flag)?;
            set_unique(&mut opts.max_cache, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-depth" => {
            let v = parse_usize_flag(args, idx, flag)?;
            if v < 2 {
                return Err("--max-depth must be >= 2".to_string());
            }
            set_unique(&mut opts.max_depth, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-merges" => {
            let v = parse_u64_flag(args, idx, flag)?;
            set_unique(&mut opts.max_merges, v, flag)?;
            Ok(CommonParse::Handled)
        }
        "--max-slots" => {
            let v = parse_usize_flag(args, idx, flag)?;
            if v < 1 {
                return Err("--max-slots must be >= 1".to_string());
            }
            set_unique(&mut opts.max_slots, v, flag)?;
            Ok(CommonParse::Handled)
        }
        _ => Ok(CommonParse::Unrecognized),
    }
}

fn os_flag_str(arg: &OsStr) -> Result<&str, String> {
    arg.to_str()
        .ok_or_else(|| format!("non-UTF-8 option '{}'", arg.to_string_lossy()))
}

enum ReadArtifactErr {
    Oversized(String),
    Io(String),
}

/// Opens an artifact file once, verifies the open descriptor refers to a regular file,
/// and enforces [`MAX_WASM_BYTES`] both via descriptor metadata and a bounded `Read::take`.
fn read_regular_wasm(path: &Path) -> Result<Vec<u8>, ReadArtifactErr> {
    let file = fs::File::open(path)
        .map_err(|e| ReadArtifactErr::Io(format!("unable to open '{}': {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| ReadArtifactErr::Io(format!("unable to stat '{}': {e}", path.display())))?;
    if !meta.is_file() {
        return Err(ReadArtifactErr::Io(format!(
            "'{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() > MAX_WASM_BYTES as u64 {
        return Err(ReadArtifactErr::Oversized(format!(
            "file '{}' exceeds maximum allowed size ({MAX_WASM_BYTES} bytes)",
            path.display()
        )));
    }
    let cap = usize::try_from(meta.len()).unwrap_or(0).min(MAX_WASM_BYTES);
    let mut buf = Vec::with_capacity(cap);
    let mut limited = file.take((MAX_WASM_BYTES as u64) + 1);
    limited
        .read_to_end(&mut buf)
        .map_err(|e| ReadArtifactErr::Io(format!("failed reading '{}': {e}", path.display())))?;
    if buf.len() > MAX_WASM_BYTES {
        return Err(ReadArtifactErr::Oversized(format!(
            "file '{}' grew beyond maximum allowed size ({MAX_WASM_BYTES} bytes)",
            path.display()
        )));
    }
    Ok(buf)
}

fn read_or_report(
    mode: &str,
    role: &str,
    path: &Path,
    common: &CommonOpts,
    prior_artifacts: &[ArtifactSummary],
) -> Result<Vec<u8>, i32> {
    match read_regular_wasm(path) {
        Ok(b) => Ok(b),
        Err(ReadArtifactErr::Oversized(msg)) => {
            let rep = make_cli_failure_report(
                mode,
                common.verify_config(),
                Verdict::Invalid,
                prior_artifacts.to_vec(),
                Some(role),
                format!("Invalid {role} artifact: {msg}"),
                msg,
            );
            Err(emit_report(
                &rep,
                common.output_format(),
                common.out_path.as_deref(),
            ))
        }
        Err(ReadArtifactErr::Io(msg)) => {
            let rep = make_cli_failure_report(
                mode,
                common.verify_config(),
                Verdict::Error,
                prior_artifacts.to_vec(),
                Some(role),
                format!("Failed reading {role} artifact: {msg}"),
                msg,
            );
            Err(emit_report(
                &rep,
                common.output_format(),
                common.out_path.as_deref(),
            ))
        }
    }
}

fn canonical_or_normalized(path: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(path) {
        return c;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            return canon_parent.join(name);
        }
    }
    abs
}

fn check_out_collision(out: &Path, inputs: &[&Path]) -> Result<(), String> {
    let out_norm = canonical_or_normalized(out);
    for inp in inputs {
        if out_norm == canonical_or_normalized(inp) {
            return Err(format!(
                "--out path '{}' collides with input artifact '{}'",
                out.display(),
                inp.display()
            ));
        }
    }
    Ok(())
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if path.exists() {
        let meta = fs::metadata(path).map_err(|e| format!("unable to stat output: {e}"))?;
        if !meta.is_file() {
            return Err(format!(
                "output path '{}' exists and is not a regular file",
                path.display()
            ));
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .ok_or_else(|| "output path has no file name".to_string())?
        .to_string_lossy();
    let pid = std::process::id();

    let mut chosen: Option<(PathBuf, fs::File)> = None;
    for _ in 0..64 {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let candidate = parent.join(format!("{fname}.grtmp.{pid}.{nanos}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                chosen = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => {
                return Err(format!(
                    "failed to create staging file '{}': {e}",
                    candidate.display()
                ));
            }
        }
    }
    let (tmp, mut file) =
        chosen.ok_or_else(|| "exhausted exclusive staging file creation retries".to_string())?;

    let write_res = file
        .write_all(content.as_bytes())
        .and_then(|()| file.flush());
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "failed writing staging file '{}': {e}",
            tmp.display()
        ));
    }

    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed committing output '{}': {e}", path.display())
    })
}

/// Commits `--out` FIRST (when requested) and then writes the report to stdout using fallible
/// I/O so a failed output file or broken pipe never emits contradictory output or panics.
fn emit_report(report: &VerificationReport, format: OutputFormat, out_path: Option<&Path>) -> i32 {
    let json_text = match serde_json::to_string_pretty(report) {
        Ok(mut s) => {
            s.push('\n');
            s
        }
        Err(e) => {
            write_stderr_line(&format!(
                "error: failed to serialize verification report: {e}"
            ));
            return exit_code::ERROR;
        }
    };

    if let Some(p) = out_path {
        if let Err(e) = write_atomic(p, &json_text) {
            write_stderr_line(&format!("error: {e}"));
            return exit_code::ERROR;
        }
    }

    let payload = match format {
        OutputFormat::Json => json_text,
        OutputFormat::Text => render_text_report(report),
    };
    if let Err(e) = write_stdout(&payload) {
        write_stderr_line(&format!("error: failed writing report to stdout: {e}"));
        return exit_code::ERROR;
    }
    report.exit_code
}

fn emit_usage(exit_status: i32) -> i32 {
    if let Err(e) = write_stdout(USAGE_TEXT) {
        write_stderr_line(&format!("error: failed writing usage to stdout: {e}"));
        return exit_code::ERROR;
    }
    exit_status
}

fn run_inspect(args: &[OsString]) -> i32 {
    let mut module_path: Option<PathBuf> = None;
    let mut common = CommonOpts::default();
    let mut i = 2;
    while i < args.len() {
        let flag = match os_flag_str(&args[i]) {
            Ok(s) => s,
            Err(e) => {
                write_stderr_line(&format!("error: {e}"));
                return exit_code::INVALID;
            }
        };
        if flag == "--module" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut module_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else {
            match parse_common_flag(args, &mut i, flag, &mut common) {
                Ok(CommonParse::Handled) => {}
                Ok(CommonParse::Help) => return emit_usage(exit_code::PROVED),
                Ok(CommonParse::Unrecognized) => {
                    write_stderr_line(&format!("error: unrecognized option '{flag}'"));
                    return exit_code::INVALID;
                }
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        }
        i += 1;
    }

    let (Some(mp), Some(exp)) = (module_path, common.export_name.as_deref()) else {
        write_stderr_line("error: inspect requires --module <M.wasm> and --export <name>");
        return exit_code::INVALID;
    };
    if let Some(out) = common.out_path.as_deref() {
        if let Err(e) = check_out_collision(out, &[mp.as_path()]) {
            write_stderr_line(&format!("error: {e}"));
            return exit_code::INVALID;
        }
    }
    let bytes = match read_or_report("inspect", "module", &mp, &common, &[]) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    let rep = inspect_wasm(&bytes, exp, common.verify_config());
    emit_report(&rep, common.output_format(), common.out_path.as_deref())
}

fn run_diff(args: &[OsString]) -> i32 {
    let mut before_path: Option<PathBuf> = None;
    let mut after_path: Option<PathBuf> = None;
    let mut expected: Option<DiffExpectation> = None;
    let mut common = CommonOpts::default();
    let mut i = 2;
    while i < args.len() {
        let flag = match os_flag_str(&args[i]) {
            Ok(s) => s,
            Err(e) => {
                write_stderr_line(&format!("error: {e}"));
                return exit_code::INVALID;
            }
        };
        if flag == "--before" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut before_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else if flag == "--after" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut after_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else if flag == "--expect" {
            match next_nonempty_str(args, &mut i, flag).and_then(|v| {
                let parsed = match v.as_str() {
                    "tighten" => DiffExpectation::Tighten,
                    "relax" => DiffExpectation::Relax,
                    "equivalent" => DiffExpectation::Equivalent,
                    _ => {
                        return Err(format!(
                            "unsupported --expect '{v}' (expected tighten|relax|equivalent)"
                        ));
                    }
                };
                set_unique(&mut expected, parsed, flag)
            }) {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else {
            match parse_common_flag(args, &mut i, flag, &mut common) {
                Ok(CommonParse::Handled) => {}
                Ok(CommonParse::Help) => return emit_usage(exit_code::PROVED),
                Ok(CommonParse::Unrecognized) => {
                    write_stderr_line(&format!("error: unrecognized option '{flag}'"));
                    return exit_code::INVALID;
                }
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        }
        i += 1;
    }

    let (Some(bp), Some(ap), Some(exp), Some(ex)) = (
        before_path,
        after_path,
        common.export_name.as_deref(),
        expected,
    ) else {
        write_stderr_line("error: diff requires --before, --after, --export, and --expect");
        return exit_code::INVALID;
    };
    if let Some(out) = common.out_path.as_deref() {
        if let Err(e) = check_out_collision(out, &[bp.as_path(), ap.as_path()]) {
            write_stderr_line(&format!("error: {e}"));
            return exit_code::INVALID;
        }
    }
    let mut prior = Vec::new();
    let b_bytes = match read_or_report("diff", "before", &bp, &common, &prior) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    if let Some(a) = ArtifactSummary::from_raw_bytes("before", &b_bytes) {
        prior.push(a);
    }
    let a_bytes = match read_or_report("diff", "after", &ap, &common, &prior) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    let rep = diff_wasm(&b_bytes, &a_bytes, exp, ex, common.verify_config());
    emit_report(&rep, common.output_format(), common.out_path.as_deref())
}

fn run_compare(args: &[OsString]) -> i32 {
    let mut before_path: Option<PathBuf> = None;
    let mut after_path: Option<PathBuf> = None;
    let mut spec_path: Option<PathBuf> = None;
    let mut common = CommonOpts::default();
    let mut i = 2;
    while i < args.len() {
        let flag = match os_flag_str(&args[i]) {
            Ok(s) => s,
            Err(e) => {
                write_stderr_line(&format!("error: {e}"));
                return exit_code::INVALID;
            }
        };
        if flag == "--before" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut before_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else if flag == "--after" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut after_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else if flag == "--spec" {
            match next_nonempty_os(args, &mut i, flag)
                .and_then(|v| set_unique(&mut spec_path, PathBuf::from(v), flag))
            {
                Ok(()) => {}
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        } else {
            match parse_common_flag(args, &mut i, flag, &mut common) {
                Ok(CommonParse::Handled) => {}
                Ok(CommonParse::Help) => return emit_usage(exit_code::PROVED),
                Ok(CommonParse::Unrecognized) => {
                    write_stderr_line(&format!("error: unrecognized option '{flag}'"));
                    return exit_code::INVALID;
                }
                Err(e) => {
                    write_stderr_line(&format!("error: {e}"));
                    return exit_code::INVALID;
                }
            }
        }
        i += 1;
    }

    let (Some(bp), Some(ap), Some(sp), Some(exp)) = (
        before_path,
        after_path,
        spec_path,
        common.export_name.as_deref(),
    ) else {
        write_stderr_line("error: compare requires --before, --after, --spec, and --export");
        return exit_code::INVALID;
    };
    if let Some(out) = common.out_path.as_deref() {
        if let Err(e) = check_out_collision(out, &[bp.as_path(), ap.as_path(), sp.as_path()]) {
            write_stderr_line(&format!("error: {e}"));
            return exit_code::INVALID;
        }
    }
    let mut prior = Vec::new();
    let s_bytes = match read_or_report("compare", "spec", &sp, &common, &prior) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    if let Some(a) = ArtifactSummary::from_raw_bytes("spec", &s_bytes) {
        prior.push(a);
    }
    let b_bytes = match read_or_report("compare", "before", &bp, &common, &prior) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    if let Some(a) = ArtifactSummary::from_raw_bytes("before", &b_bytes) {
        prior.push(a);
    }
    let a_bytes = match read_or_report("compare", "after", &ap, &common, &prior) {
        Ok(b) => b,
        Err(rc) => return rc,
    };
    let rep = compare_wasm(&b_bytes, &a_bytes, &s_bytes, exp, common.verify_config());
    emit_report(&rep, common.output_format(), common.out_path.as_deref())
}

fn run_cli() -> i32 {
    let args: Vec<OsString> = env::args_os().collect();
    if args.len() < 2 {
        return emit_usage(exit_code::INVALID);
    }

    let cmd = match os_flag_str(&args[1]) {
        Ok(s) => s,
        Err(e) => {
            write_stderr_line(&format!("error: {e}"));
            return exit_code::INVALID;
        }
    };
    match cmd {
        "--help" | "-h" => emit_usage(exit_code::PROVED),
        "--version" | "-v" => {
            if let Err(e) = write_stdout(&format!("{TOOL_NAME} {TOOL_VERSION}\n")) {
                write_stderr_line(&format!("error: failed writing version to stdout: {e}"));
                return exit_code::ERROR;
            }
            exit_code::PROVED
        }
        "inspect" => run_inspect(&args),
        "diff" => run_diff(&args),
        "compare" => run_compare(&args),
        other => {
            write_stderr_line(&format!("error: unknown subcommand '{other}'"));
            emit_usage(exit_code::INVALID)
        }
    }
}

fn main() -> ExitCode {
    ExitCode::from(run_cli() as u8)
}
