//! Relational verification engine, exact partition counting, witness replay, and structured evidence.
//!
//! Supports three modes:
//! - `inspect`: validates and symbolically summarizes a single predicate (`totality`, `strict-bool`, accept/reject counts).
//! - `diff`: 2-artifact relational refinement (`--expect tighten | relax | equivalent`) with 4-cell exact partition.
//! - `compare`: 3-artifact policy verification (`B`, `P`, `S`) with 8-cell exact partition over `2^(32 * arity)` states.
//!
//! Every emitted witness is checked against the original obligation ROBDD edge, replayed bit-for-bit
//! across all 32 return bits through [`crate::eval::eval_scalar`], and independently verified against
//! the named concrete obligation before any `disproved` verdict can be emitted.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::bdd::{BddError, BddLimits, BddManager, Edge};
use crate::eval::{EvalOutcome, eval_scalar};
use crate::ingest::{
    DecodedPredicate, IngestError, MAX_WASM_BYTES, decode_wasm_predicate, sha256_hex,
};
use crate::symexec::{
    SymExecError, SymExecLimits, SymExecTelemetry, SymbolicSemantics,
    execute_symbolic_with_telemetry,
};
use crate::u256::U256;

pub const TOOL_NAME: &str = "guard-refine";
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SCHEMA_VERSION: u32 = 1;
pub const SEMANTIC_PROFILE: &str = "wasm-i32-pure-v1";
pub const VARIABLE_ORDER: &str = "lsb-interleaved:var=bit*arity+arg";

/// Deterministic CLI exit codes matching Kestrel Lab's verification convention.
pub mod exit_code {
    pub const PROVED: i32 = 0;
    pub const DISPROVED: i32 = 1;
    pub const UNKNOWN: i32 = 2;
    pub const INVALID: i32 = 3;
    pub const ERROR: i32 = 4;
}

/// Return value interpretation policy applied uniformly to every supplied artifact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReturnMode {
    /// Proves `(ret & !1) == 0` across all returning paths; violation disproves (`exit 1`).
    #[default]
    StrictBool,
    /// Normalizes any nonzero `i32` return to `accept` (`ret != 0`).
    Truthy,
}

impl ReturnMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StrictBool => "strict-bool",
            Self::Truthy => "truthy",
        }
    }
}

/// Expected 2-artifact relation for `guard-refine diff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffExpectation {
    /// `P => B` (`P ∧ ¬B` is empty; equality satisfies non-strict tightening).
    Tighten,
    /// `B => P` (`B ∧ ¬P` is empty; equality satisfies non-strict relaxation).
    Relax,
    /// `B <=> P` (`B XOR P` is empty).
    Equivalent,
}

impl DiffExpectation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tighten => "tighten",
            Self::Relax => "relax",
            Self::Equivalent => "equivalent",
        }
    }
}

/// Observed actual 2-artifact relation between `B` and `P`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedRelation {
    Equal,
    StrictTightening,
    StrictRelaxation,
    Mixed,
}

impl ObservedRelation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::StrictTightening => "strict_tightening",
            Self::StrictRelaxation => "strict_relaxation",
            Self::Mixed => "mixed",
        }
    }
}

/// Top-level verification verdict mapped directly to process exit codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Proved,
    Disproved,
    Unknown,
    Invalid,
    Error,
}

impl Verdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proved => "proved",
            Self::Disproved => "disproved",
            Self::Unknown => "unknown",
            Self::Invalid => "invalid",
            Self::Error => "error",
        }
    }

    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Proved => exit_code::PROVED,
            Self::Disproved => exit_code::DISPROVED,
            Self::Unknown => exit_code::UNKNOWN,
            Self::Invalid => exit_code::INVALID,
            Self::Error => exit_code::ERROR,
        }
    }
}

/// Execution configuration for an offline verification run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyConfig {
    pub return_mode: ReturnMode,
    pub bdd_limits: BddLimits,
    pub sym_limits: SymExecLimits,
}

/// Cryptographic binding and decoded metadata for an input WebAssembly artifact.
/// When ingestion fails before full decoding, `sha256` and `byte_len` are still preserved
/// for any supplied non-empty byte buffer within [`MAX_WASM_BYTES`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSummary {
    pub role: String,
    pub sha256: String,
    pub byte_len: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub export_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arity: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_count: Option<usize>,
}

impl ArtifactSummary {
    fn from_pred(role: &str, pred: &DecodedPredicate) -> Self {
        Self {
            role: role.to_string(),
            sha256: pred.sha256.clone(),
            byte_len: pred.byte_len,
            export_name: Some(pred.export_name.clone()),
            arity: Some(pred.arity),
            instruction_count: Some(pred.ops.len()),
            local_count: Some(pred.locals.len()),
        }
    }

    /// Constructs a partial cryptographic identity summary from raw artifact bytes
    /// (for non-empty buffers within [`MAX_WASM_BYTES`]) before decoding completes.
    pub fn from_raw_bytes(role: &str, bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > MAX_WASM_BYTES {
            return None;
        }
        Some(Self {
            role: role.to_string(),
            sha256: sha256_hex(bytes),
            byte_len: bytes.len(),
            export_name: None,
            arity: None,
            instruction_count: None,
            local_count: None,
        })
    }
}

/// Concrete, scalar-replayed disagreement or well-formedness counterexample.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    pub obligation: String,
    pub witness_order: String,
    pub args_u32: Vec<u32>,
    pub args_i32: Vec<i32>,
    pub args_hex: Vec<String>,
    pub outcomes: Vec<ArtifactReplayOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactReplayOutcome {
    pub role: String,
    pub status: String, // "returned" | "trapped"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_return_u32: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trap_offset: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceUsage {
    pub max_nodes: usize,
    pub max_cache_entries: usize,
    pub max_operations: u64,
    pub max_control_depth: usize,
    pub max_state_merges: u64,
    pub max_live_slots: usize,
    pub nodes_allocated: usize,
    pub operations: u64,
    pub ite_cache_hits: u64,
    pub cache_evictions: u64,
    pub state_merges: u64,
    pub peak_live_slots: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectBody {
    pub accept_count: String,
    pub reject_count: String,
    pub trap_count: String,
    pub non_boolean_count: String,
    pub total_verified: bool,
    pub strict_bool_verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_accept_witness: Option<Witness>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_reject_witness: Option<Witness>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffPartition {
    /// `B=0, P=0`
    pub both_reject: String,
    /// `B=0, P=1` (newly accepted)
    pub only_after_accepts: String,
    /// `B=1, P=0` (newly rejected / tightened)
    pub only_before_accepts: String,
    /// `B=1, P=1`
    pub both_accept: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffBody {
    pub expected: DiffExpectation,
    pub observed_relation: ObservedRelation,
    pub partition: DiffPartition,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparePartition {
    /// `B=0, P=0, S=0` — preserved valid rejections
    pub b0_p0_s0: String,
    /// `B=0, P=0, S=1` — unfixed false rejections
    pub b0_p0_s1: String,
    /// `B=0, P=1, S=0` — newly introduced false acceptances
    pub b0_p1_s0: String,
    /// `B=0, P=1, S=1` — newly restored valid acceptances
    pub b0_p1_s1: String,
    /// `B=1, P=0, S=0` — corrected false acceptances (`B ∧ ¬S ∧ ¬P`)
    pub b1_p0_s0: String,
    /// `B=1, P=0, S=1` — previously correct acceptances lost (`B ∧ S ∧ ¬P`)
    pub b1_p0_s1: String,
    /// `B=1, P=1, S=0` — remaining unfixed false acceptances
    pub b1_p1_s0: String,
    /// `B=1, P=1, S=1` — preserved valid acceptances
    pub b1_p1_s1: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareObligations {
    pub baseline_incorrect_acceptances: String,
    pub baseline_incorrect_rejections: String,
    pub candidate_incorrect_acceptances: String,
    pub candidate_incorrect_rejections: String,
    pub lost_valid_acceptances: String,
    pub corrected_rejections: String,
    pub baseline_already_matched_spec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompareBody {
    pub observed_patch_relation: ObservedRelation,
    pub obligations: CompareObligations,
    pub partition: ComparePartition,
}

/// Complete, self-contained deterministic verification evidence document.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub schema_version: u32,
    pub tool: String,
    pub tool_version: String,
    pub mode: String,
    pub semantic_profile: String,
    pub return_mode: ReturnMode,
    pub variable_order: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain_size: Option<String>,
    pub verdict: Verdict,
    pub exit_code: i32,
    pub evidence_complete: bool,
    pub summary: String,
    pub artifacts: Vec<ArtifactSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offending_role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inspect: Option<InspectBody>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff: Option<DiffBody>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare: Option<CompareBody>,
    pub witnesses: Vec<Witness>,
    pub resources: ResourceUsage,
}

#[derive(Clone, Copy)]
struct AnalyzedPredicate<'a> {
    role: &'a str,
    pred: &'a DecodedPredicate,
    sem: SymbolicSemantics,
    accept: Edge,
    non_bool: Edge,
}

fn empty_resources(cfg: VerifyConfig) -> ResourceUsage {
    ResourceUsage {
        max_nodes: cfg.bdd_limits.max_nodes,
        max_cache_entries: cfg.bdd_limits.max_cache_entries,
        max_operations: cfg.bdd_limits.max_operations,
        max_control_depth: cfg.sym_limits.max_control_depth,
        max_state_merges: cfg.sym_limits.max_state_merges,
        max_live_slots: cfg.sym_limits.max_live_slots,
        nodes_allocated: 0,
        operations: 0,
        ite_cache_hits: 0,
        cache_evictions: 0,
        state_merges: 0,
        peak_live_slots: 0,
    }
}

fn snapshot_resources(
    cfg: VerifyConfig,
    bdd: &BddManager,
    state_merges: u64,
    peak_live_slots: usize,
) -> ResourceUsage {
    let st = bdd.stats();
    ResourceUsage {
        max_nodes: cfg.bdd_limits.max_nodes,
        max_cache_entries: cfg.bdd_limits.max_cache_entries,
        max_operations: cfg.bdd_limits.max_operations,
        max_control_depth: cfg.sym_limits.max_control_depth,
        max_state_merges: cfg.sym_limits.max_state_merges,
        max_live_slots: cfg.sym_limits.max_live_slots,
        nodes_allocated: st.nodes_allocated,
        operations: st.operations,
        ite_cache_hits: st.ite_cache_hits,
        cache_evictions: st.cache_evictions,
        state_merges,
        peak_live_slots,
    }
}

struct FailureSpec {
    verdict: Verdict,
    offending_role: Option<String>,
    summary: String,
    failure_reason: String,
}

fn make_failure_report(
    mode: &str,
    cfg: VerifyConfig,
    artifacts: Vec<ArtifactSummary>,
    resources: ResourceUsage,
    spec: FailureSpec,
) -> VerificationReport {
    VerificationReport {
        schema_version: SCHEMA_VERSION,
        tool: TOOL_NAME.to_string(),
        tool_version: TOOL_VERSION.to_string(),
        mode: mode.to_string(),
        semantic_profile: SEMANTIC_PROFILE.to_string(),
        return_mode: cfg.return_mode,
        variable_order: VARIABLE_ORDER.to_string(),
        domain_bits: None,
        domain_size: None,
        verdict: spec.verdict,
        exit_code: spec.verdict.exit_code(),
        evidence_complete: false,
        summary: spec.summary,
        artifacts,
        offending_role: spec.offending_role,
        failure_reason: Some(spec.failure_reason),
        inspect: None,
        diff: None,
        compare: None,
        witnesses: Vec::new(),
        resources,
    }
}

/// Constructs a structured evidence report for CLI-stage failures (such as oversized artifacts
/// or file I/O errors) so `--format json` and `--out` remain schema-conformant on all failure paths.
pub fn make_cli_failure_report(
    mode: &str,
    cfg: VerifyConfig,
    verdict: Verdict,
    artifacts: Vec<ArtifactSummary>,
    offending_role: Option<&str>,
    summary: String,
    failure_reason: String,
) -> VerificationReport {
    make_failure_report(
        mode,
        cfg,
        artifacts,
        empty_resources(cfg),
        FailureSpec {
            verdict,
            offending_role: offending_role.map(str::to_string),
            summary,
            failure_reason,
        },
    )
}

fn map_ingest_err(
    mode: &str,
    cfg: VerifyConfig,
    role: &str,
    err: IngestError,
    artifacts: Vec<ArtifactSummary>,
) -> VerificationReport {
    match err {
        IngestError::Invalid { message } => make_failure_report(
            mode,
            cfg,
            artifacts,
            empty_resources(cfg),
            FailureSpec {
                verdict: Verdict::Invalid,
                offending_role: Some(role.to_string()),
                summary: format!("Invalid {role} artifact: {message}"),
                failure_reason: message,
            },
        ),
        IngestError::Unsupported {
            opcode,
            offset,
            detail,
        } => make_failure_report(
            mode,
            cfg,
            artifacts,
            empty_resources(cfg),
            FailureSpec {
                verdict: Verdict::Unknown,
                offending_role: Some(role.to_string()),
                summary: format!("Unsupported semantics in {role} ({opcode} @ byte {offset})"),
                failure_reason: format!("{opcode} at byte offset {offset}: {detail}"),
            },
        ),
    }
}

#[derive(Clone, Copy, Default)]
struct SymTotals {
    merges: u64,
    peak_slots: usize,
}

fn map_sym_err(
    mode: &str,
    cfg: VerifyConfig,
    role: &str,
    err: &SymExecError,
    artifacts: Vec<ArtifactSummary>,
    bdd: &BddManager,
    totals: SymTotals,
) -> VerificationReport {
    let res = snapshot_resources(cfg, bdd, totals.merges, totals.peak_slots);
    let (verdict, detail) = match err {
        SymExecError::Bdd(
            BddError::NodeBudgetExceeded { .. } | BddError::OperationBudgetExceeded { .. },
        )
        | SymExecError::ControlDepthExceeded { .. }
        | SymExecError::StateMergeBudgetExceeded { .. }
        | SymExecError::LiveSlotBudgetExceeded { .. } => (Verdict::Unknown, err.to_string()),
        SymExecError::Bdd(BddError::InvalidVariable { .. } | BddError::CardinalityOverflow)
        | SymExecError::InternalInvariant { .. } => (Verdict::Error, err.to_string()),
    };
    make_failure_report(
        mode,
        cfg,
        artifacts,
        res,
        FailureSpec {
            verdict,
            offending_role: Some(role.to_string()),
            summary: format!("Symbolic lowering stopped on {role}: {detail}"),
            failure_reason: detail,
        },
    )
}

fn verify_concrete_obligation(
    obligation: &str,
    return_mode: ReturnMode,
    outcomes: &[ArtifactReplayOutcome],
) -> Result<(), String> {
    let find_role = |r: &str| -> Result<&ArtifactReplayOutcome, String> {
        outcomes
            .iter()
            .find(|o| o.role == r)
            .ok_or_else(|| format!("missing concrete outcome for role '{r}' on '{obligation}'"))
    };
    let require_returned_accept = |r: &str, expected: bool| -> Result<(), String> {
        let o = find_role(r)?;
        if o.status != "returned" {
            return Err(format!(
                "obligation '{obligation}' expected role '{r}' to return, got '{}'",
                o.status
            ));
        }
        if o.accepted != Some(expected) {
            return Err(format!(
                "obligation '{obligation}' expected role '{r}' accepted={expected}, got {:?} (raw={:?})",
                o.accepted, o.raw_return_u32
            ));
        }
        Ok(())
    };

    if let Some(role) = obligation.strip_suffix("_reachable_trap") {
        let o = find_role(role)?;
        if o.status != "trapped" {
            return Err(format!(
                "obligation '{obligation}' expected role '{role}' to trap, got '{}'",
                o.status
            ));
        }
        return Ok(());
    }
    if let Some(role) = obligation.strip_suffix("_non_boolean_return") {
        let o = find_role(role)?;
        if o.status != "returned" {
            return Err(format!(
                "obligation '{obligation}' expected role '{role}' to return, got '{}'",
                o.status
            ));
        }
        let raw = o.raw_return_u32.ok_or_else(|| {
            format!("obligation '{obligation}' missing raw return on role '{role}'")
        })?;
        if (raw & !1u32) == 0 {
            return Err(format!(
                "obligation '{obligation}' expected non-boolean return on '{role}', got {raw}"
            ));
        }
        return Ok(());
    }

    match obligation {
        "sample_accept" => require_returned_accept("module", true),
        "sample_reject" => {
            require_returned_accept("module", false)?;
            if return_mode == ReturnMode::StrictBool
                && find_role("module")?.raw_return_u32 != Some(0)
            {
                return Err("sample_reject under strict-bool must return exact 0".to_string());
            }
            Ok(())
        }
        "only_after_accepts" => {
            require_returned_accept("before", false)?;
            require_returned_accept("after", true)
        }
        "only_before_accepts" => {
            require_returned_accept("before", true)?;
            require_returned_accept("after", false)
        }
        "candidate_incorrect_acceptance" => {
            require_returned_accept("after", true)?;
            require_returned_accept("spec", false)
        }
        "candidate_incorrect_rejection" => {
            require_returned_accept("after", false)?;
            require_returned_accept("spec", true)
        }
        "lost_valid_acceptance" => {
            require_returned_accept("before", true)?;
            require_returned_accept("after", false)?;
            require_returned_accept("spec", true)
        }
        other => Err(format!(
            "unrecognized concrete witness obligation '{other}'"
        )),
    }
}

/// Extracts the path-lexicographically minimal witness for a **non-false** obligation edge,
/// asserts that it satisfies `edge`, replays every target artifact concretely via [`eval_scalar`]
/// comparing all 32 return bits, and independently verifies the named concrete obligation.
fn extract_and_replay_witness(
    bdd: &BddManager,
    obligation: &str,
    edge: Edge,
    arity: usize,
    return_mode: ReturnMode,
    targets: &[(&str, &DecodedPredicate, &AnalyzedPredicate<'_>)],
) -> Result<Witness, String> {
    if edge.is_false() {
        return Err(format!(
            "internal error: requested witness for unsatisfiable obligation '{obligation}'"
        ));
    }
    let Some(bits) = bdd.any_sat_min_path(edge) else {
        return Err(format!(
            "internal error: non-false obligation '{obligation}' yielded no witness"
        ));
    };
    if !bdd.eval(edge, &bits) {
        return Err(format!(
            "internal error: extracted witness for '{obligation}' does not satisfy obligation edge"
        ));
    }

    let args_u32 = BddManager::decode_interleaved_i32_args(&bits, arity);
    let args_i32: Vec<i32> = args_u32.iter().map(|&u| u as i32).collect();
    let args_hex: Vec<String> = args_u32.iter().map(|&u| format!("0x{u:08x}")).collect();

    let mut outcomes = Vec::with_capacity(targets.len());
    for &(role, pred, analyzed) in targets {
        let scalar = eval_scalar(pred, &args_u32)
            .map_err(|e| format!("scalar replay error on {role}: {e}"))?;
        let sym_trapped = bdd.eval(analyzed.sem.trap_cond, &bits);
        let sym_accept = bdd.eval(analyzed.accept, &bits);
        let sym_non_bool = bdd.eval(analyzed.non_bool, &bits);

        match scalar {
            EvalOutcome::Trapped { offset } => {
                if !sym_trapped {
                    return Err(format!(
                        "replay mismatch on {role}: scalar trapped at offset {offset} but symbolic model returned"
                    ));
                }
                outcomes.push(ArtifactReplayOutcome {
                    role: role.to_string(),
                    status: "trapped".to_string(),
                    raw_return_u32: None,
                    accepted: None,
                    trap_offset: Some(offset),
                });
            }
            EvalOutcome::Returned(raw) => {
                if sym_trapped {
                    return Err(format!(
                        "replay mismatch on {role}: scalar returned {raw:#x} but symbolic model trapped"
                    ));
                }
                // Reconstruct all 32 return bits symbolically and verify bit-for-bit equality!
                let mut sym_raw = 0u32;
                for (bit, &bit_edge) in analyzed.sem.return_word.bits.iter().enumerate() {
                    if bdd.eval(bit_edge, &bits) {
                        sym_raw |= 1u32 << bit;
                    }
                }
                if sym_raw != raw {
                    return Err(format!(
                        "replay mismatch on {role}: scalar raw return {raw:#010x} != symbolic return {sym_raw:#010x}"
                    ));
                }

                let raw_non_bool = (raw & !1u32) != 0;
                if raw_non_bool != sym_non_bool {
                    return Err(format!(
                        "replay mismatch on {role}: strict-bool mismatch (raw={raw:#x}, sym_non_bool={sym_non_bool})"
                    ));
                }
                let accepted_opt = match return_mode {
                    ReturnMode::StrictBool => {
                        if raw_non_bool {
                            None
                        } else {
                            Some(raw == 1)
                        }
                    }
                    ReturnMode::Truthy => Some(raw != 0),
                };
                if accepted_opt.unwrap_or(false) != sym_accept {
                    return Err(format!(
                        "replay mismatch on {role}: scalar accepted={accepted_opt:?} (raw={raw:#x}) != symbolic accepted={sym_accept}"
                    ));
                }
                outcomes.push(ArtifactReplayOutcome {
                    role: role.to_string(),
                    status: "returned".to_string(),
                    raw_return_u32: Some(raw),
                    accepted: accepted_opt,
                    trap_offset: None,
                });
            }
        }
    }

    verify_concrete_obligation(obligation, return_mode, &outcomes)?;

    Ok(Witness {
        obligation: obligation.to_string(),
        witness_order: VARIABLE_ORDER.to_string(),
        args_u32,
        args_i32,
        args_hex,
        outcomes,
    })
}

fn analyze_one<'a>(
    bdd: &mut BddManager,
    role: &'a str,
    pred: &'a DecodedPredicate,
    cfg: VerifyConfig,
    telemetry: &mut SymExecTelemetry,
) -> Result<AnalyzedPredicate<'a>, SymExecError> {
    let sem = execute_symbolic_with_telemetry(bdd, pred, cfg.sym_limits, telemetry)?;
    let high_bits = sem.return_word.has_high_bits(bdd)?;
    let non_bool = bdd.and(sem.return_cond, high_bits)?;
    let accept = match cfg.return_mode {
        ReturnMode::StrictBool => {
            let valid_return = bdd.and(sem.return_cond, high_bits.negate())?;
            bdd.and(valid_return, sem.return_word.bits[0])?
        }
        ReturnMode::Truthy => {
            let nonzero = sem.return_word.is_nonzero(bdd)?;
            bdd.and(sem.return_cond, nonzero)?
        }
    };
    Ok(AnalyzedPredicate {
        role,
        pred,
        sem,
        accept,
        non_bool,
    })
}

fn classify_relation(only_before: U256, only_after: U256) -> ObservedRelation {
    match (only_before.is_zero(), only_after.is_zero()) {
        (true, true) => ObservedRelation::Equal,
        (false, true) => ObservedRelation::StrictTightening,
        (true, false) => ObservedRelation::StrictRelaxation,
        (false, false) => ObservedRelation::Mixed,
    }
}

/// Checks totality (`trap_cond == FALSE`) and, under `StrictBool`, Boolean-valued return
/// (`non_bool == FALSE`) across `analyzed` in the caller's priority order.
fn check_well_formedness(
    mode: &str,
    cfg: VerifyConfig,
    bdd: &BddManager,
    arity: usize,
    artifacts: &[ArtifactSummary],
    analyzed: &[AnalyzedPredicate<'_>],
    totals: SymTotals,
) -> Option<VerificationReport> {
    let domain_bits = (arity * 32) as u32;
    let domain_size = U256::pow2(domain_bits).map(U256::to_decimal_string);
    let resources = snapshot_resources(cfg, bdd, totals.merges, totals.peak_slots);

    for item in analyzed {
        if !item.sem.trap_cond.is_false() {
            let targets = [(item.role, item.pred, item)];
            let witness = match extract_and_replay_witness(
                bdd,
                &format!("{}_reachable_trap", item.role),
                item.sem.trap_cond,
                arity,
                cfg.return_mode,
                &targets,
            ) {
                Ok(w) => w,
                Err(msg) => {
                    return Some(make_failure_report(
                        mode,
                        cfg,
                        artifacts.to_vec(),
                        resources,
                        FailureSpec {
                            verdict: Verdict::Error,
                            offending_role: Some(item.role.to_string()),
                            summary: "Internal witness replay failure".to_string(),
                            failure_reason: msg,
                        },
                    ));
                }
            };
            let trap_cnt = bdd
                .sat_count(item.sem.trap_cond)
                .map_or_else(|_| "overflow".to_string(), U256::to_decimal_string);
            return Some(VerificationReport {
                schema_version: SCHEMA_VERSION,
                tool: TOOL_NAME.to_string(),
                tool_version: TOOL_VERSION.to_string(),
                mode: mode.to_string(),
                semantic_profile: SEMANTIC_PROFILE.to_string(),
                return_mode: cfg.return_mode,
                variable_order: VARIABLE_ORDER.to_string(),
                domain_bits: Some(domain_bits),
                domain_size,
                verdict: Verdict::Disproved,
                exit_code: Verdict::Disproved.exit_code(),
                evidence_complete: true,
                summary: format!(
                    "Artifact '{}' violates totality: reachable `unreachable` trap on {} input(s)",
                    item.role, trap_cnt
                ),
                artifacts: artifacts.to_vec(),
                offending_role: Some(item.role.to_string()),
                failure_reason: Some(format!(
                    "reachable trap in '{}' ({} inputs); relational partition suppressed",
                    item.role, trap_cnt
                )),
                inspect: None,
                diff: None,
                compare: None,
                witnesses: vec![witness],
                resources,
            });
        }

        if cfg.return_mode == ReturnMode::StrictBool && !item.non_bool.is_false() {
            let targets = [(item.role, item.pred, item)];
            let witness = match extract_and_replay_witness(
                bdd,
                &format!("{}_non_boolean_return", item.role),
                item.non_bool,
                arity,
                cfg.return_mode,
                &targets,
            ) {
                Ok(w) => w,
                Err(msg) => {
                    return Some(make_failure_report(
                        mode,
                        cfg,
                        artifacts.to_vec(),
                        resources,
                        FailureSpec {
                            verdict: Verdict::Error,
                            offending_role: Some(item.role.to_string()),
                            summary: "Internal witness replay failure".to_string(),
                            failure_reason: msg,
                        },
                    ));
                }
            };
            let nb_cnt = bdd
                .sat_count(item.non_bool)
                .map_or_else(|_| "overflow".to_string(), U256::to_decimal_string);
            return Some(VerificationReport {
                schema_version: SCHEMA_VERSION,
                tool: TOOL_NAME.to_string(),
                tool_version: TOOL_VERSION.to_string(),
                mode: mode.to_string(),
                semantic_profile: SEMANTIC_PROFILE.to_string(),
                return_mode: cfg.return_mode,
                variable_order: VARIABLE_ORDER.to_string(),
                domain_bits: Some(domain_bits),
                domain_size,
                verdict: Verdict::Disproved,
                exit_code: Verdict::Disproved.exit_code(),
                evidence_complete: true,
                summary: format!(
                    "Artifact '{}' violates strict-bool return contract: returns value outside {{0,1}} on {} input(s)",
                    item.role, nb_cnt
                ),
                artifacts: artifacts.to_vec(),
                offending_role: Some(item.role.to_string()),
                failure_reason: Some(format!(
                    "strict-bool violation in '{}' ({} inputs); relational partition suppressed",
                    item.role, nb_cnt
                )),
                inspect: None,
                diff: None,
                compare: None,
                witnesses: vec![witness],
                resources,
            });
        }
    }
    None
}

/// Inspects a single compiled WebAssembly predicate module.
pub fn inspect_wasm(wasm_bytes: &[u8], export_name: &str, cfg: VerifyConfig) -> VerificationReport {
    let pred = match decode_wasm_predicate(wasm_bytes, export_name) {
        Ok(p) => p,
        Err(e) => {
            let partial: Vec<ArtifactSummary> =
                ArtifactSummary::from_raw_bytes("module", wasm_bytes)
                    .into_iter()
                    .collect();
            return map_ingest_err("inspect", cfg, "module", e, partial);
        }
    };
    let artifacts = vec![ArtifactSummary::from_pred("module", &pred)];
    let domain_bits = (pred.arity * 32) as u32;
    let Some(domain) = U256::pow2(domain_bits) else {
        return make_failure_report(
            "inspect",
            cfg,
            artifacts,
            empty_resources(cfg),
            FailureSpec {
                verdict: Verdict::Error,
                offending_role: Some("module".to_string()),
                summary: "Domain cardinality overflow".to_string(),
                failure_reason: "domain_bits >= 256".to_string(),
            },
        );
    };

    let mut bdd = BddManager::new(domain_bits as u16, cfg.bdd_limits);
    let mut telemetry = SymExecTelemetry::default();
    let analyzed = match analyze_one(&mut bdd, "module", &pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "inspect",
                cfg,
                "module",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };

    // Build reject edge BEFORE snapshotting final resource telemetry.
    let reject_edge_res: Result<Edge, BddError> = match cfg.return_mode {
        ReturnMode::StrictBool => {
            let valid_return = bdd.and(analyzed.sem.return_cond, analyzed.non_bool.negate());
            valid_return.and_then(|vr| bdd.and(vr, analyzed.accept.negate()))
        }
        ReturnMode::Truthy => bdd.and(analyzed.sem.return_cond, analyzed.accept.negate()),
    };
    let reject_edge = match reject_edge_res {
        Ok(e) => e,
        Err(e) => {
            let sym_err = SymExecError::from(e);
            return map_sym_err("inspect", cfg, "module", &sym_err, artifacts, &bdd, totals);
        }
    };

    let resources = snapshot_resources(cfg, &bdd, totals.merges, totals.peak_slots);
    let counts_res: Result<(U256, U256, U256, U256), BddError> = (|| {
        Ok((
            bdd.sat_count(analyzed.sem.trap_cond)?,
            bdd.sat_count(analyzed.non_bool)?,
            bdd.sat_count(analyzed.accept)?,
            bdd.sat_count(reject_edge)?,
        ))
    })();
    let (trap_count, non_bool_count, accept_count, reject_count) = match counts_res {
        Ok(t) => t,
        Err(e) => {
            return make_failure_report(
                "inspect",
                cfg,
                artifacts,
                resources,
                FailureSpec {
                    verdict: Verdict::Error,
                    offending_role: Some("module".to_string()),
                    summary: "Cardinality overflow".to_string(),
                    failure_reason: e.to_string(),
                },
            );
        }
    };

    let mut witnesses = Vec::new();
    let targets = [("module", &pred, &analyzed)];

    if !trap_count.is_zero() {
        match extract_and_replay_witness(
            &bdd,
            "module_reachable_trap",
            analyzed.sem.trap_cond,
            pred.arity,
            cfg.return_mode,
            &targets,
        ) {
            Ok(w) => witnesses.push(w),
            Err(msg) => {
                return make_failure_report(
                    "inspect",
                    cfg,
                    artifacts,
                    resources,
                    FailureSpec {
                        verdict: Verdict::Error,
                        offending_role: Some("module".to_string()),
                        summary: "Internal witness replay failure".to_string(),
                        failure_reason: msg,
                    },
                );
            }
        }
    }
    if cfg.return_mode == ReturnMode::StrictBool && !non_bool_count.is_zero() {
        match extract_and_replay_witness(
            &bdd,
            "module_non_boolean_return",
            analyzed.non_bool,
            pred.arity,
            cfg.return_mode,
            &targets,
        ) {
            Ok(w) => witnesses.push(w),
            Err(msg) => {
                return make_failure_report(
                    "inspect",
                    cfg,
                    artifacts,
                    resources,
                    FailureSpec {
                        verdict: Verdict::Error,
                        offending_role: Some("module".to_string()),
                        summary: "Internal witness replay failure".to_string(),
                        failure_reason: msg,
                    },
                );
            }
        }
    }

    let sample_accept_witness = if accept_count.is_zero() {
        None
    } else {
        match extract_and_replay_witness(
            &bdd,
            "sample_accept",
            analyzed.accept,
            pred.arity,
            cfg.return_mode,
            &targets,
        ) {
            Ok(w) => Some(w),
            Err(msg) => {
                return make_failure_report(
                    "inspect",
                    cfg,
                    artifacts,
                    resources,
                    FailureSpec {
                        verdict: Verdict::Error,
                        offending_role: Some("module".to_string()),
                        summary: "Internal witness replay failure".to_string(),
                        failure_reason: msg,
                    },
                );
            }
        }
    };

    let sample_reject_witness = if reject_count.is_zero() {
        None
    } else {
        match extract_and_replay_witness(
            &bdd,
            "sample_reject",
            reject_edge,
            pred.arity,
            cfg.return_mode,
            &targets,
        ) {
            Ok(w) => Some(w),
            Err(msg) => {
                return make_failure_report(
                    "inspect",
                    cfg,
                    artifacts,
                    resources,
                    FailureSpec {
                        verdict: Verdict::Error,
                        offending_role: Some("module".to_string()),
                        summary: "Internal witness replay failure".to_string(),
                        failure_reason: msg,
                    },
                );
            }
        }
    };

    let total_verified = trap_count.is_zero();
    let strict_bool_verified = non_bool_count.is_zero();
    let wf_ok = total_verified && (cfg.return_mode == ReturnMode::Truthy || strict_bool_verified);
    let verdict = if wf_ok {
        Verdict::Proved
    } else {
        Verdict::Disproved
    };

    VerificationReport {
        schema_version: SCHEMA_VERSION,
        tool: TOOL_NAME.to_string(),
        tool_version: TOOL_VERSION.to_string(),
        mode: "inspect".to_string(),
        semantic_profile: SEMANTIC_PROFILE.to_string(),
        return_mode: cfg.return_mode,
        variable_order: VARIABLE_ORDER.to_string(),
        domain_bits: Some(domain_bits),
        domain_size: Some(domain.to_decimal_string()),
        verdict,
        exit_code: verdict.exit_code(),
        evidence_complete: true,
        summary: if wf_ok {
            format!(
                "Inspected '{}' over 2^{domain_bits} inputs: accepts {}, rejects {}",
                pred.export_name,
                accept_count.to_decimal_string(),
                reject_count.to_decimal_string()
            )
        } else {
            format!(
                "Inspection disproved predicate well-formedness on '{}': traps={}, non_boolean={}",
                pred.export_name,
                trap_count.to_decimal_string(),
                non_bool_count.to_decimal_string()
            )
        },
        artifacts,
        offending_role: if wf_ok {
            None
        } else {
            Some("module".to_string())
        },
        failure_reason: if wf_ok {
            None
        } else {
            Some("predicate failed totality or strict-bool contract".to_string())
        },
        inspect: Some(InspectBody {
            accept_count: accept_count.to_decimal_string(),
            reject_count: reject_count.to_decimal_string(),
            trap_count: trap_count.to_decimal_string(),
            non_boolean_count: non_bool_count.to_decimal_string(),
            total_verified,
            strict_bool_verified,
            sample_accept_witness,
            sample_reject_witness,
        }),
        diff: None,
        compare: None,
        witnesses,
        resources,
    }
}

/// Performs 2-artifact relational refinement (`guard-refine diff`).
pub fn diff_wasm(
    before_bytes: &[u8],
    after_bytes: &[u8],
    export_name: &str,
    expected: DiffExpectation,
    cfg: VerifyConfig,
) -> VerificationReport {
    let b_pred = match decode_wasm_predicate(before_bytes, export_name) {
        Ok(p) => p,
        Err(e) => {
            let mut partial = Vec::new();
            if let Some(a) = ArtifactSummary::from_raw_bytes("before", before_bytes) {
                partial.push(a);
            }
            if let Some(a) = ArtifactSummary::from_raw_bytes("after", after_bytes) {
                partial.push(a);
            }
            return map_ingest_err("diff", cfg, "before", e, partial);
        }
    };
    let mut artifacts = vec![ArtifactSummary::from_pred("before", &b_pred)];
    let p_pred = match decode_wasm_predicate(after_bytes, export_name) {
        Ok(p) => p,
        Err(e) => {
            if let Some(a) = ArtifactSummary::from_raw_bytes("after", after_bytes) {
                artifacts.push(a);
            }
            return map_ingest_err("diff", cfg, "after", e, artifacts);
        }
    };
    artifacts.push(ArtifactSummary::from_pred("after", &p_pred));

    if b_pred.arity != p_pred.arity {
        return make_failure_report(
            "diff",
            cfg,
            artifacts,
            empty_resources(cfg),
            FailureSpec {
                verdict: Verdict::Invalid,
                offending_role: Some("after".to_string()),
                summary: format!(
                    "Incompatible predicate arity: before has {} args, after has {} args",
                    b_pred.arity, p_pred.arity
                ),
                failure_reason: "export arity mismatch".to_string(),
            },
        );
    }

    let arity = b_pred.arity;
    let domain_bits = (arity * 32) as u32;
    let domain = U256::pow2(domain_bits).expect("arity <= 4 fits in U256");
    let mut bdd = BddManager::new(domain_bits as u16, cfg.bdd_limits);
    let mut telemetry = SymExecTelemetry::default();

    let b_an = match analyze_one(&mut bdd, "before", &b_pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "diff",
                cfg,
                "before",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let b_totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };
    if let Some(wf_fail) =
        check_well_formedness("diff", cfg, &bdd, arity, &artifacts, &[b_an], b_totals)
    {
        return wf_fail;
    }

    let p_an = match analyze_one(&mut bdd, "after", &p_pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "diff",
                cfg,
                "after",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };

    if let Some(wf_fail) =
        check_well_formedness("diff", cfg, &bdd, arity, &artifacts, &[p_an], totals)
    {
        return wf_fail;
    }

    let b_acc = b_an.accept;
    let p_acc = p_an.accept;
    let not_b = b_acc.negate();
    let not_p = p_acc.negate();

    let cells_res: Result<(Edge, Edge, Edge, Edge), BddError> = (|| {
        let b0_p0 = bdd.and(not_b, not_p)?;
        let b0_p1 = bdd.and(not_b, p_acc)?;
        let b1_p0 = bdd.and(b_acc, not_p)?;
        let b1_p1 = bdd.and(b_acc, p_acc)?;
        Ok((b0_p0, b0_p1, b1_p0, b1_p1))
    })();
    let (e_b0_p0, e_b0_p1, e_b1_p0, e_b1_p1) = match cells_res {
        Ok(t) => t,
        Err(e) => {
            let sym_err = SymExecError::from(e);
            return map_sym_err("diff", cfg, "diff", &sym_err, artifacts, &bdd, totals);
        }
    };

    let counts_res: Result<(U256, U256, U256, U256), BddError> = (|| {
        Ok((
            bdd.sat_count(e_b0_p0)?,
            bdd.sat_count(e_b0_p1)?,
            bdd.sat_count(e_b1_p0)?,
            bdd.sat_count(e_b1_p1)?,
        ))
    })();
    let (c_b0_p0, c_b0_p1, c_b1_p0, c_b1_p1) = match counts_res {
        Ok(t) => t,
        Err(e) => {
            let sym_err = SymExecError::from(e);
            return map_sym_err("diff", cfg, "diff", &sym_err, artifacts, &bdd, totals);
        }
    };

    let resources = snapshot_resources(cfg, &bdd, totals.merges, totals.peak_slots);
    let sum = c_b0_p0
        .checked_add(c_b0_p1)
        .and_then(|s| s.checked_add(c_b1_p0))
        .and_then(|s| s.checked_add(c_b1_p1));
    if sum != Some(domain) {
        return make_failure_report(
            "diff",
            cfg,
            artifacts,
            resources,
            FailureSpec {
                verdict: Verdict::Error,
                offending_role: None,
                summary: "Partition conservation invariant failed".to_string(),
                failure_reason: format!("4-cell sum {sum:?} != domain {domain}"),
            },
        );
    }

    let observed_relation = classify_relation(c_b1_p0, c_b0_p1);
    let satisfied = match expected {
        DiffExpectation::Tighten => c_b0_p1.is_zero(),
        DiffExpectation::Relax => c_b1_p0.is_zero(),
        DiffExpectation::Equivalent => c_b0_p1.is_zero() && c_b1_p0.is_zero(),
    };

    // Only emit witnesses when the expected relation is disproved (so `proved` always has 0 witnesses).
    let mut witnesses = Vec::new();
    if !satisfied {
        let targets = [("before", &b_pred, &b_an), ("after", &p_pred, &p_an)];
        let needed: &[(&str, Edge)] = match expected {
            DiffExpectation::Tighten => &[("only_after_accepts", e_b0_p1)],
            DiffExpectation::Relax => &[("only_before_accepts", e_b1_p0)],
            DiffExpectation::Equivalent => &[
                ("only_after_accepts", e_b0_p1),
                ("only_before_accepts", e_b1_p0),
            ],
        };
        for &(name, edge) in needed {
            if !edge.is_false() {
                match extract_and_replay_witness(&bdd, name, edge, arity, cfg.return_mode, &targets)
                {
                    Ok(w) => witnesses.push(w),
                    Err(msg) => {
                        return make_failure_report(
                            "diff",
                            cfg,
                            artifacts,
                            resources,
                            FailureSpec {
                                verdict: Verdict::Error,
                                offending_role: None,
                                summary: "Internal witness replay failure".to_string(),
                                failure_reason: msg,
                            },
                        );
                    }
                }
            }
        }
    }

    let verdict = if satisfied {
        Verdict::Proved
    } else {
        Verdict::Disproved
    };

    VerificationReport {
        schema_version: SCHEMA_VERSION,
        tool: TOOL_NAME.to_string(),
        tool_version: TOOL_VERSION.to_string(),
        mode: "diff".to_string(),
        semantic_profile: SEMANTIC_PROFILE.to_string(),
        return_mode: cfg.return_mode,
        variable_order: VARIABLE_ORDER.to_string(),
        domain_bits: Some(domain_bits),
        domain_size: Some(domain.to_decimal_string()),
        verdict,
        exit_code: verdict.exit_code(),
        evidence_complete: true,
        summary: if satisfied {
            format!(
                "Proved expected relation ({}; observed: {}) across 2^{domain_bits} inputs",
                expected.as_str(),
                observed_relation.as_str()
            )
        } else {
            format!(
                "Disproved expected relation ({}; observed: {}): only_before={}, only_after={}",
                expected.as_str(),
                observed_relation.as_str(),
                c_b1_p0.to_decimal_string(),
                c_b0_p1.to_decimal_string()
            )
        },
        artifacts,
        offending_role: if satisfied {
            None
        } else {
            Some("after".to_string())
        },
        failure_reason: if satisfied {
            None
        } else {
            Some(format!(
                "observed relation {} violates expected {}",
                observed_relation.as_str(),
                expected.as_str()
            ))
        },
        inspect: None,
        diff: Some(DiffBody {
            expected,
            observed_relation,
            partition: DiffPartition {
                both_reject: c_b0_p0.to_decimal_string(),
                only_after_accepts: c_b0_p1.to_decimal_string(),
                only_before_accepts: c_b1_p0.to_decimal_string(),
                both_accept: c_b1_p1.to_decimal_string(),
            },
        }),
        compare: None,
        witnesses,
        resources,
    }
}

/// Performs 3-artifact policy verification (`guard-refine compare --before B --after P --spec S`).
/// Evaluates and checks `spec` well-formedness BEFORE analyzing `before` or `after`, so a malformed
/// reference specification is never obscured by candidate errors or misreported as a regression.
pub fn compare_wasm(
    before_bytes: &[u8],
    after_bytes: &[u8],
    spec_bytes: &[u8],
    export_name: &str,
    cfg: VerifyConfig,
) -> VerificationReport {
    let raw_all = |b: Option<&DecodedPredicate>,
                   p: Option<&DecodedPredicate>,
                   s: Option<&DecodedPredicate>| {
        let mut out = Vec::new();
        if let Some(d) = b {
            out.push(ArtifactSummary::from_pred("before", d));
        } else if let Some(a) = ArtifactSummary::from_raw_bytes("before", before_bytes) {
            out.push(a);
        }
        if let Some(d) = p {
            out.push(ArtifactSummary::from_pred("after", d));
        } else if let Some(a) = ArtifactSummary::from_raw_bytes("after", after_bytes) {
            out.push(a);
        }
        if let Some(d) = s {
            out.push(ArtifactSummary::from_pred("spec", d));
        } else if let Some(a) = ArtifactSummary::from_raw_bytes("spec", spec_bytes) {
            out.push(a);
        }
        out
    };

    // Decode spec FIRST so spec decode errors take precedence.
    let s_pred = match decode_wasm_predicate(spec_bytes, export_name) {
        Ok(p) => p,
        Err(e) => return map_ingest_err("compare", cfg, "spec", e, raw_all(None, None, None)),
    };
    let b_pred = match decode_wasm_predicate(before_bytes, export_name) {
        Ok(p) => p,
        Err(e) => {
            return map_ingest_err(
                "compare",
                cfg,
                "before",
                e,
                raw_all(None, None, Some(&s_pred)),
            );
        }
    };
    let p_pred = match decode_wasm_predicate(after_bytes, export_name) {
        Ok(p) => p,
        Err(e) => {
            return map_ingest_err(
                "compare",
                cfg,
                "after",
                e,
                raw_all(Some(&b_pred), None, Some(&s_pred)),
            );
        }
    };
    let artifacts = raw_all(Some(&b_pred), Some(&p_pred), Some(&s_pred));

    if b_pred.arity != p_pred.arity || b_pred.arity != s_pred.arity {
        return make_failure_report(
            "compare",
            cfg,
            artifacts,
            empty_resources(cfg),
            FailureSpec {
                verdict: Verdict::Invalid,
                offending_role: None,
                summary: format!(
                    "Incompatible predicate arities: before={}, after={}, spec={}",
                    b_pred.arity, p_pred.arity, s_pred.arity
                ),
                failure_reason: "export arity mismatch across artifacts".to_string(),
            },
        );
    }

    let arity = s_pred.arity;
    let domain_bits = (arity * 32) as u32;
    let domain = U256::pow2(domain_bits).expect("arity <= 4 fits in U256");
    let mut bdd = BddManager::new(domain_bits as u16, cfg.bdd_limits);
    let mut telemetry = SymExecTelemetry::default();

    // 1. Analyze & verify `spec` FIRST before lowering `before` or `after`!
    let s_an = match analyze_one(&mut bdd, "spec", &s_pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "compare",
                cfg,
                "spec",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let spec_totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };
    if let Some(wf_fail) = check_well_formedness(
        "compare",
        cfg,
        &bdd,
        arity,
        &artifacts,
        &[s_an],
        spec_totals,
    ) {
        return wf_fail;
    }

    // 2. Analyze & verify `before`.
    let b_an = match analyze_one(&mut bdd, "before", &b_pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "compare",
                cfg,
                "before",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let spec_before_totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };
    if let Some(wf_fail) = check_well_formedness(
        "compare",
        cfg,
        &bdd,
        arity,
        &artifacts,
        &[b_an],
        spec_before_totals,
    ) {
        return wf_fail;
    }

    // 3. Analyze & verify `after`.
    let p_an = match analyze_one(&mut bdd, "after", &p_pred, cfg, &mut telemetry) {
        Ok(a) => a,
        Err(e) => {
            return map_sym_err(
                "compare",
                cfg,
                "after",
                &e,
                artifacts,
                &bdd,
                SymTotals {
                    merges: telemetry.merges_performed,
                    peak_slots: telemetry.peak_live_slots,
                },
            );
        }
    };
    let totals = SymTotals {
        merges: telemetry.merges_performed,
        peak_slots: telemetry.peak_live_slots,
    };
    if let Some(wf_fail) =
        check_well_formedness("compare", cfg, &bdd, arity, &artifacts, &[p_an], totals)
    {
        return wf_fail;
    }

    let b = b_an.accept;
    let p = p_an.accept;
    let s = s_an.accept;
    let nb = b.negate();
    let np = p.negate();
    let ns = s.negate();

    // Compute all 8 exact cells of (B, P, S) and key obligation edges.
    let edges_res: Result<([Edge; 8], Edge, Edge, Edge), BddError> = (|| {
        let b0_p0 = bdd.and(nb, np)?;
        let b0_p1 = bdd.and(nb, p)?;
        let b1_p0 = bdd.and(b, np)?;
        let b1_p1 = bdd.and(b, p)?;

        let c000 = bdd.and(b0_p0, ns)?;
        let c001 = bdd.and(b0_p0, s)?;
        let c010 = bdd.and(b0_p1, ns)?;
        let c011 = bdd.and(b0_p1, s)?;
        let c100 = bdd.and(b1_p0, ns)?;
        let c101 = bdd.and(b1_p0, s)?;
        let c110 = bdd.and(b1_p1, ns)?;
        let c111 = bdd.and(b1_p1, s)?;

        let cand_inc_acc = bdd.and(p, ns)?;
        let cand_inc_rej = bdd.and(np, s)?;
        let lost_valid = c101;
        Ok((
            [c000, c001, c010, c011, c100, c101, c110, c111],
            cand_inc_acc,
            cand_inc_rej,
            lost_valid,
        ))
    })();

    let (cells, e_cand_inc_acc, e_cand_inc_rej, e_lost_valid) = match edges_res {
        Ok(v) => v,
        Err(e) => {
            let sym_err = SymExecError::from(e);
            return map_sym_err("compare", cfg, "compare", &sym_err, artifacts, &bdd, totals);
        }
    };

    let mut counts = [U256::ZERO; 8];
    for (idx, &edge) in cells.iter().enumerate() {
        match bdd.sat_count(edge) {
            Ok(c) => counts[idx] = c,
            Err(e) => {
                let sym_err = SymExecError::from(e);
                return map_sym_err("compare", cfg, "compare", &sym_err, artifacts, &bdd, totals);
            }
        }
    }

    let resources = snapshot_resources(cfg, &bdd, totals.merges, totals.peak_slots);
    let mut sum = U256::ZERO;
    for &c in &counts {
        match sum.checked_add(c) {
            Some(next) => sum = next,
            None => {
                return make_failure_report(
                    "compare",
                    cfg,
                    artifacts,
                    resources,
                    FailureSpec {
                        verdict: Verdict::Error,
                        offending_role: None,
                        summary: "Partition sum overflow".to_string(),
                        failure_reason: "U256 overflow summing 8 cells".to_string(),
                    },
                );
            }
        }
    }

    if sum != domain {
        return make_failure_report(
            "compare",
            cfg,
            artifacts,
            resources,
            FailureSpec {
                verdict: Verdict::Error,
                offending_role: None,
                summary: "8-cell partition conservation invariant failed".to_string(),
                failure_reason: format!("sum {sum} != domain {domain}"),
            },
        );
    }

    // index = (b << 2) | (p << 1) | s
    let base_inc_acc = counts[4].checked_add(counts[6]).unwrap(); // b1_p0_s0 + b1_p1_s0
    let base_inc_rej = counts[1].checked_add(counts[3]).unwrap(); // b0_p0_s1 + b0_p1_s1
    let cand_inc_acc = counts[2].checked_add(counts[6]).unwrap(); // b0_p1_s0 + b1_p1_s0
    let cand_inc_rej = counts[1].checked_add(counts[5]).unwrap(); // b0_p0_s1 + b1_p0_s1
    let lost_valid = counts[5]; // b1_p0_s1
    let corrected_rej = counts[4]; // b1_p0_s0
    let only_before = counts[4].checked_add(counts[5]).unwrap();
    let only_after = counts[2].checked_add(counts[3]).unwrap();
    let observed_patch_relation = classify_relation(only_before, only_after);

    let baseline_already_matched_spec = base_inc_acc.is_zero() && base_inc_rej.is_zero();
    let complete_agreement = cand_inc_acc.is_zero() && cand_inc_rej.is_zero();

    let targets = [
        ("before", &b_pred, &b_an),
        ("after", &p_pred, &p_an),
        ("spec", &s_pred, &s_an),
    ];
    let mut witnesses = Vec::new();
    for (name, edge) in [
        ("candidate_incorrect_acceptance", e_cand_inc_acc),
        ("candidate_incorrect_rejection", e_cand_inc_rej),
        ("lost_valid_acceptance", e_lost_valid),
    ] {
        if !edge.is_false() {
            match extract_and_replay_witness(&bdd, name, edge, arity, cfg.return_mode, &targets) {
                Ok(w) => witnesses.push(w),
                Err(msg) => {
                    return make_failure_report(
                        "compare",
                        cfg,
                        artifacts,
                        resources,
                        FailureSpec {
                            verdict: Verdict::Error,
                            offending_role: None,
                            summary: "Internal witness replay failure".to_string(),
                            failure_reason: msg,
                        },
                    );
                }
            }
        }
    }

    let verdict = if complete_agreement {
        Verdict::Proved
    } else {
        Verdict::Disproved
    };

    VerificationReport {
        schema_version: SCHEMA_VERSION,
        tool: TOOL_NAME.to_string(),
        tool_version: TOOL_VERSION.to_string(),
        mode: "compare".to_string(),
        semantic_profile: SEMANTIC_PROFILE.to_string(),
        return_mode: cfg.return_mode,
        variable_order: VARIABLE_ORDER.to_string(),
        domain_bits: Some(domain_bits),
        domain_size: Some(domain.to_decimal_string()),
        verdict,
        exit_code: verdict.exit_code(),
        evidence_complete: true,
        summary: if complete_agreement {
            format!(
                "Proved candidate '{}' agrees with reference spec across all 2^{domain_bits} inputs (corrected_rejections={})",
                p_pred.export_name,
                corrected_rej.to_decimal_string()
            )
        } else {
            format!(
                "Disproved candidate '{}': incorrect_acceptances={}, incorrect_rejections={}, lost_valid_acceptances={}",
                p_pred.export_name,
                cand_inc_acc.to_decimal_string(),
                cand_inc_rej.to_decimal_string(),
                lost_valid.to_decimal_string()
            )
        },
        artifacts,
        offending_role: if complete_agreement {
            None
        } else {
            Some("after".to_string())
        },
        failure_reason: if complete_agreement {
            None
        } else {
            Some(format!(
                "candidate disagrees with reference spec on {} incorrect acceptance(s) and {} incorrect rejection(s)",
                cand_inc_acc.to_decimal_string(),
                cand_inc_rej.to_decimal_string()
            ))
        },
        inspect: None,
        diff: None,
        compare: Some(CompareBody {
            observed_patch_relation,
            obligations: CompareObligations {
                baseline_incorrect_acceptances: base_inc_acc.to_decimal_string(),
                baseline_incorrect_rejections: base_inc_rej.to_decimal_string(),
                candidate_incorrect_acceptances: cand_inc_acc.to_decimal_string(),
                candidate_incorrect_rejections: cand_inc_rej.to_decimal_string(),
                lost_valid_acceptances: lost_valid.to_decimal_string(),
                corrected_rejections: corrected_rej.to_decimal_string(),
                baseline_already_matched_spec,
            },
            partition: ComparePartition {
                b0_p0_s0: counts[0].to_decimal_string(),
                b0_p0_s1: counts[1].to_decimal_string(),
                b0_p1_s0: counts[2].to_decimal_string(),
                b0_p1_s1: counts[3].to_decimal_string(),
                b1_p0_s0: counts[4].to_decimal_string(),
                b1_p0_s1: counts[5].to_decimal_string(),
                b1_p1_s0: counts[6].to_decimal_string(),
                b1_p1_s1: counts[7].to_decimal_string(),
            },
        }),
        witnesses,
        resources,
    }
}

/// Renders a crisp human-readable report for terminal output.
pub fn render_text_report(r: &VerificationReport) -> String {
    let mut out = String::new();
    let _ = writeln!(&mut out, "{} {}", r.tool, r.tool_version);
    let _ = writeln!(&mut out);
    let _ = writeln!(&mut out, "Mode           {}", r.mode);
    let _ = writeln!(
        &mut out,
        "Profile        {} ({})",
        r.semantic_profile,
        r.return_mode.as_str()
    );
    let _ = writeln!(&mut out, "Variable order {}", r.variable_order);
    if let (Some(bits), Some(sz)) = (r.domain_bits, &r.domain_size) {
        let _ = writeln!(&mut out, "Domain         2^{bits} ({sz} states)");
    } else {
        let _ = writeln!(&mut out, "Domain         unknown");
    }
    for a in &r.artifacts {
        if let (Some(exp), Some(arity), Some(ops)) = (&a.export_name, a.arity, a.instruction_count)
        {
            let _ = writeln!(
                &mut out,
                "Artifact {:<6} {} ({} bytes, export '{}', arity {}, {} ops)",
                a.role,
                &a.sha256[..16],
                a.byte_len,
                exp,
                arity,
                ops
            );
        } else {
            let _ = writeln!(
                &mut out,
                "Artifact {:<6} {} ({} bytes, undecoded)",
                a.role,
                &a.sha256[..16],
                a.byte_len
            );
        }
    }

    if let Some(ins) = &r.inspect {
        let _ = writeln!(&mut out);
        let _ = writeln!(&mut out, "Accepts        {}", ins.accept_count);
        let _ = writeln!(&mut out, "Rejects        {}", ins.reject_count);
        let _ = writeln!(&mut out, "Traps          {}", ins.trap_count);
        let _ = writeln!(&mut out, "Non-boolean    {}", ins.non_boolean_count);
    }
    if let Some(d) = &r.diff {
        let _ = writeln!(&mut out);
        let _ = writeln!(&mut out, "Expected       {}", d.expected.as_str());
        let _ = writeln!(&mut out, "Observed       {}", d.observed_relation.as_str());
        let _ = writeln!(&mut out, "Both accept    {}", d.partition.both_accept);
        let _ = writeln!(&mut out, "Both reject    {}", d.partition.both_reject);
        let _ = writeln!(
            &mut out,
            "Only before    {}",
            d.partition.only_before_accepts
        );
        let _ = writeln!(
            &mut out,
            "Only after     {}",
            d.partition.only_after_accepts
        );
    }
    if let Some(c) = &r.compare {
        let _ = writeln!(&mut out);
        let _ = writeln!(
            &mut out,
            "Patch relation                 {}",
            c.observed_patch_relation.as_str()
        );
        let _ = writeln!(
            &mut out,
            "Baseline incorrect accepts     {}",
            c.obligations.baseline_incorrect_acceptances
        );
        let _ = writeln!(
            &mut out,
            "Baseline incorrect rejects     {}",
            c.obligations.baseline_incorrect_rejections
        );
        let _ = writeln!(
            &mut out,
            "Candidate incorrect accepts    {}",
            c.obligations.candidate_incorrect_acceptances
        );
        let _ = writeln!(
            &mut out,
            "Candidate incorrect rejects    {}",
            c.obligations.candidate_incorrect_rejections
        );
        let _ = writeln!(
            &mut out,
            "Lost valid acceptances         {}",
            c.obligations.lost_valid_acceptances
        );
        let _ = writeln!(
            &mut out,
            "Corrected rejections           {}",
            c.obligations.corrected_rejections
        );
    }

    if !r.witnesses.is_empty() {
        let _ = writeln!(&mut out);
        let _ = writeln!(&mut out, "Replayed witnesses ({}):", r.witnesses.len());
        for w in &r.witnesses {
            let _ = write!(&mut out, "  - {}: args={:?}", w.obligation, w.args_u32);
            for o in &w.outcomes {
                if o.status == "trapped" {
                    let _ = write!(
                        &mut out,
                        " | {}=TRAP@{}",
                        o.role,
                        o.trap_offset.unwrap_or(0)
                    );
                } else {
                    let _ = write!(&mut out, " | {}={}", o.role, o.raw_return_u32.unwrap_or(0));
                }
            }
            let _ = writeln!(&mut out);
        }
    }

    let _ = writeln!(&mut out);
    let _ = writeln!(
        &mut out,
        "Resources      nodes={} ops={} cache_hits={} evictions={} merges={} peak_slots={}",
        r.resources.nodes_allocated,
        r.resources.operations,
        r.resources.ite_cache_hits,
        r.resources.cache_evictions,
        r.resources.state_merges,
        r.resources.peak_live_slots
    );
    let _ = writeln!(
        &mut out,
        "Verdict        {} (exit {})",
        r.verdict.as_str(),
        r.exit_code
    );
    let _ = writeln!(&mut out, "Summary        {}", r.summary);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concrete_obligation_verifier_rejects_mismatched_outcomes() {
        let good_lost = vec![
            ArtifactReplayOutcome {
                role: "before".to_string(),
                status: "returned".to_string(),
                raw_return_u32: Some(1),
                accepted: Some(true),
                trap_offset: None,
            },
            ArtifactReplayOutcome {
                role: "after".to_string(),
                status: "returned".to_string(),
                raw_return_u32: Some(0),
                accepted: Some(false),
                trap_offset: None,
            },
            ArtifactReplayOutcome {
                role: "spec".to_string(),
                status: "returned".to_string(),
                raw_return_u32: Some(1),
                accepted: Some(true),
                trap_offset: None,
            },
        ];
        assert!(
            verify_concrete_obligation("lost_valid_acceptance", ReturnMode::StrictBool, &good_lost)
                .is_ok()
        );

        // Flip `after` to accepted=true -> must fail independent concrete verification!
        let mut bad_lost = good_lost;
        bad_lost[1].raw_return_u32 = Some(1);
        bad_lost[1].accepted = Some(true);
        assert!(
            verify_concrete_obligation("lost_valid_acceptance", ReturnMode::StrictBool, &bad_lost)
                .is_err()
        );

        // Non-boolean witness with raw=1 must fail concrete obligation check!
        let bad_nb = vec![ArtifactReplayOutcome {
            role: "spec".to_string(),
            status: "returned".to_string(),
            raw_return_u32: Some(1),
            accepted: Some(true),
            trap_offset: None,
        }];
        assert!(
            verify_concrete_obligation("spec_non_boolean_return", ReturnMode::StrictBool, &bad_nb)
                .is_err()
        );
    }
}
