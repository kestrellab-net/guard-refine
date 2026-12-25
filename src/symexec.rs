//! Symbolic WebAssembly interpreter over loop-free structured forward control flow.
//!
//! Lowers a validated [`DecodedPredicate`] into an exact ROBDD summary:
//! - `return_cond`: path condition under which execution returns normally.
//! - `return_word`: symbolic 32-bit return value valid on `return_cond`.
//! - `trap_cond`: path condition under which execution reaches `unreachable`.
//! - Coverage invariant enforced before returning: `return_cond ∧ trap_cond == FALSE`
//!   and `return_cond ∨ trap_cond == TRUE` across the complete `2^(32 * arity)` domain.
//!
//! Handles Wasm stack polymorphism after unconditional `br`/`return`/`unreachable` without
//! fabricating symbolic values on dead paths, and enforces constant shift/rotate amounts.

use std::fmt;

use crate::bdd::{BddError, BddManager, Edge};
use crate::ingest::{DecodedPredicate, IntType, Op, SimpleBlockType};
use crate::word::{SymValue, SymWord};

/// Limits enforced during symbolic control-flow lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymExecLimits {
    pub max_control_depth: usize,
    pub max_state_merges: u64,
    /// Maximum aggregate live symbolic value slots retained across active state, saved
    /// `else` branches, frame stack prefixes, and exit accumulators.
    pub max_live_slots: usize,
}

impl Default for SymExecLimits {
    fn default() -> Self {
        Self {
            max_control_depth: 128,
            max_state_merges: 100_000,
            max_live_slots: 65_536,
        }
    }
}

/// Live telemetry accumulated during symbolic execution, preserved even when a budget fails closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SymExecTelemetry {
    pub merges_performed: u64,
    pub peak_live_slots: usize,
}

/// Exact symbolic semantics extracted from one compiled Wasm predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymbolicSemantics {
    pub return_cond: Edge,
    pub return_word: SymWord<32>,
    pub trap_cond: Edge,
    pub merges_performed: u64,
    pub peak_live_slots: usize,
}

/// Reason symbolic lowering could not complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymExecError {
    Bdd(BddError),
    ControlDepthExceeded {
        limit: usize,
        offset: usize,
    },
    StateMergeBudgetExceeded {
        limit: u64,
        offset: usize,
    },
    LiveSlotBudgetExceeded {
        limit: usize,
        live_slots: usize,
        offset: usize,
    },
    InternalInvariant {
        message: String,
    },
}

impl From<BddError> for SymExecError {
    fn from(e: BddError) -> Self {
        Self::Bdd(e)
    }
}

impl fmt::Display for SymExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bdd(e) => write!(f, "{e}"),
            Self::ControlDepthExceeded { limit, offset } => write!(
                f,
                "structured control nesting exceeded limit ({limit}) at byte offset {offset}"
            ),
            Self::StateMergeBudgetExceeded { limit, offset } => write!(
                f,
                "symbolic state-merge budget exceeded ({limit}) at byte offset {offset}"
            ),
            Self::LiveSlotBudgetExceeded {
                limit,
                live_slots,
                offset,
            } => write!(
                f,
                "symbolic live-slot memory budget exceeded ({live_slots} > {limit}) at byte offset {offset}"
            ),
            Self::InternalInvariant { message } => {
                write!(
                    f,
                    "internal symbolic execution invariant failure: {message}"
                )
            }
        }
    }
}

impl std::error::Error for SymExecError {}

#[derive(Clone, Debug)]
struct LiveState {
    path_cond: Edge,
    locals: Vec<SymValue>,
    stack: Vec<SymValue>,
}

/// Accumulated symbolic state along incoming edges to a block/function exit label.
#[derive(Clone, Debug)]
struct ExitAccumulator {
    path_cond: Edge,
    locals: Option<Vec<SymValue>>,
    result: Option<SymValue>,
}

struct MergeBudget<'a> {
    merges: &'a mut u64,
    limit: u64,
    offset: usize,
}

impl ExitAccumulator {
    fn empty() -> Self {
        Self {
            path_cond: Edge::FALSE,
            locals: None,
            result: None,
        }
    }

    fn merge_edge(
        &mut self,
        bdd: &mut BddManager,
        edge_cond: Edge,
        incoming_locals: &[SymValue],
        incoming_result: Option<&SymValue>,
        budget: &mut MergeBudget<'_>,
    ) -> Result<(), SymExecError> {
        if edge_cond.is_false() {
            return Ok(());
        }
        if self.path_cond.is_false() {
            self.path_cond = edge_cond;
            self.locals = Some(incoming_locals.to_vec());
            self.result = incoming_result.copied();
            return Ok(());
        }

        if *budget.merges >= budget.limit {
            return Err(SymExecError::StateMergeBudgetExceeded {
                limit: budget.limit,
                offset: budget.offset,
            });
        }
        *budget.merges += 1;

        // Disjointness check: two live paths into the same merge point must never overlap.
        let overlap = bdd.and(self.path_cond, edge_cond)?;
        if !overlap.is_false() {
            return Err(SymExecError::InternalInvariant {
                message: format!(
                    "overlapping path conditions merged at offset {}",
                    budget.offset
                ),
            });
        }

        let new_cond = bdd.or(self.path_cond, edge_cond)?;
        let prev_locals = self
            .locals
            .as_mut()
            .ok_or_else(|| SymExecError::InternalInvariant {
                message: "missing accumulated locals during merge".to_string(),
            })?;
        if prev_locals.len() != incoming_locals.len() {
            return Err(SymExecError::InternalInvariant {
                message: "local vector length mismatch during merge".to_string(),
            });
        }
        for (dst, src) in prev_locals.iter_mut().zip(incoming_locals.iter()) {
            *dst = SymValue::select(bdd, edge_cond, src, dst)?;
        }

        match (&mut self.result, incoming_result) {
            (Some(dst), Some(src)) => {
                *dst = SymValue::select(bdd, edge_cond, src, dst)?;
            }
            (None, None) => {}
            _ => {
                return Err(SymExecError::InternalInvariant {
                    message: "block result arity mismatch during merge".to_string(),
                });
            }
        }
        self.path_cond = new_cond;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameKind {
    Function,
    Block,
    If,
}

#[derive(Clone, Debug)]
struct ControlFrame {
    kind: FrameKind,
    result_type: SimpleBlockType,
    /// Snapshot of operand stack values strictly below the block's entry height.
    /// Validated Wasm blocks cannot read or modify values below their entry height, so
    /// restoring `entry_stack_prefix` plus the merged label result is exact on `End`.
    entry_stack_prefix: Vec<SymValue>,
    /// Saved entry state for the `else` branch of an `If` frame (None if not an `If` or `else` unreachable).
    else_entry: Option<LiveState>,
    /// True once `Else` has been seen inside an `If` frame.
    saw_else: bool,
    /// Incoming branches (`br` / `br_if` / `return`) targeting this frame's exit label.
    exit_acc: ExitAccumulator,
}

/// Symbolically executes a validated [`DecodedPredicate`] using `bdd`.
pub fn execute_symbolic(
    bdd: &mut BddManager,
    pred: &DecodedPredicate,
    limits: SymExecLimits,
) -> Result<SymbolicSemantics, SymExecError> {
    let mut telemetry = SymExecTelemetry::default();
    execute_symbolic_with_telemetry(bdd, pred, limits, &mut telemetry)
}

/// Symbolically executes a validated [`DecodedPredicate`] while recording partial merge and
/// peak live-slot telemetry into `telemetry` even if execution aborts on a resource budget.
pub fn execute_symbolic_with_telemetry(
    bdd: &mut BddManager,
    pred: &DecodedPredicate,
    limits: SymExecLimits,
    telemetry: &mut SymExecTelemetry,
) -> Result<SymbolicSemantics, SymExecError> {
    if usize::from(bdd.num_vars()) != pred.arity * 32 {
        return Err(SymExecError::InternalInvariant {
            message: format!(
                "BDD variable count ({}) does not match predicate domain ({} bits)",
                bdd.num_vars(),
                pred.arity * 32
            ),
        });
    }

    // Initialize parameters with LSB-first interleaved BDD variables and extra locals to zero.
    let mut init_locals = Vec::with_capacity(pred.locals.len());
    for (idx, &ty) in pred.locals.iter().enumerate() {
        if idx < pred.arity {
            let word = SymWord::<32>::from_arg(bdd, pred.arity, idx)?;
            init_locals.push(SymValue::I32(word));
        } else {
            match ty {
                IntType::I32 => init_locals.push(SymValue::I32(SymWord::<32>::from_const(0))),
                IntType::I64 => init_locals.push(SymValue::I64(SymWord::<64>::from_const(0))),
            }
        }
    }

    let mut current: Option<LiveState> = Some(LiveState {
        path_cond: Edge::TRUE,
        locals: init_locals,
        stack: Vec::new(),
    });

    // Frame 0 is the implicit function frame (result i32).
    let mut frames: Vec<ControlFrame> = vec![ControlFrame {
        kind: FrameKind::Function,
        result_type: SimpleBlockType::Result(IntType::I32),
        entry_stack_prefix: Vec::new(),
        else_entry: None,
        saw_else: false,
        exit_acc: ExitAccumulator::empty(),
    }];

    let mut trap_cond = Edge::FALSE;
    let initial_slots = count_live_slots(current.as_ref(), &frames);
    telemetry.peak_live_slots = telemetry.peak_live_slots.max(initial_slots);
    if initial_slots > limits.max_live_slots {
        return Err(SymExecError::LiveSlotBudgetExceeded {
            limit: limits.max_live_slots,
            live_slots: initial_slots,
            offset: 0,
        });
    }

    for &decoded in &pred.ops {
        let offset = decoded.offset;
        match decoded.op {
            Op::Nop => {}

            Op::Unreachable => {
                if let Some(st) = current.take() {
                    if !st.path_cond.is_false() {
                        trap_cond = bdd.or(trap_cond, st.path_cond)?;
                    }
                }
            }

            Op::Block(bt) => {
                if frames.len() >= limits.max_control_depth {
                    return Err(SymExecError::ControlDepthExceeded {
                        limit: limits.max_control_depth,
                        offset,
                    });
                }
                let added = current.as_ref().map_or(0, |s| s.stack.len());
                let projected = count_live_slots(current.as_ref(), &frames).saturating_add(added);
                if projected > limits.max_live_slots {
                    telemetry.peak_live_slots = telemetry.peak_live_slots.max(projected);
                    return Err(SymExecError::LiveSlotBudgetExceeded {
                        limit: limits.max_live_slots,
                        live_slots: projected,
                        offset,
                    });
                }
                let entry_stack_prefix =
                    current.as_ref().map_or_else(Vec::new, |s| s.stack.clone());
                frames.push(ControlFrame {
                    kind: FrameKind::Block,
                    result_type: bt,
                    entry_stack_prefix,
                    else_entry: None,
                    saw_else: false,
                    exit_acc: ExitAccumulator::empty(),
                });
            }

            Op::If(bt) => {
                if frames.len() >= limits.max_control_depth {
                    return Err(SymExecError::ControlDepthExceeded {
                        limit: limits.max_control_depth,
                        offset,
                    });
                }
                if let Some(mut st) = current.take() {
                    let cond_val = pop_val(&mut st, offset)?.expect_i32();
                    let cond_edge = cond_val.is_nonzero(bdd)?;
                    let then_cond = bdd.and(st.path_cond, cond_edge)?;
                    let else_cond = bdd.and(st.path_cond, bdd.not(cond_edge))?;

                    let base_slots = count_live_slots(None, &frames);
                    let active_slots = if then_cond.is_false() {
                        0
                    } else {
                        st.locals.len() + st.stack.len()
                    };
                    let else_slots = if else_cond.is_false() {
                        0
                    } else {
                        st.locals.len() + st.stack.len()
                    };
                    let projected = base_slots
                        .saturating_add(st.stack.len())
                        .saturating_add(active_slots)
                        .saturating_add(else_slots);
                    if projected > limits.max_live_slots {
                        telemetry.peak_live_slots = telemetry.peak_live_slots.max(projected);
                        return Err(SymExecError::LiveSlotBudgetExceeded {
                            limit: limits.max_live_slots,
                            live_slots: projected,
                            offset,
                        });
                    }

                    let entry_stack_prefix = st.stack.clone();
                    let else_entry = if else_cond.is_false() {
                        None
                    } else {
                        Some(LiveState {
                            path_cond: else_cond,
                            locals: st.locals.clone(),
                            stack: st.stack.clone(),
                        })
                    };

                    if !then_cond.is_false() {
                        st.path_cond = then_cond;
                        current = Some(st);
                    }

                    frames.push(ControlFrame {
                        kind: FrameKind::If,
                        result_type: bt,
                        entry_stack_prefix,
                        else_entry,
                        saw_else: false,
                        exit_acc: ExitAccumulator::empty(),
                    });
                } else {
                    // Dead `if` inside polymorphic unreachable region: track frame nesting only.
                    frames.push(ControlFrame {
                        kind: FrameKind::If,
                        result_type: bt,
                        entry_stack_prefix: Vec::new(),
                        else_entry: None,
                        saw_else: false,
                        exit_acc: ExitAccumulator::empty(),
                    });
                }
            }

            Op::Else => {
                let frame = frames
                    .last_mut()
                    .ok_or_else(|| SymExecError::InternalInvariant {
                        message: format!("`else` without enclosing frame at offset {offset}"),
                    })?;
                if frame.kind != FrameKind::If || frame.saw_else {
                    return Err(SymExecError::InternalInvariant {
                        message: format!("malformed `else` at offset {offset}"),
                    });
                }
                frame.saw_else = true;

                // Merge live fallthrough of the `then` arm into the `If` frame's exit accumulator.
                if let Some(mut st) = current.take() {
                    let res = take_block_result(&mut st, frame.result_type, offset)?;
                    frame.exit_acc.merge_edge(
                        bdd,
                        st.path_cond,
                        &st.locals,
                        res.as_ref(),
                        &mut MergeBudget {
                            merges: &mut telemetry.merges_performed,
                            limit: limits.max_state_merges,
                            offset,
                        },
                    )?;
                }

                // Switch active state to the saved `else` arm entry state.
                current = frame.else_entry.take();
            }

            Op::End => {
                let mut frame = frames
                    .pop()
                    .ok_or_else(|| SymExecError::InternalInvariant {
                        message: format!("`end` without enclosing frame at offset {offset}"),
                    })?;

                // If an `If` frame had no `Else`, its `else_entry` bypasses the body directly to exit.
                if frame.kind == FrameKind::If && !frame.saw_else {
                    if let Some(else_st) = frame.else_entry.take() {
                        // Validated Wasm guarantees an `if` without `else` has Empty result type.
                        frame.exit_acc.merge_edge(
                            bdd,
                            else_st.path_cond,
                            &else_st.locals,
                            None,
                            &mut MergeBudget {
                                merges: &mut telemetry.merges_performed,
                                limit: limits.max_state_merges,
                                offset,
                            },
                        )?;
                    }
                }

                // Merge live fallthrough of this frame into its exit accumulator.
                if let Some(mut st) = current.take() {
                    let res = take_block_result(&mut st, frame.result_type, offset)?;
                    frame.exit_acc.merge_edge(
                        bdd,
                        st.path_cond,
                        &st.locals,
                        res.as_ref(),
                        &mut MergeBudget {
                            merges: &mut telemetry.merges_performed,
                            limit: limits.max_state_merges,
                            offset,
                        },
                    )?;
                }

                if frame.kind == FrameKind::Function {
                    // Function complete! Verify complete, disjoint domain coverage.
                    let return_cond = frame.exit_acc.path_cond;
                    let overlap = bdd.and(return_cond, trap_cond)?;
                    if !overlap.is_false() {
                        return Err(SymExecError::InternalInvariant {
                            message: "return_cond and trap_cond overlap".to_string(),
                        });
                    }
                    let union = bdd.or(return_cond, trap_cond)?;
                    if !union.is_true() {
                        return Err(SymExecError::InternalInvariant {
                            message: "return_cond ∨ trap_cond does not cover the full domain"
                                .to_string(),
                        });
                    }
                    let return_word = if return_cond.is_false() {
                        SymWord::<32>::from_const(0)
                    } else {
                        frame
                            .exit_acc
                            .result
                            .ok_or_else(|| SymExecError::InternalInvariant {
                                message: "missing function return value on reachable path"
                                    .to_string(),
                            })?
                            .expect_i32()
                    };
                    return Ok(SymbolicSemantics {
                        return_cond,
                        return_word,
                        trap_cond,
                        merges_performed: telemetry.merges_performed,
                        peak_live_slots: telemetry.peak_live_slots,
                    });
                }

                // Resume execution after the ended `Block` or `If` if any path exited it.
                if !frame.exit_acc.path_cond.is_false() {
                    let merged_locals =
                        frame
                            .exit_acc
                            .locals
                            .ok_or_else(|| SymExecError::InternalInvariant {
                                message: format!(
                                    "missing merged locals at block end offset {offset}"
                                ),
                            })?;
                    let mut restored_stack = frame.entry_stack_prefix;
                    if let Some(res_val) = frame.exit_acc.result {
                        restored_stack.push(res_val);
                    }
                    current = Some(LiveState {
                        path_cond: frame.exit_acc.path_cond,
                        locals: merged_locals,
                        stack: restored_stack,
                    });
                }
            }

            Op::Br(depth) => {
                if let Some(mut st) = current.take() {
                    let target_idx = resolve_label_index(frames.len(), depth, offset)?;
                    let target = &mut frames[target_idx];
                    let res = take_block_result(&mut st, target.result_type, offset)?;
                    target.exit_acc.merge_edge(
                        bdd,
                        st.path_cond,
                        &st.locals,
                        res.as_ref(),
                        &mut MergeBudget {
                            merges: &mut telemetry.merges_performed,
                            limit: limits.max_state_merges,
                            offset,
                        },
                    )?;
                }
            }

            Op::BrIf(depth) => {
                if let Some(mut st) = current.take() {
                    let cond_word = pop_val(&mut st, offset)?.expect_i32();
                    let cond_edge = cond_word.is_nonzero(bdd)?;
                    let taken_cond = bdd.and(st.path_cond, cond_edge)?;
                    let fall_cond = bdd.and(st.path_cond, bdd.not(cond_edge))?;

                    let target_idx = resolve_label_index(frames.len(), depth, offset)?;
                    let target_res_ty = frames[target_idx].result_type;

                    // Per Wasm spec: if target label has a result, it sits at top of stack BEFORE br_if
                    // and is preserved on the fallthrough stack when the branch is NOT taken.
                    let branch_payload = match target_res_ty {
                        SimpleBlockType::Empty => None,
                        SimpleBlockType::Result(_) => {
                            let top = *st.stack.last().ok_or_else(|| {
                                SymExecError::InternalInvariant {
                                    message: format!(
                                        "missing br_if payload on stack at offset {offset}"
                                    ),
                                }
                            })?;
                            Some(top)
                        }
                    };

                    if !taken_cond.is_false() {
                        frames[target_idx].exit_acc.merge_edge(
                            bdd,
                            taken_cond,
                            &st.locals,
                            branch_payload.as_ref(),
                            &mut MergeBudget {
                                merges: &mut telemetry.merges_performed,
                                limit: limits.max_state_merges,
                                offset,
                            },
                        )?;
                    }

                    if !fall_cond.is_false() {
                        st.path_cond = fall_cond;
                        current = Some(st);
                    }
                }
            }

            Op::Return => {
                if let Some(mut st) = current.take() {
                    let res =
                        take_block_result(&mut st, SimpleBlockType::Result(IntType::I32), offset)?;
                    frames[0].exit_acc.merge_edge(
                        bdd,
                        st.path_cond,
                        &st.locals,
                        res.as_ref(),
                        &mut MergeBudget {
                            merges: &mut telemetry.merges_performed,
                            limit: limits.max_state_merges,
                            offset,
                        },
                    )?;
                }
            }

            Op::Drop => {
                if let Some(st) = current.as_mut() {
                    let _ = pop_val(st, offset)?;
                }
            }

            Op::Select => {
                if let Some(st) = current.as_mut() {
                    let c = pop_val(st, offset)?.expect_i32();
                    let v2 = pop_val(st, offset)?;
                    let v1 = pop_val(st, offset)?;
                    let cond = c.is_nonzero(bdd)?;
                    let chosen = SymValue::select(bdd, cond, &v1, &v2)?;
                    st.stack.push(chosen);
                }
            }

            Op::LocalGet(idx) => {
                if let Some(st) = current.as_mut() {
                    let v = *st.locals.get(idx as usize).ok_or_else(|| {
                        SymExecError::InternalInvariant {
                            message: format!("local.get {idx} out of bounds at offset {offset}"),
                        }
                    })?;
                    st.stack.push(v);
                }
            }

            Op::LocalSet(idx) => {
                if let Some(st) = current.as_mut() {
                    let v = pop_val(st, offset)?;
                    let slot = st.locals.get_mut(idx as usize).ok_or_else(|| {
                        SymExecError::InternalInvariant {
                            message: format!("local.set {idx} out of bounds at offset {offset}"),
                        }
                    })?;
                    *slot = v;
                }
            }

            Op::LocalTee(idx) => {
                if let Some(st) = current.as_mut() {
                    let v = *st
                        .stack
                        .last()
                        .ok_or_else(|| SymExecError::InternalInvariant {
                            message: format!("local.tee on empty stack at offset {offset}"),
                        })?;
                    let slot = st.locals.get_mut(idx as usize).ok_or_else(|| {
                        SymExecError::InternalInvariant {
                            message: format!("local.tee {idx} out of bounds at offset {offset}"),
                        }
                    })?;
                    *slot = v;
                }
            }

            Op::I32Const(v) => {
                if let Some(st) = current.as_mut() {
                    st.stack
                        .push(SymValue::I32(SymWord::<32>::from_const(u64::from(
                            v as u32,
                        ))));
                }
            }
            Op::I64Const(v) => {
                if let Some(st) = current.as_mut() {
                    st.stack
                        .push(SymValue::I64(SymWord::<64>::from_const(v as u64)));
                }
            }

            Op::I32Eqz => {
                if let Some(st) = current.as_mut() {
                    let a = pop_val(st, offset)?.expect_i32();
                    let r = a.is_zero(bdd)?;
                    st.stack.push(SymValue::I32(SymWord::<32>::from_bool(r)));
                }
            }
            Op::I64Eqz => {
                if let Some(st) = current.as_mut() {
                    let a = pop_val(st, offset)?.expect_i64();
                    let r = a.is_zero(bdd)?;
                    st.stack.push(SymValue::I32(SymWord::<32>::from_bool(r)));
                }
            }

            Op::I32Eq
            | Op::I32Ne
            | Op::I32LtS
            | Op::I32LtU
            | Op::I32GtS
            | Op::I32GtU
            | Op::I32LeS
            | Op::I32LeU
            | Op::I32GeS
            | Op::I32GeU => {
                if let Some(st) = current.as_mut() {
                    let b = pop_val(st, offset)?.expect_i32();
                    let a = pop_val(st, offset)?.expect_i32();
                    let edge = match decoded.op {
                        Op::I32Eq => a.eq_edge(bdd, &b)?,
                        Op::I32Ne => a.ne_edge(bdd, &b)?,
                        Op::I32LtS => a.lt_s_edge(bdd, &b)?,
                        Op::I32LtU => a.lt_u_edge(bdd, &b)?,
                        Op::I32GtS => a.gt_s_edge(bdd, &b)?,
                        Op::I32GtU => a.gt_u_edge(bdd, &b)?,
                        Op::I32LeS => a.le_s_edge(bdd, &b)?,
                        Op::I32LeU => a.le_u_edge(bdd, &b)?,
                        Op::I32GeS => a.ge_s_edge(bdd, &b)?,
                        Op::I32GeU => a.ge_u_edge(bdd, &b)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I32(SymWord::<32>::from_bool(edge)));
                }
            }

            Op::I64Eq
            | Op::I64Ne
            | Op::I64LtS
            | Op::I64LtU
            | Op::I64GtS
            | Op::I64GtU
            | Op::I64LeS
            | Op::I64LeU
            | Op::I64GeS
            | Op::I64GeU => {
                if let Some(st) = current.as_mut() {
                    let b = pop_val(st, offset)?.expect_i64();
                    let a = pop_val(st, offset)?.expect_i64();
                    let edge = match decoded.op {
                        Op::I64Eq => a.eq_edge(bdd, &b)?,
                        Op::I64Ne => a.ne_edge(bdd, &b)?,
                        Op::I64LtS => a.lt_s_edge(bdd, &b)?,
                        Op::I64LtU => a.lt_u_edge(bdd, &b)?,
                        Op::I64GtS => a.gt_s_edge(bdd, &b)?,
                        Op::I64GtU => a.gt_u_edge(bdd, &b)?,
                        Op::I64LeS => a.le_s_edge(bdd, &b)?,
                        Op::I64LeU => a.le_u_edge(bdd, &b)?,
                        Op::I64GeS => a.ge_s_edge(bdd, &b)?,
                        Op::I64GeU => a.ge_u_edge(bdd, &b)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I32(SymWord::<32>::from_bool(edge)));
                }
            }

            Op::I32Add | Op::I32Sub | Op::I32And | Op::I32Or | Op::I32Xor => {
                if let Some(st) = current.as_mut() {
                    let b = pop_val(st, offset)?.expect_i32();
                    let a = pop_val(st, offset)?.expect_i32();
                    let res = match decoded.op {
                        Op::I32Add => a.add(bdd, &b)?,
                        Op::I32Sub => a.sub(bdd, &b)?,
                        Op::I32And => a.bitand(bdd, &b)?,
                        Op::I32Or => a.bitor(bdd, &b)?,
                        Op::I32Xor => a.bitxor(bdd, &b)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I32(res));
                }
            }

            Op::I32Shl | Op::I32ShrS | Op::I32ShrU | Op::I32Rotl | Op::I32Rotr => {
                if let Some(st) = current.as_mut() {
                    let count_word = pop_val(st, offset)?.expect_i32();
                    let a = pop_val(st, offset)?.expect_i32();
                    let shifted = match decoded.op {
                        Op::I32Shl => a.shl(bdd, &count_word)?,
                        Op::I32ShrS => a.shr_s(bdd, &count_word)?,
                        Op::I32ShrU => a.shr_u(bdd, &count_word)?,
                        Op::I32Rotl => a.rotl(bdd, &count_word)?,
                        Op::I32Rotr => a.rotr(bdd, &count_word)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I32(shifted));
                }
            }

            Op::I64Add | Op::I64Sub | Op::I64And | Op::I64Or | Op::I64Xor => {
                if let Some(st) = current.as_mut() {
                    let b = pop_val(st, offset)?.expect_i64();
                    let a = pop_val(st, offset)?.expect_i64();
                    let res = match decoded.op {
                        Op::I64Add => a.add(bdd, &b)?,
                        Op::I64Sub => a.sub(bdd, &b)?,
                        Op::I64And => a.bitand(bdd, &b)?,
                        Op::I64Or => a.bitor(bdd, &b)?,
                        Op::I64Xor => a.bitxor(bdd, &b)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I64(res));
                }
            }

            Op::I64Shl | Op::I64ShrS | Op::I64ShrU | Op::I64Rotl | Op::I64Rotr => {
                if let Some(st) = current.as_mut() {
                    let count_word = pop_val(st, offset)?.expect_i64();
                    let a = pop_val(st, offset)?.expect_i64();
                    let shifted = match decoded.op {
                        Op::I64Shl => a.shl(bdd, &count_word)?,
                        Op::I64ShrS => a.shr_s(bdd, &count_word)?,
                        Op::I64ShrU => a.shr_u(bdd, &count_word)?,
                        Op::I64Rotl => a.rotl(bdd, &count_word)?,
                        Op::I64Rotr => a.rotr(bdd, &count_word)?,
                        _ => unreachable!(),
                    };
                    st.stack.push(SymValue::I64(shifted));
                }
            }

            Op::I32WrapI64 => {
                if let Some(st) = current.as_mut() {
                    let a = pop_val(st, offset)?.expect_i64();
                    st.stack.push(SymValue::I32(a.wrap_i32()));
                }
            }
            Op::I64ExtendI32S => {
                if let Some(st) = current.as_mut() {
                    let a = pop_val(st, offset)?.expect_i32();
                    st.stack.push(SymValue::I64(a.extend_s64()));
                }
            }
            Op::I64ExtendI32U => {
                if let Some(st) = current.as_mut() {
                    let a = pop_val(st, offset)?.expect_i32();
                    st.stack.push(SymValue::I64(a.extend_u64()));
                }
            }
        }

        let live_now = count_live_slots(current.as_ref(), &frames);
        telemetry.peak_live_slots = telemetry.peak_live_slots.max(live_now);
        if live_now > limits.max_live_slots {
            return Err(SymExecError::LiveSlotBudgetExceeded {
                limit: limits.max_live_slots,
                live_slots: live_now,
                offset,
            });
        }
    }

    Err(SymExecError::InternalInvariant {
        message: "function ended without closing implicit function frame".to_string(),
    })
}

fn count_live_slots(current: Option<&LiveState>, frames: &[ControlFrame]) -> usize {
    let mut total = current.map_or(0, |s| s.locals.len() + s.stack.len());
    for frame in frames {
        total = total.saturating_add(frame.entry_stack_prefix.len());
        if let Some(else_st) = &frame.else_entry {
            total = total
                .saturating_add(else_st.locals.len())
                .saturating_add(else_st.stack.len());
        }
        if let Some(acc_locals) = &frame.exit_acc.locals {
            total = total.saturating_add(acc_locals.len());
        }
        if frame.exit_acc.result.is_some() {
            total = total.saturating_add(1);
        }
    }
    total
}

fn pop_val(st: &mut LiveState, offset: usize) -> Result<SymValue, SymExecError> {
    st.stack
        .pop()
        .ok_or_else(|| SymExecError::InternalInvariant {
            message: format!("operand stack underflow at offset {offset}"),
        })
}

fn take_block_result(
    st: &mut LiveState,
    bt: SimpleBlockType,
    offset: usize,
) -> Result<Option<SymValue>, SymExecError> {
    match bt {
        SimpleBlockType::Empty => Ok(None),
        SimpleBlockType::Result(_) => Ok(Some(pop_val(st, offset)?)),
    }
}

fn resolve_label_index(
    frame_count: usize,
    relative_depth: u32,
    offset: usize,
) -> Result<usize, SymExecError> {
    let depth = relative_depth as usize;
    if depth >= frame_count {
        return Err(SymExecError::InternalInvariant {
            message: format!(
                "branch depth {depth} exceeds frame stack ({frame_count}) at offset {offset}"
            ),
        });
    }
    Ok(frame_count - 1 - depth)
}
