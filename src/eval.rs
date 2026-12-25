//! Concrete scalar WebAssembly evaluator independent of the ROBDD / bit-vector engine.
//!
//! Used to replay every emitted counterexample witness directly against the original
//! decoded WebAssembly instruction stream before any `disproved` report can be published.
//! Any discrepancy between symbolic ROBDD execution and concrete scalar evaluation returns
//! an internal invariant error (`exit 4`) rather than emitting an unconfirmed witness.

use std::fmt;

use crate::ingest::{DecodedPredicate, IntType, Op, SimpleBlockType};

/// Concrete scalar outcome of evaluating a decoded predicate on explicit `u32` inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalOutcome {
    /// Function returned normally with raw 32-bit unsigned bit pattern.
    Returned(u32),
    /// Function executed `unreachable` at the given byte offset.
    Trapped { offset: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalError {
    pub message: String,
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scalar replay error: {}", self.message)
    }
}

impl std::error::Error for EvalError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    I32(u32),
    I64(u64),
}

impl Val {
    fn as_i32(self) -> Result<u32, EvalError> {
        match self {
            Self::I32(v) => Ok(v),
            Self::I64(_) => Err(EvalError {
                message: "expected i32 operand".to_string(),
            }),
        }
    }

    fn as_i64(self) -> Result<u64, EvalError> {
        match self {
            Self::I64(v) => Ok(v),
            Self::I32(_) => Err(EvalError {
                message: "expected i64 operand".to_string(),
            }),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct JumpTargets {
    /// Matching `End` instruction index for a `Block` or `If`, or `Else`.
    end_idx: usize,
    /// Matching `Else` instruction index for an `If`, if present.
    else_idx: Option<usize>,
}

/// Precomputes matching `Else` and `End` indices for structured forward control flow.
fn build_jump_table(pred: &DecodedPredicate) -> Result<Vec<JumpTargets>, EvalError> {
    let n = pred.ops.len();
    let mut table = vec![
        JumpTargets {
            end_idx: n.saturating_sub(1),
            else_idx: None,
        };
        n
    ];
    // Stack entries: (start_op_idx, optional_else_idx)
    let mut stack: Vec<(usize, Option<usize>)> = Vec::new();

    for (idx, dop) in pred.ops.iter().enumerate() {
        match dop.op {
            Op::Block(_) | Op::If(_) => stack.push((idx, None)),
            Op::Else => {
                let top = stack.last_mut().ok_or_else(|| EvalError {
                    message: format!("unmatched `else` at op {idx}"),
                })?;
                top.1 = Some(idx);
            }
            Op::End => {
                if let Some((start_idx, else_opt)) = stack.pop() {
                    table[start_idx] = JumpTargets {
                        end_idx: idx,
                        else_idx: else_opt,
                    };
                    if let Some(ei) = else_opt {
                        table[ei] = JumpTargets {
                            end_idx: idx,
                            else_idx: None,
                        };
                    }
                }
            }
            _ => {}
        }
    }
    Ok(table)
}

#[derive(Clone, Copy, Debug)]
struct EvalFrame {
    is_function: bool,
    result_type: SimpleBlockType,
    entry_stack_height: usize,
    end_idx: usize,
}

/// Evaluates `pred` directly on concrete unsigned 32-bit arguments `args`.
pub fn eval_scalar(pred: &DecodedPredicate, args: &[u32]) -> Result<EvalOutcome, EvalError> {
    if args.len() != pred.arity {
        return Err(EvalError {
            message: format!("expected {} arguments, got {}", pred.arity, args.len()),
        });
    }
    if pred.ops.is_empty() {
        return Err(EvalError {
            message: "empty instruction stream".to_string(),
        });
    }

    let jumps = build_jump_table(pred)?;
    let mut locals: Vec<Val> = pred
        .locals
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            if i < args.len() {
                Val::I32(args[i])
            } else {
                match ty {
                    IntType::I32 => Val::I32(0),
                    IntType::I64 => Val::I64(0),
                }
            }
        })
        .collect();

    let mut stack: Vec<Val> = Vec::new();
    let mut frames: Vec<EvalFrame> = vec![EvalFrame {
        is_function: true,
        result_type: SimpleBlockType::Result(IntType::I32),
        entry_stack_height: 0,
        end_idx: pred.ops.len() - 1,
    }];

    let mut pc: usize = 0;
    let mut steps: usize = 0;
    let max_steps = pred.ops.len().saturating_mul(2).saturating_add(16);

    while pc < pred.ops.len() {
        steps += 1;
        if steps > max_steps {
            return Err(EvalError {
                message: "scalar evaluator exceeded loop-free step bound".to_string(),
            });
        }

        let dop = pred.ops[pc];
        match dop.op {
            Op::Nop => pc += 1,
            Op::Unreachable => return Ok(EvalOutcome::Trapped { offset: dop.offset }),

            Op::Block(bt) => {
                frames.push(EvalFrame {
                    is_function: false,
                    result_type: bt,
                    entry_stack_height: stack.len(),
                    end_idx: jumps[pc].end_idx,
                });
                pc += 1;
            }

            Op::If(bt) => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| EvalError {
                        message: "stack underflow on if".to_string(),
                    })?
                    .as_i32()?;
                let jt = jumps[pc];
                if cond != 0 {
                    frames.push(EvalFrame {
                        is_function: false,
                        result_type: bt,
                        entry_stack_height: stack.len(),
                        end_idx: jt.end_idx,
                    });
                    pc += 1;
                } else if let Some(else_idx) = jt.else_idx {
                    frames.push(EvalFrame {
                        is_function: false,
                        result_type: bt,
                        entry_stack_height: stack.len(),
                        end_idx: jt.end_idx,
                    });
                    pc = else_idx + 1;
                } else {
                    pc = jt.end_idx + 1;
                }
            }

            Op::Else => {
                // Reached end of the `then` arm; pop frame and jump past matching `End`.
                let _frame = frames.pop().ok_or_else(|| EvalError {
                    message: "frame underflow on else".to_string(),
                })?;
                pc = jumps[pc].end_idx + 1;
            }

            Op::End => {
                let frame = frames.pop().ok_or_else(|| EvalError {
                    message: "frame underflow on end".to_string(),
                })?;
                if frame.is_function {
                    let ret = stack
                        .pop()
                        .ok_or_else(|| EvalError {
                            message: "missing return value at function end".to_string(),
                        })?
                        .as_i32()?;
                    return Ok(EvalOutcome::Returned(ret));
                }
                pc += 1;
            }

            Op::Br(depth) => {
                if let Some(ret) = execute_branch(&mut frames, &mut stack, depth, &mut pc)? {
                    return Ok(EvalOutcome::Returned(ret));
                }
            }

            Op::BrIf(depth) => {
                let cond = stack
                    .pop()
                    .ok_or_else(|| EvalError {
                        message: "stack underflow on br_if".to_string(),
                    })?
                    .as_i32()?;
                if cond != 0 {
                    if let Some(ret) = execute_branch(&mut frames, &mut stack, depth, &mut pc)? {
                        return Ok(EvalOutcome::Returned(ret));
                    }
                } else {
                    pc += 1;
                }
            }

            Op::Return => {
                let ret = stack
                    .pop()
                    .ok_or_else(|| EvalError {
                        message: "stack underflow on return".to_string(),
                    })?
                    .as_i32()?;
                return Ok(EvalOutcome::Returned(ret));
            }

            Op::Drop => {
                stack.pop().ok_or_else(|| EvalError {
                    message: "stack underflow on drop".to_string(),
                })?;
                pc += 1;
            }

            Op::Select => {
                let c = stack
                    .pop()
                    .ok_or_else(|| EvalError {
                        message: "stack underflow on select".to_string(),
                    })?
                    .as_i32()?;
                let v2 = stack.pop().ok_or_else(|| EvalError {
                    message: "stack underflow on select".to_string(),
                })?;
                let v1 = stack.pop().ok_or_else(|| EvalError {
                    message: "stack underflow on select".to_string(),
                })?;
                stack.push(if c != 0 { v1 } else { v2 });
                pc += 1;
            }

            Op::LocalGet(idx) => {
                let v = *locals.get(idx as usize).ok_or_else(|| EvalError {
                    message: "local.get out of bounds".to_string(),
                })?;
                stack.push(v);
                pc += 1;
            }
            Op::LocalSet(idx) => {
                let v = stack.pop().ok_or_else(|| EvalError {
                    message: "stack underflow on local.set".to_string(),
                })?;
                let slot = locals.get_mut(idx as usize).ok_or_else(|| EvalError {
                    message: "local.set out of bounds".to_string(),
                })?;
                *slot = v;
                pc += 1;
            }
            Op::LocalTee(idx) => {
                let v = *stack.last().ok_or_else(|| EvalError {
                    message: "stack underflow on local.tee".to_string(),
                })?;
                let slot = locals.get_mut(idx as usize).ok_or_else(|| EvalError {
                    message: "local.tee out of bounds".to_string(),
                })?;
                *slot = v;
                pc += 1;
            }

            Op::I32Const(v) => {
                stack.push(Val::I32(v as u32));
                pc += 1;
            }
            Op::I64Const(v) => {
                stack.push(Val::I64(v as u64));
                pc += 1;
            }

            Op::I32Eqz => {
                let a = pop_i32(&mut stack)?;
                stack.push(Val::I32(u32::from(a == 0)));
                pc += 1;
            }
            Op::I64Eqz => {
                let a = pop_i64(&mut stack)?;
                stack.push(Val::I32(u32::from(a == 0)));
                pc += 1;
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
                let b = pop_i32(&mut stack)?;
                let a = pop_i32(&mut stack)?;
                let bit = match dop.op {
                    Op::I32Eq => a == b,
                    Op::I32Ne => a != b,
                    Op::I32LtS => (a as i32) < (b as i32),
                    Op::I32LtU => a < b,
                    Op::I32GtS => (a as i32) > (b as i32),
                    Op::I32GtU => a > b,
                    Op::I32LeS => (a as i32) <= (b as i32),
                    Op::I32LeU => a <= b,
                    Op::I32GeS => (a as i32) >= (b as i32),
                    Op::I32GeU => a >= b,
                    _ => unreachable!(),
                };
                stack.push(Val::I32(u32::from(bit)));
                pc += 1;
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
                let b = pop_i64(&mut stack)?;
                let a = pop_i64(&mut stack)?;
                let bit = match dop.op {
                    Op::I64Eq => a == b,
                    Op::I64Ne => a != b,
                    Op::I64LtS => (a as i64) < (b as i64),
                    Op::I64LtU => a < b,
                    Op::I64GtS => (a as i64) > (b as i64),
                    Op::I64GtU => a > b,
                    Op::I64LeS => (a as i64) <= (b as i64),
                    Op::I64LeU => a <= b,
                    Op::I64GeS => (a as i64) >= (b as i64),
                    Op::I64GeU => a >= b,
                    _ => unreachable!(),
                };
                stack.push(Val::I32(u32::from(bit)));
                pc += 1;
            }

            Op::I32Add
            | Op::I32Sub
            | Op::I32And
            | Op::I32Or
            | Op::I32Xor
            | Op::I32Shl
            | Op::I32ShrS
            | Op::I32ShrU
            | Op::I32Rotl
            | Op::I32Rotr => {
                let b = pop_i32(&mut stack)?;
                let a = pop_i32(&mut stack)?;
                let res = match dop.op {
                    Op::I32Add => a.wrapping_add(b),
                    Op::I32Sub => a.wrapping_sub(b),
                    Op::I32And => a & b,
                    Op::I32Or => a | b,
                    Op::I32Xor => a ^ b,
                    Op::I32Shl => a.wrapping_shl(b),
                    Op::I32ShrS => ((a as i32).wrapping_shr(b)) as u32,
                    Op::I32ShrU => a.wrapping_shr(b),
                    Op::I32Rotl => a.rotate_left(b & 31),
                    Op::I32Rotr => a.rotate_right(b & 31),
                    _ => unreachable!(),
                };
                stack.push(Val::I32(res));
                pc += 1;
            }

            Op::I64Add
            | Op::I64Sub
            | Op::I64And
            | Op::I64Or
            | Op::I64Xor
            | Op::I64Shl
            | Op::I64ShrS
            | Op::I64ShrU
            | Op::I64Rotl
            | Op::I64Rotr => {
                let b = pop_i64(&mut stack)?;
                let a = pop_i64(&mut stack)?;
                let res = match dop.op {
                    Op::I64Add => a.wrapping_add(b),
                    Op::I64Sub => a.wrapping_sub(b),
                    Op::I64And => a & b,
                    Op::I64Or => a | b,
                    Op::I64Xor => a ^ b,
                    Op::I64Shl => a.wrapping_shl(b as u32),
                    Op::I64ShrS => ((a as i64).wrapping_shr(b as u32)) as u64,
                    Op::I64ShrU => a.wrapping_shr(b as u32),
                    Op::I64Rotl => a.rotate_left((b as u32) & 63),
                    Op::I64Rotr => a.rotate_right((b as u32) & 63),
                    _ => unreachable!(),
                };
                stack.push(Val::I64(res));
                pc += 1;
            }

            Op::I32WrapI64 => {
                let a = pop_i64(&mut stack)?;
                stack.push(Val::I32(a as u32));
                pc += 1;
            }
            Op::I64ExtendI32S => {
                let a = pop_i32(&mut stack)?;
                stack.push(Val::I64(i64::from(a as i32) as u64));
                pc += 1;
            }
            Op::I64ExtendI32U => {
                let a = pop_i32(&mut stack)?;
                stack.push(Val::I64(u64::from(a)));
                pc += 1;
            }
        }
    }

    Err(EvalError {
        message: "scalar evaluator fell off end of instruction stream".to_string(),
    })
}

fn execute_branch(
    frames: &mut Vec<EvalFrame>,
    stack: &mut Vec<Val>,
    depth: u32,
    pc: &mut usize,
) -> Result<Option<u32>, EvalError> {
    let d = depth as usize;
    if d >= frames.len() {
        return Err(EvalError {
            message: format!("branch depth {d} out of range"),
        });
    }
    let target_idx = frames.len() - 1 - d;
    let target = frames[target_idx];
    let payload = match target.result_type {
        SimpleBlockType::Empty => None,
        SimpleBlockType::Result(_) => Some(stack.pop().ok_or_else(|| EvalError {
            message: "stack underflow on branch payload".to_string(),
        })?),
    };

    frames.truncate(target_idx);
    stack.truncate(target.entry_stack_height);

    if target.is_function {
        let ret = payload
            .ok_or_else(|| EvalError {
                message: "missing function return payload on branch".to_string(),
            })?
            .as_i32()?;
        return Ok(Some(ret));
    }

    if let Some(v) = payload {
        stack.push(v);
    }
    *pc = target.end_idx + 1;
    Ok(None)
}

fn pop_i32(stack: &mut Vec<Val>) -> Result<u32, EvalError> {
    stack
        .pop()
        .ok_or_else(|| EvalError {
            message: "stack underflow".to_string(),
        })?
        .as_i32()
}

fn pop_i64(stack: &mut Vec<Val>) -> Result<u64, EvalError> {
    stack
        .pop()
        .ok_or_else(|| EvalError {
            message: "stack underflow".to_string(),
        })?
        .as_i64()
}
