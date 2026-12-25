//! WebAssembly module validation, supported-subset screening, and typed instruction decoding.
//!
//! Performs full spec-compliant module validation via `wasmparser::Validator` before
//! extracting the requested exported predicate `(i32 x 1..=4) -> i32`.
//! Unsupported instructions (memory access, calls, loops, floats, SIMD, `br_table`,
//! multi-value/parameterized blocks) fail explicitly with opcode name and byte offset,
//! including instructions inside syntactically dead code after `br`/`return`/`unreachable`.

use std::fmt;

use sha2::{Digest, Sha256};
use wasmparser::{
    BlockType as WpBlockType, CompositeInnerType, DataKind, ElementKind, ExternalKind, Operator,
    Parser, Payload, ValType as WpValType, Validator, WasmFeatures,
};

/// Maximum Wasm binary size accepted from disk or memory (4 MiB).
pub const MAX_WASM_BYTES: usize = 4 * 1024 * 1024;
/// Maximum decoded instructions allowed in a single predicate function.
pub const MAX_INSTRUCTIONS: usize = 16_384;
/// Maximum declared locals (parameters + extra locals) allowed in a single predicate function.
pub const MAX_LOCALS: usize = 256;

/// Supported integer value types inside a predicate body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntType {
    I32,
    I64,
}

impl IntType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::I64 => "i64",
        }
    }
}

/// Supported structured block result signature (zero params, zero or one integer result).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimpleBlockType {
    Empty,
    Result(IntType),
}

/// Decoded WebAssembly instruction in the supported `wasm-i32-pure-v1` subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Unreachable,
    Nop,
    Block(SimpleBlockType),
    If(SimpleBlockType),
    Else,
    End,
    Br(u32),
    BrIf(u32),
    Return,
    Drop,
    Select,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),

    I32Const(i32),
    I64Const(i64),

    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtS,
    I32LtU,
    I32GtS,
    I32GtU,
    I32LeS,
    I32LeU,
    I32GeS,
    I32GeU,

    I64Eqz,
    I64Eq,
    I64Ne,
    I64LtS,
    I64LtU,
    I64GtS,
    I64GtU,
    I64LeS,
    I64LeU,
    I64GeS,
    I64GeU,

    I32Add,
    I32Sub,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrS,
    I32ShrU,
    I32Rotl,
    I32Rotr,

    I64Add,
    I64Sub,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrS,
    I64ShrU,
    I64Rotl,
    I64Rotr,

    I32WrapI64,
    I64ExtendI32S,
    I64ExtendI32U,
}

/// Decoded instruction paired with its exact byte offset inside the `.wasm` artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedOp {
    pub offset: usize,
    pub op: Op,
}

/// Validated, decoded WebAssembly predicate ready for both symbolic execution and scalar replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPredicate {
    pub sha256: String,
    pub byte_len: usize,
    pub export_name: String,
    pub arity: usize,
    pub locals: Vec<IntType>, // parameters [0..arity] followed by zero-initialized locals
    pub ops: Vec<DecodedOp>,
}

/// Classification of ingestion failures into `invalid` (exit 3) vs `unknown` (exit 2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IngestError {
    /// Malformed Wasm binary, validation failure, missing export, incompatible signature, or disallowed module feature.
    Invalid { message: String },
    /// Valid Wasm module whose predicate uses semantics outside the supported v0.1.0 subset (returns `unknown`, exit 2).
    Unsupported {
        opcode: String,
        offset: usize,
        detail: String,
    },
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { message } => write!(f, "invalid artifact: {message}"),
            Self::Unsupported {
                opcode,
                offset,
                detail,
            } => write!(
                f,
                "unsupported Wasm semantics ({opcode} at byte offset {offset}): {detail}"
            ),
        }
    }
}

impl std::error::Error for IngestError {}

/// Computes lowercase hexadecimal SHA-256 over arbitrary artifact bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Validates `bytes` as a core WebAssembly module and decodes the exported predicate `export_name`.
pub fn decode_wasm_predicate(
    bytes: &[u8],
    export_name: &str,
) -> Result<DecodedPredicate, IngestError> {
    if bytes.is_empty() {
        return Err(IngestError::Invalid {
            message: "WebAssembly artifact is empty".to_string(),
        });
    }
    if bytes.len() > MAX_WASM_BYTES {
        return Err(IngestError::Invalid {
            message: format!(
                "WebAssembly artifact exceeds maximum allowed size ({MAX_WASM_BYTES} bytes)"
            ),
        });
    }
    if export_name.is_empty() {
        return Err(IngestError::Invalid {
            message: "export name must not be empty".to_string(),
        });
    }

    // Validate all standard Core WebAssembly features (including floats, SIMD, tail calls,
    // extended-const, multi-memory, bulk memory, reference types, multi-value) so valid modules
    // using instructions outside `wasm-i32-pure-v1` fail closed as `unknown` (exit 2) rather than
    // being misclassified as malformed (`invalid`, exit 3).
    let mut validator = Validator::new_with_features(WasmFeatures::default());
    validator
        .validate_all(bytes)
        .map_err(|e| IngestError::Invalid {
            message: format!("Wasm validation failed: {e}"),
        })?;

    let mut types: Vec<(Vec<WpValType>, Vec<WpValType>)> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut target_func_index: Option<u32> = None;
    let mut code_body_index: u32 = 0;
    let mut decoded_locals: Option<Vec<IntType>> = None;
    let mut decoded_ops: Option<Vec<DecodedOp>> = None;

    for payload_res in Parser::new(0).parse_all(bytes) {
        let payload = payload_res.map_err(|e| IngestError::Invalid {
            message: format!("Wasm parse error: {e}"),
        })?;
        match payload {
            Payload::Version { encoding, .. } => {
                if encoding != wasmparser::Encoding::Module {
                    return Err(IngestError::Invalid {
                        message: "WebAssembly components are not supported; expected a core module"
                            .to_string(),
                    });
                }
            }
            Payload::ImportSection(reader) => {
                if reader.count() > 0 {
                    return Err(IngestError::Invalid {
                        message: "module declares imports, which are prohibited for pure offline predicates"
                            .to_string(),
                    });
                }
            }
            Payload::StartSection { .. } => {
                return Err(IngestError::Invalid {
                    message: "module declares a start function, which is prohibited".to_string(),
                });
            }
            Payload::ElementSection(reader) => {
                for elem_res in reader {
                    let elem = elem_res.map_err(|e| IngestError::Invalid {
                        message: format!("element section error: {e}"),
                    })?;
                    if matches!(elem.kind, ElementKind::Active { .. }) {
                        return Err(IngestError::Unsupported {
                            opcode: "elem.active".to_string(),
                            offset: elem.range.start,
                            detail: "active element segments may trap during module instantiation; only modules without active initializers are supported".to_string(),
                        });
                    }
                }
            }
            Payload::DataSection(reader) => {
                for data_res in reader {
                    let data = data_res.map_err(|e| IngestError::Invalid {
                        message: format!("data section error: {e}"),
                    })?;
                    if matches!(data.kind, DataKind::Active { .. }) {
                        return Err(IngestError::Unsupported {
                            opcode: "data.active".to_string(),
                            offset: data.range.start,
                            detail: "active data segments may trap during module instantiation; only modules without active initializers are supported".to_string(),
                        });
                    }
                }
            }
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    let rec_group = rec_group.map_err(|e| IngestError::Invalid {
                        message: format!("type section error: {e}"),
                    })?;
                    for sub in rec_group.into_types() {
                        match sub.composite_type.inner {
                            CompositeInnerType::Func(ft) => {
                                types.push((ft.params().to_vec(), ft.results().to_vec()));
                            }
                            _ => {
                                return Err(IngestError::Invalid {
                                    message: "non-function GC composite types are not supported"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for f_res in reader {
                    let tidx = f_res.map_err(|e| IngestError::Invalid {
                        message: format!("function section error: {e}"),
                    })?;
                    func_type_indices.push(tidx);
                }
            }
            Payload::ExportSection(reader) => {
                for exp_res in reader {
                    let exp = exp_res.map_err(|e| IngestError::Invalid {
                        message: format!("export section error: {e}"),
                    })?;
                    if exp.name == export_name {
                        if exp.kind != ExternalKind::Func {
                            return Err(IngestError::Invalid {
                                message: format!(
                                    "export '{export_name}' is not a function (kind: {:?})",
                                    exp.kind
                                ),
                            });
                        }
                        target_func_index = Some(exp.index);
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let this_idx = code_body_index;
                code_body_index += 1;
                if target_func_index != Some(this_idx) {
                    continue;
                }

                let type_idx = *func_type_indices.get(this_idx as usize).ok_or_else(|| {
                    IngestError::Invalid {
                        message: "exported function index out of bounds".to_string(),
                    }
                })? as usize;
                let (params, results) =
                    types.get(type_idx).ok_or_else(|| IngestError::Invalid {
                        message: "function type index out of bounds".to_string(),
                    })?;

                // Validate exact signature: (i32 x 1..=4) -> i32.
                if params.is_empty() || params.len() > 4 {
                    return Err(IngestError::Invalid {
                        message: format!(
                            "export '{export_name}' has {} parameters; supported arity is 1..=4 i32 arguments",
                            params.len()
                        ),
                    });
                }
                if !params.iter().all(|t| *t == WpValType::I32) {
                    return Err(IngestError::Invalid {
                        message: format!(
                            "export '{export_name}' must take only i32 parameters (got {params:?})"
                        ),
                    });
                }
                if results.as_slice() != [WpValType::I32] {
                    return Err(IngestError::Invalid {
                        message: format!(
                            "export '{export_name}' must return exactly one i32 result (got {results:?})"
                        ),
                    });
                }

                // Collect locals (params first, then declared locals).
                let mut locals: Vec<IntType> = vec![IntType::I32; params.len()];
                let locals_reader = body.get_locals_reader().map_err(|e| IngestError::Invalid {
                    message: format!("failed to read function locals: {e}"),
                })?;
                for loc_res in locals_reader {
                    let (count, vtype) = loc_res.map_err(|e| IngestError::Invalid {
                        message: format!("invalid local entry: {e}"),
                    })?;
                    let itype = match vtype {
                        WpValType::I32 => IntType::I32,
                        WpValType::I64 => IntType::I64,
                        other => {
                            return Err(IngestError::Unsupported {
                                opcode: "local.decl".to_string(),
                                offset: body.range().start,
                                detail: format!(
                                    "local of unsupported type {other:?}; only i32 and i64 locals are supported"
                                ),
                            });
                        }
                    };
                    let new_len = locals.len().saturating_add(count as usize);
                    if new_len > MAX_LOCALS {
                        return Err(IngestError::Unsupported {
                            opcode: "local.decl".to_string(),
                            offset: body.range().start,
                            detail: format!("local count exceeds maximum budget ({MAX_LOCALS})"),
                        });
                    }
                    locals.resize(new_len, itype);
                }

                // Screen & decode EVERY instruction in the function body (including dead code).
                let mut ops = Vec::new();
                let mut op_reader =
                    body.get_operators_reader()
                        .map_err(|e| IngestError::Invalid {
                            message: format!("failed to read function body: {e}"),
                        })?;
                while !op_reader.eof() {
                    let (operator, offset) =
                        op_reader
                            .read_with_offset()
                            .map_err(|e| IngestError::Invalid {
                                message: format!("instruction decode error at offset: {e}"),
                            })?;
                    if ops.len() >= MAX_INSTRUCTIONS {
                        return Err(IngestError::Unsupported {
                            opcode: "instruction_budget".to_string(),
                            offset,
                            detail: format!(
                                "function exceeds maximum instruction budget ({MAX_INSTRUCTIONS})"
                            ),
                        });
                    }
                    let op = translate_operator(&operator, &types, offset)?;
                    ops.push(DecodedOp { offset, op });
                }

                decoded_locals = Some(locals);
                decoded_ops = Some(ops);
            }
            _ => {}
        }
    }

    let func_idx = target_func_index.ok_or_else(|| IngestError::Invalid {
        message: format!("export '{export_name}' not found in WebAssembly module"),
    })?;
    let type_idx =
        *func_type_indices
            .get(func_idx as usize)
            .ok_or_else(|| IngestError::Invalid {
                message: "exported function index out of bounds".to_string(),
            })? as usize;
    let arity = types[type_idx].0.len();

    let locals = decoded_locals.ok_or_else(|| IngestError::Invalid {
        message: format!("code body missing for export '{export_name}'"),
    })?;
    let ops = decoded_ops.ok_or_else(|| IngestError::Invalid {
        message: format!("code body missing for export '{export_name}'"),
    })?;

    Ok(DecodedPredicate {
        sha256: sha256_hex(bytes),
        byte_len: bytes.len(),
        export_name: export_name.to_string(),
        arity,
        locals,
        ops,
    })
}

fn translate_block_type(
    bt: WpBlockType,
    types: &[(Vec<WpValType>, Vec<WpValType>)],
    offset: usize,
) -> Result<SimpleBlockType, IngestError> {
    match bt {
        WpBlockType::Empty => Ok(SimpleBlockType::Empty),
        WpBlockType::Type(WpValType::I32) => Ok(SimpleBlockType::Result(IntType::I32)),
        WpBlockType::Type(WpValType::I64) => Ok(SimpleBlockType::Result(IntType::I64)),
        WpBlockType::Type(other) => Err(IngestError::Unsupported {
            opcode: "block_type".to_string(),
            offset,
            detail: format!("block result type {other:?} is unsupported (only i32/i64 supported)"),
        }),
        WpBlockType::FuncType(idx) => {
            let Some((params, results)) = types.get(idx as usize) else {
                return Err(IngestError::Invalid {
                    message: format!("block type index {idx} out of bounds at offset {offset}"),
                });
            };
            if params.is_empty() {
                match results.as_slice() {
                    [] => return Ok(SimpleBlockType::Empty),
                    [WpValType::I32] => return Ok(SimpleBlockType::Result(IntType::I32)),
                    [WpValType::I64] => return Ok(SimpleBlockType::Result(IntType::I64)),
                    _ => {}
                }
            }
            Err(IngestError::Unsupported {
                opcode: "block_type".to_string(),
                offset,
                detail: format!(
                    "parameterized or multi-value block signature (type index {idx}: {params:?} -> {results:?}) is unsupported in v0.1.0"
                ),
            })
        }
    }
}

fn translate_operator(
    op: &Operator<'_>,
    types: &[(Vec<WpValType>, Vec<WpValType>)],
    offset: usize,
) -> Result<Op, IngestError> {
    let translated = match *op {
        Operator::Unreachable => Op::Unreachable,
        Operator::Nop => Op::Nop,
        Operator::Block { blockty } => Op::Block(translate_block_type(blockty, types, offset)?),
        Operator::If { blockty } => Op::If(translate_block_type(blockty, types, offset)?),
        Operator::Else => Op::Else,
        Operator::End => Op::End,
        Operator::Br { relative_depth } => Op::Br(relative_depth),
        Operator::BrIf { relative_depth } => Op::BrIf(relative_depth),
        Operator::Return => Op::Return,
        Operator::Drop => Op::Drop,
        Operator::Select => Op::Select,
        Operator::TypedSelect { ty } => match ty {
            WpValType::I32 | WpValType::I64 => Op::Select,
            other => {
                return Err(IngestError::Unsupported {
                    opcode: "select".to_string(),
                    offset,
                    detail: format!("typed select for {other:?} is unsupported"),
                });
            }
        },
        Operator::LocalGet { local_index } => Op::LocalGet(local_index),
        Operator::LocalSet { local_index } => Op::LocalSet(local_index),
        Operator::LocalTee { local_index } => Op::LocalTee(local_index),

        Operator::I32Const { value } => Op::I32Const(value),
        Operator::I64Const { value } => Op::I64Const(value),

        Operator::I32Eqz => Op::I32Eqz,
        Operator::I32Eq => Op::I32Eq,
        Operator::I32Ne => Op::I32Ne,
        Operator::I32LtS => Op::I32LtS,
        Operator::I32LtU => Op::I32LtU,
        Operator::I32GtS => Op::I32GtS,
        Operator::I32GtU => Op::I32GtU,
        Operator::I32LeS => Op::I32LeS,
        Operator::I32LeU => Op::I32LeU,
        Operator::I32GeS => Op::I32GeS,
        Operator::I32GeU => Op::I32GeU,

        Operator::I64Eqz => Op::I64Eqz,
        Operator::I64Eq => Op::I64Eq,
        Operator::I64Ne => Op::I64Ne,
        Operator::I64LtS => Op::I64LtS,
        Operator::I64LtU => Op::I64LtU,
        Operator::I64GtS => Op::I64GtS,
        Operator::I64GtU => Op::I64GtU,
        Operator::I64LeS => Op::I64LeS,
        Operator::I64LeU => Op::I64LeU,
        Operator::I64GeS => Op::I64GeS,
        Operator::I64GeU => Op::I64GeU,

        Operator::I32Add => Op::I32Add,
        Operator::I32Sub => Op::I32Sub,
        Operator::I32And => Op::I32And,
        Operator::I32Or => Op::I32Or,
        Operator::I32Xor => Op::I32Xor,
        Operator::I32Shl => Op::I32Shl,
        Operator::I32ShrS => Op::I32ShrS,
        Operator::I32ShrU => Op::I32ShrU,
        Operator::I32Rotl => Op::I32Rotl,
        Operator::I32Rotr => Op::I32Rotr,

        Operator::I64Add => Op::I64Add,
        Operator::I64Sub => Op::I64Sub,
        Operator::I64And => Op::I64And,
        Operator::I64Or => Op::I64Or,
        Operator::I64Xor => Op::I64Xor,
        Operator::I64Shl => Op::I64Shl,
        Operator::I64ShrS => Op::I64ShrS,
        Operator::I64ShrU => Op::I64ShrU,
        Operator::I64Rotl => Op::I64Rotl,
        Operator::I64Rotr => Op::I64Rotr,

        Operator::I32WrapI64 => Op::I32WrapI64,
        Operator::I64ExtendI32S => Op::I64ExtendI32S,
        Operator::I64ExtendI32U => Op::I64ExtendI32U,

        ref other => {
            let name = format!("{other:?}");
            let opcode = name
                .split([' ', '{', '('])
                .next()
                .unwrap_or("unknown_op")
                .to_string();
            return Err(IngestError::Unsupported {
                opcode,
                offset,
                detail: format!(
                    "instruction `{name}` is outside the supported wasm-i32-pure-v1 subset"
                ),
            });
        }
    };
    Ok(translated)
}
