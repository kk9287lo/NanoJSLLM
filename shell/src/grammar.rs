//! Zero-Crate Incremental JSON & JSON-Schema Grammar-Constrained Decoding Engine.
//!
//! Enforces RFC 8259 JSON syntax + OpenAI `response_format` (`json_object` and `json_schema`)
//! at every decoding step by masking invalid token logits to `-inf` prior to sampling.
//! Uses a byte-level Pushdown Automaton with:
//! - RFC 3629 strict UTF-8 continuation-range enforcement (`utf8_next`, zero deadlock)
//! - Canonical JSON-escaped interior matching for enum values & object keys
//! - Arbitrary `>64` property bitset (`KeyBits`, zero heap alloc for <=64 props)
//! - Model-level `OnceLock` flat vocab byte arena + reusable scratch `PdaState` + zero-clone
//!   scalar `InString` fast-path so 196K-vocab models mask in sub-millisecond time.

use crate::native_llm::{NativeModel, TokenConstraint};
use std::collections::HashSet;

/// Compact zero-allocation bitset for `<= 64` properties that seamlessly grows for `> 64` properties.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct KeyBits {
    lo: u64,
    hi: Vec<u64>,
}

impl KeyBits {
    #[inline]
    pub fn empty() -> Self {
        Self { lo: 0, hi: Vec::new() }
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < 64 {
            self.lo |= 1u64 << idx;
        } else {
            let w = (idx - 64) / 64;
            let b = (idx - 64) % 64;
            if self.hi.len() <= w {
                self.hi.resize(w + 1, 0);
            }
            self.hi[w] |= 1u64 << b;
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        if idx < 64 {
            (self.lo & (1u64 << idx)) != 0
        } else {
            let w = (idx - 64) / 64;
            let b = (idx - 64) % 64;
            self.hi.get(w).map_or(false, |&v| (v & (1u64 << b)) != 0)
        }
    }

    #[inline]
    pub fn contains_all(&self, req: &KeyBits) -> bool {
        if (self.lo & req.lo) != req.lo {
            return false;
        }
        for (w, &rword) in req.hi.iter().enumerate() {
            if rword == 0 {
                continue;
            }
            let sword = self.hi.get(w).copied().unwrap_or(0);
            if (sword & rword) != rword {
                return false;
            }
        }
        true
    }
}

/// Canonical RFC 8259 JSON-escaped string interior (without surrounding quotes).
fn json_escape_interior(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        /// Canonical JSON-escaped string interiors (without quotes)
        enum_values: Option<Vec<String>>,
    },
    Array {
        items: usize,
    },
    Object {
        /// Ordered `(canonical_escaped_key_interior, value_schema_id)` pairs
        props: Vec<(String, usize)>,
        /// Required property bitset (supports arbitrary >64 properties)
        required_bits: KeyBits,
        allow_extra: bool,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledSchema {
    pub nodes: Vec<SchemaNode>,
    pub root: usize,
}

impl CompiledSchema {
    /// Unconstrained RFC 8259 JSON object (`{"type":"json_object"}`).
    pub fn json_object() -> Self {
        Self {
            nodes: vec![
                SchemaNode::Any,
                SchemaNode::Object {
                    props: Vec::new(),
                    required_bits: KeyBits::empty(),
                    allow_extra: true,
                },
            ],
            root: 1,
        }
    }

    /// Parse a JSON Schema definition object (e.g. `{"type":"object","properties":{...},"required":[...]}`).
    pub fn from_json_schema_str(schema_json: &str) -> Result<Self, String> {
        let val = parse_json_value(schema_json.trim())
            .ok_or_else(|| "Invalid JSON in response_format schema".to_string())?;
        let mut nodes = vec![SchemaNode::Any];
        let root = compile_val(&val, &mut nodes)?;
        Ok(Self { nodes, root })
    }

    /// Parse an OpenAI `response_format` JSON object:
    /// - `{"type":"text"}` -> `Ok(None)`
    /// - `{"type":"json_object"}` -> `Ok(Some(json_object))`
    /// - `{"type":"json_schema","json_schema":{"name":"...","schema":{...}}}` -> `Ok(Some(schema))`
    pub fn from_openai_response_format(rf_json: &str) -> Result<Option<Self>, String> {
        let val = parse_json_value(rf_json.trim())
            .ok_or_else(|| "Invalid response_format JSON".to_string())?;
        let Some(obj) = val.as_obj() else {
            return Err("response_format must be a JSON object".to_string());
        };
        let ty = obj.get_str("type").unwrap_or("text");
        match ty {
            "text" => Ok(None),
            "json_object" => Ok(Some(Self::json_object())),
            "json_schema" => {
                let schema_v = obj
                    .get("json_schema")
                    .and_then(|v| v.as_obj())
                    .and_then(|o| o.get("schema"))
                    .or_else(|| obj.get("schema"));
                if let Some(sv) = schema_v {
                    let mut nodes = vec![SchemaNode::Any];
                    let root = compile_val(sv, &mut nodes)?;
                    Ok(Some(Self { nodes, root }))
                } else {
                    Ok(Some(Self::json_object()))
                }
            }
            other => Err(format!("Unsupported response_format.type '{}'", other)),
        }
    }
}

fn compile_val(v: &JVal, nodes: &mut Vec<SchemaNode>) -> Result<usize, String> {
    let Some(obj) = v.as_obj() else {
        return Ok(0); // SchemaNode::Any
    };
    if let Some(enum_arr) = obj.get("enum").and_then(|x| x.as_arr()) {
        let mut vals = Vec::new();
        for item in enum_arr {
            if let JVal::Str(s) = item {
                vals.push(json_escape_interior(s));
            }
        }
        if !vals.is_empty() {
            let id = nodes.len();
            nodes.push(SchemaNode::String {
                enum_values: Some(vals),
            });
            return Ok(id);
        }
    }
    let ty = obj.get_str("type").unwrap_or_else(|| {
        if obj.get("properties").is_some() || obj.get("required").is_some() {
            "object"
        } else if obj.get("items").is_some() {
            "array"
        } else {
            "any"
        }
    });
    match ty {
        "null" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Null);
            Ok(id)
        }
        "boolean" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Boolean);
            Ok(id)
        }
        "integer" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Integer);
            Ok(id)
        }
        "number" => {
            let id = nodes.len();
            nodes.push(SchemaNode::Number);
            Ok(id)
        }
        "string" => {
            let id = nodes.len();
            nodes.push(SchemaNode::String { enum_values: None });
            Ok(id)
        }
        "array" => {
            let item_id = match obj.get("items") {
                Some(iv) => compile_val(iv, nodes)?,
                None => 0,
            };
            let id = nodes.len();
            nodes.push(SchemaNode::Array { items: item_id });
            Ok(id)
        }
        "object" => {
            let mut req_list: Vec<String> = Vec::new();
            let mut req_set: HashSet<String> = HashSet::new();
            if let Some(req_arr) = obj.get("required").and_then(|x| x.as_arr()) {
                for r in req_arr {
                    if let JVal::Str(s) = r {
                        if req_set.insert(s.clone()) {
                            req_list.push(s.clone());
                        }
                    }
                }
            }
            let mut props: Vec<(String, usize)> = Vec::new();
            let mut seen_prop_raw: HashSet<String> = HashSet::new();
            let mut required_bits = KeyBits::empty();
            if let Some(pobj) = obj.get("properties").and_then(|x| x.as_obj()) {
                for (k, pv) in &pobj.entries {
                    if !seen_prop_raw.insert(k.clone()) {
                        continue;
                    }
                    let idx = props.len();
                    let vid = compile_val(pv, nodes)?;
                    if req_set.contains(k) {
                        required_bits.set(idx);
                    }
                    props.push((json_escape_interior(k), vid));
                }
            }
            let explicit_extra = match obj.get("additionalProperties") {
                Some(JVal::Bool(b)) => Some(*b),
                _ => None,
            };
            let allow_extra = explicit_extra.unwrap_or(props.is_empty());
            // Synthesize any `required` keys not present in `properties`
            for rk in req_list {
                if !seen_prop_raw.contains(&rk) {
                    if explicit_extra == Some(false) {
                        return Err(format!(
                            "Unsatisfiable schema: required key '{}' absent from properties with additionalProperties=false",
                            rk
                        ));
                    }
                    let idx = props.len();
                    required_bits.set(idx);
                    props.push((json_escape_interior(&rk), 0));
                    seen_prop_raw.insert(rk);
                }
            }
            let id = nodes.len();
            nodes.push(SchemaNode::Object {
                props,
                required_bits,
                allow_extra,
            });
            Ok(id)
        }
        _ => Ok(0),
    }
}

// ============================================================================
// Incremental Byte-Level JSON + Schema Pushdown Automaton
// ============================================================================
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NumPhase {
    ZeroOrDigit,
    LeadingZero,
    IntDigits,
    FracStart,
    FracDigits,
    ExpSign,
    ExpStart,
    ExpDigits,
}

impl NumPhase {
    #[inline]
    fn can_terminate(self) -> bool {
        matches!(
            self,
            NumPhase::LeadingZero | NumPhase::IntDigits | NumPhase::FracDigits | NumPhase::ExpDigits
        )
    }

    #[inline]
    fn min_tail(self) -> u8 {
        match self {
            NumPhase::ZeroOrDigit
            | NumPhase::FracStart
            | NumPhase::ExpSign
            | NumPhase::ExpStart => 1,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug)]
enum Frame {
    Value {
        schema_id: usize,
    },
    ObjExpectKeyOrEnd {
        schema_id: usize,
        first: bool,
        seen_keys: KeyBits,
    },
    ObjReadingKey {
        schema_id: usize,
        seen_keys: KeyBits,
        buf: Vec<u8>,
        esc: bool,
        hex_rem: u8,
        utf8_rem: u8,
        utf8_next: u8,
    },
    ObjExpectColon {
        schema_id: usize,
        seen_keys: KeyBits,
        val_schema: usize,
    },
    ObjExpectCommaOrEnd {
        schema_id: usize,
        seen_keys: KeyBits,
    },
    ArrExpectElemOrEnd {
        item_schema: usize,
        first: bool,
    },
    ArrExpectCommaOrEnd {
        item_schema: usize,
    },
    InString {
        schema_id: usize,
        esc: bool,
        hex_rem: u8,
        utf8_rem: u8,
        utf8_next: u8,
        len: u16,
        enum_buf: Option<Vec<u8>>,
    },
    InNumber {
        integer_only: bool,
        phase: NumPhase,
        len: u8,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
}

const MAX_DEPTH: usize = 32;
const MAX_WS_RUN: u8 = 1;
const MAX_STR_LEN: u16 = 1024;
const MAX_NUM_LEN: u8 = 24;

#[derive(Clone)]
struct PdaState {
    stack: Vec<Frame>,
    done: bool,
    ws_run: u8,
}

impl PdaState {
    fn new(root: usize) -> Self {
        Self {
            stack: vec![Frame::Value { schema_id: root }],
            done: false,
            ws_run: 0,
        }
    }

    #[inline]
    fn copy_from(&mut self, other: &PdaState) {
        self.stack.clear();
        self.stack.extend_from_slice(&other.stack);
        self.done = other.done;
        self.ws_run = other.ws_run;
    }

    #[inline]
    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\n' | b'\r' | b'\t')
    }

    fn feed_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        loop {
            if self.done {
                return false;
            }
            let Some(top) = self.stack.pop() else {
                self.done = true;
                return false;
            };
            match top {
                Frame::Value { schema_id } => {
                    if Self::is_ws(b) {
                        if self.stack.is_empty() || self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::Value { schema_id });
                        return true;
                    }
                    self.ws_run = 0;
                    let node = &schema.nodes[schema_id];
                    match b {
                        b'{' => {
                            if self.stack.len() >= MAX_DEPTH {
                                return false;
                            }
                            if matches!(node, SchemaNode::Any | SchemaNode::Object { .. }) {
                                self.stack.push(Frame::ObjExpectKeyOrEnd {
                                    schema_id,
                                    first: true,
                                    seen_keys: KeyBits::empty(),
                                });
                                return true;
                            }
                            return false;
                        }
                        b'[' => {
                            if self.stack.len() >= MAX_DEPTH {
                                return false;
                            }
                            match node {
                                SchemaNode::Any => {
                                    self.stack.push(Frame::ArrExpectElemOrEnd {
                                        item_schema: 0,
                                        first: true,
                                    });
                                    return true;
                                }
                                SchemaNode::Array { items } => {
                                    self.stack.push(Frame::ArrExpectElemOrEnd {
                                        item_schema: *items,
                                        first: true,
                                    });
                                    return true;
                                }
                                _ => return false,
                            }
                        }
                        b'"' => match node {
                            SchemaNode::Any => {
                                self.stack.push(Frame::InString {
                                    schema_id,
                                    esc: false,
                                    hex_rem: 0,
                                    utf8_rem: 0,
                                    utf8_next: 0,
                                    len: 0,
                                    enum_buf: None,
                                });
                                return true;
                            }
                            SchemaNode::String { enum_values } => {
                                self.stack.push(Frame::InString {
                                    schema_id,
                                    esc: false,
                                    hex_rem: 0,
                                    utf8_rem: 0,
                                    utf8_next: 0,
                                    len: 0,
                                    enum_buf: enum_values.as_ref().map(|_| Vec::new()),
                                });
                                return true;
                            }
                            _ => return false,
                        },
                        b't' => {
                            if matches!(node, SchemaNode::Any | SchemaNode::Boolean) {
                                self.stack.push(Frame::InLiteral {
                                    target: b"true",
                                    pos: 1,
                                });
                                return true;
                            }
                            return false;
                        }
                        b'f' => {
                            if matches!(node, SchemaNode::Any | SchemaNode::Boolean) {
                                self.stack.push(Frame::InLiteral {
                                    target: b"false",
                                    pos: 1,
                                });
                                return true;
                            }
                            return false;
                        }
                        b'n' => {
                            if matches!(node, SchemaNode::Any | SchemaNode::Null) {
                                self.stack.push(Frame::InLiteral {
                                    target: b"null",
                                    pos: 1,
                                });
                                return true;
                            }
                            return false;
                        }
                        b'-' | b'0'..=b'9' => {
                            let int_only = match node {
                                SchemaNode::Integer => true,
                                SchemaNode::Number | SchemaNode::Any => false,
                                _ => return false,
                            };
                            let phase = if b == b'-' {
                                NumPhase::ZeroOrDigit
                            } else if b == b'0' {
                                NumPhase::LeadingZero
                            } else {
                                NumPhase::IntDigits
                            };
                            self.stack.push(Frame::InNumber {
                                integer_only: int_only,
                                phase,
                                len: 1,
                            });
                            return true;
                        }
                        _ => return false,
                    }
                }
                Frame::ObjExpectKeyOrEnd {
                    schema_id,
                    first,
                    seen_keys,
                } => {
                    if Self::is_ws(b) {
                        if self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::ObjExpectKeyOrEnd {
                            schema_id,
                            first,
                            seen_keys,
                        });
                        return true;
                    }
                    self.ws_run = 0;
                    if b == b'}' && first {
                        let req_ok = match &schema.nodes[schema_id] {
                            SchemaNode::Object { required_bits, .. } => {
                                seen_keys.contains_all(required_bits)
                            }
                            _ => true,
                        };
                        if req_ok {
                            if self.stack.is_empty() {
                                self.done = true;
                            }
                            return true;
                        }
                        return false;
                    }
                    if b == b'"' {
                        let can_add = match &schema.nodes[schema_id] {
                            SchemaNode::Object {
                                props, allow_extra, ..
                            } => {
                                *allow_extra
                                    || (0..props.len()).any(|i| !seen_keys.get(i))
                            }
                            _ => true,
                        };
                        if !can_add {
                            return false;
                        }
                        self.stack.push(Frame::ObjReadingKey {
                            schema_id,
                            seen_keys,
                            buf: Vec::new(),
                            esc: false,
                            hex_rem: 0,
                            utf8_rem: 0,
                            utf8_next: 0,
                        });
                        return true;
                    }
                    return false;
                }
                Frame::ObjReadingKey {
                    schema_id,
                    mut seen_keys,
                    mut buf,
                    mut esc,
                    mut hex_rem,
                    mut utf8_rem,
                    mut utf8_next,
                } => {
                    if hex_rem > 0 {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        hex_rem -= 1;
                        buf.push(b);
                        if !key_prefix_allowed(schema, schema_id, &seen_keys, &buf) {
                            return false;
                        }
                        self.stack.push(Frame::ObjReadingKey {
                            schema_id,
                            seen_keys,
                            buf,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                        });
                        return true;
                    }
                    if utf8_rem > 0 {
                        if !utf8_cont_valid(utf8_next, b) {
                            return false;
                        }
                        utf8_next = 0;
                        utf8_rem -= 1;
                        buf.push(b);
                        if !key_prefix_allowed(schema, schema_id, &seen_keys, &buf) {
                            return false;
                        }
                        self.stack.push(Frame::ObjReadingKey {
                            schema_id,
                            seen_keys,
                            buf,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                        });
                        return true;
                    }
                    if esc {
                        if b == b'u' {
                            esc = false;
                            hex_rem = 4;
                        } else if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                            esc = false;
                        } else {
                            return false;
                        }
                        buf.push(b);
                        if !key_prefix_allowed(schema, schema_id, &seen_keys, &buf) {
                            return false;
                        }
                        self.stack.push(Frame::ObjReadingKey {
                            schema_id,
                            seen_keys,
                            buf,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                        });
                        return true;
                    }
                    if b == b'"' {
                        let Ok(kstr) = std::str::from_utf8(&buf) else {
                            return false;
                        };
                        let val_schema = match &schema.nodes[schema_id] {
                            SchemaNode::Object {
                                props, allow_extra, ..
                            } => {
                                if let Some((idx, (_, vs))) =
                                    props.iter().enumerate().find(|(_, (name, _))| name == kstr)
                                {
                                    if seen_keys.get(idx) {
                                        return false; // disallow duplicate schema keys
                                    }
                                    seen_keys.set(idx);
                                    *vs
                                } else if *allow_extra {
                                    0
                                } else {
                                    return false;
                                }
                            }
                            _ => 0,
                        };
                        self.stack.push(Frame::ObjExpectColon {
                            schema_id,
                            seen_keys,
                            val_schema,
                        });
                        return true;
                    }
                    let max_klen = match &schema.nodes[schema_id] {
                        SchemaNode::Object { props, .. } => {
                            props.iter().map(|(k, _)| k.len()).max().unwrap_or(0).max(128)
                        }
                        _ => 128,
                    };
                    if buf.len() >= max_klen {
                        return false;
                    }
                    if b == b'\\' {
                        buf.push(b);
                        if !key_prefix_allowed(schema, schema_id, &seen_keys, &buf) {
                            return false;
                        }
                        esc = true;
                        self.stack.push(Frame::ObjReadingKey {
                            schema_id,
                            seen_keys,
                            buf,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                        });
                        return true;
                    }
                    if b < 0x20 {
                        return false;
                    }
                    if b >= 0x80 {
                        let Some((rem, next_mode)) = utf8_lead_info(b) else {
                            return false;
                        };
                        utf8_rem = rem;
                        utf8_next = next_mode;
                    }
                    buf.push(b);
                    if !key_prefix_allowed(schema, schema_id, &seen_keys, &buf) {
                        return false;
                    }
                    self.stack.push(Frame::ObjReadingKey {
                        schema_id,
                        seen_keys,
                        buf,
                        esc,
                        hex_rem,
                        utf8_rem,
                        utf8_next,
                    });
                    return true;
                }
                Frame::ObjExpectColon {
                    schema_id,
                    seen_keys,
                    val_schema,
                } => {
                    if Self::is_ws(b) {
                        if self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::ObjExpectColon {
                            schema_id,
                            seen_keys,
                            val_schema,
                        });
                        return true;
                    }
                    self.ws_run = 0;
                    if b == b':' {
                        self.stack.push(Frame::ObjExpectCommaOrEnd {
                            schema_id,
                            seen_keys,
                        });
                        self.stack.push(Frame::Value {
                            schema_id: val_schema,
                        });
                        return true;
                    }
                    return false;
                }
                Frame::ObjExpectCommaOrEnd {
                    schema_id,
                    seen_keys,
                } => {
                    if Self::is_ws(b) {
                        if self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::ObjExpectCommaOrEnd {
                            schema_id,
                            seen_keys,
                        });
                        return true;
                    }
                    self.ws_run = 0;
                    if b == b',' {
                        let can_add = match &schema.nodes[schema_id] {
                            SchemaNode::Object {
                                props, allow_extra, ..
                            } => {
                                *allow_extra
                                    || (0..props.len()).any(|i| !seen_keys.get(i))
                            }
                            _ => true,
                        };
                        if !can_add {
                            return false;
                        }
                        self.stack.push(Frame::ObjExpectKeyOrEnd {
                            schema_id,
                            first: false,
                            seen_keys,
                        });
                        return true;
                    }
                    if b == b'}' {
                        let req_ok = match &schema.nodes[schema_id] {
                            SchemaNode::Object { required_bits, .. } => {
                                seen_keys.contains_all(required_bits)
                            }
                            _ => true,
                        };
                        if req_ok {
                            if self.stack.is_empty() {
                                self.done = true;
                            }
                            return true;
                        }
                    }
                    return false;
                }
                Frame::ArrExpectElemOrEnd { item_schema, first } => {
                    if Self::is_ws(b) {
                        if self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::ArrExpectElemOrEnd { item_schema, first });
                        return true;
                    }
                    self.ws_run = 0;
                    if b == b']' && first {
                        if self.stack.is_empty() {
                            self.done = true;
                        }
                        return true;
                    }
                    self.stack.push(Frame::ArrExpectCommaOrEnd { item_schema });
                    self.stack.push(Frame::Value {
                        schema_id: item_schema,
                    });
                    continue;
                }
                Frame::ArrExpectCommaOrEnd { item_schema } => {
                    if Self::is_ws(b) {
                        if self.ws_run >= MAX_WS_RUN {
                            return false;
                        }
                        self.ws_run += 1;
                        self.stack.push(Frame::ArrExpectCommaOrEnd { item_schema });
                        return true;
                    }
                    self.ws_run = 0;
                    if b == b',' {
                        self.stack.push(Frame::ArrExpectElemOrEnd {
                            item_schema,
                            first: false,
                        });
                        return true;
                    }
                    if b == b']' {
                        if self.stack.is_empty() {
                            self.done = true;
                        }
                        return true;
                    }
                    return false;
                }
                Frame::InString {
                    schema_id,
                    mut esc,
                    mut hex_rem,
                    mut utf8_rem,
                    mut utf8_next,
                    mut len,
                    mut enum_buf,
                } => {
                    if hex_rem > 0 {
                        if !b.is_ascii_hexdigit() {
                            return false;
                        }
                        hex_rem -= 1;
                        len = len.saturating_add(1);
                        if let Some(ref mut eb) = enum_buf {
                            eb.push(b);
                            if !enum_prefix_allowed(schema, schema_id, eb) {
                                return false;
                            }
                        }
                        self.stack.push(Frame::InString {
                            schema_id,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                            len,
                            enum_buf,
                        });
                        return true;
                    }
                    if utf8_rem > 0 {
                        if !utf8_cont_valid(utf8_next, b) {
                            return false;
                        }
                        utf8_next = 0;
                        utf8_rem -= 1;
                        len = len.saturating_add(1);
                        if let Some(ref mut eb) = enum_buf {
                            eb.push(b);
                            if !enum_prefix_allowed(schema, schema_id, eb) {
                                return false;
                            }
                        }
                        self.stack.push(Frame::InString {
                            schema_id,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                            len,
                            enum_buf,
                        });
                        return true;
                    }
                    if esc {
                        if b == b'u' {
                            esc = false;
                            hex_rem = 4;
                        } else if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                            esc = false;
                        } else {
                            return false;
                        }
                        len = len.saturating_add(1);
                        if let Some(ref mut eb) = enum_buf {
                            eb.push(b);
                            if !enum_prefix_allowed(schema, schema_id, eb) {
                                return false;
                            }
                        }
                        self.stack.push(Frame::InString {
                            schema_id,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                            len,
                            enum_buf,
                        });
                        return true;
                    }
                    if b == b'"' {
                        if let Some(ref eb) = enum_buf {
                            if !enum_exact_allowed(schema, schema_id, eb) {
                                return false;
                            }
                        }
                        if self.stack.is_empty() {
                            self.done = true;
                        }
                        return true;
                    }
                    if enum_buf.is_none() && len >= MAX_STR_LEN {
                        return false;
                    }
                    if b == b'\\' {
                        if let Some(ref mut eb) = enum_buf {
                            eb.push(b);
                            if !enum_prefix_allowed(schema, schema_id, eb) {
                                return false;
                            }
                        }
                        esc = true;
                        len = len.saturating_add(1);
                        self.stack.push(Frame::InString {
                            schema_id,
                            esc,
                            hex_rem,
                            utf8_rem,
                            utf8_next,
                            len,
                            enum_buf,
                        });
                        return true;
                    }
                    if b < 0x20 {
                        return false;
                    }
                    if b >= 0x80 {
                        let Some((rem, next_mode)) = utf8_lead_info(b) else {
                            return false;
                        };
                        utf8_rem = rem;
                        utf8_next = next_mode;
                    }
                    if let Some(ref mut eb) = enum_buf {
                        eb.push(b);
                        if !enum_prefix_allowed(schema, schema_id, eb) {
                            return false;
                        }
                    }
                    len = len.saturating_add(1);
                    self.stack.push(Frame::InString {
                        schema_id,
                        esc,
                        hex_rem,
                        utf8_rem,
                        utf8_next,
                        len,
                        enum_buf,
                    });
                    return true;
                }
                Frame::InNumber {
                    integer_only,
                    phase,
                    len,
                } => {
                    let next_phase = match (phase, b) {
                        (NumPhase::ZeroOrDigit, b'0') => Some(NumPhase::LeadingZero),
                        (NumPhase::ZeroOrDigit, b'1'..=b'9') => Some(NumPhase::IntDigits),
                        (NumPhase::IntDigits, b'0'..=b'9') => Some(NumPhase::IntDigits),
                        (NumPhase::LeadingZero | NumPhase::IntDigits, b'.') if !integer_only => {
                            Some(NumPhase::FracStart)
                        }
                        (NumPhase::FracStart | NumPhase::FracDigits, b'0'..=b'9') => {
                            Some(NumPhase::FracDigits)
                        }
                        (
                            NumPhase::LeadingZero | NumPhase::IntDigits | NumPhase::FracDigits,
                            b'e' | b'E',
                        ) if !integer_only => Some(NumPhase::ExpSign),
                        (NumPhase::ExpSign, b'+' | b'-') => Some(NumPhase::ExpStart),
                        (NumPhase::ExpSign | NumPhase::ExpStart | NumPhase::ExpDigits, b'0'..=b'9') => {
                            Some(NumPhase::ExpDigits)
                        }
                        _ => None,
                    };
                    if let Some(np) = next_phase {
                        if len.saturating_add(1).saturating_add(np.min_tail()) > MAX_NUM_LEN {
                            return false;
                        }
                        self.stack.push(Frame::InNumber {
                            integer_only,
                            phase: np,
                            len: len + 1,
                        });
                        return true;
                    }
                    if phase.can_terminate() {
                        if self.stack.is_empty() {
                            if Self::is_ws(b) {
                                self.done = true;
                                return true;
                            }
                            return false;
                        }
                        continue;
                    }
                    return false;
                }
                Frame::InLiteral { target, pos } => {
                    if pos < target.len() && b == target[pos] {
                        if pos + 1 < target.len() {
                            self.stack.push(Frame::InLiteral {
                                target,
                                pos: pos + 1,
                            });
                        } else if self.stack.is_empty() {
                            self.done = true;
                        }
                        return true;
                    }
                    return false;
                }
            }
        }
    }

    #[inline]
    fn can_eof(&self) -> bool {
        if self.done {
            return true;
        }
        if self.stack.len() == 1 {
            if let Frame::InNumber { phase, .. } = self.stack[0] {
                return phase.can_terminate();
            }
        }
        false
    }

    fn feed_slice(&mut self, schema: &CompiledSchema, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(schema, b) {
                return false;
            }
        }
        true
    }
}

/// RFC 3629 strict UTF-8 lead byte classification -> `(continuation_count, first_cont_range_mode)`.
#[inline]
fn utf8_lead_info(b: u8) -> Option<(u8, u8)> {
    match b {
        0xC2..=0xDF => Some((1, 0)),
        0xE0 => Some((2, 1)),
        0xE1..=0xEC | 0xEE..=0xEF => Some((2, 0)),
        0xED => Some((2, 2)),
        0xF0 => Some((3, 3)),
        0xF1..=0xF3 => Some((3, 0)),
        0xF4 => Some((3, 4)),
        _ => None,
    }
}

/// RFC 3629 continuation byte validation for mode `0..=4`.
#[inline]
fn utf8_cont_valid(mode: u8, b: u8) -> bool {
    match mode {
        0 => (0x80..=0xBF).contains(&b),
        1 => (0xA0..=0xBF).contains(&b),
        2 => (0x80..=0x9F).contains(&b),
        3 => (0x90..=0xBF).contains(&b),
        4 => (0x80..=0x8F).contains(&b),
        _ => false,
    }
}

/// Zero-allocation scalar fast-path when inside an unconstrained `Frame::InString { enum_buf: None }`.
/// Returns `Ok(true)` if all bytes stay validly inside the string, `Ok(false)` if invalid,
/// or `Err(())` if a closing `"` is encountered (requiring full PDA frame pop).
#[inline]
fn fast_in_string_check(
    bytes: &[u8],
    mut esc: bool,
    mut hex_rem: u8,
    mut utf8_rem: u8,
    mut utf8_next: u8,
    mut len: u16,
) -> Result<bool, ()> {
    for &b in bytes {
        if hex_rem > 0 {
            if !b.is_ascii_hexdigit() {
                return Ok(false);
            }
            hex_rem -= 1;
            len = len.saturating_add(1);
            continue;
        }
        if utf8_rem > 0 {
            if !utf8_cont_valid(utf8_next, b) {
                return Ok(false);
            }
            utf8_next = 0;
            utf8_rem -= 1;
            len = len.saturating_add(1);
            continue;
        }
        if esc {
            if b == b'u' {
                esc = false;
                hex_rem = 4;
            } else if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                esc = false;
            } else {
                return Ok(false);
            }
            len = len.saturating_add(1);
            continue;
        }
        if b == b'"' {
            return Err(());
        }
        if len >= MAX_STR_LEN || b < 0x20 {
            return Ok(false);
        }
        if b == b'\\' {
            esc = true;
            len = len.saturating_add(1);
            continue;
        }
        if b >= 0x80 {
            let Some((rem, next_mode)) = utf8_lead_info(b) else {
                return Ok(false);
            };
            utf8_rem = rem;
            utf8_next = next_mode;
        }
        len = len.saturating_add(1);
    }
    Ok(true)
}

fn key_prefix_allowed(schema: &CompiledSchema, schema_id: usize, seen_keys: &KeyBits, prefix: &[u8]) -> bool {
    match &schema.nodes[schema_id] {
        SchemaNode::Object {
            props, allow_extra, ..
        } => {
            if *allow_extra {
                return true;
            }
            for (i, (name, _)) in props.iter().enumerate() {
                if seen_keys.get(i) {
                    continue;
                }
                if name.as_bytes().starts_with(prefix) {
                    return true;
                }
            }
            false
        }
        _ => true,
    }
}

fn enum_prefix_allowed(schema: &CompiledSchema, schema_id: usize, prefix: &[u8]) -> bool {
    match &schema.nodes[schema_id] {
        SchemaNode::String {
            enum_values: Some(vals),
        } => vals.iter().any(|v| v.as_bytes().starts_with(prefix)),
        _ => true,
    }
}

fn enum_exact_allowed(schema: &CompiledSchema, schema_id: usize, buf: &[u8]) -> bool {
    match &schema.nodes[schema_id] {
        SchemaNode::String {
            enum_values: Some(vals),
        } => vals.iter().any(|v| v.as_bytes() == buf),
        _ => true,
    }
}

// ============================================================================
// Public TokenConstraint Implementation for NativeModel
// ============================================================================
pub struct JsonGrammarState {
    schema: CompiledSchema,
    pda: PdaState,
    scratch: PdaState,
    saved_stops: Vec<(usize, f32)>,
}

impl JsonGrammarState {
    pub fn new(schema: CompiledSchema) -> Self {
        let root = schema.root;
        Self {
            schema,
            pda: PdaState::new(root),
            scratch: PdaState::new(root),
            saved_stops: Vec::with_capacity(16),
        }
    }

    pub fn json_object() -> Self {
        Self::new(CompiledSchema::json_object())
    }

    pub fn from_schema_str(schema_json: &str) -> Result<Self, String> {
        Ok(Self::new(CompiledSchema::from_json_schema_str(schema_json)?))
    }

    pub fn is_complete(&self) -> bool {
        self.pda.can_eof()
    }
}

impl TokenConstraint for JsonGrammarState {
    fn mask_logits(&mut self, model: &NativeModel, logits: &mut [f32]) {
        let (arena, spans) = model.decoded_vocab_bytes();
        let n = logits.len().min(spans.len());
        if logits.len() > n {
            logits[n..].fill(f32::NEG_INFINITY);
        }

        // Save stop_ids outside the 196K vocab loop (O(|stop_ids|), zero per-token heap alloc)
        self.saved_stops.clear();
        for &sid in &model.stop_ids {
            if sid < n {
                self.saved_stops.push((sid, logits[sid]));
            }
        }

        // Fast 256-byte first-character probe using reusable scratch (zero per-byte Vec alloc)
        let mut allowed_first = [false; 256];
        let mut any_first = false;
        if !self.pda.done {
            for b in 0..=255u8 {
                self.scratch.copy_from(&self.pda);
                if self.scratch.feed_byte(&self.schema, b) {
                    allowed_first[b as usize] = true;
                    any_first = true;
                }
            }
        }

        let in_plain_str = if !self.pda.done {
            match self.pda.stack.last() {
                Some(Frame::InString {
                    esc,
                    hex_rem,
                    utf8_rem,
                    utf8_next,
                    len,
                    enum_buf: None,
                    ..
                }) => Some((*esc, *hex_rem, *utf8_rem, *utf8_next, *len)),
                _ => None,
            }
        } else {
            None
        };

        let mut finite_allowed = 0usize;
        let mut first_allowed: Option<usize> = None;

        if !any_first {
            logits[..n].fill(f32::NEG_INFINITY);
        } else {
            for id in 0..n {
                let (off, len) = spans[id];
                let blen = len as usize;
                if blen == 0 {
                    logits[id] = f32::NEG_INFINITY;
                    continue;
                }
                let start = off as usize;
                let bytes = &arena[start..start + blen];
                if !allowed_first[bytes[0] as usize] {
                    logits[id] = f32::NEG_INFINITY;
                    continue;
                }
                let ok = if blen == 1 {
                    true
                } else if let Some((esc, hex_rem, utf8_rem, utf8_next, slen)) = in_plain_str {
                    match fast_in_string_check(bytes, esc, hex_rem, utf8_rem, utf8_next, slen) {
                        Ok(valid) => valid,
                        Err(()) => {
                            self.scratch.copy_from(&self.pda);
                            self.scratch.feed_slice(&self.schema, bytes)
                        }
                    }
                } else {
                    self.scratch.copy_from(&self.pda);
                    self.scratch.feed_slice(&self.schema, bytes)
                };
                if ok {
                    if first_allowed.is_none() {
                        first_allowed = Some(id);
                    }
                    if logits[id].is_finite() {
                        finite_allowed += 1;
                    } else {
                        logits[id] = f32::NEG_INFINITY;
                    }
                } else {
                    logits[id] = f32::NEG_INFINITY;
                }
            }
        }

        // Apply stop_ids mask cleanly in O(|stop_ids|)
        let can_eos = self.pda.can_eof();
        for &(sid, orig_val) in &self.saved_stops {
            if can_eos {
                if first_allowed.is_none() {
                    first_allowed = Some(sid);
                }
                if orig_val.is_finite() {
                    logits[sid] = orig_val;
                    finite_allowed += 1;
                } else {
                    logits[sid] = f32::NEG_INFINITY;
                }
            } else {
                logits[sid] = f32::NEG_INFINITY;
            }
        }

        // Guarantee at least one finite valid token (prevents NaN / invalid token 0 fallback!)
        if finite_allowed == 0 {
            if let Some(fid) = first_allowed {
                logits[fid] = 0.0;
            } else if model.eos_id < n {
                logits[model.eos_id] = 0.0;
            }
        }
    }

    fn accept_token(&mut self, model: &NativeModel, tok_id: usize) -> bool {
        if model.stop_ids.contains(&tok_id) {
            return self.pda.done;
        }
        let (arena, spans) = model.decoded_vocab_bytes();
        if let Some(&(off, len)) = spans.get(tok_id) {
            let start = off as usize;
            let bytes = &arena[start..start + len as usize];
            // Transactional advance: never leave PDA corrupted if an invalid token is supplied
            self.scratch.copy_from(&self.pda);
            if self.scratch.feed_slice(&self.schema, bytes) {
                std::mem::swap(&mut self.pda, &mut self.scratch);
            }
        }
        self.pda.done
    }
}

// ============================================================================
// Minimal Zero-Crate Strict RFC 8259 Recursive JSON DOM Parser
// ============================================================================
#[derive(Clone, Debug, PartialEq)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(JObj),
}

#[derive(Clone, Debug, PartialEq)]
pub struct JObj {
    pub entries: Vec<(String, JVal)>,
}

impl JObj {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(JVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }
}

impl JVal {
    pub fn as_obj(&self) -> Option<&JObj> {
        match self {
            JVal::Obj(o) => Some(o),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct JParser<'a> {
    s: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn parse_val(&mut self, depth: usize) -> Option<JVal> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_ws();
        let &ch = self.b.get(self.i)?;
        match ch {
            b'{' => self.parse_obj(depth + 1).map(JVal::Obj),
            b'[' => self.parse_arr(depth + 1).map(JVal::Arr),
            b'"' => self.parse_str().map(JVal::Str),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Some(JVal::Bool(true))
                } else {
                    None
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Some(JVal::Bool(false))
                } else {
                    None
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Some(JVal::Null)
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num().map(JVal::Num),
            _ => None,
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Option<JObj> {
        self.i += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Some(JObj { entries });
        }
        loop {
            self.skip_ws();
            if self.b.get(self.i) != Some(&b'"') {
                return None;
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return None;
            }
            self.i += 1;
            let v = self.parse_val(depth)?;
            entries.push((k, v));
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Some(JObj { entries });
                }
                _ => return None,
            }
        }
    }

    fn parse_arr(&mut self, depth: usize) -> Option<Vec<JVal>> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Some(items);
        }
        loop {
            let v = self.parse_val(depth)?;
            items.push(v);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Some(items);
                }
                _ => return None,
            }
        }
    }

    fn parse_str(&mut self) -> Option<String> {
        self.i += 1; // '"'
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Some(out);
            }
            if c == b'\\' {
                self.i += 1;
                let &e = self.b.get(self.i)?;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'u' => {
                        if self.i + 4 >= self.b.len() {
                            return None;
                        }
                        let hex = &self.s[self.i + 1..self.i + 5];
                        let code = u16::from_str_radix(hex, 16).ok()?;
                        self.i += 4;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // Must be followed by \uDC00..\uDFFF low surrogate
                            if self.i + 6 >= self.b.len()
                                || self.b[self.i + 1] != b'\\'
                                || self.b[self.i + 2] != b'u'
                            {
                                return None;
                            }
                            let hex2 = &self.s[self.i + 3..self.i + 7];
                            let low = u16::from_str_radix(hex2, 16).ok()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            let cp = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            out.push(char::from_u32(cp)?);
                            self.i += 6;
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None; // lone low surrogate
                        } else {
                            out.push(char::from_u32(code as u32)?);
                        }
                    }
                    _ => return None,
                }
                self.i += 1;
            } else if c < 0x20 {
                return None;
            } else if c < 0x80 {
                out.push(c as char);
                self.i += 1;
            } else {
                // O(1) char decode directly from validated &str (fixes O(N^2) from_utf8 rescan!)
                let ch = self.s[self.i..].chars().next()?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        None
    }

    /// Strict RFC 8259 number grammar: `[-] (0 | [1-9][0-9]*) (.[0-9]+)? ([eE][+-]?[0-9]+)?`
    fn parse_num(&mut self) -> Option<f64> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.b.get(self.i) {
            Some(&b'0') => {
                self.i += 1;
            }
            Some(&(b'1'..=b'9')) => {
                self.i += 1;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            _ => return None,
        }
        if self.b.get(self.i) == Some(&b'.') {
            self.i += 1;
            let f_start = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == f_start {
                return None;
            }
        }
        if matches!(self.b.get(self.i), Some(&b'e' | &b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(&b'+' | &b'-')) {
                self.i += 1;
            }
            let e_start = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == e_start {
                return None;
            }
        }
        let v = self.s[start..self.i].parse::<f64>().ok()?;
        if v.is_finite() { Some(v) } else { None }
    }
}

/// Strictly validate and parse a full RFC 8259 JSON string with zero external crates.
pub fn parse_json_value(s: &str) -> Option<JVal> {
    let mut p = JParser {
        s,
        b: s.as_bytes(),
        i: 0,
    };
    let v = p.parse_val(0)?;
    p.skip_ws();
    if p.i == p.b.len() {
        Some(v)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_llm::{NativeModel, NativeSession};
    use crate::native_spec::{KvQuant, SampleParams};
    use std::path::PathBuf;

    #[test]
    fn json_schema_pda_accepts_valid_and_rejects_invalid() {
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "cmd": { "type": "string" },
                "port": { "type": "integer" },
                "ok": { "type": "boolean" },
                "mode": { "type": "string", "enum": ["tcp", "udp"] }
            },
            "required": ["cmd", "port", "ok", "mode"],
            "additionalProperties": false
        }"#;
        let compiled = CompiledSchema::from_json_schema_str(schema_str).expect("compile schema");

        // Valid JSON matching schema
        let mut pda = PdaState::new(compiled.root);
        assert!(pda.feed_slice(
            &compiled,
            br#"{"cmd":"netstat","port":8080,"ok":true,"mode":"tcp"}"#
        ));
        assert!(pda.can_eof());

        // Missing required key -> reject closing '}'
        let mut pda2 = PdaState::new(compiled.root);
        assert!(!pda2.feed_slice(&compiled, br#"{"cmd":"netstat"}"#));

        // Disallowed extra property -> reject
        let mut pda3 = PdaState::new(compiled.root);
        assert!(!pda3.feed_slice(&compiled, br#"{"unknown":1}"#));

        // Disallowed float on integer field -> reject '.'
        let mut pda4 = PdaState::new(compiled.root);
        assert!(!pda4.feed_slice(&compiled, br#"{"port":3.14}"#));

        // Disallowed enum value -> reject
        let mut pda5 = PdaState::new(compiled.root);
        assert!(!pda5.feed_slice(&compiled, br#"{"mode":"icmp"}"#));
    }

    #[test]
    fn grammar_edge_cases_utf8_escapes_over64_props_numbers_and_parser() {
        // 1. RFC 3629 invalid continuation bytes rejected (0xE0 0x80 overlong, 0xED 0xA0 surrogate, 0xF4 0x90 > U+10FFFF)
        let obj = CompiledSchema::json_object();
        for bad in [&b"{\"a\":\"\xE0\x80\x80\"}"[..], b"{\"a\":\"\xED\xA0\x80\"}", b"{\"a\":\"\xF4\x90\x80\x80\"}"] {
            let mut p = PdaState::new(obj.root);
            assert!(!p.feed_slice(&obj, bad), "must reject invalid RFC 3629 UTF-8 {:?}", bad);
        }
        // Valid Japanese & 4-byte UTF-8 accepted cleanly
        let mut p_ok = PdaState::new(obj.root);
        assert!(p_ok.feed_slice(&obj, "{\"鍵\":\"日本語テスト\"}".as_bytes()));
        assert!(p_ok.can_eof());

        // 2. Enum values and strict object keys containing quotes, backslashes, and newlines
        let esc_schema = r#"{
            "type": "object",
            "properties": {
                "a\"b": { "type": "string", "enum": ["x\"y", "c\\d", "line1\nline2"] }
            },
            "required": ["a\"b"],
            "additionalProperties": false
        }"#;
        let cs = CompiledSchema::from_json_schema_str(esc_schema).expect("escaped schema");
        let mut pe = PdaState::new(cs.root);
        assert!(pe.feed_slice(&cs, br#"{"a\"b":"line1\nline2"}"#));
        assert!(pe.can_eof());

        // 3. > 64 properties required & deduplicated (tests KeyBits > 64)
        let mut props_s = String::new();
        let mut req_s = String::new();
        let mut json_s = String::from("{");
        for i in 0..70 {
            if i > 0 {
                props_s.push(',');
                req_s.push(',');
                json_s.push(',');
            }
            props_s.push_str(&format!("\"k{}\":{{\"type\":\"integer\"}}", i));
            req_s.push_str(&format!("\"k{}\"", i));
            json_s.push_str(&format!("\"k{}\":{}", i, i));
        }
        json_s.push('}');
        let big_schema = format!(
            "{{\"type\":\"object\",\"properties\":{{{}}},\"required\":[{}],\"additionalProperties\":false}}",
            props_s, req_s
        );
        let cbig = CompiledSchema::from_json_schema_str(&big_schema).expect("70-prop schema");
        let mut pbig = PdaState::new(cbig.root);
        assert!(pbig.feed_slice(&cbig, json_s.as_bytes()));
        assert!(pbig.can_eof());
        // Missing k69 must be rejected!
        let missing_last = json_s.replace(",\"k69\":69", "");
        let mut pmiss = PdaState::new(cbig.root);
        assert!(!pmiss.feed_slice(&cbig, missing_last.as_bytes()));

        // 4. Required key missing from properties with additionalProperties: false returns Err;
        //    with additionalProperties omitted/true synthesizes Any property!
        let bad_req = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}"#;
        assert!(CompiledSchema::from_json_schema_str(bad_req).is_err());
        let ok_req = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a","b"],"additionalProperties":true}"#;
        let cok = CompiledSchema::from_json_schema_str(ok_req).expect("synthesized req");
        let mut pok = PdaState::new(cok.root);
        assert!(!pok.feed_slice(&cok, br#"{"a":1}"#));
        let mut pok2 = PdaState::new(cok.root);
        assert!(pok2.feed_slice(&cok, br#"{"a":1,"b":"ok"}"#));
        assert!(pok2.can_eof());

        // 5. InNumber MAX_NUM_LEN cannot enter dead-end trailing '.' at len == 23
        let num_sc = CompiledSchema::from_json_schema_str(r#"{"type":"number"}"#).unwrap();
        let mut pn = PdaState::new(num_sc.root);
        assert!(pn.feed_slice(&num_sc, b"12345678901234567890123")); // 23 digits
        assert!(!pn.feed_byte(&num_sc, b'.')); // would require 25th byte for frac digit!

        // 6. Strict JParser: surrogate pairs, reject lone surrogates, reject non-RFC numbers & \x0C
        let sp = parse_json_value(r#""\uD83D\uDE00""#).expect("surrogate pair");
        assert_eq!(sp, JVal::Str("\u{1F600}".to_string()));
        assert!(parse_json_value(r#""\uD800""#).is_none());
        assert!(parse_json_value("01").is_none());
        assert!(parse_json_value("1.").is_none());
        assert!(parse_json_value("-.5").is_none());
        assert!(parse_json_value("1e9999").is_none());
        assert!(parse_json_value("\x0C{}").is_none());
        assert!(CompiledSchema::from_openai_response_format("123").is_err());
    }

    #[test]
    fn constrained_decoding_guarantees_valid_json_schema_on_js_nano() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&path).expect("load js-nano");
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "tool": { "type": "string", "enum": ["powershell", "netstat"] },
                "ok": { "type": "boolean" },
                "port": { "type": "integer" }
            },
            "required": ["tool", "ok", "port"],
            "additionalProperties": false
        }"#;
        let mut grammar = JsonGrammarState::from_schema_str(schema_str).expect("grammar");
        let mut sess = NativeSession::new(&m, KvQuant::F32);
        let ids = m.format_prompt("Windowsで開いているポートを確認したい");
        let (out, _, stats) = m.generate_with_session_constrained(
            &mut sess,
            &ids,
            64,
            &SampleParams::default(),
            Some(&mut grammar),
            |_| true,
        );
        assert!(stats.gen_tokens > 0);
        let parsed = parse_json_value(&out)
            .unwrap_or_else(|| panic!("Constrained output is not valid JSON: {:?}", out));
        let obj = parsed.as_obj().expect("root object");
        let tool = obj.get_str("tool").expect("required string 'tool'");
        assert!(tool == "powershell" || tool == "netstat", "bad enum: {}", tool);
        assert!(matches!(obj.get("ok"), Some(JVal::Bool(_))));
        assert!(matches!(obj.get("port"), Some(JVal::Num(_))));
    }
}
