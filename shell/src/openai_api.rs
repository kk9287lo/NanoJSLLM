//! Zero-Dependency Embeddable Pure-Rust OpenAI-Compatible HTTP/SSE Server (`--serve`)
//! and Zero-Node NDJSON Stdio Protocol (`--embed-stdio`).
//! Designed so any external app (VS Code, Cursor, Python, Electron, C#, Go, Unity, curl)
//! can embed or connect to NanoJSLLM's pure-Rust AVX2+F16C+MoE+mmap+K8V4 engine directly.

use crate::gguf_preflight::{self, PreflightReport};
use crate::gpu_probe;
use crate::grammar::{CompiledSchema, JsonGrammarState};
use crate::native_llm::{NativeModel, NativeSession, TokenConstraint};
use crate::native_spec::{
    KvCache, KvQuant, NgramModPool, ReasoningBudgetGuard, ReasoningGuardState, SampleParams,
};
use crate::simd;
use crate::simd_q8;
use crate::ssd_cache::SsdCacheStore;
use crate::supervisor;

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_CONCURRENT_CONNS: usize = 64;
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HTTP_HEADER_LINE: usize = 16 * 1024;
const MAX_HTTP_HEADERS: usize = 64;

#[inline]
fn finite_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

// ============================================================================
// Shared Minimal JSON Helpers (Zero Dependencies)
// ============================================================================
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn preflight_to_json(rep: &PreflightReport) -> String {
    let types_json: Vec<String> = rep
        .tensor_types
        .iter()
        .map(|(k, v)| format!("{}:{}", json_escape(k), v))
        .collect();
    let blockers_json: Vec<String> = rep.blockers.iter().map(|s| json_escape(s)).collect();
    let warnings_json: Vec<String> = rep.warnings.iter().map(|s| json_escape(s)).collect();
    format!(
        "{{\"ok\":{},\"container\":{},\"path\":{},\"fileBytes\":{},\"totalShardBytes\":{},\"shards\":{},\"ggufVersion\":{},\"architecture\":{},\"modelClass\":{},\"layers\":{},\"dim\":{},\"ffDim\":{},\"heads\":{},\"kvHeads\":{},\"headDim\":{},\"contextLength\":{},\"expertCount\":{},\"expertUsed\":{},\"tensorCount\":{},\"expertTensorCount\":{},\"tensorTypes\":{{{}}},\"kvF32MB\":{:.1},\"kvQ8MB\":{:.1},\"kvK8V4MB\":{:.1},\"hostRamAvailMB\":{},\"hostRamTotalMB\":{},\"gpuVramFreeMB\":{},\"tierPlan\":{},\"rustNativeSupported\":{},\"rustNativeReason\":{},\"recommendedEngine\":{},\"blockers\":[{}],\"warnings\":[{}]}}",
        rep.ok,
        json_escape(&rep.container),
        json_escape(&rep.path),
        rep.file_bytes,
        rep.total_shard_bytes,
        rep.shard_count,
        rep.gguf_version,
        json_escape(&rep.architecture),
        json_escape(&rep.model_class),
        rep.layers,
        rep.dim,
        rep.ff_dim,
        rep.heads,
        rep.kv_heads,
        rep.head_dim,
        rep.context_length,
        rep.expert_count,
        rep.expert_used,
        rep.tensor_count,
        rep.expert_tensor_count,
        types_json.join(","),
        rep.kv_f32_mb_at_4k,
        rep.kv_q8_mb_at_4k,
        rep.kv_k8v4_mb_at_4k,
        rep.host_ram_avail_mb,
        rep.host_ram_total_mb,
        rep.gpu_vram_free_mb,
        json_escape(&rep.tier_plan),
        rep.rust_native_supported,
        json_escape(&rep.rust_native_reason),
        json_escape(&rep.recommended_engine),
        blockers_json.join(","),
        warnings_json.join(",")
    )
}

/// Single-pass top-level JSON object key -> value-start-byte-offset indexer (eliminates 15x full-body double-scans!).
fn index_top_level_keys(json: &str) -> HashMap<&str, usize> {
    let mut map = HashMap::new();
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'{' || b == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' || b == b']' {
            depth -= 1;
            i += 1;
            continue;
        }
        if depth == 1 && b == b'"' {
            let k_start = i + 1;
            let mut k_end = k_start;
            let mut k_esc = false;
            while k_end < bytes.len() {
                let c = bytes[k_end];
                if k_esc {
                    k_esc = false;
                } else if c == b'\\' {
                    k_esc = true;
                } else if c == b'"' {
                    break;
                }
                k_end += 1;
            }
            if k_end < bytes.len() {
                let mut j = k_end + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if let Ok(k_str) = std::str::from_utf8(&bytes[k_start..k_end]) {
                        map.entry(k_str).or_insert(j);
                    }
                    i = j;
                    continue;
                }
                i = k_end + 1;
                continue;
            }
        }
        if b == b'"' {
            in_str = true;
        }
        i += 1;
    }
    map
}

fn json_str_at(json: &str, pos: usize) -> Option<String> {
    parse_json_str_at(json, pos).map(|(s, _)| s)
}

fn json_f64_at(json: &str, pos: usize) -> Option<f64> {
    let rest = &json[pos..];
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    rest[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

fn json_bool_at(json: &str, pos: usize) -> Option<bool> {
    let rest = &json[pos..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn find_top_level_key(json: &str, key: &str) -> Option<usize> {
    let bytes = json.as_bytes();
    let needle = format!("\"{}\"", key);
    let nb = needle.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'{' || b == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' || b == b']' {
            depth -= 1;
            i += 1;
            continue;
        }
        if depth == 1 && b == b'"' && i + nb.len() <= bytes.len() && &bytes[i..i + nb.len()] == nb {
            let mut j = i + nb.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                return Some(j);
            }
        }
        if b == b'"' {
            in_str = true;
        }
        i += 1;
    }
    None
}

pub fn parse_json_str_at(json: &str, pos: usize) -> Option<(String, usize)> {
    let b = json.as_bytes();
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = pos + 1;
    while i < b.len() {
        let ch = b[i];
        if ch == b'"' {
            return Some((out, i + 1));
        }
        if ch == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'u' if i + 4 < b.len() => {
                    if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 5]) {
                        if let Ok(code) = u16::from_str_radix(hex, 16) {
                            if (0xD800..=0xDBFF).contains(&code)
                                && i + 10 < b.len()
                                && b[i + 5] == b'\\'
                                && b[i + 6] == b'u'
                            {
                                if let Ok(hex2) = std::str::from_utf8(&b[i + 7..i + 11]) {
                                    if let Ok(low) = u16::from_str_radix(hex2, 16) {
                                        if (0xDC00..=0xDFFF).contains(&low) {
                                            let cp = 0x10000
                                                + (((code as u32 - 0xD800) << 10)
                                                    | (low as u32 - 0xDC00));
                                            if let Some(c) = char::from_u32(cp) {
                                                out.push(c);
                                            }
                                            i += 11;
                                            continue;
                                        }
                                    }
                                }
                            }
                            if let Some(c) = char::from_u32(code as u32) {
                                out.push(c);
                            }
                        }
                    }
                    i += 4;
                }
                other if other < 0x80 => out.push(other as char),
                _ => {
                    if let Some(ch) = json.get(i..).and_then(|s| s.chars().next()) {
                        out.push(ch);
                        i += ch.len_utf8();
                        continue;
                    }
                }
            }
            i += 1;
            continue;
        }
        if ch < 0x80 {
            out.push(ch as char);
            i += 1;
            continue;
        }
        let max_len = (b.len() - i).min(4);
        let mut decoded = false;
        for clen in 1..=max_len {
            if let Ok(s) = std::str::from_utf8(&b[i..i + clen]) {
                if let Some(c) = s.chars().next() {
                    out.push(c);
                    i += c.len_utf8();
                    decoded = true;
                    break;
                }
            }
        }
        if !decoded {
            i += 1;
        }
    }
    None
}

fn json_str(json: &str, key: &str) -> Option<String> {
    let p = find_top_level_key(json, key)?;
    parse_json_str_at(json, p).map(|(s, _)| s)
}

fn json_f64(json: &str, key: &str) -> Option<f64> {
    let p = find_top_level_key(json, key)?;
    let rest = &json[p..];
    let mut end = 0usize;
    for (i, ch) in rest.char_indices() {
        if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
            end = i + ch.len_utf8();
        } else {
            break;
        }
    }
    rest[..end].parse::<f64>().ok().filter(|v| v.is_finite())
}

fn json_bool(json: &str, key: &str) -> Option<bool> {
    let p = find_top_level_key(json, key)?;
    let rest = &json[p..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_message_content(sub: &str) -> String {
    let Some(start) = find_top_level_key(sub, "content") else {
        return String::new();
    };
    if let Some(s) = json_str_at(sub, start) {
        return s;
    }
    // OpenAI content-parts array: "content": [{"type":"text","text":"..."}, ...]
    let bytes = sub.as_bytes();
    if start >= bytes.len() || bytes[start] != b'[' {
        return String::new();
    }
    let mut joined = String::new();
    let mut i = start + 1;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b']' {
            break;
        }
        if b == b'{' {
            let obj_start = i;
            let mut depth = 0i32;
            let mut j = i;
            let mut s_in = false;
            let mut s_esc = false;
            while j < bytes.len() {
                let c = bytes[j];
                if s_in {
                    if s_esc {
                        s_esc = false;
                    } else if c == b'\\' {
                        s_esc = true;
                    } else if c == b'"' {
                        s_in = false;
                    }
                } else if c == b'"' {
                    s_in = true;
                } else if c == b'{' {
                    depth += 1;
                } else if c == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        let part = &sub[obj_start..=j];
                        if let Some(t) = json_str(part, "text") {
                            if !joined.is_empty() {
                                joined.push('\n');
                            }
                            joined.push_str(&t);
                        }
                        i = j + 1;
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 {
                break;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        }
        i += 1;
    }
    joined
}

/// Parse OpenAI `messages: [{ role, content }, ...]` array safely with zero external crates.
pub fn parse_messages_array(json: &str) -> Vec<(String, String)> {
    let Some(start) = find_top_level_key(json, "messages") else {
        return Vec::new();
    };
    parse_messages_array_at(json, start)
}

fn parse_messages_array_at(json: &str, start: usize) -> Vec<(String, String)> {
    let bytes = json.as_bytes();
    if start >= bytes.len() || bytes[start] != b'[' {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = start + 1;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b']' {
            break;
        }
        if b == b'{' {
            let obj_start = i;
            let mut depth = 0i32;
            let mut j = i;
            let mut s_in = false;
            let mut s_esc = false;
            while j < bytes.len() {
                let c = bytes[j];
                if s_in {
                    if s_esc {
                        s_esc = false;
                    } else if c == b'\\' {
                        s_esc = true;
                    } else if c == b'"' {
                        s_in = false;
                    }
                } else if c == b'"' {
                    s_in = true;
                } else if c == b'{' {
                    depth += 1;
                } else if c == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        let sub = &json[obj_start..=j];
                        let role = json_str(sub, "role").unwrap_or_else(|| "user".to_string());
                        let content = parse_message_content(sub);
                        out.push((role, content));
                        i = j + 1;
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 {
                break;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        }
        i += 1;
    }
    out
}

fn parse_stop_list(json: &str) -> Vec<String> {
    let Some(start) = find_top_level_key(json, "stop") else {
        return Vec::new();
    };
    parse_stop_list_at(json, start)
}

fn parse_stop_list_at(json: &str, start: usize) -> Vec<String> {
    if let Some(s) = json_str_at(json, start) {
        if !s.is_empty() {
            return vec![s];
        }
    }
    let bytes = json.as_bytes();
    if start >= bytes.len() || bytes[start] != b'[' {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut i = start + 1;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if let Some((s, next)) = parse_json_str_at(json, i) {
            if !s.is_empty() {
                out.push(s);
            }
            i = next;
        } else {
            break;
        }
    }
    out
}

fn extract_json_value_at<'a>(json: &'a str, start: usize) -> Option<&'a str> {
    let b = json.as_bytes();
    if start >= b.len() {
        return None;
    }
    let open = b[start];
    if open != b'{' && open != b'[' {
        return None;
    }
    let close = if open == b'{' { b'}' } else { b']' };
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    let mut i = start;
    while i < b.len() {
        let c = b[i];
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
        } else if c == b'"' {
            in_str = true;
        } else if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return Some(&json[start..=i]);
            }
        }
        i += 1;
    }
    None
}

fn parse_response_format_at(body: &str, val_start: usize) -> Result<Option<JsonGrammarState>, String> {
    if body[val_start..].starts_with("null") {
        return Ok(None);
    }
    let Some(rf_slice) = extract_json_value_at(body, val_start) else {
        return Err("Invalid or malformed response_format (expected JSON object)".to_string());
    };
    match CompiledSchema::from_openai_response_format(rf_slice)? {
        Some(schema) => Ok(Some(JsonGrammarState::new(schema))),
        None => Ok(None),
    }
}

fn parse_response_format(body: &str) -> Result<Option<JsonGrammarState>, String> {
    let Some(val_start) = find_top_level_key(body, "response_format") else {
        return Ok(None);
    };
    parse_response_format_at(body, val_start)
}

/// Parsed OpenAI `/v1/chat/completions` request parameters (zero-crate single-pass linear parser).
#[derive(Clone, Debug)]
pub struct ChatCompletionRequest {
    pub messages: Vec<(String, String)>,
    pub max_tokens: usize,
    pub stream: bool,
    pub sample: SampleParams,
    pub reasoning_effort: Option<String>,
    pub reasoning_budget: Option<usize>,
    pub enable_thinking: Option<bool>,
}

impl ChatCompletionRequest {
    #[inline]
    pub fn is_reasoning_disabled(&self) -> bool {
        matches!(self.reasoning_effort.as_deref(), Some("none" | "off"))
            || self.enable_thinking == Some(false)
            || self.reasoning_budget == Some(0)
    }
}

fn normalize_reasoning_effort(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Some("none".to_string()),
        "off" => Some("off".to_string()),
        "low" => Some("low".to_string()),
        "medium" => Some("medium".to_string()),
        "high" => Some("high".to_string()),
        "xhigh" => Some("xhigh".to_string()),
        _ => None,
    }
}

fn parse_chat_completion_request_with_keys(
    body: &str,
    keys: &HashMap<&str, usize>,
) -> ChatCompletionRequest {
    let mut messages = keys
        .get("messages")
        .map(|&p| parse_messages_array_at(body, p))
        .unwrap_or_default();
    if messages.is_empty() {
        if let Some(p) = keys.get("prompt").and_then(|&o| json_str_at(body, o)) {
            messages.push(("user".to_string(), p));
        }
    }
    let max_tokens = keys
        .get("max_tokens")
        .and_then(|&o| json_f64_at(body, o))
        .or_else(|| {
            keys.get("max_completion_tokens")
                .and_then(|&o| json_f64_at(body, o))
        })
        .map(|v| (v.max(1.0) as usize).clamp(1, 192_000))
        .unwrap_or(256);
    let stream = keys
        .get("stream")
        .and_then(|&o| json_bool_at(body, o))
        .unwrap_or(false);
    let sample = SampleParams {
        temperature: keys
            .get("temperature")
            .and_then(|&o| json_f64_at(body, o))
            .unwrap_or(0.0)
            .max(0.0) as f32,
        top_k: keys
            .get("top_k")
            .and_then(|&o| json_f64_at(body, o))
            .map(|v| v.max(0.0) as usize)
            .unwrap_or(40),
        top_p: keys
            .get("top_p")
            .and_then(|&o| json_f64_at(body, o))
            .unwrap_or(0.95)
            .clamp(0.01, 1.0) as f32,
        min_p: keys
            .get("min_p")
            .and_then(|&o| json_f64_at(body, o))
            .unwrap_or(0.0)
            .clamp(0.0, 0.99) as f32,
        repeat_penalty: keys
            .get("repetition_penalty")
            .and_then(|&o| json_f64_at(body, o))
            .or_else(|| {
                keys.get("repeat_penalty")
                    .and_then(|&o| json_f64_at(body, o))
            })
            .unwrap_or(1.0)
            .clamp(0.5, 2.5) as f32,
        repeat_last_n: 64,
        seed: keys
            .get("seed")
            .and_then(|&o| json_f64_at(body, o))
            .map(|v| v.max(0.0) as u64)
            .unwrap_or(42),
        stop_strings: keys
            .get("stop")
            .map(|&o| parse_stop_list_at(body, o))
            .unwrap_or_default(),
    };
    let enable_thinking = keys
        .get("chat_template_kwargs")
        .and_then(|&o| extract_json_value_at(body, o))
        .and_then(|obj| json_bool(obj, "enable_thinking"))
        .or_else(|| {
            keys.get("enable_thinking")
                .and_then(|&o| json_bool_at(body, o))
        });
    let mut reasoning_effort = keys
        .get("reasoning_effort")
        .and_then(|&o| json_str_at(body, o))
        .and_then(|s| normalize_reasoning_effort(&s));
    if reasoning_effort.is_none() && enable_thinking == Some(false) {
        reasoning_effort = Some("none".to_string());
    }
    let reasoning_budget = keys
        .get("reasoning_budget")
        .and_then(|&o| json_f64_at(body, o))
        .or_else(|| {
            keys.get("thinking_budget")
                .and_then(|&o| json_f64_at(body, o))
        })
        .or_else(|| {
            keys.get("max_thinking_tokens")
                .and_then(|&o| json_f64_at(body, o))
        })
        .filter(|&v| v >= 0.0)
        .map(|v| v as usize);

    ChatCompletionRequest {
        messages,
        max_tokens,
        stream,
        sample,
        reasoning_effort,
        reasoning_budget,
        enable_thinking,
    }
}

/// Zero-crate single-pass linear parser for `/v1/chat/completions` JSON bodies,
/// extracting `reasoning_effort`, `chat_template_kwargs.enable_thinking`, and `reasoning_budget`.
pub fn parse_chat_completion_request(body: &str) -> ChatCompletionRequest {
    let keys = index_top_level_keys(body);
    parse_chat_completion_request_with_keys(body, &keys)
}

/// Format chat messages honoring `reasoning_effort` (`"none" | "off" | "low" | "medium" | "high" | "xhigh"`):
/// Delegates cleanly to `NativeModel::format_chat_with_reasoning` using ONE canonical ATEM strength scale
/// (`none/off -> 0`, `low -> 8`, `medium -> 32`, `high -> 256`, `xhigh -> 512`), strict ATEM gating,
/// and duplicate-free `<think>` prefill.
pub fn format_chat_with_reasoning(
    model: &NativeModel,
    messages: &[(String, String)],
    reasoning_effort: Option<&str>,
    has_tools: bool,
) -> Vec<usize> {
    model.format_chat_with_reasoning(messages, reasoning_effort, has_tools)
}

fn build_reasoning_budget_guard(
    model: &NativeModel,
    budget: usize,
) -> Option<ReasoningBudgetGuard> {
    if budget == 0 {
        return None;
    }
    let is_atem = model.is_atem_model();
    let has_tok = |needle: &str| model.tokens.iter().any(|t| t == needle);
    let close_tokens = if is_atem && has_tok("<|eom|>") && has_tok("<|start|>") && has_tok("<|message|>") {
        model.encode("<|eom|><|start|>assistant to=user<|message|>")
    } else if has_tok("</think>") {
        model.encode("\n</think>\n")
    } else {
        return None;
    };
    if close_tokens.is_empty() {
        None
    } else {
        Some(ReasoningBudgetGuard::new(budget, &close_tokens))
    }
}

/// Composes optional JSON-schema grammar constraints with an optional UTF-8-safe `ReasoningBudgetGuard`.
struct CompositeConstraint {
    grammar: Option<JsonGrammarState>,
    reasoning: Option<ReasoningBudgetGuard>,
}

impl CompositeConstraint {
    fn is_active(&self) -> bool {
        self.grammar.is_some() || self.reasoning.is_some()
    }
}

impl TokenConstraint for CompositeConstraint {
    fn mask_logits(&mut self, model: &NativeModel, logits: &mut [f32]) {
        if let Some(ref mut rg) = self.reasoning {
            if rg.state() == ReasoningGuardState::WaitingUtf8Boundary {
                let cand_id = crate::simd::argmax_f32(logits);
                let cand_bytes = model.decode_token_bytes(cand_id);
                let _ = rg.check_utf8_boundary(&cand_bytes);
            }
            if rg.mask_logits(logits).is_some() {
                return;
            }
            if rg.state() != ReasoningGuardState::Closed {
                return;
            }
        }
        if let Some(ref mut gr) = self.grammar {
            gr.mask_logits(model, logits);
        }
    }

    fn accept_token(&mut self, model: &NativeModel, tok_id: usize) -> bool {
        let allow_grammar = if let Some(ref mut rg) = self.reasoning {
            let was_closed = rg.state() == ReasoningGuardState::Closed;
            let bytes = model.decode_token_bytes(tok_id);
            rg.on_token_emitted(tok_id, &bytes);
            was_closed && rg.state() == ReasoningGuardState::Closed
        } else {
            true
        };
        if allow_grammar {
            if let Some(ref mut gr) = self.grammar {
                return gr.accept_token(model, tok_id);
            }
        }
        false
    }
}

// ============================================================================
// Multi-Session Prefix-Aware LRU KV Cache Pool (`SessionPool`)
// ============================================================================
pub struct SessionSlot {
    pub id: usize,
    pub session: Option<NativeSession>,
    pub ngram_pool: NgramModPool,
    pub last_pos: usize,
    pub last_cached_len: usize,
    pub last_kv_bytes: usize,
    pub last_used: u64,
    pub hits: u64,
}

struct SpilledKvEntry {
    key: String,
    cached_ids: Vec<usize>,
    last_used: u64,
    bytes: usize,
}

/// Prefix-Aware LRU Multi-Session KV Pool with Zero-Destruction Prefix-Forking,
/// Per-Slot Isolated `NgramModPool` (zero cross-user leakage!),
/// and NVMe `NJKV1` Spill-to-Disk & Hot-Reload:
/// 1) Exact / extension LCP hits reuse the slot in-place.
/// 2) Branching LCP hits (`lcp < slot.cached_ids.len()`) FORK `0..lcp` into an empty slot via
///    `KvCache::copy_prefix_from` instead of destroying the other conversation's KV suffix!
/// 3) Evicted LRU slots automatically spill to NVMe (`NJKV1`) and hot-reload on future LCP hits.
pub struct SessionPool {
    slots: Vec<SessionSlot>,
    max_ctx: usize,
    clock: u64,
    pub total_requests: u64,
    pub prefix_hits: u64,
    pub prefix_forks: u64,
    pub ssd_spills: u64,
    pub ssd_reloads: u64,
    ssd_store: Option<SsdCacheStore>,
    model_sig: String,
    spilled: Vec<SpilledKvEntry>,
    spill_seq: u64,
}

const MAX_SPILLED_KV_FILES: usize = 16;
pub const DEFAULT_NGRAM_POOL_SIZE: usize = 1 << 16;

impl SessionPool {
    pub fn new(model: &NativeModel, kv_quant: KvQuant, num_slots: usize) -> Self {
        Self::with_ssd_dir(model, kv_quant, num_slots, None)
    }

    pub fn with_ssd_dir(
        model: &NativeModel,
        kv_quant: KvQuant,
        num_slots: usize,
        ssd_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_ssd_dir_and_loras(model, kv_quant, num_slots, ssd_dir, &[])
    }

    pub fn with_ssd_dir_and_loras(
        model: &NativeModel,
        kv_quant: KvQuant,
        num_slots: usize,
        ssd_dir: Option<PathBuf>,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
    ) -> Self {
        Self::with_ssd_dir_loras_and_ngram(
            model,
            kv_quant,
            num_slots,
            ssd_dir,
            loras,
            DEFAULT_NGRAM_POOL_SIZE,
        )
    }

    pub fn with_ssd_dir_loras_and_ngram(
        model: &NativeModel,
        kv_quant: KvQuant,
        num_slots: usize,
        ssd_dir: Option<PathBuf>,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
        ngram_pool_size: usize,
    ) -> Self {
        let cap = num_slots.clamp(1, 16);
        let mut slots = Vec::with_capacity(cap);
        let mut lora_sig_u64 = 0u64;
        for id in 0..cap {
            let mut sess = NativeSession::new(model, kv_quant);
            for (ad, sc) in loras {
                sess.attach_lora(Arc::clone(ad), *sc);
            }
            if id == 0 {
                lora_sig_u64 = sess.lora_signature_u64();
            }
            let kv_b = sess.kv.byte_size();
            slots.push(SessionSlot {
                id,
                session: Some(sess),
                ngram_pool: NgramModPool::with_size(ngram_pool_size),
                last_pos: 0,
                last_cached_len: 0,
                last_kv_bytes: kv_b,
                last_used: 0,
                hits: 0,
            });
        }
        let base_sig = model.kv_fingerprint(kv_quant);
        let model_sig = if lora_sig_u64 != 0 {
            format!("{}_l{:016x}", base_sig, lora_sig_u64)
        } else {
            base_sig
        };
        let ssd_store = ssd_dir.and_then(|d| SsdCacheStore::new(d).ok());
        let mut spilled = Vec::new();
        let mut spill_seq = 0u64;
        let mut init_clock = 0u64;
        if let Some(ref st) = ssd_store {
            st.cleanup_stale_tmps();
            let prefix = format!("kv_srv_{}_", model_sig);
            for (key, bytes) in st.list_keys(&prefix) {
                // Parse hex suffix to keep spill_seq strictly monotonic across restarts!
                if let Some(hex_part) = key
                    .strip_prefix(&prefix)
                    .and_then(|s| s.strip_suffix(".njkv1"))
                {
                    if let Ok(seq_num) = u64::from_str_radix(hex_part, 16) {
                        spill_seq = spill_seq.max(seq_num);
                    }
                }
                // Read small prefix -> exact header length (handles >16K-token spills cleanly without leaking File handles!)
                let mut valid = false;
                if let Ok(pfx_buf) = st.read_prefix_uncached(&key, 96) {
                    if let Some(hdr_end) = KvCache::njkv1_header_end(&pfx_buf) {
                        let hdr_res = if hdr_end <= pfx_buf.len() {
                            Ok(pfx_buf)
                        } else {
                            st.read_prefix_uncached(&key, hdr_end.min(4 * 1024 * 1024))
                        };
                        if let Ok(hdr) = hdr_res {
                            if let Some((ids, pos)) = KvCache::peek_njkv1_header(&model_sig, &hdr) {
                                if pos > 0 && !ids.is_empty() {
                                    init_clock += 1;
                                    spilled.push(SpilledKvEntry {
                                        key: key.clone(),
                                        cached_ids: ids,
                                        last_used: init_clock,
                                        bytes: bytes as usize,
                                    });
                                    valid = true;
                                }
                            }
                        }
                    }
                }
                if !valid {
                    let _ = st.delete(&key);
                }
            }
            if spilled.len() > MAX_SPILLED_KV_FILES {
                let excess = spilled.len() - MAX_SPILLED_KV_FILES;
                for old in spilled.drain(0..excess) {
                    let _ = st.delete(&old.key);
                }
            }
        }
        let ngram_bytes: u64 = slots
            .iter()
            .map(|s| (s.ngram_pool.capacity() * std::mem::size_of::<i32>()) as u64)
            .sum();
        gpu_probe::global_telemetry().set_ngram_cache_bytes(ngram_bytes);
        Self {
            slots,
            max_ctx: model.ctx,
            clock: init_clock,
            total_requests: 0,
            prefix_hits: 0,
            prefix_forks: 0,
            ssd_spills: 0,
            ssd_reloads: 0,
            ssd_store,
            model_sig,
            spilled,
            spill_seq,
        }
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn ngram_cache_bytes(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.ngram_pool.capacity() * std::mem::size_of::<i32>())
            .sum()
    }

    #[inline]
    pub fn ngram_used(&self) -> usize {
        self.slots.iter().map(|s| s.ngram_pool.used()).sum()
    }

    /// Reconfigure per-slot isolated `NgramModPool` capacity (rounded to power-of-2) and report to telemetry.
    pub fn set_ngram_pool_size(&mut self, size: usize) {
        for s in &mut self.slots {
            s.ngram_pool = NgramModPool::with_size(size);
        }
        gpu_probe::global_telemetry().set_ngram_cache_bytes(self.ngram_cache_bytes() as u64);
    }

    /// Warm a specific slot's isolated `NgramModPool` with a token span (zero cross-slot leakage).
    pub fn warm_ngram_slot(&mut self, slot_idx: usize, tokens: &[usize]) {
        if tokens.len() > 4 {
            if let Some(slot) = self.slots.get_mut(slot_idx) {
                slot.ngram_pool.ingest_span(tokens);
                slot.ngram_pool.record_round(0, 0);
                gpu_probe::global_telemetry().set_ngram_cache_bytes(self.ngram_cache_bytes() as u64);
            }
        }
    }

    /// Propose autoregressive self-chained continuations strictly from `slot_idx`'s isolated `NgramModPool`.
    pub fn propose_ngram_slot(&self, slot_idx: usize, context: &[usize], out: &mut Vec<usize>) -> usize {
        let Some(slot) = self.slots.get(slot_idx) else {
            out.clear();
            return 0;
        };
        slot.ngram_pool.propose_into(context, out)
    }

    /// Snapshot aggregate `(host_kv_bytes, active_kv_tokens, cold_spilled_bytes)` across all pool slots.
    pub fn kv_memory_snapshot(&self) -> (u64, u64, u64) {
        let mut host_bytes = 0u64;
        let mut active_tokens = 0u64;
        for s in &self.slots {
            match &s.session {
                Some(sess) => {
                    host_bytes = host_bytes.saturating_add(sess.kv.byte_size() as u64);
                    active_tokens = active_tokens.saturating_add(sess.pos as u64);
                }
                None => {
                    host_bytes = host_bytes.saturating_add(s.last_kv_bytes as u64);
                    active_tokens = active_tokens.saturating_add(s.last_pos as u64);
                }
            }
        }
        let cold_bytes: u64 = self.spilled.iter().map(|e| e.bytes as u64).sum();
        (host_bytes, active_tokens, cold_bytes)
    }

    fn spill_session_to_ssd(
        &mut self,
        sess: &mut NativeSession,
        last_used: u64,
        model: Option<&NativeModel>,
        protect_key: Option<&str>,
    ) {
        if self.ssd_store.is_none() {
            return;
        }
        let eff_pos = sess.pos.min(sess.cached_ids.len());
        if eff_pos < 4 {
            return;
        }
        let eff_ids: Vec<usize> = sess.cached_ids[..eff_pos].to_vec();
        // Avoid duplicating an identical prefix already on disk
        if self.spilled.iter().any(|e| e.cached_ids == eff_ids) {
            return;
        }
        // Lazy GPU->CPU sync ONLY when actually spilling to NVMe!
        if let Some(m) = model {
            if sess.gpu_kv_synced_pos > 0 {
                m.sync_gpu_kv_to_cpu(sess);
            }
        }
        let Some(ref st) = self.ssd_store else {
            return;
        };
        let blob = sess.kv.serialize_njkv1(&self.model_sig, &eff_ids, eff_pos);
        self.spill_seq += 1;
        let key = format!("kv_srv_{}_{:08x}.njkv1", self.model_sig, self.spill_seq);
        if st.put(&key, &blob).is_ok() {
            self.ssd_spills += 1;
            self.spilled.push(SpilledKvEntry {
                key,
                cached_ids: eff_ids,
                last_used,
                bytes: blob.len(),
            });
            while self.spilled.len() > MAX_SPILLED_KV_FILES {
                if let Some((ev_i, _)) = self
                    .spilled
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| protect_key.map_or(true, |pk| e.key != pk))
                    .min_by_key(|(_, e)| e.last_used)
                {
                    let old = self.spilled.remove(ev_i);
                    let _ = st.delete(&old.key);
                } else {
                    break;
                }
            }
        }
    }

    /// Select the optimal available slot index for `prompt_ids`:
    /// 1) Highest Longest-Common-Prefix (LCP) match (`>= min(len, 4)`):
    ///    - If extending (`best_lcp == slot.cached_ids.len()`), reuse in-place.
    ///    - If branching (`best_lcp < slot.cached_ids.len()`), FORK `0..best_lcp` into an empty slot
    ///      (or spill the LRU slot and fork into it) so the parent conversation's KV suffix stays intact!
    /// 2) Check NVMe `NJKV1` spilled sessions for a STRICTLY stronger LCP hit than RAM -> hot-reload.
    /// 3) Otherwise an empty unused available slot (`cached_ids.is_empty()`), returning `(idx, 0)`.
    /// 4) Otherwise spill the LRU slot to NVMe (if enabled) and reuse it, returning `(idx, 0)`.
    fn pick_available_slot(&mut self, prompt_ids: &[usize], model: Option<&NativeModel>) -> Option<(usize, usize)> {
        let eff_ids = if self.max_ctx > 1 && prompt_ids.len() >= self.max_ctx {
            &prompt_ids[prompt_ids.len() - (self.max_ctx - 1)..]
        } else {
            prompt_ids
        };
        let min_hit = eff_ids.len().min(4).max(1);
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = 0usize;
        let mut best_lu = 0u64;
        let mut best_cached_len = 0usize;
        let mut first_empty: Option<usize> = None;
        let mut lru_idx: Option<usize> = None;
        let mut min_lu = u64::MAX;

        for (i, slot) in self.slots.iter().enumerate() {
            let Some(ref sess) = slot.session else {
                continue; // currently checked out by another active request
            };
            if sess.cached_ids.is_empty() && first_empty.is_none() {
                first_empty = Some(i);
            }
            if slot.last_used < min_lu {
                min_lu = slot.last_used;
                lru_idx = Some(i);
            }
            let max_l = sess.cached_ids.len().min(sess.pos).min(eff_ids.len());
            let mut lcp = 0usize;
            while lcp < max_l && sess.cached_ids[lcp] == eff_ids[lcp] {
                lcp += 1;
            }
            // Prefer exact extension over same-LCP branching, then most-recently-used
            let is_ext = lcp == sess.cached_ids.len();
            let best_is_ext = best_lcp == best_cached_len && best_idx.is_some();
            if lcp > best_lcp
                || (lcp == best_lcp && lcp > 0 && is_ext && !best_is_ext)
                || (lcp == best_lcp && lcp > 0 && is_ext == best_is_ext && slot.last_used > best_lu)
            {
                best_lcp = lcp;
                best_idx = Some(i);
                best_lu = slot.last_used;
                best_cached_len = sess.cached_ids.len();
            }
        }

        // Check NVMe spilled entries for a STRICTLY stronger LCP hit than RAM
        let mut best_ssd: Option<(String, usize, bool)> = None;
        if !eff_ids.is_empty() && self.ssd_store.is_some() {
            let mut ssd_lcp = best_lcp;
            let mut ssd_lu = 0u64;
            for ent in &self.spilled {
                let max_l = ent.cached_ids.len().min(eff_ids.len());
                let mut lcp = 0usize;
                while lcp < max_l && ent.cached_ids[lcp] == eff_ids[lcp] {
                    lcp += 1;
                }
                if lcp >= min_hit
                    && lcp > best_lcp
                    && (lcp > ssd_lcp || (lcp == ssd_lcp && ent.last_used > ssd_lu))
                {
                    ssd_lcp = lcp;
                    ssd_lu = ent.last_used;
                    best_ssd = Some((ent.key.clone(), lcp, lcp < ent.cached_ids.len()));
                }
            }
        }

        // Hot-reload from NVMe BEFORE spilling old slot (protects reload_key from self-eviction & index shift!)
        if let Some((reload_key, ssd_lcp, is_branch_ssd)) = best_ssd {
            if let Some(target_idx) = first_empty.or(lru_idx) {
                if let Some(blob) = self.ssd_store.as_ref().and_then(|st| st.get(&reload_key).ok()) {
                    let is_non_empty = self.slots[target_idx]
                        .session
                        .as_ref()
                        .map(|s| !s.cached_ids.is_empty())
                        .unwrap_or(false);
                    if is_non_empty {
                        let old_lu = self.slots[target_idx].last_used;
                        let mut old_sess = self.slots[target_idx].session.take().unwrap();
                        self.spill_session_to_ssd(&mut old_sess, old_lu, model, Some(&reload_key));
                        self.slots[target_idx].session = Some(old_sess);
                    }
                    let mut restored = false;
                    if let Some(ref mut target_sess) = self.slots[target_idx].session {
                        if let Some((ids, n_tok)) = target_sess.kv.deserialize_njkv1(&self.model_sig, &blob) {
                            target_sess.pos = n_tok;
                            target_sess.cached_ids = ids;
                            target_sess.gpu_kv_synced_pos = 0;
                            restored = true;
                        }
                    }
                    if restored {
                        self.clock += 1;
                        if is_branch_ssd {
                            // Branching reload from SSD: preserve parent suffix on disk and bump LRU!
                            if let Some(ent) = self.spilled.iter_mut().find(|e| e.key == reload_key) {
                                ent.last_used = self.clock;
                            }
                        } else {
                            // Exact/extension reload: move from SSD back into RAM
                            if let Some(pos_i) = self.spilled.iter().position(|e| e.key == reload_key) {
                                self.spilled.remove(pos_i);
                            }
                            if let Some(ref st) = self.ssd_store {
                                let _ = st.delete(&reload_key);
                            }
                        }
                        self.total_requests += 1;
                        self.prefix_hits += 1;
                        self.ssd_reloads += 1;
                        self.slots[target_idx].ngram_pool.reset();
                        self.slots[target_idx].hits += 1;
                        self.slots[target_idx].last_used = self.clock;
                        return Some((target_idx, ssd_lcp));
                    }
                }
                // Corrupt or missing SSD blob: prune from index and remove bad file
                if let Some(pos_i) = self.spilled.iter().position(|e| e.key == reload_key) {
                    self.spilled.remove(pos_i);
                }
                if let Some(ref st) = self.ssd_store {
                    let _ = st.delete(&reload_key);
                }
            }
        }

        if let Some(idx) = best_idx {
            if !eff_ids.is_empty() && best_lcp >= min_hit {
                // Zero-Destruction Prefix-Forking: if prompt branches mid-slot, copy 0..best_lcp into an
                // empty slot (or spill LRU != idx and fork into it) so the parent's KV suffix stays intact!
                if best_lcp < best_cached_len {
                    let mut fork_target = first_empty.filter(|&e| e != idx);
                    if fork_target.is_none() {
                        if let Some(li) = lru_idx.filter(|&l| l != idx) {
                            let old_lu = self.slots[li].last_used;
                            if let Some(mut old_sess) = self.slots[li].session.take() {
                                self.spill_session_to_ssd(&mut old_sess, old_lu, model, None);
                                self.slots[li].session = Some(old_sess);
                            }
                            fork_target = Some(li);
                        } else {
                            // Single-slot fallback: spill parent to NVMe before truncating in-place
                            let old_lu = self.slots[idx].last_used;
                            if let Some(mut old_sess) = self.slots[idx].session.take() {
                                self.spill_session_to_ssd(&mut old_sess, old_lu, model, None);
                                self.slots[idx].session = Some(old_sess);
                            }
                        }
                    }
                    if let Some(dst_idx) = fork_target {
                        // Lazy GPU->CPU sync on source slot right before prefix copy!
                        if let Some(m) = model {
                            if let Some(ref mut src_s) = self.slots[idx].session {
                                if src_s.gpu_kv_synced_pos > 0 {
                                    m.sync_gpu_kv_to_cpu(src_s);
                                }
                            }
                        }
                        let (src_kv_ok, prefix_ids) = {
                            let src = self.slots[idx].session.as_ref().unwrap();
                            let ok = src.pos >= best_lcp;
                            let pids = src.cached_ids[..best_lcp].to_vec();
                            (ok, pids)
                        };
                        if src_kv_ok {
                            let (src_slot, dst_slot) = if idx < dst_idx {
                                let (left, right) = self.slots.split_at_mut(dst_idx);
                                (&left[idx], &mut right[0])
                            } else {
                                let (left, right) = self.slots.split_at_mut(idx);
                                (&right[0], &mut left[dst_idx])
                            };
                            if let (Some(ref src), Some(ref mut dst)) = (&src_slot.session, &mut dst_slot.session) {
                                if dst.kv.copy_prefix_from(&src.kv, best_lcp) {
                                    dst.pos = best_lcp;
                                    dst.cached_ids = prefix_ids.clone();
                                    dst.gpu_kv_synced_pos = 0;
                                    dst_slot.ngram_pool.reset();
                                    if prefix_ids.len() > 4 {
                                        dst_slot.ngram_pool.ingest_span(&prefix_ids);
                                        dst_slot.ngram_pool.record_round(0, 0);
                                    }
                                    self.clock += 1;
                                    self.total_requests += 1;
                                    self.prefix_hits += 1;
                                    self.prefix_forks += 1;
                                    self.slots[dst_idx].hits += 1;
                                    self.slots[dst_idx].last_used = self.clock;
                                    return Some((dst_idx, best_lcp));
                                }
                            }
                        }
                    }
                }
                self.clock += 1;
                self.total_requests += 1;
                self.prefix_hits += 1;
                self.slots[idx].hits += 1;
                self.slots[idx].last_used = self.clock;
                return Some((idx, best_lcp));
            }
        }
        if let Some(empty_idx) = first_empty {
            self.clock += 1;
            self.total_requests += 1;
            self.slots[empty_idx].ngram_pool.reset();
            self.slots[empty_idx].last_used = self.clock;
            return Some((empty_idx, 0));
        }
        if let Some(idx) = lru_idx {
            // Spill LRU slot to NVMe before eviction so future turns can hot-reload it!
            let old_lu = self.slots[idx].last_used;
            if let Some(mut old_sess) = self.slots[idx].session.take() {
                self.spill_session_to_ssd(&mut old_sess, old_lu, model, None);
                self.slots[idx].session = Some(old_sess);
            }
            self.clock += 1;
            self.total_requests += 1;
            self.slots[idx].ngram_pool.reset();
            self.slots[idx].last_used = self.clock;
            return Some((idx, 0));
        }
        None
    }

    pub fn select_slot(&mut self, prompt_ids: &[usize]) -> (usize, usize) {
        self.pick_available_slot(prompt_ids, None).unwrap_or((0, 0))
    }

    pub fn slot_mut(&mut self, idx: usize) -> &mut NativeSession {
        self.slots[idx]
            .session
            .as_mut()
            .expect("session slot checked out")
    }

    fn take_slot(&mut self, prompt_ids: &[usize], model: Option<&NativeModel>) -> Option<(usize, NativeSession)> {
        let (idx, lcp) = self.pick_available_slot(prompt_ids, model)?;
        if lcp == 0 {
            self.slots[idx].ngram_pool.reset();
        }
        self.warm_ngram_slot(idx, prompt_ids);
        let sess = self.slots[idx].session.take()?;
        self.slots[idx].last_pos = sess.pos;
        self.slots[idx].last_cached_len = sess.cached_ids.len();
        self.slots[idx].last_kv_bytes = sess.kv.byte_size();
        Some((idx, sess))
    }

    fn return_slot(&mut self, idx: usize, sess: NativeSession) {
        if let Some(slot) = self.slots.get_mut(idx) {
            if sess.cached_ids.len() > 4 {
                slot.ngram_pool.ingest_span(&sess.cached_ids);
                slot.ngram_pool.record_round(0, 0);
            }
            slot.last_pos = sess.pos;
            slot.last_cached_len = sess.cached_ids.len();
            slot.last_kv_bytes = sess.kv.byte_size();
            slot.session = Some(sess);
        }
        let (host_b, active_toks, cold_b) = self.kv_memory_snapshot();
        let tel = gpu_probe::global_telemetry();
        tel.set_ngram_cache_bytes(self.ngram_cache_bytes() as u64);
        tel.update_kv_cache(0, host_b, cold_b, active_toks);
    }

    pub fn status_json(&self) -> String {
        let mut items = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            let (in_use, pos, cached_len) = match &s.session {
                Some(sess) => (false, sess.pos, sess.cached_ids.len()),
                None => (true, s.last_pos, s.last_cached_len),
            };
            items.push(format!(
                "{{\"slot\":{},\"in_use\":{},\"pos\":{},\"cached_tokens\":{},\"last_used\":{},\"hits\":{}}}",
                s.id, in_use, pos, cached_len, s.last_used, s.hits
            ));
        }
        let hit_pct = if self.total_requests > 0 {
            (self.prefix_hits as f64) * 100.0 / (self.total_requests as f64)
        } else {
            0.0
        };
        let ssd_bytes: usize = self.spilled.iter().map(|e| e.bytes).sum();
        format!(
            "{{\"slot_count\":{},\"total_requests\":{},\"prefix_hits\":{},\"prefix_forks\":{},\"ssd_spills\":{},\"ssd_reloads\":{},\"ssd_spilled_slots\":{},\"ssd_spilled_bytes\":{},\"ngram_cache_bytes\":{},\"ngram_used\":{},\"hit_rate_pct\":{:.1},\"slots\":[{}]}}",
            self.slots.len(),
            self.total_requests,
            self.prefix_hits,
            self.prefix_forks,
            self.ssd_spills,
            self.ssd_reloads,
            self.spilled.len(),
            ssd_bytes,
            self.ngram_cache_bytes(),
            self.ngram_used(),
            hit_pct,
            items.join(",")
        )
    }
}

/// RAII checkout guard: guarantees a checked-out `NativeSession` is ALWAYS returned to `SessionPool`
/// (even on early return, broken pipe, or panic) without holding the pool Mutex during inference!
struct SlotLease {
    state: Arc<OpenAiServerState>,
    slot_idx: usize,
    session: Option<NativeSession>,
}

impl SlotLease {
    fn acquire(state: &Arc<OpenAiServerState>, prompt_ids: &[usize]) -> Option<Self> {
        let mut pool = state.pool.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some((slot_idx, sess)) = pool.take_slot(prompt_ids, Some(&state.model)) {
                return Some(Self {
                    state: Arc::clone(state),
                    slot_idx,
                    session: Some(sess),
                });
            }
            if state.shutdown.load(Ordering::Relaxed) {
                return None;
            }
            let (guard, _) = state
                .pool_cv
                .wait_timeout(pool, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner());
            pool = guard;
        }
    }

    fn session_mut(&mut self) -> &mut NativeSession {
        self.session.as_mut().expect("active slot lease")
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if let Some(sess) = self.session.take() {
            // GPU->CPU KV sync is performed lazily ONLY on Prefix-Fork / NVMe spill (zero syncs on normal requests!).
            let mut pool = self.state.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.return_slot(self.slot_idx, sess);
            self.state.pool_cv.notify_one();
        }
    }
}

// ============================================================================
// OpenAI-Compatible Local Inference Server (`--serve`)
// ============================================================================
#[derive(Clone, Debug)]
pub struct ServeConfig {
    pub model_path: PathBuf,
    pub bind_addr: String,
    pub port: u16,
    pub kv_quant: KvQuant,
    pub api_key: Option<String>,
    pub cors_origin: String,
    pub use_gpu: bool,
    pub gpu_reserve_mb: usize,
    pub pool_slots: usize,
    pub ssd_cache_dir: Option<PathBuf>,
    pub loras: Vec<(PathBuf, f32)>,
}

/// Continuous Batching Scheduler & Telemetry Tracker for concurrent multi-request serving.
#[derive(Default)]
pub struct BatchStats {
    pub total_batches: AtomicU64,
    pub total_requests: AtomicU64,
    pub total_tokens: AtomicU64,
    pub in_flight: AtomicUsize,
    pub max_batch_size: AtomicUsize,
}

impl BatchStats {
    pub fn enter_request(&self) -> usize {
        gpu_probe::global_telemetry().request_started();
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        let mut prev = self.max_batch_size.load(Ordering::Relaxed);
        while cur > prev {
            match self.max_batch_size.compare_exchange_weak(
                prev,
                cur,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(p) => prev = p,
            }
        }
        cur
    }

    pub fn leave_request(&self, gen_tokens: usize) {
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_batches.fetch_add(1, Ordering::Relaxed);
        self.total_tokens.fetch_add(gen_tokens as u64, Ordering::Relaxed);
        gpu_probe::global_telemetry().request_finished();
    }

    pub fn to_json(&self) -> String {
        let reqs = self.total_requests.load(Ordering::Relaxed);
        let batches = self.total_batches.load(Ordering::Relaxed);
        let toks = self.total_tokens.load(Ordering::Relaxed);
        let inf = self.in_flight.load(Ordering::Relaxed);
        let max_b = self.max_batch_size.load(Ordering::Relaxed);
        format!(
            "{{\"in_flight\":{},\"total_requests\":{},\"total_batches\":{},\"total_tokens\":{},\"max_concurrent_batch\":{}}}",
            inf, reqs, batches, toks, max_b
        )
    }
}

/// Execute a batch of independent prompts in parallel across `SessionPool` slots (true continuous batching).
pub fn run_continuous_batch(
    model: &Arc<NativeModel>,
    kv_quant: KvQuant,
    prompts: &[String],
    max_tokens: usize,
    sample: &SampleParams,
) -> Vec<(String, usize)> {
    let n = prompts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut results = vec![(String::new(), 0usize); n];
    // Run up to 4 concurrent sessions in parallel threads sharing the zero-copy mmap model
    let workers = n.min(4);
    let next_idx = AtomicUsize::new(0);
    let out_mtx = Mutex::new(&mut results);
    thread::scope(|s| {
        for _ in 0..workers {
            let m = Arc::clone(model);
            let ni = &next_idx;
            let om = &out_mtx;
            s.spawn(move || {
                let mut sess = NativeSession::new(&m, kv_quant);
                loop {
                    let i = ni.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sess.reset();
                        let ids = m.format_prompt(&prompts[i]);
                        let (txt, _, st) = m.generate_with_session(&mut sess, &ids, max_tokens, sample, |_| true);
                        (txt, st.gen_tokens)
                    }));
                    let entry = res.unwrap_or_else(|_| (String::new(), 0));
                    let mut guard = om.lock().unwrap_or_else(|e| e.into_inner());
                    guard[i] = entry;
                }
            });
        }
    });
    results
}

struct BatchGuard<'a> {
    batch: &'a BatchStats,
    tokens: usize,
    done: bool,
}

impl<'a> BatchGuard<'a> {
    fn new(batch: &'a BatchStats) -> Self {
        let _ = batch.enter_request();
        Self {
            batch,
            tokens: 0,
            done: false,
        }
    }

    fn finish(mut self, tokens: usize) {
        self.tokens = tokens;
        self.done = true;
        self.batch.leave_request(tokens);
    }
}

impl<'a> Drop for BatchGuard<'a> {
    fn drop(&mut self) {
        if !self.done {
            self.batch.leave_request(self.tokens);
        }
    }
}

pub struct OpenAiServerState {
    pub model: Arc<NativeModel>,
    pub pool: Mutex<SessionPool>,
    pub pool_cv: Condvar,
    pub batch: BatchStats,
    pub api_key: Option<String>,
    pub cors_origin: String,
    pub kv_quant: KvQuant,
    pub gpu_name: String,
    pub loras: Vec<(Arc<crate::native_lora::LoraAdapter>, f32)>,
    pub req_seq: AtomicU64,
    pub active_conns: AtomicUsize,
    pub shutdown: AtomicBool,
}

struct ConnGuard(Arc<OpenAiServerState>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.active_conns.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct RunningOpenAiServer {
    pub port: u16,
    pub state: Arc<OpenAiServerState>,
    pub handle: thread::JoinHandle<()>,
}

/// Returns true if `addr` is a local loopback interface (`127.0.0.0/8`, `localhost`, `::1`, `[::1]`, etc.).
pub fn is_loopback_bind(addr: &str) -> bool {
    let a = addr.trim();
    if a.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbr = a.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(a);
    unbr.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

#[cfg(windows)]
fn poll_listener_readable(listener: &TcpListener, timeout_ms: i32) -> i32 {
    use std::os::windows::io::AsRawSocket;
    #[repr(C)]
    struct WsaPollFd {
        fd: usize,
        events: i16,
        revents: i16,
    }
    const POLLRDNORM: i16 = 0x0100;
    #[link(name = "ws2_32")]
    extern "system" {
        fn WSAPoll(fd_array: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
    }
    let mut pfd = WsaPollFd {
        fd: listener.as_raw_socket() as usize,
        events: POLLRDNORM,
        revents: 0,
    };
    unsafe { WSAPoll(&mut pfd, 1, timeout_ms) }
}

#[cfg(unix)]
fn poll_listener_readable(listener: &TcpListener, timeout_ms: i32) -> i32 {
    use std::os::unix::io::AsRawFd;
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    type NfdsT = u32;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "freebsd")))]
    type NfdsT = usize;
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: NfdsT, timeout: i32) -> i32;
    }
    let mut pfd = PollFd {
        fd: listener.as_raw_fd(),
        events: POLLIN,
        revents: 0,
    };
    unsafe { poll(&mut pfd, 1, timeout_ms) }
}

/// Start an embeddable OpenAI-compatible HTTP/SSE server on a background thread (returns bound port).
pub fn spawn_openai_server(cfg: ServeConfig) -> Result<RunningOpenAiServer, String> {
    if cfg.cors_origin.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err("Invalid cors_origin header value (contains CR/LF/NUL)".to_string());
    }
    if !is_loopback_bind(&cfg.bind_addr) && cfg.api_key.as_deref().unwrap_or("").is_empty() {
        return Err(format!(
            "Refusing to expose OpenAI API on non-loopback address '{}' without --api-key (bind 127.0.0.1 or set --api-key)",
            cfg.bind_addr
        ));
    }
    let t0 = std::time::Instant::now();
    let model = Arc::new(NativeModel::load_gguf(&cfg.model_path)?);
    if cfg.use_gpu {
        let reserve = if cfg.gpu_reserve_mb > 0 { cfg.gpu_reserve_mb } else { 512 };
        if let Err(e) = model.enable_cuda(reserve) {
            supervisor::log_warn("cuda", format!("Server CUDA offload unavailable: {}", e));
        }
    }
    let mut loaded_loras: Vec<(Arc<crate::native_lora::LoraAdapter>, f32)> = Vec::new();
    for (lp, sc) in &cfg.loras {
        if !sc.is_finite() {
            return Err(format!("Invalid non-finite LoRA scale for {}", lp.display()));
        }
        let ad = Arc::new(crate::native_lora::LoraAdapter::load_from_file(lp)?);
        let _ = model.validate_lora(&ad)?;
        loaded_loras.push((ad, *sc));
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_slots = if cfg.pool_slots > 0 { cfg.pool_slots.clamp(1, 16) } else { 4 };
    let pool = SessionPool::with_ssd_dir_and_loras(&model, cfg.kv_quant, n_slots, cfg.ssd_cache_dir, &loaded_loras);
    let bind_str = if cfg.bind_addr.contains(':') && !cfg.bind_addr.starts_with('[') {
        format!("[{}]:{}", cfg.bind_addr, cfg.port)
    } else {
        format!("{}:{}", cfg.bind_addr, cfg.port)
    };
    let listener = TcpListener::bind(&bind_str).map_err(|e| format!("Bind {} failed: {}", bind_str, e))?;
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(cfg.port);
    let _ = listener.set_nonblocking(true);

    supervisor::log_info(
        "openai",
        format!(
            "Serving {} on http://{}:{} (kv={}, slots={}, loras={}, loaded in {:.1} ms)",
            model.name, cfg.bind_addr, port, cfg.kv_quant.as_str(), n_slots, loaded_loras.len(), load_ms
        ),
    );

    let tel = gpu_probe::global_telemetry();
    tel.set_server_port(port);
    tel.set_model_info(&model.name, &model.arch, model.is_moe, model.ctx as u32);
    tel.set_kv_format(cfg.kv_quant.as_str());
    tel.set_spec_method("ngram-mod");
    tel.set_ngram_cache_bytes(pool.ngram_cache_bytes() as u64);
    let (host_kv_b, active_toks, cold_kv_b) = pool.kv_memory_snapshot();
    let gpu_kv_b = model
        .cuda_status()
        .map(|(_, _, kv_mb)| (kv_mb as u64).saturating_mul(1024 * 1024))
        .unwrap_or(0);
    tel.update_kv_cache(gpu_kv_b, host_kv_b, cold_kv_b, active_toks);

    let gpu_name = gpu_probe::probe_gpu().name;
    let state = Arc::new(OpenAiServerState {
        model,
        pool: Mutex::new(pool),
        pool_cv: Condvar::new(),
        batch: BatchStats::default(),
        api_key: cfg.api_key,
        cors_origin: cfg.cors_origin,
        kv_quant: cfg.kv_quant,
        gpu_name,
        loras: loaded_loras,
        req_seq: AtomicU64::new(1),
        active_conns: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
    });

    let st_bg = Arc::clone(&state);
    let handle = thread::spawn(move || {
        let _endpoint_guard = gpu_probe::EndpointRegistryGuard::register(port).ok();
        while !st_bg.shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let prev = st_bg.active_conns.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONCURRENT_CONNS {
                        st_bg.active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let mut w = BufWriter::new(stream);
                        let _ = write_http_json(
                            &mut w,
                            "503 Service Unavailable",
                            &st_bg.cors_origin,
                            "{\"error\":{\"message\":\"Too many concurrent connections\"}}",
                        );
                        continue;
                    }
                    let s = Arc::clone(&st_bg);
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
                    if thread::Builder::new()
                        .name("nano-openai-conn".to_string())
                        .spawn(move || {
                            let _guard = ConnGuard(Arc::clone(&s));
                            let _ = handle_openai_conn(stream, s);
                        })
                        .is_err()
                    {
                        st_bg.active_conns.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if poll_listener_readable(&listener, 50) < 0 {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
                Err(_) => thread::sleep(Duration::from_millis(16)),
            }
        }
    });

    Ok(RunningOpenAiServer { port, state, handle })
}

fn check_api_key(headers: &HashMap<String, String>, expected: &Option<String>) -> bool {
    let Some(ref exp) = expected else {
        return true;
    };
    if exp.is_empty() {
        return true;
    }
    if let Some(auth) = headers.get("authorization") {
        let a = auth.trim();
        let tok = if a.len() >= 7 && a[..7].eq_ignore_ascii_case("bearer ") {
            a[7..].trim()
        } else {
            a
        };
        if supervisor::constant_time_eq(tok.as_bytes(), exp.as_bytes()) {
            return true;
        }
    }
    if let Some(tok) = headers.get("x-api-key") {
        if supervisor::constant_time_eq(tok.trim().as_bytes(), exp.as_bytes()) {
            return true;
        }
    }
    false
}

fn read_line_bounded<R: BufRead>(reader: &mut R, max_len: usize) -> io::Result<Option<String>> {
    let mut buf = Vec::with_capacity(256);
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        let rem = max_len.saturating_sub(buf.len());
        let scan = &avail[..avail.len().min(rem)];
        if let Some(pos) = scan.iter().position(|&b| b == b'\n') {
            buf.extend_from_slice(&scan[..=pos]);
            reader.consume(pos + 1);
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        let take = scan.len();
        buf.extend_from_slice(scan);
        reader.consume(take);
        if buf.len() >= max_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "header line too long"));
        }
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(line) = read_line_bounded(reader, 1024)? else {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunk size"));
        };
        let sz_str = line.split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(sz_str, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if sz == 0 {
            // Drain trailer lines until blank line
            for _ in 0..16 {
                let Some(tl) = read_line_bounded(reader, 1024)? else {
                    break;
                };
                if tl.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(sz) > max_bytes {
            return Err(io::Error::new(io::ErrorKind::FileTooLarge, "chunked body too large"));
        }
        let start = out.len();
        out.resize(start + sz, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

fn write_http_json(
    w: &mut BufWriter<TcpStream>,
    status: &str,
    cors: &str,
    body: &str,
) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-API-Key\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        cors,
        body
    )?;
    w.flush()
}

fn read_line_bounded_deadline(
    reader: &mut BufReader<TcpStream>,
    max_len: usize,
    deadline: std::time::Instant,
) -> io::Result<Option<String>> {
    let mut out = Vec::with_capacity(256);
    loop {
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "header deadline exceeded"));
        }
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return if out.is_empty() {
                Ok(None)
            } else {
                Ok(Some(String::from_utf8_lossy(&out).into_owned()))
            };
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if out.len() + take > max_len {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
            }
            out.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(Some(String::from_utf8_lossy(&out).into_owned()));
        }
        let avail = buf.len();
        if out.len() + avail > max_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
        }
        out.extend_from_slice(buf);
        reader.consume(avail);
    }
}

fn handle_openai_conn(stream: TcpStream, state: Arc<OpenAiServerState>) -> io::Result<()> {
    let mut writer = BufWriter::with_capacity(32768, stream.try_clone()?);
    let mut reader = BufReader::with_capacity(32768, stream);
    let hdr_deadline = std::time::Instant::now() + Duration::from_secs(10);

    let Some(req_line) = (match read_line_bounded_deadline(&mut reader, MAX_HTTP_HEADER_LINE, hdr_deadline) {
        Ok(v) => v,
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            return write_http_json(
                &mut writer,
                "414 URI Too Long",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Request line too long\"}}",
            );
        }
        Err(e) if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock => {
            return write_http_json(
                &mut writer,
                "408 Request Timeout",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Request header read deadline exceeded (Slowloris guard)\"}}",
            );
        }
        Err(_) => return Ok(()),
    }) else {
        return Ok(());
    };
    let mut parts = req_line.trim().split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let path = target.split('?').next().unwrap_or("/");

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut cl_conflict = false;
    let mut header_count = 0usize;
    loop {
        let line = match read_line_bounded_deadline(&mut reader, MAX_HTTP_HEADER_LINE, hdr_deadline) {
            Ok(Some(l)) => l,
            Ok(None) => break,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                return write_http_json(
                    &mut writer,
                    "431 Request Header Fields Too Large",
                    &state.cors_origin,
                    "{\"error\":{\"message\":\"Header line exceeds limit\"}}",
                );
            }
            Err(e) if e.kind() == io::ErrorKind::TimedOut || e.kind() == io::ErrorKind::WouldBlock => {
                return write_http_json(
                    &mut writer,
                    "408 Request Timeout",
                    &state.cors_origin,
                    "{\"error\":{\"message\":\"Request header read deadline exceeded (Slowloris guard)\"}}",
                );
            }
            Err(_) => return Ok(()),
        };
        let lt = line.trim_end_matches(&['\r', '\n'][..]);
        if lt.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            return write_http_json(
                &mut writer,
                "431 Request Header Fields Too Large",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Too many headers\"}}",
            );
        }
        if let Some((k, v)) = lt.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if kl == "content-length" {
                if let Some(prev) = headers.get(&kl) {
                    if prev != &val {
                        cl_conflict = true;
                    }
                }
            }
            headers.insert(kl, val);
        }
    }
    // Restore standard body read timeout now that headers completed within the Slowloris deadline
    let _ = reader.get_ref().set_read_timeout(Some(Duration::from_secs(30)));

    if method == "OPTIONS" {
        write!(
            writer,
            "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-API-Key\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            state.cors_origin
        )?;
        return writer.flush();
    }

    // Health endpoint (always accessible for supervisor/load-balancer readiness probes, before body read)
    if method == "GET" && (path == "/health" || path == "/v1/health") {
        let caps = simd::detect_cpu();
        let cuda_pinned_mb = state.model.cuda_status().map(|(_, p, _)| p).unwrap_or(0);
        let j = format!(
            "{{\"ok\":true,\"service\":\"nanojsllm-native\",\"version\":{},\"model\":{},\"arch\":{},\"layers\":{},\"dim\":{},\"ctx\":{},\"kv_quant\":{},\"isa\":{},\"threads\":{},\"rss_mb\":{:.1},\"gpu\":{},\"cuda_pinned_mb\":{}}}",
            json_escape(env!("CARGO_PKG_VERSION")),
            json_escape(&state.model.name),
            json_escape(&state.model.arch),
            state.model.layers,
            state.model.dim,
            state.model.ctx,
            json_escape(state.kv_quant.as_str()),
            json_escape(caps.isa),
            caps.threads,
            finite_f64(supervisor::process_rss_mb()),
            json_escape(&state.gpu_name),
            cuda_pinned_mb
        );
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &j);
    }

    // Authenticate BEFORE allocating or reading request body!
    if !check_api_key(&headers, &state.api_key) {
        return write_http_json(
            &mut writer,
            "401 Unauthorized",
            &state.cors_origin,
            "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}",
        );
    }

    if cl_conflict {
        return write_http_json(
            &mut writer,
            "400 Bad Request",
            &state.cors_origin,
            "{\"error\":{\"message\":\"Conflicting Content-Length headers\"}}",
        );
    }

    let has_te = headers.contains_key("transfer-encoding");
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    if (has_te && !is_chunked) || (has_te && headers.contains_key("content-length")) {
        return write_http_json(
            &mut writer,
            "400 Bad Request",
            &state.cors_origin,
            "{\"error\":{\"message\":\"Conflicting or unsupported Transfer-Encoding / Content-Length headers\"}}",
        );
    }
    let body_bytes = if is_chunked {
        match read_chunked_body(&mut reader, MAX_HTTP_BODY_BYTES) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::FileTooLarge => {
                return write_http_json(
                    &mut writer,
                    "413 Payload Too Large",
                    &state.cors_origin,
                    "{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\"}}",
                );
            }
            Err(_) => {
                return write_http_json(
                    &mut writer,
                    "400 Bad Request",
                    &state.cors_origin,
                    "{\"error\":{\"message\":\"Malformed chunked request body\"}}",
                );
            }
        }
    } else if let Some(cl_raw) = headers.get("content-length") {
        let Ok(content_len) = cl_raw.parse::<usize>() else {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Invalid Content-Length header\"}}",
            );
        };
        if content_len > MAX_HTTP_BODY_BYTES {
            return write_http_json(
                &mut writer,
                "413 Payload Too Large",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\"}}",
            );
        }
        let mut b = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut b)?;
        }
        b
    } else {
        Vec::new()
    };
    let body = String::from_utf8_lossy(&body_bytes);

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if method == "GET" && path == "/v1/models" {
        let j = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"nanojsllm-native\",\"architecture\":{},\"context_length\":{}}}]}}",
            json_escape(&state.model.name),
            created,
            json_escape(&state.model.arch),
            state.model.ctx
        );
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &j);
    }

    if method == "GET" && path == "/v1/sessions" {
        let pool = state.pool.lock().unwrap_or_else(|e| e.into_inner());
        let j = pool.status_json();
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &j);
    }

    if method == "GET" && path == "/v1/batch/stats" {
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &state.batch.to_json());
    }

    if method == "GET" && (path == "/v1/telemetry" || path == "/betelgeuse/telemetry") {
        let j = gpu_probe::global_telemetry().to_betelgeuse_json();
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &j);
    }

    if method == "POST" && path == "/mcp" {
        let pool_json = {
            let pool = state.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.status_json()
        };
        let mut pooled_gen = |prompt: &str, max_tok: usize, temp: f32| -> Result<String, String> {
            let ids = state.model.format_prompt(prompt);
            let bg = BatchGuard::new(&state.batch);
            let Some(mut lease) = SlotLease::acquire(&state, &ids) else {
                return Err("Server shutting down".to_string());
            };
            let mut sp = SampleParams::default();
            sp.temperature = temp;
            let sess = lease.session_mut();
            let (txt, _, st) = state.model.generate_with_session(sess, &ids, max_tok, &sp, |_| true);
            drop(lease);
            bg.finish(st.gen_tokens);
            let fin_reason = if st.gen_tokens >= max_tok { "length" } else { "stop" };
            record_completion_telemetry(&state, &st, fin_reason);
            Ok(txt)
        };
        match crate::mcp::handle_mcp_jsonrpc_with_gen(
            &body,
            Some(&state.model),
            None,
            Some(&pool_json),
            Some(&mut pooled_gen),
        ) {
            Ok(Some(resp)) => return write_http_json(&mut writer, "200 OK", &state.cors_origin, &resp),
            Ok(None) => return write_http_json(&mut writer, "202 Accepted", &state.cors_origin, ""),
            Err(e) => {
                let err = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":{}}}}}",
                    json_escape(&e)
                );
                return write_http_json(&mut writer, "400 Bad Request", &state.cors_origin, &err);
            }
        }
    }

    if method == "GET" && path == "/v1/loras" {
        let items: Vec<String> = state
            .loras
            .iter()
            .map(|(a, sc)| {
                format!(
                    "{{\"name\":{},\"rank\":{},\"alpha\":{},\"scale\":{},\"rslora\":{},\"dora\":{},\"modules\":{}}}",
                    json_escape(&a.name),
                    a.rank,
                    finite_f64(a.alpha as f64),
                    finite_f64(*sc as f64),
                    a.rslora,
                    a.is_dora,
                    a.modules.len()
                )
            })
            .collect();
        let j = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &j);
    }

    if method == "POST" && path == "/v1/preflight" {
        let Some(p) = json_str(&body, "path") else {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Missing path\"}}",
            );
        };
        if let Err(reason) = crate::mcp::validate_model_inspect_path(&p) {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                &state.cors_origin,
                &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&reason)),
            );
        }
        let rep = gguf_preflight::inspect_model(Path::new(&p));
        return write_http_json(&mut writer, "200 OK", &state.cors_origin, &preflight_to_json(&rep));
    }

    if method == "POST" && path == "/v1/chat/completions" {
        let keys = index_top_level_keys(&body);
        let mut chat_req = parse_chat_completion_request_with_keys(&body, &keys);
        if chat_req.messages.is_empty() {
            return write_http_json(
                &mut writer,
                "400 Bad Request",
                &state.cors_origin,
                "{\"error\":{\"message\":\"messages array is empty\"}}",
            );
        }
        let max_tokens = chat_req.max_tokens;
        let stream_mode = chat_req.stream;
        let sample = chat_req.sample.clone();
        let grammar_opt = match keys
            .get("response_format")
            .map(|&o| parse_response_format_at(&body, o))
            .transpose()
            .map(|o| o.flatten())
        {
            Ok(g) => g,
            Err(e) => {
                return write_http_json(
                    &mut writer,
                    "400 Bad Request",
                    &state.cors_origin,
                    &format!("{{\"error\":{{\"message\":{}}}}}", json_escape(&e)),
                );
            }
        };
        let tool_choice = keys.get("tool_choice").and_then(|&o| {
            if let Some(s) = json_str_at(&body, o) {
                Some(s)
            } else if let Some(obj) = crate::mcp::extract_json_raw_value_at(&body, o) {
                // Support OpenAI object tool_choice: {"type":"function","function":{"name":"..."}}
                if let Some(fn_obj) = crate::mcp::extract_json_raw_value(&obj, "function") {
                    crate::mcp::extract_json_raw_value(&fn_obj, "name")
                        .and_then(|raw| parse_json_str_at(&raw, 0).map(|(n, _)| n))
                } else {
                    None
                }
            } else {
                None
            }
        });
        let has_tools = if tool_choice.as_deref() == Some("none") {
            false
        } else if let Some(tools_raw) = keys
            .get("tools")
            .and_then(|&o| crate::mcp::extract_json_raw_value_at(&body, o))
        {
            let inner = tools_raw
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .map(|s| s.trim())
                .unwrap_or("");
            if !inner.is_empty() {
                crate::mcp::inject_tools_prompt(&mut chat_req.messages, &tools_raw, tool_choice.as_deref());
                true
            } else {
                false
            }
        } else {
            false
        };
        let eff_reasoning_effort = if chat_req.is_reasoning_disabled() {
            Some("none")
        } else {
            chat_req.reasoning_effort.as_deref()
        };
        let reasoning_guard_opt = if !chat_req.is_reasoning_disabled() {
            chat_req
                .reasoning_budget
                .and_then(|b| build_reasoning_budget_guard(&state.model, b))
        } else {
            None
        };
        let mut composite = CompositeConstraint {
            grammar: grammar_opt,
            reasoning: reasoning_guard_opt,
        };
        let req_id = format!("chatcmpl-nano-{}", state.req_seq.fetch_add(1, Ordering::Relaxed));
        let ids = format_chat_with_reasoning(
            &state.model,
            &chat_req.messages,
            eff_reasoning_effort,
            has_tools,
        );
        let batch_guard = BatchGuard::new(&state.batch);

        let Some(mut lease) = SlotLease::acquire(&state, &ids) else {
            drop(batch_guard);
            return write_http_json(
                &mut writer,
                "503 Service Unavailable",
                &state.cors_origin,
                "{\"error\":{\"message\":\"Server shutting down\"}}",
            );
        };
        let slot_idx = lease.slot_idx;
        let sess = lease.session_mut();
        let constraint: Option<&mut dyn TokenConstraint> = if composite.is_active() {
            Some(&mut composite as &mut dyn TokenConstraint)
        } else {
            None
        };
        if stream_mode {
            write!(
                writer,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: {}\r\nConnection: close\r\n\r\n",
                state.cors_origin
            )?;
            writer.flush()?;

            let req_id_esc = json_escape(&req_id);
            let model_esc = json_escape(&state.model.name);
            let sse_prefix = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":",
                req_id_esc, created, model_esc
            );
            let sse_suffix = "},\"finish_reason\":null}]}\n\n";
            let mut chunk_buf = String::with_capacity(sse_prefix.len() + 64);
            let mut write_ok = true;
            let (txt, _logits, st) = state.model.generate_with_session_constrained(
                sess,
                &ids,
                max_tokens,
                &sample,
                constraint,
                |piece| {
                    chunk_buf.clear();
                    chunk_buf.push_str(&sse_prefix);
                    chunk_buf.push_str(&json_escape(piece));
                    chunk_buf.push_str(sse_suffix);
                    if writer.write_all(chunk_buf.as_bytes()).is_err() || writer.flush().is_err() {
                        write_ok = false;
                        return false;
                    }
                    true
                },
            );
            drop(lease); // Return session slot to pool before final SSE flush
            batch_guard.finish(st.gen_tokens);
            let tool_calls = if has_tools {
                crate::mcp::extract_tool_calls(&txt)
            } else {
                Vec::new()
            };
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls"
            } else if st.gen_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            record_completion_telemetry(&state, &st, finish_reason);
            if write_ok {
                if !tool_calls.is_empty() {
                    let tc_chunk = format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}\n\n",
                        req_id_esc,
                        created,
                        model_esc,
                        crate::mcp::tool_calls_to_json(&tool_calls)
                    );
                    let _ = writer.write_all(tc_chunk.as_bytes());
                }
                let fin = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"cached_prefix_tokens\":{},\"kv_slot\":{}}}}}\n\ndata: [DONE]\n\n",
                    req_id_esc,
                    created,
                    model_esc,
                    json_escape(finish_reason),
                    st.prompt_tokens,
                    st.gen_tokens,
                    st.prompt_tokens + st.gen_tokens,
                    st.cached_prefix_tokens,
                    slot_idx
                );
                let _ = writer.write_all(fin.as_bytes());
                let _ = writer.flush();
            }
            return Ok(());
        } else {
            let (txt, _logits, st) = state.model.generate_with_session_constrained(
                sess,
                &ids,
                max_tokens,
                &sample,
                constraint,
                |_| true,
            );
            drop(lease); // Return session slot to pool before TCP write!
            batch_guard.finish(st.gen_tokens);
            let tool_calls = if has_tools {
                crate::mcp::extract_tool_calls(&txt)
            } else {
                Vec::new()
            };
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls"
            } else if st.gen_tokens >= max_tokens {
                "length"
            } else {
                "stop"
            };
            record_completion_telemetry(&state, &st, finish_reason);
            let tc_field = if !tool_calls.is_empty() {
                format!(",\"tool_calls\":{}", crate::mcp::tool_calls_to_json(&tool_calls))
            } else {
                String::new()
            };
            let resp = format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"cached_prefix_tokens\":{},\"kv_slot\":{}}},\"timings\":{{\"prefill_ms\":{:.1},\"decode_ms\":{:.1},\"tok_per_sec\":{:.2},\"kv_quant\":{},\"rss_mb\":{:.1}}}}}",
                json_escape(&req_id),
                created,
                json_escape(&state.model.name),
                json_escape(&txt),
                tc_field,
                json_escape(finish_reason),
                st.prompt_tokens,
                st.gen_tokens,
                st.prompt_tokens + st.gen_tokens,
                st.cached_prefix_tokens,
                slot_idx,
                finite_f64(st.prefill_ms),
                finite_f64(st.decode_ms),
                finite_f64(st.tok_per_sec),
                json_escape(st.kv_quant),
                finite_f64(supervisor::process_rss_mb())
            );
            return write_http_json(&mut writer, "200 OK", &state.cors_origin, &resp);
        }
    }

    write_http_json(
        &mut writer,
        "404 Not Found",
        &state.cors_origin,
        "{\"error\":{\"message\":\"Unknown endpoint (use /health, /v1/models, /v1/loras, /v1/sessions, /v1/batch/stats, /v1/telemetry, /betelgeuse/telemetry, /v1/chat/completions, /v1/preflight, /mcp)\"}}",
    )
}

fn record_completion_telemetry(
    state: &OpenAiServerState,
    st: &crate::native_llm::NativeStats,
    finish_reason: &str,
) {
    let tel = gpu_probe::global_telemetry();
    let prompt_ms = st.prefill_ms.round().max(0.0) as u64;
    let gen_ms = st.decode_ms.round().max(0.0) as u64;
    tel.record_request(
        st.prompt_tokens as u64,
        st.cached_prefix_tokens as u64,
        st.gen_tokens as u64,
        prompt_ms,
        gen_ms,
        st.spec_proposed > 0,
        finish_reason,
    );
    if st.spec_proposed > 0 {
        tel.record_speculative_round(
            st.spec_proposed.min(u32::MAX as usize) as u32,
            st.spec_proposed as u64,
            st.spec_accepted as u64,
            0,
            gen_ms,
        );
    }
    let gpu_kv_b = state
        .model
        .cuda_status()
        .map(|(_, _, kv_mb)| (kv_mb as u64).saturating_mul(1024 * 1024))
        .unwrap_or(0);
    if let Ok(pool) = state.pool.try_lock() {
        let (host_b, active_toks, cold_b) = pool.kv_memory_snapshot();
        tel.update_kv_cache(gpu_kv_b, host_b, cold_b, active_toks);
        tel.set_ngram_cache_bytes(pool.ngram_cache_bytes() as u64);
    }
}

// ============================================================================
// Pure-Rust Zero-Node Embeddable NDJSON Stdio Protocol (`--embed-stdio`)
// ============================================================================
pub fn run_embed_stdio() -> i32 {
    run_embed_stdio_with_gpu(false, 512)
}

pub fn run_embed_stdio_with_gpu(default_use_gpu: bool, default_gpu_reserve_mb: usize) -> i32 {
    run_embed_stdio_with_opts(default_use_gpu, default_gpu_reserve_mb, &[])
}

pub fn run_embed_stdio_with_opts(
    default_use_gpu: bool,
    default_gpu_reserve_mb: usize,
    initial_loras: &[(PathBuf, f32)],
) -> i32 {
    let caps = simd::detect_cpu();
    let emit = |s: &str| {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "{}", s);
        let _ = out.flush();
    };
    emit(&format!(
        "{{\"ev\":\"ready\",\"engine\":\"nanojsllm-rust-native\",\"version\":{},\"isa\":{},\"threads\":{}}}",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(caps.isa),
        caps.threads
    ));

    let mut model: Option<Arc<NativeModel>> = None;
    let mut session: Option<NativeSession> = None;

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(raw) = line else {
            break;
        };
        let s = raw.trim();
        if s.is_empty() {
            continue;
        }
        let cmd = json_str(s, "cmd").unwrap_or_default();
        match cmd.as_str() {
            "quit" => {
                emit("{\"ev\":\"bye\"}");
                return 0;
            }
            "preflight" => {
                let p = json_str(s, "path").unwrap_or_default();
                let rep = gguf_preflight::inspect_model(Path::new(&p));
                emit(&format!("{{\"ev\":\"preflight\",\"report\":{}}}", preflight_to_json(&rep)));
            }
            "load" => {
                let p = json_str(s, "path").unwrap_or_default();
                let kv_q = KvQuant::parse(
                    &json_str(s, "kvQuant")
                        .or_else(|| json_str(s, "kv_quant"))
                        .unwrap_or_else(|| "f32".to_string()),
                );
                let use_gpu = json_bool(s, "useGpu")
                    .or_else(|| json_bool(s, "use_gpu"))
                    .unwrap_or(default_use_gpu);
                let reserve_mb = json_f64(s, "gpuReserveMb")
                    .or_else(|| json_f64(s, "gpu_reserve_mb"))
                    .map(|v| v.max(0.0) as usize)
                    .unwrap_or(default_gpu_reserve_mb);
                let t0 = std::time::Instant::now();
                // Free previous model & GPU/CPU KV BEFORE allocating the replacement (prevents 2x peak VRAM/RAM OOM!)
                session = None;
                model = None;
                match NativeModel::load_gguf(Path::new(&p)) {
                    Ok(m) => {
                        let cuda_detail = if use_gpu {
                            match m.enable_cuda(reserve_mb) {
                                Ok(msg) => msg,
                                Err(e) => {
                                    supervisor::log_warn("cuda", format!("embed-stdio CUDA unavailable: {}", e));
                                    String::new()
                                }
                            }
                        } else {
                            String::new()
                        };
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mut sess = NativeSession::new(&m, kv_q);
                        for (lp, sc) in initial_loras {
                            if sc.is_finite() {
                                if let Ok(ad) = crate::native_lora::LoraAdapter::load_from_file(lp) {
                                    if m.validate_lora(&ad).is_ok() {
                                        sess.attach_lora(Arc::new(ad), *sc);
                                    }
                                }
                            }
                        }
                        let tel = gpu_probe::global_telemetry();
                        tel.set_model_info(&m.name, &m.arch, m.is_moe, m.ctx as u32);
                        tel.set_kv_format(kv_q.as_str());
                        tel.update_kv_cache(0, sess.kv.byte_size() as u64, 0, 0);
                        emit(&format!(
                            "{{\"ev\":\"loaded\",\"name\":{},\"arch\":{},\"isMoe\":{},\"layers\":{},\"dim\":{},\"vocab\":{},\"ctx\":{},\"kvQuant\":{},\"cuda\":{},\"loras\":{},\"ms\":{:.1}}}",
                            json_escape(&m.name),
                            json_escape(&m.arch),
                            m.is_moe,
                            m.layers,
                            m.dim,
                            m.vocab,
                            m.ctx,
                            json_escape(kv_q.as_str()),
                            json_escape(&cuda_detail),
                            sess.loras.len(),
                            finite_f64(ms)
                        ));
                        model = Some(Arc::new(m));
                        session = Some(sess);
                    }
                    Err(e) => emit(&format!("{{\"ev\":\"error\",\"message\":{}}}", json_escape(&e))),
                }
            }
            "attach_lora" | "lora_attach" => {
                let (Some(ref m), Some(ref mut sess)) = (&model, &mut session) else {
                    emit("{\"ev\":\"error\",\"message\":\"No model loaded\"}");
                    continue;
                };
                let p = json_str(s, "path").unwrap_or_default();
                let sc = json_f64(s, "scale").or_else(|| json_f64(s, "strength")).unwrap_or(1.0) as f32;
                if !sc.is_finite() {
                    emit("{\"ev\":\"error\",\"message\":\"Invalid non-finite LoRA scale\"}");
                    continue;
                }
                match crate::native_lora::LoraAdapter::load_from_file(Path::new(&p)) {
                    Ok(ad) => match m.validate_lora(&ad) {
                        Ok(matched) => {
                            let name = ad.name.clone();
                            let rank = ad.rank;
                            let dora = ad.is_dora;
                            sess.attach_lora(Arc::new(ad), sc);
                            emit(&format!(
                                "{{\"ev\":\"lora_attached\",\"name\":{},\"rank\":{},\"scale\":{},\"dora\":{},\"matched\":{},\"activeCount\":{}}}",
                                json_escape(&name),
                                rank,
                                finite_f64(sc as f64),
                                dora,
                                matched,
                                sess.loras.len()
                            ));
                        }
                        Err(e) => emit(&format!("{{\"ev\":\"error\",\"message\":{}}}", json_escape(&e))),
                    },
                    Err(e) => emit(&format!("{{\"ev\":\"error\",\"message\":{}}}", json_escape(&e))),
                }
            }
            "set_lora_scale" | "lora_scale" => {
                let Some(ref mut sess) = session else {
                    emit("{\"ev\":\"error\",\"message\":\"No model loaded\"}");
                    continue;
                };
                let name = json_str(s, "name").unwrap_or_default();
                let sc = json_f64(s, "scale").or_else(|| json_f64(s, "strength")).unwrap_or(1.0) as f32;
                if sess.set_lora_scale(&name, sc) {
                    emit(&format!(
                        "{{\"ev\":\"lora_scaled\",\"name\":{},\"scale\":{}}}",
                        json_escape(&name),
                        finite_f64(sc as f64)
                    ));
                } else {
                    emit("{\"ev\":\"error\",\"message\":\"LoRA adapter not found or invalid scale\"}");
                }
            }
            "detach_lora" | "lora_detach" => {
                let Some(ref mut sess) = session else {
                    emit("{\"ev\":\"error\",\"message\":\"No model loaded\"}");
                    continue;
                };
                let name = json_str(s, "name").unwrap_or_default();
                let removed = sess.detach_lora(&name);
                emit(&format!(
                    "{{\"ev\":\"lora_detached\",\"name\":{},\"removed\":{},\"activeCount\":{}}}",
                    json_escape(&name),
                    removed,
                    sess.loras.len()
                ));
            }
            "clear_loras" | "lora_clear" => {
                if let Some(ref mut sess) = session {
                    sess.clear_loras();
                }
                emit("{\"ev\":\"loras_cleared\",\"activeCount\":0}");
            }
            "list_loras" | "lora_list" => {
                let items: Vec<String> = session
                    .as_ref()
                    .map(|sess| {
                        sess.list_loras()
                            .into_iter()
                            .map(|(name, rank, alpha, scale, rslora, dora, modules)| {
                                format!(
                                    "{{\"name\":{},\"rank\":{},\"alpha\":{},\"scale\":{},\"rslora\":{},\"dora\":{},\"modules\":{}}}",
                                    json_escape(&name),
                                    rank,
                                    finite_f64(alpha as f64),
                                    finite_f64(scale as f64),
                                    rslora,
                                    dora,
                                    modules
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                emit(&format!("{{\"ev\":\"loras\",\"data\":[{}]}}", items.join(",")));
            }
            "reset" => {
                if let Some(ref mut sess) = session {
                    sess.reset();
                }
                emit("{\"ev\":\"reset\"}");
            }
            "stats" => {
                let loaded = model.is_some();
                let name = model.as_ref().map(|m| m.name.as_str()).unwrap_or("");
                let pos = session.as_ref().map(|s| s.pos).unwrap_or(0);
                emit(&format!(
                    "{{\"ev\":\"stats\",\"loaded\":{},\"model\":{},\"ctxUsed\":{},\"rssMB\":{:.1},\"isa\":{},\"threads\":{}}}",
                    loaded,
                    json_escape(name),
                    pos,
                    finite_f64(supervisor::process_rss_mb()),
                    json_escape(caps.isa),
                    caps.threads
                ));
            }
            "bench" => {
                let rep = simd_q8::run_quant_bench_report(1024, 1024, 4);
                emit(&format!("{{\"ev\":\"bench\",\"report\":{}}}", json_escape(&rep)));
            }
            "chat" => {
                let (Some(ref m), Some(ref mut sess)) = (&model, &mut session) else {
                    emit("{\"ev\":\"error\",\"message\":\"No model loaded\"}");
                    continue;
                };
                let mut msgs = parse_messages_array(s);
                if msgs.is_empty() {
                    if let Some(p) = json_str(s, "prompt") {
                        msgs.push(("user".to_string(), p));
                    }
                }
                if msgs.is_empty() {
                    emit("{\"ev\":\"error\",\"message\":\"messages array is empty\"}");
                    continue;
                }
                let max_tokens = json_f64(s, "maxTokens")
                    .or_else(|| json_f64(s, "max_tokens"))
                    .map(|v| (v as usize).clamp(1, 192_000))
                    .unwrap_or(256);
                let sample = SampleParams {
                    temperature: json_f64(s, "temperature").unwrap_or(0.0).max(0.0) as f32,
                    top_k: json_f64(s, "topK")
                        .or_else(|| json_f64(s, "top_k"))
                        .map(|v| v.max(0.0) as usize)
                        .unwrap_or(40),
                    top_p: json_f64(s, "topP")
                        .or_else(|| json_f64(s, "top_p"))
                        .unwrap_or(0.95)
                        .clamp(0.01, 1.0) as f32,
                    min_p: json_f64(s, "minP")
                        .or_else(|| json_f64(s, "min_p"))
                        .unwrap_or(0.0)
                        .clamp(0.0, 0.99) as f32,
                    repeat_penalty: json_f64(s, "repeatPenalty")
                        .or_else(|| json_f64(s, "repeat_penalty"))
                        .or_else(|| json_f64(s, "repetition_penalty"))
                        .unwrap_or(1.0)
                        .clamp(0.5, 2.5) as f32,
                    repeat_last_n: 64,
                    seed: json_f64(s, "seed").map(|v| v.max(0.0) as u64).unwrap_or(42),
                    stop_strings: parse_stop_list(s),
                };
                let grammar_opt = match parse_response_format(s) {
                    Ok(g) => g,
                    Err(e) => {
                        emit(&format!("{{\"ev\":\"error\",\"message\":{}}}", json_escape(&e)));
                        continue;
                    }
                };
                let parsed_r = parse_chat_completion_request(s);
                let eff_effort = if parsed_r.is_reasoning_disabled() {
                    Some("none")
                } else {
                    parsed_r.reasoning_effort.as_deref()
                };
                let reasoning_guard_opt = if !parsed_r.is_reasoning_disabled() {
                    parsed_r
                        .reasoning_budget
                        .and_then(|b| build_reasoning_budget_guard(m, b))
                } else {
                    None
                };
                let mut composite = CompositeConstraint {
                    grammar: grammar_opt,
                    reasoning: reasoning_guard_opt,
                };
                let constraint: Option<&mut dyn TokenConstraint> = if composite.is_active() {
                    Some(&mut composite as &mut dyn TokenConstraint)
                } else {
                    None
                };
                let ids = format_chat_with_reasoning(m, &msgs, eff_effort, false);
                let tel = gpu_probe::global_telemetry();
                tel.request_started();
                let (_txt, _logits, st) = m.generate_with_session_constrained(
                    sess,
                    &ids,
                    max_tokens,
                    &sample,
                    constraint,
                    |piece| {
                        emit(&format!("{{\"ev\":\"delta\",\"text\":{}}}", json_escape(piece)));
                        true
                    },
                );
                tel.request_finished();
                tel.record_request(
                    st.prompt_tokens as u64,
                    st.cached_prefix_tokens as u64,
                    st.gen_tokens as u64,
                    st.prefill_ms.round().max(0.0) as u64,
                    st.decode_ms.round().max(0.0) as u64,
                    st.spec_proposed > 0,
                    if st.gen_tokens >= max_tokens { "length" } else { "stop" },
                );
                tel.update_kv_cache(0, sess.kv.byte_size() as u64, 0, sess.pos as u64);
                emit(&format!(
                    "{{\"ev\":\"done\",\"tokens\":{},\"cachedPrefix\":{},\"ttftMs\":{:.1},\"decodeMs\":{:.1},\"tokPerSec\":{:.2},\"ctxUsed\":{},\"ctxMax\":{},\"kvQuant\":{},\"rssMB\":{:.1}}}",
                    st.gen_tokens,
                    st.cached_prefix_tokens,
                    finite_f64(st.prefill_ms),
                    finite_f64(st.decode_ms),
                    finite_f64(st.tok_per_sec),
                    st.ctx_used,
                    st.ctx_max,
                    json_escape(st.kv_quant),
                    finite_f64(supervisor::process_rss_mb())
                ));
            }
            _ => emit(&format!(
                "{{\"ev\":\"error\",\"message\":{}}}",
                json_escape(&format!("Unknown cmd: {}", cmd))
            )),
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_json_content_parts_auth_and_linear_string_parse() {
        let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Hello"},{"type":"text","text":"世界"}]}]}"#;
        let msgs = parse_messages_array(body);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].0, "user");
        assert_eq!(msgs[0].1, "Hello\n世界");

        let mut hdrs = HashMap::new();
        hdrs.insert("authorization".to_string(), "bearer secret-key".to_string());
        assert!(check_api_key(&hdrs, &Some("secret-key".to_string())));

        hdrs.insert("authorization".to_string(), "Bearer wrong".to_string());
        hdrs.insert("x-api-key".to_string(), "secret-key".to_string());
        assert!(check_api_key(&hdrs, &Some("secret-key".to_string())));

        // O(N) large string parsing (must finish almost instantaneously, not O(N^2))
        let big = format!("{{\"prompt\":\"{}\"}}", "a".repeat(200_000));
        let t0 = std::time::Instant::now();
        let parsed = json_str(&big, "prompt").unwrap();
        assert_eq!(parsed.len(), 200_000);
        assert!(t0.elapsed().as_millis() < 200);

        // OpenAI response_format extraction, compilation & malformed rejection
        let rf_body = r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"reply","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}"#;
        let gr = parse_response_format(rf_body).expect("parse response_format");
        assert!(gr.is_some());
        assert!(parse_response_format(r#"{"response_format":"bad"}"#).is_err());
        assert!(parse_response_format(r#"{"response_format":{"type":"json_schema""#).is_err());
        assert!(parse_response_format(r#"{"response_format":null}"#).unwrap().is_none());
    }

    #[test]
    fn session_pool_routes_interleaved_conversations_by_lcp_and_lru() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&path).expect("load js-nano");
        let mut pool = SessionPool::new(&m, KvQuant::F32, 3);
        let conv_a = [1usize, 3, 10, 20, 30, 40];
        let conv_b = [1usize, 3, 99, 88, 77, 66];
        let (sa, lcp_empty_a) = pool.select_slot(&conv_a);
        assert_eq!(lcp_empty_a, 0);
        pool.slot_mut(sa).cached_ids = conv_a.to_vec();
        pool.slot_mut(sa).pos = conv_a.len();
        let (sb, lcp_empty_b) = pool.select_slot(&conv_b);
        assert_ne!(sa, sb);
        assert_eq!(lcp_empty_b, 0, "empty slot must report lcp=0, not partial hit from another slot");
        pool.slot_mut(sb).cached_ids = conv_b.to_vec();
        pool.slot_mut(sb).pos = conv_b.len();

        // Follow-up on conv_a must route back to slot sa with LCP hit!
        let conv_a2 = [1usize, 3, 10, 20, 30, 40, 50];
        let (sa2, lcp_a) = pool.select_slot(&conv_a2);
        assert_eq!(sa2, sa);
        assert_eq!(lcp_a, 6);

        // Follow-up on conv_b must route back to slot sb with LCP hit!
        let conv_b2 = [1usize, 3, 99, 88, 77, 66, 55];
        let (sb2, lcp_b) = pool.select_slot(&conv_b2);
        assert_eq!(sb2, sb);
        assert_eq!(lcp_b, 6);
        assert!(pool.prefix_hits >= 2);
        assert!(pool.status_json().contains("\"slot_count\":3"));
        assert!(pool.status_json().contains("\"in_use\":false"));
    }

    #[test]
    fn session_pool_prefix_fork_and_nvme_njkv1_spill_reload() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("nano_srv_kv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let m = NativeModel::load_gguf(&path).expect("load js-nano");
        let mut pool = SessionPool::with_ssd_dir(&m, KvQuant::K8V4, 2, Some(dir.clone()));

        // Turn 1 (User A): system prefix [1, 3, 494, 275, 625] + user A suffix [1553, 453, 320, 574, 4]
        let user_a = [1usize, 3, 494, 275, 625, 1553, 453, 320, 574, 4];
        let (sa, lcp_a0) = pool.select_slot(&user_a);
        assert_eq!(lcp_a0, 0);
        let (txt_a, _, _) = m.generate_with_session(pool.slot_mut(sa), &user_a, 4, &SampleParams::default(), |_| true);
        assert!(!txt_a.is_empty());
        let len_a = pool.slot_mut(sa).cached_ids.len();

        // Turn 2 (User B): shares 5-token system prefix, branches off -> must FORK into empty slot without destroying User A!
        let user_b = [1usize, 3, 494, 275, 625, 10, 20, 30, 40, 4];
        let (sb, lcp_b) = pool.select_slot(&user_b);
        assert_ne!(sa, sb, "branching request must fork into empty slot instead of overwriting User A");
        assert_eq!(lcp_b, 5);
        assert_eq!(pool.prefix_forks, 1);
        assert_eq!(pool.slot_mut(sa).cached_ids.len(), len_a, "User A KV cache must stay 100% intact after fork");
        let _ = m.generate_with_session(pool.slot_mut(sb), &user_b, 4, &SampleParams::default(), |_| true);

        // Turn 3 (User C): 2 RAM slots full -> evicts LRU (User A) and SPILLS User A to NVMe NJKV1!
        let user_c = [1usize, 3, 77, 88, 99, 100, 4];
        let (sc, lcp_c) = pool.select_slot(&user_c);
        assert_eq!(sc, sa);
        assert_eq!(lcp_c, 0);
        assert_eq!(pool.ssd_spills, 1, "evicted User A session must spill to NVMe NJKV1");
        let _ = m.generate_with_session(pool.slot_mut(sc), &user_c, 4, &SampleParams::default(), |_| true);

        // Turn 4 (User A returns!): must HOT-RELOAD User A from NVMe NJKV1 with full LCP hit!
        let mut user_a_follow = user_a.to_vec();
        user_a_follow.push(412);
        let (sa_reloaded, lcp_a_ssd) = pool.select_slot(&user_a_follow);
        assert!(lcp_a_ssd >= user_a.len(), "expected NVMe hot-reload LCP >= {}, got {}", user_a.len(), lcp_a_ssd);
        assert_eq!(pool.ssd_reloads, 1);
        let (txt_a2, _, st_a2) = m.generate_with_session(
            pool.slot_mut(sa_reloaded),
            &user_a_follow,
            4,
            &SampleParams::default(),
            |_| true,
        );
        assert!(!txt_a2.is_empty());
        assert!(st_a2.cached_prefix_tokens >= user_a.len());
        let st_json = pool.status_json();
        assert!(st_json.contains("\"prefix_forks\":1"));
        assert!(st_json.contains("\"ssd_spills\":"));
        assert!(st_json.contains("\"ssd_reloads\":1"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn continuous_batching_runs_concurrent_prompts_identically() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = Arc::new(NativeModel::load_gguf(&path).expect("load js-nano"));
        let prompts = vec![
            "Windowsで開いているポートを確認したい".to_string(),
            "ping".to_string(),
            "hello".to_string(),
        ];
        let sp = SampleParams::default();
        let batched = run_continuous_batch(&m, KvQuant::F32, &prompts, 8, &sp);
        assert_eq!(batched.len(), 3);
        for (i, p) in prompts.iter().enumerate() {
            let mut sess = NativeSession::new(&m, KvQuant::F32);
            let ids = m.format_prompt(p);
            let (seq_txt, _, _) = m.generate_with_session(&mut sess, &ids, 8, &sp, |_| true);
            assert_eq!(batched[i].0, seq_txt, "Continuous batch item {} must match sequential decode", i);
        }
        let bs = BatchStats::default();
        assert_eq!(bs.enter_request(), 1);
        assert_eq!(bs.enter_request(), 2);
        bs.leave_request(10);
        bs.leave_request(12);
        let j = bs.to_json();
        assert!(j.contains("\"max_concurrent_batch\":2") && j.contains("\"total_tokens\":22"));
    }

    #[test]
    fn parse_reasoning_effort_enable_thinking_and_budget() {
        // Explicit reasoning_effort: "none"
        let r1 = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"2+2?"}],"reasoning_effort":"none","reasoning_budget":128}"#,
        );
        assert_eq!(r1.reasoning_effort.as_deref(), Some("none"));
        assert_eq!(r1.reasoning_budget, Some(128));
        assert!(r1.is_reasoning_disabled());

        // chat_template_kwargs.enable_thinking: false maps to reasoning_effort = "none"
        let r2 = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"reasoning_budget":64}"#,
        );
        assert_eq!(r2.enable_thinking, Some(false));
        assert_eq!(r2.reasoning_effort.as_deref(), Some("none"));
        assert_eq!(r2.reasoning_budget, Some(64));
        assert!(r2.is_reasoning_disabled());

        // Explicit reasoning levels: off, low, medium, high, xhigh
        for lvl in ["off", "low", "medium", "high", "xhigh"] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"x"}}],"reasoning_effort":"{}","reasoning_budget":256}}"#,
                lvl
            );
            let parsed = parse_chat_completion_request(&body);
            assert_eq!(parsed.reasoning_effort.as_deref(), Some(lvl));
            assert_eq!(parsed.reasoning_budget, Some(256));
            assert_eq!(parsed.is_reasoning_disabled(), lvl == "off");
        }

        // reasoning_budget: 0 disables reasoning
        let r0 = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_budget":0}"#,
        );
        assert_eq!(r0.reasoning_budget, Some(0));
        assert!(r0.is_reasoning_disabled());
    }

    #[test]
    fn session_pool_per_slot_ngram_isolation_and_live_telemetry_json() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&path).expect("load js-nano");
        let mut pool = SessionPool::with_ssd_dir_loras_and_ngram(
            &m,
            KvQuant::NvFp4,
            2,
            None,
            &[],
            1 << 14,
        );
        // 2 slots * (1 << 14) * sizeof(i32)
        assert_eq!(pool.ngram_cache_bytes(), 2 * (1 << 14) * std::mem::size_of::<i32>());

        // User A warms a private continuation into Slot A's isolated NgramModPool
        let span_a = [10usize, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let (sa, _) = pool.select_slot(&span_a);
        let mut sess_a = pool.slots[sa].session.take().unwrap();
        sess_a.cached_ids = span_a.to_vec();
        sess_a.pos = span_a.len();
        pool.return_slot(sa, sess_a);

        // Slot A itself benefits from its own warmed NgramModPool!
        let mut draft_a = Vec::new();
        let n_prop_a = pool.propose_ngram_slot(sa, &[10, 20, 30, 40], &mut draft_a);
        assert_eq!(n_prop_a, 6, "same-slot NgramModPool must self-chain 6 tokens");
        assert_eq!(draft_a, vec![50, 60, 70, 80, 90, 100]);

        // User B (disjoint conversation on Slot B) MUST NOT see User A's private n-grams!
        let span_b = [111usize, 112, 113, 114, 115, 116];
        let (sb, lcp_b) = pool.select_slot(&span_b);
        assert_ne!(sa, sb);
        assert_eq!(lcp_b, 0);
        let mut draft_b = Vec::new();
        let n_prop_b = pool.propose_ngram_slot(sb, &[10, 20, 30, 40], &mut draft_b);
        assert_eq!(n_prop_b, 0, "Slot B must NOT leak Slot A's private n-grams");

        // Reassigning Slot A via LRU eviction (lcp == 0) to User C must wipe Slot A's old n-grams!
        let mut sess_b = pool.slots[sb].session.take().unwrap();
        sess_b.cached_ids = span_b.to_vec();
        sess_b.pos = span_b.len();
        pool.return_slot(sb, sess_b);
        let span_c = [201usize, 202, 203, 204, 205, 206];
        let (sc, lcp_c) = pool.select_slot(&span_c);
        assert_eq!(sc, sa, "LRU slot A should be evicted for User C");
        assert_eq!(lcp_c, 0);
        let mut draft_c = Vec::new();
        let n_prop_c = pool.propose_ngram_slot(sc, &[10, 20, 30, 40], &mut draft_c);
        assert_eq!(n_prop_c, 0, "Reassigned slot with lcp=0 must reset its isolated NgramModPool");

        let status = pool.status_json();
        assert!(status.contains(&format!("\"ngram_cache_bytes\":{}", pool.ngram_cache_bytes())));
        assert!(status.contains("\"ngram_used\":"));

        // Populate global telemetry and verify Betelgeuse schema v1 JSON output
        let tel = gpu_probe::global_telemetry();
        tel.set_model_info(&m.name, &m.arch, m.is_moe, m.ctx as u32);
        tel.set_kv_format(KvQuant::NvFp4.as_str());
        tel.set_spec_method("ngram-mod");
        tel.set_ngram_cache_bytes(pool.ngram_cache_bytes() as u64);
        let (host_b, active_toks, cold_b) = pool.kv_memory_snapshot();
        tel.update_kv_cache(0, host_b, cold_b, active_toks);
        tel.request_started();
        tel.request_finished();
        tel.record_request(24, 10, 16, 12, 80, true, "stop");

        let json = tel.to_betelgeuse_json();
        assert!(json.contains("\"schema_version\":1"));
        assert!(json.contains(&format!("\"name\":{}", json_escape(&m.name))));
        assert!(json.contains(&format!("\"arch\":{}", json_escape(&m.arch))));
        assert!(json.contains("\"format\":\"nvfp4\""));
        assert!(json.contains("\"method\":\"ngram-mod\""));
        assert!(json.contains(&format!("\"ngram_cache_bytes\":{}", pool.ngram_cache_bytes())));
        assert!(json.contains("\"recent_requests\":[{"));
        assert!(json.contains("\"finish_reason\":\"stop\""));
    }

    #[test]
    fn composite_constraint_reasoning_budget_and_json_grammar_no_deadlock() {
        // Synthesize a minimal GGUF with `<think>`, `</think>`, ASCII JSON chars, and multi-byte UTF-8 pieces
        let mut buf: Vec<u8> = Vec::new();
        let w_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let w_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); w_u32(b, 8); w_str(b, v); };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); w_u32(b, 4); w_u32(b, v); };

        let mut toks: Vec<String> = vec![
            "<pad>".into(), "<s>".into(), "</s>".into(),
            "<think>".into(), "</think>".into(),
            "<0xC3>".into(), "<0xA9>".into(),
        ];
        let mut ttypes: Vec<u32> = vec![3, 3, 3, 3, 3, 6, 6];
        for c in 0x20u8..=0x7Eu8 {
            toks.push((c as char).to_string());
            ttypes.push(1);
        }
        let d = 8usize;
        let vocab = toks.len();
        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![d, vocab], vec![0.01f32; d * vocab]),
            ("output_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.attn_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.attn_q.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_k.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_v.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_output.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.ffn_gate.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_up.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_down.weight", vec![d, d], vec![0.01f32; d * d]),
        ];
        buf.extend_from_slice(b"GGUF");
        w_u32(&mut buf, 3);
        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, 10);
        kv_str(&mut buf, "general.architecture", "llama");
        kv_str(&mut buf, "general.name", "CompositeConstraint-Test");
        kv_u32(&mut buf, "llama.block_count", 1);
        kv_u32(&mut buf, "llama.embedding_length", d as u32);
        kv_u32(&mut buf, "llama.attention.head_count", 2);
        kv_u32(&mut buf, "llama.attention.head_count_kv", 2);
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 8);
        w_u64(&mut buf, toks.len() as u64);
        for t in &toks { w_str(&mut buf, t); }
        w_str(&mut buf, "tokenizer.ggml.token_type");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, ttypes.len() as u64);
        for &tt in &ttypes { w_u32(&mut buf, tt); }
        let mut rel_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, data) in &tensors {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &dv in dims { w_u64(&mut buf, dv as u64); }
            w_u32(&mut buf, 0);
            w_u64(&mut buf, rel_off);
            offsets.push(rel_off as usize);
            let nb = (data.len() * 4) as u64;
            rel_off = (rel_off + nb + 31) & !31;
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        let base = buf.len();
        buf.resize(base + rel_off as usize, 0);
        for (i, (_, _, data)) in tensors.iter().enumerate() {
            let off = base + offsets[i];
            for (j, &fv) in data.iter().enumerate() {
                buf[off + j * 4..off + j * 4 + 4].copy_from_slice(&fv.to_le_bytes());
            }
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "nanojsllm_composite_constraint_test_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &buf).expect("write composite test gguf");
        let m = NativeModel::load_gguf(&tmp_path).expect("load composite test gguf");

        let grammar = parse_response_format(
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}}}}"#,
        )
        .unwrap()
        .expect("compiled json grammar");
        let think_open_id = 3usize;
        let think_close_id = 4usize;
        let utf8_lead_id = 5usize; // <0xC3> (first byte of 'é')
        let utf8_cont_id = 6usize; // <0xA9> (continuation byte of 'é')
        let a_id = m.tokens.iter().position(|t| t == "a").unwrap();
        let lbrace_id = m.tokens.iter().position(|t| t == "{").unwrap();

        let mut comp = CompositeConstraint {
            grammar: Some(grammar),
            reasoning: Some(ReasoningBudgetGuard::new(1, &[think_close_id])),
        };

        // 1. While Inactive: <think> must NOT be masked out by JSON grammar!
        let mut logits = vec![0.0f32; m.vocab];
        logits[think_open_id] = 5.0;
        comp.mask_logits(&m, &mut logits);
        assert!(logits[think_open_id].is_finite(), "<think> must stay unmasked before reasoning closes");
        assert!(!comp.accept_token(&m, think_open_id));

        // 2. While InReasoning (budget=1): emitting partial UTF-8 lead byte <0xC3> exhausts budget -> WaitingUtf8Boundary
        logits.fill(0.0);
        logits[utf8_lead_id] = 5.0;
        comp.mask_logits(&m, &mut logits);
        assert!(logits[utf8_lead_id].is_finite(), "reasoning token must stay unmasked");
        assert!(!comp.accept_token(&m, utf8_lead_id));
        assert_eq!(comp.reasoning.as_ref().unwrap().state(), ReasoningGuardState::WaitingUtf8Boundary);

        // 3. On WaitingUtf8Boundary: continuation argmax <0xA9> stays unmasked (NOT prematurely forced or deadlocked by JSON grammar!)
        logits.fill(0.0);
        logits[utf8_cont_id] = 5.0;
        comp.mask_logits(&m, &mut logits);
        assert!(logits[utf8_cont_id].is_finite(), "UTF-8 continuation byte must stay unmasked during WaitingUtf8Boundary");
        assert!(!comp.accept_token(&m, utf8_cont_id));
        assert_eq!(comp.reasoning.as_ref().unwrap().state(), ReasoningGuardState::ForcingClose);

        // 4. On ForcingClose: </think> forced close token stays unmasked (NOT masked out by JSON grammar!)
        logits.fill(0.0);
        logits[a_id] = 5.0;
        comp.mask_logits(&m, &mut logits);
        assert!(logits[think_close_id].is_finite(), "</think> forced close token must NOT be masked out by JSON grammar");
        assert!(logits[a_id].is_infinite(), "non-close tokens must be masked during ForcingClose");
        assert!(!comp.accept_token(&m, think_close_id), "</think> must close reasoning without corrupting JSON grammar");
        assert_eq!(comp.reasoning.as_ref().unwrap().state(), ReasoningGuardState::Closed);

        // 5. Once Closed: JSON grammar activates cleanly -> '{' allowed, 'a' masked out!
        logits.fill(0.0);
        comp.mask_logits(&m, &mut logits);
        assert!(logits[lbrace_id].is_finite(), "'{{' must be allowed once reasoning is Closed");
        assert!(logits[a_id].is_infinite(), "'a' must be masked out by JSON grammar once reasoning is Closed");

        let _ = std::fs::remove_file(&tmp_path);
    }
}
