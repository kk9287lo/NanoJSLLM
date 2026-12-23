//! Zero-Crate Model Context Protocol (MCP 2025-03-26) JSON-RPC 2.0 Server, Client & Native Tool Calling.
//!
//! - MCP Server over stdio (`--mcp-server <MODEL>`) and HTTP (`POST /mcp` on `--serve`)
//!   ready for Claude Desktop, Cursor, VS Code, Windsurf, and agent orchestrators.
//! - MCP Client (`McpClient`) for spawning external stdio MCP tool servers or calling HTTP MCP endpoints.
//! - OpenAI-compatible `tools` / `tool_choice` prompt injection & `tool_calls` extraction.

use crate::gguf_preflight;
use crate::gpu_backend;
use crate::native_llm::{NativeModel, NativeSession};
use crate::native_spec::{KvQuant, SampleParams};
use crate::openai_api::{json_escape, parse_json_str_at, preflight_to_json};

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MAX_MCP_STDIO_LINE: usize = 4 * 1024 * 1024;
const MAX_MCP_HTTP_RESP: usize = 16 * 1024 * 1024;

/// Validate a model file path supplied over MCP/HTTP preflight endpoints.
pub(crate) fn validate_model_inspect_path(raw: &str) -> Result<(), String> {
    let p = raw.trim();
    if p.is_empty() || p.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n') {
        return Err("Invalid model path".to_string());
    }
    if p.starts_with(r"\\") || p.starts_with("//") {
        return Err("Network/UNC paths are not allowed for preflight".to_string());
    }
    let path = Path::new(p);
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err("Path traversal ('..') is not allowed for preflight".to_string());
        }
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(ext.as_str(), "gguf" | "photon" | "safetensors") {
        return Err("Preflight path must have a .gguf, .photon, or .safetensors extension".to_string());
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

fn scan_balanced_json_obj(s: &str) -> Option<&str> {
    let b = s.as_bytes();
    if b.first().copied() != Some(b'{') {
        return None;
    }
    let mut stack: Vec<u8> = Vec::with_capacity(16);
    let mut in_str = false;
    let mut esc = false;
    for (i, &c) in b.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' => {
                if stack.pop() != Some(c) {
                    return None;
                }
                if stack.is_empty() {
                    return Some(&s[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

fn strip_code_fence(s: &str) -> &str {
    let t = s.trim();
    if let Some(after) = t.strip_prefix("```") {
        let after_lang = if let Some(nl) = after.find('\n') {
            &after[nl + 1..]
        } else {
            after
        };
        if let Some(end) = after_lang.rfind("```") {
            return after_lang[..end].trim();
        }
    }
    t
}

/// Extract `<tool_call>{"name":"...","arguments":{...}}</tool_call>` or fenced tool JSON from model output.
pub fn extract_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut out = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(s) = rest.find("<tool_call>") {
        let after = &rest[s + "<tool_call>".len()..];
        let Some(e) = after.find("</tool_call>") else { break };
        let body = strip_code_fence(after[..e].trim());
        if let Some(obj) = scan_balanced_json_obj(body) {
            if let Some((name, args)) = parse_tool_call_obj(obj) {
                idx += 1;
                out.push(ToolCall {
                    id: format!("call_nano_{}", idx),
                    name,
                    arguments_json: args,
                });
            }
        }
        rest = &after[e + "</tool_call>".len()..];
    }
    if out.is_empty() && text.contains("<atem:function_calls>") {
        let mut cur = text;
        while let Some(inv_pos) = cur.find("<atem:invoke") {
            let after_inv = &cur[inv_pos + "<atem:invoke".len()..];
            let Some(gt_pos) = after_inv.find('>') else { break };
            let hdr = &after_inv[..gt_pos];
            let rest_body = &after_inv[gt_pos + 1..];
            let Some(end_inv) = rest_body.find("</atem:invoke>") else { break };
            let inv_body = &rest_body[..end_inv];
            let name = extract_xml_attr(hdr, "name").unwrap_or_default();
            if !name.is_empty() {
                let mut args_parts: Vec<String> = Vec::new();
                let mut pcur = inv_body;
                while let Some(pp) = pcur.find("<atem:parameter") {
                    let pa = &pcur[pp + "<atem:parameter".len()..];
                    let Some(pgt) = pa.find('>') else { break };
                    let phdr = &pa[..pgt];
                    let prest = &pa[pgt + 1..];
                    let Some(pend) = prest.find("</atem:parameter>") else { break };
                    let pval = prest[..pend].trim();
                    if let Some(pname) = extract_xml_attr(phdr, "name") {
                        let val_json = if (pval.starts_with('{') && pval.ends_with('}'))
                            || (pval.starts_with('[') && pval.ends_with(']'))
                            || pval == "true"
                            || pval == "false"
                            || pval == "null"
                            || pval.parse::<f64>().ok().map_or(false, |v| v.is_finite())
                        {
                            pval.to_string()
                        } else {
                            json_escape(pval)
                        };
                        args_parts.push(format!("{}:{}", json_escape(&pname), val_json));
                    }
                    pcur = &prest[pend + "</atem:parameter>".len()..];
                }
                idx += 1;
                out.push(ToolCall {
                    id: format!("call_nano_{}", idx),
                    name,
                    arguments_json: format!("{{{}}}", args_parts.join(",")),
                });
            }
            cur = &rest_body[end_inv + "</atem:invoke>".len()..];
        }
    }
    if out.is_empty() {
        let trimmed = strip_code_fence(text);
        if let Some(obj) = scan_balanced_json_obj(trimmed) {
            if obj.len() == trimmed.len() {
                if let Some((name, args)) = parse_tool_call_obj(obj) {
                    out.push(ToolCall {
                        id: "call_nano_1".to_string(),
                        name,
                        arguments_json: args,
                    });
                }
            }
        }
    }
    out
}

fn extract_xml_attr(tag_hdr: &str, attr: &str) -> Option<String> {
    for q in ['"', '\''] {
        let pat = format!("{}={}", attr, q);
        if let Some(p) = tag_hdr.find(&pat) {
            let after = &tag_hdr[p + pat.len()..];
            if let Some(e) = after.find(q) {
                return Some(after[..e].to_string());
            }
        }
    }
    None
}

fn parse_tool_call_obj(json: &str) -> Option<(String, String)> {
    let name = extract_json_str_simple(json, "name")?;
    if name.trim().is_empty() {
        return None;
    }
    let raw_args = extract_json_raw_value(json, "arguments").unwrap_or_else(|| "{}".to_string());
    // Unwrap double-encoded JSON string arguments if the model returned `"arguments": "{\"x\":1}"`
    let args = if raw_args.starts_with('"') {
        if let Some((inner, _)) = parse_json_str_at(&raw_args, 0) {
            let it = inner.trim();
            if it.starts_with('{') && it.ends_with('}') {
                it.to_string()
            } else {
                raw_args
            }
        } else {
            raw_args
        }
    } else {
        raw_args
    };
    Some((name, args))
}

/// Render OpenAI `tool_calls` JSON array string.
pub fn tool_calls_to_json(calls: &[ToolCall]) -> String {
    let items: Vec<String> = calls
        .iter()
        .map(|c| {
            format!(
                "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_escape(&c.id),
                json_escape(&c.name),
                json_escape(&c.arguments_json)
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// Inject OpenAI `tools` JSON schema into the system message so local GGUF models emit `<tool_call>` payloads.
pub fn inject_tools_prompt(messages: &mut Vec<(String, String)>, tools_json: &str, tool_choice: Option<&str>) {
    let t = tools_json.trim();
    if t.is_empty() || tool_choice == Some("none") {
        return;
    }
    let choice_note = match tool_choice {
        Some("required") => "\nYou MUST call at least one of the listed tools.",
        Some(other) if other != "auto" && !other.is_empty() => {
            // Forced function name or object choice
            other
        }
        _ => "",
    };
    let guidance = if !choice_note.is_empty() && choice_note != "\nYou MUST call at least one of the listed tools." {
        format!(
            "You have access to the following tools (JSON schema):\n{}\nYou MUST call tool \"{}\". Respond ONLY with:\n<tool_call>{{\"name\":{},\"arguments\":{{...}}}}</tool_call>",
            t,
            choice_note,
            json_escape(choice_note)
        )
    } else {
        format!(
            "You have access to the following tools (JSON schema):\n{}{}\nWhen calling a tool, respond ONLY with:\n<tool_call>{{\"name\":\"TOOL_NAME\",\"arguments\":{{...}}}}</tool_call>",
            t, choice_note
        )
    };
    if let Some(sys) = messages.iter_mut().find(|(r, _)| r == "system") {
        sys.1.push_str("\n\n");
        sys.1.push_str(&guidance);
    } else {
        messages.insert(0, ("system".to_string(), guidance));
    }
}

fn is_valid_mcp_request_id(raw: &str) -> bool {
    let t = raw.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        return parse_json_str_at(t, 0).map_or(false, |(_, end)| end == t.len());
    }
    // MCP 2025-03-26 requires string or integer id (no null, bool, float, array, or object)
    let b = t.as_bytes();
    if b.is_empty() {
        return false;
    }
    let start = if b[0] == b'-' { 1 } else { 0 };
    if start >= b.len() {
        return false;
    }
    if b[start] == b'0' && start + 1 < b.len() {
        return false;
    }
    b[start..].iter().all(|c| c.is_ascii_digit())
}

/// Handle one MCP 2025-03-26 JSON-RPC 2.0 request line.
/// Returns `Ok(Some(json_response))` for requests with an `id`, or `Ok(None)` for notifications.
pub fn handle_mcp_jsonrpc(
    req_json: &str,
    model: Option<&Arc<NativeModel>>,
    session: Option<&Mutex<NativeSession>>,
    pool_status_json: Option<&str>,
) -> Result<Option<String>, String> {
    handle_mcp_jsonrpc_with_gen(req_json, model, session, pool_status_json, None)
}

/// Handle one MCP 2025-03-26 JSON-RPC 2.0 request line with an optional pooled generator callback.
pub fn handle_mcp_jsonrpc_with_gen(
    req_json: &str,
    model: Option<&Arc<NativeModel>>,
    session: Option<&Mutex<NativeSession>>,
    pool_status_json: Option<&str>,
    mut pooled_gen: Option<&mut dyn FnMut(&str, usize, f32) -> Result<String, String>>,
) -> Result<Option<String>, String> {
    let trimmed = req_json.trim();
    if trimmed.is_empty() {
        return Err("Empty JSON-RPC payload".to_string());
    }
    // Validate root framing: must be a balanced JSON object (batches/non-objects -> Invalid Request)
    if !trimmed.starts_with('{') {
        if trimmed.starts_with('[') {
            return Ok(Some(
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32600,\"message\":\"JSON-RPC batch/non-object requests are not supported\"}}".to_string(),
            ));
        }
        return Err("Invalid JSON payload".to_string());
    }
    let Some(balanced) = scan_balanced_json_obj(trimmed) else {
        return Err("Malformed JSON object".to_string());
    };
    if balanced.len() != trimmed.len() {
        return Err("Trailing characters after JSON object".to_string());
    }

    let has_id_key = find_key_colon(trimmed, "id").is_some();
    let id_raw = extract_json_raw_value(trimmed, "id");
    if has_id_key {
        let Some(ref raw_id) = id_raw else {
            return Ok(Some(
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32600,\"message\":\"Malformed JSON-RPC id\"}}".to_string(),
            ));
        };
        if !is_valid_mcp_request_id(raw_id) {
            return Ok(Some(
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32600,\"message\":\"Invalid MCP JSON-RPC id (must be string or integer)\"}}".to_string(),
            ));
        }
    }

    let jsonrpc_ver = extract_json_str_simple(trimmed, "jsonrpc");
    let method_opt = extract_json_str_simple(trimmed, "method");
    if jsonrpc_ver.as_deref() != Some("2.0") || method_opt.as_deref().map_or(true, |m| m.is_empty()) {
        let id_out = id_raw.as_deref().unwrap_or("null");
        return Ok(Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":-32600,\"message\":\"Invalid Request: requires jsonrpc 2.0 and non-empty method\"}}}}",
            id_out
        )));
    }
    let method = method_opt.unwrap();
    let Some(id) = id_raw else {
        // JSON-RPC Notification (e.g. notifications/initialized) -> no response
        return Ok(None);
    };

    let ok_resp = |result_json: String| -> Result<Option<String>, String> {
        Ok(Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
            id, result_json
        )))
    };
    let err_resp = |code: i32, msg: &str| -> Result<Option<String>, String> {
        Ok(Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":{},\"message\":{}}}}}",
            id,
            code,
            json_escape(msg)
        )))
    };

    match method.as_str() {
        "initialize" => ok_resp(
            "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{\"tools\":{\"listChanged\":false}},\"serverInfo\":{\"name\":\"nanojsllm\",\"version\":\"2.0.0\"}}".to_string()
        ),
        "ping" => ok_resp("{}".to_string()),
        "tools/list" => {
            let tools = concat!(
                "{\"tools\":[",
                "{\"name\":\"nano_generate\",\"description\":\"Generate text locally using NanoJSLLM Pure-Rust SIMD/CUDA/Vulkan engine\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\"},\"max_tokens\":{\"type\":\"integer\"},\"temperature\":{\"type\":\"number\"}},\"required\":[\"prompt\"]}},",
                "{\"name\":\"nano_preflight\",\"description\":\"Inspect any local GGUF or PHOTON v1 model (<3ms zero-copy preflight & hardware tier plan)\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}},",
                "{\"name\":\"nano_backends\",\"description\":\"List available local hardware accelerators (CUDA Tensor Core, Metal, Vulkan SPIR-V, CPU SIMD)\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},",
                "{\"name\":\"nano_pool_status\",\"description\":\"Return live SessionPool & ContinuousBatcher telemetry\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}",
                "]}"
            );
            ok_resp(tools.to_string())
        }
        "tools/call" => {
            let params = extract_json_raw_value(trimmed, "params").unwrap_or_else(|| "{}".to_string());
            let name = extract_json_str_simple(&params, "name").unwrap_or_default();
            let args = extract_json_raw_value(&params, "arguments").unwrap_or_else(|| "{}".to_string());
            match name.as_str() {
                "nano_backends" => {
                    let list = gpu_backend::list_available_backends();
                    let items: Vec<String> = list
                        .iter()
                        .map(|b| {
                            format!(
                                "{{\"kind\":{},\"device\":{},\"vram_mb\":{},\"features\":{}}}",
                                json_escape(b.kind.as_str()),
                                json_escape(&b.device_name),
                                b.vram_mb,
                                json_escape(&b.features)
                            )
                        })
                        .collect();
                    let text = format!("[{}]", items.join(","));
                    ok_resp(format!(
                        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":false}}",
                        json_escape(&text)
                    ))
                }
                "nano_preflight" => {
                    let path = extract_json_str_simple(&args, "path").unwrap_or_default();
                    if let Err(reason) = validate_model_inspect_path(&path) {
                        return err_resp(-32602, &reason);
                    }
                    let rep = gguf_preflight::inspect_model(Path::new(&path));
                    let text = preflight_to_json(&rep);
                    ok_resp(format!(
                        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":false}}",
                        json_escape(&text)
                    ))
                }
                "nano_pool_status" => {
                    let text = pool_status_json.unwrap_or("{\"slot_count\":1,\"mode\":\"stdio\"}");
                    ok_resp(format!(
                        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":false}}",
                        json_escape(text)
                    ))
                }
                "nano_generate" => {
                    let Some(prompt) = extract_json_str_simple(&args, "prompt") else {
                        return err_resp(-32602, "nano_generate requires string 'prompt'");
                    };
                    if prompt.is_empty() {
                        return err_resp(-32602, "nano_generate 'prompt' must be non-empty");
                    }
                    let max_tok = extract_json_f64_simple(&args, "max_tokens")
                        .filter(|v| v.is_finite() && *v >= 1.0)
                        .map(|v| (v.min(4096.0) as usize).clamp(1, 4096))
                        .unwrap_or(128);
                    let temp = extract_json_f64_simple(&args, "temperature")
                        .filter(|v| v.is_finite())
                        .map(|v| (v as f32).clamp(0.0, 2.0))
                        .unwrap_or(0.0);
                    let out_txt = if let Some(gen_fn) = pooled_gen.as_deref_mut() {
                        match gen_fn(&prompt, max_tok, temp) {
                            Ok(t) => t,
                            Err(e) => return err_resp(-32000, &e),
                        }
                    } else {
                        let Some(m) = model else {
                            return err_resp(-32000, "No model loaded in MCP server");
                        };
                        let mut sp = SampleParams::default();
                        sp.temperature = temp;
                        let ids = m.format_prompt(&prompt);
                        if let Some(s_mtx) = session {
                            let mut sess = s_mtx.lock().unwrap_or_else(|e| e.into_inner());
                            let (t, _, _) = m.generate_with_session(&mut sess, &ids, max_tok, &sp, |_| true);
                            t
                        } else {
                            let mut sess = NativeSession::new(m, KvQuant::F32);
                            let (t, _, _) = m.generate_with_session(&mut sess, &ids, max_tok, &sp, |_| true);
                            t
                        }
                    };
                    ok_resp(format!(
                        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":false}}",
                        json_escape(&out_txt)
                    ))
                }
                other => err_resp(-32601, &format!("Unknown MCP tool '{}'", other)),
            }
        }
        other => err_resp(-32601, &format!("Unknown MCP method '{}'", other)),
    }
}

/// Run blocking MCP 2025-03-26 JSON-RPC 2.0 server over stdin/stdout (zero external crates).
pub fn run_mcp_stdio(model: Arc<NativeModel>, kv_quant: KvQuant) -> Result<(), String> {
    let sess = Mutex::new(NativeSession::new(&model, kv_quant));
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut out = stdout.lock();
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    loop {
        buf.clear();
        let mut too_large = false;
        let mut eof = false;
        loop {
            let chunk = reader
                .fill_buf()
                .map_err(|e| format!("MCP stdin read error: {}", e))?;
            if chunk.is_empty() {
                eof = true;
                break;
            }
            if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
                let take = nl + 1;
                if !too_large && buf.len() + take <= MAX_MCP_STDIO_LINE {
                    buf.extend_from_slice(&chunk[..take]);
                } else {
                    too_large = true;
                }
                reader.consume(take);
                break;
            }
            let clen = chunk.len();
            if !too_large && buf.len() + clen <= MAX_MCP_STDIO_LINE {
                buf.extend_from_slice(chunk);
            } else {
                too_large = true;
            }
            reader.consume(clen);
        }
        if eof && buf.is_empty() && !too_large {
            break;
        }
        if too_large {
            let err = "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32600,\"message\":\"MCP stdin frame exceeds 4 MiB limit\"}}";
            let _ = writeln!(out, "{}", err);
            let _ = out.flush();
            continue;
        }
        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s,
            Err(_) => {
                let err = "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32700,\"message\":\"Invalid UTF-8 on MCP stdin\"}}";
                let _ = writeln!(out, "{}", err);
                let _ = out.flush();
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match handle_mcp_jsonrpc(trimmed, Some(&model), Some(&sess), None) {
            Ok(Some(resp)) => {
                writeln!(out, "{}", resp).map_err(|e| format!("MCP stdout write error: {}", e))?;
                let _ = out.flush();
            }
            Ok(None) => {}
            Err(e) => {
                let err = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":{}}}}}",
                    json_escape(&e)
                );
                let _ = writeln!(out, "{}", err);
                let _ = out.flush();
            }
        }
    }
    Ok(())
}

/// Zero-Crate MCP Client (supports both Stdio child process MCP servers and HTTP `/mcp` endpoints).
pub struct McpStdioClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpStdioClient {
    pub fn spawn(program: &str, args: &[&str]) -> Result<Self, String> {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = cmd.spawn().map_err(|e| format!("MCP spawn '{}' failed: {}", program, e))?;
        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("MCP child missing stdin".to_string());
        };
        let Some(stdout_raw) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("MCP child missing stdout".to_string());
        };
        let mut client = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout_raw),
            next_id: 1,
        };
        let init_resp = client.request(
            "initialize",
            "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"clientInfo\":{\"name\":\"nanojsllm\",\"version\":\"2.0.0\"}}",
        )?;
        if extract_json_raw_value(&init_resp, "error").is_some() {
            return Err(format!("MCP initialize rejected: {}", init_resp));
        }
        writeln!(
            client.stdin,
            "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}"
        )
        .map_err(|e| format!("MCP initialized notification write failed: {}", e))?;
        client
            .stdin
            .flush()
            .map_err(|e| format!("MCP initialized notification flush failed: {}", e))?;
        Ok(client)
    }

    pub fn request(&mut self, method: &str, params_json: &str) -> Result<String, String> {
        let id = self.next_id;
        self.next_id += 1;
        let params_clean = if params_json.trim().is_empty() { "{}" } else { params_json };
        let line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":{},\"params\":{}}}",
            id,
            json_escape(method),
            params_clean
        );
        writeln!(self.stdin, "{}", line).map_err(|e| format!("MCP write failed: {}", e))?;
        self.stdin.flush().map_err(|e| format!("MCP flush failed: {}", e))?;
        let want_id = id.to_string();
        for _ in 0..256 {
            let mut resp = String::new();
            let n = self.stdout.read_line(&mut resp).map_err(|e| format!("MCP read failed: {}", e))?;
            if n == 0 {
                return Err("MCP server closed stdout".to_string());
            }
            let trimmed = resp.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Skip server-initiated JSON-RPC notifications (no matching id)
            let got_id = extract_json_raw_value(trimmed, "id");
            if got_id.as_deref() == Some(want_id.as_str()) {
                return Ok(trimmed.to_string());
            }
        }
        Err("MCP server did not reply with matching response id".to_string())
    }

    pub fn list_tools(&mut self) -> Result<String, String> {
        self.request("tools/list", "{}")
    }

    pub fn call_tool(&mut self, name: &str, arguments_json: &str) -> Result<String, String> {
        let args_clean = if arguments_json.trim().is_empty() { "{}" } else { arguments_json };
        let params = format!(
            "{{\"name\":{},\"arguments\":{}}}",
            json_escape(name),
            args_clean
        );
        self.request("tools/call", &params)
    }
}

impl Drop for McpStdioClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn decode_http_chunked(body: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < body.len() {
        let Some(rel) = body[i..].windows(2).position(|w| w == b"\r\n") else {
            return Err("Malformed chunked HTTP response".to_string());
        };
        let sz_line = std::str::from_utf8(&body[i..i + rel]).map_err(|_| "Invalid chunk size UTF-8".to_string())?;
        let hex = sz_line.split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| "Invalid chunk size hex".to_string())?;
        i += rel + 2;
        if sz == 0 {
            break;
        }
        if out.len().saturating_add(sz) > MAX_MCP_HTTP_RESP {
            return Err("MCP HTTP chunked response exceeds 16 MiB limit".to_string());
        }
        if i + sz + 2 > body.len() {
            return Err("Truncated chunked HTTP response".to_string());
        }
        out.extend_from_slice(&body[i..i + sz]);
        i += sz + 2;
    }
    Ok(out)
}

/// Zero-Crate HTTP/1.1 MCP JSON-RPC client (`http://host:port/mcp`).
pub fn mcp_http_call(addr: &str, path: &str, method: &str, params_json: &str) -> Result<String, String> {
    let host = addr.strip_prefix("http://").unwrap_or(addr).trim();
    if host.is_empty() || host.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'/' || b == b'\\') {
        return Err("Invalid MCP HTTP address".to_string());
    }
    if !path.starts_with('/') || path.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("Invalid MCP HTTP path".to_string());
    }
    let params_clean = if params_json.trim().is_empty() { "{}" } else { params_json };
    let body = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":{},\"params\":{}}}",
        json_escape(method),
        params_clean
    );
    let mut stream = TcpStream::connect(host).map_err(|e| format!("MCP HTTP connect {} failed: {}", host, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json, text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path,
        host,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).map_err(|e| format!("MCP HTTP write failed: {}", e))?;
    let mut raw_bytes = Vec::new();
    stream
        .take((MAX_MCP_HTTP_RESP + 65_536) as u64)
        .read_to_end(&mut raw_bytes)
        .map_err(|e| format!("MCP HTTP read failed: {}", e))?;
    let Some(hdr_end) = raw_bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("Malformed MCP HTTP response (missing headers)".to_string());
    };
    let hdr_str = std::str::from_utf8(&raw_bytes[..hdr_end])
        .map_err(|_| "Invalid UTF-8 in MCP HTTP headers".to_string())?;
    let status_line = hdr_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!("MCP HTTP error status {}", status_code));
    }
    let is_chunked = hdr_str
        .lines()
        .skip(1)
        .any(|l| {
            let ll = l.to_ascii_lowercase();
            ll.starts_with("transfer-encoding:") && ll.contains("chunked")
        });
    let body_bytes = &raw_bytes[hdr_end + 4..];
    let decoded = if is_chunked {
        decode_http_chunked(body_bytes)?
    } else {
        let mut cl_limit = body_bytes.len();
        for l in hdr_str.lines().skip(1) {
            if let Some((k, v)) = l.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    if let Ok(cl) = v.trim().parse::<usize>() {
                        cl_limit = cl.min(body_bytes.len());
                    }
                }
            }
        }
        if cl_limit > MAX_MCP_HTTP_RESP {
            return Err("MCP HTTP response exceeds 16 MiB limit".to_string());
        }
        body_bytes[..cl_limit].to_vec()
    };
    String::from_utf8(decoded)
        .map(|s| s.trim().to_string())
        .map_err(|_| "Invalid UTF-8 in MCP HTTP response body".to_string())
}

// ---- Minimal zero-crate depth-aware JSON field helpers ----

fn find_key_colon(json: &str, key: &str) -> Option<usize> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    let needle = format!("\"{}\"", key);
    let nb = needle.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc { esc = false; }
            else if b == b'\\' { esc = true; }
            else if b == b'"' { in_str = false; }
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
            if depth <= 0 {
                return None;
            }
            i += 1;
            continue;
        }
        if depth == 1 && b == b'"' && i + nb.len() <= bytes.len() && &bytes[i..i + nb.len()] == nb {
            let mut j = i + nb.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
                return Some(j);
            }
        }
        if b == b'"' { in_str = true; }
        i += 1;
    }
    None
}

fn extract_json_str_simple(json: &str, key: &str) -> Option<String> {
    let start = find_key_colon(json, key)?;
    parse_json_str_at(json, start).map(|(s, _)| s)
}

fn extract_json_f64_simple(json: &str, key: &str) -> Option<f64> {
    let raw = extract_json_raw_value(json, key)?;
    raw.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn is_valid_json_number(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let mut i = 0usize;
    if b[i] == b'-' {
        i += 1;
        if i >= b.len() { return false; }
    }
    if b[i] == b'0' {
        i += 1;
    } else if b[i].is_ascii_digit() {
        while i < b.len() && b[i].is_ascii_digit() { i += 1; }
    } else {
        return false;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        if i >= b.len() || !b[i].is_ascii_digit() { return false; }
        while i < b.len() && b[i].is_ascii_digit() { i += 1; }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') { i += 1; }
        if i >= b.len() || !b[i].is_ascii_digit() { return false; }
        while i < b.len() && b[i].is_ascii_digit() { i += 1; }
    }
    i == b.len()
}

pub(crate) fn extract_json_raw_value_at(json: &str, start: usize) -> Option<String> {
    let b = json.as_bytes();
    if start >= b.len() {
        return None;
    }
    match b[start] {
        b'"' => {
            let (_, end) = parse_json_str_at(json, start)?;
            Some(json[start..end].to_string())
        }
        b'{' | b'[' => {
            let mut i = start;
            let mut stack: Vec<u8> = Vec::with_capacity(16);
            let mut in_str = false;
            let mut esc = false;
            while i < b.len() {
                let c = b[i];
                if in_str {
                    if esc { esc = false; }
                    else if c == b'\\' { esc = true; }
                    else if c == b'"' { in_str = false; }
                } else {
                    match c {
                        b'"' => in_str = true,
                        b'{' => stack.push(b'}'),
                        b'[' => stack.push(b']'),
                        b'}' | b']' => {
                            if stack.pop() != Some(c) {
                                return None;
                            }
                            if stack.is_empty() {
                                return Some(json[start..=i].to_string());
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                i += 1;
            }
            let tok = &json[start..i];
            if tok == "true" || tok == "false" || tok == "null" || is_valid_json_number(tok) {
                Some(tok.to_string())
            } else {
                None
            }
        }
    }
}

pub(crate) fn extract_json_raw_value(json: &str, key: &str) -> Option<String> {
    let start = find_key_colon(json, key)?;
    extract_json_raw_value_at(json, start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn mcp_jsonrpc_lifecycle_and_tool_calling_extraction() {
        // 1. Tool call extraction
        let calls = extract_tool_calls(
            "Checking port...\n<tool_call>{\"name\":\"net_check\",\"arguments\":{\"port\":8080}}</tool_call>",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "net_check");
        assert!(calls[0].arguments_json.contains("8080"));
        let tc_json = tool_calls_to_json(&calls);
        assert!(tc_json.contains("\"type\":\"function\""));

        // 2. MCP 2025-03-26 JSON-RPC lifecycle
        let init = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}",
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(init.contains("\"protocolVersion\":\"2025-03-26\""));

        // Notification returns None
        let notif = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}",
            None,
            None,
            None,
        )
        .unwrap();
        assert!(notif.is_none());

        let list = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}",
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(list.contains("nano_generate") && list.contains("nano_backends"));

        let backends = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"nano_backends\",\"arguments\":{}}}",
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(backends.contains("\"isError\":false") && backends.contains("cpu"));

        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if model_path.exists() {
            let m = Arc::new(NativeModel::load_gguf(&model_path).expect("load js-nano"));
            let gen = handle_mcp_jsonrpc(
                "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"nano_generate\",\"arguments\":{\"prompt\":\"hi\",\"max_tokens\":8}}}",
                Some(&m),
                None,
                None,
            )
            .unwrap()
            .unwrap();
            assert!(gen.contains("\"isError\":false") && gen.contains("\"text\":"));
        }
    }

    #[test]
    fn mcp_security_utf8_crlf_path_and_jsonrpc_edge_cases() {
        // 1. CRLF HTTP header injection rejected
        assert!(mcp_http_call("127.0.0.1:1", "/mcp\r\nX-Injected: 1", "ping", "{}").is_err());
        assert!(mcp_http_call("127.0.0.1:1\r\nHost: evil", "/mcp", "ping", "{}").is_err());

        // 2. Path traversal / UNC / non-model extensions rejected
        assert!(validate_model_inspect_path(r"\\attacker\share\x.gguf").is_err());
        assert!(validate_model_inspect_path("../secret.gguf").is_err());
        assert!(validate_model_inspect_path("/etc/passwd").is_err());
        assert!(validate_model_inspect_path("model/js-nano.q4_0.gguf").is_ok());

        // 3. UTF-8 backslash escape `\\あ` never panics & decodes cleanly
        let r = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{\"name\":\"nano_preflight\",\"arguments\":{\"path\":\"\\\\あ.txt\"}}}",
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(r.contains("-32602"));

        // 4. Depth-aware key lookup + invalid id:null / mismatched brackets rejected
        let r_null = handle_mcp_jsonrpc("{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"ping\"}", None, None, None)
            .unwrap()
            .unwrap();
        assert!(r_null.contains("-32600"));
        assert!(handle_mcp_jsonrpc("{\"jsonrpc\":\"2.0\",\"id\":1,\"params\":{]}", None, None, None).is_err());
        // Nested "id" inside params must NOT make a notification look like a request!
        let nested_notif = handle_mcp_jsonrpc(
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\",\"params\":{\"id\":99}}",
            None,
            None,
            None,
        )
        .unwrap();
        assert!(nested_notif.is_none());

        // 5. Fenced + double-encoded string arguments in extract_tool_calls
        let calls = extract_tool_calls(
            "```json\n{\"name\":\"search\",\"arguments\":\"{\\\"q\\\":\\\"rust\\\"}\"}\n```",
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(calls[0].arguments_json, "{\"q\":\"rust\"}");
    }
}
