//! Bare-Metal Ring-0 Autonomous Layer (`llm.asm`-inspired zero-reboot live environment):
//! - In-memory RAMFS (`/ram/*`) for live tool/script/note storage without an OS filesystem
//! - Safe `#![no_std]` NanoScript expression & micro-script evaluator (math, variables, loops, RAMFS I/O)
//! - Autonomous `[TOOL:...]` parser & dispatcher so the bare-metal LLM can inspect hardware,
//!   run benchmarks, read/write RAMFS, evaluate scripts, and drive the machine directly at Ring-0!

#![allow(dead_code)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Bare-metal RAM filesystem (zero OS, instant O(log N) read/write/delete).
pub struct RamFs {
    files: BTreeMap<String, Vec<u8>>,
}

impl RamFs {
    pub fn new() -> Self {
        let mut fs = Self {
            files: BTreeMap::new(),
        };
        fs.write(
            "welcome.ns",
            b"# NanoScript bare-metal demo\nlet a = 21\nlet b = 2\nprint a * b\n",
        );
        fs
    }

    pub fn write(&mut self, name: &str, data: &[u8]) {
        let clean = name.trim().trim_start_matches('/');
        if clean.is_empty() {
            return;
        }
        self.files.insert(String::from(clean), data.to_vec());
    }

    pub fn read(&self, name: &str) -> Option<&[u8]> {
        self.files.get(name.trim_start_matches('/')).map(|v| v.as_slice())
    }

    pub fn remove(&mut self, name: &str) -> bool {
        self.files.remove(name.trim_start_matches('/')).is_some()
    }

    pub fn list(&self) -> Vec<(String, usize)> {
        self.files.iter().map(|(k, v)| (k.clone(), v.len())).collect()
    }
}

/// Safe `#![no_std]` NanoScript micro-interpreter for live zero-reboot bare-metal automation.
/// Supports:
/// - `let x = <expr>`
/// - `print <expr>`
/// - `repeat <N> { stmt; stmt }`
/// - Arithmetic `+ - * / % ( )` on 64-bit signed integers with zero panic on div-by-zero!
pub struct NanoScriptVm {
    pub vars: BTreeMap<String, i64>,
    pub output: String,
    steps: usize,
}

const MAX_VM_DEPTH: usize = 64;

/// Split statements on `;` (and optionally `,`) ONLY at brace depth 0 so
/// `repeat 3 { let a = a + 1; print a }` and nested `repeat` blocks parse accurately.
fn split_top_level(s: &str, also_comma: bool) -> Result<Vec<&str>, String> {
    let mut out = Vec::new();
    let mut depth: i32 = 0;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(String::from("Unexpected '}'"));
                }
            }
            ';' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            ',' if also_comma && depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(String::from("Unclosed '{'"));
    }
    out.push(&s[start..]);
    Ok(out)
}

fn is_valid_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl NanoScriptVm {
    pub fn new() -> Self {
        Self {
            vars: BTreeMap::new(),
            output: String::new(),
            steps: 0,
        }
    }

    pub fn eval_script(&mut self, code: &str) -> Result<String, String> {
        self.output.clear();
        self.steps = 0;
        let mut last_val: Option<i64> = None;
        for raw_line in code.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            for stmt in split_top_level(line, false)? {
                let s = stmt.trim();
                if s.is_empty() {
                    continue;
                }
                if let Some(v) = self.exec_stmt(s, 0)? {
                    last_val = Some(v);
                }
            }
        }
        if self.output.is_empty() {
            if let Some(v) = last_val {
                return Ok(format!("{}", v));
            }
        }
        Ok(self.output.trim_end().into())
    }

    fn exec_stmt(&mut self, s: &str, depth: usize) -> Result<Option<i64>, String> {
        if depth > MAX_VM_DEPTH {
            return Err(String::from("NanoScript recursion depth exceeded"));
        }
        self.steps += 1;
        if self.steps > 10_000 {
            return Err(String::from("NanoScript step budget exceeded (10000)"));
        }
        if let Some(rest) = s.strip_prefix("let ") {
            let eq = rest.find('=').ok_or_else(|| String::from("Expected '=' in let"))?;
            let name = rest[..eq].trim();
            if !is_valid_ident(name) {
                return Err(format!("Invalid variable name '{}'", name));
            }
            let val = self.eval_expr(rest[eq + 1..].trim())?;
            self.vars.insert(String::from(name), val);
            return Ok(Some(val));
        }
        if let Some(rest) = s.strip_prefix("print ") {
            let val = self.eval_expr(rest.trim())?;
            self.output.push_str(&format!("{}\n", val));
            return Ok(Some(val));
        }
        if let Some(rest) = s.strip_prefix("repeat ") {
            let lbrace = rest.find('{').ok_or_else(|| String::from("Expected '{' in repeat"))?;
            let mut bdepth = 0i32;
            let mut rbrace = None;
            for (idx, ch) in rest[lbrace..].char_indices() {
                if ch == '{' {
                    bdepth += 1;
                } else if ch == '}' {
                    bdepth -= 1;
                    if bdepth == 0 {
                        rbrace = Some(lbrace + idx);
                        break;
                    }
                }
            }
            let rbrace = rbrace.ok_or_else(|| String::from("Expected '}' in repeat"))?;
            if !rest[rbrace + 1..].trim().is_empty() {
                return Err(String::from("Unexpected trailing tokens after repeat block"));
            }
            let count = self.eval_expr(rest[..lbrace].trim())?.clamp(0, 1000) as usize;
            let body = &rest[lbrace + 1..rbrace];
            let sub_stmts = split_top_level(body, true)?;
            let mut last = None;
            for _ in 0..count {
                for sub in &sub_stmts {
                    let st = sub.trim();
                    if !st.is_empty() {
                        last = self.exec_stmt(st, depth + 1)?;
                    }
                }
            }
            return Ok(last);
        }
        let v = self.eval_expr(s)?;
        Ok(Some(v))
    }

    pub fn eval_expr(&self, expr: &str) -> Result<i64, String> {
        let tokens = tokenize_expr(expr)?;
        let mut idx = 0;
        let val = self.parse_add(&tokens, &mut idx, 0)?;
        if idx != tokens.len() {
            return Err(format!("Unexpected token '{}'", tokens[idx]));
        }
        Ok(val)
    }

    fn parse_add(&self, toks: &[String], idx: &mut usize, depth: usize) -> Result<i64, String> {
        if depth > MAX_VM_DEPTH {
            return Err(String::from("Expression recursion depth exceeded"));
        }
        let mut lhs = self.parse_mul(toks, idx, depth + 1)?;
        while *idx < toks.len() {
            match toks[*idx].as_str() {
                "+" => {
                    *idx += 1;
                    lhs = lhs.wrapping_add(self.parse_mul(toks, idx, depth + 1)?);
                }
                "-" => {
                    *idx += 1;
                    lhs = lhs.wrapping_sub(self.parse_mul(toks, idx, depth + 1)?);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&self, toks: &[String], idx: &mut usize, depth: usize) -> Result<i64, String> {
        if depth > MAX_VM_DEPTH {
            return Err(String::from("Expression recursion depth exceeded"));
        }
        let mut lhs = self.parse_atom(toks, idx, depth + 1)?;
        while *idx < toks.len() {
            match toks[*idx].as_str() {
                "*" => {
                    *idx += 1;
                    lhs = lhs.wrapping_mul(self.parse_atom(toks, idx, depth + 1)?);
                }
                "/" => {
                    *idx += 1;
                    let rhs = self.parse_atom(toks, idx, depth + 1)?;
                    if rhs == 0 {
                        return Err(String::from("Division by zero"));
                    }
                    lhs = lhs.wrapping_div(rhs);
                }
                "%" => {
                    *idx += 1;
                    let rhs = self.parse_atom(toks, idx, depth + 1)?;
                    if rhs == 0 {
                        return Err(String::from("Modulo by zero"));
                    }
                    lhs = lhs.wrapping_rem(rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_atom(&self, toks: &[String], idx: &mut usize, depth: usize) -> Result<i64, String> {
        if depth > MAX_VM_DEPTH {
            return Err(String::from("Expression recursion depth exceeded"));
        }
        if *idx >= toks.len() {
            return Err(String::from("Unexpected end of expression"));
        }
        let t = toks[*idx].as_str();
        if t == "+" {
            *idx += 1;
            return self.parse_atom(toks, idx, depth + 1);
        }
        if t == "-" {
            *idx += 1;
            if *idx < toks.len() && toks[*idx] == "9223372036854775808" {
                *idx += 1;
                return Ok(i64::MIN);
            }
            return Ok(self.parse_atom(toks, idx, depth + 1)?.wrapping_neg());
        }
        if t == "(" {
            *idx += 1;
            let v = self.parse_add(toks, idx, depth + 1)?;
            if *idx >= toks.len() || toks[*idx] != ")" {
                return Err(String::from("Missing ')'"));
            }
            *idx += 1;
            return Ok(v);
        }
        *idx += 1;
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            return i64::from_str_radix(hex, 16).map_err(|_| format!("Invalid hex '{}'", t));
        }
        if let Ok(n) = t.parse::<i64>() {
            return Ok(n);
        }
        self.vars
            .get(t)
            .copied()
            .ok_or_else(|| format!("Undefined variable '{}'", t))
    }
}

fn tokenize_expr(s: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if matches!(c, b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')') {
            out.push(String::from(core::str::from_utf8(&b[i..i + 1]).unwrap_or("")));
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        if i == start {
            return Err(format!("Unexpected character '{}'", c as char));
        }
        out.push(String::from(core::str::from_utf8(&b[start..i]).unwrap_or("")));
    }
    Ok(out)
}

/// Extract `[TOOL:name args...]` command from bare-metal LLM output for autonomous Ring-0 execution.
pub fn extract_ring0_tool(text: &str) -> Option<(String, String)> {
    let start = text.find("[TOOL:")?;
    let rest = &text[start + 6..];
    let end = rest.find(']')?;
    let body = rest[..end].trim();
    if body.is_empty() {
        return None;
    }
    if let Some(sp) = body.find(|c: char| c.is_ascii_whitespace()) {
        Some((String::from(&body[..sp]), String::from(body[sp..].trim())))
    } else {
        Some((String::from(body), String::new()))
    }
}
