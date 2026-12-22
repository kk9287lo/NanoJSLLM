//! 100% Pure-Rust Zero-Node, Zero-Crate Local AI Services:
//!   1. `NativeRag`       - Offline Hybrid BM25 + TF-IDF Cosine RAG (English + CJK unigram/bigram tokenizer)
//!   2. `NativeWorkspace` - Symlink/ADS/Device-safe Code/Agent Workspace + Undo + Zero-Crate PKZIP32 + Safe Sandbox
//!   3. `NativeEditor`    - Zero-copy GGUF & PHOTON v1 Tensor Inspector, NaN/Inf Diagnostics & Direct `native_train` QLoRA/DoRA
//!   4. `NativeMesh`      - Abortable Multi-Model Council + SSD-Backed Claude-Style Agent Team (`SsdCacheStore` + Safe HTTP/1.1)
//!   5. `compact_messages_native` - Fast idempotent extractive context compactor (zero Node.js)

#![cfg_attr(not(windows), allow(dead_code))]

use crate::gguf_preflight;
use crate::native_llm::{NativeModel, NativeSession};
use crate::native_spec::{KvQuant, SampleParams};
use crate::native_train::{self, TrainConfig, TrainedLora};
use crate::ssd_cache::SsdCacheStore;
use crate::uefi_builder::crc32_ieee;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static RUN_TAG_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// 1. Offline Hybrid BM25 + TF-IDF Cosine RAG (Unicode + CJK Unigram/Bigram Aware)
// ============================================================================

#[derive(Clone, Debug)]
struct RagChunk {
    source: String,
    text: String,
    tf: HashMap<String, u32>,
    len: usize,
    norm: f32,
}

pub struct NativeRag {
    docs: HashSet<String>,
    chunks: Vec<RagChunk>,
    df: HashMap<String, u32>,
    total_len: usize,
}

impl NativeRag {
    pub fn new() -> Self {
        Self {
            docs: HashSet::new(),
            chunks: Vec::new(),
            df: HashMap::new(),
            total_len: 0,
        }
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.docs.len(), self.chunks.len())
    }

    pub fn clear(&mut self) {
        self.docs.clear();
        self.chunks.clear();
        self.df.clear();
        self.total_len = 0;
    }

    /// Remove all existing chunks for `source` cleanly before re-indexing (prevents df/chunk inflation).
    pub fn remove_source(&mut self, source: &str) {
        if !self.docs.remove(source) {
            return;
        }
        let mut kept = Vec::with_capacity(self.chunks.len());
        for ch in self.chunks.drain(..) {
            if ch.source == source {
                self.total_len = self.total_len.saturating_sub(ch.len);
                for k in ch.tf.keys() {
                    if let Some(cnt) = self.df.get_mut(k) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            self.df.remove(k);
                        }
                    }
                }
            } else {
                kept.push(ch);
            }
        }
        self.chunks = kept;
    }

    pub fn add_text(&mut self, source: &str, content: &str) -> usize {
        self.remove_source(source);
        if content.trim().is_empty() {
            return 0;
        }
        let pieces = split_rag_chunks(content, 620, 100);
        let mut added = 0usize;
        for piece in pieces {
            let toks = tokenize_unicode_cjk(&piece);
            if toks.is_empty() {
                continue;
            }
            let mut tf: HashMap<String, u32> = HashMap::new();
            for t in &toks {
                *tf.entry(t.clone()).or_insert(0) += 1;
            }
            for k in tf.keys() {
                *self.df.entry(k.clone()).or_insert(0) += 1;
            }
            let norm = tf
                .values()
                .map(|&v| {
                    let f = v as f32;
                    f * f
                })
                .sum::<f32>()
                .sqrt()
                .max(1.0);
            self.total_len += toks.len();
            self.chunks.push(RagChunk {
                source: source.to_string(),
                text: piece,
                tf,
                len: toks.len(),
                norm,
            });
            added += 1;
        }
        if added > 0 {
            self.docs.insert(source.to_string());
        }
        added
    }

    pub fn add_file(&mut self, path: &Path) -> Result<usize, String> {
        let meta = fs::metadata(path).map_err(|e| format!("Cannot read {}: {}", path.display(), e))?;
        if meta.len() > 4 * 1024 * 1024 {
            return Err(format!("Skipped {} (> 4 MB limit)", path.display()));
        }
        let raw = fs::read(path).map_err(|e| format!("Read failed {}: {}", path.display(), e))?;
        if raw.iter().take(1024).any(|&b| b == 0) {
            return Err(format!("Skipped binary file {}", path.display()));
        }
        let txt = String::from_utf8_lossy(&raw);
        let label = path.to_string_lossy().replace('\\', "/");
        Ok(self.add_text(&label, &txt))
    }

    pub fn add_files(&mut self, paths: &[PathBuf]) -> (usize, usize) {
        let mut files_ok = 0usize;
        let mut chunks_added = 0usize;
        for p in paths {
            if let Ok(n) = self.add_file(p) {
                if n > 0 {
                    files_ok += 1;
                    chunks_added += n;
                }
            }
        }
        (files_ok, chunks_added)
    }

    pub fn add_folder(&mut self, dir: &Path) -> (usize, usize) {
        let mut collected = Vec::new();
        collect_text_files(dir, dir, 0, 256, &mut collected);
        let mut files_ok = 0usize;
        let mut chunks_added = 0usize;
        for (rel, full) in collected {
            // Check size cap BEFORE reading file into RAM (prevents OOM on multi-GB logs/CSVs)
            let Ok(meta) = fs::symlink_metadata(&full) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 2 * 1024 * 1024 {
                continue;
            }
            if let Ok(raw) = fs::read(&full) {
                if !raw.iter().take(1024).any(|&b| b == 0) {
                    let n = self.add_text(&rel, &String::from_utf8_lossy(&raw));
                    if n > 0 {
                        files_ok += 1;
                        chunks_added += n;
                    }
                }
            }
        }
        (files_ok, chunks_added)
    }

    /// Hybrid BM25 + TF-IDF Cosine retrieval.
    pub fn query(&self, q: &str, top_k: usize) -> Vec<(String, String, f32)> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let qtoks = tokenize_unicode_cjk(q);
        if qtoks.is_empty() {
            return Vec::new();
        }
        let mut qtf: HashMap<String, u32> = HashMap::new();
        for t in &qtoks {
            *qtf.entry(t.clone()).or_insert(0) += 1;
        }
        let n_docs = self.chunks.len() as f32;
        let avg_len = (self.total_len as f32 / n_docs).max(1.0);
        let qnorm = qtf
            .values()
            .map(|&v| (v as f32) * (v as f32))
            .sum::<f32>()
            .sqrt()
            .max(1.0);

        let k1 = 1.5f32;
        let b = 0.75f32;
        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (idx, ch) in self.chunks.iter().enumerate() {
            let mut bm25 = 0.0f32;
            let mut dot = 0.0f32;
            for (term, &qf) in &qtf {
                let Some(&tf_u) = ch.tf.get(term) else {
                    continue;
                };
                let tf = tf_u as f32;
                let df = self.df.get(term).copied().unwrap_or(1) as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
                let denom = tf + k1 * (1.0 - b + b * (ch.len as f32 / avg_len));
                bm25 += idf * (tf * (k1 + 1.0)) / denom;
                dot += tf * (qf as f32);
            }
            if bm25 > 0.0 {
                let cos = (dot / (ch.norm * qnorm)).clamp(0.0, 1.0);
                let hybrid = bm25 * 0.7 + cos * 1.5;
                scored.push((idx, hybrid));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
            .into_iter()
            .take(top_k)
            .map(|(i, s)| {
                let c = &self.chunks[i];
                (c.source.clone(), c.text.clone(), s)
            })
            .collect()
    }

    pub fn build_context(&self, q: &str, top_k: usize) -> String {
        let hits = self.query(q, top_k);
        if hits.is_empty() {
            return String::new();
        }
        let mut out = String::from("[Offline RAG Context]\n");
        for (i, (src, text, score)) in hits.iter().enumerate() {
            out.push_str(&format!("[{}] ({} | {:.2})\n{}\n\n", i + 1, src, score, text.trim()));
        }
        out
    }
}

fn split_rag_chunks(text: &str, max_chars: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_string()];
    }
    let min_step = max_chars.saturating_sub(overlap).max(1).min((max_chars / 2).max(1));
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = (start + max_chars).min(chars.len());
        if end < chars.len() {
            let search_lo = start + max_chars / 2;
            for k in (search_lo..end).rev() {
                if matches!(chars[k], '\n' | '.' | '。' | '!' | '?' | '！' | '？') {
                    end = k + 1;
                    break;
                }
            }
        }
        let s: String = chars[start..end].iter().collect();
        if !s.trim().is_empty() {
            out.push(s);
        }
        if end >= chars.len() {
            break;
        }
        start = end.saturating_sub(overlap).max(start + min_step);
        if start >= end {
            start = end;
        }
    }
    out
}

fn is_cjk(c: char) -> bool {
    let u = c as u32;
    (0x3040..=0x30FF).contains(&u)
        || (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0xAC00..=0xD7AF).contains(&u)
}

fn tokenize_unicode_cjk(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_word = |w: &mut String, out: &mut Vec<String>| {
        if !w.is_empty() {
            out.push(w.to_lowercase());
            w.clear();
        }
    };
    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        for &c in run.iter() {
            out.push(c.to_string());
        }
        if run.len() >= 2 {
            for win in run.windows(2) {
                let mut bg = String::with_capacity(6);
                bg.push(win[0]);
                bg.push(win[1]);
                out.push(bg);
            }
        }
        run.clear();
    };

    for ch in s.chars() {
        if is_cjk(ch) {
            flush_word(&mut word, &mut out);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk_run, &mut out);
            word.push(ch);
        } else {
            flush_word(&mut word, &mut out);
            flush_cjk(&mut cjk_run, &mut out);
        }
    }
    flush_word(&mut word, &mut out);
    flush_cjk(&mut cjk_run, &mut out);
    out
}

fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | "dist" | ".nano-shell" | "__pycache__" | ".venv"
    )
}

fn collect_text_files(
    root: &Path,
    cur: &Path,
    depth: usize,
    limit: usize,
    out: &mut Vec<(String, PathBuf)>,
) {
    if depth > 6 || out.len() >= limit {
        return;
    }
    let Ok(rd) = fs::read_dir(cur) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if out.len() >= limit {
            break;
        }
        // Use symlink_metadata (never follow symlinks/junctions!) to prevent loops & root escapes
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if meta.is_dir() {
            if !is_ignored_dir(name) && !name.starts_with('.') {
                collect_text_files(root, &p, depth + 1, limit, out);
            }
        } else if meta.is_file() {
            let ext = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(
                ext.as_str(),
                "gguf" | "photon" | "safetensors" | "bin" | "exe" | "dll" | "so" | "dylib" | "png" | "jpg" | "jpeg" | "gif" | "zip" | "img" | "efi" | "pdf" | "mp4" | "wav" | "wasm"
            ) {
                continue;
            }
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
}

// ============================================================================
// 2. Pure-Rust Code / Agent Workspace + Zero-Crate PKZIP32 + Safe Eval Sandbox
// ============================================================================

fn is_windows_reserved_stem(part: &str) -> bool {
    let stem = part.split('.').next().unwrap_or("");
    let up = stem.to_ascii_uppercase();
    matches!(up.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((up.starts_with("COM") || up.starts_with("LPT"))
            && up.len() == 4
            && matches!(up.as_bytes()[3], b'1'..=b'9'))
}

struct UndoEntry {
    rel: String,
    previous: Option<Vec<u8>>,
}

pub struct NativeWorkspace {
    root: Option<PathBuf>,
    files: Vec<String>,
    undo_stack: Vec<UndoEntry>,
}

impl NativeWorkspace {
    pub fn new() -> Self {
        Self {
            root: None,
            files: Vec::new(),
            undo_stack: Vec::new(),
        }
    }

    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    pub fn open(&mut self, dir: &Path) -> Result<(String, usize, String), String> {
        let canon = fs::canonicalize(dir).map_err(|e| format!("Workspace open failed: {}", e))?;
        if !canon.is_dir() {
            return Err(format!("Not a directory: {}", canon.display()));
        }
        let mut items = Vec::new();
        collect_text_files(&canon, &canon, 0, 500, &mut items);
        self.files = items.into_iter().map(|(rel, _)| rel).collect();
        self.root = Some(canon.clone());
        // Always clear undo stack when switching workspace root (prevents cross-workspace overwrite/deletion!)
        self.undo_stack.clear();
        Ok((
            canon.to_string_lossy().to_string(),
            self.files.len(),
            self.files.join("\n"),
        ))
    }

    fn resolve_safe(&self, rel: &str) -> Result<(String, PathBuf), String> {
        let root = self
            .root
            .as_ref()
            .ok_or_else(|| "No workspace folder open. Open a folder first.".to_string())?;
        let trimmed = rel.trim().trim_start_matches("./").trim_start_matches(".\\");
        if trimmed.is_empty() {
            return Err("Empty workspace file path".to_string());
        }
        let p = Path::new(trimmed);
        let mut norm_parts = Vec::new();
        for c in p.components() {
            match c {
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("Path traversal blocked: {}", rel));
                }
                Component::CurDir => {}
                Component::Normal(os) => {
                    let s = os.to_string_lossy();
                    if s.is_empty()
                        || s.contains(':')
                        || s.ends_with('.')
                        || s.ends_with(' ')
                        || s.chars().any(|ch| ch.is_control())
                        || is_windows_reserved_stem(&s)
                    {
                        return Err(format!("Illegal or reserved workspace filename: {}", rel));
                    }
                    norm_parts.push(s.to_string());
                }
            }
        }
        if norm_parts.is_empty() {
            return Err("Empty workspace file path".to_string());
        }
        // Reject symlinks on every existing prefix component & verify deepest existing ancestor stays inside `root`
        let mut cur = root.clone();
        let mut deepest_existing = root.clone();
        for part in &norm_parts {
            cur.push(part);
            if let Ok(meta) = fs::symlink_metadata(&cur) {
                if meta.file_type().is_symlink() {
                    return Err(format!("Symlink escape blocked: {}", rel));
                }
                deepest_existing = cur.clone();
            }
        }
        let canon_anc = fs::canonicalize(&deepest_existing)
            .map_err(|e| format!("Workspace path canonicalize failed: {}", e))?;
        if !canon_anc.starts_with(root) {
            return Err(format!("Workspace root escape blocked: {}", rel));
        }
        Ok((norm_parts.join("/"), cur))
    }

    pub fn read(&self, rel: &str) -> Result<(String, String), String> {
        let (norm_rel, full) = self.resolve_safe(rel)?;
        let meta = fs::symlink_metadata(&full)
            .map_err(|e| format!("Stat failed {}: {}", norm_rel, e))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(format!("Not a regular file: {}", norm_rel));
        }
        if meta.len() > 4 * 1024 * 1024 {
            return Err(format!("File too large to display ({} bytes)", meta.len()));
        }
        let raw = fs::read(&full).map_err(|e| format!("Read failed {}: {}", norm_rel, e))?;
        Ok((norm_rel, String::from_utf8_lossy(&raw).to_string()))
    }

    pub fn write(&mut self, rel: &str, content: &str) -> Result<(String, usize, String), String> {
        let (norm_rel, full) = self.resolve_safe(rel)?;
        let prev = fs::read(&full).ok();
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating parent dir: {}", e))?;
        }
        fs::write(&full, content.as_bytes())
            .map_err(|e| format!("Write failed {}: {}", norm_rel, e))?;
        self.undo_stack.push(UndoEntry {
            rel: norm_rel.clone(),
            previous: prev,
        });
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
        if !self.files.contains(&norm_rel) {
            self.files.push(norm_rel.clone());
            self.files.sort();
        }
        Ok((norm_rel, content.len(), self.files.join("\n")))
    }

    pub fn undo(&mut self) -> Result<String, String> {
        let ent = self
            .undo_stack
            .pop()
            .ok_or_else(|| "Undo stack is empty.".to_string())?;
        let (_, full) = self.resolve_safe(&ent.rel)?;
        match ent.previous {
            Some(bytes) => {
                fs::write(&full, &bytes)
                    .map_err(|e| format!("Undo restore failed {}: {}", ent.rel, e))?;
                Ok(format!("Undid edit to {} ({} bytes restored)", ent.rel, bytes.len()))
            }
            None => {
                let _ = fs::remove_file(&full);
                self.files.retain(|f| f != &ent.rel);
                Ok(format!("Undid creation of {}", ent.rel))
            }
        }
    }

    pub fn list_snapshot(&self) -> (String, usize, String) {
        let dir = self
            .root
            .as_ref()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        (dir, self.files.len(), self.files.join("\n"))
    }

    /// Zero-crate PKZIP32 (Stored method 0, IEEE CRC32) archive exporter with pre-flight bounds & cleanup.
    pub fn export_zip(&self, out_path: &Path) -> Result<(usize, u64), String> {
        if self.root.is_none() {
            return Err("No workspace folder open.".to_string());
        }
        if let Some(parent) = out_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let res = (|| -> Result<(usize, u64), String> {
            let mut f = File::create(out_path)
                .map_err(|e| format!("ZIP create failed {}: {}", out_path.display(), e))?;
            let mut central_dir = Vec::new();
            let mut offset: u32 = 0;
            let mut count: u16 = 0;
            // Valid DOS date: 1980-01-01 (0x0021), time 00:00:00 (0x0000)
            let dos_date: u16 = 0x0021;

            for rel in &self.files {
                // 0xFFFF is reserved for ZIP64 sentinel in EOCD
                if count >= u16::MAX - 1 {
                    break;
                }
                let Ok((norm_rel, full)) = self.resolve_safe(rel) else {
                    continue;
                };
                let Ok(meta) = fs::symlink_metadata(&full) else {
                    continue;
                };
                if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 64 * 1024 * 1024 {
                    continue;
                }
                let Ok(data) = fs::read(&full) else {
                    continue;
                };
                let name_b = norm_rel.as_bytes();
                if name_b.len() > u16::MAX as usize {
                    continue;
                }
                let sz = data.len() as u32;
                let nlen = name_b.len() as u16;
                let entry_total = 30u32
                    .checked_add(name_b.len() as u32)
                    .and_then(|v| v.checked_add(sz))
                    .ok_or_else(|| "ZIP32 entry size overflow".to_string())?;
                let next_off = offset
                    .checked_add(entry_total)
                    .ok_or_else(|| "ZIP32 4 GiB archive limit exceeded".to_string())?;
                let crc = crc32_ieee(&data);
                let local_off = offset;

                let mut lh = [0u8; 30];
                lh[0..4].copy_from_slice(&0x0403_4B50u32.to_le_bytes());
                lh[4..6].copy_from_slice(&20u16.to_le_bytes());
                lh[6..8].copy_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
                lh[8..10].copy_from_slice(&0u16.to_le_bytes()); // stored (method 0)
                lh[12..14].copy_from_slice(&dos_date.to_le_bytes());
                lh[14..18].copy_from_slice(&crc.to_le_bytes());
                lh[18..22].copy_from_slice(&sz.to_le_bytes());
                lh[22..26].copy_from_slice(&sz.to_le_bytes());
                lh[26..28].copy_from_slice(&nlen.to_le_bytes());
                f.write_all(&lh).map_err(|e| format!("ZIP write error: {}", e))?;
                f.write_all(name_b).map_err(|e| format!("ZIP write error: {}", e))?;
                f.write_all(&data).map_err(|e| format!("ZIP write error: {}", e))?;
                offset = next_off;

                let mut ch = [0u8; 46];
                ch[0..4].copy_from_slice(&0x0201_4B50u32.to_le_bytes());
                ch[4..6].copy_from_slice(&20u16.to_le_bytes());
                ch[6..8].copy_from_slice(&20u16.to_le_bytes());
                ch[8..10].copy_from_slice(&0x0800u16.to_le_bytes());
                ch[10..12].copy_from_slice(&0u16.to_le_bytes());
                ch[14..16].copy_from_slice(&dos_date.to_le_bytes());
                ch[16..20].copy_from_slice(&crc.to_le_bytes());
                ch[20..24].copy_from_slice(&sz.to_le_bytes());
                ch[24..28].copy_from_slice(&sz.to_le_bytes());
                ch[28..30].copy_from_slice(&nlen.to_le_bytes());
                ch[42..46].copy_from_slice(&local_off.to_le_bytes());
                central_dir.extend_from_slice(&ch);
                central_dir.extend_from_slice(name_b);
                count += 1;
            }

            let cd_size = u32::try_from(central_dir.len())
                .map_err(|_| "ZIP32 central directory exceeds 4 GiB".to_string())?;
            f.write_all(&central_dir).map_err(|e| format!("ZIP CD write error: {}", e))?;

            let mut eocd = [0u8; 22];
            eocd[0..4].copy_from_slice(&0x0605_4B50u32.to_le_bytes());
            eocd[8..10].copy_from_slice(&count.to_le_bytes());
            eocd[10..12].copy_from_slice(&count.to_le_bytes());
            eocd[12..16].copy_from_slice(&cd_size.to_le_bytes());
            eocd[16..20].copy_from_slice(&offset.to_le_bytes());
            f.write_all(&eocd).map_err(|e| format!("ZIP EOCD write error: {}", e))?;
            f.flush().map_err(|e| format!("ZIP flush error: {}", e))?;

            Ok((count as usize, (offset as u64) + (cd_size as u64) + 22))
        })();
        if res.is_err() {
            let _ = fs::remove_file(out_path);
        }
        res
    }
}

/// 100% Pure-Rust Zero-Node Isolated Expression / NanoScript / JS-Subset Sandbox.
/// Supports `let`/`const`/`var`, `console.log(...)` / `print ...`, arithmetic `+ - * / % **`,
/// comparisons, `Math.*`, escaped string literals, and `repeat N { ... }` with hard input/depth/step caps.
pub fn eval_sandbox_native(code: &str) -> Result<String, String> {
    if code.len() > 65_536 {
        return Err("Sandbox code exceeds 64 KiB cap".to_string());
    }

    #[derive(Clone, Debug)]
    enum Val {
        Num(f64),
        Str(String),
    }

    struct Env {
        vars: HashMap<String, Val>,
        logs: Vec<String>,
        steps: usize,
    }
    impl Env {
        fn tick(&mut self) -> Result<(), String> {
            self.steps += 1;
            if self.steps > 10_000 {
                return Err("Sandbox step budget exceeded (10,000 steps)".to_string());
            }
            Ok(())
        }
    }

    fn format_num(v: f64) -> String {
        if v.is_finite() && (v - v.round()).abs() < 1e-12 && v.abs() < 1e15 {
            format!("{}", v.round() as i64)
        } else {
            format!("{}", v)
        }
    }

    fn parse_exact_string_literal(s: &str) -> Option<String> {
        let chars: Vec<char> = s.chars().collect();
        if chars.len() < 2 {
            return None;
        }
        let quote = chars[0];
        if !matches!(quote, '"' | '\'' | '`') || chars[chars.len() - 1] != quote {
            return None;
        }
        let mut out = String::new();
        let mut i = 1;
        while i < chars.len() - 1 {
            let c = chars[i];
            if c == quote {
                // Quote closed before end of string -> NOT a single string literal (e.g. `"a" + "b"`)
                return None;
            }
            if c == '\\' {
                i += 1;
                if i >= chars.len() - 1 {
                    return None;
                }
                match chars[i] {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    '`' => out.push('`'),
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
            i += 1;
        }
        Some(out)
    }

    fn split_stmts(src: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut depth = 0i32;
        let mut in_str: Option<char> = None;
        let mut esc = false;
        let chars: Vec<char> = src.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if let Some(q) = in_str {
                cur.push(c);
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == q {
                    in_str = None;
                }
                i += 1;
                continue;
            }
            if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
                continue;
            }
            if matches!(c, '"' | '\'' | '`') {
                in_str = Some(c);
                cur.push(c);
                i += 1;
                continue;
            }
            if c == '{' {
                depth += 1;
                cur.push(c);
                i += 1;
                continue;
            }
            if c == '}' {
                if depth <= 0 {
                    return Err("Unmatched '}' in sandbox code".to_string());
                }
                depth -= 1;
                cur.push(c);
                if depth == 0 {
                    let t = cur.trim().to_string();
                    if !t.is_empty() {
                        out.push(t);
                    }
                    cur.clear();
                }
                i += 1;
                continue;
            }
            if depth == 0 && (c == ';' || c == '\n') {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    out.push(t);
                }
                cur.clear();
            } else {
                cur.push(c);
            }
            i += 1;
        }
        if depth != 0 {
            return Err("Unclosed '{' block in sandbox code".to_string());
        }
        let t = cur.trim().to_string();
        if !t.is_empty() {
            out.push(t);
        }
        Ok(out)
    }

    fn split_args_aware(s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut paren = 0i32;
        let mut in_str: Option<char> = None;
        let mut esc = false;
        for c in s.chars() {
            if let Some(q) = in_str {
                cur.push(c);
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == q {
                    in_str = None;
                }
                continue;
            }
            if matches!(c, '"' | '\'' | '`') {
                in_str = Some(c);
                cur.push(c);
                continue;
            }
            if c == '(' {
                paren += 1;
                cur.push(c);
            } else if c == ')' {
                paren -= 1;
                cur.push(c);
            } else if c == ',' && paren == 0 {
                out.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(c);
            }
        }
        if !cur.trim().is_empty() {
            out.push(cur.trim().to_string());
        }
        out
    }

    fn find_block_braces_outside_quotes(s: &str) -> Option<(usize, usize)> {
        let mut in_str: Option<char> = None;
        let mut esc = false;
        let mut open = None;
        let mut depth = 0i32;
        let mut close = None;
        for (idx, c) in s.char_indices() {
            if let Some(q) = in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == q {
                    in_str = None;
                }
                continue;
            }
            if matches!(c, '"' | '\'' | '`') {
                in_str = Some(c);
                continue;
            }
            if c == '{' {
                if open.is_none() {
                    open = Some(idx);
                }
                depth += 1;
            } else if c == '}' {
                depth -= 1;
                if depth == 0 && open.is_some() {
                    close = Some(idx);
                }
            }
        }
        match (open, close) {
            (Some(o), Some(cl)) if cl > o && depth == 0 => Some((o, cl)),
            _ => None,
        }
    }

    struct ExprParser<'a> {
        s: &'a [u8],
        p: usize,
        env: &'a Env,
        depth: usize,
    }
    impl<'a> ExprParser<'a> {
        fn skip_ws(&mut self) {
            while self.p < self.s.len() && self.s[self.p].is_ascii_whitespace() {
                self.p += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.s.get(self.p).copied()
        }
        fn enter(&mut self) -> Result<(), String> {
            self.depth += 1;
            if self.depth > 64 {
                return Err("Expression nesting too deep".to_string());
            }
            Ok(())
        }
        fn leave(&mut self) {
            self.depth = self.depth.saturating_sub(1);
        }
        fn parse_expr(&mut self) -> Result<f64, String> {
            self.enter()?;
            let r = self.parse_cmp();
            self.leave();
            r
        }
        fn parse_cmp(&mut self) -> Result<f64, String> {
            let mut v = self.parse_add()?;
            loop {
                self.skip_ws();
                let rem = &self.s[self.p..];
                let op = if rem.starts_with(b"===") {
                    self.p += 3;
                    "=="
                } else if rem.starts_with(b"!==") {
                    self.p += 3;
                    "!="
                } else if rem.starts_with(b"==") {
                    self.p += 2;
                    "=="
                } else if rem.starts_with(b"!=") {
                    self.p += 2;
                    "!="
                } else if rem.starts_with(b"<=") {
                    self.p += 2;
                    "<="
                } else if rem.starts_with(b">=") {
                    self.p += 2;
                    ">="
                } else if rem.starts_with(b"<") {
                    self.p += 1;
                    "<"
                } else if rem.starts_with(b">") {
                    self.p += 1;
                    ">"
                } else {
                    break;
                };
                let rhs = self.parse_add()?;
                let b = match op {
                    "==" => v == rhs,
                    "!=" => v != rhs,
                    "<=" => v <= rhs,
                    ">=" => v >= rhs,
                    "<" => v < rhs,
                    ">" => v > rhs,
                    _ => false,
                };
                v = if b { 1.0 } else { 0.0 };
            }
            Ok(v)
        }
        fn parse_add(&mut self) -> Result<f64, String> {
            let mut v = self.parse_mul()?;
            loop {
                match self.peek() {
                    Some(b'+') => {
                        self.p += 1;
                        v += self.parse_mul()?;
                    }
                    Some(b'-') => {
                        self.p += 1;
                        v -= self.parse_mul()?;
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn parse_mul(&mut self) -> Result<f64, String> {
            let mut v = self.parse_unary()?;
            loop {
                self.skip_ws();
                if self.s[self.p..].starts_with(b"**") {
                    break;
                }
                match self.peek() {
                    Some(b'*') => {
                        self.p += 1;
                        v *= self.parse_unary()?;
                    }
                    Some(b'/') => {
                        self.p += 1;
                        let r = self.parse_unary()?;
                        v = if r == 0.0 { f64::NAN } else { v / r };
                    }
                    Some(b'%') => {
                        self.p += 1;
                        let r = self.parse_unary()?;
                        v = if r == 0.0 { f64::NAN } else { v % r };
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        // Standard precedence: `-2 ** 2 == -(2 ** 2) == -4`; `2 ** -3 == 0.125`
        fn parse_unary(&mut self) -> Result<f64, String> {
            self.enter()?;
            let res = match self.peek() {
                Some(b'-') => {
                    self.p += 1;
                    Ok(-self.parse_unary()?)
                }
                Some(b'+') => {
                    self.p += 1;
                    self.parse_unary()
                }
                _ => self.parse_pow(),
            };
            self.leave();
            res
        }
        fn parse_pow(&mut self) -> Result<f64, String> {
            self.enter()?;
            let res = (|| {
                let base = self.parse_primary()?;
                self.skip_ws();
                if self.s[self.p..].starts_with(b"**") {
                    self.p += 2;
                    let exp = self.parse_unary()?;
                    return Ok(base.powf(exp));
                }
                Ok(base)
            })();
            self.leave();
            res
        }
        fn parse_primary(&mut self) -> Result<f64, String> {
            self.skip_ws();
            if self.p >= self.s.len() {
                return Err("Unexpected end of expression".to_string());
            }
            if self.s[self.p] == b'(' {
                self.p += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("Missing ')'".to_string());
                }
                self.p += 1;
                return Ok(v);
            }
            if self.s[self.p].is_ascii_digit() || self.s[self.p] == b'.' {
                let start = self.p;
                while self.p < self.s.len()
                    && (self.s[self.p].is_ascii_digit()
                        || matches!(self.s[self.p], b'.' | b'e' | b'E'))
                {
                    if matches!(self.s[self.p], b'e' | b'E')
                        && self.p + 1 < self.s.len()
                        && matches!(self.s[self.p + 1], b'+' | b'-')
                    {
                        self.p += 2;
                        continue;
                    }
                    self.p += 1;
                }
                let num_s = std::str::from_utf8(&self.s[start..self.p]).unwrap_or("");
                return num_s
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid number '{}'", num_s));
            }
            if self.s[self.p].is_ascii_alphabetic() || self.s[self.p] == b'_' {
                let start = self.p;
                while self.p < self.s.len()
                    && (self.s[self.p].is_ascii_alphanumeric()
                        || self.s[self.p] == b'_'
                        || self.s[self.p] == b'.')
                {
                    self.p += 1;
                }
                let ident = std::str::from_utf8(&self.s[start..self.p]).unwrap_or("");
                if self.peek() == Some(b'(') {
                    self.p += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.peek() == Some(b',') {
                                self.p += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if self.peek() != Some(b')') {
                        return Err(format!("Missing ')' in call {}", ident));
                    }
                    self.p += 1;
                    let a0 = args.first().copied().unwrap_or(0.0);
                    let a1 = args.get(1).copied().unwrap_or(0.0);
                    let v = match ident {
                        "Math.sqrt" | "sqrt" => a0.sqrt(),
                        "Math.abs" | "abs" => a0.abs(),
                        "Math.sin" | "sin" => a0.sin(),
                        "Math.cos" | "cos" => a0.cos(),
                        "Math.tan" | "tan" => a0.tan(),
                        "Math.exp" | "exp" => a0.exp(),
                        "Math.log" | "log" => a0.ln(),
                        "Math.floor" | "floor" => a0.floor(),
                        "Math.ceil" | "ceil" => a0.ceil(),
                        "Math.round" | "round" => a0.round(),
                        "Math.pow" | "pow" => a0.powf(a1),
                        "Math.min" | "min" => args.into_iter().fold(f64::INFINITY, f64::min),
                        "Math.max" | "max" => args.into_iter().fold(f64::NEG_INFINITY, f64::max),
                        _ => return Err(format!("Unsupported sandbox function '{}'", ident)),
                    };
                    return Ok(v);
                }
                return match ident {
                    "Math.PI" | "PI" => Ok(std::f64::consts::PI),
                    "Math.E" | "E" => Ok(std::f64::consts::E),
                    "true" => Ok(1.0),
                    "false" => Ok(0.0),
                    _ => match self.env.vars.get(ident) {
                        Some(Val::Num(n)) => Ok(*n),
                        Some(Val::Str(_)) => Err(format!("Variable '{}' is a string, not a number", ident)),
                        None => Err(format!("Unknown variable '{}'", ident)),
                    },
                };
            }
            Err(format!("Unexpected token at '{}'", String::from_utf8_lossy(&self.s[self.p..])))
        }
    }

    fn eval_val_str(expr: &str, env: &Env) -> Result<String, String> {
        let t = expr.trim();
        if let Some(sv) = parse_exact_string_literal(t) {
            return Ok(sv);
        }
        if let Some(Val::Str(sv)) = env.vars.get(t) {
            return Ok(sv.clone());
        }
        let mut p = ExprParser {
            s: t.as_bytes(),
            p: 0,
            env,
            depth: 0,
        };
        let v = p.parse_expr()?;
        p.skip_ws();
        if p.p < p.s.len() {
            return Err(format!("Trailing input in expression: {}", t));
        }
        Ok(format_num(v))
    }

    fn exec_block(src: &str, env: &mut Env, depth: usize) -> Result<Option<String>, String> {
        if depth > 16 {
            return Err("Block nesting too deep".to_string());
        }
        let mut last: Option<String> = None;
        for stmt in split_stmts(src)? {
            env.tick()?;
            let s = stmt.trim();
            if s.is_empty() {
                continue;
            }
            if let Some(rest) = s.strip_prefix("repeat ") {
                let Some((brace, close)) = find_block_braces_outside_quotes(rest) else {
                    return Err("repeat syntax: repeat N { ... }".to_string());
                };
                let count_s = rest[..brace].trim();
                let count = eval_val_str(count_s, env)?
                    .parse::<f64>()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1000.0) as usize;
                let body = &rest[brace + 1..close];
                for _ in 0..count {
                    env.tick()?;
                    last = exec_block(body, env, depth + 1)?;
                }
                continue;
            }
            if let Some(inner) = s
                .strip_prefix("console.log(")
                .and_then(|r| r.strip_suffix(')'))
            {
                let mut parts = Vec::new();
                for arg in split_args_aware(inner) {
                    if !arg.is_empty() {
                        parts.push(eval_val_str(&arg, env)?);
                    }
                }
                let line = parts.join(" ");
                env.logs.push(line.clone());
                last = Some(line);
                continue;
            }
            if let Some(rest) = s.strip_prefix("print ") {
                let val = eval_val_str(rest, env)?;
                env.logs.push(val.clone());
                last = Some(val);
                continue;
            }
            let assign_body = s
                .strip_prefix("let ")
                .or_else(|| s.strip_prefix("const "))
                .or_else(|| s.strip_prefix("var "))
                .unwrap_or(s);
            if let Some(eq) = assign_body.find('=') {
                let lhs = assign_body[..eq].trim();
                let rhs = assign_body[eq + 1..].trim();
                let first_ok = lhs
                    .as_bytes()
                    .first()
                    .map(|b| b.is_ascii_alphabetic() || *b == b'_')
                    .unwrap_or(false);
                let is_ident = first_ok
                    && lhs
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !rhs.starts_with('=');
                if is_ident {
                    if let Some(sv) = parse_exact_string_literal(rhs) {
                        env.vars.insert(lhs.to_string(), Val::Str(sv.clone()));
                        last = Some(sv);
                    } else {
                        let mut p = ExprParser {
                            s: rhs.as_bytes(),
                            p: 0,
                            env,
                            depth: 0,
                        };
                        let v = p.parse_expr()?;
                        p.skip_ws();
                        if p.p < p.s.len() {
                            return Err(format!("Trailing input in assignment: {}", s));
                        }
                        env.vars.insert(lhs.to_string(), Val::Num(v));
                        last = Some(format_num(v));
                    }
                    continue;
                }
            }
            last = Some(eval_val_str(s, env)?);
        }
        Ok(last)
    }

    let mut env = Env {
        vars: HashMap::new(),
        logs: Vec::new(),
        steps: 0,
    };
    let last = exec_block(code, &mut env, 0)?;
    if !env.logs.is_empty() {
        Ok(env.logs.join("\n"))
    } else {
        Ok(last.unwrap_or_else(|| "ok".to_string()))
    }
}

// ============================================================================
// 3. Pure-Rust GGUF & PHOTON v1 Model Editor, Inspector, Diagnostics & QLoRA/DoRA
// ============================================================================

#[derive(Clone, Debug)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub n_elems: u64,
}

pub struct NativeEditor {
    pub path: Option<PathBuf>,
    pub arch: String,
    pub kv_summary: String,
    pub tensors: Vec<GgufTensorMeta>,
    pub last_lora: Option<TrainedLora>,
    pub edits_log: Vec<String>,
}

impl NativeEditor {
    pub fn new() -> Self {
        Self {
            path: None,
            arch: String::new(),
            kv_summary: String::new(),
            tensors: Vec::new(),
            last_lora: None,
            edits_log: Vec::new(),
        }
    }

    pub fn load(&mut self, path: &Path) -> Result<(String, usize, String, String), String> {
        let pf = gguf_preflight::inspect_model(path);
        let tensors = scan_gguf_tensors_streaming(path)?;
        let count = tensors.len();
        let list_text = tensors
            .iter()
            .map(|t| {
                let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
                format!("{} [{}] ({})", t.name, shape.join("x"), dtype_name(t.dtype))
            })
            .collect::<Vec<_>>()
            .join("\n");
        let summary = format!(
            "Pure-Rust GGUF/PHOTON Editor (0 Node.js)\nFile: {}\nArch: {} | Class: {} | Tensors: {}\n{}",
            path.display(),
            pf.architecture,
            pf.model_class,
            count,
            pf.format_human()
        );
        self.path = Some(path.to_path_buf());
        self.arch = pf.architecture;
        self.kv_summary = summary.clone();
        self.tensors = tensors;
        self.last_lora = None;
        self.edits_log.clear();
        Ok((path.to_string_lossy().to_string(), count, list_text, summary))
    }

    pub fn tensor_info(&self, name: &str) -> Result<String, String> {
        let path = self
            .path
            .as_ref()
            .ok_or_else(|| "No model loaded in Editor.".to_string())?;
        let key = name.split_whitespace().next().unwrap_or(name).trim();
        let t = self
            .tensors
            .iter()
            .find(|x| x.name == key)
            .or_else(|| self.tensors.iter().find(|x| x.name.contains(key)))
            .ok_or_else(|| format!("Tensor not found: {}", key))?;
        let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
        let sample_stats = sample_tensor_stats(path, t).unwrap_or_else(|e| format!("(stats unavailable: {})", e));
        Ok(format!(
            "Tensor: {}\nShape: [{}] ({} elements)\nDtype: {} ({})\nFile Offset: 0x{:x} ({} bytes)\n{}",
            t.name,
            shape.join(" x "),
            t.n_elems,
            dtype_name(t.dtype),
            t.dtype,
            t.abs_offset,
            t.abs_offset,
            sample_stats
        ))
    }

    pub fn diagnose(&self) -> Result<String, String> {
        let path = self
            .path
            .as_ref()
            .ok_or_else(|| "No model loaded in Editor.".to_string())?;
        let pf = gguf_preflight::inspect_model(path);
        let mut checked = 0usize;
        let mut anomalies = Vec::new();
        for t in &self.tensors {
            if t.n_elems == 0 {
                anomalies.push(format!("  ! {}: 0 elements", t.name));
                continue;
            }
            if matches!(t.dtype, 0 | 1 | 30) {
                checked += 1;
                match sample_tensor_stats(path, t) {
                    Ok(s) => {
                        if !s.contains("NaN=0 Inf=0") {
                            anomalies.push(format!("  ! {}: {}", t.name, s));
                        }
                    }
                    Err(e) => {
                        anomalies.push(format!("  ! {}: read error ({})", t.name, e));
                    }
                }
            }
        }
        let mut rep = format!(
            "[Pure-Rust GGUF/PHOTON Diagnostics (0 Node.js)]\nFile: {}\nTensors: {} | Sampled F32/F16/BF16 tensors: {}\nPreflight: ok={} | {}\n",
            path.display(),
            self.tensors.len(),
            checked,
            pf.ok,
            pf.tier_plan
        );
        if anomalies.is_empty() && pf.ok {
            rep.push_str("Health: PASS (0 NaN/Inf/EOF detected across all sampled norms & weights)");
        } else {
            rep.push_str("Anomalies detected:\n");
            if !pf.ok {
                rep.push_str(&format!("  ! Preflight blockers: {}\n", pf.blockers.join("; ")));
            }
            rep.push_str(&anomalies.join("\n"));
        }
        Ok(rep)
    }

    pub fn export_trained_lora(&self, out_path: &Path, fmt: &str) -> Result<String, String> {
        let Some(ref tr) = self.last_lora else {
            return Err("No trained Pure-Rust LoRA adapter in memory yet. Run QLoRA/DoRA training first.".to_string());
        };
        let is_gguf = fmt.eq_ignore_ascii_case("gguf")
            || out_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
        if is_gguf {
            tr.save_gguf(out_path)?;
        } else {
            tr.save_safetensors(out_path)?;
        }
        Ok(format!(
            "Exported Pure-Rust {} adapter (rank={}, dora={}) to {}",
            if is_gguf { "GGUF LoRA" } else { "PEFT Safetensors" },
            tr.rank,
            tr.dora,
            out_path.display()
        ))
    }
}

/// Standalone lock-free QLoRA/DoRA training entry point (avoids holding `NativeEditor` mutex during training!).
pub fn run_editor_lora_training(
    model_path: &Path,
    data: &str,
    rank: usize,
    epochs: usize,
    lr: f64,
    dora: bool,
    rslora: bool,
    lora_plus_ratio: f64,
) -> Result<(TrainedLora, String), String> {
    let samples = native_train::parse_training_data(data);
    if samples.is_empty() {
        return Err("No valid training samples found (use JSONL or prompt/text lines).".to_string());
    }
    let safe_lr = if lr.is_finite() {
        (lr as f32).clamp(1e-6, 1.0)
    } else {
        5e-3
    };
    let safe_ratio = if lora_plus_ratio.is_finite() {
        (lora_plus_ratio as f32).clamp(1.0, 16.0)
    } else {
        1.0
    };
    let model = NativeModel::load_gguf(model_path)?;
    let cfg = TrainConfig {
        rank: rank.clamp(1, 64),
        alpha: (rank.clamp(1, 64) * 2) as f32,
        rslora,
        dora,
        lr: safe_lr,
        lora_plus_ratio: safe_ratio,
        epochs: epochs.clamp(1, 200),
        ..TrainConfig::default()
    };
    let trained = native_train::train_qlora_dora(&model, &samples, &cfg)?;
    let msg = format!(
        "[Pure-Rust QLoRA/DoRA Complete (0 Node.js)] samples={} tokens={} epochs={} rank={} dora={} rslora={} loss {:.4} -> {:.4} ({:.1} ms). Click Export to save .safetensors or .gguf!",
        trained.report.samples,
        trained.report.target_tokens,
        trained.report.epochs,
        trained.report.rank,
        trained.report.dora,
        trained.report.rslora,
        trained.report.initial_loss,
        trained.report.final_loss,
        trained.report.elapsed_ms
    );
    Ok((trained, msg))
}

fn dtype_name(dt: u32) -> &'static str {
    match dt {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        20 => "IQ4_NL",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        143 => "PTQ1_0",
        _ => "OTHER",
    }
}

fn scan_gguf_tensors_streaming(path: &Path) -> Result<Vec<GgufTensorMeta>, String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("Stat GGUF failed: {}", e))?
        .len();
    let mut f = File::open(path).map_err(|e| format!("Open GGUF failed: {}", e))?;

    // Unwrap PHOTON v1 container seamlessly if present
    let mut base_off = 0u64;
    let mut head = [0u8; 24];
    f.read_exact(&mut head)
        .map_err(|e| format!("Read header failed: {}", e))?;
    if &head[0..8] == b"PHOTON1\n" {
        let jlen = u64::from_le_bytes(head[8..16].try_into().unwrap());
        if jlen > 16 * 1024 * 1024 {
            return Err("PHOTON v1 header JSON exceeds 16 MiB".to_string());
        }
        let total_hdr = 16u64
            .checked_add(jlen)
            .ok_or_else(|| "PHOTON header overflow".to_string())?;
        if total_hdr > file_len {
            return Err("Truncated PHOTON v1 header".to_string());
        }
        f.seek(SeekFrom::Start(0)).map_err(|e| format!("Seek error: {}", e))?;
        let mut hbuf = vec![0u8; total_hdr as usize];
        f.read_exact(&mut hbuf).map_err(|e| format!("Read PHOTON header: {}", e))?;
        let (poff, _) = gguf_preflight::parse_photon_v1_base(&hbuf, file_len)
            .ok_or_else(|| "Invalid PHOTON v1 container (missing base.gguf)".to_string())?;
        base_off = poff;
        f.seek(SeekFrom::Start(base_off))
            .map_err(|e| format!("Seek PHOTON base.gguf: {}", e))?;
        f.read_exact(&mut head)
            .map_err(|e| format!("Read embedded GGUF header: {}", e))?;
    }

    if &head[0..4] != b"GGUF" {
        return Err("Not a GGUF or PHOTON v1 file".to_string());
    }
    let n_tensors_u64 = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let n_kv_u64 = u64::from_le_bytes(head[16..24].try_into().unwrap());
    if n_tensors_u64 > 262_144 || n_kv_u64 > 131_072 {
        return Err("GGUF header counts exceed safety bounds".to_string());
    }
    let n_tensors = n_tensors_u64 as usize;
    let n_kv = n_kv_u64 as usize;

    fn read_u32(f: &mut File) -> Result<u32, String> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b).map_err(|e| format!("EOF u32: {}", e))?;
        Ok(u32::from_le_bytes(b))
    }
    fn read_u64(f: &mut File) -> Result<u64, String> {
        let mut b = [0u8; 8];
        f.read_exact(&mut b).map_err(|e| format!("EOF u64: {}", e))?;
        Ok(u64::from_le_bytes(b))
    }
    fn seek_forward_checked(f: &mut File, delta: u64, file_len: u64) -> Result<(), String> {
        let cur = f.stream_position().map_err(|e| format!("Tell error: {}", e))?;
        let nxt = cur
            .checked_add(delta)
            .ok_or_else(|| "GGUF seek offset overflow".to_string())?;
        if nxt > file_len {
            return Err("GGUF seek past EOF".to_string());
        }
        f.seek(SeekFrom::Start(nxt))
            .map_err(|e| format!("Seek error: {}", e))?;
        Ok(())
    }
    fn read_str(f: &mut File, file_len: u64) -> Result<String, String> {
        let n_u64 = read_u64(f)?;
        if n_u64 > 8 * 1024 * 1024 {
            return Err("GGUF string too large".to_string());
        }
        let cur = f.stream_position().map_err(|e| format!("Tell error: {}", e))?;
        if cur.checked_add(n_u64).map_or(true, |e| e > file_len) {
            return Err("GGUF string exceeds EOF".to_string());
        }
        let mut b = vec![0u8; n_u64 as usize];
        f.read_exact(&mut b).map_err(|e| format!("EOF str: {}", e))?;
        Ok(String::from_utf8_lossy(&b).to_string())
    }
    fn skip_gguf_val(f: &mut File, ty: u32, depth: usize, file_len: u64) -> Result<(), String> {
        if depth > 4 {
            return Err("GGUF nesting too deep".to_string());
        }
        match ty {
            0 | 1 | 7 => seek_forward_checked(f, 1, file_len),
            2 | 3 => seek_forward_checked(f, 2, file_len),
            4 | 5 | 6 => seek_forward_checked(f, 4, file_len),
            10 | 11 | 12 => seek_forward_checked(f, 8, file_len),
            8 => {
                let n = read_u64(f)?;
                seek_forward_checked(f, n, file_len)
            }
            9 => {
                let et = read_u32(f)?;
                let cnt = read_u64(f)?;
                let fixed = match et {
                    0 | 1 | 7 => Some(1u64),
                    2 | 3 => Some(2),
                    4 | 5 | 6 => Some(4),
                    10 | 11 | 12 => Some(8),
                    _ => None,
                };
                if let Some(sz) = fixed {
                    let total = sz
                        .checked_mul(cnt)
                        .ok_or_else(|| "GGUF array byte count overflow".to_string())?;
                    seek_forward_checked(f, total, file_len)
                } else {
                    if cnt > 4_194_304 {
                        return Err(format!("GGUF array count {} exceeds safety cap", cnt));
                    }
                    for _ in 0..cnt {
                        skip_gguf_val(f, et, depth + 1, file_len)?;
                    }
                    Ok(())
                }
            }
            _ => Err(format!("Unknown GGUF KV type {}", ty)),
        }
    }

    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let k = read_str(&mut f, file_len)?;
        let ty = read_u32(&mut f)?;
        if k == "general.alignment" && ty == 4 {
            let a = read_u32(&mut f)? as u64;
            if a >= 1 && a <= 65536 && a.is_power_of_two() {
                alignment = a;
            }
        } else {
            skip_gguf_val(&mut f, ty, 0, file_len)?;
        }
    }

    let mut metas = Vec::with_capacity(n_tensors.min(65_536));
    for _ in 0..n_tensors {
        let name = read_str(&mut f, file_len)?;
        let ndims = read_u32(&mut f)? as usize;
        if ndims == 0 || ndims > 8 {
            return Err(format!("Invalid GGUF tensor ndims={} on {}", ndims, name));
        }
        let mut dims = Vec::with_capacity(ndims);
        let mut n_elems = 1u64;
        for _ in 0..ndims {
            let d = read_u64(&mut f)?;
            dims.push(d);
            n_elems = n_elems.saturating_mul(d);
        }
        let dtype = read_u32(&mut f)?;
        let rel_offset = read_u64(&mut f)?;
        metas.push(GgufTensorMeta {
            name,
            dims,
            dtype,
            rel_offset,
            abs_offset: 0,
            n_elems,
        });
    }
    let cur_pos = f.stream_position().map_err(|e| format!("Tell error: {}", e))?;
    let rel_hdr = cur_pos
        .checked_sub(base_off)
        .ok_or_else(|| "GGUF cursor underflow".to_string())?;
    let aligned_rel = rel_hdr
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| "GGUF alignment overflow".to_string())?;
    let data_base = base_off
        .checked_add(aligned_rel)
        .ok_or_else(|| "GGUF data_base overflow".to_string())?;
    for m in &mut metas {
        let abs = data_base
            .checked_add(m.rel_offset)
            .ok_or_else(|| format!("Tensor offset overflow on {}", m.name))?;
        if abs > file_len {
            return Err(format!("Tensor {} offset {} exceeds file size {}", m.name, abs, file_len));
        }
        m.abs_offset = abs;
    }
    Ok(metas)
}

fn sample_tensor_stats(path: &Path, t: &GgufTensorMeta) -> Result<String, String> {
    if t.n_elems == 0 {
        return Err("Tensor has 0 elements".to_string());
    }
    let mut f = File::open(path).map_err(|e| format!("Open error: {}", e))?;
    f.seek(SeekFrom::Start(t.abs_offset))
        .map_err(|e| format!("Seek error: {}", e))?;
    let sample_n = (t.n_elems as usize).min(2048);
    let mut vals = Vec::with_capacity(sample_n);
    match t.dtype {
        0 => {
            let mut buf = vec![0u8; sample_n * 4];
            f.read_exact(&mut buf).map_err(|e| format!("Read F32: {}", e))?;
            for c in buf.chunks_exact(4) {
                vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        1 => {
            let mut buf = vec![0u8; sample_n * 2];
            f.read_exact(&mut buf).map_err(|e| format!("Read F16: {}", e))?;
            for c in buf.chunks_exact(2) {
                vals.push(f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])));
            }
        }
        30 => {
            let mut buf = vec![0u8; sample_n * 2];
            f.read_exact(&mut buf).map_err(|e| format!("Read BF16: {}", e))?;
            for c in buf.chunks_exact(2) {
                vals.push(f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16));
            }
        }
        _ => {
            return Ok(format!(
                "Quantized tensor ({}, {} elements; sample check skipped for packed blocks)",
                dtype_name(t.dtype),
                t.n_elems
            ));
        }
    }
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut nans = 0usize;
    let mut infs = 0usize;
    let mut finite = 0usize;
    for v in vals {
        if v.is_nan() {
            nans += 1;
        } else if v.is_infinite() {
            infs += 1;
        } else {
            mn = mn.min(v);
            mx = mx.max(v);
            sum += v as f64;
            sum2 += (v as f64) * (v as f64);
            finite += 1;
        }
    }
    let mean = if finite > 0 { sum / finite as f64 } else { 0.0 };
    let rms = if finite > 0 { (sum2 / finite as f64).sqrt() } else { 0.0 };
    Ok(format!(
        "Sample({}): min={:.5} max={:.5} mean={:.5} rms={:.5} NaN={} Inf={}",
        sample_n, mn, mx, mean, rms, nans, infs
    ))
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s << 31)
        } else {
            let v = (m as f32) * (1.0 / 16777216.0);
            if s != 0 { -v } else { v }
        }
    } else if e == 31 {
        f32::from_bits((s << 31) | 0x7F80_0000 | (m << 13))
    } else {
        f32::from_bits((s << 31) | ((e + 112) << 23) | (m << 13))
    }
}

// ============================================================================
// 4. Zero-Node Multi-Model Council & SSD-Backed Claude-Style Agent Team
// ============================================================================

#[derive(Clone, Debug)]
pub enum MeshSlot {
    Local {
        id: String,
        path: PathBuf,
    },
    External {
        id: String,
        kind: String,
        model: String,
        url: String,
        api_key: String,
    },
}

impl MeshSlot {
    pub fn id(&self) -> &str {
        match self {
            MeshSlot::Local { id, .. } => id,
            MeshSlot::External { id, .. } => id,
        }
    }

    pub fn describe(&self) -> String {
        match self {
            MeshSlot::Local { id, path } => format!(
                "[local] {} -> {}",
                id,
                path.file_name().and_then(|s| s.to_str()).unwrap_or("model")
            ),
            MeshSlot::External { id, kind, model, url, .. } => {
                format!("[{}] {} ({} @ {})", kind, id, model, url)
            }
        }
    }
}

pub struct NativeMesh {
    pub slots: Vec<MeshSlot>,
    ssd: Option<SsdCacheStore>,
}

impl NativeMesh {
    pub fn new(cache_dir: &Path) -> Self {
        let ssd = SsdCacheStore::new(cache_dir.join("mesh-ssd")).ok();
        Self {
            slots: Vec::new(),
            ssd,
        }
    }

    pub fn add_local(&mut self, path: &Path) -> Result<(usize, String), String> {
        if !path.is_file() {
            return Err(format!("Model file not found: {}", path.display()));
        }
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local")
            .to_string();
        self.slots.push(MeshSlot::Local {
            id,
            path: path.to_path_buf(),
        });
        Ok(self.snapshot())
    }

    pub fn add_external(
        &mut self,
        kind: &str,
        id: &str,
        model: &str,
        url: &str,
        api_key: &str,
    ) -> (usize, String) {
        self.slots.push(MeshSlot::External {
            id: if id.trim().is_empty() {
                format!("ext-{}", self.slots.len() + 1)
            } else {
                id.trim().to_string()
            },
            kind: kind.to_string(),
            model: model.to_string(),
            url: url.to_string(),
            api_key: api_key.to_string(),
        });
        self.snapshot()
    }

    pub fn clear(&mut self) -> (usize, String) {
        self.slots.clear();
        self.snapshot()
    }

    pub fn snapshot(&self) -> (usize, String) {
        let txt = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{}. {}", i + 1, s.describe()))
            .collect::<Vec<_>>()
            .join("\n");
        (self.slots.len(), txt)
    }

    pub fn persist_scratch(&self, key: &str, content: &str) {
        if let Some(ref s) = self.ssd {
            let _ = s.put(key, content.as_bytes());
        }
    }

    pub fn load_scratch(&self, key: &str) -> Option<String> {
        let s = self.ssd.as_ref()?;
        let bytes = s.get(key).ok()?;
        Some(String::from_utf8_lossy(&bytes).to_string())
    }
}

/// Run a single MeshSlot (abortable Local Pure-Rust `NativeModel`, OR loopback-safe HTTP/1.1 External API).
pub fn run_mesh_slot(
    slot: &MeshSlot,
    system: &str,
    prompt: &str,
    max_tokens: usize,
    abort: &AtomicBool,
) -> Result<String, String> {
    if abort.load(Ordering::SeqCst) {
        return Err("Aborted".to_string());
    }
    match slot {
        MeshSlot::Local { path, .. } => {
            let m = Arc::new(NativeModel::load_gguf(path)?);
            let _ = m.enable_cuda(512);
            let mut sess = NativeSession::new(&m, KvQuant::K8V4);
            let mut msgs = Vec::new();
            if !system.trim().is_empty() {
                msgs.push(("system".to_string(), system.to_string()));
            }
            msgs.push(("user".to_string(), prompt.to_string()));
            let ids = m.format_chat(&msgs);
            let sp = SampleParams::default();
            let (txt, _, _) = m.generate_with_session(
                &mut sess,
                &ids,
                max_tokens.clamp(16, 1024),
                &sp,
                |_| !abort.load(Ordering::SeqCst),
            );
            Ok(txt)
        }
        MeshSlot::External { model, url, api_key, .. } => {
            http_post_openai_chat(url, model, api_key, system, prompt, max_tokens)
        }
    }
}

fn parse_loopback_http_url(url: &str) -> Result<(String, String, String), String> {
    let trimmed = url.trim();
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("HTTP URL contains forbidden whitespace or control characters".to_string());
    }
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(format!(
            "Pure-Rust HTTP client supports loopback http:// endpoints only (got {}).",
            trimmed
        ));
    };
    let (auth, req_path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/v1/chat/completions"),
    };
    if auth.is_empty() || auth.contains('@') {
        return Err("Invalid HTTP authority (empty or userinfo rejected)".to_string());
    }
    let (host, port) = if let Some(after_l) = auth.strip_prefix('[') {
        let Some((h, tail)) = after_l.split_once(']') else {
            return Err("Unclosed IPv6 literal in URL".to_string());
        };
        let p = if tail.is_empty() {
            80u16
        } else if let Some(ps) = tail.strip_prefix(':') {
            ps.parse::<u16>().map_err(|_| "Invalid URL port".to_string())?
        } else {
            return Err("Invalid IPv6 host:port syntax".to_string());
        };
        (h, p)
    } else if let Some((h, ps)) = auth.split_once(':') {
        let p = ps.parse::<u16>().map_err(|_| "Invalid URL port".to_string())?;
        (h, p)
    } else {
        (auth, 80u16)
    };
    if !(host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1") {
        return Err(format!(
            "Plaintext HTTP SSRF guard blocked non-loopback host '{}'",
            host
        ));
    }
    let connect_addr = if host == "::1" {
        format!("[::1]:{}", port)
    } else {
        format!("{}:{}", host, port)
    };
    Ok((connect_addr, auth.to_string(), req_path.to_string()))
}

fn decode_http_chunked(raw: &str) -> String {
    let mut out = String::new();
    let mut rem = raw;
    while let Some((sz_line, after)) = rem.split_once("\r\n") {
        let hex = sz_line.split(';').next().unwrap_or("").trim();
        let Ok(n) = usize::from_str_radix(hex, 16) else {
            break;
        };
        if n == 0 {
            break;
        }
        if after.len() < n {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..n]);
        rem = after[n..].strip_prefix("\r\n").unwrap_or(&after[n..]);
    }
    out
}

fn extract_assistant_content(body: &str) -> Option<String> {
    // Search inside `"choices"` or `"message"` first so echoed prompt fields are never matched
    let scope = body
        .find("\"choices\"")
        .map(|i| &body[i..])
        .or_else(|| body.find("\"message\"").map(|i| &body[i..]))
        .unwrap_or(body);
    let mut pos = 0usize;
    while let Some(rel) = scope[pos..].find("\"content\"") {
        let mut i = pos + rel + 9;
        let b = scope.as_bytes();
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b':') {
            i += 1;
        }
        if i < b.len() && b[i] == b'"' {
            if let Some((val, _)) = crate::openai_api::parse_json_str_at(scope, i) {
                return Some(val);
            }
        }
        pos = pos + rel + 9;
    }
    None
}

/// Zero-crate loopback-safe raw TCP HTTP/1.1 client for local OpenAI/Ollama servers.
fn http_post_openai_chat(
    url: &str,
    model: &str,
    api_key: &str,
    system: &str,
    prompt: &str,
    max_tokens: usize,
) -> Result<String, String> {
    if api_key.chars().any(|c| c.is_control()) {
        return Err("API key contains forbidden control characters".to_string());
    }
    let (connect_addr, host_hdr, req_path) = parse_loopback_http_url(url)?;
    let sock = connect_addr
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolve {} failed: {}", connect_addr, e))?
        .next()
        .ok_or_else(|| format!("No socket address for {}", connect_addr))?;
    let mut stream = TcpStream::connect_timeout(&sock, Duration::from_secs(10))
        .map_err(|e| format!("TCP connect {} failed: {}", connect_addr, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let body = format!(
        "{{\"model\":{},\"stream\":false,\"max_tokens\":{},\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
        crate::nano_bridge::json_quote(model),
        max_tokens.clamp(16, 2048),
        crate::nano_bridge::json_quote(system),
        crate::nano_bridge::json_quote(prompt)
    );
    let auth = if api_key.trim().is_empty() {
        String::new()
    } else {
        format!("Authorization: Bearer {}\r\n", api_key.trim())
    };
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        req_path,
        host_hdr,
        auth,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {}", e))?;

    // Bounded read (4 MiB cap) with explicit error check
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw.len() + n > 4 * 1024 * 1024 {
                    return Err("HTTP response exceeded 4 MiB safety cap".to_string());
                }
                raw.extend_from_slice(&chunk[..n]);
            }
            Err(e) => return Err(format!("HTTP read failed: {}", e)),
        }
    }
    let resp = String::from_utf8_lossy(&raw);
    let Some((hdrs, body_raw)) = resp.split_once("\r\n\r\n") else {
        return Err("Malformed HTTP response (missing header separator)".to_string());
    };
    let status_code = hdrs
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "HTTP {} from {}: {}",
            status_code,
            connect_addr,
            body_raw.chars().take(240).collect::<String>()
        ));
    }
    let decoded_body;
    let body_part = if hdrs.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decoded_body = decode_http_chunked(body_raw);
        decoded_body.as_str()
    } else {
        body_raw
    };
    if let Some(content) = extract_assistant_content(body_part) {
        return Ok(content);
    }
    Ok(body_part.chars().take(1200).collect())
}

// ============================================================================
// 5. Fast Idempotent Pure-Rust Context Compactor (Zero Node.js)
// ============================================================================

pub fn compact_messages_native(messages: &[(String, String)]) -> (usize, usize, Vec<(String, String)>) {
    const COMPACT_HDR: &str = "[Compacted conversation memory]";
    if messages.len() <= 4 {
        return (0, 0, messages.to_vec());
    }
    let keep_tail = 4usize.min(messages.len());
    let split_idx = messages.len() - keep_tail;
    let mut out = Vec::new();
    let mut summary_lines: Vec<String> = Vec::new();
    let mut compacted_count = 0usize;
    let mut orig_chars = 0usize;

    for (role, content) in &messages[..split_idx] {
        if role == "system" {
            if content.starts_with(COMPACT_HDR) {
                orig_chars += content.chars().count();
                for line in content.lines().skip(1) {
                    if !line.trim().is_empty() && summary_lines.len() < 12 {
                        summary_lines.push(line.to_string());
                    }
                }
            } else {
                out.push((role.clone(), content.clone()));
            }
            continue;
        }
        orig_chars += content.chars().count();
        compacted_count += 1;
        let snippet: String = content.trim().chars().take(120).collect();
        summary_lines.push(format!("- {}: {}", role, snippet.replace('\n', " ")));
    }
    if compacted_count == 0 {
        return (0, 0, messages.to_vec());
    }
    // Keep at most the latest 16 bullet lines so repeated compactions stay strictly bounded
    if summary_lines.len() > 16 {
        let drop_n = summary_lines.len() - 16;
        summary_lines.drain(0..drop_n);
    }
    let summary = format!("{}\n{}\n", COMPACT_HDR, summary_lines.join("\n"));
    let new_chars = summary.chars().count();
    if new_chars >= orig_chars {
        return (0, 0, messages.to_vec());
    }
    let saved_tokens = (orig_chars - new_chars) / 4;
    out.push(("system".to_string(), summary));
    for m in &messages[split_idx..] {
        out.push(m.clone());
    }
    (saved_tokens, compacted_count, out)
}

pub fn now_run_tag() -> u64 {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = RUN_TAG_SEQ.fetch_add(1, Ordering::Relaxed);
    ms.wrapping_mul(1000).wrapping_add(seq % 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_rag_english_and_japanese_hybrid_retrieval() {
        let mut rag = NativeRag::new();
        rag.add_text("uefi.md", "NanoJSLLM-UEFI boots directly on bare-metal x86_64 hardware without Linux.");
        rag.add_text("tokyo.txt", "東京の首都機能と高速鉄道網について解説します。新幹線は時速320キロで走行します。");
        rag.add_text("cooking.txt", "How to bake sourdough bread with flour, water, and yeast.");
        // Re-indexing existing source must NOT duplicate chunks or inflate doc/chunk counts!
        rag.add_text("uefi.md", "NanoJSLLM-UEFI boots directly on bare-metal x86_64 hardware without Linux.");

        assert_eq!(rag.stats(), (3, 3));
        let en = rag.query("bare-metal UEFI hardware", 2);
        assert_eq!(en[0].0, "uefi.md");
        let ja = rag.query("新幹線 時速", 2);
        assert_eq!(ja[0].0, "tokyo.txt");
        // Single-kanji query matches multi-kanji CJK text thanks to unigram+bigram indexing!
        let ja1 = rag.query("鉄", 2);
        assert_eq!(ja1[0].0, "tokyo.txt");
    }

    #[test]
    fn native_workspace_undo_zip32_and_safe_sandbox() {
        let base = std::env::temp_dir().join(format!("nano_ws_local_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let base2 = std::env::temp_dir().join(format!("nano_ws_local_test2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base2);
        fs::create_dir_all(&base).unwrap();
        fs::create_dir_all(&base2).unwrap();
        fs::write(base.join("hello.txt"), "initial").unwrap();
        fs::write(base2.join("hello.txt"), "folder2").unwrap();

        let mut ws = NativeWorkspace::new();
        let (_, cnt, _) = ws.open(&base).unwrap();
        assert_eq!(cnt, 1);
        assert!(ws.read("../secret.txt").is_err());
        assert!(ws.read("CON").is_err());
        assert!(ws.write("a.txt:ads", "evil").is_err());

        ws.write("hello.txt", "updated").unwrap();
        assert_eq!(ws.read("hello.txt").unwrap().1, "updated");
        ws.undo().unwrap();
        assert_eq!(ws.read("hello.txt").unwrap().1, "initial");

        // Switching workspace MUST clear undo stack so Folder B cannot be clobbered!
        ws.write("hello.txt", "dirty").unwrap();
        ws.open(&base2).unwrap();
        assert!(ws.undo().is_err());
        assert_eq!(ws.read("hello.txt").unwrap().1, "folder2");

        let zip_path = base2.join("out.zip");
        let (nfiles, zbytes) = ws.export_zip(&zip_path).unwrap();
        assert_eq!(nfiles, 1);
        assert!(zbytes > 80);
        let zraw = fs::read(&zip_path).unwrap();
        assert_eq!(&zraw[0..4], b"PK\x03\x04");
        assert_eq!(&zraw[zraw.len() - 22..zraw.len() - 18], b"PK\x05\x06");

        // Sandbox evaluation + red-team regression (panic, precedence, commas, dual-map, stack/DoS)
        assert_eq!(eval_sandbox_native("let a = 6; let b = 7; console.log(a * b)").unwrap(), "42");
        assert_eq!(eval_sandbox_native("Math.sqrt(81) + 2 ** 3").unwrap(), "17");
        assert_eq!(eval_sandbox_native("-2 ** 2").unwrap(), "-4");
        assert_eq!(eval_sandbox_native("console.log(\"a, b\", Math.pow(2, 3))").unwrap(), "a, b 8");
        assert_eq!(eval_sandbox_native("let x = \"hi\"; x = 42; console.log(x)").unwrap(), "42");
        assert_eq!(
            eval_sandbox_native("let s = 0; repeat 4 { s = s + 5 }; print s").unwrap(),
            "20"
        );
        assert!(eval_sandbox_native("repeat \"}\" {").is_err());
        assert!(eval_sandbox_native(&format!("{}1", "-".repeat(200))).is_err());
        assert!(eval_sandbox_native("repeat 1000 { repeat 1000 { } }").is_err());
        assert!(eval_sandbox_native("123 = 5").is_err());
        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_dir_all(&base2);
    }

    #[test]
    fn native_editor_inspect_diagnose_and_mesh_ssd_scratchpad() {
        let model_p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if model_p.is_file() {
            let mut ed = NativeEditor::new();
            let (_, cnt, _, _) = ed.load(&model_p).unwrap();
            assert!(cnt > 10);
            let first_name = ed.tensors[0].name.clone();
            let info = ed.tensor_info(&first_name).unwrap();
            assert!(info.contains(&first_name));
            let diag = ed.diagnose().unwrap();
            assert!(diag.contains("PASS"));
        }

        // HTTP URL SSRF & CRLF guard + chunked decoder + assistant content extraction
        assert!(parse_loopback_http_url("http://127.0.0.1:11434/api/chat").is_ok());
        assert!(parse_loopback_http_url("http://[::1]/v1/chat/completions").is_ok());
        assert!(parse_loopback_http_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(parse_loopback_http_url("http://127.0.0.1:8080/a\r\nX-Injected: 1").is_err());
        assert_eq!(decode_http_chunked("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), "hello world");
        assert_eq!(
            extract_assistant_content(r#"{"choices":[{"message":{"content":"ok!"}}]}"#).as_deref(),
            Some("ok!")
        );

        let cache = std::env::temp_dir().join(format!("nano_mesh_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache);
        let mut mesh = NativeMesh::new(&cache);
        mesh.add_external("openai", "local-srv", "nano", "http://127.0.0.1:11434/v1/chat/completions", "");
        assert_eq!(mesh.snapshot().0, 1);
        mesh.persist_scratch("agent_step_1.txt", "Architecture plan persisted on NVMe!");
        assert_eq!(
            mesh.load_scratch("agent_step_1.txt").as_deref(),
            Some("Architecture plan persisted on NVMe!")
        );

        let long_a = "First very long question about Rust SIMD kernels and AVX2 microkernel scheduling in detail ".repeat(4);
        let long_b = "Detailed answer about AVX2 and FMA instructions with two-row register blocking and Q8 quantization ".repeat(4);
        let msgs = vec![
            ("system".into(), "Be concise.".into()),
            ("user".into(), long_a),
            ("assistant".into(), long_b),
            ("user".into(), "Turn 2".into()),
            ("assistant".into(), "Ans 2".into()),
            ("user".into(), "Turn 3".into()),
            ("assistant".into(), "Ans 3".into()),
        ];
        let (saved, compacted, out) = compact_messages_native(&msgs);
        assert!(saved > 0);
        assert_eq!(compacted, 2);
        assert_eq!(out.len(), 6);
        let _ = fs::remove_dir_all(&cache);
    }
}
