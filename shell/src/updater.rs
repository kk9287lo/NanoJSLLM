//! Zero-rebuild atomic NanoJSLLM runtime hot-updater with SHA-256 verification,
//! timestamped snapshots, local/URL/drop-in updates, `src/` rebuild trigger, and instant rollback.

use crate::sha256;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static BACKUP_SEQ: AtomicU64 = AtomicU64::new(1);

pub const RUNTIME_FILES: &[&str] = &[
    "nanojsllm.js",
    "i18n.js",
    "index.html",
    "chat.html",
    "editor.html",
    "multi.html",
    "embed.html",
    "index.d.ts",
    "index.mjs",
    "embed-kit.js",
    "package.json",
];

#[derive(Clone, Debug)]
pub struct FileStatus {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub struct RuntimeStatus {
    pub runtime_dir: String,
    pub version: String,
    pub build_id: String,
    pub src_dirty: bool,
    pub has_node_src: bool,
    pub files: Vec<FileStatus>,
    pub backups: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct UpdateOutcome {
    pub ok: bool,
    pub message: String,
    pub backup_id: String,
    pub updated: Vec<String>,
    pub version: String,
    pub build_id: String,
}

pub struct RuntimeUpdater {
    runtime_dir: PathBuf,
    backup_root: PathBuf,
    op_lock: Mutex<()>,
}

impl RuntimeUpdater {
    pub fn new(runtime_dir: PathBuf, backup_root: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&backup_root)?;
        Ok(Self {
            runtime_dir,
            backup_root,
            op_lock: Mutex::new(()),
        })
    }

    /// Fast startup version/build-id reader without hashing every runtime file.
    pub fn version_fast(&self) -> (String, String) {
        let version = read_pkg_version(&self.runtime_dir).unwrap_or_else(|| "unknown".to_string());
        let build_id =
            read_build_id(&self.runtime_dir.join("nanojsllm.js")).unwrap_or_else(|| "none".to_string());
        (version, build_id)
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    pub fn is_allowed_file(name: &str) -> bool {
        RUNTIME_FILES.contains(&name)
    }

    pub fn status(&self) -> RuntimeStatus {
        let mut files = Vec::new();
        for &name in RUNTIME_FILES {
            let p = self.runtime_dir.join(name);
            if let Ok(meta) = fs::metadata(&p) {
                let hash = sha256::file_sha256(&p).unwrap_or_default();
                files.push(FileStatus {
                    name: name.to_string(),
                    bytes: meta.len(),
                    sha256: hash,
                });
            }
        }
        let version = read_pkg_version(&self.runtime_dir).unwrap_or_else(|| "unknown".to_string());
        let build_id =
            read_build_id(&self.runtime_dir.join("nanojsllm.js")).unwrap_or_else(|| "none".to_string());
        let has_node_src = ["runtime.js", "quant.js", "parser.js", "engine.js", "editor.js", "mesh.js"]
            .iter()
            .all(|p| self.runtime_dir.join("src").join(p).is_file());
        let src_dirty = has_node_src && check_src_newer(&self.runtime_dir);
        let backups = self.list_backups();
        RuntimeStatus {
            runtime_dir: self.runtime_dir.to_string_lossy().to_string(),
            version,
            build_id,
            src_dirty,
            has_node_src,
            files,
            backups,
        }
    }

    pub fn list_backups(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.backup_root) {
            for ent in rd.flatten() {
                if ent.path().is_dir() {
                    if let Some(name) = ent.file_name().to_str() {
                        if name.starts_with("snap-") {
                            out.push(name.to_string());
                        }
                    }
                }
            }
        }
        out.sort();
        out.reverse();
        out
    }

    fn make_backup_id() -> String {
        let ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = BACKUP_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("snap-{:016}-{:06}-{:08}", ms, std::process::id(), seq)
    }

    fn snapshot_files(&self, names: &[String]) -> io::Result<String> {
        let id = Self::make_backup_id();
        let bdir = self.backup_root.join(&id);
        fs::create_dir_all(&bdir)?;
        for name in names {
            let src = self.runtime_dir.join(name);
            if src.is_file() {
                if let Err(e) = fs::copy(&src, bdir.join(name)) {
                    let _ = fs::remove_dir_all(&bdir);
                    return Err(e);
                }
            }
        }
        // Keep at most 12 recent snapshots to stay ultra-lightweight on disk
        let all = self.list_backups();
        for old in all.iter().skip(12) {
            let _ = fs::remove_dir_all(self.backup_root.join(old));
        }
        Ok(id)
    }

    fn validate_payload(name: &str, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Err(format!("{} is empty", name));
        }
        if name == "nanojsllm.js" {
            if bytes.len() < 10_000 {
                return Err("nanojsllm.js payload too small to be valid".to_string());
            }
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
            let tail = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(4096)..]);
            if !head.contains("NanoJSLLM") && !tail.contains("NanoJSLLM") {
                return Err("nanojsllm.js missing NanoJSLLM signature".to_string());
            }
        } else if name.ends_with(".html") {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]).to_lowercase();
            if !head.contains("<html") && !head.contains("<!doctype") {
                return Err(format!("{} does not look like valid HTML", name));
            }
        } else if name == "i18n.js" {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
            if !head.contains("NanoI18n") && !head.contains("LANGS") {
                return Err("i18n.js missing NanoI18n signature".to_string());
            }
        }
        Ok(())
    }

    fn atomic_write(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        use std::io::Write;
        let dst = self.runtime_dir.join(name);
        let seq = BACKUP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .runtime_dir
            .join(format!(".{}.{}.{}.updating.tmp", name, std::process::id(), seq));
        let write_res = (|| -> io::Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(bytes)?;
            f.sync_data()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = crate::supervisor::atomic_replace(&tmp, &dst) {
            let _ = fs::remove_file(&tmp);
            return Err(io::Error::new(io::ErrorKind::Other, e));
        }
        Ok(())
    }

    /// Hot-swap a single uploaded/dropped file (e.g. `nanojsllm.js`, `i18n.js`, `index.html`) atomically.
    pub fn apply_single_file(
        &self,
        name: &str,
        bytes: &[u8],
        expected_sha256: Option<&str>,
    ) -> UpdateOutcome {
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !Self::is_allowed_file(name) {
            return self.err_outcome(&format!("File not in runtime allowlist: {}", name));
        }
        if let Err(e) = Self::validate_payload(name, bytes) {
            return self.err_outcome(&e);
        }
        if let Some(exp) = expected_sha256 {
            let got = sha256::hex_digest(bytes);
            if !got.eq_ignore_ascii_case(exp.trim()) {
                return self.err_outcome(&format!("SHA-256 mismatch (got {}, expected {})", got, exp));
            }
        }
        let backup_id = match self.snapshot_files(&[name.to_string()]) {
            Ok(id) => id,
            Err(e) => return self.err_outcome(&format!("Backup failed: {}", e)),
        };
        if let Err(e) = self.atomic_write(name, bytes) {
            return self.err_outcome(&format!("Write failed: {}", e));
        }
        self.ok_outcome(
            &format!("Updated {} (backup {})", name, backup_id),
            backup_id,
            vec![name.to_string()],
        )
    }

    /// Synchronize changed runtime files from a local directory (e.g. extracted release or git repo).
    pub fn apply_from_dir(&self, src_dir: &Path) -> UpdateOutcome {
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.apply_from_dir_locked(src_dir)
    }

    fn apply_from_dir_locked(&self, src_dir: &Path) -> UpdateOutcome {
        if !src_dir.is_dir() {
            return self.err_outcome("Source directory does not exist");
        }
        let mut to_update: Vec<(String, Vec<u8>)> = Vec::new();
        for &name in RUNTIME_FILES {
            let sp = src_dir.join(name);
            if !sp.is_file() {
                continue;
            }
            let bytes = match fs::read(&sp) {
                Ok(b) => b,
                Err(e) => return self.err_outcome(&format!("Failed reading {}: {}", name, e)),
            };
            if let Err(e) = Self::validate_payload(name, &bytes) {
                return self.err_outcome(&e);
            }
            let new_h = sha256::hex_digest(&bytes);
            let cur_h = sha256::file_sha256(&self.runtime_dir.join(name)).unwrap_or_default();
            if new_h != cur_h {
                to_update.push((name.to_string(), bytes));
            }
        }
        if to_update.is_empty() {
            return self.ok_outcome("Already up to date (0 files changed)", String::new(), Vec::new());
        }
        let names: Vec<String> = to_update.iter().map(|(n, _)| n.clone()).collect();
        let backup_id = match self.snapshot_files(&names) {
            Ok(id) => id,
            Err(e) => return self.err_outcome(&format!("Backup failed: {}", e)),
        };
        for (name, bytes) in &to_update {
            if let Err(e) = self.atomic_write(name, bytes) {
                let _ = self.rollback_locked(Some(&backup_id));
                return self.err_outcome(&format!("Write {} failed (auto-rolled back to {}): {}", name, backup_id, e));
            }
        }
        self.ok_outcome(
            &format!("Updated {} file(s) atomically", names.len()),
            backup_id,
            names,
        )
    }

    /// Validate update base URL strictly (https:// with non-empty host and no userinfo `@`, or exact http://localhost / http://127.0.0.1).
    pub fn validate_update_url(base_url: &str) -> Result<bool, String> {
        let trimmed = base_url.trim().trim_end_matches('/');
        if trimmed.is_empty()
            || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
            || trimmed.contains('?')
            || trimmed.contains('#')
            || trimmed.contains('\\')
        {
            return Err("Update URL contains invalid whitespace, query/fragment, backslash, or control characters".to_string());
        }
        let lower_prefix = trimmed.get(..8).map(|s| s.to_ascii_lowercase());
        fn check_auth(auth: &str) -> Result<(&str, bool), String> {
            if auth.is_empty() || auth.contains('@') || auth.starts_with('-') || auth.starts_with('.') {
                return Err("Update URL missing valid host".to_string());
            }
            let (host, port_ok) = match auth.split_once(':') {
                Some((h, p)) => (h, p.parse::<u16>().map(|v| v > 0).unwrap_or(false)),
                None => (auth, true),
            };
            if host.is_empty() || !port_ok {
                return Err("Update URL has invalid host or port".to_string());
            }
            Ok((host, port_ok))
        }
        if lower_prefix.as_deref() == Some("https://") {
            let rest = &trimmed[8..];
            let auth = rest.split('/').next().unwrap_or("");
            let _ = check_auth(auth)?;
            return Ok(true); // https
        }
        if trimmed.get(..7).map(|s| s.to_ascii_lowercase()).as_deref() == Some("http://") {
            let rest = &trimmed[7..];
            let auth = rest.split('/').next().unwrap_or("");
            let (host, _) = check_auth(auth)?;
            if host.eq_ignore_ascii_case("127.0.0.1") || host.eq_ignore_ascii_case("localhost") {
                return Ok(false); // localhost http
            }
        }
        Err("Update URL must start with https:// (or exact http://localhost / http://127.0.0.1)".to_string())
    }

    /// Fetch latest NanoJSLLM files over OS-verified HTTPS/HTTP (`curl`) into staging dir, validate, and atomically swap.
    pub fn apply_from_url(&self, base_url: &str) -> UpdateOutcome {
        let trimmed = base_url.trim().trim_end_matches('/');
        let is_https = match Self::validate_update_url(trimmed) {
            Ok(v) => v,
            Err(e) => return self.err_outcome(&e),
        };
        let stage = self.backup_root.join(format!(".stage-{}", Self::make_backup_id()));
        if let Err(e) = fs::create_dir_all(&stage) {
            return self.err_outcome(&format!("Failed creating staging dir: {}", e));
        }
        let mut fetched = 0usize;
        let targets = [
            "nanojsllm.js",
            "i18n.js",
            "index.html",
            "chat.html",
            "editor.html",
            "multi.html",
            "embed.html",
            "package.json",
        ];
        let proto = if is_https { "=https" } else { "=http,https" };
        for name in targets {
            let url = format!("{}/{}", trimmed, name);
            let out_p = stage.join(name);
            let mut cmd = Command::new("curl");
            cmd.args([
                "-fsSg",
                "--proto",
                proto,
                "--connect-timeout",
                "10",
                "--max-time",
                "60",
            ]);
            if is_https {
                cmd.args(["-L", "--proto-redir", "=https"]);
            }
            cmd.arg("-o").arg(&out_p).arg("--").arg(&url);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
            let status = cmd.status();
            if let Ok(st) = status {
                if st.success() && out_p.is_file() {
                    fetched += 1;
                } else {
                    let _ = fs::remove_file(&out_p);
                }
            }
        }
        let outcome = if fetched == 0 {
            self.err_outcome("No runtime files could be downloaded from URL (check network/URL)")
        } else if stage.join("package.json").is_file() && !stage.join("nanojsllm.js").is_file() {
            self.err_outcome("Refusing partial URL update (package.json fetched without nanojsllm.js)")
        } else {
            self.apply_from_dir(&stage)
        };
        let _ = fs::remove_dir_all(&stage);
        outcome
    }

    /// Rebuild `nanojsllm.js` from local `src/*.js` natively in Pure Rust (ZERO Node.js!) with automatic backup.
    pub fn rebuild_from_src(&self) -> UpdateOutcome {
        const SRC_PARTS: &[&str] = &[
            "src/runtime.js",
            "src/quant.js",
            "src/parser.js",
            "src/engine.js",
            "src/editor.js",
            "src/mesh.js",
        ];
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut combined = String::with_capacity(2 * 1024 * 1024);
        for rel in SRC_PARTS {
            let p = self.runtime_dir.join(rel);
            if !p.is_file() {
                return self.err_outcome(&format!("Missing source module: {}", rel));
            }
            match fs::read_to_string(&p) {
                Ok(text) => combined.push_str(&strip_njfp1_watermarks(&text)),
                Err(e) => return self.err_outcome(&format!("Failed reading {}: {}", rel, e)),
            }
        }
        let bytes = combined.into_bytes();
        if let Err(e) = Self::validate_payload("nanojsllm.js", &bytes) {
            return self.err_outcome(&format!("Rebuilt payload invalid: {}", e));
        }
        let backup_id = match self.snapshot_files(&["nanojsllm.js".to_string()]) {
            Ok(id) => id,
            Err(e) => return self.err_outcome(&format!("Backup failed: {}", e)),
        };
        match self.atomic_write("nanojsllm.js", &bytes) {
            Ok(()) => self.ok_outcome(
                &format!(
                    "Built nanojsllm.js from {} modules ({} bytes, Pure-Rust Zero-Node)",
                    SRC_PARTS.len(),
                    bytes.len()
                ),
                backup_id,
                vec!["nanojsllm.js".to_string()],
            ),
            Err(e) => {
                let _ = self.rollback_locked(Some(&backup_id));
                self.err_outcome(&format!("Atomic write failed (restored {}): {}", backup_id, e))
            }
        }
    }

    /// Instant rollback to a previous snapshot (or latest snapshot if `backup_id` is None).
    pub fn rollback(&self, backup_id: Option<&str>) -> UpdateOutcome {
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.rollback_locked(backup_id)
    }

    fn rollback_locked(&self, backup_id: Option<&str>) -> UpdateOutcome {
        let target_id = match backup_id.filter(|s| !s.is_empty()) {
            Some(s) => s.to_string(),
            None => match self.list_backups().into_iter().next() {
                Some(latest) => latest,
                None => return self.err_outcome("No backup snapshots available"),
            },
        };
        if !target_id.starts_with("snap-")
            || !target_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return self.err_outcome("Invalid backup snapshot id");
        }
        let bdir = self.backup_root.join(&target_id);
        if !bdir.is_dir() {
            return self.err_outcome(&format!("Backup snapshot not found: {}", target_id));
        }
        let rd = match fs::read_dir(&bdir) {
            Ok(r) => r,
            Err(e) => return self.err_outcome(&format!("Failed reading backup {}: {}", target_id, e)),
        };
        let mut restored = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !Self::is_allowed_file(name) {
                continue;
            }
            match fs::read(&p).and_then(|b| self.atomic_write(name, &b)) {
                Ok(_) => restored.push(name.to_string()),
                Err(e) => return self.err_outcome(&format!("Restore {} failed: {}", name, e)),
            }
        }
        if restored.is_empty() {
            return self.err_outcome(&format!("Backup snapshot {} contained no restorable files", target_id));
        }
        self.ok_outcome(
            &format!("Rolled back {} file(s) from {}", restored.len(), target_id),
            target_id,
            restored,
        )
    }

    fn ok_outcome(&self, msg: &str, backup_id: String, updated: Vec<String>) -> UpdateOutcome {
        let version = read_pkg_version(&self.runtime_dir).unwrap_or_else(|| "unknown".to_string());
        let build_id =
            read_build_id(&self.runtime_dir.join("nanojsllm.js")).unwrap_or_else(|| "none".to_string());
        UpdateOutcome {
            ok: true,
            message: msg.to_string(),
            backup_id,
            updated,
            version,
            build_id,
        }
    }

    fn err_outcome(&self, msg: &str) -> UpdateOutcome {
        let version = read_pkg_version(&self.runtime_dir).unwrap_or_else(|| "unknown".to_string());
        let build_id =
            read_build_id(&self.runtime_dir.join("nanojsllm.js")).unwrap_or_else(|| "none".to_string());
        UpdateOutcome {
            ok: false,
            message: msg.to_string(),
            backup_id: String::new(),
            updated: Vec::new(),
            version,
            build_id,
        }
    }
}

fn read_pkg_version(dir: &Path) -> Option<String> {
    let txt = fs::read_to_string(dir.join("package.json")).ok()?;
    let idx = txt.find("\"version\"")?;
    let rest = &txt[idx + 9..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let q1 = after.find('"')?;
    let after2 = &after[q1 + 1..];
    let q2 = after2.find('"')?;
    Some(after2[..q2].to_string())
}

fn read_build_id(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let len = meta.len();
    let read_len = len.min(4096) as usize;
    let f = fs::File::open(path).ok()?;
    let mut buf = vec![0u8; read_len];
    let start_off = len - read_len as u64;
    let mut got = 0usize;
    while got < read_len {
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            f.seek_read(&mut buf[got..], start_off + got as u64).ok()?
        };
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            f.read_at(&mut buf[got..], start_off + got as u64).ok()?
        };
        if n == 0 {
            buf.truncate(got);
            break;
        }
        got += n;
    }
    let tail = String::from_utf8_lossy(&buf);
    let idx = tail.rfind("NJFP1.")?;
    let b64 = tail[idx + 6..]
        .split(|c: char| c.is_whitespace() || c == '*' || c == '/')
        .next()?;
    let decoded = base64_decode_loose(b64)?;
    let s = String::from_utf8(decoded).ok()?;
    let bi = s.find("\"build_id\":\"")?;
    let rest = &s[bi + 12..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn base64_decode_loose(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

/// Exact Pure-Rust equivalent of `/\r?\n\/\* NJFP1\.[A-Za-z0-9_-]+ \*\/\r?\n?/g` from `scripts/build.mjs`.
fn strip_njfp1_watermarks(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        let nl = if b[i..].starts_with(b"\r\n/* NJFP1.") {
            2
        } else if b[i..].starts_with(b"\n/* NJFP1.") {
            1
        } else {
            0
        };
        if nl > 0 {
            let mut j = i + nl + b"/* NJFP1.".len();
            let tok_start = j;
            while j < b.len()
                && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'-')
            {
                j += 1;
            }
            if j > tok_start && b[j..].starts_with(b" */") {
                j += 3;
                if j < b.len() && b[j] == b'\r' {
                    j += 1;
                }
                if j < b.len() && b[j] == b'\n' {
                    j += 1;
                }
                i = j;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

fn check_src_newer(dir: &Path) -> bool {
    let Ok(bundle_m) = fs::metadata(dir.join("nanojsllm.js")).and_then(|m| m.modified()) else {
        return false;
    };
    fn walk(d: &Path, bundle_m: SystemTime, depth: usize) -> bool {
        if depth > 4 {
            return false;
        }
        let Ok(rd) = fs::read_dir(d) else {
            return false;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                if walk(&p, bundle_m, depth + 1) {
                    return true;
                }
            } else if let Ok(m) = ent.metadata().and_then(|m| m.modified()) {
                if m > bundle_m {
                    return true;
                }
            }
        }
        false
    }
    walk(&dir.join("src"), bundle_m, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_update_and_rollback_roundtrip() {
        let base = std::env::temp_dir().join("nano_shell_upd_test");
        let _ = fs::remove_dir_all(&base);
        let rt = base.join("runtime");
        let bk = base.join("backups");
        fs::create_dir_all(&rt).unwrap();
        let orig = format!("/* NanoJSLLM v1 */{}", " ".repeat(12000));
        let next = format!("/* NanoJSLLM v2 */{}", " ".repeat(12000));
        fs::write(rt.join("nanojsllm.js"), &orig).unwrap();
        fs::write(rt.join("package.json"), r#"{"version":"1.2.0"}"#).unwrap();

        let up = RuntimeUpdater::new(rt.clone(), bk).unwrap();
        let res = up.apply_single_file("nanojsllm.js", next.as_bytes(), None);
        assert!(res.ok, "update must succeed: {}", res.message);
        assert_eq!(fs::read_to_string(rt.join("nanojsllm.js")).unwrap(), next);

        let rb = up.rollback(Some(&res.backup_id));
        assert!(rb.ok, "rollback must succeed: {}", rb.message);
        assert_eq!(fs::read_to_string(rt.join("nanojsllm.js")).unwrap(), orig);

        // Reject path traversal / non-allowlisted file
        let bad = up.apply_single_file("../evil.js", next.as_bytes(), None);
        assert!(!bad.ok);
        // Reject URL host bypasses & non-snap rollback IDs
        assert!(RuntimeUpdater::validate_update_url("https://example.com/release").is_ok());
        assert!(RuntimeUpdater::validate_update_url("http://localhost:8080/rel").is_ok());
        assert!(RuntimeUpdater::validate_update_url("http://127.0.0.1/rel").is_ok());
        assert!(RuntimeUpdater::validate_update_url("http://localhost.evil.com/rel").is_err());
        assert!(RuntimeUpdater::validate_update_url("http://127.0.0.1.evil.com/rel").is_err());
        assert!(RuntimeUpdater::validate_update_url("http://localhost@evil.com/rel").is_err());
        assert!(RuntimeUpdater::validate_update_url("http://127.0.0.1@evil.com/rel").is_err());
        assert!(RuntimeUpdater::validate_update_url("https://user:pass@example.com/rel").is_err());
        let (v_fast, _) = up.version_fast();
        assert_eq!(v_fast, "1.2.0");
        assert!(!up.rollback(Some("C:foo")).ok);
        assert!(!up.rollback(Some(".stage-123")).ok);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn pure_rust_zero_node_src_bundler_strips_njfp1_and_rebuilds() {
        assert_eq!(
            strip_njfp1_watermarks("const a = 1;\r\n/* NJFP1.eyJhIjoxfQ */\r\nconst b = 2;\n/* NJFP1.abc_123-XYZ */\rnext"),
            "const a = 1;const b = 2;next"
        );
        assert!(RuntimeUpdater::validate_update_url("HTTPS://example.com/rel").is_ok());
        assert!(RuntimeUpdater::validate_update_url("https://example.com:99999/rel").is_err());
        assert!(RuntimeUpdater::validate_update_url("https://example.com/rel?x=1").is_err());
        assert!(RuntimeUpdater::validate_update_url("https://:443/rel").is_err());
        let base = std::env::temp_dir().join(format!("nano_shell_rebuild_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let rt = base.join("runtime");
        let bk = base.join("backups");
        fs::create_dir_all(rt.join("src")).unwrap();
        let pad = " ".repeat(2000);
        for name in ["runtime.js", "quant.js", "parser.js", "engine.js", "editor.js", "mesh.js"] {
            fs::write(
                rt.join("src").join(name),
                format!("/* NanoJSLLM {} */{}\n/* NJFP1.test_Token-99 */\n", name, pad),
            )
            .unwrap();
        }
        fs::write(rt.join("nanojsllm.js"), "/* old */").unwrap();
        let up = RuntimeUpdater::new(rt.clone(), bk).unwrap();
        let res = up.rebuild_from_src();
        assert!(res.ok, "rebuild_from_src must succeed without Node.js: {}", res.message);
        let built = fs::read_to_string(rt.join("nanojsllm.js")).unwrap();
        assert!(!built.contains("NJFP1."));
        assert!(built.contains("/* NanoJSLLM runtime.js */") && built.contains("/* NanoJSLLM mesh.js */"));
        let _ = fs::remove_dir_all(&base);
    }
}
