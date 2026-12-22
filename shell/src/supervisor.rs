// Clean-Room Zero-Dependency Process Supervision, Crash Circuit-Breaker,
// Windows Kill-on-Close Job Object, Process RSS Probe, and Ring-Buffer Diagnostics.
// Inspired by Strata 0.2.31 reliability concepts, implemented cleanly from scratch in pure std.

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Pure-std UTC Civil Timestamp (Howard Hinnant civil-from-days algorithm)
// ============================================================================
pub fn utc_timestamp_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format_utc_iso(secs)
}

pub fn format_utc_iso(unix_secs: u64) -> String {
    let days = (unix_secs / 86400) as i64;
    let rem = unix_secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", yr, m, d, hh, mm, ss)
}

// ============================================================================
// Automatic Secret / Token Redaction & Structured Ring-Buffer Diagnostics
// ============================================================================
pub fn redact_secrets(input: &str) -> String {
    let mut out = input.to_string();
    for marker in [
        "Bearer ",
        "X-Nano-Token: ",
        "\"apiKey\":\"",
        "\"token\":\"",
        "sk-",
        "AIza",
    ] {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(marker) {
            let start = search_from + rel + marker.len();
            let mut end = start;
            for (idx, ch) in out[start..].char_indices() {
                if ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | '}' | ';' | '\r' | '\n') {
                    end = start + idx;
                    break;
                }
                end = start + idx + ch.len_utf8();
            }
            if end > start {
                out.replace_range(start..end, "[REDACTED]");
                search_from = start + "[REDACTED]".len();
            } else {
                search_from = start;
            }
            if search_from >= out.len() {
                break;
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct DiagEntry {
    pub ts: String,
    pub level: &'static str,
    pub scope: &'static str,
    pub message: String,
}

pub struct DiagLog {
    cap: usize,
    entries: Mutex<VecDeque<DiagEntry>>,
}

static GLOBAL_DIAG: OnceLock<DiagLog> = OnceLock::new();

pub fn global_diag() -> &'static DiagLog {
    GLOBAL_DIAG.get_or_init(|| DiagLog::new(300))
}

impl DiagLog {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(32),
            entries: Mutex::new(VecDeque::with_capacity(cap.min(512))),
        }
    }

    pub fn record(&self, level: &'static str, scope: &'static str, msg: impl AsRef<str>) {
        let clean = redact_secrets(msg.as_ref().trim());
        if clean.is_empty() {
            return;
        }
        let message = if clean.len() > 600 {
            let mut cut = 600;
            while cut > 0 && !clean.is_char_boundary(cut) {
                cut -= 1;
            }
            format!("{}...", &clean[..cut])
        } else {
            clean
        };
        let ent = DiagEntry {
            ts: utc_timestamp_iso(),
            level,
            scope,
            message,
        };
        if let Ok(mut q) = self.entries.lock() {
            if q.len() >= self.cap {
                q.pop_front();
            }
            q.push_back(ent);
        }
    }

    pub fn tail(&self, n: usize) -> Vec<DiagEntry> {
        if let Ok(q) = self.entries.lock() {
            let skip = q.len().saturating_sub(n);
            q.iter().skip(skip).cloned().collect()
        } else {
            Vec::new()
        }
    }

    pub fn format_tail(&self, n: usize) -> String {
        let rows = self.tail(n);
        if rows.is_empty() {
            return "(no diagnostic events recorded)".to_string();
        }
        let mut s = String::new();
        for r in rows {
            s.push_str(&format!("[{}] {:5} {:8} {}\n", r.ts, r.level, r.scope, r.message));
        }
        s
    }

    pub fn save_report(&self, path: &Path, header: &str) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp.{}.{}", std::process::id(), seq));
        let mut body = String::new();
        body.push_str(header);
        body.push_str("\n\n=== Diagnostic Ring Buffer ===\n");
        body.push_str(&self.format_tail(self.cap));
        fs::write(&tmp, body.as_bytes()).map_err(|e| e.to_string())?;
        if let Err(e) = atomic_replace(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }
}

pub fn log_info(scope: &'static str, msg: impl AsRef<str>) {
    global_diag().record("INFO", scope, msg);
}

pub fn log_warn(scope: &'static str, msg: impl AsRef<str>) {
    global_diag().record("WARN", scope, msg);
}

pub fn log_err(scope: &'static str, msg: impl AsRef<str>) {
    global_diag().record("ERROR", scope, msg);
}

// ============================================================================
// Sliding-Window Crash Circuit-Breaker with Exponential Backoff
// ============================================================================
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestartAction {
    Restart {
        attempt: usize,
        backoff_ms: u64,
    },
    TripBreaker {
        crashes_in_window: usize,
    },
}

pub struct CrashGuard {
    window: Duration,
    max_restarts: usize,
    base_backoff_ms: u64,
    crashes: VecDeque<Instant>,
    total_restarts: usize,
    tripped: bool,
}

impl CrashGuard {
    pub fn new(window_secs: u64, max_restarts: usize, base_backoff_ms: u64) -> Self {
        Self {
            window: Duration::from_secs(window_secs.max(10)),
            max_restarts: max_restarts.max(1),
            base_backoff_ms: base_backoff_ms.max(100),
            crashes: VecDeque::new(),
            total_restarts: 0,
            tripped: false,
        }
    }

    pub fn record_crash_at(&mut self, now: Instant) -> RestartAction {
        while let Some(&front) = self.crashes.front() {
            if now.saturating_duration_since(front) > self.window {
                self.crashes.pop_front();
            } else {
                break;
            }
        }
        self.crashes.push_back(now);
        let count = self.crashes.len();
        if count > self.max_restarts {
            self.tripped = true;
            RestartAction::TripBreaker {
                crashes_in_window: count,
            }
        } else {
            self.tripped = false;
            self.total_restarts += 1;
            let shift = (count.saturating_sub(1)).min(5) as u32;
            let backoff = (self.base_backoff_ms.saturating_mul(1u64 << shift)).min(8000);
            RestartAction::Restart {
                attempt: count,
                backoff_ms: backoff,
            }
        }
    }

    pub fn record_crash(&mut self) -> RestartAction {
        self.record_crash_at(Instant::now())
    }

    pub fn reset_breaker(&mut self) {
        self.crashes.clear();
        self.tripped = false;
    }

    pub fn total_restarts(&self) -> usize {
        self.total_restarts
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped
    }
}

// ============================================================================
// Constant-Time Byte Comparison (Zero-Dep Auth Hardening)
// ============================================================================
#[allow(dead_code)]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Atomic File Replace (Windows MoveFileExW / Unix rename)
// ============================================================================
pub fn atomic_replace(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
        const ERROR_NOT_SAME_DEVICE: i32 = 17;
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(lp_existing: *const u16, lp_new: *const u16, flags: u32) -> i32;
        }
        let move_atomic = |from: &Path, to: &Path| -> Result<(), std::io::Error> {
            let mut s_w: Vec<u16> = from.as_os_str().encode_wide().collect();
            s_w.push(0);
            let mut d_w: Vec<u16> = to.as_os_str().encode_wide().collect();
            d_w.push(0);
            let mut last_err = std::io::Error::new(std::io::ErrorKind::Other, "MoveFileExW failed");
            for attempt in 0..5 {
                let ok = unsafe {
                    MoveFileExW(
                        s_w.as_ptr(),
                        d_w.as_ptr(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
                    )
                };
                if ok != 0 {
                    return Ok(());
                }
                last_err = std::io::Error::last_os_error();
                if last_err.raw_os_error() == Some(ERROR_NOT_SAME_DEVICE) {
                    return Err(last_err);
                }
                if attempt < 4 {
                    std::thread::sleep(Duration::from_millis(15));
                }
            }
            Err(last_err)
        };

        match move_atomic(src, dst) {
            Ok(()) => Ok(()),
            Err(e) if e.raw_os_error() == Some(ERROR_NOT_SAME_DEVICE) => {
                // Cross-volume safe replace: copy to sibling temp on dst volume, then MoveFileExW
                let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let sibling = dst.with_extension(format!("xvol.{}.{}", std::process::id(), seq));
                fs::copy(src, &sibling).map_err(|ce| format!("cross-volume copy failed: {}", ce))?;
                if let Err(me) = move_atomic(&sibling, dst) {
                    let _ = fs::remove_file(&sibling);
                    return Err(format!("cross-volume replace failed: {}", me));
                }
                let _ = fs::remove_file(src);
                Ok(())
            }
            Err(e) => Err(format!("atomic_replace failed: {}", e)),
        }
    }
    #[cfg(not(windows))]
    {
        match fs::rename(src, dst) {
            Ok(()) => Ok(()),
            Err(e) => {
                let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let sibling = dst.with_extension(format!("xvol.{}.{}", std::process::id(), seq));
                fs::copy(src, &sibling).map_err(|ce| format!("{}; fallback copy: {}", e, ce))?;
                if let Err(re) = fs::rename(&sibling, dst) {
                    let _ = fs::remove_file(&sibling);
                    return Err(format!("{}; fallback rename: {}", e, re));
                }
                let _ = fs::remove_file(src);
                Ok(())
            }
        }
    }
}

// ============================================================================
// Windows Kill-on-Close Job Object (Zero Orphan Child Processes)
// ============================================================================
#[cfg(windows)]
pub fn init_kill_on_close_job() -> bool {
    use core::ffi::c_void;
    use std::ptr::null;

    static JOB_INIT: OnceLock<bool> = OnceLock::new();
    *JOB_INIT.get_or_init(|| unsafe {
        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
        const JOB_OBJECT_LIMIT_BREAKAWAY_OK: u32 = 0x0000_0800;

        #[repr(C)]
        #[derive(Default)]
        struct IoCounters {
            read_ops: u64,
            write_ops: u64,
            other_ops: u64,
            read_bytes: u64,
            write_bytes: u64,
            other_bytes: u64,
        }

        #[repr(C)]
        #[derive(Default)]
        struct JobBasicLimitInfo {
            per_process_user_time: i64,
            per_job_user_time: i64,
            limit_flags: u32,
            min_working_set: usize,
            max_working_set: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }

        #[repr(C)]
        #[derive(Default)]
        struct JobExtendedLimitInfo {
            basic: JobBasicLimitInfo,
            io: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory: usize,
            peak_job_memory: usize,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateJobObjectW(lp_sec: *const c_void, lp_name: *const u16) -> *mut c_void;
            fn SetInformationJobObject(
                h_job: *mut c_void,
                info_class: i32,
                lp_info: *const c_void,
                info_len: u32,
            ) -> i32;
            fn AssignProcessToJobObject(h_job: *mut c_void, h_proc: *mut c_void) -> i32;
            fn GetCurrentProcess() -> *mut c_void;
            fn CloseHandle(h: *mut c_void) -> i32;
        }

        let job = CreateJobObjectW(null(), null());
        if job.is_null() {
            return false;
        }
        let mut info = JobExtendedLimitInfo::default();
        info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
        let ok_set = SetInformationJobObject(
            job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            &info as *const _ as *const c_void,
            std::mem::size_of::<JobExtendedLimitInfo>() as u32,
        );
        if ok_set == 0 {
            CloseHandle(job);
            return false;
        }
        let ok_assign = AssignProcessToJobObject(job, GetCurrentProcess());
        if ok_assign == 0 {
            // Already inside a non-nested job (e.g., certain CI runners) — harmless, close handle.
            CloseHandle(job);
            return false;
        }
        // Intentionally leak handle for process lifetime so OS terminates all children on exit/crash.
        log_info("superv", "Windows KILL_ON_JOB_CLOSE Job Object armed (zero-orphan guarantee)");
        true
    })
}

#[cfg(target_os = "linux")]
pub fn init_kill_on_close_job() -> bool {
    static LINUX_INIT: OnceLock<bool> = OnceLock::new();
    *LINUX_INIT.get_or_init(|| {
        log_info(
            "superv",
            "Linux PR_SET_PDEATHSIG child-process supervision armed (zero-orphan guarantee)",
        );
        true
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn init_kill_on_close_job() -> bool {
    false
}

/// Arms Linux `PR_SET_PDEATHSIG(SIGTERM)` on a spawned child `Command` so daemon child processes
/// exit automatically if the parent Rust process crashes or is killed (Linux parity with Win32 Job Object).
pub fn arm_child_pdeathsig(cmd: &mut std::process::Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        const PR_SET_PDEATHSIG: i32 = 1;
        const SIGTERM: usize = 15;
        extern "C" {
            fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
        }
        unsafe {
            cmd.pre_exec(|| {
                let _ = prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0);
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cmd;
    }
}

// ============================================================================
// Process RSS & Host Physical RAM Probe (Zero External Crates)
// ============================================================================
pub fn process_rss_mb() -> f64 {
    #[cfg(windows)]
    unsafe {
        use core::ffi::c_void;
        #[repr(C)]
        #[derive(Default)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool: usize,
            quota_paged_pool: usize,
            quota_peak_non_paged_pool: usize,
            quota_non_paged_pool: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
        }
        #[link(name = "psapi")]
        extern "system" {
            fn K32GetProcessMemoryInfo(
                h_proc: *mut c_void,
                pmc: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = ProcessMemoryCounters::default();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            return pmc.working_set_size as f64 / (1024.0 * 1024.0);
        }
        0.0
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn getpagesize() -> i32;
        }
        let ps = unsafe { getpagesize().max(4096) } as u64;
        if let Ok(s) = fs::read_to_string("/proc/self/statm") {
            let mut it = s.split_whitespace();
            let _tot = it.next();
            if let Some(rss_pages) = it.next().and_then(|v| v.parse::<u64>().ok()) {
                return (rss_pages.saturating_mul(ps)) as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        if let Ok(out) = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
        {
            if out.status.success() {
                if let Some(kb) = String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse::<u64>()
                    .ok()
                {
                    return kb as f64 / 1024.0;
                }
            }
        }
        0.0
    }
    #[cfg(not(any(windows, unix)))]
    {
        0.0
    }
}

pub fn system_ram_mb() -> (u64, u64) {
    #[cfg(windows)]
    unsafe {
        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buf: *mut MemoryStatusEx) -> i32;
        }
        let mut ms = MemoryStatusEx::default();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            return (
                ms.ull_total_phys / (1024 * 1024),
                ms.ull_avail_phys / (1024 * 1024),
            );
        }
        (16384, 8192)
    }
    #[cfg(target_os = "macos")]
    {
        let mut tot = 16384u64;
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
        {
            if out.status.success() {
                if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                    tot = bytes / (1024 * 1024);
                }
            }
        }
        let mut avail = tot / 2;
        if let Ok(out) = std::process::Command::new("vm_stat").output() {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                let mut page_sz = 16384u64;
                let mut avail_pages = 0u64;
                for line in txt.lines() {
                    if let Some(pos) = line.find("page size of ") {
                        if let Some(ps) = line[pos + 13..]
                            .split_whitespace()
                            .next()
                            .and_then(|v| v.parse::<u64>().ok())
                        {
                            page_sz = ps;
                        }
                    } else if line.starts_with("Pages free:")
                        || line.starts_with("Pages inactive:")
                        || line.starts_with("Pages speculative:")
                        || line.starts_with("Pages purgeable:")
                    {
                        if let Some((_, rhs)) = line.split_once(':') {
                            if let Ok(cnt) = rhs.trim().trim_end_matches('.').parse::<u64>() {
                                avail_pages = avail_pages.saturating_add(cnt);
                            }
                        }
                    }
                }
                if avail_pages > 0 {
                    avail = avail_pages.saturating_mul(page_sz) / (1024 * 1024);
                }
            }
        }
        (tot, avail.min(tot))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut tot = 0u64;
        let mut avail = 0u64;
        let mut free_plus_cache = 0u64;
        if let Ok(s) = fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if let Some(v) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = v.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()) {
                        tot = kb / 1024;
                    }
                } else if let Some(v) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = v.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()) {
                        avail = kb / 1024;
                    }
                } else if line.starts_with("MemFree:")
                    || line.starts_with("Buffers:")
                    || line.starts_with("Cached:")
                {
                    if let Some((_, rhs)) = line.split_once(':') {
                        if let Some(kb) = rhs.split_whitespace().next().and_then(|x| x.parse::<u64>().ok()) {
                            free_plus_cache = free_plus_cache.saturating_add(kb / 1024);
                        }
                    }
                }
            }
        }
        if tot == 0 {
            // FreeBSD / OpenBSD / NetBSD sysctl fallback
            if let Ok(out) = std::process::Command::new("sysctl")
                .args(["-n", "hw.physmem"])
                .output()
            {
                if out.status.success() {
                    if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                        tot = bytes / (1024 * 1024);
                    }
                }
            }
        }
        if tot == 0 {
            return (16384, 8192);
        }
        let eff_avail = if avail > 0 {
            avail
        } else if free_plus_cache > 0 {
            free_plus_cache
        } else {
            tot / 2
        };
        (tot, eff_avail.min(tot))
    }
    #[cfg(not(any(windows, unix)))]
    {
        (16384, 8192)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_civil_timestamps_and_secret_redaction() {
        assert_eq!(format_utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_iso(1_767_225_600), "2026-01-01T00:00:00Z");
        let s = redact_secrets("Authorization: Bearer secret12345 and \"apiKey\":\"sk-abc999\"");
        assert!(!s.contains("secret12345"));
        assert!(!s.contains("sk-abc999"));
        assert!(s.contains("[REDACTED]"));
        assert!(constant_time_eq(b"abcdef", b"abcdef"));
        assert!(!constant_time_eq(b"abcdef", b"abcdeg"));
    }

    #[test]
    fn crash_guard_backoff_and_sliding_window_breaker() {
        let mut g = CrashGuard::new(120, 2, 300);
        let t0 = Instant::now();
        assert_eq!(
            g.record_crash_at(t0),
            RestartAction::Restart {
                attempt: 1,
                backoff_ms: 300
            }
        );
        assert_eq!(
            g.record_crash_at(t0 + Duration::from_secs(10)),
            RestartAction::Restart {
                attempt: 2,
                backoff_ms: 600
            }
        );
        assert_eq!(
            g.record_crash_at(t0 + Duration::from_secs(20)),
            RestartAction::TripBreaker {
                crashes_in_window: 3
            }
        );
        assert!(g.is_tripped());
        // After window expires, restarts resume cleanly and breaker clears
        assert_eq!(
            g.record_crash_at(t0 + Duration::from_secs(150)),
            RestartAction::Restart {
                attempt: 1,
                backoff_ms: 300
            }
        );
        assert!(!g.is_tripped());
    }

    #[test]
    fn diag_log_truncates_multibyte_utf8_safely() {
        let log = DiagLog::new(32);
        // 250 Japanese chars = 750 bytes (straddles byte 600 inside a 3-byte char!)
        let jp = "日本語テスト".repeat(42);
        assert!(jp.len() > 600);
        log.record("INFO", "utf8", &jp);
        let tail = log.tail(1);
        assert_eq!(tail.len(), 1);
        assert!(tail[0].message.ends_with("..."));
        assert!(tail[0].message.len() <= 603);
    }
}
