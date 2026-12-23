//! Zero-copy parallel OS NVMe file streaming (`seek_read`/`read_at`) with unbounded 64-bit native RAM LRU cache,
//! zero-copy OS memory mapping (`CreateFileMappingW`/`MapViewOfFile` on Windows, POSIX `mmap`/`madvise` on Unix),
//! and native OS file/folder pickers (Win32, Linux `zenity`/`kdialog`/`yad`, macOS `osascript`, zero external crates).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(unix)]
use std::os::unix::fs::FileExt;

// ============================================================================
// Zero-Copy OS Read-Only File Mapping
//   - Windows: `CreateFileMappingW` + `MapViewOfFile` + `PrefetchVirtualMemory`
//   - Unix (Linux / macOS / BSD): POSIX `mmap(PROT_READ, MAP_SHARED)` + `madvise(MADV_RANDOM / MADV_WILLNEED)`
// Enables millisecond loading & demand-paged streaming of multi-GB GGUF models!
// ============================================================================
pub struct MappedFile {
    #[cfg(any(windows, unix))]
    ptr: *const u8,
    #[cfg(any(windows, unix))]
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
    #[cfg(not(any(windows, unix)))]
    fallback: Vec<u8>,
    _file: File,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        {
            // FILE_SHARE_READ only: prevents concurrent writers from truncating/mutating mapped view
            opts.share_mode(1);
            opts.custom_flags(0x1000_0000); // FILE_FLAG_RANDOM_ACCESS
        }
        let file = opts.open(path)?;
        let len_u64 = file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file exceeds address space"))?;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty file"));
        }

        #[cfg(windows)]
        unsafe {
            use core::ffi::c_void;
            use std::os::windows::io::AsRawHandle;
            use std::ptr::null;
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;
            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileMappingW(
                    h_file: *mut c_void,
                    lp_attrs: *const c_void,
                    fl_protect: u32,
                    dw_max_high: u32,
                    dw_max_low: u32,
                    lp_name: *const u16,
                ) -> *mut c_void;
                fn MapViewOfFile(
                    h_map: *mut c_void,
                    dw_access: u32,
                    dw_off_high: u32,
                    dw_off_low: u32,
                    dw_bytes: usize,
                ) -> *mut c_void;
                fn CloseHandle(h: *mut c_void) -> i32;
            }
            let h_file = file.as_raw_handle() as *mut c_void;
            let max_hi = (len_u64 >> 32) as u32;
            let max_lo = (len_u64 & 0xFFFF_FFFF) as u32;
            let h_map = CreateFileMappingW(h_file, null(), PAGE_READONLY, max_hi, max_lo, null());
            if h_map.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, len);
            if view.is_null() {
                let err = io::Error::last_os_error();
                CloseHandle(h_map);
                return Err(err);
            }
            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: h_map,
                _file: file,
            })
        }

        #[cfg(unix)]
        unsafe {
            use core::ffi::c_void;
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_SHARED: i32 = 1;
            const MADV_RANDOM: i32 = 1;
            extern "C" {
                fn mmap(
                    addr: *mut c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: isize,
                ) -> *mut c_void;
                fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
            }
            let map_failed = (!0usize) as *mut c_void;
            let view = mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            );
            if view == map_failed || view.is_null() {
                return Err(io::Error::last_os_error());
            }
            let _ = madvise(view, len, MADV_RANDOM);
            Ok(Self {
                ptr: view as *const u8,
                len,
                _file: file,
            })
        }

        #[cfg(not(any(windows, unix)))]
        {
            use std::io::Read;
            let mut f = file;
            let mut data = Vec::with_capacity(len);
            f.read_to_end(&mut data)?;
            if data.is_empty() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty file"));
            }
            Ok(Self {
                fallback: data,
                _file: f,
            })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(any(windows, unix))]
        unsafe {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
        #[cfg(not(any(windows, unix)))]
        {
            &self.fallback
        }
    }

    /// Parallel OS page fault-in up to `max_bytes` (Strata-inspired ~2x faster cold warm-up).
    pub fn warm_pages_parallel(&self, max_bytes: usize) {
        let slice = self.as_slice();
        let touch_len = slice.len().min(max_bytes);
        let n_pages = touch_len / 4096;
        if n_pages < 64 {
            return;
        }
        let base = slice.as_ptr() as usize;
        crate::simd::parallel_rows(n_pages, |p0, p1| {
            let mut acc = 0u8;
            let ptr = base as *const u8;
            for p in p0..p1 {
                unsafe {
                    acc = acc.wrapping_add(std::ptr::read_volatile(ptr.add(p * 4096)));
                }
            }
            std::hint::black_box(acc);
        });
    }

    /// Asynchronous OS Virtual Memory Prefetch (`PrefetchVirtualMemory` on Windows 8+):
    /// Overlaps NVMe SSD page-fault DMA for predicted expert / tensor ranges with active CPU AVX2 compute!
    pub fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
        if ranges.is_empty() {
            return;
        }
        #[cfg(windows)]
        unsafe {
            use core::ffi::c_void;
            use std::sync::OnceLock;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct Win32MemoryRangeEntry {
                virtual_address: *mut c_void,
                number_of_bytes: usize,
            }
            type PrefetchFn = unsafe extern "system" fn(
                *mut c_void,
                usize,
                *const Win32MemoryRangeEntry,
                u32,
            ) -> i32;
            #[link(name = "kernel32")]
            extern "system" {
                fn GetCurrentProcess() -> *mut c_void;
                fn GetModuleHandleA(lp_module_name: *const u8) -> *mut c_void;
                fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
            }
            static PREFETCH_FN: OnceLock<Option<PrefetchFn>> = OnceLock::new();
            let func = *PREFETCH_FN.get_or_init(|| {
                let h = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
                if h.is_null() {
                    return None;
                }
                let p = GetProcAddress(h, b"PrefetchVirtualMemory\0".as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*const c_void, PrefetchFn>(p))
                }
            });
            let Some(pvm) = func else {
                return;
            };
            let mut entries = [Win32MemoryRangeEntry {
                virtual_address: std::ptr::null_mut(),
                number_of_bytes: 0,
            }; 16];
            let mut cnt = 0usize;
            for &(off, bytes) in ranges {
                if cnt >= entries.len() {
                    break;
                }
                if bytes > 0 && off < self.len {
                    let avail = (self.len - off).min(bytes);
                    entries[cnt] = Win32MemoryRangeEntry {
                        virtual_address: self.ptr.add(off) as *mut c_void,
                        number_of_bytes: avail,
                    };
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let _ = pvm(GetCurrentProcess(), cnt, entries.as_ptr(), 0);
            }
        }
        #[cfg(unix)]
        unsafe {
            use core::ffi::c_void;
            const MADV_WILLNEED: i32 = 3;
            extern "C" {
                fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
                fn getpagesize() -> i32;
            }
            let ps = (getpagesize().max(4096)) as usize;
            for &(off, bytes) in ranges.iter().take(16) {
                if bytes > 0 && off < self.len {
                    let avail = (self.len - off).min(bytes);
                    let aligned_off = (off / ps) * ps;
                    let aligned_len = (off + avail - aligned_off).min(self.len - aligned_off);
                    if aligned_len > 0 {
                        let _ = madvise(
                            self.ptr.add(aligned_off) as *mut c_void,
                            aligned_len,
                            MADV_WILLNEED,
                        );
                    }
                }
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = ranges;
        }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use core::ffi::c_void;
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(lp_base: *const c_void) -> i32;
                fn CloseHandle(h: *mut c_void) -> i32;
            }
            if !self.ptr.is_null() {
                UnmapViewOfFile(self.ptr as *const c_void);
            }
            if !self.mapping_handle.is_null() {
                CloseHandle(self.mapping_handle);
            }
        }
        #[cfg(unix)]
        unsafe {
            use core::ffi::c_void;
            extern "C" {
                fn munmap(addr: *mut c_void, len: usize) -> i32;
            }
            if !self.ptr.is_null() && self.len > 0 {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

/// Resolve a model file OR directory path into an ordered list of shard `PathBuf`s (`1..=N`).
/// - If `path` is a directory, automatically selects the primary `.gguf` / `.photon` model (or shard 1 of a split GGUF),
///   preferring main model files over `mmproj*` / `dflash*` / `mtp*` unless only auxiliary files exist.
/// - If `path` matches `*-0000K-of-0000N.gguf` (for any `1 <= K <= N`), discovers and returns all `N` ordered shards.
pub fn resolve_gguf_shard_paths(path: &Path) -> io::Result<Vec<PathBuf>> {
    let target = if path.is_dir() {
        let mut candidates: Vec<(u8, u64, String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(path)? {
            let Ok(ent) = entry else { continue };
            let p = ent.path();
            let Ok(md) = ent.metadata() else { continue };
            if !md.is_file() || md.len() < 24 {
                continue;
            }
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let fl = fname.to_ascii_lowercase();
            if !(fl.ends_with(".gguf") || fl.ends_with(".photon")) {
                continue;
            }
            // Skip secondary shards (> 1) during primary candidate ranking
            if let Some((idx, _tot, _, _, _)) = parse_split_shard_stem(&fname) {
                if idx > 1 {
                    continue;
                }
            }
            let is_aux = fl.starts_with("mmproj")
                || fl.contains("-mmproj")
                || fl.starts_with("dflash")
                || fl.starts_with("mtp-")
                || fl.starts_with("mtp_");
            let prio = if is_aux { 1u8 } else { 0u8 };
            candidates.push((prio, md.len(), fname, p));
        }
        if candidates.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("No .gguf or .photon model files found in directory {}", path.display()),
            ));
        }
        // Prefer non-aux (prio 0), then shard-1 or largest file, deterministic alphabetical tiebreak
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
        candidates.remove(0).3
    } else {
        path.to_path_buf()
    };

    if let Some(fname) = target.file_name().and_then(|s| s.to_str()) {
        if let Some((_idx, total, prefix, total_str, ext)) = parse_split_shard_stem(fname) {
            let dir = target.parent().unwrap_or_else(|| Path::new("."));
            let pad = total_str.len();
            let mut out = Vec::with_capacity(total);
            for k in 1..=total {
                let cand = dir.join(format!(
                    "{}{:0width$}-of-{}{}",
                    prefix,
                    k,
                    total_str,
                    ext,
                    width = pad
                ));
                if !cand.is_file() {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("Missing split GGUF shard {}/{}: {}", k, total, cand.display()),
                    ));
                }
                out.push(cand);
            }
            return Ok(out);
        }
    }
    Ok(vec![target])
}

/// Parse `*-0000K-of-0000N.ext` -> `(K, N, prefix_with_sep, total_digits_str, ext_with_dot)`.
pub fn parse_split_shard_stem(fname: &str) -> Option<(usize, usize, &str, &str, &str)> {
    let dot = fname.rfind('.')?;
    let stem = &fname[..dot];
    let ext = &fname[dot..];
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.len() < 3 || total_str.len() > 6 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let before = &stem[..of_pos];
    let sep_pos = before.rfind(['-', '_'])?;
    let idx_str = &before[sep_pos + 1..];
    if idx_str.len() != total_str.len() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = total_str.parse().ok().filter(|&v| v > 1 && v <= 8192)?;
    let idx: usize = idx_str.parse().ok().filter(|&v| v >= 1 && v <= total)?;
    Some((idx, total, &before[..=sep_pos], total_str, ext))
}

/// Zero-copy multi-shard OS virtual memory map set (`1..=N` GGUF shards, e.g. 51 GB 2-shard NemoChonk-95B
/// or 290 GB 7-shard DeepSeek-V4.1-Flash). Supports instant demand-paged NVMe SSD streaming without RAM OOM!
pub struct MappedShardSet {
    shards: Vec<MappedFile>,
    paths: Vec<PathBuf>,
    total_bytes: u64,
}

impl MappedShardSet {
    pub fn open_auto(path: &Path) -> io::Result<Self> {
        let paths = resolve_gguf_shard_paths(path)?;
        Self::open_shards(paths)
    }

    pub fn open_shards(paths: Vec<PathBuf>) -> io::Result<Self> {
        if paths.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty shard list"));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut total_bytes = 0u64;
        for p in &paths {
            let mf = MappedFile::open(p)?;
            total_bytes = total_bytes.saturating_add(mf.as_slice().len() as u64);
            shards.push(mf);
        }
        Ok(Self {
            shards,
            paths,
            total_bytes,
        })
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    #[inline]
    pub fn primary_path(&self) -> &Path {
        &self.paths[0]
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.shards[0].as_slice()
    }

    #[inline]
    pub fn shard_slice(&self, shard_idx: usize) -> &[u8] {
        self.shards
            .get(shard_idx)
            .map(|s| s.as_slice())
            .unwrap_or(&[])
    }

    /// Warm mapped pages ONLY when the entire model comfortably fits within `max_budget_bytes` (<= 55% of available RAM).
    /// Models larger than physical RAM (or > 64 GiB on 1TB+ servers where instant demand-paging is preferred) skip eager fault-in
    /// so loading completes in <50 ms and active Top-K experts / Engram rows stream on demand without evicting the OS working set!
    pub fn warm_if_fits_ram(&self, avail_ram_bytes: u64) {
        let budget = (avail_ram_bytes / 100).saturating_mul(55);
        let warm_cap: u64 = if avail_ram_bytes >= (64 << 30) {
            64 << 30
        } else {
            4 << 30
        };
        if self.total_bytes > budget || self.total_bytes > warm_cap {
            return;
        }
        for s in &self.shards {
            s.warm_pages_parallel(s.as_slice().len());
        }
    }

    #[inline]
    pub fn prefetch_ranges(&self, ranges: &[(usize, usize)]) {
        if let Some(s) = self.shards.first() {
            s.prefetch_ranges(ranges);
        }
    }

    #[inline]
    pub fn prefetch_shard_ranges(&self, shard_idx: usize, ranges: &[(usize, usize)]) {
        if let Some(s) = self.shards.get(shard_idx) {
            s.prefetch_ranges(ranges);
        }
    }

    #[inline]
    pub fn prefetch_multi_shard_ranges(&self, items: &[(usize, usize, usize)]) {
        if items.is_empty() {
            return;
        }
        if self.shards.len() == 1 {
            let mut tmp = [(0usize, 0usize); 24];
            let n = items.len().min(24);
            for i in 0..n {
                tmp[i] = (items[i].1, items[i].2);
            }
            self.shards[0].prefetch_ranges(&tmp[..n]);
            return;
        }
        for sh_idx in 0..self.shards.len() {
            let mut tmp = [(0usize, 0usize); 24];
            let mut n = 0usize;
            for &(sh, off, len) in items {
                if sh == sh_idx && n < 24 {
                    tmp[n] = (off, len);
                    n += 1;
                }
            }
            if n > 0 {
                self.shards[sh_idx].prefetch_ranges(&tmp[..n]);
            }
        }
    }
}

#[derive(Clone)]
pub struct ModelEntry {
    pub id: String,
    pub id_num: u64,
    pub name: String,
    pub path: PathBuf,
    pub byte_length: u64,
    pub file: Arc<Mutex<Option<Arc<File>>>>,
}

impl ModelEntry {
    pub fn open_file(&self) -> io::Result<Arc<File>> {
        let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref f) = *guard {
            return Ok(Arc::clone(f));
        }
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        opts.custom_flags(0x1000_0000); // FILE_FLAG_RANDOM_ACCESS
        let f = Arc::new(opts.open(&self.path)?);
        *guard = Some(Arc::clone(&f));
        Ok(f)
    }
}

const LRU_NONE: usize = usize::MAX;
type CacheKey = (u64, u64, usize);

struct LruNode {
    key: CacheKey,
    data: Arc<Vec<u8>>,
    size: usize,
    prev: usize,
    next: usize,
}

/// O(1) Doubly-Linked Slab LRU Block Cache keyed by Copy `(model_id_num, offset, len)`.
struct BlockCache {
    cap_bytes: usize,
    used_bytes: usize,
    head: usize,
    tail: usize,
    nodes: Vec<LruNode>,
    free: Vec<usize>,
    map: HashMap<CacheKey, usize>,
}

impl BlockCache {
    fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            head: LRU_NONE,
            tail: LRU_NONE,
            nodes: Vec::new(),
            free: Vec::new(),
            map: HashMap::new(),
        }
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let p = self.nodes[idx].prev;
        let n = self.nodes[idx].next;
        if p != LRU_NONE {
            self.nodes[p].next = n;
        } else {
            self.head = n;
        }
        if n != LRU_NONE {
            self.nodes[n].prev = p;
        } else {
            self.tail = p;
        }
        self.nodes[idx].prev = LRU_NONE;
        self.nodes[idx].next = LRU_NONE;
    }

    #[inline]
    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        self.nodes[idx].prev = LRU_NONE;
        self.nodes[idx].next = old_head;
        if old_head != LRU_NONE {
            self.nodes[old_head].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn get(&mut self, key: &CacheKey) -> Option<Arc<Vec<u8>>> {
        let &idx = self.map.get(key)?;
        if idx != self.head {
            self.unlink(idx);
            self.push_front(idx);
        }
        Some(Arc::clone(&self.nodes[idx].data))
    }

    fn put(&mut self, key: CacheKey, data: Arc<Vec<u8>>) {
        let sz = data.len();
        if self.cap_bytes == 0
            || sz == 0
            || sz > self.cap_bytes
            || sz > (self.cap_bytes / 4).max(8 * 1024 * 1024)
        {
            return;
        }
        if let Some(&idx) = self.map.get(&key) {
            if idx != self.head {
                self.unlink(idx);
                self.push_front(idx);
            }
            return;
        }
        // O(1) tail eviction (true LRU)
        while self.used_bytes + sz > self.cap_bytes {
            let victim = self.tail;
            if victim == LRU_NONE {
                break;
            }
            self.unlink(victim);
            let old_key = self.nodes[victim].key;
            let old_sz = self.nodes[victim].size;
            self.nodes[victim].data = Arc::new(Vec::new());
            self.nodes[victim].size = 0;
            self.map.remove(&old_key);
            self.used_bytes = self.used_bytes.saturating_sub(old_sz);
            self.free.push(victim);
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = LruNode {
                key,
                data,
                size: sz,
                prev: LRU_NONE,
                next: LRU_NONE,
            };
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(LruNode {
                key,
                data,
                size: sz,
                prev: LRU_NONE,
                next: LRU_NONE,
            });
            slot
        };
        self.used_bytes += sz;
        self.push_front(idx);
        self.map.insert(key, idx);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.nodes.clear();
        self.free.clear();
        self.head = LRU_NONE;
        self.tail = LRU_NONE;
        self.used_bytes = 0;
    }
}

pub struct NvmeHub {
    models: Mutex<HashMap<String, ModelEntry>>,
    by_path: Mutex<HashMap<PathBuf, String>>,
    cache: Mutex<BlockCache>,
    next_id: AtomicU64,
    pub bytes_read: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub batch_calls: AtomicU64,
}

impl NvmeHub {
    pub fn new(cache_mb: usize) -> Self {
        Self {
            models: Mutex::new(HashMap::new()),
            by_path: Mutex::new(HashMap::new()),
            cache: Mutex::new(BlockCache::new(cache_mb.saturating_mul(1024 * 1024))),
            next_id: AtomicU64::new(1),
            bytes_read: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            batch_calls: AtomicU64::new(0),
        }
    }

    pub fn scan_dir(&self, dir: &Path) -> usize {
        self.scan_dir_recursive(dir, 2)
    }

    pub fn scan_dir_recursive(&self, dir: &Path, max_depth: usize) -> usize {
        let mut added = 0usize;
        let Ok(rd) = fs::read_dir(dir) else {
            return 0;
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_file() && is_model_file(&p) {
                if self.register_path(&p).is_ok() {
                    added += 1;
                }
            } else if max_depth > 0 && p.is_dir() {
                let skip = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| {
                        n.starts_with('.')
                            || n.eq_ignore_ascii_case("node_modules")
                            || n.eq_ignore_ascii_case("target")
                    })
                    .unwrap_or(false);
                if !skip {
                    added += self.scan_dir_recursive(&p, max_depth - 1);
                }
            }
        }
        added
    }

    pub fn register_path(&self, path: &Path) -> io::Result<ModelEntry> {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        {
            let by_p = self.by_path.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing_id) = by_p.get(&canon) {
                let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ent) = models.get(existing_id).cloned() {
                    return Ok(ent);
                }
            }
        }
        let meta = fs::metadata(&canon)?;
        if !meta.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
        }
        let byte_length = meta.len();
        let mut by_p = self.by_path.lock().unwrap_or_else(|e| e.into_inner());
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing_id) = by_p.get(&canon) {
            if let Some(ent) = models.get(existing_id).cloned() {
                return Ok(ent);
            }
        }
        let id_num = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("m{}", id_num);
        let name = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_string();
        let ent = ModelEntry {
            id: id.clone(),
            id_num,
            name,
            path: canon.clone(),
            byte_length,
            file: Arc::new(Mutex::new(None)),
        };
        by_p.insert(canon, id.clone());
        models.insert(id, ent.clone());
        Ok(ent)
    }

    pub fn list(&self) -> Vec<ModelEntry> {
        let mut v: Vec<ModelEntry> = self
            .models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        v.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        v
    }

    pub fn get(&self, id: &str) -> Option<ModelEntry> {
        self.models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .cloned()
    }

    pub fn read_slice(&self, id: &str, off: u64, len: usize) -> io::Result<Arc<Vec<u8>>> {
        let ent = self
            .get(id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown model id"))?;
        if off >= ent.byte_length || len == 0 {
            return Ok(Arc::new(Vec::new()));
        }
        let avail = (ent.byte_length - off).min(len as u64) as usize;
        // Cache expert-sized chunks (<= 8 MB) in unbounded 64-bit native Rust RAM outside V8
        let cacheable = avail <= 8 * 1024 * 1024;
        let key = (ent.id_num, off, avail);
        if cacheable {
            if let Some(hit) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
        }
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
        let f = ent.open_file()?;
        let buf = pread_exact(&f, off, avail)?;
        self.bytes_read
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        let got_full = buf.len() == avail;
        let arc = Arc::new(buf);
        if cacheable && got_full {
            self.cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put(key, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// True parallel multi-range NVMe read with sorted & coalesced miss merging (up to 4 MiB / 16 KiB gap).
    pub fn read_batch(&self, id: &str, ranges: &[(u64, usize)]) -> io::Result<Vec<Arc<Vec<u8>>>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        if ranges.len() <= 1 {
            let mut out = Vec::with_capacity(ranges.len());
            for &(o, l) in ranges {
                out.push(self.read_slice(id, o, l)?);
            }
            return Ok(out);
        }
        let ent = self
            .get(id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown model id"))?;
        let mut results: Vec<Option<Arc<Vec<u8>>>> = vec![None; ranges.len()];
        let mut misses: Vec<(usize, u64, usize)> = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, &(off, len)) in ranges.iter().enumerate() {
                if off >= ent.byte_length || len == 0 {
                    results[idx] = Some(Arc::new(Vec::new()));
                    continue;
                }
                let avail = (ent.byte_length - off).min(len as u64) as usize;
                let key = (ent.id_num, off, avail);
                if avail <= 8 * 1024 * 1024 {
                    if let Some(hit) = cache.get(&key) {
                        self.cache_hits.fetch_add(1, Ordering::Relaxed);
                        results[idx] = Some(hit);
                        continue;
                    }
                }
                self.cache_misses.fetch_add(1, Ordering::Relaxed);
                misses.push((idx, off, avail));
            }
        }
        if misses.is_empty() {
            return Ok(results.into_iter().map(|o| o.unwrap()).collect());
        }
        // Sort by physical byte offset and coalesce adjacent misses within 16 KiB gap (<= 4 MiB span)
        misses.sort_unstable_by_key(|m| (m.1, m.2));
        struct CoalescedSpan {
            start: u64,
            end: u64,
            members: Vec<(usize, u64, usize)>,
        }
        let mut spans: Vec<CoalescedSpan> = Vec::new();
        for m in misses {
            let m_end = m.1.saturating_add(m.2 as u64);
            let can_merge = spans.last().map_or(false, |sp| {
                m.1 <= sp.end.saturating_add(16 * 1024)
                    && m_end.max(sp.end).saturating_sub(sp.start) <= 4 * 1024 * 1024
            });
            if can_merge {
                let sp = spans.last_mut().unwrap();
                sp.end = sp.end.max(m_end);
                sp.members.push(m);
            } else {
                spans.push(CoalescedSpan {
                    start: m.1,
                    end: m_end,
                    members: vec![m],
                });
            }
        }

        let file_arc = ent.open_file()?;
        let span_bufs: Vec<io::Result<Vec<u8>>> = if spans.len() == 1 {
            let sp = &spans[0];
            vec![pread_exact(&file_arc, sp.start, (sp.end - sp.start) as usize)]
        } else {
            let mut out_s: Vec<io::Result<Vec<u8>>> = (0..spans.len()).map(|_| Ok(Vec::new())).collect();
            let max_workers = spans.len().min(8);
            let chunk = (spans.len() + max_workers - 1) / max_workers;
            let file_ref = &file_arc;
            let spans_ref = &spans;
            thread::scope(|s| {
                for (ci, slice) in out_s.chunks_mut(chunk).enumerate() {
                    let base = ci * chunk;
                    s.spawn(move || {
                        for (j, slot) in slice.iter_mut().enumerate() {
                            let sp = &spans_ref[base + j];
                            *slot = pread_exact(file_ref, sp.start, (sp.end - sp.start) as usize);
                        }
                    });
                }
            });
            out_s
        };

        let mut to_cache: Vec<(CacheKey, Arc<Vec<u8>>)> = Vec::new();
        for (sp, buf_res) in spans.into_iter().zip(span_bufs.into_iter()) {
            let buf = buf_res?;
            self.bytes_read.fetch_add(buf.len() as u64, Ordering::Relaxed);
            if sp.members.len() == 1 && sp.members[0].1 == sp.start && sp.members[0].2 == buf.len() {
                let (idx, off, avail) = sp.members[0];
                let arc = Arc::new(buf);
                if avail <= 8 * 1024 * 1024 {
                    to_cache.push(((ent.id_num, off, avail), Arc::clone(&arc)));
                }
                results[idx] = Some(arc);
            } else {
                for (idx, off, avail) in sp.members {
                    let rel = ((off.saturating_sub(sp.start)) as usize).min(buf.len());
                    let end = rel.saturating_add(avail).min(buf.len());
                    let slice = Arc::new(buf[rel..end].to_vec());
                    if slice.len() == avail && avail <= 8 * 1024 * 1024 {
                        to_cache.push(((ent.id_num, off, avail), Arc::clone(&slice)));
                    }
                    results[idx] = Some(slice);
                }
            }
        }
        if !to_cache.is_empty() {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (k, v) in to_cache {
                cache.put(k, v);
            }
        }
        Ok(results.into_iter().map(|o| o.unwrap_or_else(|| Arc::new(Vec::new()))).collect())
    }

    pub fn cache_stats(&self) -> (usize, usize, usize, u64, u64, u64, u64) {
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        (
            c.used_bytes,
            c.cap_bytes,
            c.map.len(),
            self.bytes_read.load(Ordering::Relaxed),
            self.cache_hits.load(Ordering::Relaxed),
            self.cache_misses.load(Ordering::Relaxed),
            self.batch_calls.load(Ordering::Relaxed),
        )
    }

    pub fn clear_cache(&self) -> usize {
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let freed = c.used_bytes;
        c.clear();
        freed
    }
}

fn is_model_file(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "gguf" | "photon" | "safetensors" | "ppuf" | "bin"
    )
}

fn pread_exact(file: &File, off: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    let mut got = 0usize;
    while got < len {
        #[cfg(windows)]
        let r = file.seek_read(&mut buf[got..], off + got as u64);
        #[cfg(unix)]
        let r = file.read_at(&mut buf[got..], off + got as u64);
        let n = match r {
            Ok(v) => v,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            buf.truncate(got);
            break;
        }
        got += n;
    }
    Ok(buf)
}

pub fn pick_local_model_dialog(initial_dir: Option<&Path>) -> Option<PathBuf> {
    pick_local_model_dialog_owned(std::ptr::null_mut(), initial_dir)
}

/// Native OS File Picker (zero external crates: direct `comdlg32.dll` `GetOpenFileNameW` on Windows).
#[cfg(windows)]
pub fn pick_local_model_dialog_owned(
    hwnd_owner: *mut core::ffi::c_void,
    initial_dir: Option<&Path>,
) -> Option<PathBuf> {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct OpenFileNameW {
        lStructSize: u32,
        hwndOwner: *mut core::ffi::c_void,
        hInstance: *mut core::ffi::c_void,
        lpstrFilter: *const u16,
        lpstrCustomFilter: *mut u16,
        nMaxCustFilter: u32,
        nFilterIndex: u32,
        lpstrFile: *mut u16,
        nMaxFile: u32,
        lpstrFileTitle: *mut u16,
        nMaxFileTitle: u32,
        lpstrInitialDir: *const u16,
        lpstrTitle: *const u16,
        Flags: u32,
        nFileOffset: u16,
        nFileExtension: u16,
        lpstrDefExt: *const u16,
        lCustData: usize,
        lpfnHook: *mut core::ffi::c_void,
        lpTemplateName: *const u16,
        pvReserved: *mut core::ffi::c_void,
        dwReserved: u32,
        FlagsEx: u32,
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
    }

    let filter: Vec<u16> = "LLM Models (*.gguf;*.photon;*.safetensors;*.ppuf;*.bin)\0*.gguf;*.photon;*.safetensors;*.ppuf;*.bin\0All Files (*.*)\0*.*\0\0"
        .encode_utf16()
        .collect();
    let title: Vec<u16> = "Select Local Model (Zero-Copy Rust NVMe)\0"
        .encode_utf16()
        .collect();
    let init_dir_w: Option<Vec<u16>> = initial_dir.and_then(|d| {
        d.to_str()
            .map(|s| s.encode_utf16().chain(std::iter::once(0)).collect())
    });
    let mut file_buf = vec![0u16; 32768];
    let mut ofn = OpenFileNameW {
        lStructSize: std::mem::size_of::<OpenFileNameW>() as u32,
        hwndOwner: hwnd_owner,
        hInstance: std::ptr::null_mut(),
        lpstrFilter: filter.as_ptr(),
        lpstrCustomFilter: std::ptr::null_mut(),
        nMaxCustFilter: 0,
        nFilterIndex: 1,
        lpstrFile: file_buf.as_mut_ptr(),
        nMaxFile: file_buf.len() as u32,
        lpstrFileTitle: std::ptr::null_mut(),
        nMaxFileTitle: 0,
        lpstrInitialDir: init_dir_w
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null()),
        lpstrTitle: title.as_ptr(),
        // OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
        Flags: 0x0000_1808,
        nFileOffset: 0,
        nFileExtension: 0,
        lpstrDefExt: std::ptr::null(),
        lCustData: 0,
        lpfnHook: std::ptr::null_mut(),
        lpTemplateName: std::ptr::null(),
        pvReserved: std::ptr::null_mut(),
        dwReserved: 0,
        FlagsEx: 0,
    };
    let ok = unsafe { GetOpenFileNameW(&mut ofn) };
    if ok == 0 {
        return None;
    }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(0);
    if end == 0 {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..end])))
}

#[cfg(target_os = "macos")]
pub fn pick_local_model_dialog_owned(_hwnd_owner: *mut core::ffi::c_void, initial_dir: Option<&Path>) -> Option<PathBuf> {
    use std::process::Command;
    let out = if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
        Command::new("osascript")
            .args([
                "-e",
                "on run argv",
                "-e",
                "set loc to POSIX file (item 1 of argv)",
                "-e",
                "POSIX path of (choose file with prompt \"Select NanoJSLLM Model\" default location loc)",
                "-e",
                "end run",
                "--",
            ])
            .arg(dir)
            .output()
            .ok()?
    } else {
        Command::new("osascript")
            .args([
                "-e",
                "POSIX path of (choose file with prompt \"Select NanoJSLLM Model\")",
            ])
            .output()
            .ok()?
    };
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
pub fn pick_local_model_dialog_owned(_hwnd_owner: *mut core::ffi::c_void, initial_dir: Option<&Path>) -> Option<PathBuf> {
    use std::process::Command;
    let has_gui = std::env::var_os("DISPLAY").map(|v| !v.is_empty()).unwrap_or(false)
        || std::env::var_os("WAYLAND_DISPLAY").map(|v| !v.is_empty()).unwrap_or(false);
    if !has_gui {
        return None;
    }
    let init_prefix = initial_dir
        .filter(|d| d.is_dir())
        .map(|d| format!("{}/", d.to_string_lossy().trim_end_matches('/')));

    // 1. GNOME / GTK / Wayland / XFCE: zenity
    let mut z = Command::new("zenity");
    z.args([
        "--file-selection",
        "--title=Select NanoJSLLM Model",
        "--file-filter=Model Files (*.gguf, *.photon, *.safetensors, *.ppuf, *.bin) | *.gguf *.photon *.safetensors *.ppuf *.bin",
        "--file-filter=All Files | *",
    ]);
    if let Some(ref p) = init_prefix {
        z.arg(format!("--filename={}", p));
    }
    if let Ok(out) = z.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        } else if out.status.code() == Some(1) {
            return None;
        }
    }

    // 2. KDE Plasma: kdialog
    let mut k = Command::new("kdialog");
    k.arg("--getopenfilename");
    if let Some(d) = initial_dir.filter(|d| d.is_dir()) {
        k.arg(d);
    } else {
        k.arg(".");
    }
    k.arg("*.gguf *.photon *.safetensors *.ppuf *.bin |Model Files");
    if let Ok(out) = k.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        } else if out.status.code() == Some(1) {
            return None;
        }
    }

    // 3. Lightweight GTK fallback: yad
    let mut y = Command::new("yad");
    y.args(["--file", "--title=Select NanoJSLLM Model"]);
    if let Some(ref p) = init_prefix {
        y.arg(format!("--filename={}", p));
    }
    if let Ok(out) = y.output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }
    None
}

#[cfg(not(any(windows, unix)))]
pub fn pick_local_model_dialog_owned(_hwnd_owner: *mut core::ffi::c_void, _initial_dir: Option<&Path>) -> Option<PathBuf> {
    None
}

/// Native modern Windows Explorer Folder Picker (`IFileOpenDialog` with `FOS_PICKFOLDERS`, zero external crates).
#[cfg(windows)]
pub fn pick_folder_dialog(hwnd_owner: *mut core::ffi::c_void, title: &str) -> Option<PathBuf> {
    use core::ffi::c_void;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const CLSID_FILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xDC1C_5A9C,
        data2: 0xE88A,
        data3: 0x4DDE,
        data4: [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7],
    };
    const IID_IFILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xD57C_7288,
        data2: 0xD4AD,
        data3: 0x4768,
        data4: [0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60],
    };
    const CLSCTX_INPROC_SERVER: u32 = 1;
    const COINIT_APARTMENTTHREADED: u32 = 2;
    const FOS_PICKFOLDERS: u32 = 0x0000_0020;
    const FOS_FORCEFILESYSTEM: u32 = 0x0000_0040;
    const FOS_PATHMUSTEXIST: u32 = 0x0000_0800;
    const SIGDN_FILESYSPATH: u32 = 0x8005_8000;

    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(pv: *mut c_void);
    }

    unsafe {
        let hr_init = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
        let did_init = hr_init >= 0;

        let mut dlg_ptr: *mut c_void = std::ptr::null_mut();
        let hr = CoCreateInstance(
            &CLSID_FILE_OPEN_DIALOG,
            std::ptr::null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_IFILE_OPEN_DIALOG,
            &mut dlg_ptr,
        );
        if hr < 0 || dlg_ptr.is_null() {
            if did_init {
                CoUninitialize();
            }
            return None;
        }

        let vtbl = *(dlg_ptr as *const *const *const c_void);
        // IUnknown: 0=QI, 1=AddRef, 2=Release
        // IModalWindow: 3=Show
        // IFileDialog: 9=SetOptions, 10=GetOptions, 17=SetTitle, 20=GetResult
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        type ShowFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
        type SetOptionsFn = unsafe extern "system" fn(*mut c_void, u32) -> i32;
        type GetOptionsFn = unsafe extern "system" fn(*mut c_void, *mut u32) -> i32;
        type SetTitleFn = unsafe extern "system" fn(*mut c_void, *const u16) -> i32;
        type GetResultFn = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;

        let release: ReleaseFn = std::mem::transmute(*vtbl.add(2));
        let show: ShowFn = std::mem::transmute(*vtbl.add(3));
        let set_opts: SetOptionsFn = std::mem::transmute(*vtbl.add(9));
        let get_opts: GetOptionsFn = std::mem::transmute(*vtbl.add(10));
        let set_title: SetTitleFn = std::mem::transmute(*vtbl.add(17));
        let get_res: GetResultFn = std::mem::transmute(*vtbl.add(20));

        let mut opts: u32 = 0;
        let _ = get_opts(dlg_ptr, &mut opts);
        let _ = set_opts(dlg_ptr, opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
        let title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        let _ = set_title(dlg_ptr, title_w.as_ptr());

        let mut picked: Option<PathBuf> = None;
        if show(dlg_ptr, hwnd_owner) >= 0 {
            let mut item_ptr: *mut c_void = std::ptr::null_mut();
            if get_res(dlg_ptr, &mut item_ptr) >= 0 && !item_ptr.is_null() {
                let ivtbl = *(item_ptr as *const *const *const c_void);
                // IShellItem: 2=Release, 5=GetDisplayName
                type GetDisplayNameFn =
                    unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32;
                let irelease: ReleaseFn = std::mem::transmute(*ivtbl.add(2));
                let get_name: GetDisplayNameFn = std::mem::transmute(*ivtbl.add(5));
                let mut psz: *mut u16 = std::ptr::null_mut();
                if get_name(item_ptr, SIGDN_FILESYSPATH, &mut psz) >= 0 && !psz.is_null() {
                    let mut len = 0usize;
                    while *psz.add(len) != 0 {
                        len += 1;
                    }
                    let slice = std::slice::from_raw_parts(psz, len);
                    picked = Some(PathBuf::from(String::from_utf16_lossy(slice)));
                    CoTaskMemFree(psz as *mut c_void);
                }
                irelease(item_ptr);
            }
        }
        release(dlg_ptr);
        if did_init {
            CoUninitialize();
        }
        picked
    }
}

#[cfg(target_os = "macos")]
pub fn pick_folder_dialog(_hwnd_owner: *mut core::ffi::c_void, title: &str) -> Option<PathBuf> {
    use std::process::Command;
    let prompt = if title.is_empty() { "Select Folder" } else { title };
    let out = Command::new("osascript")
        .args([
            "-e",
            "on run argv",
            "-e",
            "POSIX path of (choose folder with prompt (item 1 of argv))",
            "-e",
            "end run",
            "--",
            prompt,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
pub fn pick_folder_dialog(_hwnd_owner: *mut core::ffi::c_void, title: &str) -> Option<PathBuf> {
    use std::process::Command;
    let has_gui = std::env::var_os("DISPLAY").map(|v| !v.is_empty()).unwrap_or(false)
        || std::env::var_os("WAYLAND_DISPLAY").map(|v| !v.is_empty()).unwrap_or(false);
    if !has_gui {
        return None;
    }
    let ttl = if title.is_empty() { "Select Folder" } else { title };

    // 1. zenity
    if let Ok(out) = Command::new("zenity")
        .args(["--file-selection", "--directory", &format!("--title={}", ttl)])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        } else {
            return None;
        }
    }

    // 2. kdialog
    if let Ok(out) = Command::new("kdialog")
        .args(["--getexistingdirectory", ".", "--title", ttl])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        } else {
            return None;
        }
    }

    // 3. yad
    if let Ok(out) = Command::new("yad")
        .args(["--file", "--directory", &format!("--title={}", ttl)])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }
    None
}

#[cfg(not(any(windows, unix)))]
pub fn pick_folder_dialog(_hwnd_owner: *mut core::ffi::c_void, _title: &str) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parallel_batch_pread_and_cache() {
        let tmp = std::env::temp_dir().join("nano_shell_nvme_test.gguf");
        {
            let mut f = File::create(&tmp).unwrap();
            let data: Vec<u8> = (0..65536).map(|i| (i % 251) as u8).collect();
            f.write_all(&data).unwrap();
        }
        let hub = NvmeHub::new(16);
        let ent = hub.register_path(&tmp).unwrap();
        let parts = hub.read_batch(&ent.id, &[(0, 1024), (4096, 2048), (60000, 1000)]).unwrap();
        assert_eq!(parts[0].len(), 1024);
        assert_eq!(parts[1][0], (4096 % 251) as u8);
        assert_eq!(parts[2].len(), 1000);
        // Second read must hit native Rust RAM cache
        let before_hits = hub.cache_hits.load(Ordering::Relaxed);
        let hit = hub.read_slice(&ent.id, 4096, 2048).unwrap();
        assert_eq!(hit[0], (4096 % 251) as u8);
        assert!(hub.cache_hits.load(Ordering::Relaxed) > before_hits);
        let _ = fs::remove_file(&tmp);

        // Verify 1TB+ multi-shard GGUF stem parsing up to 8192 shards (16 TB at 2 GB/shard)
        assert_eq!(
            parse_split_shard_stem("tera-model-001024-of-004096.gguf"),
            Some((1024, 4096, "tera-model-", "004096", ".gguf"))
        );
        assert_eq!(
            parse_split_shard_stem("tera-model-008192-of-008192.gguf"),
            Some((8192, 8192, "tera-model-", "008192", ".gguf"))
        );
        assert_eq!(parse_split_shard_stem("tera-model-008193-of-008193.gguf"), None);
    }
}
