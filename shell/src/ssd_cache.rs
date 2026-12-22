//! Native NVMe filesystem persistence for NanoJSLLM's Strata 3-Tier Cache
//! (NJHT1 HeatMap, NJHOT1 4KB-aligned Contiguous Hot-Pack with range reads, NJKV1 KV Prefix).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub struct SsdCacheStore {
    root: PathBuf,
    handles: Mutex<HashMap<String, (Arc<File>, u64)>>,
    tmp_seq: AtomicU64,
}

impl SsdCacheStore {
    pub fn new(root: PathBuf) -> io::Result<Self> {
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            handles: Mutex::new(HashMap::new()),
            tmp_seq: AtomicU64::new(1),
        })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root
    }

    fn sanitize_key(raw_key: &str) -> io::Result<String> {
        let mut clean = String::with_capacity(raw_key.len());
        for ch in raw_key.chars() {
            if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
                clean.push(ch);
            } else {
                clean.push('_');
            }
        }
        if clean.is_empty()
            || clean.starts_with('.')
            || clean.ends_with('.')
            || clean.contains("..")
            || clean.len() > 200
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid cache key"));
        }
        // Reject Windows reserved device names (CON, PRN, AUX, NUL, COM1..9, LPT1..9)
        let stem = clean.split('.').next().unwrap_or("");
        let upper = stem.to_ascii_uppercase();
        let is_reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || ((upper.starts_with("COM") || upper.starts_with("LPT"))
                && upper.len() == 4
                && matches!(upper.as_bytes()[3], b'1'..=b'9'));
        if is_reserved {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "reserved device name in cache key",
            ));
        }
        Ok(clean)
    }

    fn safe_path(&self, raw_key: &str) -> io::Result<(String, PathBuf)> {
        let clean = Self::sanitize_key(raw_key)?;
        let path = self.root.join(&clean);
        Ok((clean, path))
    }

    pub fn put(&self, key: &str, data: &[u8]) -> io::Result<usize> {
        let (clean_key, dst) = self.safe_path(key)?;
        // Drop cached read handle (keyed by sanitized filename) before replacing on Windows
        {
            let mut hm = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            hm.remove(&clean_key);
        }
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp = dst.with_extension(format!("tmp.{}.{}", std::process::id(), seq));
        let write_res = (|| -> io::Result<()> {
            let mut f = File::create(&tmp)?;
            f.write_all(data)?;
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
        Ok(data.len())
    }

    pub fn get(&self, key: &str) -> io::Result<Vec<u8>> {
        let (_, p) = self.safe_path(key)?;
        fs::read(p)
    }

    pub fn stat_len(&self, key: &str) -> Option<u64> {
        let (_, p) = self.safe_path(key).ok()?;
        fs::metadata(p).ok().map(|m| m.len())
    }

    pub fn delete(&self, key: &str) -> io::Result<bool> {
        let (clean_key, p) = self.safe_path(key)?;
        {
            let mut hm = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            hm.remove(&clean_key);
        }
        match fs::remove_file(&p) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    pub fn list_keys(&self, prefix: &str) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.root) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().to_string();
                if name.contains(".tmp.") {
                    continue;
                }
                if !prefix.is_empty() && !name.starts_with(prefix) {
                    continue;
                }
                if let Ok(m) = ent.metadata() {
                    if m.is_file() {
                        out.push((name, m.len()));
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    /// Remove crash-orphan `.tmp.*` files left in the cache directory.
    pub fn cleanup_stale_tmps(&self) {
        if let Ok(rd) = fs::read_dir(&self.root) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().to_string();
                if name.contains(".tmp.") {
                    let _ = fs::remove_file(ent.path());
                }
            }
        }
    }

    /// Read up to `max_len` bytes from the start of `key` without populating the open-handle cache.
    pub fn read_prefix_uncached(&self, key: &str, max_len: usize) -> io::Result<Vec<u8>> {
        if max_len == 0 {
            return Ok(Vec::new());
        }
        let (_, p) = self.safe_path(key)?;
        let mut f = File::open(&p)?;
        let fl = f.metadata()?.len() as usize;
        let want = fl.min(max_len);
        let mut buf = vec![0u8; want];
        let mut got = 0usize;
        while got < want {
            let n = io::Read::read(&mut f, &mut buf[got..])?;
            if n == 0 {
                buf.truncate(got);
                break;
            }
            got += n;
        }
        Ok(buf)
    }

    pub fn read_range(&self, key: &str, off: u64, len: usize) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let (clean_key, p) = self.safe_path(key)?;
        let (f, file_len) = {
            let mut hm = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((fh, fl)) = hm.get(&clean_key) {
                (Arc::clone(fh), *fl)
            } else {
                let raw_fh = File::open(&p)?;
                let fl = raw_fh.metadata()?.len();
                let fh = Arc::new(raw_fh);
                if hm.len() >= 64 {
                    hm.clear();
                }
                hm.insert(clean_key, (Arc::clone(&fh), fl));
                (fh, fl)
            }
        };
        if off >= file_len {
            return Ok(Vec::new());
        }
        let avail = (file_len - off).min(len as u64) as usize;
        let mut buf = vec![0u8; avail];
        let mut got = 0usize;
        while got < avail {
            #[cfg(windows)]
            let n = f.seek_read(&mut buf[got..], off + got as u64)?;
            #[cfg(unix)]
            let n = f.read_at(&mut buf[got..], off + got as u64)?;
            if n == 0 {
                buf.truncate(got);
                break;
            }
            got += n;
        }
        Ok(buf)
    }

    pub fn stats(&self) -> (usize, u64) {
        let mut count = 0usize;
        let mut total = 0u64;
        if let Ok(rd) = fs::read_dir(&self.root) {
            for ent in rd.flatten() {
                if let Ok(m) = ent.metadata() {
                    if m.is_file() {
                        count += 1;
                        total += m.len();
                    }
                }
            }
        }
        (count, total)
    }

    pub fn clear(&self) -> io::Result<usize> {
        {
            let mut hm = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            hm.clear();
        }
        let mut removed = 0usize;
        if let Ok(rd) = fs::read_dir(&self.root) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() && fs::remove_file(&p).is_ok() {
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssd_cache_put_range_and_clear() {
        let dir = std::env::temp_dir().join("nano_shell_ssd_test");
        let _ = fs::remove_dir_all(&dir);
        let st = SsdCacheStore::new(dir.clone()).unwrap();
        let payload: Vec<u8> = (0..8192).map(|i| (i % 199) as u8).collect();
        st.put("hotpack-demo.njhot", &payload).unwrap();
        assert_eq!(st.stat_len("hotpack-demo.njhot"), Some(8192));
        let rng = st.read_range("hotpack-demo.njhot", 4096, 256).unwrap();
        assert_eq!(rng.len(), 256);
        assert_eq!(rng[0], (4096 % 199) as u8);
        let (cnt, tot) = st.stats();
        assert_eq!(cnt, 1);
        assert_eq!(tot, 8192);
        assert_eq!(st.clear().unwrap(), 1);
        // Reject Windows reserved device names & trailing dot
        assert!(st.put("CON", b"x").is_err());
        assert!(st.put("nul.njhot", b"x").is_err());
        assert!(st.put("COM1.bin", b"x").is_err());
        assert!(st.put("LPT9", b"x").is_err());
        assert!(st.put("trailing.", b"x").is_err());
        // Sanitized handle key invalidation on colliding raw keys (a/b vs a_b)
        st.put("a_b", b"1111").unwrap();
        assert_eq!(st.read_range("a_b", 0, 4).unwrap(), b"1111");
        st.put("a/b", b"222222").unwrap();
        assert_eq!(st.read_range("a_b", 0, 6).unwrap(), b"222222");
        st.put("team.run1.meta.json", b"{\"ok\":true}").unwrap();
        st.put("team.run1.agent.lead.json", b"{}").unwrap();
        let listed = st.list_keys("team.run1.");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].0, "team.run1.agent.lead.json");
        assert!(st.delete("team.run1.meta.json").unwrap());
        assert!(!st.delete("team.run1.meta.json").unwrap());
        assert_eq!(st.list_keys("team.run1.").len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
