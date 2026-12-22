//! SSD cold tier for evicted prefix-cache snapshots (`DiskTierStore`).
//!
//! Camada: runtime interno do crate `server` (abaixo de `prefix_cache`).
//! Dependências permitidas: apenas `std` (zero GPU, zero crates novos).
//! Testes: `cargo test --release -p server --lib prefix_disk_tier`.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::time::SystemTime;

/// On-disk snapshot filename, hex-encoded so keys sort naturally and parse back
/// without ambiguity.
fn file_name(key: u64) -> String {
    format!("{key:016x}")
}

/// Configuration for the SSD cold tier, sourced from `LLMH_PREFIX_DISK_*`.
#[derive(Clone, Debug)]
pub struct DiskTierConfig {
    pub dir: PathBuf,
    pub max_bytes: u64,
}

impl DiskTierConfig {
    /// Reads `LLMH_PREFIX_DISK_DIR` and `LLMH_PREFIX_DISK_MAX_MB` (MiB).
    /// Returns `None` when either variable is unset or the byte budget fails
    /// to parse, leaving the cold tier disabled.
    pub fn from_env() -> Option<Self> {
        let dir = std::env::var("LLMH_PREFIX_DISK_DIR").ok()?;
        let max_mb: u64 = std::env::var("LLMH_PREFIX_DISK_MAX_MB")
            .ok()?
            .parse()
            .ok()?;
        Some(Self {
            dir: PathBuf::from(dir),
            max_bytes: max_mb.saturating_mul(1024 * 1024),
        })
    }
}

/// LRU disk store mapping numeric cache keys to snapshot byte blobs.
///
/// Writes are atomic (`.tmp` + rename) and evictions keep `used_bytes` within
/// `max_bytes`, dropping least-recently-used entries first.
pub struct DiskTierStore {
    dir: PathBuf,
    max_bytes: u64,
    used_bytes: u64,
    /// `key -> on-disk byte length` for every tracked entry.
    bytes: HashMap<u64, u64>,
    /// Keys in LRU order: front is least-recently-used.
    lru: VecDeque<u64>,
}

impl DiskTierStore {
    /// Creates the directory if needed and reconstructs the in-memory index
    /// from any snapshots already on disk. Stale `.tmp` files are removed and
    /// the initial LRU order follows each file's modification time.
    pub fn open(cfg: DiskTierConfig) -> io::Result<Self> {
        fs::create_dir_all(&cfg.dir)?;
        let mut bytes = HashMap::new();
        let mut lru = VecDeque::new();
        let mut used_bytes = 0u64;
        // (modified, key, size): sorted later for a stable initial LRU order.
        let mut entries: Vec<(SystemTime, u64, u64)> = Vec::new();

        for entry in fs::read_dir(&cfg.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(entry.path());
                continue;
            }
            if !entry.file_type()?.is_file() {
                continue;
            }
            let Some(key) = u64::from_str_radix(&name, 16).ok() else {
                continue;
            };
            let meta = entry.metadata()?;
            let size = meta.len();
            let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            entries.push((modified, key, size));
        }

        entries.sort_by_key(|(modified, _, _)| *modified);
        for (_, key, size) in entries {
            bytes.insert(key, size);
            lru.push_back(key);
            used_bytes = used_bytes.saturating_add(size);
        }

        Ok(Self {
            dir: cfg.dir,
            max_bytes: cfg.max_bytes,
            used_bytes,
            bytes,
            lru,
        })
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn path_for(&self, key: u64) -> PathBuf {
        self.dir.join(file_name(key))
    }

    fn tmp_path_for(&self, key: u64) -> PathBuf {
        self.dir.join(format!("{}.tmp", file_name(key)))
    }

    /// Atomically writes `bytes` under `key`, evicting LRU entries as needed to
    /// stay within `max_bytes`. Returns `Ok(false)` when a single entry is
    /// larger than the budget (nothing is written).
    pub fn put(&mut self, key: u64, value: &[u8]) -> io::Result<bool> {
        let new_bytes = value.len() as u64;
        if new_bytes > self.max_bytes {
            return Ok(false);
        }

        let final_path = self.path_for(key);
        let tmp_path = self.tmp_path_for(key);
        fs::write(&tmp_path, value)?;
        fs::rename(&tmp_path, &final_path)?;

        if let Some(old_bytes) = self.bytes.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            self.lru.retain(|&k| k != key);
        }
        self.bytes.insert(key, new_bytes);
        self.lru.push_back(key);
        self.used_bytes = self.used_bytes.saturating_add(new_bytes);

        while self.used_bytes > self.max_bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            let Some(oldest_bytes) = self.bytes.remove(&oldest) else {
                break;
            };
            self.used_bytes = self.used_bytes.saturating_sub(oldest_bytes);
            let path = self.path_for(oldest);
            match fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }

    /// Reads the snapshot for `key` (if present) and touches its LRU recency.
    pub fn get(&mut self, key: u64) -> io::Result<Option<Vec<u8>>> {
        if !self.bytes.contains_key(&key) {
            return Ok(None);
        }
        let value = fs::read(self.path_for(key))?;
        self.touch(key);
        Ok(Some(value))
    }

    pub fn remove(&mut self, key: u64) -> io::Result<bool> {
        let Some(removed_bytes) = self.bytes.remove(&key) else {
            return Ok(false);
        };
        self.lru.retain(|&k| k != key);
        self.used_bytes = self.used_bytes.saturating_sub(removed_bytes);
        let path = self.path_for(key);
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(true)
    }

    pub fn clear(&mut self) -> io::Result<()> {
        self.bytes.clear();
        self.lru.clear();
        self.used_bytes = 0;
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_file() {
                match fs::remove_file(&path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// Moves `key` to the back of the LRU queue (most-recently-used).
    fn touch(&mut self, key: u64) {
        if let Some(pos) = self.lru.iter().position(|&k| k == key) {
            self.lru.remove(pos);
            self.lru.push_back(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::UNIX_EPOCH;

    fn temp_dir(name: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("llmh-prefix-disk-{name}-{nanos}-{count}"))
    }

    fn open(dir: PathBuf, max_bytes: u64) -> DiskTierStore {
        DiskTierStore::open(DiskTierConfig { dir, max_bytes }).unwrap()
    }

    #[test]
    fn put_get_remove_roundtrip() {
        let dir = temp_dir("roundtrip");
        let mut store = open(dir.clone(), 1024 * 1024);
        assert!(store.is_empty());
        assert_eq!(store.used_bytes(), 0);

        let data = b"snapshot-bytes-12345";
        assert!(store.put(42, data).unwrap());
        assert_eq!(store.len(), 1);
        assert_eq!(store.used_bytes(), data.len() as u64);
        assert_eq!(store.get(42).unwrap().as_deref(), Some(&data[..]));
        assert!(store.get(7).unwrap().is_none());

        assert!(store.remove(42).unwrap());
        assert!(!store.remove(42).unwrap());
        assert!(store.is_empty());
        assert_eq!(store.used_bytes(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn evicts_lru_when_over_max_bytes() {
        let dir = temp_dir("evict");
        // Budget fits two 100-byte entries.
        let mut store = open(dir.clone(), 250);
        assert!(store.put(1, &[b'a'; 100]).unwrap());
        assert!(store.put(2, &[b'b'; 100]).unwrap());
        assert!(store.put(3, &[b'c'; 100]).unwrap());
        assert_eq!(store.len(), 2);
        assert_eq!(store.used_bytes(), 200);
        assert!(store.get(1).unwrap().is_none());
        assert!(store.get(2).unwrap().is_some());
        assert!(store.get(3).unwrap().is_some());

        // Touch key 2 so key 3 becomes least-recently-used.
        assert!(store.get(2).unwrap().is_some());
        assert!(store.put(4, &[b'd'; 100]).unwrap());
        assert!(store.get(3).unwrap().is_none());
        assert!(store.get(2).unwrap().is_some());
        assert!(store.get(4).unwrap().is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_entry_larger_than_budget() {
        let dir = temp_dir("skip");
        let mut store = open(dir.clone(), 16);
        assert!(!store.put(1, &[0u8; 17]).unwrap());
        assert!(store.is_empty());
        assert_eq!(store.used_bytes(), 0);
        assert!(!store.path_for(1).exists());

        // A value that fits exactly is accepted.
        assert!(store.put(2, &[0u8; 16]).unwrap());
        assert_eq!(store.len(), 1);
        assert_eq!(store.used_bytes(), 16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_removes_files_and_resets_bytes() {
        let dir = temp_dir("clear");
        let mut store = open(dir.clone(), 1024);
        store.put(10, &[1u8; 8]).unwrap();
        store.put(20, &[2u8; 16]).unwrap();
        assert!(store.path_for(10).exists());
        assert!(store.path_for(20).exists());
        assert_eq!(store.used_bytes(), 24);

        store.clear().unwrap();
        assert!(store.is_empty());
        assert_eq!(store.used_bytes(), 0);
        assert!(!store.path_for(10).exists());
        assert!(!store.path_for(20).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_reconstructs_existing_files() {
        let dir = temp_dir("reconstruct");
        {
            let mut store = open(dir.clone(), 1024);
            store.put(1, &[9u8; 8]).unwrap();
            store.put(2, &[8u8; 16]).unwrap();
            assert_eq!(store.len(), 2);
        }
        let mut store = open(dir.clone(), 1024);
        assert_eq!(store.len(), 2);
        assert_eq!(store.used_bytes(), 24);
        assert_eq!(store.get(1).unwrap().as_deref(), Some(&[9u8; 8][..]));
        assert_eq!(store.get(2).unwrap().as_deref(), Some(&[8u8; 16][..]));

        let _ = fs::remove_dir_all(&dir);
    }
}
