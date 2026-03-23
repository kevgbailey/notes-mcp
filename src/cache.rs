use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct CacheFile {
    pub version: u32,
    pub entries: HashMap<String, CacheEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub modified_secs: u64,
    pub chunks: Vec<CachedChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedChunk {
    pub heading: String,
    pub content: String,
    pub heading_level: Option<u8>,
    pub embedding: Vec<f32>,
}

const CACHE_VERSION: u32 = 2;

/// Compute the cache file path for a given vault.
pub fn cache_path(vault_path: &Path) -> PathBuf {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    vault_path.to_string_lossy().hash(&mut hasher);
    let hash = hasher.finish();

    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let cache_dir = PathBuf::from(home).join(".cache").join("obsidian-mcp");

    cache_dir.join(format!("{:x}.json", hash))
}

/// Load cached embeddings from disk. Returns None if cache doesn't exist or is invalid.
pub fn load_cache(vault_path: &Path) -> Option<CacheFile> {
    let path = cache_path(vault_path);
    let data = std::fs::read_to_string(&path).ok()?;
    let cache: CacheFile = serde_json::from_str(&data).ok()?;
    if cache.version != CACHE_VERSION {
        tracing::info!("Cache version mismatch, re-indexing");
        return None;
    }
    Some(cache)
}

/// Save cache to disk.
pub fn save_cache(vault_path: &Path, cache: &CacheFile) {
    let path = cache_path(vault_path);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match serde_json::to_string(cache) {
        Ok(data) => {
            if let Err(e) = std::fs::write(&path, data) {
                tracing::warn!("Failed to write cache: {}", e);
            } else {
                tracing::info!("Cache saved to {}", path.display());
            }
        }
        Err(e) => {
            tracing::warn!("Failed to serialize cache: {}", e);
        }
    }
}
