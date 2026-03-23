use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use dashmap::DashMap;
use uuid::Uuid;

use crate::cache::{self, CacheEntry, CacheFile, CachedChunk};
use crate::embeddings::EmbeddingModel;
use crate::error::AppError;
use crate::parser::{self, RawChunk};
use crate::walker;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Chunk {
    pub file_path: PathBuf,
    pub heading: String,
    pub content: String,
    pub embedding: Vec<f32>,
    pub heading_level: Option<u8>,
}

#[allow(dead_code)]
pub struct Session {
    pub vault_path: PathBuf,
    pub chunks: Vec<Chunk>,
    pub file_count: usize,
    pub created_at: Instant,
}

pub struct SessionManager {
    sessions: DashMap<String, Session>,
}

impl SessionManager {
    pub fn new() -> Self {
        Self {
            sessions: DashMap::new(),
        }
    }

    pub async fn create_session(
        &self,
        path: &str,
        model: &Arc<EmbeddingModel>,
    ) -> Result<(String, String), AppError> {
        let vault_path = Path::new(path).to_path_buf();

        // Walk vault (blocking IO)
        let vault_path_clone = vault_path.clone();
        let files = tokio::task::spawn_blocking(move || walker::walk_vault(&vault_path_clone))
            .await
            .map_err(|e| AppError::TokenizerError(e.to_string()))??;
        let file_count = files.len();

        // Load existing cache
        let existing_cache = cache::load_cache(&vault_path);
        let cached_entries: HashMap<String, CacheEntry> = existing_cache
            .map(|c| c.entries)
            .unwrap_or_default();

        let mut all_chunks: Vec<Chunk> = Vec::new();
        let mut needs_embedding: Vec<(usize, RawChunk)> = Vec::new(); // (insert_index, raw_chunk)
        let mut new_cache_entries: HashMap<String, CacheEntry> = HashMap::new();
        let mut cache_hits = 0usize;

        for (file_path, content, modified_secs) in &files {
            let key = file_path.to_string_lossy().to_string();
            let raw_chunks = parser::chunk_markdown(file_path, content);

            // Check cache: same file path + same modification time
            if let Some(cached) = cached_entries.get(&key) {
                if cached.modified_secs == *modified_secs && cached.chunks.len() == raw_chunks.len()
                {
                    // Use cached embeddings
                    for cc in &cached.chunks {
                        all_chunks.push(Chunk {
                            file_path: file_path.clone(),
                            heading: cc.heading.clone(),
                            content: cc.content.clone(),
                            embedding: cc.embedding.clone(),
                            heading_level: cc.heading_level,
                        });
                    }
                    new_cache_entries.insert(key, cached.clone());
                    cache_hits += 1;
                    continue;
                }
            }

            // Need to embed these chunks
            for raw in raw_chunks {
                let insert_idx = all_chunks.len();
                all_chunks.push(Chunk {
                    file_path: raw.file_path.clone(),
                    heading: raw.heading.clone(),
                    content: raw.content.clone(),
                    embedding: Vec::new(), // placeholder
                    heading_level: raw.heading_level,
                });
                needs_embedding.push((insert_idx, raw));
            }
        }

        let chunk_count = all_chunks.len();
        tracing::info!(
            "Parsed {} files into {} chunks ({} cached, {} to embed)",
            file_count,
            chunk_count,
            cache_hits,
            needs_embedding.len()
        );

        // Embed only the new/changed chunks
        if !needs_embedding.is_empty() {
            let texts: Vec<String> = needs_embedding
                .iter()
                .map(|(_, c)| {
                    let file_name = c
                        .file_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    if file_name == c.heading || file_name.is_empty() {
                        format!("{}: {}", c.heading, c.content)
                    } else {
                        format!("[{}] {}: {}", file_name, c.heading, c.content)
                    }
                })
                .collect();

            let model_clone = Arc::clone(model);
            let embeddings =
                tokio::task::spawn_blocking(move || model_clone.embed_batch(&texts))
                    .await
                    .map_err(|e| AppError::TokenizerError(e.to_string()))??;

            // Fill in the placeholder embeddings
            for ((insert_idx, _), emb) in needs_embedding.iter().zip(embeddings) {
                all_chunks[*insert_idx].embedding = emb;
            }
        }

        // Build cache entries for newly embedded files
        let mut file_chunks_map: HashMap<String, Vec<&Chunk>> = HashMap::new();
        let file_mod_times: HashMap<String, u64> = files
            .iter()
            .map(|(p, _, m)| (p.to_string_lossy().to_string(), *m))
            .collect();

        for chunk in &all_chunks {
            let key = chunk.file_path.to_string_lossy().to_string();
            if !new_cache_entries.contains_key(&key) {
                file_chunks_map.entry(key).or_default().push(chunk);
            }
        }

        for (key, chunks) in file_chunks_map {
            let modified_secs = file_mod_times.get(&key).copied().unwrap_or(0);
            new_cache_entries.insert(
                key,
                CacheEntry {
                    modified_secs,
                    chunks: chunks
                        .iter()
                        .map(|c| CachedChunk {
                            heading: c.heading.clone(),
                            content: c.content.clone(),
                            heading_level: c.heading_level,
                            embedding: c.embedding.clone(),
                        })
                        .collect(),
                },
            );
        }

        // Save cache to disk
        let cache_file = CacheFile {
            version: 2,
            entries: new_cache_entries,
        };
        let vault_path_for_cache = vault_path.clone();
        tokio::task::spawn_blocking(move || cache::save_cache(&vault_path_for_cache, &cache_file));

        let token = Uuid::new_v4().to_string();
        let summary = format!(
            "{} files indexed, {} chunks embedded ({} cached)",
            file_count, chunk_count, cache_hits
        );

        self.sessions.insert(
            token.clone(),
            Session {
                vault_path,
                chunks: all_chunks,
                file_count,
                created_at: Instant::now(),
            },
        );

        Ok((token, summary))
    }

    pub fn get_session(
        &self,
        token: &str,
    ) -> Result<dashmap::mapref::one::Ref<'_, String, Session>, AppError> {
        self.sessions
            .get(token)
            .ok_or_else(|| AppError::SessionNotFound(token.to_string()))
    }
}
