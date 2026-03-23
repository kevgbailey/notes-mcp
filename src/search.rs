use std::collections::HashSet;
use std::path::PathBuf;

use rayon::prelude::*;

use crate::embeddings::EmbeddingModel;
use crate::error::AppError;
use crate::session::SessionManager;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub file_path: PathBuf,
    pub heading: String,
    pub content: String,
    pub similarity: f32,
}

#[derive(Debug, Clone)]
pub struct Connection {
    pub chunks: Vec<ChunkRef>,
    pub avg_similarity: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ChunkRef {
    pub file_path: PathBuf,
    pub heading: String,
    pub snippet: String,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    // Vectors are L2-normalized, so dot product = cosine similarity
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn semantic_search(
    session_manager: &SessionManager,
    session_token: &str,
    query: &str,
    top_k: usize,
    model: &EmbeddingModel,
) -> Result<Vec<SearchResult>, AppError> {
    let query_embedding = model.embed_single(query)?;

    let session = session_manager.get_session(session_token)?;
    let chunks = &session.chunks;

    let mut scored: Vec<(usize, f32)> = chunks
        .iter()
        .enumerate()
        .map(|(i, chunk)| (i, cosine_similarity(&query_embedding, &chunk.embedding)))
        .collect();

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(top_k);

    let results = scored
        .iter()
        .map(|(i, sim)| {
            let chunk = &chunks[*i];
            SearchResult {
                file_path: chunk.file_path.clone(),
                heading: chunk.heading.clone(),
                content: chunk.content.clone(),
                similarity: *sim,
            }
        })
        .collect();

    Ok(results)
}

pub fn find_hidden_connections(
    session_manager: &SessionManager,
    session_token: &str,
    threshold: f64,
) -> Result<Vec<Connection>, AppError> {
    let session = session_manager.get_session(session_token)?;
    let chunks = &session.chunks;
    let n = chunks.len();

    if n < 2 {
        return Ok(Vec::new());
    }

    // All-pairs similarity (upper triangle), parallelized with rayon
    let pairs: Vec<(usize, usize, f32)> = (0..n)
        .into_par_iter()
        .flat_map(|i| {
            let chunks = &chunks;
            ((i + 1)..n)
                .filter_map(move |j| {
                    let sim = cosine_similarity(&chunks[i].embedding, &chunks[j].embedding);
                    if (sim as f64) >= threshold {
                        // Check keyword dissimilarity
                        let words_i = extract_words(&chunks[i].content);
                        let words_j = extract_words(&chunks[j].content);
                        let jaccard = jaccard_similarity(&words_i, &words_j);

                        // Only keep pairs with low keyword overlap
                        if jaccard < 0.5 {
                            Some((i, j, sim))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();

    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    // Union-find to cluster connected pairs
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut Vec<usize>, x: usize) -> usize {
        if parent[x] != x {
            parent[x] = find(parent, parent[x]);
        }
        parent[x]
    }

    fn union(parent: &mut Vec<usize>, x: usize, y: usize) {
        let px = find(parent, x);
        let py = find(parent, y);
        if px != py {
            parent[px] = py;
        }
    }

    for &(i, j, _) in &pairs {
        union(&mut parent, i, j);
    }

    // Group by cluster
    let mut cluster_map: std::collections::HashMap<usize, Vec<(usize, usize, f32)>> =
        std::collections::HashMap::new();
    for &(i, j, sim) in &pairs {
        let root = find(&mut parent, i);
        cluster_map.entry(root).or_default().push((i, j, sim));
    }

    let mut connections: Vec<Connection> = Vec::new();

    for (_root, cluster_pairs) in &cluster_map {
        let mut member_indices: HashSet<usize> = HashSet::new();
        let mut total_sim = 0.0f64;

        for &(i, j, sim) in cluster_pairs {
            member_indices.insert(i);
            member_indices.insert(j);
            total_sim += sim as f64;
        }

        let avg_similarity = total_sim / cluster_pairs.len() as f64;

        let chunk_refs: Vec<ChunkRef> = member_indices
            .iter()
            .map(|&i| {
                let chunk = &chunks[i];
                ChunkRef {
                    file_path: chunk.file_path.clone(),
                    heading: chunk.heading.clone(),
                    snippet: chunk.content.chars().take(200).collect(),
                }
            })
            .collect();

        if chunk_refs.len() >= 2 {
            connections.push(Connection {
                chunks: chunk_refs,
                avg_similarity,
            });
        }
    }

    // Sort by avg similarity descending
    connections.sort_by(|a, b| {
        b.avg_similarity
            .partial_cmp(&a.avg_similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(connections)
}

fn extract_words(text: &str) -> HashSet<String> {
    text.split_whitespace()
        .map(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| w.len() > 2)
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let intersection = a.intersection(b).count();
    let union = a.union(b).count();
    intersection as f64 / union as f64
}
