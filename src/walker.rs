use std::path::{Path, PathBuf};

use ignore::WalkBuilder;

use crate::error::AppError;

/// Returns (file_path, content, modified_secs) for each .md file in the vault.
pub fn walk_vault(path: &Path) -> Result<Vec<(PathBuf, String, u64)>, AppError> {
    let path = path.canonicalize().map_err(|_| {
        AppError::InvalidPath(format!("Cannot resolve path: {}", path.display()))
    })?;

    if !path.is_dir() {
        return Err(AppError::InvalidPath(format!(
            "Not a directory: {}",
            path.display()
        )));
    }

    let mut files = Vec::new();

    let walker = WalkBuilder::new(&path)
        .hidden(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            !matches!(name.as_ref(), ".obsidian" | ".git" | ".trash")
        })
        .build();

    for entry in walker {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("Walk error: {}", e);
                continue;
            }
        };

        let file_path = entry.path();

        if !file_path.is_file() {
            continue;
        }

        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        if ext != "md" {
            continue;
        }

        let modified_secs = std::fs::metadata(file_path)
            .and_then(|m| m.modified())
            .map(|t| {
                t.duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
            })
            .unwrap_or(0);

        match std::fs::read_to_string(file_path) {
            Ok(content) => {
                files.push((file_path.to_path_buf(), content, modified_secs));
            }
            Err(e) => {
                tracing::warn!("Skipping {} ({})", file_path.display(), e);
            }
        }
    }

    Ok(files)
}
