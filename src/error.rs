use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error("Session not found: {0}")]
    SessionNotFound(String),

    #[error("Invalid vault path: {0}")]
    InvalidPath(String),

    #[error("Embedding model error: {0}")]
    ModelError(#[from] candle_core::Error),

    #[error("Tokenizer error: {0}")]
    TokenizerError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}
