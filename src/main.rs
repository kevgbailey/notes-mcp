mod cache;
mod embeddings;
mod error;
mod parser;
mod search;
mod server;
mod session;
mod walker;

use std::sync::Arc;

use rmcp::ServiceExt;
use tracing_subscriber::EnvFilter;

use crate::embeddings::EmbeddingModel;
use crate::server::ObsidianMcpServer;
use crate::session::SessionManager;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Log to stderr since stdout is the MCP transport
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    tracing::info!("Loading embedding model...");
    let model = tokio::task::spawn_blocking(|| EmbeddingModel::load()).await??;
    tracing::info!("Embedding model loaded successfully");

    let model = Arc::new(model);
    let session_manager = Arc::new(SessionManager::new());
    let server = ObsidianMcpServer::new(session_manager, model);

    let transport = rmcp::transport::io::stdio();
    let server_handle = server.serve(transport).await?;
    server_handle.waiting().await?;

    Ok(())
}
