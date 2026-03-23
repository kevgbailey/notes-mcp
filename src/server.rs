use std::sync::Arc;

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::ServerCapabilities;
use rmcp::{ServerHandler, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer};

use crate::embeddings::EmbeddingModel;
use crate::session::SessionManager;

fn deserialize_option_number<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: std::str::FromStr + Deserialize<'de>,
    T::Err: std::fmt::Display,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrNum<T> {
        Str(String),
        Num(T),
    }

    match Option::<StringOrNum<T>>::deserialize(deserializer)? {
        None => Ok(None),
        Some(StringOrNum::Num(n)) => Ok(Some(n)),
        Some(StringOrNum::Str(s)) => s
            .parse::<T>()
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

#[derive(Clone)]
pub struct ObsidianMcpServer {
    pub session_manager: Arc<SessionManager>,
    pub model: Arc<EmbeddingModel>,
    tool_router: ToolRouter<Self>,
}

impl ObsidianMcpServer {
    pub fn new(session_manager: Arc<SessionManager>, model: Arc<EmbeddingModel>) -> Self {
        Self {
            session_manager,
            model,
            tool_router: Self::tool_router(),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct InitializeSessionArgs {
    /// Absolute path to the Obsidian vault directory
    pub path: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct SemanticSearchArgs {
    /// Session token returned by initialize_session
    pub session_token: String,
    /// Natural language search query
    pub query: String,
    /// Number of results to return (default: 5)
    #[serde(default, deserialize_with = "deserialize_option_number")]
    pub top_k: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FindConnectionsArgs {
    /// Session token returned by initialize_session
    pub session_token: String,
    /// Minimum similarity threshold 0.0-1.0 (default: 0.7)
    #[serde(default, deserialize_with = "deserialize_option_number")]
    pub threshold: Option<f64>,
}

#[tool_router]
impl ObsidianMcpServer {
    #[tool(description = "Initialize a session by indexing a Markdown vault. Recursively walks the directory, chunks files by H2/H3 headers, and generates embeddings. Returns a session_token and summary.")]
    async fn initialize_session(
        &self,
        params: Parameters<InitializeSessionArgs>,
    ) -> String {
        let args = params.0;
        match self.do_initialize_session(args).await {
            Ok(result) => result,
            Err(e) => format!("Error: {}", e),
        }
    }

    #[tool(description = "Perform semantic search across the indexed vault using cosine similarity. Returns the top-K most relevant Markdown snippets with file paths.")]
    async fn semantic_search_live(
        &self,
        params: Parameters<SemanticSearchArgs>,
    ) -> String {
        let args = params.0;
        match self.do_semantic_search(args).await {
            Ok(result) => result,
            Err(e) => format!("Error: {}", e),
        }
    }

    #[tool(description = "Find hidden connections between notes by clustering chunks with high semantic similarity but low keyword overlap. Returns clusters of related notes.")]
    async fn find_hidden_connections(
        &self,
        params: Parameters<FindConnectionsArgs>,
    ) -> String {
        let args = params.0;
        match self.do_find_connections(args).await {
            Ok(result) => result,
            Err(e) => format!("Error: {}", e),
        }
    }
}

impl ObsidianMcpServer {
    async fn do_initialize_session(
        &self,
        args: InitializeSessionArgs,
    ) -> Result<String, crate::error::AppError> {
        let (token, summary) = self
            .session_manager
            .create_session(&args.path, &self.model)
            .await?;
        Ok(format!(
            "Session initialized.\nToken: {}\n{}",
            token, summary
        ))
    }

    async fn do_semantic_search(
        &self,
        args: SemanticSearchArgs,
    ) -> Result<String, crate::error::AppError> {
        let top_k = args.top_k.unwrap_or(5);
        let results = crate::search::semantic_search(
            &self.session_manager,
            &args.session_token,
            &args.query,
            top_k,
            &self.model,
        )?;

        let output = results
            .iter()
            .enumerate()
            .map(|(i, r)| {
                format!(
                    "--- Result {} (similarity: {:.4}) ---\nFile: {}\nSection: {}\n\n{}",
                    i + 1,
                    r.similarity,
                    r.file_path.display(),
                    r.heading,
                    r.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");

        if output.is_empty() {
            Ok("No results found.".to_string())
        } else {
            Ok(output)
        }
    }

    async fn do_find_connections(
        &self,
        args: FindConnectionsArgs,
    ) -> Result<String, crate::error::AppError> {
        let threshold = args.threshold.unwrap_or(0.7);
        let clusters = crate::search::find_hidden_connections(
            &self.session_manager,
            &args.session_token,
            threshold,
        )?;

        if clusters.is_empty() {
            return Ok("No hidden connections found at this threshold.".to_string());
        }

        let output = clusters
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let members = c
                    .chunks
                    .iter()
                    .map(|cr| format!("  - {} > {}", cr.file_path.display(), cr.heading))
                    .collect::<Vec<_>>()
                    .join("\n");
                format!(
                    "Cluster {} (avg similarity: {:.4}):\n{}",
                    i + 1,
                    c.avg_similarity,
                    members
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");

        Ok(output)
    }
}

#[tool_handler]
impl ServerHandler for ObsidianMcpServer {
    fn get_info(&self) -> rmcp::model::ServerInfo {
        rmcp::model::ServerInfo {
            instructions: Some(
                "Obsidian Journal Brain - semantic search and connection discovery for Markdown vaults"
                    .into(),
            ),
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            ..Default::default()
        }
    }
}
