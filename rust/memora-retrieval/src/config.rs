//! Configuration access for MEMORA Retrieval (placeholder for memora-config integration)

use crate::error::Result;
use std::path::PathBuf;

/// Configuration for retrieval components
#[derive(Debug, Clone)]
pub struct Config {
    pub sqlite_path: PathBuf,
    pub chroma_path: PathBuf,
    pub embedding_provider: String,
    pub embedding_model: String,
    pub embedding_dimensions: usize,
    pub ollama_host: String,
    pub embedding_api_key: Option<String>,
    pub embedding_api_base: Option<String>,
    pub hybrid_rrf_k: Option<i64>,
    pub default_search_k: Option<i64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            sqlite_path: PathBuf::from("./data/memora.db"),
            chroma_path: PathBuf::from("./data/chromadb"),
            embedding_provider: "ollama".to_string(),
            embedding_model: "nomic-embed-text".to_string(),
            embedding_dimensions: 768,
            ollama_host: "http://localhost:11434".to_string(),
            embedding_api_key: None,
            embedding_api_base: None,
            hybrid_rrf_k: Some(60),
            default_search_k: Some(10),
        }
    }
}

/// Get configuration (placeholder - would integrate with memora-config crate)
pub fn get_config() -> Result<Config> {
    // In real implementation, this would use the memora-config crate
    // For now, return defaults
    Ok(Config::default())
}