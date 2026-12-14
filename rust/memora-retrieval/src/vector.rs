//! Vector Search (Semantic) implementation

use crate::error::{MemoraError, Result};
use crate::types::VectorResult;

/// Vector search using ChromaDB embeddings
pub struct VectorSearch {
    /// ChromaDB persist path
    persist_path: std::path::PathBuf,
    /// Collection name
    collection_name: String,
    /// Embedding provider (optional - for testing)
    embedding_provider: Option<Box<dyn EmbeddingProvider>>,
}

/// Trait for embedding providers
pub trait EmbeddingProvider: Send + Sync {
    /// Generate embeddings for texts
    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResult>;

    /// Check if provider is healthy
    fn health_check(&self) -> bool;

    /// Get embedding dimension
    fn dimension(&self) -> usize;
}

/// Result from embedding generation
#[derive(Debug, Clone)]
pub struct EmbeddingResult {
    pub embeddings: Vec<Vec<f32>>,
}

/// ChromaDB query result (simplified)
#[derive(Debug, Clone)]
struct ChromaQueryResult {
    ids: Vec<Vec<String>>,
    documents: Vec<Vec<String>>,
    metadatas: Vec<Vec<serde_json::Value>>,
    distances: Vec<Vec<f32>>,
    embeddings: Option<Vec<Vec<Vec<f32>>>>,
}

impl VectorSearch {
    /// Create a new VectorSearch with default configuration
    pub fn new() -> Result<Self> {
        let config = crate::config::get_config()?;
        let persist_path = config.chroma_path.clone();
        let collection_name = "memora_chunks".to_string();

        // Try to create embedding provider
        let embedding_provider = Self::create_embedding_provider(&config)?;

        Ok(Self {
            persist_path,
            collection_name,
            embedding_provider,
        })
    }

    /// Create a new VectorSearch with custom configuration
    pub fn with_config(
        persist_path: impl Into<std::path::PathBuf>,
        collection_name: String,
        embedding_provider: Option<Box<dyn EmbeddingProvider>>,
    ) -> Self {
        Self {
            persist_path: persist_path.into(),
            collection_name,
            embedding_provider,
        }
    }

    /// Create embedding provider from config
    fn create_embedding_provider(config: &crate::config::Config) -> Result<Option<Box<dyn EmbeddingProvider>>> {
        match config.embedding_provider.as_str() {
            "ollama" => {
                let provider = OllamaProvider::new(&config.ollama_host, &config.embedding_model)?;
                if provider.health_check() {
                    Ok(Some(Box::new(provider)))
                } else {
                    Ok(None)
                }
            }
            "openai" => {
                if let (Some(api_key), Some(api_base)) = (&config.embedding_api_key, &config.embedding_api_base) {
                    let provider = OpenAIProvider::new(api_base, api_key, &config.embedding_model)?;
                    if provider.health_check() {
                        Ok(Some(Box::new(provider)))
                    } else {
                        Ok(None)
                    }
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// Search for semantically similar chunks
    pub fn search(
        &self,
        query: &str,
        k: i64,
        file_paths: Option<&[String]>,
        tags: Option<&[String]>,
    ) -> Result<Vec<VectorResult>> {
        let provider = self.embedding_provider.as_ref()
            .ok_or_else(|| MemoraError::embedding_unavailable("No embedding provider available"))?;

        // Generate query embedding
        let embedding_result = provider.generate_embeddings(&[query.to_string()])?;
        let query_embedding = embedding_result.embeddings.into_iter().next()
            .ok_or_else(|| MemoraError::internal("No embedding generated"))?;

        // Build metadata filter
        let k_fetch = if file_paths.is_some() || tags.is_some() { k * 2 } else { k };
        let where_clause = self.build_where_clause(file_paths, tags);

        // Execute search
        let raw_results = self.query_chromadb(&query_embedding, k_fetch, where_clause)?;

        // Format results
        let mut results = self.format_results(raw_results, tags)?;

        // Sort by similarity descending
        results.sort_by(|a, b| b.similarity.partial_cmp(&a.similarity).unwrap_or(std::cmp::Ordering::Equal));

        // Limit results
        results.truncate(k as usize);

        Ok(results)
    }

    /// Search using a pre-computed embedding
    pub fn search_by_embedding(
        &self,
        embedding: &[f32],
        k: i64,
        file_paths: Option<&[String]>,
    ) -> Result<Vec<VectorResult>> {
        let where_clause = self.build_where_clause(file_paths, None);
        let raw_results = self.query_chromadb(embedding, k, where_clause)?;
        let mut results = self.format_results(raw_results, None)?;
        results.sort_by(|a, b| b.similarity.partial_cmp(&a.similarity).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(k as usize);
        Ok(results)
    }

    /// Find chunks similar to a given chunk
    pub fn get_similar_chunks(&self, chunk_id: &str, k: i64) -> Result<Vec<VectorResult>> {
        // Get the chunk's embedding
        let chunk_data = self.get_chunk_embedding(chunk_id)?;

        if chunk_data.is_empty() {
            return Ok(Vec::new());
        }

        // Search for similar
        let mut results = self.search_by_embedding(&chunk_data, k + 1, None)?;

        // Filter out the reference chunk
        results.retain(|r| r.chunk_id != chunk_id);
        results.truncate(k as usize);

        Ok(results)
    }

    /// Get embedding for a chunk by ID
    fn get_chunk_embedding(&self, chunk_id: &str) -> Result<Vec<f32>> {
        // This would query ChromaDB directly for the embedding
        // For now, return empty - would need ChromaDB client
        Ok(Vec::new())
    }

    /// Build where clause for ChromaDB query
    fn build_where_clause(
        &self,
        file_paths: Option<&[String]>,
        tags: Option<&[String]>,
    ) -> Option<serde_json::Value> {
        let mut conditions = Vec::new();

        if let Some(paths) = file_paths {
            if !paths.is_empty() {
                conditions.push(serde_json::json!({
                    "file_path": { "$in": paths }
                }));
            }
        }

        if let Some(tag_list) = tags {
            if !tag_list.is_empty() {
                // Tags are stored as comma-separated string, need post-filtering
                // For now, we'll handle tags in post-processing
            }
        }

        if conditions.is_empty() {
            None
        } else if conditions.len() == 1 {
            Some(conditions[0].clone())
        } else {
            Some(serde_json::json!({ "$and": conditions }))
        }
    }

    /// Query ChromaDB
    fn query_chromadb(
        &self,
        embedding: &[f32],
        k: i64,
        where_clause: Option<serde_json::Value>,
    ) -> Result<ChromaQueryResult> {
        // This would use the ChromaDB HTTP client
        // For now, return empty result
        Ok(ChromaQueryResult {
            ids: vec![Vec::new()],
            documents: vec![Vec::new()],
            metadatas: vec![Vec::new()],
            distances: vec![Vec::new()],
            embeddings: None,
        })
    }

    /// Format raw ChromaDB results into VectorResult
    fn format_results(
        &self,
        raw: ChromaQueryResult,
        tags_filter: Option<&[String]>,
    ) -> Result<Vec<VectorResult>> {
        let mut results = Vec::new();

        if let Some(ids) = raw.ids.first() {
            for (i, chunk_id) in ids.iter().enumerate() {
                let metadata = raw.metadatas[0].get(i).cloned().unwrap_or_default();
                let distance = raw.distances[0].get(i).copied().unwrap_or(1.0) as f64;
                let similarity = 1.0 - distance;

                // Post-filter by tags if needed
                if let Some(tag_list) = tags_filter {
                    let chunk_tags = metadata.get("tags").and_then(|v| v.as_str()).unwrap_or("").split(',').collect::<Vec<_>>();
                    if !tag_list.iter().any(|t| chunk_tags.contains(&t.as_str())) {
                        continue;
                    }
                }

                results.push(VectorResult {
                    chunk_id: chunk_id.clone(),
                    content: raw.documents[0].get(i).cloned().unwrap_or_default(),
                    file_path: metadata.get("file_path").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    chunk_index: metadata.get("chunk_index").and_then(|v| v.as_i64()).unwrap_or(0),
                    heading_path: metadata.get("heading_path").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    tags: metadata.get("tags").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    distance,
                    similarity,
                    score: similarity,
                });
            }
        }

        Ok(results)
    }
}

impl Default for VectorSearch {
    fn default() -> Self {
        Self::new().expect("Failed to create default VectorSearch")
    }
}

/// Ollama embedding provider
struct OllamaProvider {
    host: String,
    model: String,
    client: reqwest::Client,
}

impl OllamaProvider {
    fn new(host: &str, model: &str) -> Result<Self> {
        Ok(Self {
            host: host.to_string(),
            model: model.to_string(),
            client: reqwest::Client::new(),
        })
    }
}

impl EmbeddingProvider for OllamaProvider {
    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResult> {
        // Would call Ollama API
        // For now, return dummy embeddings
        let embeddings = texts.iter().map(|_| vec![0.0; 768]).collect();
        Ok(EmbeddingResult { embeddings })
    }

    fn health_check(&self) -> bool {
        // Would check Ollama health endpoint
        false
    }

    fn dimension(&self) -> usize {
        768
    }
}

/// OpenAI-compatible embedding provider
struct OpenAIProvider {
    api_base: String,
    api_key: String,
    model: String,
    client: reqwest::Client,
}

impl OpenAIProvider {
    fn new(api_base: &str, api_key: &str, model: &str) -> Result<Self> {
        Ok(Self {
            api_base: api_base.to_string(),
            api_key: api_key.to_string(),
            model: model.to_string(),
            client: reqwest::Client::new(),
        })
    }
}

impl EmbeddingProvider for OpenAIProvider {
    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResult> {
        // Would call OpenAI API
        let embeddings = texts.iter().map(|_| vec![0.0; 1536]).collect();
        Ok(EmbeddingResult { embeddings })
    }

    fn health_check(&self) -> bool {
        false
    }

    fn dimension(&self) -> usize {
        1536
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_where_clause_file_paths() {
        let vs = VectorSearch::with_config(":memory:", "test".into(), None);
        let clause = vs.build_where_clause(Some(&["file1.md".to_string()]), None);
        assert!(clause.is_some());
    }

    #[test]
    fn test_build_where_clause_empty() {
        let vs = VectorSearch::with_config(":memory:", "test".into(), None);
        let clause = vs.build_where_clause(None, None);
        assert!(clause.is_none());
    }
}