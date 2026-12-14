//! Embedding provider implementations for memora-memory-capture.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{CaptureError, CaptureErrorCode, set_error, cstr_to_str, cstr_to_json, clear_arena, serialize_and_alloc};
use crate::port::{EmbeddingProvider, EmbeddingResultData, EmbeddingHandle};

// ============================================================================
// Ollama Embedding Provider
// ============================================================================

pub struct OllamaEmbeddingProvider {
    client: Client,
    host: String,
    model: String,
    dimensions: u32,
}

impl OllamaEmbeddingProvider {
    pub fn new(host: String, model: String) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("Failed to create HTTP client");

        // Default dimensions for common models
        let dimensions = match model.as_str() {
            "nomic-embed-text" => 768,
            "mxbai-embed-large" => 1024,
            "all-minilm" => 384,
            _ => 768, // default
        };

        Self { client, host, model, dimensions }
    }
}

impl EmbeddingProvider for OllamaEmbeddingProvider {
    fn provider_name(&self) -> &str { "ollama" }
    fn model_name(&self) -> &str { &self.model }
    fn dimensions(&self) -> u32 { self.dimensions }

    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResultData, CaptureErrorCode> {
        let url = format!("{}/api/embeddings", self.host.trim_end_matches('/'));

        let mut embeddings = Vec::with_capacity(texts.len());
        let mut total_tokens = 0u32;

        for text in texts {
            let request = serde_json::json!({
                "model": self.model,
                "prompt": text,
            });

            let response = self.client
                .post(&url)
                .json(&request)
                .send()
                .map_err(|_| CaptureErrorCode::EmbeddingError)?
                .json::<OllamaEmbeddingResponse>()
                .map_err(|_| CaptureErrorCode::EmbeddingError)?;

            embeddings.push(response.embedding);
            total_tokens += response.prompt_eval_count.unwrap_or(0) as u32;
        }

        Ok(EmbeddingResultData {
            embeddings,
            model: self.model.clone(),
            dimensions: self.dimensions,
            token_count: total_tokens,
            provider: "ollama".to_string(),
        })
    }

    fn get_model_info(&self) -> Value {
        serde_json::json!({
            "provider": "ollama",
            "model": self.model,
            "dimensions": self.dimensions,
            "host": self.host,
        })
    }

    fn health_check(&self) -> bool {
        let url = format!("{}/api/tags", self.host.trim_end_matches('/'));
        self.client.get(&url).send().await.is_ok()
    }
}

#[derive(Deserialize)]
struct OllamaEmbeddingResponse {
    embedding: Vec<f32>,
    prompt_eval_count: Option<u32>,
}

// ============================================================================
// OpenAI-Compatible Embedding Provider
// ============================================================================

pub struct OpenAIEmbeddingProvider {
    client: Client,
    api_base: String,
    api_key: String,
    model: String,
    dimensions: u32,
}

impl OpenAIEmbeddingProvider {
    pub fn new(api_base: String, api_key: String, model: String, dimensions: u32) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .expect("Failed to create HTTP client");

        Self { client, api_base, api_key, model, dimensions }
    }
}

impl EmbeddingProvider for OpenAIEmbeddingProvider {
    fn provider_name(&self) -> &str { "openai" }
    fn model_name(&self) -> &str { &self.model }
    fn dimensions(&self) -> u32 { self.dimensions }

    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResultData, CaptureErrorCode> {
        let url = format!("{}/embeddings", self.api_base.trim_end_matches('/'));

        let request = serde_json::json!({
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        });

        let response = self.client
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .map_err(|_| CaptureErrorCode::EmbeddingError)?
            .json::<OpenAIEmbeddingResponse>()
            .map_err(|_| CaptureErrorCode::EmbeddingError)?;

        let embeddings: Vec<Vec<f32>> = response.data.into_iter()
            .map(|d| d.embedding)
            .collect();

        Ok(EmbeddingResultData {
            embeddings,
            model: self.model.clone(),
            dimensions: self.dimensions,
            token_count: response.usage.total_tokens as u32,
            provider: "openai".to_string(),
        })
    }

    fn get_model_info(&self) -> Value {
        serde_json::json!({
            "provider": "openai",
            "model": self.model,
            "dimensions": self.dimensions,
            "api_base": self.api_base,
        })
    }

    fn health_check(&self) -> bool {
        let url = format!("{}/models", self.api_base.trim_end_matches('/'));
        self.client.get(&url).bearer_auth(&self.api_key).send().await.is_ok()
    }
}

#[derive(Deserialize)]
struct OpenAIEmbeddingResponse {
    data: Vec<OpenAIEmbeddingData>,
    usage: OpenAIUsage,
}

#[derive(Deserialize)]
struct OpenAIEmbeddingData {
    embedding: Vec<f32>,
    index: u32,
}

#[derive(Deserialize)]
struct OpenAIUsage {
    total_tokens: u32,
}

// ============================================================================
// Embedding Handle FFI
// ============================================================================

/// Create an Ollama embedding provider.
#[no_mangle]
pub extern "C" fn embedding_new_ollama(
    host: *const c_char,
    model: *const c_char,
    out_handle: *mut *mut EmbeddingHandle,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if host.is_null() || model.is_null() || out_handle.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let host_str = match cstr_to_str(host) {
        Ok(s) => s.to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let model_str = match cstr_to_str(model) {
        Ok(s) => s.to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let provider = Box::new(OllamaEmbeddingProvider::new(host_str, model_str));
    let handle = Box::new(EmbeddingHandle { inner: provider });

    unsafe { *out_handle = Box::into_raw(handle); }
    set_error(out_error, CaptureErrorCode::Ok, "");
    CaptureErrorCode::Ok as i32
}

/// Create an OpenAI-compatible embedding provider.
#[no_mangle]
pub extern "C" fn embedding_new_openai(
    api_base: *const c_char,
    api_key: *const c_char,
    model: *const c_char,
    dimensions: c_int,
    out_handle: *mut *mut EmbeddingHandle,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if api_base.is_null() || api_key.is_null() || model.is_null() || out_handle.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let api_base_str = match cstr_to_str(api_base) {
        Ok(s) => s.to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let api_key_str = match cstr_to_str(api_key) {
        Ok(s) => s.to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let model_str = match cstr_to_str(model) {
        Ok(s) => s.to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let dims = if dimensions > 0 { dimensions as u32 } else { 768 };

    let provider = Box::new(OpenAIEmbeddingProvider::new(api_base_str, api_key_str, model_str, dims));
    let handle = Box::new(EmbeddingHandle { inner: provider });

    unsafe { *out_handle = Box::into_raw(handle); }
    set_error(out_error, CaptureErrorCode::Ok, "");
    CaptureErrorCode::Ok as i32
}

/// Destroy an embedding handle.
#[no_mangle]
pub extern "C" fn embedding_free(handle: *mut EmbeddingHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)); }
    }
}

/// Generate embeddings for a list of texts.
/// `texts_json`: JSON array of strings.
/// Returns JSON-serialized EmbeddingResultData via `out_result_json`.
#[no_mangle]
pub extern "C" fn embedding_generate(
    handle: *mut EmbeddingHandle,
    texts_json: *const c_char,
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() || texts_json.is_null() || out_result_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let texts: Vec<String> = match cstr_to_json(texts_json) {
        Ok(t) => t,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let embedding = unsafe { &*handle };
    match embedding.inner.generate_embeddings(&texts) {
        Ok(result) => {
            unsafe { *out_result_json = serialize_and_alloc(&result); }
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, code.default_message());
            code as i32
        }
    }
}

/// Get embedding model info.
#[no_mangle]
pub extern "C" fn embedding_get_model_info(
    handle: *mut EmbeddingHandle,
    out_info_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() || out_info_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let embedding = unsafe { &*handle };
    let info = embedding.inner.get_model_info();
    unsafe { *out_info_json = serialize_and_alloc(&info); }
    set_error(out_error, CaptureErrorCode::Ok, "");
    CaptureErrorCode::Ok as i32
}

/// Health check for embedding provider.
/// Returns 1 for healthy, 0 for unhealthy, <0 for error.
#[no_mangle]
pub extern "C" fn embedding_health_check(
    handle: *mut EmbeddingHandle,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let embedding = unsafe { &*handle };
    let healthy = embedding.inner.health_check();
    set_error(out_error, CaptureErrorCode::Ok, "");
    if healthy { 1 } else { 0 }
}