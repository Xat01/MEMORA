//! Python bindings for MEMORA Retrieval using pyo3

#[cfg(feature = "python")]
use crate::error::MemoraError;
#[cfg(feature = "python")]
use crate::hybrid::HybridSearch;
#[cfg(feature = "python")]
use crate::keyword::KeywordSearch;
#[cfg(feature = "python")]
use crate::types::{KeywordResult, SearchMode, SearchResult, VectorResult};
#[cfg(feature = "python")]
use crate::vector::VectorSearch;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyDict, PyList};
#[cfg(feature = "python")]
use std::sync::Arc;

#[cfg(feature = "python")]
/// Python wrapper for SearchResult
#[pyclass]
#[derive(Clone)]
pub struct PySearchResult {
    #[pyo3(get)]
    pub chunk_id: String,
    #[pyo3(get)]
    pub content: String,
    #[pyo3(get)]
    pub file_path: String,
    #[pyo3(get)]
    pub chunk_index: i64,
    #[pyo3(get)]
    pub heading_path: String,
    #[pyo3(get)]
    pub tags: Vec<String>,
    #[pyo3(get)]
    pub keyword_rank: Option<i64>,
    #[pyo3(get)]
    pub keyword_score: Option<f64>,
    #[pyo3(get)]
    pub vector_rank: Option<i64>,
    #[pyo3(get)]
    pub vector_score: Option<f64>,
    #[pyo3(get)]
    pub rrf_score: f64,
    #[pyo3(get)]
    pub source: String,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySearchResult {
    #[new]
    #[pyo3(signature = (chunk_id, content, file_path, chunk_index=0, heading_path="", tags=None, keyword_rank=None, keyword_score=None, vector_rank=None, vector_score=None, rrf_score=0.0, source="hybrid"))]
    fn new(
        chunk_id: String,
        content: String,
        file_path: String,
        chunk_index: i64,
        heading_path: String,
        tags: Option<Vec<String>>,
        keyword_rank: Option<i64>,
        keyword_score: Option<f64>,
        vector_rank: Option<i64>,
        vector_score: Option<f64>,
        rrf_score: f64,
        source: String,
    ) -> Self {
        Self {
            chunk_id,
            content,
            file_path,
            chunk_index,
            heading_path,
            tags: tags.unwrap_or_default(),
            keyword_rank,
            keyword_score,
            vector_rank,
            vector_score,
            rrf_score,
            source,
        }
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new(py);
        dict.set_item("chunk_id", &self.chunk_id)?;
        dict.set_item("content", &self.content)?;
        dict.set_item("file_path", &self.file_path)?;
        dict.set_item("chunk_index", self.chunk_index)?;
        dict.set_item("heading_path", &self.heading_path)?;
        dict.set_item("tags", &self.tags)?;
        dict.set_item("keyword_rank", &self.keyword_rank)?;
        dict.set_item("keyword_score", &self.keyword_score)?;
        dict.set_item("vector_rank", &self.vector_rank)?;
        dict.set_item("vector_score", &self.vector_score)?;
        dict.set_item("rrf_score", self.rrf_score)?;
        dict.set_item("source", &self.source)?;
        Ok(dict.into())
    }

    fn __repr__(&self) -> String {
        format!(
            "SearchResult(chunk_id={}, file_path={}, rrf_score={:.4}, source={})",
            self.chunk_id, self.file_path, self.rrf_score, self.source
        )
    }
}

#[cfg(feature = "python")]
impl From<SearchResult> for PySearchResult {
    fn from(result: SearchResult) -> Self {
        Self {
            chunk_id: result.chunk_id,
            content: result.content,
            file_path: result.file_path,
            chunk_index: result.chunk_index,
            heading_path: result.heading_path,
            tags: result.tags,
            keyword_rank: result.keyword_rank,
            keyword_score: result.keyword_score,
            vector_rank: result.vector_rank,
            vector_score: result.vector_score,
            rrf_score: result.rrf_score,
            source: result.source,
        }
    }
}

#[cfg(feature = "python")]
/// Python wrapper for KeywordResult
#[pyclass]
#[derive(Clone)]
pub struct PyKeywordResult {
    #[pyo3(get)]
    pub chunk_id: String,
    #[pyo3(get)]
    pub content: String,
    #[pyo3(get)]
    pub heading_path: String,
    #[pyo3(get)]
    pub file_path: String,
    #[pyo3(get)]
    pub rank: f64,
    #[pyo3(get)]
    pub score: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKeywordResult {
    #[new]
    fn new(chunk_id: String, content: String, heading_path: String, file_path: String, rank: f64, score: f64) -> Self {
        Self { chunk_id, content, heading_path, file_path, rank, score }
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new(py);
        dict.set_item("chunk_id", &self.chunk_id)?;
        dict.set_item("content", &self.content)?;
        dict.set_item("heading_path", &self.heading_path)?;
        dict.set_item("file_path", &self.file_path)?;
        dict.set_item("rank", self.rank)?;
        dict.set_item("score", self.score)?;
        Ok(dict.into())
    }
}

#[cfg(feature = "python")]
impl From<KeywordResult> for PyKeywordResult {
    fn from(result: KeywordResult) -> Self {
        Self {
            chunk_id: result.chunk_id,
            content: result.content,
            heading_path: result.heading_path,
            file_path: result.file_path,
            rank: result.rank,
            score: result.score,
        }
    }
}

#[cfg(feature = "python")]
/// Python wrapper for VectorResult
#[pyclass]
#[derive(Clone)]
pub struct PyVectorResult {
    #[pyo3(get)]
    pub chunk_id: String,
    #[pyo3(get)]
    pub content: String,
    #[pyo3(get)]
    pub file_path: String,
    #[pyo3(get)]
    pub chunk_index: i64,
    #[pyo3(get)]
    pub heading_path: String,
    #[pyo3(get)]
    pub tags: String,
    #[pyo3(get)]
    pub distance: f64,
    #[pyo3(get)]
    pub similarity: f64,
    #[pyo3(get)]
    pub score: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyVectorResult {
    #[new]
    fn new(
        chunk_id: String,
        content: String,
        file_path: String,
        chunk_index: i64,
        heading_path: String,
        tags: String,
        distance: f64,
        similarity: f64,
        score: f64,
    ) -> Self {
        Self { chunk_id, content, file_path, chunk_index, heading_path, tags, distance, similarity, score }
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new(py);
        dict.set_item("chunk_id", &self.chunk_id)?;
        dict.set_item("content", &self.content)?;
        dict.set_item("file_path", &self.file_path)?;
        dict.set_item("chunk_index", self.chunk_index)?;
        dict.set_item("heading_path", &self.heading_path)?;
        dict.set_item("tags", &self.tags)?;
        dict.set_item("distance", self.distance)?;
        dict.set_item("similarity", self.similarity)?;
        dict.set_item("score", self.score)?;
        Ok(dict.into())
    }

    fn parse_tags(&self) -> Vec<String> {
        if self.tags.is_empty() {
            Vec::new()
        } else {
            self.tags.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
        }
    }
}

#[cfg(feature = "python")]
impl From<VectorResult> for PyVectorResult {
    fn from(result: VectorResult) -> Self {
        Self {
            chunk_id: result.chunk_id,
            content: result.content,
            file_path: result.file_path,
            chunk_index: result.chunk_index,
            heading_path: result.heading_path,
            tags: result.tags,
            distance: result.distance,
            similarity: result.similarity,
            score: result.score,
        }
    }
}

#[cfg(feature = "python")]
/// Python wrapper for SearchMode
#[pyclass(eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PySearchMode {
    Hybrid = 0,
    Keyword = 1,
    Vector = 2,
}

#[cfg(feature = "python")]
impl From<SearchMode> for PySearchMode {
    fn from(mode: SearchMode) -> Self {
        match mode {
            SearchMode::Hybrid => PySearchMode::Hybrid,
            SearchMode::Keyword => PySearchMode::Keyword,
            SearchMode::Vector => PySearchMode::Vector,
        }
    }
}

#[cfg(feature = "python")]
impl From<PySearchMode> for SearchMode {
    fn from(mode: PySearchMode) -> Self {
        match mode {
            PySearchMode::Hybrid => SearchMode::Hybrid,
            PySearchMode::Keyword => SearchMode::Keyword,
            PySearchMode::Vector => SearchMode::Vector,
        }
    }
}

#[cfg(feature = "python")]
impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for PySearchMode {
    fn extract(ob: &pyo3::Bound<'py, pyo3::PyAny>) -> pyo3::PyResult<Self> {
        let val: i64 = ob.extract()?;
        Ok(match val {
            0 => PySearchMode::Hybrid,
            1 => PySearchMode::Keyword,
            2 => PySearchMode::Vector,
            _ => PySearchMode::Hybrid,
        })
    }
}

#[cfg(feature = "python")]
/// Python wrapper for KeywordSearch
#[pyclass]
pub struct PyKeywordSearch {
    inner: KeywordSearch,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKeywordSearch {
    #[new]
    fn new() -> PyResult<Self> {
        Ok(Self { inner: KeywordSearch::new().map_err(py_err)? })
    }

    #[pyo3(signature = (query, k=10, file_paths=None))]
    fn search(&self, query: String, k: i64, file_paths: Option<Vec<String>>) -> PyResult<Vec<PyKeywordResult>> {
        let results = self.inner.search(&query, k, file_paths.as_deref()).map_err(py_err)?;
        Ok(results.into_iter().map(PyKeywordResult::from).collect())
    }

    #[pyo3(signature = (query, k=10, context_chars=200))]
    fn search_with_context(&self, query: String, k: i64, context_chars: i64) -> PyResult<Vec<PyKeywordResult>> {
        let results = self.inner.search_with_context(&query, k, context_chars).map_err(py_err)?;
        Ok(results.into_iter().map(PyKeywordResult::from).collect())
    }
}

#[cfg(feature = "python")]
/// Python wrapper for VectorSearch
#[pyclass]
pub struct PyVectorSearch {
    inner: VectorSearch,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyVectorSearch {
    #[new]
    fn new() -> PyResult<Self> {
        Ok(Self { inner: VectorSearch::new().map_err(py_err)? })
    }

    #[pyo3(signature = (query, k=10, file_paths=None, tags=None))]
    fn search(&self, query: String, k: i64, file_paths: Option<Vec<String>>, tags: Option<Vec<String>>) -> PyResult<Vec<PyVectorResult>> {
        let results = self.inner.search(&query, k, file_paths.as_deref(), tags.as_deref()).map_err(py_err)?;
        Ok(results.into_iter().map(PyVectorResult::from).collect())
    }

    #[pyo3(signature = (embedding, k=10, file_paths=None))]
    fn search_by_embedding(&self, embedding: Vec<f32>, k: i64, file_paths: Option<Vec<String>>) -> PyResult<Vec<PyVectorResult>> {
        let results = self.inner.search_by_embedding(&embedding, k, file_paths.as_deref()).map_err(py_err)?;
        Ok(results.into_iter().map(PyVectorResult::from).collect())
    }

    #[pyo3(signature = (chunk_id, k=5))]
    fn get_similar_chunks(&self, chunk_id: String, k: i64) -> PyResult<Vec<PyVectorResult>> {
        let results = self.inner.get_similar_chunks(&chunk_id, k).map_err(py_err)?;
        Ok(results.into_iter().map(PyVectorResult::from).collect())
    }
}

#[cfg(feature = "python")]
/// Python wrapper for HybridSearch
#[pyclass]
pub struct PyHybridSearch {
    inner: HybridSearch,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyHybridSearch {
    #[new]
    #[pyo3(signature = (keyword_search=None, vector_search=None, rrf_k=None))]
    fn new(
        keyword_search: Option<PyKeywordSearch>,
        vector_search: Option<PyVectorSearch>,
        rrf_k: Option<i64>,
    ) -> PyResult<Self> {
        let inner = match (keyword_search, vector_search) {
            (Some(ks), Some(vs)) => HybridSearch::with_stores(ks.inner, vs.inner, rrf_k),
            (None, None) => HybridSearch::new().map_err(py_err)?,
            _ => return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Both keyword_search and vector_search must be provided together or both omitted"
            )),
        };
        Ok(Self { inner })
    }

    #[pyo3(signature = (query, k=10, mode=PySearchMode::Hybrid, file_paths=None, tags=None))]
    fn search(
        &self,
        query: String,
        k: i64,
        mode: PySearchMode,
        file_paths: Option<Vec<String>>,
        tags: Option<Vec<String>>,
    ) -> PyResult<Vec<PySearchResult>> {
        let results = self.inner.search(&query, k, mode.into(), file_paths.as_deref(), tags.as_deref()).map_err(py_err)?;
        Ok(results.into_iter().map(PySearchResult::from).collect())
    }

    #[pyo3(signature = (query, k=10, mode=PySearchMode::Hybrid, context_chars=300))]
    fn search_with_context(
        &self,
        query: String,
        k: i64,
        mode: PySearchMode,
        context_chars: i64,
    ) -> PyResult<Vec<PySearchResult>> {
        let results = self.inner.search_with_context(&query, k, mode.into(), context_chars).map_err(py_err)?;
        Ok(results.into_iter().map(PySearchResult::from).collect())
    }

    fn get_chunk_by_id(&self, chunk_id: String) -> PyResult<Option<PySearchResult>> {
        let result = self.inner.get_chunk_by_id(&chunk_id).map_err(py_err)?;
        Ok(result.map(PySearchResult::from))
    }
}

#[cfg(feature = "python")]
/// Convert MemoraError to PyErr
fn py_err(err: MemoraError) -> PyErr {
    match err.code() {
        crate::error::MemoraErrorCode::InvalidArg => pyo3::exceptions::PyValueError::new_err(err.to_string()),
        crate::error::MemoraErrorCode::NotFound => pyo3::exceptions::PyKeyError::new_err(err.to_string()),
        crate::error::MemoraErrorCode::EmbeddingUnavailable => pyo3::exceptions::PyRuntimeError::new_err(err.to_string()),
        crate::error::MemoraErrorCode::Storage => pyo3::exceptions::PyIOError::new_err(err.to_string()),
        crate::error::MemoraErrorCode::Config => pyo3::exceptions::PyRuntimeError::new_err(err.to_string()),
        _ => pyo3::exceptions::PyRuntimeError::new_err(err.to_string()),
    }
}

#[cfg(feature = "python")]
/// Module definition
#[pymodule]
fn memora_retrieval(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySearchResult>()?;
    m.add_class::<PyKeywordResult>()?;
    m.add_class::<PyVectorResult>()?;
    m.add_class::<PySearchMode>()?;
    m.add_class::<PyKeywordSearch>()?;
    m.add_class::<PyVectorSearch>()?;
    m.add_class::<PyHybridSearch>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    // Tests would require pyo3 test setup
}