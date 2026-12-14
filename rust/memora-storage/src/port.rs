//! The Rust port of `memora/storage/`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![forbid(unsafe_code)]

use rusqlite::{Connection, params, OptionalExtension, Row};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Represents a tracked vault file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    /// File path relative to vault
    pub path: String,
    /// Modification time (epoch ms)
    pub mtime: i64,
    /// File size in bytes
    pub size: i64,
    /// Hash of frontmatter for change detection
    pub frontmatter_hash: String,
    /// Hash of content for change detection
    pub content_hash: String,
    /// When this file was indexed (epoch ms)
    pub indexed_at: i64,
    /// Status: 'indexed', 'modified', 'deleted'
    pub status: String,
}

/// Represents a text chunk with metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRecord {
    /// Unique chunk ID
    pub id: String,
    /// File path this chunk belongs to
    pub file_path: String,
    /// Index within file
    pub chunk_index: i64,
    /// Hierarchical heading path
    pub heading_path: String,
    /// Start character in original file
    pub start_char: i64,
    /// End character in original file
    pub end_char: i64,
    /// Estimated token count
    pub token_count: i64,
    /// Hash for change detection
    pub chunk_hash: String,
    /// Vector ID in vector store
    pub vector_id: String,
    /// When this chunk was created (epoch ms)
    pub created_at: i64,
}

/// SQLite metadata store with FTS5 for keyword search.
pub struct MetadataStore {
    db_path: PathBuf,
}

impl MetadataStore {
    /// Create a new MetadataStore with default database path.
    pub fn new() -> Result<Self, String> {
        // Default to ./data/memora.db
        let db_path = PathBuf::from("./data/memora.db");
        Self::with_path(db_path)
    }

    /// Create a new MetadataStore with custom database path.
    pub fn with_path(db_path: PathBuf) -> Result<Self, String> {
        db_path.parent().map(std::fs::create_dir_all).transpose().map_err(|e| e.to_string())?;
        let store = Self { db_path };
        store.init_db()?;
        Ok(store)
    }

    /// Initialize database schema.
    fn init_db(&self) -> Result<(), String> {
        let conn = Connection::open(&self.db_path).map_err(|e| e.to_string())?;
        conn.execute_batch(
            r#"
            -- Files table: tracks vault files for incremental indexing
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                mtime INTEGER NOT NULL,
                size INTEGER NOT NULL,
                frontmatter_hash TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                indexed_at INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'indexed'
                    CHECK (status IN ('indexed', 'modified', 'deleted'))
            );

            -- Chunks table: tracks individual text chunks
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading_path TEXT,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                chunk_hash TEXT NOT NULL,
                vector_id TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY (file_path) REFERENCES files(path)
            );

            -- FTS5 virtual table for keyword search
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                content,
                heading_path,
                file_path,
                tokenize='porter unicode61'
            );

            -- Indexes for performance
            CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);
            CREATE INDEX IF NOT EXISTS idx_chunks_vector_id ON chunks(vector_id);
            CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);
            CREATE INDEX IF NOT EXISTS idx_files_mtime ON files(mtime);

            -- Metadata table for index configuration
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            "#,
        ).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Get a database connection.
    fn conn(&self) -> Result<Connection, String> {
        let conn = Connection::open(&self.db_path).map_err(|e| e.to_string())?;
        conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;").map_err(|e| e.to_string())?;
        Ok(conn)
    }

    // =========================================================================
    // File Operations
    // =========================================================================

    /// Insert or update a file record.
    pub fn upsert_file(&self, record: &FileRecord) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute(
            r#"
            INSERT INTO files (path, mtime, size, frontmatter_hash, content_hash, indexed_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                mtime=excluded.mtime,
                size=excluded.size,
                frontmatter_hash=excluded.frontmatter_hash,
                content_hash=excluded.content_hash,
                indexed_at=excluded.indexed_at,
                status=excluded.status
            "#,
            params![
                record.path, record.mtime, record.size,
                record.frontmatter_hash, record.content_hash,
                record.indexed_at, record.status
            ],
        ).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Get file record by path.
    pub fn get_file(&self, path: &str) -> Result<Option<FileRecord>, String> {
        let conn = self.conn()?;
        let row = conn.query_row(
            "SELECT * FROM files WHERE path = ?",
            params![path],
            |r| Self::row_to_file_record(r)
        ).optional().map_err(|e| e.to_string())?;
        Ok(row)
    }

    /// Get all file records.
    pub fn get_all_files(&self) -> Result<Vec<FileRecord>, String> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare("SELECT * FROM files").map_err(|e| e.to_string())?;
        let rows = stmt.query_map([], |r| Self::row_to_file_record(r)).map_err(|e| e.to_string())?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| e.to_string())?);
        }
        Ok(results)
    }

    /// Get files by status.
    pub fn get_files_by_status(&self, status: &str) -> Result<Vec<FileRecord>, String> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare("SELECT * FROM files WHERE status = ?").map_err(|e| e.to_string())?;
        let rows = stmt.query_map(params![status], |r| Self::row_to_file_record(r)).map_err(|e| e.to_string())?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| e.to_string())?);
        }
        Ok(results)
    }

    /// Mark a file as deleted.
    pub fn mark_deleted(&self, path: &str) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute("UPDATE files SET status = 'deleted' WHERE path = ?", params![path]).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Permanently delete file record and associated chunks.
    pub fn delete_file_record(&self, path: &str) -> Result<(), String> {
        let conn = self.conn()?;
        // Get chunk IDs for FTS deletion
        let chunk_ids: Vec<String> = {
            let mut stmt = conn.prepare("SELECT id FROM chunks WHERE file_path = ?").map_err(|e| e.to_string())?;
            let rows = stmt.query_map(params![path], |r| r.get(0)).map_err(|e| e.to_string())?;
            rows.filter_map(Result::ok).collect()
        };
        // Delete FTS entries in batches
        for batch in chunk_ids.chunks(500) {
            let placeholders = batch.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            conn.execute(
                &format!("DELETE FROM chunks_fts WHERE chunk_id IN ({})", placeholders),
                rusqlite::params_from_iter(batch.iter()),
            ).map_err(|e| e.to_string())?;
        }
        conn.execute("DELETE FROM chunks WHERE file_path = ?", params![path]).map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM files WHERE path = ?", params![path]).map_err(|e| e.to_string())?;
        Ok(())
    }

    // =========================================================================
    // Chunk Operations
    // =========================================================================

    /// Insert or update a chunk record.
    pub fn upsert_chunk(&self, record: &ChunkRecord) -> Result<(), String> {
        self.batch_upsert_chunks(&[record.clone()])
    }

    /// Insert or update multiple chunk records in a single transaction.
    pub fn batch_upsert_chunks(&self, records: &[ChunkRecord]) -> Result<(), String> {
        if records.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn()?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        {
            let mut stmt = tx.prepare(
                r#"
                INSERT INTO chunks (id, file_path, chunk_index, heading_path, start_char, end_char,
                                   token_count, chunk_hash, vector_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    file_path=excluded.file_path,
                    chunk_index=excluded.chunk_index,
                    heading_path=excluded.heading_path,
                    start_char=excluded.start_char,
                    end_char=excluded.end_char,
                    token_count=excluded.token_count,
                    chunk_hash=excluded.chunk_hash,
                    vector_id=excluded.vector_id,
                    created_at=excluded.created_at
                "#
            ).map_err(|e| e.to_string())?;
            for record in records {
                stmt.execute(params![
                    record.id, record.file_path, record.chunk_index, record.heading_path,
                    record.start_char, record.end_char, record.token_count,
                    record.chunk_hash, record.vector_id, record.created_at
                ]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Get chunk by ID.
    pub fn get_chunk(&self, chunk_id: &str) -> Result<Option<ChunkRecord>, String> {
        let conn = self.conn()?;
        let row = conn.query_row(
            "SELECT * FROM chunks WHERE id = ?",
            params![chunk_id],
            |r| Self::row_to_chunk_record(r)
        ).optional().map_err(|e| e.to_string())?;
        Ok(row)
    }

    /// Get all chunks for a file.
    pub fn get_chunks_by_file(&self, file_path: &str) -> Result<Vec<ChunkRecord>, String> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare("SELECT * FROM chunks WHERE file_path = ? ORDER BY chunk_index").map_err(|e| e.to_string())?;
        let rows = stmt.query_map(params![file_path], |r| Self::row_to_chunk_record(r)).map_err(|e| e.to_string())?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| e.to_string())?);
        }
        Ok(results)
    }

    /// Delete all chunks for a file.
    pub fn delete_chunks_by_file(&self, file_path: &str) -> Result<(), String> {
        let mut conn = self.conn()?;
        let chunk_ids: Vec<String> = {
            let mut stmt = conn.prepare("SELECT id FROM chunks WHERE file_path = ?").map_err(|e| e.to_string())?;
            let rows = stmt.query_map(params![file_path], |r| r.get(0)).map_err(|e| e.to_string())?;
            rows.filter_map(Result::ok).collect()
        };
        if !chunk_ids.is_empty() {
            let placeholders = chunk_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
            conn.execute(
                &format!("DELETE FROM chunks_fts WHERE chunk_id IN ({})", placeholders),
                rusqlite::params_from_iter(chunk_ids.iter()),
            ).map_err(|e| e.to_string())?;
        }
        conn.execute("DELETE FROM chunks WHERE file_path = ?", params![file_path]).map_err(|e| e.to_string())?;
        Ok(())
    }

    // =========================================================================
    // FTS5 Keyword Search
    // =========================================================================

    /// Insert or update FTS5 entry for a chunk.
    pub fn upsert_fts(&self, chunk_id: &str, content: &str, heading_path: &str, file_path: &str) -> Result<(), String> {
        self.batch_upsert_fts(&[(chunk_id.to_string(), content.to_string(), heading_path.to_string(), file_path.to_string())])
    }

    /// Insert or update multiple FTS5 entries in a single transaction.
    pub fn batch_upsert_fts(&self, entries: &[(String, String, String, String)]) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn()?;
        let tx = conn.transaction().map_err(|e| e.to_string())?;
        {
            // Delete existing entries in batches of 500
            for batch in entries.chunks(500) {
                let chunk_ids: Vec<_> = batch.iter().map(|e| &e.0).collect();
                let placeholders = chunk_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
                tx.execute(
                    &format!("DELETE FROM chunks_fts WHERE chunk_id IN ({})", placeholders),
                    rusqlite::params_from_iter(chunk_ids.iter()),
                ).map_err(|e| e.to_string())?;
            }
            // Insert new entries
            let mut stmt = tx.prepare(
                "INSERT INTO chunks_fts (chunk_id, content, heading_path, file_path) VALUES (?, ?, ?, ?)"
            ).map_err(|e| e.to_string())?;
            for (chunk_id, content, heading_path, file_path) in entries {
                stmt.execute(params![chunk_id, content, heading_path, file_path]).map_err(|e| e.to_string())?;
            }
        }
        tx.commit().map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Delete FTS5 entry.
    pub fn delete_fts(&self, chunk_id: &str) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", params![chunk_id]).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Full-text search using FTS5 BM25 ranking.
    /// Returns list of (chunk_id, content, heading_path, file_path, rank)
    pub fn keyword_search(&self, query: &str, k: i64) -> Result<Vec<(String, String, String, String, f64)>, String> {
        let conn = self.conn()?;
        let mut stmt = conn.prepare(
            r#"
            SELECT chunk_id, content, heading_path, file_path,
                   bm25(chunks_fts) as rank
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            "#
        ).map_err(|e| e.to_string())?;
        let rows = stmt.query_map(params![query, k], |r| {
            Ok((
                r.get(0)?, r.get(1)?, r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                r.get(3)?, r.get(4)?
            ))
        }).map_err(|e| e.to_string())?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| e.to_string())?);
        }
        Ok(results)
    }

    // =========================================================================
    // Index Metadata
    // =========================================================================

    /// Set index metadata.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), String> {
        let conn = self.conn()?;
        conn.execute(
            "INSERT INTO index_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value]
        ).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Get index metadata.
    pub fn get_meta(&self, key: &str, default: Option<&str>) -> Result<Option<String>, String> {
        let conn = self.conn()?;
        let row = conn.query_row(
            "SELECT value FROM index_meta WHERE key = ?",
            params![key],
            |r| r.get(0)
        ).optional().map_err(|e| e.to_string())?;
        Ok(row.or(default.map(|s| s.to_string())))
    }

    /// Get index statistics.
    pub fn get_index_stats(&self) -> Result<serde_json::Value, String> {
        let conn = self.conn()?;
        let total_files: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status != 'deleted'", [], |r| r.get(0)
        ).map_err(|e| e.to_string())?;
        let total_chunks: i64 = conn.query_row(
            "SELECT COUNT(*) FROM chunks", [], |r| r.get(0)
        ).map_err(|e| e.to_string())?;
        let indexed_files: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status = 'indexed'", [], |r| r.get(0)
        ).map_err(|e| e.to_string())?;
        let modified_files: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status = 'modified'", [], |r| r.get(0)
        ).map_err(|e| e.to_string())?;
        let deleted_files: i64 = conn.query_row(
            "SELECT COUNT(*) FROM files WHERE status = 'deleted'", [], |r| r.get(0)
        ).map_err(|e| e.to_string())?;

        let embedding_model = self.get_meta("embedding_model", Some("unknown"))?.unwrap_or_else(|| "unknown".to_string());
        let embedding_dimensions = self.get_meta("embedding_dimensions", Some("0"))?.unwrap_or_else(|| "0".to_string()).parse().unwrap_or(0);
        let last_indexed = self.get_meta("last_indexed", Some("never"))?.unwrap_or_else(|| "never".to_string());

        Ok(serde_json::json!({
            "total_files": total_files,
            "total_chunks": total_chunks,
            "indexed_files": indexed_files,
            "modified_files": modified_files,
            "deleted_files": deleted_files,
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "last_indexed": last_indexed,
        }))
    }

    // =========================================================================
    // Row conversion helpers
    // =========================================================================

    fn row_to_file_record(row: &Row) -> Result<FileRecord, rusqlite::Error> {
        Ok(FileRecord {
            path: row.get(0)?,
            mtime: row.get(1)?,
            size: row.get(2)?,
            frontmatter_hash: row.get(3)?,
            content_hash: row.get(4)?,
            indexed_at: row.get(5)?,
            status: row.get(6)?,
        })
    }

    fn row_to_chunk_record(row: &Row) -> Result<ChunkRecord, rusqlite::Error> {
        Ok(ChunkRecord {
            id: row.get(0)?,
            file_path: row.get(1)?,
            chunk_index: row.get(2)?,
            heading_path: row.get(3)?,
            start_char: row.get(4)?,
            end_char: row.get(5)?,
            token_count: row.get(6)?,
            chunk_hash: row.get(7)?,
            vector_id: row.get(8)?,
            created_at: row.get(9)?,
        })
    }
}

impl Default for MetadataStore {
    fn default() -> Self {
        Self::new().expect("Failed to create default MetadataStore")
    }
}

/// Compute SHA256 hash of content.
pub fn compute_hash(content: String) -> Result<String, String> {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    let result = hasher.finalize();
    Ok(hex::encode(result))
}

/// Generate deterministic chunk ID.
pub fn generate_chunk_id(file_path: String, chunk_index: i64) -> Result<String, String> {
    let content = format!("{}:{}", file_path, chunk_index);
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    let result = hasher.finalize();
    Ok(hex::encode(result)[..16].to_string())
}