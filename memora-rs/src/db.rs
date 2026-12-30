use anyhow::Result;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params, params_from_iter};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::chunker::Chunk;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    mtime_ms INTEGER NOT NULL,
    size INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading_path TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    embedding_status TEXT NOT NULL DEFAULT 'pending',
    created_at INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, content, heading_path, file_path,
    tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);
CREATE INDEX IF NOT EXISTS idx_chunks_embed_status ON chunks(embedding_status);
";

#[derive(Debug, Clone)]
pub struct FileMeta {
    pub path: String,
    pub mtime_ms: i64,
    pub size: i64,
    pub content_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbStats {
    pub files: i64,
    pub chunks: i64,
    pub pending_vectors: i64,
}

#[derive(Debug, Clone)]
pub struct PendingChunk {
    pub id: String,
    pub file_path: String,
    pub heading_path: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct FtsHit {
    pub chunk_id: String,
    pub file_path: String,
    pub heading_path: String,
    pub content: String,
    pub rank: f64,
}

pub struct Store {
    conn: Connection,
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;")?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self { conn })
    }

    pub fn open_readonly(path: &Path) -> Result<Self> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(path, flags)?;
        conn.execute_batch("PRAGMA busy_timeout=5000;")?;
        Ok(Self { conn })
    }

    pub fn search_fts(&self, fts_query: &str, limit: usize) -> Result<Vec<FtsHit>> {
        if fts_query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT chunk_id, file_path, heading_path, content, bm25(chunks_fts) AS rank
             FROM chunks_fts WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2",
        )?;
        stmt.query_map(params![fts_query, limit as i64], |r| {
            Ok(FtsHit { chunk_id: r.get(0)?, file_path: r.get(1)?, heading_path: r.get(2)?, content: r.get(3)?, rank: r.get(4)? })
        })?.collect::<rusqlite::Result<_>>().map_err(Into::into)
    }

    pub fn load_all_vectors(&self) -> Result<Vec<(String, Vec<u8>)>> {
        let mut stmt = self.conn.prepare("SELECT chunk_id, vector FROM chunk_vectors")?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>().map_err(Into::into)
    }

    pub fn fetch_chunks_by_ids(&self, ids: &[String]) -> Result<HashMap<String, (String, String, String)>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let placeholders = vec!["?"; ids.len()].join(",");
        let sql = format!("SELECT chunk_id, file_path, heading_path, content FROM chunks_fts WHERE chunk_id IN ({placeholders})");
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(ids.iter()), |r| {
            Ok((r.get::<_, String>(0)?, (r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?)))
        })?;
        rows.collect::<rusqlite::Result<_>>().map_err(Into::into)
    }

    pub fn get_file_hashes(&self) -> Result<HashMap<String, String>> {
        let mut stmt = self.conn.prepare("SELECT path, content_hash FROM files")?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>().map_err(Into::into)
    }

    pub fn replace_file_chunks(&mut self, file: &FileMeta, chunks: &[Chunk]) -> Result<()> {
        let ts = now_ms();
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM chunks_fts WHERE file_path = ?1", params![file.path])?;
        tx.execute("DELETE FROM chunks WHERE file_path = ?1", params![file.path])?;
        tx.execute(
            "INSERT OR REPLACE INTO files (path, mtime_ms, size, content_hash, indexed_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![file.path, file.mtime_ms, file.size, file.content_hash, ts],
        )?;
        {
            let mut ins_chunk = tx.prepare(
                "INSERT INTO chunks (id, file_path, chunk_index, heading_path, token_count, chunk_hash, embedding_status, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'pending', ?7)",
            )?;
            let mut ins_fts = tx.prepare(
                "INSERT INTO chunks_fts (chunk_id, content, heading_path, file_path) VALUES (?1, ?2, ?3, ?4)",
            )?;
            for c in chunks {
                ins_chunk.execute(params![c.id, file.path, c.chunk_index as i64, c.heading_path, c.token_count as i64, c.chunk_hash, ts])?;
                ins_fts.execute(params![c.id, c.content, c.heading_path, file.path])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn delete_file(&mut self, file_path: &str) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM chunks_fts WHERE file_path = ?1", params![file_path])?;
        tx.execute("DELETE FROM files WHERE path = ?1", params![file_path])?;
        tx.commit()?;
        Ok(())
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute("INSERT OR REPLACE INTO index_meta (key, value) VALUES (?1, ?2)", params![key, value])?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        self.conn.query_row("SELECT value FROM index_meta WHERE key = ?1", params![key], |r| r.get(0)).optional().map_err(Into::into)
    }

    pub fn pending_chunks(&self, limit: usize) -> Result<Vec<PendingChunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.file_path, c.heading_path, f.content
             FROM chunks_fts f JOIN chunks c ON c.id = f.chunk_id
             WHERE c.embedding_status = 'pending' LIMIT ?1",
        )?;
        stmt.query_map(params![limit as i64], |r| {
            Ok(PendingChunk { id: r.get(0)?, file_path: r.get(1)?, heading_path: r.get(2)?, content: r.get(3)? })
        })?.collect::<rusqlite::Result<_>>().map_err(Into::into)
    }

    pub fn save_vectors(&mut self, items: &[(String, Vec<u8>)]) -> Result<usize> {
        let tx = self.conn.transaction()?;
        {
            let mut ins = tx.prepare("INSERT OR REPLACE INTO chunk_vectors (chunk_id, vector) VALUES (?1, ?2)")?;
            let mut upd = tx.prepare("UPDATE chunks SET embedding_status = 'indexed' WHERE id = ?1")?;
            for (id, blob) in items {
                ins.execute(params![id, blob])?;
                upd.execute(params![id])?;
            }
        }
        tx.commit()?;
        Ok(items.len())
    }

    pub fn stats(&self) -> Result<DbStats> {
        let q = |sql: &str| self.conn.query_row(sql, [], |r| r.get(0));
        Ok(DbStats {
            files: q("SELECT COUNT(*) FROM files")?,
            chunks: q("SELECT COUNT(*) FROM chunks")?,
            pending_vectors: q("SELECT COUNT(*) FROM chunks WHERE embedding_status = 'pending'")?,
        })
    }

    pub fn quick_check(&self) -> Result<String> {
        self.conn.query_row("PRAGMA quick_check", [], |r| r.get(0)).map_err(Into::into)
    }

    pub fn latest_handoff_for_repo(&self, repo_slug: Option<&str>) -> Result<Option<(String, String, String)>> {
        let pattern = match repo_slug.filter(|s| !s.is_empty()) {
            Some(s) => format!("captured/handoffs/{s}/%"),
            None => "captured/handoffs/%".to_string(),
        };
        let Some(path) = self.conn
            .query_row("SELECT path FROM files WHERE path LIKE ?1 ORDER BY mtime_ms DESC, path DESC LIMIT 1", params![pattern], |r| r.get::<_, String>(0))
            .optional()? else { return Ok(None); };
        let mut stmt = self.conn.prepare(
            "SELECT c.heading_path, cf.content FROM chunks c JOIN chunks_fts cf ON cf.chunk_id = c.id WHERE c.file_path = ?1 ORDER BY c.chunk_index ASC",
        )?;
        let rows: Vec<(String, String)> = stmt.query_map(params![&path], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let Some((first_hp, _)) = rows.first() else { return Ok(None); };
        let title = first_hp.split("::").next().unwrap_or(first_hp).to_string();
        let body = rows.iter().map(|(hp, ct)| match hp.rsplit_once("::") {
            Some((_, sub)) => format!("## {sub}\n{ct}"),
            None => ct.clone(),
        }).collect::<Vec<_>>().join("\n\n");
        Ok(Some((path, title, body)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::chunk_markdown;
    use tempfile::tempdir;

    fn fts_hits(store: &Store, term: &str) -> i64 {
        store.conn.query_row("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?1", params![term], |r| r.get(0)).unwrap()
    }

    #[test]
    fn replace_and_delete_keep_fts_in_sync() {
        let dir = tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();
        let f1 = FileMeta { path: "notes/a.md".into(), mtime_ms: 1, size: 10, content_hash: "h1".into() };
        store.replace_file_chunks(&f1, &chunk_markdown("notes/a.md", "# Title\nalpha beta", 500)).unwrap();
        assert_eq!(store.stats().unwrap(), DbStats { files: 1, chunks: 1, pending_vectors: 1 });
        assert_eq!(fts_hits(&store, "alpha"), 1);
        let f2 = FileMeta { content_hash: "h2".into(), ..f1.clone() };
        store.replace_file_chunks(&f2, &chunk_markdown("notes/a.md", "# Title\ngamma delta", 500)).unwrap();
        assert_eq!((fts_hits(&store, "alpha"), fts_hits(&store, "gamma")), (0, 1));
        let pending = store.pending_chunks(10).unwrap();
        assert_eq!(pending.len(), 1);
        store.save_vectors(&[(pending[0].id.clone(), vec![0u8; 12])]).unwrap();
        assert_eq!(store.stats().unwrap().pending_vectors, 0);
        store.delete_file("notes/a.md").unwrap();
        assert_eq!(store.stats().unwrap(), DbStats { files: 0, chunks: 0, pending_vectors: 0 });
        assert_eq!(fts_hits(&store, "gamma"), 0);
        let vec_count: i64 = store.conn.query_row("SELECT COUNT(*) FROM chunk_vectors", [], |r| r.get(0)).unwrap();
        assert_eq!(vec_count, 0);
    }
}
