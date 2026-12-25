use anyhow::Result;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use crate::db::Store;
use crate::embedder::{MmapEmbedder, offline_env_set, resolve_or_download_model};
use crate::indexer::{backfill_embeddings, index_vault, remember_vault_dir, resolve_index_dir};
use crate::recall::{format_for_prompt, recall};
use crate::save::save_note;

pub fn run_stdio(base_dir: &Path, db_path: &Path, notes_dir: &Path, model_dir: Option<&Path>) -> Result<()> {
    serve_io(io::stdin().lock(), io::stdout().lock(), base_dir, db_path, notes_dir, model_dir)
}

fn tool_list() -> Value {
    json!({ "tools": [
        {
            "name": "recall",
            "description": "Search persistent local memory (hybrid BM25 + local embeddings) within a token budget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query" },
                    "budget": { "type": "integer", "description": "Max output tokens (default 400)" },
                    "k": { "type": "integer", "description": "Max hits (default 5)" },
                    "fast": { "type": "boolean", "description": "BM25-only fast mode" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "save",
            "description": "Save a durable note, decision, or fix to local Markdown and index it immediately.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "Note body" },
                    "title": { "type": "string", "description": "Short title" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "source": { "type": "string", "description": "Source agent label" }
                },
                "required": ["content"]
            }
        },
        {
            "name": "index",
            "description": "Incrementally index notes and backfill any pending local embeddings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dir": { "type": "string", "description": "Optional vault directory override" },
                    "full": { "type": "boolean", "description": "Force full re-index" }
                }
            }
        }
    ]})
}

fn text_result(text: String, is_error: bool) -> Value {
    json!({ "content": [{ "type": "text", "text": text }], "isError": is_error })
}

struct McpState<'a> {
    base_dir: &'a Path,
    db_path: &'a Path,
    notes_dir: &'a Path,
    model_dir: Option<&'a Path>,
    embedder: Option<MmapEmbedder>,
    attempted_download: bool,
}

impl McpState<'_> {
    fn ensure_embedder(&mut self, allow_download: bool) -> Option<&MmapEmbedder> {
        if self.embedder.is_none() && (allow_download || !self.attempted_download) {
            if allow_download { self.attempted_download = true; }
            let dir = self.model_dir.map(PathBuf::from)
                .or_else(|| resolve_or_download_model(&self.base_dir.join("models"), allow_download && !offline_env_set()).ok());
            if let Some(d) = dir { self.embedder = MmapEmbedder::load_from_dir(&d).ok(); }
        }
        self.embedder.as_ref()
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Value {
        let cap_dir = self.notes_dir.join("captured");
        let res: Result<String> = match name {
            "recall" => (|| {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                let budget = args.get("budget").and_then(Value::as_u64).unwrap_or(400) as usize;
                let k = args.get("k").and_then(Value::as_u64).unwrap_or(5) as usize;
                let fast = args.get("fast").and_then(Value::as_bool).unwrap_or(false);
                if !self.db_path.exists() { return Ok("No memories indexed yet.".into()); }
                let store = Store::open_readonly(self.db_path)?;
                let emb = if fast { None } else { self.ensure_embedder(false) };
                let label = if emb.is_some() { "hybrid" } else { "fast" };
                let hits = recall(&store, query, k, emb)?;
                let out = format_for_prompt(&hits, budget, label);
                Ok(if out.is_empty() { "No matching memories found.".into() } else { out })
            })(),
            "save" => (|| {
                let content = args.get("content").and_then(Value::as_str).unwrap_or("");
                let title = args.get("title").and_then(Value::as_str);
                let source = args.get("source").and_then(Value::as_str).unwrap_or("mcp");
                let tags: Vec<String> = args.get("tags").and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default();
                let notes_dir = self.notes_dir;
                let mut store = Store::open(self.db_path)?;
                let emb = self.ensure_embedder(true);
                let s = save_note(&mut store, notes_dir, content, title, &tags, Some(source), emb)?;
                Ok(format!("Saved {} ({} chunks, {} vecs)", s.rel_path, s.chunks, s.embedded))
            })(),
            "index" => (|| {
                let full = args.get("full").and_then(Value::as_bool).unwrap_or(false);
                let explicit = args.get("dir").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).map(PathBuf::from);
                let mut store = Store::open(self.db_path)?;
                let (dir, was_explicit) = resolve_index_dir(&store, explicit, self.notes_dir)?;
                let s = index_vault(&mut store, &dir, Some(&cap_dir), full)?;
                if was_explicit { remember_vault_dir(&store, &dir)?; }
                let embedded = if store.stats()?.pending_vectors > 0 {
                    match self.ensure_embedder(true) {
                        Some(emb) => backfill_embeddings(&mut store, emb).unwrap_or(0),
                        None => 0,
                    }
                } else { 0 };
                let tot = store.stats()?;
                Ok(format!(
                    "Indexed {} | skipped {} | deleted {} | embedded {} | db: {} files, {} chunks ({} pending vecs)",
                    s.indexed, s.skipped, s.deleted, embedded, tot.files, tot.chunks, tot.pending_vectors
                ))
            })(),
            other => return text_result(format!("Unknown tool: {other}"), true),
        };
        match res {
            Ok(txt) => text_result(txt, false),
            Err(e) => text_result(format!("Error: {e}"), true),
        }
    }
}

fn write_json(w: &mut impl Write, v: &Value) -> Result<()> {
    writeln!(w, "{}", serde_json::to_string(v)?)?;
    w.flush()?;
    Ok(())
}

pub fn serve_io<R: BufRead, W: Write>(
    reader: R, mut writer: W, base_dir: &Path, db_path: &Path, notes_dir: &Path, model_dir: Option<&Path>,
) -> Result<()> {
    let mut state = McpState { base_dir, db_path, notes_dir, model_dir, embedder: None, attempted_download: false };
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => {
                write_json(&mut writer, &json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}))?;
                continue;
            }
        };
        let Some(id) = msg.get("id").cloned() else { continue }; // Notifications never receive replies
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
        let params = msg.get("params").unwrap_or(&Value::Null);
        let resp = match method {
            "initialize" => {
                let cv = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("2024-11-05");
                let pv = if cv.starts_with("2024-") || cv.starts_with("2025-") { cv } else { "2024-11-05" };
                json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":pv,"capabilities":{"tools":{}},"serverInfo":{"name":"memora","version":env!("CARGO_PKG_VERSION")}}})
            }
            "ping" => json!({"jsonrpc":"2.0","id":id,"result":{}}),
            "tools/list" => json!({"jsonrpc":"2.0","id":id,"result":tool_list()}),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").unwrap_or(&Value::Null);
                json!({"jsonrpc":"2.0","id":id,"result":state.call_tool(name, args)})
            }
            _ => json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":format!("Method not found: {method}")}}),
        };
        write_json(&mut writer, &resp)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::tests::write_tiny_model;
    use tempfile::tempdir;

    #[test]
    fn mcp_protocol_and_tools_round_trip() {
        let dir = tempdir().unwrap();
        let mdir = dir.path().join("m");
        std::fs::create_dir_all(&mdir).unwrap();
        write_tiny_model(&mdir);
        let reqs = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":"p","method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"save","arguments":{"content":"hello world rust","title":"Note"}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"recall","arguments":{"query":"rust"}}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"save","arguments":{"content":"  "}}}"#,
        ].join("\n");
        let mut out = Vec::new();
        serve_io(io::Cursor::new(reqs), &mut out, dir.path(), &dir.path().join("memora.db"), &dir.path().join("notes"), Some(&mdir)).unwrap();
        let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 6); // notification emitted 0 bytes
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[1]["id"], "p");
        assert_eq!(lines[2]["result"]["tools"].as_array().unwrap().len(), 3);
        assert_eq!(lines[3]["result"]["isError"], false);
        assert!(lines[4]["result"]["content"][0]["text"].as_str().unwrap().contains("hello world rust"));
        assert_eq!(lines[5]["result"]["isError"], true);
    }
}
