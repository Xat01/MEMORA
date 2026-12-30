use anyhow::{Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};

use crate::chunker::{DEFAULT_MAX_CHARS, chunk_markdown, sha256_hex};
use crate::db::{FileMeta, Store, now_ms};
use crate::embedder::{MmapEmbedder, format_chunk_for_embedding};
use crate::handoff::repo_slug;

#[derive(Debug, Clone)]
pub struct SaveResult {
    pub file_path: PathBuf,
    pub rel_path: String,
    pub chunks: usize,
    pub embedded: usize,
}

fn slugify(input: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in input.chars().take(64) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() { "note".into() } else { trimmed.into() }
}

fn yaml_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace(['\n', '\r'], " "))
}

pub fn save_note(
    store: &mut Store,
    notes_dir: &Path,
    content: &str,
    title: Option<&str>,
    tags: &[String],
    source: Option<&str>,
    embedder: Option<&MmapEmbedder>,
) -> Result<SaveResult> {
    save_note_with_repo(store, notes_dir, content, title, tags, source, None, embedder)
}

#[allow(clippy::too_many_arguments)]
pub fn save_note_with_repo(
    store: &mut Store,
    notes_dir: &Path,
    content: &str,
    title: Option<&str>,
    tags: &[String],
    source: Option<&str>,
    repo: Option<&str>,
    embedder: Option<&MmapEmbedder>,
) -> Result<SaveResult> {
    let body = content.trim();
    if body.is_empty() {
        return Err(anyhow!("cannot save empty note"));
    }
    let ts = now_ms();
    let heading = title.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("Captured Note").replace(['\n', '\r'], " ");
    let src = source.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("manual");
    let clean_repo = repo.map(str::trim).filter(|s| !s.is_empty());
    let slug_opt = clean_repo.map(repo_slug);
    let captured_dir = match &slug_opt {
        Some(s) => notes_dir.join("captured").join(s),
        None => notes_dir.join("captured"),
    };
    fs::create_dir_all(&captured_dir)?;

    let fname = format!("{ts}-{}.md", slugify(&heading));
    let rel_path = match &slug_opt {
        Some(s) => format!("captured/{s}/{fname}"),
        None => format!("captured/{fname}"),
    };
    let full_path = captured_dir.join(&fname);
    let tag_yaml = tags.iter().map(|t| yaml_quote(t.trim())).collect::<Vec<_>>().join(", ");
    let repo_line = clean_repo.map(|r| format!("repo: {}\n", yaml_quote(r))).unwrap_or_default();
    let md = format!(
        "---\ntitle: {}\nsource: {}\n{repo_line}tags: [{}]\ncreated_at: {ts}\n---\n\n# {heading}\n\n{body}\n",
        yaml_quote(&heading), yaml_quote(src), tag_yaml
    );
    fs::write(&full_path, md.as_bytes())?;

    let chunks = chunk_markdown(&rel_path, &md, DEFAULT_MAX_CHARS);
    let meta = FileMeta { path: rel_path.clone(), mtime_ms: ts, size: md.len() as i64, content_hash: sha256_hex(md.as_bytes()) };
    store.replace_file_chunks(&meta, &chunks)?;

    let mut embedded = 0usize;
    if let Some(emb) = embedder {
        let items: Vec<(String, Vec<u8>)> = chunks.iter().map(|c| {
            let text = format_chunk_for_embedding(&rel_path, &c.heading_path, &c.content);
            (c.id.clone(), emb.encode_bytes(&text))
        }).collect();
        embedded = store.save_vectors(&items)?;
    }
    Ok(SaveResult { file_path: full_path, rel_path, chunks: chunks.len(), embedded })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::tests::write_tiny_model;
    use crate::recall::recall;
    use tempfile::tempdir;

    #[test]
    fn save_writes_markdown_and_is_immediately_recallable() {
        let dir = tempdir().unwrap();
        let notes = dir.path().join("notes");
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();
        let mdir = dir.path().join("m");
        fs::create_dir_all(&mdir).unwrap();
        write_tiny_model(&mdir);
        let emb = MmapEmbedder::load_from_dir(&mdir).unwrap();

        let res = save_note(&mut store, &notes, "hello world rust memory", Some("My \"Test\" Note"), &["v2".into()], Some("test"), Some(&emb)).unwrap();
        assert!(res.file_path.exists() && res.chunks >= 1 && res.embedded == res.chunks);
        assert_eq!(recall(&store, "rust", 3, None).unwrap()[0].file_path, res.rel_path);
        assert_eq!(recall(&store, "rust", 3, Some(&emb)).unwrap()[0].source, "hybrid");
    }
}
