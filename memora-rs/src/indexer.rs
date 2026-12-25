use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};
use walkdir::{DirEntry, WalkDir};

use crate::chunker::{DEFAULT_MAX_CHARS, chunk_markdown, sha256_hex};
use crate::db::{FileMeta, Store, now_ms};
use crate::embedder::{DEFAULT_MODEL_ID, MmapEmbedder, format_chunk_for_embedding};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub processed: usize,
    pub indexed: usize,
    pub skipped: usize,
    pub deleted: usize,
    pub chunks_written: usize,
    pub errors: usize,
    pub duration_ms: u128,
}

fn should_descend(entry: &DirEntry) -> bool {
    entry.depth() == 0 || entry.file_name().to_str().is_some_and(|n| !n.starts_with('.') && n != "node_modules" && n != "target")
}

#[allow(clippy::too_many_arguments)]
fn walk_and_index(
    store: &mut Store,
    base_dir: &Path,
    prefix: Option<&str>,
    existing: &HashMap<String, String>,
    seen: &mut HashSet<String>,
    stats: &mut IndexStats,
    full: bool,
) -> Result<()> {
    for entry in WalkDir::new(base_dir).follow_links(false).into_iter().filter_entry(should_descend) {
        let Ok(entry) = entry else { stats.errors += 1; continue; };
        let is_md = entry.file_type().is_file()
            && entry.path().extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("md"));
        if !is_md { continue; }
        let Ok(rel_path) = entry.path().strip_prefix(base_dir) else { stats.errors += 1; continue; };
        let raw_rel = rel_path.to_string_lossy().replace('\\', "/");
        let rel = match prefix {
            Some(p) => format!("{p}/{raw_rel}"),
            None => raw_rel,
        };
        seen.insert(rel.clone());
        stats.processed += 1;

        let Ok(bytes) = fs::read(entry.path()) else { stats.errors += 1; continue; };
        let hash = sha256_hex(&bytes);
        if !full && existing.get(&rel).is_some_and(|h| h == &hash) {
            stats.skipped += 1;
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else { stats.errors += 1; continue; };
        let mtime_ms = entry.metadata().ok().and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as i64);
        let chunks = chunk_markdown(&rel, &text, DEFAULT_MAX_CHARS);
        store.replace_file_chunks(&FileMeta { path: rel, mtime_ms, size: text.len() as i64, content_hash: hash }, &chunks)?;
        stats.indexed += 1;
        stats.chunks_written += chunks.len();
    }
    Ok(())
}

pub fn index_directory(store: &mut Store, root: &Path, full: bool) -> Result<IndexStats> {
    index_vault(store, root, None, full)
}

pub fn index_vault(store: &mut Store, root: &Path, captured_dir: Option<&Path>, full: bool) -> Result<IndexStats> {
    let t0 = Instant::now();
    let existing = store.get_file_hashes()?;
    let (mut seen, mut stats) = (HashSet::new(), IndexStats::default());

    walk_and_index(store, root, None, &existing, &mut seen, &mut stats, full)?;
    if let Some(cap) = captured_dir && cap.is_dir() {
        let same_dir = matches!(
            (fs::canonicalize(cap), fs::canonicalize(root.join("captured"))),
            (Ok(a), Ok(b)) if a == b
        );
        if !same_dir {
            walk_and_index(store, cap, Some("captured"), &existing, &mut seen, &mut stats, full)?;
        }
    }

    for old_path in existing.keys().filter(|p| !seen.contains(*p)) {
        store.delete_file(old_path)?;
        stats.deleted += 1;
    }
    store.set_meta("last_indexed", &now_ms().to_string())?;
    stats.duration_ms = t0.elapsed().as_millis();
    Ok(stats)
}

pub fn resolve_index_dir(store: &Store, explicit_dir: Option<PathBuf>, default_notes: &Path) -> Result<(PathBuf, bool)> {
    if let Some(d) = explicit_dir {
        return Ok((d, true));
    }
    if let Some(saved) = store.get_meta("vault_dir")? {
        let p = PathBuf::from(saved);
        if p.is_dir() {
            return Ok((p, false));
        }
    }
    fs::create_dir_all(default_notes)?;
    Ok((default_notes.to_path_buf(), false))
}

pub fn remember_vault_dir(store: &Store, dir: &Path) -> Result<()> {
    let canonical = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    store.set_meta("vault_dir", &canonical.to_string_lossy())
}

pub fn backfill_embeddings(store: &mut Store, embedder: &MmapEmbedder) -> Result<usize> {
    let mut total = 0usize;
    loop {
        let batch = store.pending_chunks(256)?;
        if batch.is_empty() {
            break;
        }
        let items: Vec<(String, Vec<u8>)> = batch
            .into_iter()
            .map(|c| {
                let text = format_chunk_for_embedding(&c.file_path, &c.heading_path, &c.content);
                (c.id, embedder.encode_bytes(&text))
            })
            .collect();
        total += store.save_vectors(&items)?;
    }
    store.set_meta("embedding_model", DEFAULT_MODEL_ID)?;
    store.set_meta("embedding_dims", &embedder.dim().to_string())?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::save::save_note;
    use tempfile::tempdir;

    #[test]
    fn incremental_index_tracks_add_modify_delete_and_full() {
        let dir = tempdir().unwrap();
        let vault = dir.path().join("vault");
        fs::create_dir_all(&vault).unwrap();
        fs::write(vault.join("a.md"), "# A\nhello world").unwrap();
        fs::write(vault.join("b.md"), "# B\nsecond note").unwrap();
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();

        let s1 = index_directory(&mut store, &vault, false).unwrap();
        assert_eq!((s1.indexed, s1.skipped, s1.deleted), (2, 0, 0));
        let s2 = index_directory(&mut store, &vault, false).unwrap();
        assert_eq!((s2.indexed, s2.skipped, s2.deleted), (0, 2, 0));
        fs::write(vault.join("a.md"), "# A\nupdated world").unwrap();
        fs::remove_file(vault.join("b.md")).unwrap();
        let s3 = index_directory(&mut store, &vault, false).unwrap();
        assert_eq!((s3.indexed, s3.skipped, s3.deleted), (1, 0, 1));
        let s4 = index_directory(&mut store, &vault, true).unwrap();
        assert_eq!((s4.indexed, s4.skipped, s4.deleted), (1, 0, 0));

        let mdir = dir.path().join("model");
        fs::create_dir_all(&mdir).unwrap();
        crate::embedder::tests::write_tiny_model(&mdir);
        let emb = MmapEmbedder::load_from_dir(&mdir).unwrap();
        assert_eq!(backfill_embeddings(&mut store, &emb).unwrap(), 1);
        assert_eq!(store.stats().unwrap().pending_vectors, 0);
        assert_eq!(store.get_meta("embedding_model").unwrap().as_deref(), Some(DEFAULT_MODEL_ID));
    }

    #[test]
    fn protects_captured_notes_remembers_vault_and_prunes_deleted_captures() {
        let dir = tempdir().unwrap();
        let vault = dir.path().join("ext_vault");
        let default_notes = dir.path().join("notes");
        fs::create_dir_all(&vault).unwrap();
        fs::write(vault.join("v.md"), "# Vault\nexternal content").unwrap();
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();

        let saved = save_note(&mut store, &default_notes, "keep me", Some("Saved"), &[], Some("test"), None).unwrap();
        let cap_dir = default_notes.join("captured");

        // (a) External vault index preserves captured/* notes
        let (resolved, explicit) = resolve_index_dir(&store, Some(vault.clone()), &default_notes).unwrap();
        assert!(explicit);
        let s1 = index_vault(&mut store, &resolved, Some(&cap_dir), false).unwrap();
        assert_eq!((s1.indexed, s1.skipped, s1.deleted), (1, 1, 0));
        remember_vault_dir(&store, &resolved).unwrap();

        // (b) Bare index resolves back to remembered external vault without wiping it
        let (bare_dir, bare_explicit) = resolve_index_dir(&store, None, &default_notes).unwrap();
        assert!(!bare_explicit);
        let s2 = index_vault(&mut store, &bare_dir, Some(&cap_dir), false).unwrap();
        assert_eq!((s2.indexed, s2.skipped, s2.deleted), (0, 2, 0));

        // (c) Deleting a captured file on disk prunes it (no ghost note)
        fs::remove_file(&saved.file_path).unwrap();
        let s3 = index_vault(&mut store, &bare_dir, Some(&cap_dir), false).unwrap();
        assert_eq!(s3.deleted, 1);
    }
}
