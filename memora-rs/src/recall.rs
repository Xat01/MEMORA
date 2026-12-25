use anyhow::Result;
use std::collections::{HashMap, HashSet};

use crate::db::Store;
use crate::embedder::MmapEmbedder;

pub const BM25_WEIGHT: f64 = 1.5;
pub const VEC_WEIGHT: f64 = 1.0;
pub const RRF_K: f64 = 60.0;

#[derive(Debug, Clone)]
pub struct RecallHit {
    pub chunk_id: String,
    pub file_path: String,
    pub heading_path: String,
    pub content: String,
    pub score: f64,
    pub source: &'static str,
}

pub fn prepare_fts5_query(query: &str) -> String {
    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in query.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            terms.push(format!("{cur}*"));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        terms.push(format!("{cur}*"));
    }
    terms.join(" OR ")
}

fn dot_f32_blob(blob: &[u8], q: &[f32]) -> f32 {
    blob.as_chunks::<4>().0.iter().zip(q.iter()).map(|(b, qv)| f32::from_le_bytes(*b) * qv).sum()
}

pub fn recall(store: &Store, query: &str, k: usize, embedder: Option<&MmapEmbedder>) -> Result<Vec<RecallHit>> {
    if query.trim().is_empty() || k == 0 {
        return Ok(Vec::new());
    }
    let fetch_k = (k * 4).max(30);
    let fts_q = prepare_fts5_query(query);
    let kw_hits = store.search_fts(&fts_q, fetch_k)?;

    let Some(emb) = embedder else {
        return Ok(kw_hits.into_iter().take(k).map(|h| RecallHit {
            chunk_id: h.chunk_id, file_path: h.file_path, heading_path: h.heading_path,
            content: h.content, score: -h.rank, source: "bm25",
        }).collect());
    };
    let vectors = store.load_all_vectors()?;
    if vectors.is_empty() {
        return Ok(kw_hits.into_iter().take(k).map(|h| RecallHit {
            chunk_id: h.chunk_id, file_path: h.file_path, heading_path: h.heading_path,
            content: h.content, score: -h.rank, source: "bm25",
        }).collect());
    }

    let q_vec = emb.encode(query);
    let expected_bytes = q_vec.len() * 4;
    let mut vec_scored: Vec<(f32, &str)> = vectors.iter()
        .filter(|(_, blob)| blob.len() == expected_bytes)
        .map(|(id, blob)| (dot_f32_blob(blob, &q_vec), id.as_str()))
        .collect();
    let v_k = fetch_k.min(vec_scored.len());
    if v_k > 0 {
        vec_scored.select_nth_unstable_by(v_k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        vec_scored[..v_k].sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    let mut kw_ranks: HashMap<&str, usize> = HashMap::with_capacity(kw_hits.len());
    let mut kw_meta: HashMap<&str, (&str, &str, &str)> = HashMap::with_capacity(kw_hits.len());
    for (i, h) in kw_hits.iter().enumerate() {
        kw_ranks.insert(&h.chunk_id, i + 1);
        kw_meta.insert(&h.chunk_id, (&h.file_path, &h.heading_path, &h.content));
    }
    let vec_ranks: HashMap<&str, usize> = vec_scored[..v_k].iter().enumerate().map(|(i, &(_, id))| (id, i + 1)).collect();

    let all_ids: HashSet<&str> = kw_ranks.keys().copied().chain(vec_ranks.keys().copied()).collect();
    let mut fused: Vec<(f64, &str, &'static str)> = all_ids.into_iter().map(|id| {
        let kw = kw_ranks.get(id).map(|&r| BM25_WEIGHT / (RRF_K + r as f64));
        let vc = vec_ranks.get(id).map(|&r| VEC_WEIGHT / (RRF_K + r as f64));
        let src = match (kw.is_some(), vc.is_some()) { (true, true) => "hybrid", (true, false) => "bm25", _ => "vector" };
        (kw.unwrap_or(0.0) + vc.unwrap_or(0.0), id, src)
    }).collect();
    fused.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    fused.truncate(k);

    let missing: Vec<String> = fused.iter().filter(|(_, id, _)| !kw_meta.contains_key(id)).map(|(_, id, _)| (*id).to_string()).collect();
    let extra = store.fetch_chunks_by_ids(&missing)?;
    let mut out = Vec::with_capacity(fused.len());
    for (score, id, source) in fused {
        if let Some(&(fp, hp, ct)) = kw_meta.get(id) {
            out.push(RecallHit { chunk_id: id.into(), file_path: fp.into(), heading_path: hp.into(), content: ct.into(), score, source });
        } else if let Some((fp, hp, ct)) = extra.get(id) {
            out.push(RecallHit { chunk_id: id.into(), file_path: fp.clone(), heading_path: hp.clone(), content: ct.clone(), score, source });
        }
    }
    Ok(out)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}...", flat[..idx].trim_end()),
        None => flat,
    }
}

pub fn format_for_prompt(hits: &[RecallHit], budget_tokens: usize, mode_label: &str) -> String {
    if hits.is_empty() {
        return String::new();
    }
    let max_chars = budget_tokens.saturating_mul(4).max(80);
    let mut out = format!("[MEMORA | {mode_label} | {} hits]\n", hits.len());
    for h in hits {
        let header = format!("- [{} > {}]\n  ", h.file_path, h.heading_path);
        let used = out.chars().count() + header.chars().count() + 1;
        if used + 24 > max_chars {
            break;
        }
        let avail = (max_chars - used).min(280);
        out.push_str(&header);
        out.push_str(&truncate_chars(&h.content, avail));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunker::chunk_markdown;
    use crate::db::FileMeta;
    use crate::embedder::tests::write_tiny_model;
    use crate::indexer::backfill_embeddings;
    use tempfile::tempdir;

    #[test]
    fn fts_query_lowercases_reserved_keywords_and_strips_punct() {
        assert_eq!(prepare_fts5_query("NOT a/b AND OR NEAR!"), "not* OR a* OR b* OR and* OR or* OR near*");
    }

    #[test]
    fn hybrid_recall_and_budget_truncation() {
        let dir = tempdir().unwrap();
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();
        store.replace_file_chunks(&FileMeta { path: "a.md".into(), mtime_ms: 1, size: 5, content_hash: "h1".into() },
            &chunk_markdown("a.md", "# A\nhello world", 500)).unwrap();
        store.replace_file_chunks(&FileMeta { path: "b.md".into(), mtime_ms: 1, size: 5, content_hash: "h2".into() },
            &chunk_markdown("b.md", "# B\nrust", 500)).unwrap();
        let mdir = dir.path().join("m");
        std::fs::create_dir_all(&mdir).unwrap();
        write_tiny_model(&mdir);
        let emb = MmapEmbedder::load_from_dir(&mdir).unwrap();
        backfill_embeddings(&mut store, &emb).unwrap();

        let hits = recall(&store, "rust", 2, Some(&emb)).unwrap();
        assert_eq!(hits[0].file_path, "b.md");
        assert_eq!(hits[0].source, "hybrid");

        let long_hits = [RecallHit { chunk_id: "1".into(), file_path: "u.md".into(), heading_path: "H".into(),
            content: "مرحبا🚀 ".repeat(80), score: 1.0, source: "bm25" }];
        let formatted = format_for_prompt(&long_hits, 30, "fast");
        assert!(formatted.chars().count() <= 125 && formatted.contains("..."));
    }
}
