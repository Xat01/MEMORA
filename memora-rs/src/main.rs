use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memora::db::Store;
use memora::embedder::{MmapEmbedder, offline_env_set, resolve_or_download_model};
use memora::indexer::{backfill_embeddings, index_directory};
use memora::recall::{format_for_prompt, recall};
use memora::save::save_note;

#[derive(Parser)]
#[command(name = "memora", version, about = "Local-first persistent memory for AI agents")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Incrementally index Markdown notes into SQLite FTS5 (+ optional local vectors)
    Index {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Save a new Markdown note and immediately index (+ embed if available)
    Save {
        content: String,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, default_value = "manual")]
        source: String,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Recall token-budgeted memories for LLM prompt injection
    Recall {
        query: String,
        #[arg(long, default_value_t = 400)]
        budget: usize,
        #[arg(long, default_value_t = 5)]
        k: usize,
        #[arg(long)]
        fast: bool,
        #[arg(long)]
        hybrid: bool,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

fn default_home() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(home.join(".memora"))
}

fn try_load_embedder(base: &Path, model_dir: Option<PathBuf>, allow_download: bool) -> Result<MmapEmbedder> {
    let dir = match model_dir {
        Some(p) => p,
        None => resolve_or_download_model(&base.join("models"), allow_download)?,
    };
    MmapEmbedder::load_from_dir(&dir)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let base = default_home()?;
    match cli.command {
        Commands::Index { dir, db, full, no_embed, model_dir } => {
            let notes_dir = match dir {
                Some(p) => p,
                None => { let d = base.join("notes"); fs::create_dir_all(&d)?; d }
            };
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let mut store = Store::open(&db_path)?;
            let s = index_directory(&mut store, &notes_dir, full)?;

            let (mut embedded, mut embed_ms) = (0usize, 0u128);
            if !no_embed && store.stats()?.pending_vectors > 0 {
                let t_emb = Instant::now();
                match try_load_embedder(&base, model_dir, !offline_env_set()).and_then(|emb| backfill_embeddings(&mut store, &emb)) {
                    Ok(n) => { embedded = n; embed_ms = t_emb.elapsed().as_millis(); }
                    Err(e) => eprintln!("[warn] embedding skipped ({e}); BM25 index is ready and vectors will backfill automatically"),
                }
            }
            let tot = store.stats()?;
            println!(
                "Indexed {} | skipped {} | deleted {} | chunks {} | embedded {} ({} ms) | errors {} ({} ms) | db: {} files, {} chunks ({} pending vecs)",
                s.indexed, s.skipped, s.deleted, s.chunks_written, embedded, embed_ms, s.errors, s.duration_ms,
                tot.files, tot.chunks, tot.pending_vectors
            );
        }
        Commands::Save { content, title, tags, source, dir, db, no_embed, model_dir } => {
            let notes_dir = match dir {
                Some(p) => p,
                None => { let d = base.join("notes"); fs::create_dir_all(&d)?; d }
            };
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let mut store = Store::open(&db_path)?;
            let emb = if no_embed {
                None
            } else {
                match try_load_embedder(&base, model_dir, !offline_env_set()) {
                    Ok(e) => Some(e),
                    Err(err) => { eprintln!("[warn] saved without vectors ({err})"); None }
                }
            };
            let res = save_note(&mut store, &notes_dir, &content, title.as_deref(), &tags, Some(&source), emb.as_ref())?;
            println!("Saved {} ({} chunks, {} vecs)", res.rel_path, res.chunks, res.embedded);
        }
        Commands::Recall { query, budget, k, fast, hybrid: _, db, model_dir } => {
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            if !db_path.exists() {
                return Ok(());
            }
            let store = Store::open_readonly(&db_path)?;
            let emb = if fast { None } else { try_load_embedder(&base, model_dir, false).ok() };
            let mode_label = if emb.is_some() { "hybrid" } else { "fast" };
            let hits = recall(&store, &query, k, emb.as_ref())?;
            let formatted = format_for_prompt(&hits, budget, mode_label);
            if !formatted.is_empty() {
                print!("{formatted}");
            }
        }
    }
    Ok(())
}
