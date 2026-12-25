use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use memora::db::Store;
use memora::embedder::{MmapEmbedder, offline_env_set, resolve_or_download_model};
use memora::indexer::{backfill_embeddings, index_directory};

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
}

fn default_home() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(home.join(".memora"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Index { dir, db, full, no_embed, model_dir } => {
            let base = default_home()?;
            let notes_dir = match dir {
                Some(p) => p,
                None => {
                    let d = base.join("notes");
                    fs::create_dir_all(&d)?;
                    d
                }
            };
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let mut store = Store::open(&db_path)?;
            let s = index_directory(&mut store, &notes_dir, full)?;

            let mut embedded = 0usize;
            let mut embed_ms = 0u128;
            if !no_embed && store.stats()?.pending_vectors > 0 {
                let t_emb = Instant::now();
                let res = model_dir
                    .map(Ok)
                    .unwrap_or_else(|| resolve_or_download_model(&base.join("models"), !offline_env_set()))
                    .and_then(|d| MmapEmbedder::load_from_dir(&d))
                    .and_then(|emb| backfill_embeddings(&mut store, &emb));
                match res {
                    Ok(n) => {
                        embedded = n;
                        embed_ms = t_emb.elapsed().as_millis();
                    }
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
    }
    Ok(())
}
