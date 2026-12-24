use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;

use memora::db::Store;
use memora::indexer::index_directory;

#[derive(Parser)]
#[command(name = "memora", version, about = "Local-first persistent memory for AI agents")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Incrementally index Markdown notes into SQLite FTS5
    Index {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        full: bool,
    },
}

fn default_home() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(home.join(".memora"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Index { dir, db, full } => {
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
            let tot = store.stats()?;
            println!(
                "Indexed {} | skipped {} | deleted {} | chunks {} | errors {} ({} ms) | db: {} files, {} chunks ({} pending vecs)",
                s.indexed, s.skipped, s.deleted, s.chunks_written, s.errors, s.duration_ms,
                tot.files, tot.chunks, tot.pending_vectors
            );
        }
    }
    Ok(())
}
