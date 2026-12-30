use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use memora::db::Store;
use memora::doctor::{format_doctor_json, format_doctor_report, run_doctor};
use memora::embedder::{MmapEmbedder, offline_env_set, resolve_or_download_model};
use memora::handoff::{HandoffInput, detect_git_context, format_handoff_show, repo_slug, save_handoff};
use memora::indexer::{backfill_embeddings, index_vault, remember_vault_dir, resolve_index_dir};
use memora::recall::{format_for_prompt_with_repo, recall_with_repo};
use memora::save::save_note_with_repo;
use memora::setup::{
    apply_change, claude_desktop_config_paths, detect_installed_apps, format_diff_preview,
    has_legacy_antigravity_mcp, opencode_global_dir, plan_antigravity_rule, plan_claude_desktop,
    plan_claude_settings, plan_codex_agents, plan_cursor_rule, plan_gemini_rule,
    plan_opencode_agents, plan_shared_agents, plan_shared_gemini,
};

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
        repo: Option<String>,
        #[arg(long)]
        no_repo: bool,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Save or show git-anchored cross-agent session handoffs
    Handoff {
        #[command(subcommand)]
        action: HandoffAction,
    },
    /// Recall token-budgeted memories for LLM prompt injection
    Recall {
        query: Option<String>,
        #[arg(long)]
        from_hook: bool,
        #[arg(long, default_value_t = 400)]
        budget: usize,
        #[arg(long, default_value_t = 5)]
        k: usize,
        #[arg(long)]
        fast: bool,
        #[arg(long)]
        hybrid: bool,
        #[arg(long)]
        repo: Option<String>,
        #[arg(long)]
        global: bool,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Run thin 4-tool stdio MCP server (for Claude Desktop & MCP clients)
    Mcp {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Diagnose DB health, cached embeddings, wired apps, and git handoff status
    Doctor {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Wire MEMORA into Claude Code, Claude Desktop, Codex, Cursor, Antigravity, Gemini CLI & OpenCode
    Setup {
        #[arg(long)]
        claude: bool,
        #[arg(long)]
        claude_desktop: bool,
        #[arg(long)]
        codex: bool,
        #[arg(long)]
        cursor: bool,
        #[arg(long)]
        antigravity: bool,
        #[arg(long)]
        gemini: bool,
        #[arg(long)]
        opencode: bool,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        vault: Option<PathBuf>,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        exe: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum HandoffAction {
    /// Save a git-anchored handoff capsule before switching AI apps
    Save {
        #[arg(long)]
        goal: String,
        #[arg(long)]
        next: String,
        #[arg(long)]
        decisions: Option<String>,
        #[arg(long)]
        blockers: Option<String>,
        #[arg(long, default_value = "manual")]
        source: String,
        #[arg(long)]
        repo: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        no_embed: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// Show the latest handoff for the current repo (or --any)
    Show {
        #[arg(long)]
        repo: Option<String>,
        #[arg(long)]
        any: bool,
        #[arg(long, default_value_t = 400)]
        budget: usize,
        #[arg(long)]
        db: Option<PathBuf>,
    },
}

fn default_home() -> Result<PathBuf> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
    Ok(home.join(".memora"))
}

fn read_hook_prompt() -> Option<String> {
    let mut raw = String::new();
    io::stdin().take(65_536).read_to_string(&mut raw).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let prompt = val.get("prompt").and_then(|v| v.as_str())?.trim().to_string();
    (prompt.chars().count() >= 6).then_some(prompt)
}

fn try_load_embedder(base: &Path, model_dir: Option<PathBuf>, allow_download: bool) -> Result<MmapEmbedder> {
    let dir = match model_dir {
        Some(p) => p,
        None => resolve_or_download_model(&base.join("models"), allow_download)?,
    };
    MmapEmbedder::load_from_dir(&dir)
}

fn run_index_and_embed(
    base: &Path, db_path: &Path, explicit_dir: Option<PathBuf>, full: bool, no_embed: bool, model_dir: Option<PathBuf>,
) -> Result<()> {
    let default_notes = base.join("notes");
    let mut store = Store::open(db_path)?;
    let (notes_dir, was_explicit) = resolve_index_dir(&store, explicit_dir, &default_notes)?;
    let s = index_vault(&mut store, &notes_dir, Some(&default_notes.join("captured")), full)?;
    if was_explicit { remember_vault_dir(&store, &notes_dir)?; }
    let (mut embedded, mut embed_ms) = (0usize, 0u128);
    if !no_embed && store.stats()?.pending_vectors > 0 {
        let t_emb = Instant::now();
        match try_load_embedder(base, model_dir, !offline_env_set()).and_then(|emb| backfill_embeddings(&mut store, &emb)) {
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
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let base = default_home()?;
    match cli.command {
        Commands::Index { dir, db, full, no_embed, model_dir } => {
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            run_index_and_embed(&base, &db_path, dir, full, no_embed, model_dir)?;
        }
        Commands::Save { content, title, tags, source, repo, no_repo, dir, db, no_embed, model_dir } => {
            let notes_dir = match dir {
                Some(p) => p,
                None => { let d = base.join("notes"); fs::create_dir_all(&d)?; d }
            };
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let mut store = Store::open(&db_path)?;
            let eff_repo = if no_repo {
                None
            } else {
                repo.or_else(|| detect_git_context(&std::env::current_dir().unwrap_or_default()).map(|g| g.repo))
            };
            let emb = if no_embed {
                None
            } else {
                match try_load_embedder(&base, model_dir, !offline_env_set()) {
                    Ok(e) => Some(e),
                    Err(err) => { eprintln!("[warn] saved without vectors ({err})"); None }
                }
            };
            let res = save_note_with_repo(&mut store, &notes_dir, &content, title.as_deref(), &tags, Some(&source), eff_repo.as_deref(), emb.as_ref())?;
            println!("Saved {} ({} chunks, {} vecs)", res.rel_path, res.chunks, res.embedded);
        }
        Commands::Handoff { action } => match action {
            HandoffAction::Save { goal, next, decisions, blockers, source, repo, dir, db, no_embed, model_dir } => {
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
                        Err(err) => { eprintln!("[warn] handoff saved without vectors ({err})"); None }
                    }
                };
                let cwd = std::env::current_dir().unwrap_or_default();
                let res = save_handoff(&mut store, &notes_dir, &cwd, &HandoffInput {
                    goal: &goal, next_step: &next, decisions: decisions.as_deref(),
                    blockers: blockers.as_deref(), source: &source, repo_override: repo.as_deref(),
                }, emb.as_ref())?;
                println!("Saved handoff {} [{} | {} @ {}] ({} chunks, {} vecs)", res.rel_path, res.repo, res.branch, res.head, res.chunks, res.embedded);
            }
            HandoffAction::Show { repo, any, budget, db } => {
                let db_path = db.unwrap_or_else(|| base.join("memora.db"));
                if !db_path.exists() {
                    println!("No handoffs recorded yet.");
                    return Ok(());
                }
                let store = Store::open_readonly(&db_path)?;
                let slug = if any {
                    None
                } else {
                    repo.map(|r| repo_slug(&r))
                        .or_else(|| detect_git_context(&std::env::current_dir().unwrap_or_default()).map(|g| g.repo_slug))
                };
                match store.latest_handoff_for_repo(slug.as_deref())? {
                    Some((path, heading, content)) => print!("{}", format_handoff_show(&path, &heading, &content, budget)),
                    None => println!("No handoff found{}.", slug.as_deref().map(|s| format!(" for repo '{s}'")).unwrap_or_default()),
                }
            }
        },
        Commands::Recall { query, from_hook, budget, k, fast, hybrid: _, repo, global, db, model_dir } => {
            let effective_query = if from_hook {
                match read_hook_prompt() {
                    Some(q) => q,
                    None => return Ok(()),
                }
            } else {
                query.ok_or_else(|| anyhow!("provide a <QUERY> or pass --from-hook"))?
            };
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            if !db_path.exists() {
                return Ok(());
            }
            let eff_repo = if global {
                None
            } else {
                repo.or_else(|| detect_git_context(&std::env::current_dir().unwrap_or_default()).map(|g| g.repo))
            };
            let store = Store::open_readonly(&db_path)?;
            let emb = if fast { None } else { try_load_embedder(&base, model_dir, false).ok() };
            let mode_label = if emb.is_some() { "hybrid" } else { "fast" };
            let hits = recall_with_repo(&store, &effective_query, k, emb.as_ref(), eff_repo.as_deref())?;
            let formatted = format_for_prompt_with_repo(&hits, budget, mode_label, eff_repo.as_deref());
            if !formatted.is_empty() {
                print!("{formatted}");
            }
        }
        Commands::Mcp { db, dir, model_dir } => {
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let notes_dir = dir.unwrap_or_else(|| base.join("notes"));
            memora::mcp::run_stdio(&base, &db_path, &notes_dir, model_dir.as_deref())?;
        }
        Commands::Doctor { db, model_dir, project, json } => {
            let db_path = db.unwrap_or_else(|| base.join("memora.db"));
            let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
            let cwd = std::env::current_dir().unwrap_or_default();
            let exe_path = std::env::current_exe()?;
            let rep = run_doctor(&base, &db_path, model_dir.as_deref(), &home, &cwd, project.as_deref(), &claude_desktop_config_paths(), &exe_path);
            print!("{}", if json { format!("{}\n", format_doctor_json(&rep)?) } else { format_doctor_report(&rep) });
        }
        Commands::Setup { claude, claude_desktop, codex, cursor, antigravity, gemini, opencode, all, project, vault, no_embed, yes, dry_run, exe } => {
            let exe_path = exe.map(Ok).unwrap_or_else(std::env::current_exe)?;
            let home = dirs::home_dir().ok_or_else(|| anyhow!("could not determine home directory"))?;
            let cwd = std::env::current_dir().unwrap_or_default();
            let desktop_paths = claude_desktop_config_paths();
            let explicit_any = claude || claude_desktop || codex || cursor || antigravity || gemini || opencode || all;
            let (do_claude, do_desktop, do_codex, do_cursor, do_agy, do_gemini, do_oc) = if explicit_any {
                (claude || all, claude_desktop || (all && project.is_none()), codex || all, cursor || all, antigravity || all, gemini || all, opencode || all)
            } else {
                let d = detect_installed_apps(&home, &cwd, project.as_deref(), &desktop_paths, true);
                if d.cursor_global_hint {
                    println!("Note: Cursor detected globally — run 'memora setup --cursor --project <repo>' per workspace.");
                }
                if !d.any_target() {
                    return Err(anyhow!("no supported AI apps detected; pass --claude, --claude-desktop, --codex, --cursor, --antigravity, --gemini, --opencode, or --all"));
                }
                println!("Auto-detected: {}", d.names().join(", "));
                (d.claude_code, d.claude_desktop, d.codex, d.cursor_workspace, d.antigravity, d.gemini_cli, d.opencode)
            };
            let mut plans = Vec::new();
            if do_claude {
                let p = project.as_ref().map_or_else(|| home.join(".claude/settings.json"), |d| d.join(".claude/settings.json"));
                plans.push(plan_claude_settings(&p, &exe_path)?);
            }
            if do_desktop {
                for p in &desktop_paths { plans.push(plan_claude_desktop(p, &exe_path)?); }
            }
            if let Some(d) = &project && do_codex && do_oc {
                plans.push(plan_shared_agents(&d.join("AGENTS.md"), &exe_path)?);
            } else {
                if do_codex {
                    let p = project.as_ref().map_or_else(|| home.join(".codex/AGENTS.md"), |d| d.join("AGENTS.md"));
                    plans.push(plan_codex_agents(&p, &exe_path)?);
                }
                if do_oc {
                    let p = project.as_ref().map_or_else(|| opencode_global_dir(&home).join("AGENTS.md"), |d| d.join("AGENTS.md"));
                    plans.push(plan_opencode_agents(&p, &exe_path)?);
                }
            }
            if let Some(d) = &project && do_agy && do_gemini {
                plans.push(plan_shared_gemini(&d.join("GEMINI.md"), &exe_path)?);
            } else {
                if do_agy {
                    let p = project.as_ref().map_or_else(|| home.join(".gemini/config/GEMINI.md"), |d| d.join("GEMINI.md"));
                    plans.push(plan_antigravity_rule(&p, &exe_path)?);
                }
                if do_gemini {
                    let p = project.as_ref().map_or_else(|| home.join(".gemini/GEMINI.md"), |d| d.join("GEMINI.md"));
                    plans.push(plan_gemini_rule(&p, &exe_path)?);
                }
            }
            if do_cursor {
                let root = project.clone().unwrap_or(cwd);
                plans.push(plan_cursor_rule(&root.join(".cursor/rules/memora.mdc"), &exe_path)?);
            }
            let pending: Vec<_> = plans.iter().filter(|p| !p.is_noop()).collect();
            let db_path = base.join("memora.db");
            let needs_index = vault.is_some() || !db_path.exists();
            if pending.is_empty() && !needs_index {
                println!("Up to date — no changes needed.");
                return Ok(());
            }
            for p in &pending { println!("{}", format_diff_preview(p)); }
            if needs_index {
                let src = vault.as_ref().cloned().unwrap_or_else(|| base.join("notes"));
                println!("=== Local Index ===\n+ DB:    {}\n+ Notes: {}\n", db_path.display(), src.display());
            }
            if do_agy && has_legacy_antigravity_mcp(&home) {
                println!("Note: legacy 'memora' MCP entry found in ~/.gemini/config/mcp_config.json (disable it to avoid duplicate V1 tools).");
            }
            if dry_run {
                println!("Dry run — no files written.");
                return Ok(());
            }
            if !yes {
                print!("Apply these changes? [y/N]: ");
                io::stdout().flush()?;
                let mut ans = String::new();
                io::stdin().read_line(&mut ans)?;
                if !matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                    println!("Aborted — no files written.");
                    return Ok(());
                }
            }
            for p in pending {
                match apply_change(p)? {
                    Some(bak) => println!("Updated {} (backup: {})", p.path.display(), bak.display()),
                    None => println!("Created {}", p.path.display()),
                }
            }
            if needs_index {
                run_index_and_embed(&base, &db_path, vault, false, no_embed, None)?;
            }
        }
    }
    Ok(())
}
