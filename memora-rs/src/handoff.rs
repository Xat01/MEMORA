use anyhow::{Result, anyhow};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::chunker::{DEFAULT_MAX_CHARS, chunk_markdown, sha256_hex};
use crate::db::{FileMeta, Store, now_ms};
use crate::embedder::{MmapEmbedder, format_chunk_for_embedding};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitContext {
    pub repo: String,
    pub repo_slug: String,
    pub branch: String,
    pub head: String,
    pub dirty_files: Vec<String>,
    pub dirty_total: usize,
}

pub struct HandoffInput<'a> {
    pub goal: &'a str, pub next_step: &'a str, pub decisions: Option<&'a str>,
    pub blockers: Option<&'a str>, pub source: &'a str, pub repo_override: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct HandoffResult {
    pub file_path: PathBuf, pub rel_path: String, pub repo: String,
    pub branch: String, pub head: String, pub chunks: usize, pub embedded: usize,
}

pub fn repo_slug(name: &str) -> String {
    let (mut slug, mut prev_dash) = (String::new(), false);
    for ch in name.chars().take(64) {
        if ch.is_ascii_alphanumeric() { slug.push(ch.to_ascii_lowercase()); prev_dash = false; }
        else if !prev_dash && !slug.is_empty() { slug.push('-'); prev_dash = true; }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() { "workspace".into() } else { trimmed.into() }
}

fn git_output(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8(out.stdout).ok()).flatten()
        .map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

pub fn detect_git_context(dir: &Path) -> Option<GitContext> {
    let top = git_output(dir, &["rev-parse", "--show-toplevel"])?;
    let repo = Path::new(&top).file_name()?.to_string_lossy().into_owned();
    let branch = git_output(dir, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_else(|| "detached".into());
    let head = git_output(dir, &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unborn".into());
    let (mut dirty_files, mut dirty_total) = (Vec::new(), 0usize);
    if let Some(out) = Command::new("git").arg("-C").arg(dir).args(["status", "--porcelain"]).output().ok().filter(|o| o.status.success()) {
        for line in String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.len() >= 4) {
            dirty_total += 1;
            if dirty_files.len() < 20 {
                let raw = line[3..].trim();
                dirty_files.push(raw.split(" -> ").last().unwrap_or(raw).trim().to_string());
            }
        }
    }
    Some(GitContext { repo_slug: repo_slug(&repo), repo, branch, head, dirty_files, dirty_total })
}

fn yaml_quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace(['\n', '\r'], " "))
}

pub fn save_handoff(
    store: &mut Store, notes_dir: &Path, cwd: &Path, input: &HandoffInput<'_>, embedder: Option<&MmapEmbedder>,
) -> Result<HandoffResult> {
    let (goal, next_step) = (input.goal.trim(), input.next_step.trim());
    if goal.is_empty() { return Err(anyhow!("handoff goal cannot be empty")); }
    if next_step.is_empty() { return Err(anyhow!("handoff next step cannot be empty")); }
    let src = if input.source.trim().is_empty() { "manual" } else { input.source.trim() };
    let mut ctx = detect_git_context(cwd).unwrap_or_else(|| {
        let fb = cwd.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "workspace".into());
        GitContext { repo_slug: repo_slug(&fb), repo: fb, branch: "none".into(), head: "none".into(), dirty_files: Vec::new(), dirty_total: 0 }
    });
    if let Some(ov) = input.repo_override.map(str::trim).filter(|s| !s.is_empty()) {
        ctx.repo = ov.to_string();
        ctx.repo_slug = repo_slug(ov);
    }
    let ts = now_ms();
    let dir = notes_dir.join("captured").join("handoffs").join(&ctx.repo_slug);
    fs::create_dir_all(&dir)?;
    let (rel_path, full_path) = (format!("captured/handoffs/{}/{ts}-handoff.md", ctx.repo_slug), dir.join(format!("{ts}-handoff.md")));
    let mut md = format!(
        "---\ntype: \"handoff\"\nrepo: {}\nbranch: {}\nhead: {}\nsource: {}\ncreated_at: {ts}\n---\n\n# Handoff: {} ({} @ {})\n\n## Goal\n\n{goal}\n",
        yaml_quote(&ctx.repo), yaml_quote(&ctx.branch), yaml_quote(&ctx.head), yaml_quote(src),
        ctx.repo.replace(['\n', '\r'], " "), ctx.branch.replace(['\n', '\r'], " "), ctx.head.replace(['\n', '\r'], " ")
    );
    if let Some(d) = input.decisions.map(str::trim).filter(|s| !s.is_empty()) { md.push_str(&format!("\n## Decisions\n\n{d}\n")); }
    if let Some(b) = input.blockers.map(str::trim).filter(|s| !s.is_empty()) { md.push_str(&format!("\n## Blockers\n\n{b}\n")); }
    md.push_str(&format!("\n## Next Step\n\n{next_step}\n"));
    if !ctx.dirty_files.is_empty() {
        md.push_str("\n## Dirty Files\n\n");
        for f in &ctx.dirty_files { md.push_str(&format!("- `{f}`\n")); }
        if ctx.dirty_total > ctx.dirty_files.len() { md.push_str(&format!("- (+{} more)\n", ctx.dirty_total - ctx.dirty_files.len())); }
    }
    fs::write(&full_path, md.as_bytes())?;
    let chunks = chunk_markdown(&rel_path, &md, DEFAULT_MAX_CHARS);
    store.replace_file_chunks(&FileMeta { path: rel_path.clone(), mtime_ms: ts, size: md.len() as i64, content_hash: sha256_hex(md.as_bytes()) }, &chunks)?;
    let embedded = match embedder {
        Some(emb) => {
            let items: Vec<_> = chunks.iter().map(|c| (c.id.clone(), emb.encode_bytes(&format_chunk_for_embedding(&rel_path, &c.heading_path, &c.content)))).collect();
            store.save_vectors(&items)?
        }
        None => 0,
    };
    Ok(HandoffResult { file_path: full_path, rel_path, repo: ctx.repo, branch: ctx.branch, head: ctx.head, chunks: chunks.len(), embedded })
}

pub fn format_handoff_show(path: &str, heading: &str, content: &str, budget_tokens: usize) -> String {
    let header = format!("[MEMORA | handoff | {path}]\n{heading}\n");
    let avail = budget_tokens.saturating_mul(4).max(80).saturating_sub(header.chars().count());
    let body = match content.char_indices().nth(avail) {
        Some((idx, _)) => format!("{}...", content[..idx].trim_end()),
        None => content.to_string(),
    };
    format!("{header}{body}\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::index_vault;
    use tempfile::tempdir;

    #[test]
    fn detect_git_context_in_real_temp_repo() {
        let dir = tempdir().unwrap();
        let plain = dir.path().join("plain");
        fs::create_dir_all(&plain).unwrap();
        assert!(detect_git_context(&plain).is_none());
        let repo = dir.path().join("My_App");
        fs::create_dir_all(&repo).unwrap();
        let git = |args: &[&str]| assert!(Command::new("git").arg("-C").arg(&repo).args(args).status().unwrap().success());
        git(&["init", "-b", "main"]);
        git(&["config", "user.email", "t@t.local"]);
        git(&["config", "user.name", "Test"]);
        fs::write(repo.join("a.txt"), "one").unwrap();
        git(&["add", "a.txt"]);
        git(&["commit", "-m", "init"]);
        fs::write(repo.join("dirty.rs"), "fn main() {}").unwrap();
        let ctx = detect_git_context(&repo).unwrap();
        assert_eq!((ctx.repo.as_str(), ctx.repo_slug.as_str(), ctx.branch.as_str(), ctx.dirty_total), ("My_App", "my-app", "main", 1));
        assert!(ctx.head != "unborn" && ctx.dirty_files.contains(&"dirty.rs".to_string()));
    }

    #[test]
    fn save_and_show_handoff_round_trip() {
        let dir = tempdir().unwrap();
        let (notes, vault) = (dir.path().join("notes"), dir.path().join("vault"));
        fs::create_dir_all(&vault).unwrap();
        let mut store = Store::open(&dir.path().join("memora.db")).unwrap();
        let h1 = save_handoff(&mut store, &notes, dir.path(), &HandoffInput {
            goal: "First", next_step: "One", decisions: None, blockers: None, source: "opencode", repo_override: Some("MEMORA"),
        }, None).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let h2 = save_handoff(&mut store, &notes, dir.path(), &HandoffInput {
            goal: "Second", next_step: "Two", decisions: Some("Zero crates"), blockers: Some("None"), source: "antigravity", repo_override: Some("MEMORA"),
        }, None).unwrap();
        assert!(h1.rel_path != h2.rel_path && h2.rel_path.starts_with("captured/handoffs/memora/"));
        let latest = store.latest_handoff_for_repo(Some("memora")).unwrap().unwrap();
        assert_eq!(latest.0, h2.rel_path);
        let shown = format_handoff_show(&latest.0, &latest.1, &latest.2, 400);
        assert!(shown.contains("Second") && shown.contains("Zero crates") && shown.contains("None") && shown.contains("Two"), "{shown}");
        assert_eq!(index_vault(&mut store, &vault, Some(&notes.join("captured")), false).unwrap().deleted, 0);
    }
}
