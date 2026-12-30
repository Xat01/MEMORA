use anyhow::Result;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

use crate::db::Store;
use crate::embedder::{DEFAULT_MODEL_ID, MmapEmbedder, resolve_or_download_model};
use crate::handoff::detect_git_context;
use crate::setup::{has_legacy_antigravity_mcp, opencode_global_dir, strip_jsonc_comments};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level { Ok, Warn, Info }

impl Level {
    fn tag(self) -> &'static str { match self { Self::Ok => "ok", Self::Warn => "warn", Self::Info => "info" } }
}

#[derive(Debug, Clone)]
pub struct CheckItem { pub level: Level, pub label: String, pub detail: String }

#[derive(Debug, Clone)]
pub struct DoctorReport { pub items: Vec<CheckItem>, pub warnings: usize }

impl DoctorReport {
    fn push(&mut self, level: Level, label: impl Into<String>, detail: impl Into<String>) {
        if level == Level::Warn { self.warnings += 1; }
        self.items.push(CheckItem { level, label: label.into(), detail: detail.into() });
    }
}

fn on_path(name: &str) -> bool {
    let Some(pv) = std::env::var_os("PATH") else { return false };
    #[cfg(windows)]
    let exts: Vec<String> = std::env::var("PATHEXT").unwrap_or_else(|_| ".EXE;.CMD;.BAT".into())
        .split(';').filter(|e| !e.is_empty()).map(str::to_string).collect();
    for dir in std::env::split_paths(&pv) {
        if dir.join(name).is_file() { return true; }
        #[cfg(windows)]
        if exts.iter().any(|e| dir.join(format!("{name}{e}")).is_file()) { return true; }
    }
    false
}

fn extract_leading_exe(cmd: &str) -> Option<String> {
    let s = cmd.trim();
    if let Some(rest) = s.strip_prefix('"') {
        return rest.split('"').next().map(|p| p.replace("\\\"", "\""));
    }
    s.split_whitespace().next().map(String::from)
}

fn extract_md_exe(text: &str) -> Option<String> {
    if !text.contains("MEMORA:START") && !text.contains("Persistent Memory (MEMORA)") { return None; }
    for line in text.lines() {
        let t = line.trim();
        if let Some(inner) = t.strip_prefix('`').and_then(|s| s.strip_suffix('`')) && inner.contains(" recall") {
            return extract_leading_exe(inner);
        }
    }
    Some(String::new())
}

fn extract_claude_hook_exe(text: &str) -> Option<String> {
    let v: Value = serde_json::from_str(&strip_jsonc_comments(text)).ok()?;
    let list = v.get("hooks")?.get("UserPromptSubmit")?.as_array()?;
    for entry in list {
        if let Some(inner) = entry.get("hooks").and_then(Value::as_array) {
            for h in inner {
                if let Some(cmd) = h.get("command").and_then(Value::as_str).filter(|c| c.contains("memora") && c.contains("recall --from-hook")) {
                    return extract_leading_exe(cmd);
                }
            }
        }
    }
    None
}

fn extract_desktop_exe(text: &str) -> Option<String> {
    let v: Value = serde_json::from_str(&strip_jsonc_comments(text)).ok()?;
    let cmd = v.get("mcpServers")?.get("memora")?.get("command")?.as_str()?;
    Some(cmd.to_string())
}

fn check_wired(report: &mut DoctorReport, name: &str, path: &Path, extract: fn(&str) -> Option<String>) {
    let Ok(raw) = fs::read_to_string(path) else {
        report.push(Level::Info, name, format!("not wired ({})", path.display()));
        return;
    };
    match extract(&raw) {
        None => report.push(Level::Info, name, format!("not wired ({})", path.display())),
        Some(exe) if exe.is_empty() => report.push(Level::Ok, name, format!("wired ({})", path.display())),
        Some(exe) if Path::new(&exe).exists() || (!exe.contains(['/', '\\']) && on_path(&exe)) => {
            report.push(Level::Ok, name, format!("wired -> {exe}"));
        }
        Some(exe) => report.push(Level::Warn, name, format!("stale path '{exe}' does not exist — re-run memora setup ({})", path.display())),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_doctor(
    base: &Path, db_path: &Path, model_dir: Option<&Path>, home: &Path,
    cwd: &Path, project: Option<&Path>, desktop_paths: &[PathBuf], exe_path: &Path,
) -> DoctorReport {
    let mut r = DoctorReport { items: Vec::new(), warnings: 0 };
    let path_note = if on_path("memora") { "on PATH" } else { "not on PATH" };
    r.push(Level::Ok, "Binary", format!("memora {} ({}, {path_note})", env!("CARGO_PKG_VERSION"), exe_path.display()));

    let mut store_opt = None;
    if db_path.exists() {
        match Store::open_readonly(db_path) {
            Ok(store) => {
                let qc = store.quick_check().unwrap_or_else(|e| format!("error: {e}"));
                let bytes = fs::metadata(db_path).map(|m| m.len()).unwrap_or(0);
                let st = store.stats();
                let mut ok = qc == "ok";
                let detail = match &st {
                    Ok(s) => {
                        if s.pending_vectors > 0 { ok = false; }
                        format!("check={qc}, {:.2} MB, {} files, {} chunks, {} pending vecs", bytes as f64 / 1_048_576.0, s.files, s.chunks, s.pending_vectors)
                    }
                    Err(e) => { ok = false; format!("check={qc}, stats error: {e}") }
                };
                r.push(if ok { Level::Ok } else { Level::Warn }, "Database", detail);
                if let Ok(Some(v)) = store.get_meta("vault_dir") {
                    let lvl = if Path::new(&v).is_dir() { Level::Ok } else { Level::Warn };
                    let suffix = if lvl == Level::Ok { "" } else { " (missing!)" };
                    r.push(lvl, "Vault", format!("{v}{suffix}"));
                }
                store_opt = Some(store);
            }
            Err(e) => r.push(Level::Warn, "Database", format!("cannot open {}: {e}", db_path.display())),
        }
    } else {
        r.push(Level::Warn, "Database", format!("missing ({}) — run memora setup or memora index", db_path.display()));
    }

    let emb_res = match model_dir {
        Some(p) => MmapEmbedder::load_from_dir(p),
        None => resolve_or_download_model(&base.join("models"), false).and_then(|d| MmapEmbedder::load_from_dir(&d)),
    };
    match emb_res {
        Ok(e) => r.push(Level::Ok, "Embeddings", format!("{DEFAULT_MODEL_ID} ({}d, offline ready)", e.dim())),
        Err(_) => r.push(Level::Warn, "Embeddings", "not cached yet — BM25-only until first online memora index"),
    }

    let pdir = project;
    let claude_p = pdir.map_or_else(|| home.join(".claude/settings.json"), |d| d.join(".claude/settings.json"));
    let codex_p = pdir.map_or_else(|| home.join(".codex/AGENTS.md"), |d| d.join("AGENTS.md"));
    let oc_p = pdir.map_or_else(|| opencode_global_dir(home).join("AGENTS.md"), |d| d.join("AGENTS.md"));
    let agy_p = pdir.map_or_else(|| home.join(".gemini/config/GEMINI.md"), |d| d.join("GEMINI.md"));
    let gem_p = pdir.map_or_else(|| home.join(".gemini/GEMINI.md"), |d| d.join("GEMINI.md"));
    let cur_p = pdir.unwrap_or(cwd).join(".cursor/rules/memora.mdc");
    check_wired(&mut r, "Claude Code", &claude_p, extract_claude_hook_exe);
    for p in desktop_paths { check_wired(&mut r, "Claude Desktop", p, extract_desktop_exe); }
    check_wired(&mut r, "Codex", &codex_p, extract_md_exe);
    check_wired(&mut r, "OpenCode", &oc_p, extract_md_exe);
    check_wired(&mut r, "Antigravity", &agy_p, extract_md_exe);
    check_wired(&mut r, "Gemini CLI", &gem_p, extract_md_exe);
    check_wired(&mut r, "Cursor", &cur_p, extract_md_exe);
    if has_legacy_antigravity_mcp(home) {
        r.push(Level::Warn, "Legacy V1 MCP", "found 'memora' in ~/.gemini/config/mcp_config.json (disable to avoid duplicate V1 tools)");
    }

    if let Some(g) = detect_git_context(cwd) {
        let ho = store_opt.as_ref().and_then(|s| s.latest_handoff_for_repo(Some(&g.repo_slug)).ok().flatten());
        let ho_str = ho.map_or_else(|| "no handoff yet".into(), |(p, _, _)| format!("latest handoff: {p}"));
        r.push(Level::Ok, "Git Repo", format!("{} ({} @ {}, {ho_str})", g.repo, g.branch, g.head));
    }
    r
}

pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = format!("MEMORA Doctor ({} warning{})\n", report.warnings, if report.warnings == 1 { "" } else { "s" });
    for it in &report.items {
        out.push_str(&format!("[{:>4}] {:<15} {}\n", it.level.tag(), it.label, it.detail));
    }
    out
}

pub fn format_doctor_json(report: &DoctorReport) -> Result<String> {
    let checks: Vec<Value> = report.items.iter()
        .map(|i| json!({"level": i.level.tag(), "label": i.label, "detail": i.detail})).collect();
    Ok(serde_json::to_string_pretty(&json!({"warnings": report.warnings, "checks": checks}))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::tests::write_tiny_model;
    use crate::indexer::backfill_embeddings;
    use crate::save::save_note;
    use crate::setup::{apply_change, plan_antigravity_rule, plan_claude_desktop};
    use tempfile::tempdir;

    #[test]
    fn doctor_reports_clean_health_and_detects_stale_paths_and_legacy_mcp() {
        let dir = tempdir().unwrap();
        let (home, base, mdir) = (dir.path().join("home"), dir.path().join("base"), dir.path().join("model"));
        fs::create_dir_all(&mdir).unwrap();
        write_tiny_model(&mdir);
        let exe = dir.path().join("memora.exe");
        fs::write(&exe, b"bin").unwrap();
        let db = base.join("memora.db");
        let mut store = Store::open(&db).unwrap();
        save_note(&mut store, &base.join("notes"), "hello rust", Some("T"), &[], Some("test"), None).unwrap();
        backfill_embeddings(&mut store, &MmapEmbedder::load_from_dir(&mdir).unwrap()).unwrap();

        let desktop = home.join("Claude/claude_desktop_config.json");
        apply_change(&plan_antigravity_rule(&home.join(".gemini/config/GEMINI.md"), &exe).unwrap()).unwrap();
        apply_change(&plan_claude_desktop(&desktop, &exe).unwrap()).unwrap();
        let ok_rep = run_doctor(&base, &db, Some(&mdir), &home, dir.path(), None, std::slice::from_ref(&desktop), &exe);
        assert_eq!(ok_rep.warnings, 0, "{}", format_doctor_report(&ok_rep));

        let missing = dir.path().join("gone/memora.exe");
        apply_change(&plan_claude_desktop(&desktop, &missing).unwrap()).unwrap();
        let legacy = home.join(".gemini/config/mcp_config.json");
        fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        fs::write(&legacy, r#"{"mcpServers":{"memora":{"command":"old"}}}"#).unwrap();
        let warn_rep = run_doctor(&base, &db, Some(&mdir), &home, dir.path(), None, &[desktop], &exe);
        assert!(warn_rep.warnings >= 2);
        let txt = format_doctor_report(&warn_rep);
        assert!(txt.contains("stale path") && txt.contains("Legacy V1 MCP"));
        assert!(format_doctor_json(&warn_rep).unwrap().contains("\"warnings\""));
    }
}
