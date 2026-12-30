use anyhow::{Context, Result, anyhow};
use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Path, PathBuf};

use crate::db::now_ms;

const CODEX_START: &str = "<!-- MEMORA:START -->";
const CODEX_END: &str = "<!-- MEMORA:END -->";

#[derive(Debug, Clone)]
pub struct PlannedChange {
    pub label: &'static str,
    pub path: PathBuf,
    pub before: Option<String>,
    pub after: String,
}

impl PlannedChange {
    pub fn is_noop(&self) -> bool {
        self.before.as_deref() == Some(self.after.as_str())
    }
}

pub fn strip_jsonc_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let (mut out, mut i, mut in_str, mut escaped) = (String::with_capacity(src.len()), 0usize, false, false);
    while i < bytes.len() {
        let ch = src[i..].chars().next().unwrap();
        if in_str {
            out.push(ch);
            if escaped { escaped = false; }
            else if ch == '\\' { escaped = true; }
            else if ch == '"' { in_str = false; }
            i += ch.len_utf8();
        } else if ch == '"' {
            in_str = true;
            out.push(ch);
            i += 1;
        } else if src[i..].starts_with("//") {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
        } else if src[i..].starts_with("/*") {
            i += 2;
            while i < bytes.len() && !src[i..].starts_with("*/") { i += 1; }
            if i < bytes.len() { i += 2; }
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn quote_exe(exe: &Path) -> String {
    format!("\"{}\"", exe.to_string_lossy().replace('"', "\\\""))
}

fn upsert_claude_hook(hooks: &mut Map<String, Value>, event: &str, cmd: &str, marker: &str) {
    let arr = hooks.entry(event.to_string()).or_insert_with(|| json!([]));
    if !arr.is_array() { *arr = json!([]); }
    let list = arr.as_array_mut().unwrap();
    for entry in list.iter_mut() {
        if let Some(inner) = entry.get_mut("hooks").and_then(Value::as_array_mut) {
            for h in inner.iter_mut() {
                let matches = h.get("command").and_then(Value::as_str).is_some_and(|c| c.contains("memora") && c.contains(marker));
                if matches {
                    h["command"] = Value::String(cmd.to_string());
                    return;
                }
            }
        }
    }
    list.push(json!({ "hooks": [{ "type": "command", "command": cmd }] }));
}

pub fn plan_claude_settings(settings_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    let before = if settings_path.exists() { Some(fs::read_to_string(settings_path)?) } else { None };
    let mut root: Value = match &before {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&strip_jsonc_comments(raw))
            .with_context(|| format!("invalid JSON/JSONC in {}", settings_path.display()))?,
        _ => json!({}),
    };
    let obj = root.as_object_mut().ok_or_else(|| anyhow!("{} root must be a JSON object", settings_path.display()))?;
    let hooks = obj.entry("hooks").or_insert_with(|| json!({}));
    if !hooks.is_object() { *hooks = json!({}); }
    let hooks_map = hooks.as_object_mut().unwrap();
    let exe_q = quote_exe(exe_path);
    upsert_claude_hook(hooks_map, "SessionStart", &format!("{exe_q} index"), " index");
    upsert_claude_hook(hooks_map, "UserPromptSubmit", &format!("{exe_q} recall --from-hook --budget 400"), "recall --from-hook");
    let after = format!("{}\n", serde_json::to_string_pretty(&root)?);
    Ok(PlannedChange { label: "Claude Code hooks", path: settings_path.to_path_buf(), before, after })
}

fn memory_instructions(exe_path: &Path, source_name: &str) -> String {
    let exe_q = quote_exe(exe_path);
    format!(
        "## Persistent Memory (MEMORA)\n\
         - Recall relevant context before starting non-trivial tasks:\n\
           `{exe_q} recall \"<topic>\" --budget 400`\n\
         - Save durable decisions, fixes, and preferences:\n\
           `{exe_q} save \"<concise summary>\" --title \"<short title>\" --source {source_name}`\n\
         - Before switching AI apps, save a handoff:\n\
           `{exe_q} handoff save --goal \"<goal>\" --next \"<next>\" --source {source_name}`"
    )
}

fn plan_managed_markdown(path: &Path, exe_path: &Path, label: &'static str, source_name: &str) -> Result<PlannedChange> {
    let before = if path.exists() { Some(fs::read_to_string(path)?) } else { None };
    let block = format!("{CODEX_START}\n{}\n{CODEX_END}", memory_instructions(exe_path, source_name));
    let after = match &before {
        Some(existing) => {
            if let (Some(s), Some(e)) = (existing.find(CODEX_START), existing.find(CODEX_END)) && s < e {
                format!("{}{block}{}", &existing[..s], &existing[e + CODEX_END.len()..])
            } else if existing.trim().is_empty() {
                format!("{block}\n")
            } else {
                format!("{}\n\n{block}\n", existing.trim_end())
            }
        }
        None => format!("{block}\n"),
    };
    Ok(PlannedChange { label, path: path.to_path_buf(), before, after })
}

pub fn plan_codex_agents(agents_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(agents_path, exe_path, "Codex AGENTS.md", "codex")
}

pub fn plan_opencode_agents(agents_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(agents_path, exe_path, "OpenCode AGENTS.md", "opencode")
}

pub fn plan_shared_agents(agents_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(agents_path, exe_path, "Codex / OpenCode AGENTS.md", "agent")
}

pub fn plan_antigravity_rule(gemini_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(gemini_path, exe_path, "Antigravity GEMINI.md", "antigravity")
}

pub fn plan_gemini_rule(gemini_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(gemini_path, exe_path, "Gemini CLI GEMINI.md", "gemini")
}

pub fn plan_shared_gemini(gemini_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    plan_managed_markdown(gemini_path, exe_path, "Antigravity / Gemini CLI GEMINI.md", "gemini")
}

pub fn opencode_global_dir(home: &Path) -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".config"))
        .join("opencode")
}

fn has_executable(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else { return false };
    #[cfg(windows)]
    let exts: Vec<String> = std::env::var("PATHEXT")
        .unwrap_or_else(|_| ".EXE;.CMD;.BAT".into())
        .split(';').filter(|e| !e.is_empty()).map(str::to_string).collect();
    for dir in std::env::split_paths(&path_var) {
        if dir.join(name).is_file() { return true; }
        #[cfg(windows)]
        if exts.iter().any(|ext| dir.join(format!("{name}{ext}")).is_file()) { return true; }
    }
    false
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct DetectedApps {
    pub claude_code: bool,
    pub claude_desktop: bool,
    pub codex: bool,
    pub antigravity: bool,
    pub gemini_cli: bool,
    pub opencode: bool,
    pub cursor_workspace: bool,
    pub cursor_global_hint: bool,
}

impl DetectedApps {
    pub fn any_target(&self) -> bool {
        self.claude_code || self.claude_desktop || self.codex || self.antigravity
            || self.gemini_cli || self.opencode || self.cursor_workspace
    }
    pub fn names(&self) -> Vec<&'static str> {
        [
            (self.claude_code, "Claude Code"), (self.claude_desktop, "Claude Desktop"),
            (self.codex, "Codex"), (self.antigravity, "Antigravity"),
            (self.gemini_cli, "Gemini CLI"), (self.opencode, "OpenCode"),
            (self.cursor_workspace, "Cursor"),
        ].into_iter().filter_map(|(on, n)| on.then_some(n)).collect()
    }
}

pub fn detect_installed_apps(
    home: &Path, cwd: &Path, project: Option<&Path>, desktop_paths: &[PathBuf], check_path: bool,
) -> DetectedApps {
    let cursor_workspace = project.is_some_and(|d| d.join(".cursor").is_dir())
        || (project.is_none() && cwd.join(".cursor").is_dir());
    DetectedApps {
        claude_code: home.join(".claude").is_dir() || (check_path && has_executable("claude")),
        claude_desktop: project.is_none() && desktop_paths.iter().any(|p| p.parent().is_some_and(Path::is_dir)),
        codex: home.join(".codex").is_dir() || (check_path && has_executable("codex")),
        antigravity: home.join(".gemini/antigravity").is_dir() || home.join(".gemini/config").is_dir(),
        gemini_cli: home.join(".gemini/GEMINI.md").is_file() || home.join(".gemini/settings.json").is_file()
            || home.join(".gemini/oauth_creds.json").is_file() || (check_path && has_executable("gemini")),
        opencode: opencode_global_dir(home).is_dir() || (check_path && has_executable("opencode")),
        cursor_workspace,
        cursor_global_hint: !cursor_workspace && (home.join(".cursor").is_dir() || (check_path && has_executable("cursor"))),
    }
}

pub fn has_legacy_antigravity_mcp(home: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(home.join(".gemini/config/mcp_config.json")) else { return false };
    serde_json::from_str::<Value>(&strip_jsonc_comments(&raw))
        .ok().and_then(|v| v.get("mcpServers")?.get("memora").cloned()).is_some()
}

pub fn claude_desktop_config_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(cfg) = dirs::config_dir() {
        paths.push(cfg.join("Claude/claude_desktop_config.json"));
    }
    #[cfg(windows)]
    if let Some(local) = dirs::data_local_dir()
        && let Ok(entries) = fs::read_dir(local.join("Packages"))
    {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("Claude_") {
                let roaming = entry.path().join("LocalCache/Roaming/Claude");
                if roaming.is_dir() {
                    let cand = roaming.join("claude_desktop_config.json");
                    if !paths.contains(&cand) { paths.push(cand); }
                }
            }
        }
    }
    paths
}

pub fn plan_claude_desktop(config_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    let before = if config_path.exists() { Some(fs::read_to_string(config_path)?) } else { None };
    let mut root: Value = match &before {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&strip_jsonc_comments(raw))
            .with_context(|| format!("invalid JSON/JSONC in {}", config_path.display()))?,
        _ => json!({}),
    };
    let obj = root.as_object_mut().ok_or_else(|| anyhow!("{} root must be a JSON object", config_path.display()))?;
    let servers = obj.entry("mcpServers").or_insert_with(|| json!({}));
    if !servers.is_object() { *servers = json!({}); }
    servers.as_object_mut().unwrap().insert(
        "memora".into(),
        json!({ "command": exe_path.to_string_lossy(), "args": ["mcp"] }),
    );
    let after = format!("{}\n", serde_json::to_string_pretty(&root)?);
    Ok(PlannedChange { label: "Claude Desktop MCP", path: config_path.to_path_buf(), before, after })
}

pub fn plan_cursor_rule(rule_path: &Path, exe_path: &Path) -> Result<PlannedChange> {
    let before = if rule_path.exists() { Some(fs::read_to_string(rule_path)?) } else { None };
    let after = format!(
        "---\ndescription: Persistent local memory via MEMORA\nalwaysApply: true\n---\n\n{}\n",
        memory_instructions(exe_path, "cursor")
    );
    Ok(PlannedChange { label: "Cursor rule", path: rule_path.to_path_buf(), before, after })
}

pub fn format_diff_preview(change: &PlannedChange) -> String {
    let action = if change.before.is_none() { "create" } else { "update" };
    let mut out = format!("=== {} ({action}): {} ===\n", change.label, change.path.display());
    if let Some(old) = &change.before {
        let new_lines: Vec<&str> = change.after.lines().collect();
        for line in old.lines().filter(|l| !new_lines.contains(l)).take(20) {
            out.push_str(&format!("- {line}\n"));
        }
        let old_lines: Vec<&str> = old.lines().collect();
        for line in new_lines.into_iter().filter(|l| !old_lines.contains(l)).take(30) {
            out.push_str(&format!("+ {line}\n"));
        }
    } else {
        for line in change.after.lines().take(30) {
            out.push_str(&format!("+ {line}\n"));
        }
    }
    out
}

pub fn apply_change(change: &PlannedChange) -> Result<Option<PathBuf>> {
    if change.is_noop() {
        return Ok(None);
    }
    if let Some(parent) = change.path.parent() && !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }
    let backup = if change.path.exists() {
        let name = change.path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
        let bak = change.path.with_file_name(format!("{name}.{}.bak", now_ms()));
        fs::copy(&change.path, &bak)?;
        Some(bak)
    } else {
        None
    };
    fs::write(&change.path, change.after.as_bytes())?;
    Ok(backup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn jsonc_stripper_preserves_urls_and_escapes() {
        let raw = "{\n  // line comment\n  \"url\": \"https://x.io/*not*/\", /* block */\n  \"q\": \"a\\\"b\"\n}";
        let v: Value = serde_json::from_str(&strip_jsonc_comments(raw)).unwrap();
        assert_eq!(v["url"], "https://x.io/*not*/");
        assert_eq!(v["q"], "a\"b");
    }

    #[test]
    fn claude_setup_merges_backs_up_and_is_idempotent() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("settings.json");
        fs::write(&path, "// keep me\n{\"theme\":\"dark\",\"hooks\":{\"Stop\":[{\"hooks\":[{\"type\":\"command\",\"command\":\"echo hi\"}]}]}}").unwrap();
        let exe = Path::new(r"C:\bin\memora.exe");
        let c1 = plan_claude_settings(&path, exe).unwrap();
        assert!(!c1.is_noop());
        let bak = apply_change(&c1).unwrap().unwrap();
        assert!(bak.exists());
        let v: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["theme"], "dark");
        assert_eq!(v["hooks"]["Stop"][0]["hooks"][0]["command"], "echo hi");
        assert_eq!(v["hooks"]["UserPromptSubmit"].as_array().unwrap().len(), 1);
        assert!(plan_claude_settings(&path, exe).unwrap().is_noop());
    }

    #[test]
    fn codex_and_cursor_are_preserved_and_idempotent() {
        let dir = tempdir().unwrap();
        let agents = dir.path().join("AGENTS.md");
        fs::write(&agents, "# My Repo\nAlways run tests.\n").unwrap();
        let exe = Path::new("/usr/local/bin/memora");
        let c1 = plan_codex_agents(&agents, exe).unwrap();
        apply_change(&c1).unwrap();
        let text = fs::read_to_string(&agents).unwrap();
        assert!(text.contains("Always run tests.") && text.contains(CODEX_START) && text.contains("--source codex"));
        assert!(plan_codex_agents(&agents, exe).unwrap().is_noop());

        let rule = dir.path().join(".cursor/rules/memora.mdc");
        let r1 = plan_cursor_rule(&rule, exe).unwrap();
        apply_change(&r1).unwrap();
        assert!(fs::read_to_string(&rule).unwrap().contains("alwaysApply: true"));
        assert!(plan_cursor_rule(&rule, exe).unwrap().is_noop());

        let gemini = dir.path().join("GEMINI.md");
        fs::write(&gemini, "# Global Rules\nKeep diffs small.\n").unwrap();
        let g1 = plan_antigravity_rule(&gemini, exe).unwrap();
        apply_change(&g1).unwrap();
        let gt = fs::read_to_string(&gemini).unwrap();
        assert!(gt.contains("Keep diffs small.") && gt.contains("--source antigravity"));
        assert!(plan_antigravity_rule(&gemini, exe).unwrap().is_noop());

        let oc = dir.path().join("opencode/AGENTS.md");
        let o1 = plan_opencode_agents(&oc, exe).unwrap();
        apply_change(&o1).unwrap();
        assert!(fs::read_to_string(&oc).unwrap().contains("--source opencode"));
        assert!(plan_opencode_agents(&oc, exe).unwrap().is_noop());

        let gcli = dir.path().join("gcli/GEMINI.md");
        apply_change(&plan_gemini_rule(&gcli, exe).unwrap()).unwrap();
        assert!(fs::read_to_string(&gcli).unwrap().contains("--source gemini"));
        assert!(plan_gemini_rule(&gcli, exe).unwrap().is_noop());

        let cd = dir.path().join("claude_desktop_config.json");
        fs::write(&cd, r#"{"mcpServers":{"other":{"command":"x"},"memora":{"command":"old\\memora-server.exe","cwd":"C:\\old","env":{"A":"1"}}},"preferences":{}}"#).unwrap();
        let cd_plan = plan_claude_desktop(&cd, Path::new(r"C:\bin\memora.exe")).unwrap();
        apply_change(&cd_plan).unwrap();
        let v: Value = serde_json::from_str(&fs::read_to_string(&cd).unwrap()).unwrap();
        assert_eq!(v["mcpServers"]["memora"], json!({"command": r"C:\bin\memora.exe", "args": ["mcp"]}));
        assert!(v["mcpServers"]["memora"].get("cwd").is_none() && v["mcpServers"]["other"]["command"] == "x");
        assert!(plan_claude_desktop(&cd, Path::new(r"C:\bin\memora.exe")).unwrap().is_noop());
    }

    #[test]
    fn detect_apps_avoids_gemini_desktop_and_cursor_false_positives() {
        let dir = tempdir().unwrap();
        let (home, cwd) = (dir.path().join("home"), dir.path().join("cwd"));
        fs::create_dir_all(home.join(".gemini/antigravity")).unwrap();
        fs::create_dir_all(home.join(".gemini/config")).unwrap();
        fs::create_dir_all(home.join(".claude")).unwrap();
        fs::create_dir_all(home.join(".cursor")).unwrap();
        fs::create_dir_all(&cwd).unwrap();
        let d = detect_installed_apps(&home, &cwd, None, &[dir.path().join("missing/claude_desktop_config.json")], false);
        assert!(d.antigravity && !d.gemini_cli && d.claude_code && !d.claude_desktop);
        assert!(!d.cursor_workspace && d.cursor_global_hint);
    }
}
