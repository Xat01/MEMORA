use sha2::{Digest, Sha256};
use std::path::Path;

pub const DEFAULT_MAX_CHARS: usize = 1800;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub id: String,
    pub chunk_index: usize,
    pub heading_path: String,
    pub content: String,
    pub token_count: usize,
    pub chunk_hash: String,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn strip_frontmatter(raw: &str) -> &str {
    let Some(rest) = raw.strip_prefix("---\r\n").or_else(|| raw.strip_prefix("---\n")) else {
        return raw;
    };
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "---" || trimmed == "..." {
            return &rest[offset..];
        }
    }
    raw
}

fn fence_marker(line: &str) -> Option<(char, usize)> {
    let s = line.trim_start();
    let ch = s.chars().next().filter(|&c| c == '`' || c == '~')?;
    let len = s.chars().take_while(|&c| c == ch).count();
    (len >= 3).then_some((ch, len))
}

fn parse_heading(line: &str) -> Option<(usize, &str)> {
    let level = line.bytes().take_while(|&b| b == b'#').count();
    let rest = (1..=6).contains(&level).then(|| &line[level..])?;
    (rest.is_empty() || rest.starts_with([' ', '\t'])).then(|| (level, rest.trim()))
}

fn split_utf8_chunks(text: &str, max_chars: usize) -> Vec<&str> {
    if text.chars().count() <= max_chars {
        return vec![text];
    }
    let (mut parts, mut start) = (Vec::new(), 0);
    while start < text.len() {
        let slice = &text[start..];
        if slice.chars().count() <= max_chars {
            if !slice.trim().is_empty() { parts.push(slice.trim()); }
            break;
        }
        let mut end = slice.char_indices().nth(max_chars).map_or(slice.len(), |(i, _)| i);
        if let Some(ws) = slice[..end].rfind(char::is_whitespace).filter(|&i| i > end / 2) {
            end = ws;
        }
        if !slice[..end].trim().is_empty() { parts.push(slice[..end].trim()); }
        start += end;
        while let Some(c) = text[start..].chars().next().filter(|c| c.is_whitespace()) {
            start += c.len_utf8();
        }
    }
    parts
}

fn push_chunk(file_path: &str, heading: &str, content: &str, out: &mut Vec<Chunk>) {
    let chunk_index = out.len();
    let id = sha256_hex(format!("{file_path}\0{chunk_index}").as_bytes())[..16].to_string();
    out.push(Chunk {
        id, chunk_index, heading_path: heading.to_string(), content: content.to_string(),
        token_count: content.len().div_ceil(4).max(1), chunk_hash: sha256_hex(content.as_bytes()),
    });
}

fn flush_section(file_path: &str, heading: &str, body: &str, max_chars: usize, out: &mut Vec<Chunk>) {
    let mut buf = String::new();
    for para in body.trim().split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        for piece in split_utf8_chunks(para, max_chars) {
            if !buf.is_empty() && buf.chars().count() + piece.chars().count() + 2 > max_chars {
                push_chunk(file_path, heading, buf.trim(), out);
                buf.clear();
            }
            if !buf.is_empty() { buf.push_str("\n\n"); }
            buf.push_str(piece);
        }
    }
    if !buf.trim().is_empty() { push_chunk(file_path, heading, buf.trim(), out); }
}

pub fn chunk_markdown(file_path: &str, raw: &str, max_chars: usize) -> Vec<Chunk> {
    let body = strip_frontmatter(raw);
    let fallback = Path::new(file_path).file_stem().and_then(|s| s.to_str()).unwrap_or(file_path);
    let (mut headings, mut cur_heading, mut cur_body) = (Vec::<(usize, String)>::new(), fallback.to_string(), String::new());
    let (mut fence, mut chunks) = (None::<(char, usize)>, Vec::new());

    for line in body.lines() {
        if let Some((fch, flen)) = fence {
            cur_body.push_str(line);
            cur_body.push('\n');
            if fence_marker(line).is_some_and(|(c, l)| c == fch && l >= flen) && line.trim().chars().all(|x| x == fch) {
                fence = None;
            }
        } else if let Some(marker) = fence_marker(line) {
            fence = Some(marker);
            cur_body.push_str(line);
            cur_body.push('\n');
        } else if let Some((lvl, title)) = parse_heading(line) {
            flush_section(file_path, &cur_heading, &cur_body, max_chars, &mut chunks);
            cur_body.clear();
            while headings.last().is_some_and(|(l, _)| *l >= lvl) { headings.pop(); }
            if !title.is_empty() { headings.push((lvl, title.to_string())); }
            cur_heading = if headings.is_empty() {
                fallback.to_string()
            } else {
                headings.iter().map(|(_, t)| t.as_str()).collect::<Vec<_>>().join("::")
            };
        } else {
            cur_body.push_str(line);
            cur_body.push('\n');
        }
    }
    flush_section(file_path, &cur_heading, &cur_body, max_chars, &mut chunks);
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_crlf_frontmatter_and_ignores_code_headings() {
        let md = "---\r\ntitle: Test\r\n---\r\n# Main\r\nintro\r\n```bash\r\n# not a heading\r\necho hi\r\n```\r\n## Sub\r\nbody\r\n";
        let chunks = chunk_markdown("dir/note.md", md, 500);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading_path, "Main");
        assert!(chunks[0].content.contains("# not a heading") && !chunks[0].content.contains("title: Test"));
        assert_eq!(chunks[1].heading_path, "Main::Sub");
    }

    #[test]
    fn splits_multibyte_utf8_safely() {
        let chunks = chunk_markdown("u.md", &"مرحبا🚀日本語 ".repeat(60), 80);
        assert!(chunks.len() > 2 && chunks.iter().all(|c| c.content.chars().count() <= 80 && !c.content.is_empty()));
    }
}
