//! The Rust port of `memora/ingestion/chunker.py`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![forbid(unsafe_code)]

use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Represents a chunk of text with metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextChunk {
    /// Chunk content
    pub text: String,
    /// Index within file
    pub chunk_index: i64,
    /// Hierarchical heading path (e.g., "H1::H2::H3")
    pub heading_path: String,
    /// Start character in original file
    pub start_char: i64,
    /// End character in original file
    pub end_char: i64,
    /// Estimated token count
    pub token_count: i64,
    /// Hash for change detection
    pub chunk_hash: String,
}

/// Markdown-aware text chunker.
///
/// Strategy:
/// 1. Split by Markdown headers (H1-H6) to preserve structure
/// 2. Within sections, split by paragraphs then sentences
/// 3. Preserve code blocks as atomic units
/// 4. Maintain configurable overlap for context continuity
#[derive(Debug, Clone)]
pub struct Chunker {
    chunk_size: usize,
    chunk_overlap: usize,
    header_pattern: Regex,
    code_block_pattern: Regex,
    paragraph_pattern: Regex,
    sentence_pattern: Regex,
}

impl Default for Chunker {
    fn default() -> Self {
        Self::new(512, 50)
    }
}

impl Chunker {
    /// Create a new Chunker with specified chunk size and overlap.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
        Self {
            chunk_size,
            chunk_overlap,
            header_pattern: Regex::new(r"(?m)^(#{1,6})\s+(.+)$").unwrap(),
            code_block_pattern: Regex::new(r"(?s)```[\s\S]*?```").unwrap(),
            paragraph_pattern: Regex::new(r"\n\s*\n").unwrap(),
            // NOTE: std `regex` crate has no lookbehind; emulate Python's
            // `(?<=[.!?])\s+` split by matching punctuation + whitespace and
            // keeping the punctuation via the capture group.
            sentence_pattern: Regex::new(r"([.!?])\s+").unwrap(),
        }
    }

    /// Chunk text into overlapping segments.
    pub fn chunk_text(&self, text: &str, file_path: &str) -> Vec<TextChunk> {
        if text.trim().is_empty() {
            return Vec::new();
        }

        // Step 1: Split by headers to get major sections
        let sections = self.split_by_headers(text);

        // Step 2: Chunk each section
        let mut all_chunks = Vec::new();
        let mut char_offset: i64 = 0;

        for (section_text, heading_path, section_start) in sections {
            let section_chunks = self.chunk_section(&section_text, &heading_path, char_offset + section_start as i64);
            all_chunks.extend(section_chunks);
            char_offset += section_text.len() as i64;
        }

        // Step 3: Apply overlap between adjacent chunks
        if self.chunk_overlap > 0 {
            all_chunks = self.apply_overlap(all_chunks, text);
        }

        // Step 4: Generate hashes and token counts
        for (i, chunk) in all_chunks.iter_mut().enumerate() {
            chunk.chunk_index = i as i64;
            chunk.token_count = self.estimate_tokens(&chunk.text) as i64;
            chunk.chunk_hash = self.compute_chunk_hash(&chunk.text, file_path, i);
        }

        all_chunks
    }

    /// Split text by Markdown headers.
    fn split_by_headers(&self, text: &str) -> Vec<(String, String, usize)> {
        let matches: Vec<_> = self.header_pattern.find_iter(text).collect();

        if matches.is_empty() {
            return vec![(text.to_string(), String::new(), 0)];
        }

        let mut sections = Vec::new();
        let mut heading_stack: Vec<(usize, String)> = Vec::new();

        for (i, m) in matches.iter().enumerate() {
            let header_text = m.as_str();
            let caps = self.header_pattern.captures(header_text).unwrap();
            let header_level = caps[1].len();
            let header_title = caps[2].trim().to_string();
            let start_pos = m.start();

            // Update heading stack
            while heading_stack.last().map_or(false, |(l, _)| *l >= header_level) {
                heading_stack.pop();
            }
            heading_stack.push((header_level, header_title.clone()));
            let current_heading_path = heading_stack.iter().map(|(_, h)| h.as_str()).collect::<Vec<_>>().join("::");

            // Get section text (from this header to next header or end)
            let end_pos = if i + 1 < matches.len() {
                matches[i + 1].start()
            } else {
                text.len()
            };

            let section_text = text[start_pos..end_pos].to_string();
            sections.push((section_text, current_heading_path, start_pos));
        }

        // Handle content before first header
        if matches[0].start() > 0 {
            let before_first = text[..matches[0].start()].to_string();
            sections.insert(0, (before_first, String::new(), 0));
        }

        sections
    }

    /// Chunk a single section respecting code blocks.
    fn chunk_section(&self, text: &str, heading_path: &str, base_offset: i64) -> Vec<TextChunk> {
        // Extract and protect code blocks
        let mut code_blocks = Vec::new();
        let protected_text = self.code_block_pattern.replace_all(text, |caps: &regex::Captures| {
            let placeholder = format!("__CODE_BLOCK_{}__", code_blocks.len());
            code_blocks.push(caps[0].to_string());
            placeholder
        }).to_string();

        // Split into paragraphs
        let paragraphs: Vec<_> = self.paragraph_pattern
            .split(&protected_text)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        // Build chunks from paragraphs
        let mut chunks = Vec::new();
        let mut current_chunk = String::new();
        let mut current_start = 0;
        let mut chunk_start_offset = base_offset;

        for para in paragraphs {
            // Restore code blocks in paragraph
            let mut para_restored = para.to_string();
            for (i, code) in code_blocks.iter().enumerate() {
                let placeholder = format!("__CODE_BLOCK_{}__", i);
                if para_restored.contains(&placeholder) {
                    para_restored = para_restored.replace(&placeholder, code);
                }
            }

            let para_tokens = self.estimate_tokens(&para_restored);

            // If single paragraph exceeds chunk_size, split by sentences
            if para_tokens > self.chunk_size {
                if !current_chunk.is_empty() {
                    chunks.push(self.make_chunk(&current_chunk, heading_path, chunk_start_offset));
                    current_chunk.clear();
                }

                let sentence_chunks = self.split_by_sentences(&para_restored, heading_path, base_offset + current_start as i64);
                chunks.extend(sentence_chunks);
                current_start += para.len() + 2; // +2 for \n\n
                chunk_start_offset = base_offset + current_start as i64;
                continue;
            }

            // Check if adding this paragraph exceeds chunk size
            let test_chunk = if current_chunk.is_empty() {
                para_restored.clone()
            } else {
                format!("{}\n\n{}", current_chunk, para_restored)
            };
            let test_tokens = self.estimate_tokens(&test_chunk);

            if test_tokens > self.chunk_size && !current_chunk.is_empty() {
                // Finalize current chunk
                chunks.push(self.make_chunk(&current_chunk, heading_path, chunk_start_offset));
                current_chunk = para_restored;
                chunk_start_offset = base_offset + current_start as i64;
            } else {
                current_chunk = test_chunk;
            }

            current_start += para.len() + 2;
        }

        // Add final chunk
        if !current_chunk.is_empty() {
            chunks.push(self.make_chunk(&current_chunk, heading_path, chunk_start_offset));
        }

        chunks
    }

    /// Split text by sentences, keeping sentence-ending punctuation attached
    /// (equivalent to Python's `re.split(r"(?<=[.!?])\s+", text)`).
    fn split_sentences<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut parts: Vec<&str> = Vec::new();
        let mut last = 0usize;
        for m in self.sentence_pattern.find_iter(text) {
            let end = m.end();
            parts.push(&text[last..end]);
            last = end;
        }
        parts.push(&text[last..]);
        parts
    }

    /// Split text by sentences when it exceeds chunk size.
    fn split_by_sentences(&self, text: &str, heading_path: &str, base_offset: i64) -> Vec<TextChunk> {
        let sentences: Vec<_> = self
            .split_sentences(text)
            .into_iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut chunks = Vec::new();
        let mut current_chunk = String::new();
        let mut chunk_start = base_offset;

        for sent in sentences {
            let test_chunk = if current_chunk.is_empty() {
                sent.to_string()
            } else {
                format!("{} {}", current_chunk, sent)
            };
            let test_tokens = self.estimate_tokens(&test_chunk);

            if test_tokens > self.chunk_size && !current_chunk.is_empty() {
                chunks.push(self.make_chunk(&current_chunk, heading_path, chunk_start));
                current_chunk = sent.to_string();
                // Find position of sentence in original text
                chunk_start = base_offset + text.find(sent).unwrap_or(0) as i64;
            } else {
                current_chunk = test_chunk;
            }
        }

        if !current_chunk.is_empty() {
            chunks.push(self.make_chunk(&current_chunk, heading_path, chunk_start));
        }

        chunks
    }

    /// Create a TextChunk from text.
    fn make_chunk(&self, text: &str, heading_path: &str, start_offset: i64) -> TextChunk {
        let end_offset = start_offset + text.len() as i64;
        TextChunk {
            text: text.to_string(),
            chunk_index: 0, // Will be set later
            heading_path: heading_path.to_string(),
            start_char: start_offset,
            end_char: end_offset,
            token_count: 0, // Will be set later
            chunk_hash: String::new(), // Will be set later
        }
    }

    /// Apply overlap between adjacent chunks.
    fn apply_overlap(&self, chunks: Vec<TextChunk>, _full_text: &str) -> Vec<TextChunk> {
        if chunks.len() <= 1 {
            return chunks;
        }

        let mut overlapped = Vec::new();
        overlapped.push(chunks[0].clone());

        for i in 1..chunks.len() {
            let prev_chunk = &chunks[i - 1];
            let curr_chunk = &chunks[i];

            // Get overlap text from end of previous chunk
            let overlap_text = self.get_overlap_text(&prev_chunk.text);

            if !overlap_text.is_empty() {
                // Prepend overlap to current chunk
                let new_text = format!("{}\n\n{}", overlap_text, curr_chunk.text);
                let new_start = (curr_chunk.start_char - overlap_text.len() as i64 - 2).max(0);

                overlapped.push(TextChunk {
                    text: new_text,
                    chunk_index: 0, // Will be reset
                    heading_path: curr_chunk.heading_path.clone(),
                    start_char: new_start,
                    end_char: curr_chunk.end_char,
                    token_count: 0,
                    chunk_hash: String::new(),
                });
            } else {
                overlapped.push(curr_chunk.clone());
            }
        }

        overlapped
    }

    /// Extract overlap text from end of chunk (last N tokens worth).
    fn get_overlap_text(&self, text: &str) -> String {
        // Rough: take last ~overlap tokens worth of characters
        let overlap_chars = self.chunk_overlap * 4; // ~4 chars per token
        if text.len() <= overlap_chars {
            return text.to_string();
        }

        // Find a UTF-8 char boundary at or before text.len() - overlap_chars
        // to avoid slicing in the middle of a multi-byte character.
        let target = text.len() - overlap_chars;
        let safe_start = text
            .char_indices()
            .filter(|(i, _)| *i <= target)
            .last()
            .map_or(0, |(i, _)| i);
        let overlap_region = &text[safe_start..];

        let sentences: Vec<_> = self.split_sentences(overlap_region);
        if sentences.len() > 1 {
            return sentences.last().unwrap().trim().to_string();
        }
        overlap_region.to_string()
    }

    /// Estimate token count (rough: 4 chars = 1 token).
    fn estimate_tokens(&self, text: &str) -> usize {
        (text.len().max(1) / 4).max(1)
    }

    /// Compute hash for change detection.
    fn compute_chunk_hash(&self, text: &str, file_path: &str, chunk_index: usize) -> String {
        let content = format!("{}:{}:{}", file_path, chunk_index, text);
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let result = hasher.finalize();
        hex::encode(result)[..16].to_string()
    }
}

/// Convenience function to chunk a VaultFile (represented as JSON).
pub fn chunk_vault_file_port(
    vault_file: serde_json::Value,
    chunker: Option<serde_json::Value>,
) -> Result<Vec<serde_json::Value>, String> {
    let content = vault_file.get("content_without_frontmatter")
        .and_then(|v| v.as_str())
        .ok_or("Missing content_without_frontmatter")?;
    let path = vault_file.get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let chunker = match chunker {
        Some(v) => {
            let chunk_size = v.get("chunk_size").and_then(|v| v.as_u64()).map(|v| v as usize);
            let chunk_overlap = v.get("chunk_overlap").and_then(|v| v.as_u64()).map(|v| v as usize);
            match (chunk_size, chunk_overlap) {
                (Some(cs), Some(co)) => Chunker::new(cs, co),
                (Some(cs), None) => Chunker::new(cs, 50),
                (None, Some(co)) => Chunker::new(512, co),
                (None, None) => Chunker::default(),
            }
        }
        None => Chunker::default(),
    };

    let chunks = chunker.chunk_text(content, path);
    Ok(chunks.into_iter().map(serde_json::to_value).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?)
}