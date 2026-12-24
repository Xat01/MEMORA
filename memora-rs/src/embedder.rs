use anyhow::{Context, Result, anyhow};
use memmap2::Mmap;
use model2vec_rs::model::StaticTokenizer;
use safetensors::{SafeTensors, tensor::Dtype};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const DEFAULT_MODEL_ID: &str = "minishlab/potion-base-8M";
pub const DEFAULT_MODEL_SLUG: &str = "potion-base-8M";
const HF_BASE: &str = "https://huggingface.co/minishlab/potion-base-8M/resolve/main";
const MODEL_FILES: [&str; 2] = ["tokenizer.json", "model.safetensors"];

pub fn format_chunk_for_embedding(file_path: &str, heading_path: &str, content: &str) -> String {
    format!("{file_path} | {heading_path}\n{content}")
}

pub fn has_model_files(dir: &Path) -> bool {
    MODEL_FILES.iter().all(|f| dir.join(f).metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
}

fn find_hf_cached_snapshot(hub_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(hub_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && has_model_files(&p) {
            return Some(p);
        }
    }
    None
}

fn download_file(agent: &ureq::Agent, url: &str, dest: &Path) -> Result<()> {
    let part = dest.with_extension("part");
    let mut resp = agent.get(url).call().with_context(|| format!("GET {url} failed"))?;
    let mut out = File::create(&part)?;
    let res = io::copy(&mut resp.body_mut().as_reader(), &mut out);
    drop(out);
    if let Err(e) = res {
        let _ = fs::remove_file(&part);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&part, dest) {
        let _ = fs::remove_file(&part);
        return Err(e.into());
    }
    Ok(())
}

pub fn offline_env_set() -> bool {
    ["HF_HUB_OFFLINE", "MEMORA_OFFLINE"]
        .iter()
        .any(|k| std::env::var(k).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true")))
}

pub fn resolve_or_download_model(models_root: &Path, allow_download: bool) -> Result<PathBuf> {
    let hf_snaps = dirs::home_dir()
        .map(|h| h.join(".cache/huggingface/hub/models--minishlab--potion-base-8M/snapshots"));
    resolve_with_cache(models_root, hf_snaps.as_deref(), allow_download)
}

fn resolve_with_cache(models_root: &Path, hf_snaps: Option<&Path>, allow_download: bool) -> Result<PathBuf> {
    let local = models_root.join(DEFAULT_MODEL_SLUG);
    if has_model_files(&local) {
        return Ok(local);
    }
    if let Some(snap) = hf_snaps.and_then(find_hf_cached_snapshot) {
        return Ok(snap);
    }
    if !allow_download || offline_env_set() {
        return Err(anyhow!("model '{DEFAULT_MODEL_ID}' not cached locally and download disabled"));
    }
    fs::create_dir_all(&local)?;
    let cfg = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .build();
    let agent: ureq::Agent = cfg.into();
    for file in MODEL_FILES {
        download_file(&agent, &format!("{HF_BASE}/{file}"), &local.join(file))?;
    }
    Ok(local)
}

pub struct MmapEmbedder {
    tokenizer: StaticTokenizer,
    mmap: Mmap,
    data_offset: usize,
    rows: usize,
    cols: usize,
}

impl MmapEmbedder {
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let tokenizer = StaticTokenizer::from_file(dir.join("tokenizer.json"))
            .context("failed to load tokenizer.json")?;
        let file = File::open(dir.join("model.safetensors"))
            .context("failed to open model.safetensors")?;
        let mmap = unsafe { Mmap::map(&file)? };
        let safet = SafeTensors::deserialize(&mmap).context("failed to parse model.safetensors")?;
        let tensor = safet.tensor("embeddings").context("missing 'embeddings' tensor")?;
        if tensor.dtype() != Dtype::F32 {
            return Err(anyhow!("expected F32 embeddings tensor, got {:?}", tensor.dtype()));
        }
        let [rows, cols]: [usize; 2] = tensor
            .shape()
            .try_into()
            .map_err(|_| anyhow!("embeddings tensor must be 2-D"))?;
        if cols == 0 {
            return Err(anyhow!("embeddings tensor has 0 dimensions"));
        }
        let data_offset = tensor.data().as_ptr() as usize - mmap.as_ptr() as usize;
        let expected_bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow!("embeddings tensor size overflow"))?;
        let end = data_offset
            .checked_add(expected_bytes)
            .ok_or_else(|| anyhow!("embeddings tensor offset overflow"))?;
        if end > mmap.len() {
            return Err(anyhow!("embeddings tensor extends past end of file"));
        }
        Ok(Self { tokenizer, mmap, data_offset, rows, cols })
    }

    pub fn dim(&self) -> usize {
        self.cols
    }

    pub fn encode(&self, text: &str) -> Vec<f32> {
        let ids = self.tokenizer.tokenize(text, Some(512));
        let data = &self.mmap[self.data_offset..];
        let row_bytes_len = self.cols * 4;
        let mut out = vec![0.0f32; self.cols];
        let mut count = 0usize;
        for id in ids {
            let idx = id as usize;
            if idx >= self.rows {
                continue;
            }
            let start = idx * row_bytes_len;
            for (j, b) in data[start..start + row_bytes_len].as_chunks::<4>().0.iter().enumerate() {
                out[j] += f32::from_le_bytes(*b);
            }
            count += 1;
        }
        if count > 0 {
            let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut out {
                    *x /= norm;
                }
            }
        }
        out
    }

    pub fn encode_bytes(&self, text: &str) -> Vec<u8> {
        let vec = self.encode(text);
        let mut bytes = Vec::with_capacity(vec.len() * 4);
        for v in vec {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use tempfile::tempdir;

    pub(crate) fn write_tiny_model(dir: &Path) {
        let tok = r###"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":{"type":"Lowercase"},"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[UNK]":0,"hello":1,"world":2,"rust":3}}}"###;
        fs::write(dir.join("tokenizer.json"), tok).unwrap();
        let weights: Vec<f32> = vec![
            0.0, 0.0, 0.0, // [UNK]
            3.0, 0.0, 0.0, // hello
            0.0, 4.0, 0.0, // world
            0.0, 0.0, 5.0, // rust
        ];
        let raw: Vec<u8> = weights.into_iter().flat_map(f32::to_le_bytes).collect();
        let view = TensorView::new(Dtype::F32, vec![4, 3], &raw).unwrap();
        let st = safetensors::serialize([("embeddings", view)], &None).unwrap();
        fs::write(dir.join("model.safetensors"), st).unwrap();
    }

    #[test]
    fn mmap_embedder_pools_and_normalizes_and_formats_prefix() {
        let dir = tempdir().unwrap();
        write_tiny_model(dir.path());
        let emb = MmapEmbedder::load_from_dir(dir.path()).unwrap();
        assert_eq!(emb.dim(), 3);
        let v = emb.encode("Hello world");
        assert!((v[0] - 0.6).abs() < 1e-5 && (v[1] - 0.8).abs() < 1e-5 && v[2].abs() < 1e-5);
        assert_eq!(emb.encode_bytes("rust").len(), 12);
        assert_eq!(format_chunk_for_embedding("a.md", "H1", "body"), "a.md | H1\nbody");
        let empty = tempdir().unwrap();
        assert!(resolve_with_cache(empty.path(), None, false).is_err());
    }
}
