//! The Rust port of `memora/storage/`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![forbid(unsafe_code)]

/// Port of `compute_hash` (`memora/storage/metadata_store.py:339`).
pub fn compute_hash(content: String) -> Result<String, String> {
    let _ = &content;
    unimplemented!("port `compute_hash` from memora/storage/metadata_store.py")
}

/// Port of `generate_chunk_id` (`memora/storage/metadata_store.py:344`).
pub fn generate_chunk_id(file_path: String, chunk_index: i64) -> Result<String, String> {
    let _ = (&file_path, &chunk_index);
    unimplemented!("port `generate_chunk_id` from memora/storage/metadata_store.py")
}
