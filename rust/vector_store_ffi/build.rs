// Build script to generate C headers using cbindgen

fn main() {
    // Tell cargo to rerun if the source files change
    println!("cargo:rerun-if-changed=src/lib.rs");

    // Only generate headers when the "headers" feature is enabled
    if std::env::var("CARGO_FEATURE_HEADERS").is_ok() {
        generate_headers();
    }
}

fn generate_headers() {
    use std::env;
    use std::path::PathBuf;

    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let output_dir = PathBuf::from(&crate_dir).join("include");
    std::fs::create_dir_all(&output_dir).unwrap();

    let header_path = output_dir.join("vector_store_ffi.h");

    let config = cbindgen::Config::from_file("cbindgen.toml")
        .unwrap_or_else(|_| cbindgen::Config::default());

    cbindgen::Builder::new()
        .with_crate(crate_dir)
        .with_config(config)
        .generate()
        .expect("Unable to generate bindings")
        .write_to_file(&header_path);

    println!("cargo:warning=Generated C header at: {}", header_path.display());
}