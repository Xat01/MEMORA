fn main() {
    // Tell cargo to rerun if the wrapper header changes
    println!("cargo:rerun-if-changed=wrapper.h");

    // Generate bindings for C FFI (only when bindgen feature is enabled)
    #[cfg(feature = "bindgen")]
    {
        use std::env;
        use std::path::PathBuf;

        if let Ok(bindings) = bindgen::Builder::default()
            .header("wrapper.h")
            .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
            .allowlist_function("memora_.*")
            .allowlist_type("Memora.*")
            .allowlist_type("SearchResult")
            .allowlist_type("KeywordResult")
            .allowlist_type("VectorResult")
            .allowlist_type("HybridSearch")
            .allowlist_var("MEMORA_.*")
            .generate()
        {
            // Write the bindings to the $OUT_DIR/bindings.rs file
            let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
            if let Err(e) = bindings.write_to_file(out_path.join("bindings.rs")) {
                eprintln!("Warning: Couldn't write bindings: {}", e);
            }
        } else {
            eprintln!("Warning: bindgen failed (libclang not found?), skipping FFI bindings generation");
        }
    }

    // pyo3 build config
    pyo3_build_config::use_pyo3_cfgs();
}