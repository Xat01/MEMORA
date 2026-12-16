//! Build script for generating C headers with cbindgen

#[cfg(feature = "headers")]
fn main() {
    use std::env;
    use std::path::PathBuf;

    let crate_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let output_dir = PathBuf::from(&crate_dir).join("include");
    std::fs::create_dir_all(&output_dir).unwrap();

    let config = cbindgen::Config::from_root_or_default(&crate_dir);
    let crate_name = env::var("CARGO_PKG_NAME").unwrap();

    cbindgen::generate_with_config(&crate_dir, config)
        .expect("Unable to generate bindings")
        .write_to_file(output_dir.join(format!("{}.h", crate_name)));

    // Tell cargo to re-run if build.rs changes
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");
}

#[cfg(not(feature = "headers"))]
fn main() {
    // Tell cargo to re-run if build.rs changes
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");
}