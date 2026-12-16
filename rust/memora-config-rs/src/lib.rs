//! Python bindings for `memora/`: generated from the signatures in `port.rs` by rust-anything.
//! Regenerate with `rust-anything refresh` after changing them.

#![allow(clippy::too_many_arguments)]

use pyo3::prelude::*;

pub mod js;
pub mod port;
pub mod pyconv;
pub mod pynum;

#[allow(unused_imports)]
use pynum::Num;

fn error(message: String) -> PyErr {
    use pyo3::exceptions as e;
    /// `Err("Kind: text")` for a `Kind` the match below does not know: a built-in exception's name or
    /// `package.module.Class`, called with the text. None when it names no `Exception` subclass or the
    /// class cannot be made from the text alone (its constructor takes more arguments).
    fn named_error(kind: &str, text: &str) -> Option<PyErr> {
        Python::attach(|py| {
            // Each dotted part must be a Python identifier, by Python's own rules (`str.isidentifier`).
            let identifier = |part: &str| {
                pyo3::types::PyString::new(py, part)
                    .call_method0("isidentifier")
                    .and_then(|ok| ok.extract::<bool>())
                    .unwrap_or(false)
            };
            if !kind.split('.').all(identifier) {
                return None;
            }
            let (module, name) = kind.rsplit_once('.').unwrap_or(("builtins", kind));
            let class = py.import(module).ok()?.getattr(name).ok()?;
            let class = class.cast_into::<pyo3::types::PyType>().ok()?;
            if !class
                .is_subclass_of::<pyo3::exceptions::PyException>()
                .ok()?
            {
                return None;
            }
            let value = class.call1((text,)).ok()?;
            if !value.is_instance(&class).ok()? {
                return None;
            }
            Some(PyErr::from_value(value))
        })
    }
    let (kind, text) = message.split_once(": ").unwrap_or(("", message.as_str()));
    let text = text.to_string();
    match kind {
        "TypeError" => e::PyTypeError::new_err(text),
        "KeyError" => e::PyKeyError::new_err(text),
        "IndexError" => e::PyIndexError::new_err(text),
        "OverflowError" => e::PyOverflowError::new_err(text),
        "ZeroDivisionError" => e::PyZeroDivisionError::new_err(text),
        "AttributeError" => e::PyAttributeError::new_err(text),
        "RuntimeError" => e::PyRuntimeError::new_err(text),
        "NotImplementedError" => e::PyNotImplementedError::new_err(text),
        "LookupError" => e::PyLookupError::new_err(text),
        "ArithmeticError" => e::PyArithmeticError::new_err(text),
        "UnicodeError" => e::PyUnicodeError::new_err(text),
        "ValueError" => e::PyValueError::new_err(text),
        _ => named_error(kind, &text).unwrap_or_else(|| e::PyValueError::new_err(message)),
    }
}

fn get_config_or_exit_inner() -> Result<serde_json::Value, String> {
    let out = port::get_config_or_exit()?;
    Ok(out)
}

/// `get_config_or_exit`.
#[pyfunction]
#[pyo3(name = "get_config_or_exit", signature = ())]
fn get_config_or_exit(py: Python<'_>) -> PyResult<Py<PyAny>> {
    get_config_or_exit_inner()
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn find_project_root_inner(start: Option<Bound<'_, PyAny>>) -> Result<serde_json::Value, String> {
    let start: Option<serde_json::Value> = match &start {
        None => None,
        Some(v) => Some(crate::pyconv::FromPy::from_py(v)?),
    };
    let out = port::find_project_root(start)?;
    Ok(out)
}

/// `find_project_root`.
#[pyfunction]
#[pyo3(name = "find_project_root", signature = (start=None))]
fn find_project_root(py: Python<'_>, start: Option<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
    find_project_root_inner(start)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn resolve_path_inner(
    path: Bound<'_, PyAny>,
    base: Bound<'_, PyAny>,
) -> Result<serde_json::Value, String> {
    let path: serde_json::Value = crate::pyconv::FromPy::from_py(&path)?;
    let base: serde_json::Value = crate::pyconv::FromPy::from_py(&base)?;
    let out = port::resolve_path(path, base)?;
    Ok(out)
}

/// `resolve_path`.
#[pyfunction]
#[pyo3(name = "resolve_path", signature = (path, base))]
fn resolve_path(
    py: Python<'_>,
    path: Bound<'_, PyAny>,
    base: Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    resolve_path_inner(path, base)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn discover_obsidian_vaults_inner(
    search_paths: Option<Bound<'_, PyAny>>,
    max_depth: i64,
) -> Result<Vec<serde_json::Value>, String> {
    let search_paths: Option<Vec<serde_json::Value>> = match &search_paths {
        None => None,
        Some(v) => Some(crate::pyconv::FromPy::from_py(v)?),
    };
    let out = port::discover_obsidian_vaults(search_paths, max_depth)?;
    Ok(out)
}

/// `discover_obsidian_vaults`.
#[pyfunction]
#[pyo3(name = "discover_obsidian_vaults", signature = (search_paths=None, max_depth=3))]
fn discover_obsidian_vaults(
    py: Python<'_>,
    search_paths: Option<Bound<'_, PyAny>>,
    max_depth: i64,
) -> PyResult<Py<PyAny>> {
    discover_obsidian_vaults_inner(search_paths, max_depth)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn create_config_class_inner(project_root: Bound<'_, PyAny>) -> Result<serde_json::Value, String> {
    let project_root: serde_json::Value = crate::pyconv::FromPy::from_py(&project_root)?;
    let out = port::create_config_class(project_root)?;
    Ok(out)
}

/// `create_config_class`.
#[pyfunction]
#[pyo3(name = "create_config_class", signature = (project_root))]
fn create_config_class(py: Python<'_>, project_root: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    create_config_class_inner(project_root)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn get_config_inner() -> Result<serde_json::Value, String> {
    let out = port::get_config()?;
    Ok(out)
}

/// `get_config`.
#[pyfunction]
#[pyo3(name = "get_config", signature = ())]
fn get_config(py: Python<'_>) -> PyResult<Py<PyAny>> {
    get_config_inner()
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn set_config_inner(config: Bound<'_, PyAny>) -> Result<(), String> {
    let config: serde_json::Value = crate::pyconv::FromPy::from_py(&config)?;
    port::set_config(config)?;
    Ok(())
}

/// `set_config`.
#[pyfunction]
#[pyo3(name = "set_config", signature = (config))]
fn set_config(config: Bound<'_, PyAny>) -> PyResult<()> {
    set_config_inner(config).map_err(error)
}

fn load_config_inner(project_root: Bound<'_, PyAny>) -> Result<serde_json::Value, String> {
    let project_root: serde_json::Value = crate::pyconv::FromPy::from_py(&project_root)?;
    let out = port::load_config(project_root)?;
    Ok(out)
}

/// `load_config`.
#[pyfunction]
#[pyo3(name = "load_config", signature = (project_root))]
fn load_config(py: Python<'_>, project_root: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    load_config_inner(project_root)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

fn run_doctor_inner(
    config: Option<Bound<'_, PyAny>>,
    verbose: bool,
    json_output: bool,
) -> Result<serde_json::Value, String> {
    let config: Option<serde_json::Value> = match &config {
        None => None,
        Some(v) => Some(crate::pyconv::FromPy::from_py(v)?),
    };
    let out = port::run_doctor(config, verbose, json_output)?;
    Ok(out)
}

/// `run_doctor`.
#[pyfunction]
#[pyo3(name = "run_doctor", signature = (config=None, verbose=false, json_output=false))]
fn run_doctor(
    py: Python<'_>,
    config: Option<Bound<'_, PyAny>>,
    verbose: bool,
    json_output: bool,
) -> PyResult<Py<PyAny>> {
    run_doctor_inner(config, verbose, json_output)
        .map_err(error)
        .and_then(|v| crate::pyconv::ToPy::to_py(&v, py))
}

#[pymodule]
#[pyo3(name = "_native")]
fn native_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_config_or_exit, m)?)?;
    m.add_function(wrap_pyfunction!(find_project_root, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_path, m)?)?;
    m.add_function(wrap_pyfunction!(discover_obsidian_vaults, m)?)?;
    m.add_function(wrap_pyfunction!(create_config_class, m)?)?;
    m.add_function(wrap_pyfunction!(get_config, m)?)?;
    m.add_function(wrap_pyfunction!(set_config, m)?)?;
    m.add_function(wrap_pyfunction!(load_config, m)?)?;
    m.add_function(wrap_pyfunction!(run_doctor, m)?)?;
    Ok(())
}
