//! Source and release-contract inspection shared by crate-local QA tests.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

#[path = "targets.rs"]
pub mod targets;

pub fn manifest_dir() -> PathBuf {
    targets::qa_dir()
}

pub fn case_source(filename: &str) -> PathBuf {
    targets::registered()
        .values()
        .map(|(_, path)| path)
        .find(|path| path.file_name().is_some_and(|n| n == filename))
        .unwrap_or_else(|| panic!("missing QA source {filename}"))
        .clone()
}

pub fn workspace_justfile() -> PathBuf {
    targets::workspace().join("Justfile")
}

pub fn registered_bins() -> BTreeMap<PathBuf, String> {
    targets::registered()
        .iter()
        .map(|(name, (_, path))| (path.clone(), name.clone()))
        .collect()
}

pub fn qa_source_files() -> BTreeSet<PathBuf> {
    let mut files = BTreeSet::new();
    for (directory, _) in targets::packages() {
        let path = if directory == manifest_dir() {
            directory.join("bin")
        } else {
            directory.join("tests/qa")
        };
        if path.is_dir() {
            files.extend(
                fs::read_dir(path)
                    .expect("read QA sources")
                    .map(|e| e.unwrap().path())
                    .filter(|p| p.extension().is_some_and(|ext| ext == "rs")),
            );
        }
    }
    files
}
