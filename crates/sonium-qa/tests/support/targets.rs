//! Cargo target discovery for the workspace-wide QA contract tests.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub fn workspace() -> PathBuf {
    // Locate the workspace even when compiled into a nested MeshLang test.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|path| {
            path.join("crates/sonium-qa/validation-manifest.toml")
                .is_file()
        })
        .expect("locate Sonium workspace")
        .to_owned()
}

pub fn qa_dir() -> PathBuf {
    workspace().join("crates/sonium-qa")
}

pub fn packages() -> Vec<(PathBuf, toml::Value)> {
    let root = workspace();
    let read = |dir: &Path| {
        let path = dir.join("Cargo.toml");
        std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
            .parse::<toml::Value>()
            .expect("valid Cargo manifest")
    };
    read(&root)["workspace"]["members"]
        .as_array()
        .expect("workspace members")
        .iter()
        .map(|member| {
            let dir = root.join(member.as_str().expect("member path"));
            let manifest = read(&dir);
            (dir, manifest)
        })
        .collect()
}

/// QA command name to its Cargo package and source file.
pub fn registered() -> &'static BTreeMap<String, (String, PathBuf)> {
    static TARGETS: OnceLock<BTreeMap<String, (String, PathBuf)>> = OnceLock::new();
    TARGETS.get_or_init(|| {
        let mut targets = BTreeMap::new();
        for (dir, manifest) in packages() {
            let package = manifest["package"]["name"].as_str().expect("package name");
            for kind in ["bin", "example"] {
                for entry in manifest
                    .get(kind)
                    .and_then(toml::Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let Some(path) = entry.get("path").and_then(toml::Value::as_str) else {
                        continue;
                    };
                    if !(kind == "bin" && package == "sonium-qa"
                        || kind == "example" && path.starts_with("tests/qa/"))
                    {
                        continue;
                    }
                    let name = entry["name"].as_str().expect("QA command name");
                    assert!(
                        targets
                            .insert(name.to_owned(), (package.to_owned(), dir.join(path)))
                            .is_none(),
                        "duplicate QA command {name}"
                    );
                }
            }
        }
        targets
    })
}
