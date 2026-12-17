#![no_main]

//! Structured document fuzzing: start from a valid catalog template,
//! serialize it to JSON, apply typed mutations (field deletion, scalar
//! replacement, type swaps), and re-decode. Decoding must never panic;
//! a decoded document's `validate()` must return a typed `Ok`/`Err`,
//! and a document that validates must survive a JSON round-trip.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use sonium_speaker_contract::document::ProjectDocument;
use sonium_speaker_contract::templates;

#[derive(Arbitrary, Debug, Clone)]
enum Mutation {
    DeleteField(u8),
    SetNumber { field: u8, value: f64 },
    SetString { field: u8, value: String },
    SwapType(u8),
}

#[derive(Arbitrary, Debug)]
struct DocInput {
    template: u8,
    mutations: Vec<Mutation>,
}

fn fields(value: &serde_json::Value, prefix: &str, out: &mut Vec<String>) {
    if let Some(map) = value.as_object() {
        for (key, child) in map {
            let path = if prefix.is_empty() {
                key.clone()
            } else {
                format!("{prefix}.{key}")
            };
            out.push(path.clone());
            fields(child, &path, out);
        }
    }
}

fn get_mut<'a>(value: &'a mut serde_json::Value, path: &str) -> Option<&'a mut serde_json::Value> {
    let mut current = value;
    for part in path.split('.') {
        current = current.as_object_mut()?.get_mut(part)?;
    }
    Some(current)
}

fuzz_target!(|input: DocInput| {
    let catalog = templates::catalog();
    if catalog.is_empty() {
        return;
    }
    let entry = &catalog[usize::from(input.template) % catalog.len()];
    let Some(document) = templates::by_id(entry.id) else {
        return;
    };
    let Ok(json) = serde_json::to_string(&document) else {
        return;
    };
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&json) else {
        return;
    };
    let mut paths = Vec::new();
    fields(&value, "", &mut paths);
    if paths.is_empty() {
        return;
    }
    for mutation in input.mutations.iter().take(6) {
        match mutation {
            Mutation::DeleteField(which) => {
                let path = &paths[usize::from(*which) % paths.len()];
                if let Some((parent, leaf)) = path.rsplit_once('.') {
                    if let Some(parent_value) = get_mut(&mut value, parent) {
                        if let Some(map) = parent_value.as_object_mut() {
                            map.remove(leaf);
                        }
                    }
                } else if let Some(map) = value.as_object_mut() {
                    map.remove(path.as_str());
                }
            }
            Mutation::SetNumber { field, value: num } => {
                let path = &paths[usize::from(*field) % paths.len()];
                if let Some(slot) = get_mut(&mut value, path) {
                    *slot = serde_json::json!(*num);
                }
            }
            Mutation::SetString { field, value: text } => {
                let path = &paths[usize::from(*field) % paths.len()];
                if let Some(slot) = get_mut(&mut value, path) {
                    *slot = serde_json::Value::String(text.clone());
                }
            }
            Mutation::SwapType(which) => {
                let path = &paths[usize::from(*which) % paths.len()];
                if let Some(slot) = get_mut(&mut value, path) {
                    *slot = if slot.is_object() {
                        serde_json::json!([])
                    } else if slot.is_array() {
                        serde_json::json!({})
                    } else if slot.is_string() {
                        serde_json::json!(0.0)
                    } else {
                        serde_json::Value::String(String::new())
                    };
                }
            }
        }
    }
    let Ok(mutated) = serde_json::to_string(&value) else {
        return;
    };
    // The contract: decode never panics; validate is total on decoded docs.
    if let Ok(decoded) = ProjectDocument::decode(&mutated) {
        let _ = decoded.validate();
        if decoded.validate().is_ok() {
            let round_trip = serde_json::to_string(&decoded).expect("serialize validated doc");
            let back = ProjectDocument::decode(&round_trip).expect("re-decode validated doc");
            assert_eq!(decoded, back);
        }
    }
});
