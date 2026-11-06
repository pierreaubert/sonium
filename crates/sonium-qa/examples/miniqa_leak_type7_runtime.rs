//! Compare TYPE7 point forces against actual first-contact source observations.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_type7_runtime_fixture.rs"]
mod fixture;
#[path = "../bin/support/leak_type7_pair.rs"]
mod native;
use serde_json::json;

fn validate(path: &std::path::Path) -> Result<serde_json::Value, String> {
    let rows = fixture::read(path)?;
    let mut worst: f64 = 0.;
    let mut detail = String::new();
    let mut count = 0;
    for r in rows {
        let vector = |offset: usize| std::array::from_fn(|i| r[offset + i]);
        let input = native::Input {
            master: std::array::from_fn(|i| vector(36 + 3 * i)),
            master_velocity: std::array::from_fn(|i| vector(51 + 3 * i)),
            secondary: vector(48),
            secondary_velocity: vector(63),
            secondary_mass: r[34],
            pair_stiffness: 0.38 * 0.3,
            gap: r[9],
            dt: r[2],
            triangle: r[6] == r[7],
        };
        let got = native::evaluate(input)?.ok_or("source active pair missing natively")?;
        let actual: Vec<_> = got
            .secondary_force
            .into_iter()
            .chain(got.master_forces.into_iter().flatten())
            .chain(got.normal)
            .chain(got.weights)
            .chain([got.overlap, got.tangent])
            .collect();
        let expected: Vec<_> = r[19..22]
            .iter()
            .map(|v| -v)
            .chain(r[22..34].iter().copied())
            .chain(r[16..19].iter().copied())
            .chain(r[12..16].iter().copied())
            .chain([r[8], r[10]])
            .collect();
        for (component, (a, b)) in actual.into_iter().zip(expected).enumerate() {
            let error = (a - b).abs() / (1e-12 + 1e-10 * b.abs());
            if error > worst {
                worst = error;
                detail = format!(
                    "cycle {}, node {}, component {component}, native {a}, source {b}",
                    r[0], r[3]
                );
            }
        }
        count += 1;
    }
    if worst > 1. {
        return Err(format!(
            "actual TYPE7 force caller mismatch: {detail}, budget {worst}"
        ));
    }
    Ok(json!({"controls":count,"worst_budget":worst,"detail":detail,"full_case_qualified":false}))
}
fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).map(std::path::PathBuf::from);
    println!(
        "{}",
        serde_json::to_string_pretty(&validate(
            path.as_deref().unwrap_or_else(|| fixture::default_path())
        )?)
        .map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn all_actual_first_contact_pair_forces_match_the_source() {
        super::validate(super::fixture::default_path()).unwrap();
    }
}
