//! Validates original plastic-work reporting independently of internal energy.

// Rust guideline compliant 2026-10-09
#[expect(
    dead_code,
    reason = "This ledger check consumes point states rather than the material integrator API."
)]
#[path = "../bin/support/boxbeam_material.rs"]
mod material;
#[path = "../bin/support/boxbeam_plastic.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Control {
    old_work: f64,
    new_work: f64,
    area: f64,
    thickness: f64,
    old: [material::Point; 5],
    new: [material::Point; 5],
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    source_history_values_unchanged: usize,
    controls: Vec<Control>,
}

fn validate() -> Result<serde_json::Value, String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("goldens/miniqa-refined/AMS/boxbeam/plastic_runtime_source.json.gz");
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.source_history_values_unchanged != 30438
        || f.controls.len() != 5382
    {
        return Err("original complete plastic-work scope changed".into());
    }
    let mut worst = 0_f64;
    let mut nonzero = 0;
    for c in &f.controls {
        let a = native::advance(c.old_work, &c.old, &c.new, c.area, c.thickness)?;
        worst = worst.max((a - c.new_work).abs() / c.new_work.abs().max(1.));
        nonzero += usize::from(c.new_work > c.old_work);
    }
    if !worst.is_finite() || worst > 2e-13 {
        return Err(format!("original plastic-work error:{worst}"));
    }
    Ok(
        serde_json::json!({"controls":5382,"nonzero_plastic_work_updates":nonzero,"worst_scaled_error":worst,
        "source_history_values_unchanged":30438,"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Original complete five-point plastic-work ledger only. Internal energy is separate;no full native history/convergence/work qualification."}),
    )
}

fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: original BOXBEAM plastic-work ledger;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_original_plastic_ledgers_match() {
        validate().unwrap();
    }
    #[test]
    fn uniform_uniaxial_section_has_analytical_plastic_work() {
        let old = [material::Point {
            stress: [100., 0., 0., 0., 0.],
            plastic: 0.,
        }; 5];
        let new = [material::Point {
            stress: [200., 0., 0., 0., 0.],
            plastic: 0.01,
        }; 5];
        assert_eq!(native::advance(3., &old, &new, 2., 0.5).unwrap(), 4.5);
    }
    #[test]
    fn decreasing_strain_or_overflow_cannot_replace_the_ledger() {
        let old = [material::Point {
            stress: [100., 0., 0., 0., 0.],
            plastic: 0.01,
        }; 5];
        let mut new = old;
        new[4].plastic = 0.;
        assert!(native::advance(3., &old, &new, 2., 0.5).is_err());
        new = old;
        new[4].stress[0] = f64::MAX;
        assert!(native::advance(3., &old, &new, 2., 0.5).is_err());
    }
}
