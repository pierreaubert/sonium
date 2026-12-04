//! Validate the complete source monitored-volume timestep correction.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/leak_monitored_timestep.rs"]
mod native;
use std::io::Read;

fn validate() -> Result<usize, String> {
    #[derive(serde::Deserialize)]
    struct Control {
        candidate: f64,
        gamma: f64,
        viscosity: f64,
        pressure: f64,
        working_volume: f64,
        volume_allowance: f64,
        area: f64,
        surface_density: f64,
        response: f64,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        commit: String,
        controls: Vec<Control>,
    }
    let mut text = String::new();
    flate2::read::GzDecoder::new(
        include_bytes!("../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/monitored_timestep_source.json.gz")
            .as_slice(),
    )
    .read_to_string(&mut text)
    .map_err(|e| e.to_string())?;
    let fixture: Fixture = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a" || fixture.controls.len() != 960
    {
        return Err("monitored-volume source controls changed".into());
    }
    for c in &fixture.controls {
        let result = native::Parameters {
            gamma: c.gamma,
            viscosity: c.viscosity,
            pressure: c.pressure,
            volume: c.working_volume - c.volume_allowance,
            area: c.area,
            surface_density: c.surface_density,
        }
        .evaluate(c.candidate)?;
        if (result - c.response).abs() > 1e-14 + 1e-13 * c.response.abs() {
            return Err(format!(
                "MVOLUDT mismatch: native{result},source{}",
                c.response
            ));
        }
    }
    Ok(fixture.controls.len())
}

fn main() -> Result<(), String> {
    println!(
        "SUCCESS: {} compiled MVOLUDT controls; no full-case qualification",
        validate()?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn complete_correction_matches_pinned_compiled_source() {
        super::validate().unwrap();
    }

    #[test]
    fn invalid_geometry_and_nonphysical_corrections_fail_closed() {
        let p = super::native::Parameters {
            gamma: 1.4,
            viscosity: 0.1,
            pressure: 1.,
            volume: 1.,
            area: 1.,
            surface_density: 1.,
        };
        assert!(p.evaluate(0.).is_err());
        assert!(
            super::native::Parameters { volume: 0., ..p }
                .evaluate(1.)
                .is_err()
        );
        assert!(
            super::native::Parameters { viscosity: 2., ..p }
                .evaluate(1.)
                .is_err()
        );
        assert!(
            super::native::Parameters {
                surface_density: f64::NAN,
                ..p
            }
            .evaluate(1.)
            .is_err()
        );
    }
}
