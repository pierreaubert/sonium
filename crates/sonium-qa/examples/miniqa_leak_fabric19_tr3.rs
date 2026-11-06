//! Coupled selected-TR3 LAW19 state, viscosity, force and reported-work controls.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "The companion initializer diagnostics validate nodal mass and inertia."
)]
#[path = "../bin/support/leak_initial_mass.rs"]
mod initial_mesh;
#[path = "../bin/support/leak_fabric19_tr3.rs"]
mod native;

use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_fem::physics::solid::{
    plasticity::fabric19::ExplicitFabric19,
    shell::{
        fabric19_point::Fabric19Frame,
        tr3_reference::{Tr3Frame, Tr3Reference},
    },
};
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Deserialize)]
struct Initial {
    element: Option<i64>,
    folded: [[f64; 3]; 3],
    reference: [[f64; 3]; 3],
    iterations: usize,
    legacy_frame: usize,
    legacy_zero_stress: f64,
    young: [f64; 2],
    poisson12: f64,
    shear: f64,
    compression_ratio: f64,
    direction: [f64; 2],
    thickness: f64,
    energy: f64,
}
#[derive(Deserialize)]
struct Step {
    time: f64,
    dt: f64,
    corners: [[f64; 3]; 3],
    velocity: [[f64; 3]; 3],
    angular: [[f64; 3]; 3],
    geometry: Vec<f64>,
    raw: Vec<f64>,
    strain: Vec<f64>,
    response: Vec<f64>,
    force: [f64; 18],
}
impl Step {
    fn input(&self, reference_start: f64) -> native::VelocityStep {
        native::VelocityStep {
            corners: self.corners,
            velocity: self.velocity,
            angular: self.angular,
            dt: self.dt,
            time: self.time,
            reference_start,
        }
    }
}
#[derive(Deserialize)]
struct Scenario {
    initial: Initial,
    damping: f64,
    density: f64,
    reference_start: f64,
    zero_stress: f64,
    steps: Vec<Step>,
}
impl Scenario {
    fn build(&self) -> Result<native::Fabric19Tr3, String> {
        let c = &self.initial;
        if c.legacy_frame != 1 {
            return Err("unexpected TR3 frame".into());
        }
        let reference = Tr3Reference::from_corners(
            c.folded,
            c.reference,
            c.iterations,
            Tr3Frame::LegacyFirstEdge,
        )?;
        let law = |zero| {
            ExplicitFabric19::new(
                c.young,
                c.poisson12,
                [c.shear; 3],
                self.density,
                c.compression_ratio,
                zero,
            )
        };
        let preload =
            reference.preload(law(c.legacy_zero_stress)?, Fabric19Frame::new(c.direction)?)?;
        native::Fabric19Tr3::new(
            reference,
            preload,
            native::Parameters {
                law: law(self.zero_stress)?,
                direction: c.direction,
                thickness: c.thickness,
                density: self.density,
                damping: self.damping,
            },
        )
    }
}
#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    steps: usize,
    scenarios: Vec<Scenario>,
}
fn load() -> Result<Fixture, String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric19_tr3_source.json.gz"
    );
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.steps != 1944
        || f.scenarios.len() != 216
    {
        return Err("coupled TR3 source scope/provenance".into());
    }
    Ok(f)
}
fn compare(
    a: f64,
    b: f64,
    label: &'static str,
    worst: &mut BTreeMap<&'static str, f64>,
) -> Result<(), String> {
    let error = (a - b).abs() / b.abs().max(1.);
    if !error.is_finite() || error > 1e-12 {
        return Err(format!("{label}: {a} != {b},error {error}"));
    }
    let e = worst.entry(label).or_default();
    *e = e.max(error);
    Ok(())
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    let f = load()?;
    let mut worst = BTreeMap::new();
    let mut count = 0;
    for (id, s) in f.scenarios.iter().enumerate() {
        let mut shell = s.build()?;
        compare(
            shell.initial_energy(),
            s.initial.energy,
            "initial energy",
            &mut worst,
        )?;
        if s.steps.len() != 9 {
            return Err("incomplete TR3 history".into());
        }
        for (epoch, c) in s.steps.iter().enumerate() {
            let response = shell.advance(c.input(s.reference_start))?;
            let state = shell.material_state();
            let values: Vec<_> = state
                .stress
                .into_iter()
                .chain(state.reference_stress)
                .chain(response.material_stress)
                .chain(response.shell_stress)
                .chain([
                    response.viscosity_coefficient,
                    response.reported_work_increment,
                    response.reported_work,
                    response.sound_speed,
                    response.compression_factor,
                ])
                .collect();
            if c.strain.len() != 16
                || c.response.len() != 23
                || c.geometry.len() != 20
                || c.raw.len() != 11
            {
                return Err("TR3 history field layout".into());
            }
            let g = response.geometry;
            for (a, b) in g
                .frame
                .into_iter()
                .flatten()
                .chain(g.local)
                .chain(g.coefficient)
                .chain([g.area, g.characteristic_length])
                .chain(g.displacement)
                .zip(&c.geometry)
            {
                compare(a, *b, "geometry", &mut worst)?;
            }
            for (a, b) in response
                .kinematics
                .raw
                .into_iter()
                .chain(response.kinematics.velocity_modes)
                .zip(&c.raw)
            {
                compare(a, *b, "kinematics", &mut worst)?;
            }
            for (a, b) in response
                .strain
                .increment
                .into_iter()
                .chain(response.strain.total)
                .zip(&c.strain)
            {
                compare(a, *b, "strain history", &mut worst).map_err(|e| {
                    format!(
                        "scenario {id},element {:?},epoch {epoch}: {e}",
                        s.initial.element
                    )
                })?;
            }
            for (a, b) in values.into_iter().zip(&c.response) {
                compare(a, *b, "material/viscosity/work history", &mut worst)
                    .map_err(|e| format!("scenario {id},epoch {epoch}: {e}"))?;
            }
            for (a, b) in response.force.into_iter().zip(c.force) {
                compare(a, b, "global force/moment", &mut worst)
                    .map_err(|e| format!("scenario {id},epoch {epoch}: {e}"))?;
            }
            count += 1;
        }
    }
    if count != 1944 {
        return Err("missing TR3 update".into());
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: 1944 coupled TR3 updates across216 histories; no full-case qualification");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_coupled_histories_match() {
        validate().unwrap();
    }
    #[test]
    fn startup_reset_is_required_before_dynamic_steps() {
        let f = load().unwrap();
        let s = &f.scenarios[0];
        let mut shell = s.build().unwrap();
        let before = format!("{shell:?}");
        assert!(shell.advance(s.steps[1].input(s.reference_start)).is_err());
        assert_eq!(format!("{shell:?}"), before);
        shell.advance(s.steps[0].input(s.reference_start)).unwrap();
        shell.advance(s.steps[1].input(s.reference_start)).unwrap();
    }
    #[test]
    fn rejected_steps_preserve_every_committed_history() {
        let f = load().unwrap();
        let s = &f.scenarios[0];
        let mut shell = s.build().unwrap();
        shell.advance(s.steps[0].input(s.reference_start)).unwrap();
        shell.advance(s.steps[1].input(s.reference_start)).unwrap();
        let before = format!("{shell:?}");
        let mut bad = s.steps[2].input(s.reference_start);
        bad.corners = [[0.; 3]; 3];
        assert!(shell.advance(bad).is_err());
        assert_eq!(format!("{shell:?}"), before);
        bad = s.steps[2].input(s.reference_start);
        bad.time = f64::NAN;
        assert!(shell.advance(bad).is_err());
        assert_eq!(format!("{shell:?}"), before);
        shell.advance(s.steps[2].input(s.reference_start)).unwrap();
    }
    #[test]
    fn viscosity_failure_after_material_update_is_atomic() {
        let mut f = load().unwrap();
        let s = &mut f.scenarios[0];
        s.damping = f64::MAX;
        let mut shell = s.build().unwrap();
        let before = format!("{shell:?}");
        assert!(shell.advance(s.steps[0].input(s.reference_start)).is_err());
        assert_eq!(format!("{shell:?}"), before);
    }
    #[test]
    fn one_point_shear_correction_keeps_transverse_material_stress_zero() {
        let f = load().unwrap();
        let s = &f.scenarios[0];
        let mut shell = s.build().unwrap();
        let mut nonzero = false;
        for c in &s.steps {
            let r = shell.advance(c.input(s.reference_start)).unwrap();
            nonzero |= r.strain.total[3..5].iter().any(|v| v.abs() > 1e-10);
            assert_eq!(&r.material_stress[3..], &[0.; 2]);
        }
        assert!(nonzero);
    }
    #[test]
    fn all_original_triangles_initialize_and_reset_from_the_physical_mesh() {
        let mesh = initial_mesh::initialize(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        )
        .unwrap();
        let mut count = 0;
        for element in mesh.elements.values() {
            let initial_mesh::ReferenceGeometry::Tr3(reference) = element.geometry else {
                continue;
            };
            let mut shell = native::Fabric19Tr3::new(
                reference,
                element.preload,
                native::Parameters {
                    law: element.law,
                    direction: element.direction,
                    thickness: element.thickness,
                    density: 8e-7,
                    damping: 0.25,
                },
            )
            .unwrap();
            let corners = std::array::from_fn(|i| mesh.nodes[&element.nodes[i]].folded);
            let r = shell
                .advance(native::VelocityStep {
                    corners,
                    velocity: [[0.; 3]; 3],
                    angular: [[0.; 3]; 3],
                    dt: 0.,
                    time: 0.,
                    reference_start: 0.,
                })
                .unwrap();
            assert_eq!(r.force, [0.; 18]);
            assert_eq!(r.reported_work, 0.);
            assert!((shell.initial_energy() - element.initial_energy).abs() < 1e-12);
            count += 1;
        }
        assert_eq!(count, 24);
    }
}
