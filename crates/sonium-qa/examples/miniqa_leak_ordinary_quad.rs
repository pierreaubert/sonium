//! Coupled selected ordinary-quad LAW19 material, viscosity and hourglass histories.

#![expect(
    clippy::duplicate_mod,
    reason = "Independent initializer and runtime operators share the stateless geometry kernel."
)]

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "The companion initializer diagnostics check nodal mass and inertia."
)]
#[path = "../bin/support/leak_initial_mass.rs"]
mod initial_mesh;
#[path = "../bin/support/leak_fabric19_ordinary_quad.rs"]
mod native;
use flate2::read::GzDecoder;
use serde::Deserialize;
use sonium_fem::physics::solid::{
    plasticity::fabric19::ExplicitFabric19,
    shell::{fabric_reference::FabricQuadReference, fabric19_point::Fabric19Frame},
};
use std::{collections::BTreeMap, fs::File};

#[derive(Deserialize)]
struct Initial {
    element: Option<i64>,
    folded: [[f64; 3]; 4],
    reference: [[f64; 3]; 4],
    iterations: usize,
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
    corners: [[f64; 3]; 4],
    velocity: [[f64; 3]; 4],
    angular: [[f64; 3]; 4],
    geometry: Vec<f64>,
    raw: Vec<f64>,
    strain: Vec<f64>,
    response: Vec<f64>,
    force: [f64; 24],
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
    processed_young: f64,
    membrane_coefficient: f64,
    flexural_coefficient: f64,
    v_shape_coefficient: f64,
    hvisc: f64,
    helas: f64,
    steps: Vec<Step>,
}
impl Scenario {
    fn build(&self) -> Result<native::Fabric19OrdinaryQuad, String> {
        let c = &self.initial;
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
        let reference = FabricQuadReference::from_corners(c.folded, c.reference, c.iterations)?;
        let preload =
            sonium_fem::physics::solid::shell::fabric19_point::Fabric19Preload::from_increment(
                law(c.legacy_zero_stress)?,
                Fabric19Frame::new(c.direction)?,
                reference.increment,
                c.iterations,
            )?;
        let sound_speed = (self.processed_young / self.density).sqrt();
        native::Fabric19OrdinaryQuad::new(
            reference,
            preload,
            native::Parameters {
                law: law(self.zero_stress)?,
                direction: c.direction,
                membrane_damping: self.damping,
                hourglass: native::hourglass::Parameters {
                    density: self.density,
                    young: self.processed_young,
                    thickness: c.thickness,
                    sound_speed,
                    membrane_coefficient: self.membrane_coefficient,
                    flexural_coefficient: self.flexural_coefficient,
                    v_shape_coefficient: self.v_shape_coefficient,
                    hvisc: self.hvisc,
                    helas: self.helas,
                },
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
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric19_ordinary_source.json.gz"
    );
    let f: Fixture =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.physical_work_certified
        || f.steps != 42552
        || f.scenarios.len() != 4728
    {
        return Err("coupled ordinaryquad scope/provenance".into());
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
    let value = worst.entry(label).or_default();
    *value = value.max(error);
    Ok(())
}

fn timestep_controls() -> Result<BTreeMap<(usize, bool), [f64; 6]>, String> {
    #[derive(Deserialize)]
    struct Control {
        initial: usize,
        damping: f64,
        membrane_hourglass: f64,
        flexural_hourglass: f64,
        factor: f64,
        response: [f64; 6],
    }
    #[derive(Deserialize)]
    struct Data {
        commit: String,
        full_case_qualified: bool,
        controls: Vec<Control>,
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/cforc_timestep_source.json.gz"
    );
    let f: Data =
        serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
    if f.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || f.full_case_qualified
        || f.controls.len() != 2364
    {
        return Err("ordinary quad timestep scope/provenance".into());
    }
    let mut controls = BTreeMap::new();
    for c in f.controls {
        if c.factor != native::timestep::ORIGINAL_FACTOR || (c.damping != 0. && c.damping != 0.25) {
            return Err("original timestep settings changed".into());
        }
        if c.membrane_hourglass == 0.01
            && c.flexural_hourglass == 0.01
            && controls
                .insert((c.initial, c.damping > 0.), c.response)
                .is_some()
        {
            return Err("duplicate original timestep control".into());
        }
    }
    if controls.len() != 1182 {
        return Err("missing timestep geometry/damping control".into());
    }
    Ok(controls)
}
fn validate() -> Result<BTreeMap<&'static str, f64>, String> {
    let f = load()?;
    let timestep = timestep_controls()?;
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
            return Err("incomplete ordinary quad loading history".into());
        }
        for (epoch, c) in s.steps.iter().enumerate() {
            let r = shell.advance(c.input(s.reference_start))?;
            let state = shell.material_state();
            let hg = shell.hourglass_state();
            let g = r.geometry;
            let k = r.kinematics;
            if c.geometry.len() != 30
                || c.raw.len() != 28
                || c.strain.len() != 16
                || c.response.len() != 54
            {
                return Err("ordinaryquad coupled field arity".into());
            }
            let groups: [(&'static str, Vec<f64>, &[f64]); 5] = [
                (
                    "geometry",
                    g.frame
                        .into_iter()
                        .flatten()
                        .chain(g.local)
                        .chain(g.coefficient)
                        .chain([g.area])
                        .chain(g.hourglass)
                        .chain(g.displacement.into_iter().flatten())
                        .collect(),
                    &c.geometry,
                ),
                (
                    "kinematics",
                    k.raw
                        .into_iter()
                        .chain(k.velocity.into_iter().flatten())
                        .chain(k.rotation.into_iter().flatten())
                        .collect(),
                    &c.raw,
                ),
                (
                    "strain history",
                    r.strain
                        .increment
                        .into_iter()
                        .chain(r.strain.total)
                        .collect(),
                    &c.strain,
                ),
                (
                    "material/numerical history",
                    state
                        .stress
                        .into_iter()
                        .chain(state.reference_stress)
                        .chain(r.material_stress)
                        .chain(r.shell_stress)
                        .chain([
                            r.viscosity_coefficient,
                            r.reported_work_increment,
                            r.reported_work,
                            r.sound_speed,
                            r.compression_factor,
                        ])
                        .chain(hg.history)
                        .chain(r.hourglass.force.into_iter().flatten())
                        .chain(r.hourglass.moment.into_iter().flatten())
                        .chain([r.hourglass.reported_work; 3])
                        .chain([r.hourglass.work_increment])
                        .chain(r.hourglass.increment_coefficient)
                        .collect(),
                    &c.response,
                ),
                ("global force/moment", r.force.to_vec(), &c.force),
            ];
            for (label, a, b) in groups {
                if a.len() != b.len() {
                    return Err("ordinaryquad native field arity".into());
                }
                for (a, b) in a.into_iter().zip(b) {
                    compare(a, *b, label, &mut worst).map_err(|e| {
                        format!(
                            "scenario{id},element{:?},epoch{epoch}: {e}",
                            s.initial.element
                        )
                    })?;
                }
            }
            let t = r.timestep;
            let expected = timestep
                .get(&(id / 8, s.damping > 0.))
                .ok_or("missing coupled timestep control")?;
            for (a, b) in [
                t.length,
                t.viscosity_factor,
                t.adjusted_length,
                t.dt,
                t.translation_stiffness,
                t.rotation_stiffness,
            ]
            .into_iter()
            .zip(expected)
            {
                compare(a, *b, "timestep/stiffness", &mut worst)?;
            }
            count += 1;
        }
    }
    if count != 42552 {
        return Err("missing coupled ordinaryquad update".into());
    }
    Ok(worst)
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    println!(
        "SUCCESS: 42552 coupled ordinaryquad updates across4728 histories;no full-case qualification"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_compiled_coupled_histories_match() {
        validate().unwrap();
    }
    #[test]
    fn omitted_startup_reset_is_rejected_without_committing() {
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
    fn failed_geometry_and_material_steps_preserve_all_histories() {
        let f = load().unwrap();
        let s = &f.scenarios[0];
        let mut shell = s.build().unwrap();
        shell.advance(s.steps[0].input(s.reference_start)).unwrap();
        shell.advance(s.steps[1].input(s.reference_start)).unwrap();
        let before = format!("{shell:?}");
        let mut bad = s.steps[2].input(s.reference_start);
        bad.corners = [[0.; 3]; 4];
        assert!(shell.advance(bad).is_err());
        assert_eq!(format!("{shell:?}"), before);
        bad = s.steps[2].input(s.reference_start);
        bad.time = f64::NAN;
        assert!(shell.advance(bad).is_err());
        assert_eq!(format!("{shell:?}"), before);
        shell.advance(s.steps[2].input(s.reference_start)).unwrap();
    }
    #[test]
    fn viscosity_failure_after_material_evaluation_does_not_commit() {
        let mut f = load().unwrap();
        let s = &mut f.scenarios[0];
        s.damping = f64::MAX;
        let mut shell = s.build().unwrap();
        let before = format!("{shell:?}");
        assert!(shell.advance(s.steps[0].input(s.reference_start)).is_err());
        assert_eq!(format!("{shell:?}"), before);
    }
    #[test]
    fn hourglass_failure_after_material_and_viscosity_evaluation_does_not_commit() {
        let mut f = load().unwrap();
        let s = &mut f.scenarios[0];
        s.helas = f64::MAX;
        let mut shell = s.build().unwrap();
        shell.advance(s.steps[0].input(s.reference_start)).unwrap();
        let before = format!("{shell:?}");
        let mut bad = s.steps[1].input(s.reference_start);
        bad.velocity = [
            [1e8, -1e8, 1e8],
            [-1e8, 1e8, -1e8],
            [1e8, -1e8, 1e8],
            [-1e8, 1e8, -1e8],
        ];
        assert!(shell.advance(bad).is_err());
        assert_eq!(format!("{shell:?}"), before);
    }
    #[test]
    fn one_point_shear_correction_and_zero_moments_are_preserved() {
        let f = load().unwrap();
        let s = &f.scenarios[0];
        let mut shell = s.build().unwrap();
        let mut transverse = false;
        for c in &s.steps {
            let r = shell.advance(c.input(s.reference_start)).unwrap();
            transverse |= r.strain.total[3..5].iter().any(|v| v.abs() > 1e-10);
            assert_eq!(&r.material_stress[3..], &[0.; 2]);
            assert_eq!(r.hourglass.moment, [[0.; 4]; 2]);
        }
        assert!(transverse);
    }
    #[test]
    fn all_original_quads_initialize_and_reset_from_the_physical_mesh() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mesh = initial_mesh::initialize(
            &root.join("decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad"),
        )
        .unwrap();
        let mut count = 0;
        for e in mesh.elements.values() {
            let initial_mesh::ReferenceGeometry::Quad(reference) = e.geometry else {
                continue;
            };
            assert_eq!(e.formulation, initial_mesh::ShellFormulation::OrdinaryQuad4);
            let mut shell = native::Fabric19OrdinaryQuad::new(
                reference,
                e.preload,
                native::Parameters {
                    law: e.law,
                    direction: e.direction,
                    membrane_damping: 0.25,
                    hourglass: native::hourglass::Parameters {
                        density: 8e-7,
                        young: 0.38 / (1. - 0.35 * 0.35),
                        thickness: e.thickness,
                        sound_speed: (0.38_f64 / (1. - 0.35 * 0.35) / 8e-7).sqrt(),
                        membrane_coefficient: 0.01,
                        flexural_coefficient: 0.01,
                        v_shape_coefficient: 0.,
                        hvisc: 0.5,
                        helas: 0.5,
                    },
                },
            )
            .unwrap();
            let r = shell
                .advance(native::VelocityStep {
                    corners: std::array::from_fn(|i| mesh.nodes[&e.nodes[i]].folded),
                    velocity: [[0.; 3]; 4],
                    angular: [[0.; 3]; 4],
                    dt: 0.,
                    time: 0.,
                    reference_start: 0.,
                })
                .unwrap();
            assert_eq!(r.force, [0.; 24]);
            assert_eq!(r.reported_work, 0.);
            assert_eq!(r.hourglass.reported_work, 0.);
            assert!((shell.initial_energy() - e.initial_energy).abs() < 1e-12);
            count += 1;
        }
        assert_eq!(count, 588);
    }
}
