//! Full original SMOKE_TEST meshes with native QBAT development dynamics.
//!
//! Geometry, strain rates and force operators match independent reference
//! element probes. Full transient parity remains unverified. The previous
//! curved MITC4 transient is retained as an explicit negative control.

// Rust guideline compliant 2026-02-21
use sonium_fem::{
    forms::NonlinearElementForm,
    mesh::Point,
    physics::solid::shell::{
        CorotationalQuadShellForm, QuadShellElement, ShellSection, crash::Q4CrashGeom,
    },
};
use std::collections::BTreeMap;

#[path = "twisted_beams_qbat.rs"]
mod qbat;

pub const END: f64 = 0.02001;
const YOUNG: f64 = 29_000_000.;
const NU: f64 = 0.22000001;
const RHO: f64 = 7.34e-4;
const THICKNESS: f64 = 0.32;
const MESH: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/SMOKE_TEST/TWISBEAMD0B"
);

pub struct Model {
    pub ids: Vec<usize>,
    pub element_counts: [usize; 3],
    pub mass: Vec<f64>,
    pub fixed: Vec<bool>,
    pub load: Vec<f64>,
    dofs: Vec<[usize; 24]>,
    reference_corners: Vec<[[f64; 3]; 4]>,
    form: CorotationalQuadShellForm,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub ids: Vec<usize>,
    pub displacement: Vec<f64>,
    pub velocity: Vec<f64>,
    pub internal: f64,
    pub numerical_dissipation: f64,
    pub material_work: f64,
    pub reported_numerical_work: f64,
    pub kinetic: f64,
    pub rotation: f64,
    pub external_work: f64,
    pub mass: f64,
    pub momentum: [f64; 3],
    pub work_residual: f64,
}

fn field<T: std::str::FromStr>(line: &str, start: usize, width: usize) -> Result<T, String> {
    line.get(start..start + width)
        .ok_or_else(|| "truncated original mesh record".to_string())?
        .trim()
        .parse()
        .map_err(|_| "invalid original mesh field".into())
}
fn add(value: &mut f64, correction: &mut f64, increment: f64) {
    let adjusted = increment - *correction;
    let next = *value + adjusted;
    *correction = (next - *value) - adjusted;
    *value = next;
}

impl Model {
    /// Assemble all original nodes, shell elements, physical loads and clamps.
    ///
    /// # Errors
    /// Rejects invalid mesh records, missing nodes, invalid mass or coverage drift.
    pub fn original() -> Result<Self, String> {
        let mut points = Vec::new();
        let mut ids = Vec::new();
        let mut indices = BTreeMap::new();
        let mut connectivity = Vec::new();
        let mut section = "";
        let mut element_counts = [0; 3];
        for line in MESH
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        {
            if line.starts_with('/') {
                section = line;
                continue;
            }
            if section == "/NODE" {
                let id = field::<usize>(line, 0, 10)?;
                if indices.insert(id, ids.len()).is_some() {
                    return Err("duplicate node".into());
                }
                ids.push(id);
                points.push(Point::new_3d(
                    field(line, 10, 20)?,
                    field(line, 30, 20)?,
                    field(line, 50, 20)?,
                ));
            } else if let Some(part) = section.strip_prefix("/SHELL/") {
                let p = part.parse::<usize>().map_err(|_| "invalid part")?;
                if !(1..=3).contains(&p) {
                    return Err("unexpected part".into());
                }
                let mut nodes = [0; 4];
                for (i, node) in nodes.iter_mut().enumerate() {
                    let id = field::<usize>(line, 10 + 10 * i, 10)?;
                    *node = *indices.get(&id).ok_or("missing shell node")?;
                }
                connectivity.push(nodes);
                element_counts[p - 1] += 1;
            } else {
                return Err("unsupported mesh card".into());
            }
        }
        if ids.len() != 172 || element_counts != [3, 24, 96] {
            return Err("original mesh coverage mismatch".into());
        }
        let ndof = 6 * ids.len();
        let mut mass = vec![0.; ndof];
        let mut elements = Vec::new();
        let mut dofs = Vec::new();
        let mut reference_corners = Vec::new();
        for nodes in connectivity {
            let e = QuadShellElement::from_points_with_section(
                nodes,
                &points[nodes[0]],
                &points[nodes[1]],
                &points[nodes[2]],
                &points[nodes[3]],
                ShellSection::new(YOUNG, NU, THICKNESS, RHO),
            );
            let corners = nodes.map(|n| [points[n].x, points[n].y, points[n].z]);
            reference_corners.push(corners);
            let g = Q4CrashGeom::from_corners_convected_v4(corners, THICKNESS)
                .map_err(|e| e.to_string())?;
            let nodal_mass = RHO * THICKNESS * g.area / 4.;
            // cinmas: Ishell >= 11 uses area/12 numerical rotary inertia.
            let inertia = nodal_mass * (g.area + THICKNESS * THICKNESS) / 12.;
            for node in nodes {
                for d in 0..6 {
                    mass[6 * node + d] += if d < 3 { nodal_mass } else { inertia };
                }
            }
            dofs.push(e.global_dofs());
            elements.push(e);
        }
        if mass.iter().any(|m| !m.is_finite() || *m <= 0.) {
            return Err("invalid assembled inertia".into());
        }
        let mut fixed = vec![false; ndof];
        for id in [13, 27, 53, 54, 67, 207, 208, 209, 234, 235] {
            let n = *indices.get(&id).ok_or("missing clamped node")?;
            fixed[6 * n..6 * n + 6].fill(true);
        }
        let mut load = vec![0.; ndof];
        for (id, force) in [(2, 0.5), (38, 0.5), (66, 1.), (233, 1.)] {
            load[6 * indices[&id] + 1] = force;
        }
        // Original Ashear is .833, not the default rounded 5/6. Retain the
        // warped bilinear surface and its nodal directors in the potential.
        // Explicit QBAT with IDRIL=0 selects assumed constant membrane shear.
        // The native curved operator retains its own geometry and bending model.
        let form = CorotationalQuadShellForm::new_curved_with_membrane_shear(
            elements,
            ndof,
            0.833,
            sonium_fem::physics::solid::shell::curved_mitc4::MembraneShear::ElementConstant,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            ids,
            element_counts,
            mass,
            fixed,
            load,
            dofs,
            reference_corners,
            form,
        })
    }

    fn force(&self, q: &[f64]) -> Vec<f64> {
        let mut force = vec![0.; q.len()];
        for (e, dofs) in self.dofs.iter().enumerate() {
            let local = self.form.element_residual(e, q);
            for i in 0..24 {
                force[dofs[i]] += local[i];
            }
        }
        force
    }

    /// Integrate the complete original transient using centered kick/drift dynamics.
    ///
    /// # Errors
    /// Rejects invalid intervals and nonfinite dynamics; no reference data are read.
    pub fn solve_mitc4(&self, dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
        if !dt.is_finite() || dt <= 0. || !output_interval.is_finite() || output_interval < dt {
            return Err("invalid integration intervals".into());
        }
        let steps = (END / dt).round() as usize;
        let stride = (output_interval / dt).round() as usize;
        if steps == 0
            || (steps as f64 * dt - END).abs() > 1e-13
            || (stride as f64 * dt - output_interval).abs() > 1e-13
        {
            return Err("intervals must divide original duration and output period".into());
        }
        let n = self.mass.len();
        let mut q = vec![0.; n];
        let mut v = vec![0.; n];
        let mut qc = vec![0.; n];
        let mut vc = vec![0.; n];
        let mut work = 0.;
        let mut wc = 0.;
        let mut samples = Vec::new();
        for step in 0..=steps {
            let force = self.force(&q);
            if step % stride == 0 || step == steps {
                let centered: Vec<_> = (0..n)
                    .map(|i| {
                        if step == 0 || self.fixed[i] {
                            v[i]
                        } else {
                            v[i] + 0.5 * dt * (self.load[i] - force[i]) / self.mass[i]
                        }
                    })
                    .collect();
                let kinetic = (0..n)
                    .filter(|i| i % 6 < 3)
                    .map(|i| 0.5 * self.mass[i] * centered[i].powi(2))
                    .sum::<f64>();
                let rotation = (0..n)
                    .filter(|i| i % 6 >= 3)
                    .map(|i| 0.5 * self.mass[i] * centered[i].powi(2))
                    .sum::<f64>();
                let internal = (0..123)
                    .map(|e| self.form.element_strain_energy(e, &q))
                    .sum::<f64>();
                samples.push(Sample {
                    time: step as f64 * dt,
                    ids: self.ids.clone(),
                    displacement: q.clone(),
                    // Histories, momentum, and kinetic energy share the reported
                    // integer time; `v` itself is stored at the preceding half step.
                    velocity: centered.clone(),
                    internal,
                    numerical_dissipation: 0.,
                    material_work: internal,
                    reported_numerical_work: 0.,
                    kinetic,
                    rotation,
                    external_work: work,
                    mass: self.mass.iter().step_by(6).sum(),
                    momentum: std::array::from_fn(|d| {
                        (0..self.ids.len())
                            .map(|j| self.mass[6 * j + d] * centered[6 * j + d])
                            .sum()
                    }),
                    work_residual: internal + kinetic + rotation - work,
                });
            }
            if step == steps {
                break;
            }
            let kick = if step == 0 { 0.5 * dt } else { dt };
            for i in 0..n {
                if self.fixed[i] {
                    continue;
                }
                add(
                    &mut v[i],
                    &mut vc[i],
                    kick * (self.load[i] - force[i]) / self.mass[i],
                );
                add(&mut q[i], &mut qc[i], dt * v[i]);
                add(&mut work, &mut wc, self.load[i] * dt * v[i]);
            }
            if !q.iter().chain(&v).all(|x| x.is_finite()) {
                return Err(format!("nonfinite transient at step {step}"));
            }
        }
        Ok(samples)
    }
}

impl Sample {
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(tail) = name.strip_prefix("th_n ") {
            let (node, rest) = tail.split_once(' ')?;
            let node = node.parse::<usize>().ok()?;
            let index = rest.split_once(" ~")?.1.parse::<usize>().ok()?;
            let n = self.ids.iter().position(|id| *id == node)?;
            return match index {
                1..=3 => Some(self.displacement[6 * n + index - 1]),
                4..=6 => Some(self.velocity[6 * n + index - 4]),
                _ => None,
            };
        }
        Some(match name {
            "INTERNAL ENERGY" => self.internal,
            "KINETIC ENERGY" => self.kinetic,
            "ROTATION ENERGY" => self.rotation,
            "EXTERNAL WORK" => self.external_work,
            "MASS" => self.mass,
            // The source exports the arithmetic defect of its reported energy
            // channels. Physical closure additionally includes full dissipation.
            "NO NAME" => self.internal + self.kinetic + self.rotation - self.external_work,
            "X-MOMENTUM" => self.momentum[0],
            "Y-MOMENTUM" => self.momentum[1],
            "Z-MOMENTUM" => self.momentum[2],
            "ADDED MASS"
            | "PERCENTAGE ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PLASTIC WORK"
            | "SPRING ENERGY" => 0.,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reported_energy_defect_remains_distinct_from_physical_closure() {
        let sample = Sample {
            time: 0.,
            ids: vec![],
            displacement: vec![],
            velocity: vec![],
            internal: 3.,
            material_work: 2.,
            reported_numerical_work: 1.,
            numerical_dissipation: 3.,
            kinetic: 5.,
            rotation: 7.,
            external_work: 17.,
            mass: 1.,
            momentum: [0.; 3],
            work_residual: 0.,
        };
        assert_eq!(
            sample.material_work + sample.numerical_dissipation + sample.kinetic + sample.rotation,
            sample.external_work
        );
        assert_eq!(sample.channel("NO NAME"), Some(-2.));
        assert_eq!(sample.work_residual, 0.);
    }

    #[test]
    fn retains_every_original_mesh_and_load() {
        let m = Model::original().unwrap();
        assert_eq!(m.mass.len(), 1032);
        assert_eq!(m.element_counts, [3, 24, 96]);
        assert_eq!(m.fixed.iter().filter(|x| **x).count(), 60);
        assert_eq!(m.load.iter().sum::<f64>(), 3.);
        assert!(
            m.load
                .iter()
                .enumerate()
                .all(|(i, f)| *f == 0. || !m.fixed[i])
        );
        assert!(m.force(&vec![0.; 1032]).iter().all(|f| f.abs() < 1e-7));
        assert!(m.solve(f64::NAN, 1e-4).is_err());
    }
}
