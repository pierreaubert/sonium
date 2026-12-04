//! Non-drilling QEPH physical hourglass stress, plastic limiting, and damping.
//!
//! Implements the isotropic, five-point CZFINTN1 branch. Generalized forces are
//! conjugate to the six CZDEF hourglass rates; frame evolution remains separate.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct State {
    pub stress: [f64; 12],
    pub internal_work: [f64; 2],
    pub damping_work: f64,
}
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub struct Increment {
    pub rate: [f64; 6],
    pub dt: f64,
    /// Normalized membrane stresses and bending stresses from CMAIN3.
    pub membrane: [f64; 3],
    pub bending: [f64; 3],
    pub yield_stress: f64,
    pub plastic_factor: [f64; 2],
    pub active: bool,
}
#[derive(Debug, serde::Serialize)]
pub struct Forces {
    pub elastic: [f64; 6],
    pub damping: [f64; 6],
}
/// Physical section coefficients for the isotropic NPT5 QEPH branch.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub struct Parameters {
    pub thickness: f64,
    pub a11: f64,
    pub a12: f64,
    pub shear: f64,
    pub density: f64,
    pub damping: f64,
}
#[derive(Debug)]
pub struct Stabilization {
    area: f64,
    mx23: f64,
    my23: f64,
    mx34: f64,
    my34: f64,
    thickness: f64,
    a11: f64,
    a12: f64,
    shear: f64,
    density: f64,
    damping: f64,
}
impl Stabilization {
    /// Constructs stabilization for the original tube material and property.
    ///
    /// # Errors
    /// Rejects invalid local shell geometry.
    pub fn original(local: [[f64; 3]; 4]) -> Result<Self, String> {
        Self::with_parameters(
            local,
            Parameters {
                thickness: 3.,
                a11: 210000. / (1. - 0.3 * 0.3),
                a12: 0.3 * 210000. / (1. - 0.3 * 0.3),
                shear: 210000. / 2.6,
                density: 7.8e-9,
                damping: 0.015,
            },
        )
    }
    /// Constructs stabilization with the current physical section coefficients.
    ///
    /// # Errors
    /// Rejects invalid local geometry, nonpositive section/stiffness/density,
    /// negative transverse coupling or damping, and nonfinite coefficients.
    pub fn with_parameters(local: [[f64; 3]; 4], parameters: Parameters) -> Result<Self, String> {
        if [
            parameters.thickness,
            parameters.a11,
            parameters.shear,
            parameters.density,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || [parameters.a12, parameters.damping]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid physical QEPH stabilization coefficients".into());
        }
        let area = super::qeph::Operators::area(local)?;
        let center: [f64; 3] =
            std::array::from_fn(|d| local.iter().map(|p| p[d]).sum::<f64>() / 4.);
        let p = local.map(|p| std::array::from_fn::<_, 3, _>(|d| p[d] - center[d]));
        Ok(Self {
            area,
            mx23: (p[1][0] + p[2][0]) * 0.5,
            my23: (p[1][1] + p[2][1]) * 0.5,
            mx34: (p[2][0] + p[3][0]) * 0.5,
            my34: (p[2][1] + p[3][1]) * 0.5,
            thickness: parameters.thickness,
            a11: parameters.a11,
            a12: parameters.a12,
            shear: parameters.shear,
            density: parameters.density,
            damping: parameters.damping,
        })
    }
    fn elastic_forces(&self, s: &[f64; 12]) -> [f64; 6] {
        let t = self.thickness;
        let c = 4. / 3.;
        [
            t * c * (self.my34 * s[0] + self.my23 * s[6]),
            t * c * (self.mx34 * s[1] + self.mx23 * s[7]),
            t * t * t / 12. * c * (self.my34 * s[2] + self.my23 * s[8]),
            t * t * t / 12. * c * (self.mx34 * s[3] + self.mx23 * s[9]),
            t * c * 0.25 * (self.my34 * s[4] + self.mx34 * s[5]),
            t * c * 0.25 * (self.my23 * s[10] + self.mx23 * s[11]),
        ]
    }
    /// Advances the original hourglass constitutive state transactionally.
    ///
    /// # Errors
    /// Rejects invalid input and nonfinite updated stress, force, or energy.
    pub fn advance(&self, state: &mut State, input: Increment) -> Result<Forces, String> {
        if !input.dt.is_finite()
            || input.dt < 0.
            || !input.yield_stress.is_finite()
            || input.yield_stress <= 0.
            || input
                .rate
                .iter()
                .chain(&input.membrane)
                .chain(&input.bending)
                .chain(&input.plastic_factor)
                .any(|v| !v.is_finite())
            || input.plastic_factor.iter().any(|v| *v < 0. || *v > 1.)
        {
            return Err("invalid QEPH stabilization increment".into());
        }
        if !input.active {
            return Ok(Forces {
                elastic: [0.; 6],
                damping: [0.; 6],
            });
        }
        let de = input.rate.map(|v| v * input.dt);
        let mut increment = [0.; 12];
        for (offset, x, y, shear_mode) in
            [(0, self.my34, self.mx34, 4), (6, self.my23, self.mx23, 5)]
        {
            let hx = 4. * x / self.area;
            let hy = 4. * y / self.area;
            increment[offset] = self.a11 * hx * de[0] - self.a12 * hy * de[1];
            increment[offset + 1] = self.a11 * hy * de[1] - self.a12 * hx * de[0];
            increment[offset + 2] = self.a11 * hx * de[2] - self.a12 * hy * de[3];
            increment[offset + 3] = self.a11 * hy * de[3] - self.a12 * hx * de[2];
            let factor = self.shear * (5. / 6.) / 64.;
            increment[offset + 4] = factor * hx * de[shear_mode];
            increment[offset + 5] = factor * hy * de[shear_mode];
        }
        let old = self.elastic_forces(&state.stress);
        let mut next = state.clone();
        for (s, ds) in next.stress.iter_mut().zip(increment) {
            *s += ds;
        }
        let old_membrane_work = old[0] * de[0] + old[1] * de[1];
        let old_bending_work = old[2] * de[2] + old[3] * de[3];
        if input.yield_stress < 0.9e30 {
            let fac = input.plastic_factor;
            let changed = (fac[0].min(fac[1]) - 1.).abs();
            let mut membrane_vm = 0.;
            let mut total_vm = 0.;
            if changed < 1e-18 {
                let vm = |s: [f64; 3]| s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[2] * s[2];
                let add = |a: f64, b: f64, c: f64, d: f64| {
                    a * a + b * b - a * b + c * c + d * d - c * d
                        + (a * (2. * c - d) + b * (2. * d - c)).abs()
                };
                let s = next.stress;
                membrane_vm =
                    vm(input.membrane) + add(0.85 * s[0], 0.85 * s[1], 0.85 * s[6], 0.85 * s[7]);
                let c = 0.85 * self.thickness / 16.;
                let bending_vm = vm(input.bending) + add(c * s[2], c * s[3], c * s[8], c * s[9]);
                total_vm = membrane_vm + 25. * bending_vm;
            }
            let yield2 = input.yield_stress * input.yield_stress;
            if changed >= 1e-18 || total_vm > yield2 {
                let mut em = (0.999 * (membrane_vm / yield2.max(1e-18)).min(1.)).max(1. - fac[0]);
                let mut eb = 0.999_f64.max(1. - fac[1]);
                if old_membrane_work < 0. {
                    em = 0.;
                }
                if old_bending_work < 0. {
                    eb = 0.;
                }
                for i in [0, 1, 6, 7] {
                    next.stress[i] -= em * increment[i];
                }
                for i in [2, 3, 8, 9] {
                    next.stress[i] -= eb * increment[i];
                }
            }
        }
        let elastic = self.elastic_forces(&next.stress);
        let hvl = self.damping * (self.density * self.area).sqrt();
        let xx = 16. / 3. * (self.my34 * self.my34 + self.my23 * self.my23);
        let yy = 16. / 3. * (self.mx34 * self.mx34 + self.mx23 * self.mx23);
        let xy = -16. / 3. * (self.my34 * self.mx34 + self.my23 * self.mx23);
        let cxx = self.a11.sqrt() * hvl / self.area * xx;
        let cyy = self.a11.sqrt() * hvl / self.area * yy;
        let cxy = self.a12.sqrt() * hvl / self.area * xy;
        let t = self.thickness;
        let shear = hvl * self.shear.sqrt() * (5_f64 / 6.).sqrt() * (1_f64 / 12.).sqrt();
        let damping = [
            t * (cxx * input.rate[0] + cxy * input.rate[1]),
            t * (cyy * input.rate[1] + cxy * input.rate[0]),
            t * t * t / 12. * 3.464 * (cxx * input.rate[2] + cxy * input.rate[3]),
            t * t * t / 12. * 3.464 * (cyy * input.rate[3] + cxy * input.rate[2]),
            0.25 * (self.my34 * self.my34 + self.mx34 * self.mx34) * shear * input.rate[4] * t
                / self.area,
            0.25 * (self.my23 * self.my23 + self.mx23 * self.mx23) * shear * input.rate[5] * t
                / self.area,
        ];
        for i in 0..6 {
            let component = usize::from(i == 2 || i == 3);
            next.internal_work[component] += 0.5 * (old[i] + elastic[i]) * de[i];
            next.damping_work += damping[i] * de[i];
        }
        if next
            .stress
            .iter()
            .chain(&next.internal_work)
            .chain([&next.damping_work])
            .chain(&elastic)
            .chain(&damping)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite QEPH stabilization state".into());
        }
        *state = next;
        Ok(Forces { elastic, damping })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const LOCAL: [[f64; 3]; 4] = [[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]];
    fn input(rate: [f64; 6]) -> Increment {
        Increment {
            rate,
            dt: 1e-7,
            membrane: [0.; 3],
            bending: [0.; 3],
            yield_stress: 1e30,
            plastic_factor: [1.; 2],
            active: true,
        }
    }
    #[test]
    fn state_energy_and_forces_match_original_fortran() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_stabilization_reference.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let local = serde_json::from_value(case["local"].clone()).unwrap();
            let op = Stabilization::original(local).unwrap();
            let mut state = State {
                stress: serde_json::from_value(case["initial_stress"].clone()).unwrap(),
                ..State::default()
            };
            let inc = Increment {
                rate: serde_json::from_value(case["rate"].clone()).unwrap(),
                dt: case["dt"].as_f64().unwrap(),
                membrane: serde_json::from_value(case["membrane"].clone()).unwrap(),
                bending: serde_json::from_value(case["bending"].clone()).unwrap(),
                yield_stress: case["yield_stress"].as_f64().unwrap(),
                plastic_factor: serde_json::from_value(case["plastic_factor"].clone()).unwrap(),
                active: true,
            };
            let f = op.advance(&mut state, inc).unwrap();
            let q = std::array::from_fn(|i| f.elastic[i] + f.damping[i]);
            let nodal = super::super::qeph::Operators::new(local)
                .unwrap()
                .forces([0.; 8], q)
                .unwrap();
            for (name, actual) in [
                ("stress", state.stress.to_vec()),
                ("internal_work", state.internal_work.to_vec()),
                ("forces", nodal.to_vec()),
            ] {
                let expected: Vec<f64> = serde_json::from_value(case[name].clone()).unwrap();
                for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-10 * b.abs().max(1.),
                        "{name}[{i}]: {a} != {b}"
                    );
                }
            }
            let damping = case["damping_work"].as_f64().unwrap();
            assert!((state.damping_work - damping).abs() < 1e-12 * damping.abs().max(1.));
        }
    }
    #[test]
    fn all_six_modes_store_energy_and_damping_is_nonnegative() {
        let op = Stabilization::original(LOCAL).unwrap();
        for i in 0..6 {
            let mut state = State::default();
            let mut rate = [0.; 6];
            rate[i] = 1.;
            let force = op.advance(&mut state, input(rate)).unwrap();
            assert!(force.elastic[i] > 0.);
            assert!(force.damping[i] > 0.);
            assert!(state.internal_work.iter().sum::<f64>() > 0.);
            assert!(state.damping_work > 0.);
            let damping = state.damping_work;
            op.advance(&mut state, input(rate.map(|v| -v))).unwrap();
            assert!(state.stress.iter().all(|v| v.abs() < 1e-14));
            assert!(state.internal_work.iter().all(|v| v.abs() < 1e-14));
            assert!(state.damping_work > damping);
        }
    }
    #[test]
    fn plastic_loading_is_limited_and_unloading_is_elastic() {
        let op = Stabilization::original(LOCAL).unwrap();
        let mut s = State::default();
        let mut inc = input([1e5, 0., 0., 0., 0., 0.]);
        inc.yield_stress = 400.;
        let mut elastic = State::default();
        op.advance(&mut elastic, input(inc.rate)).unwrap();
        op.advance(&mut s, inc).unwrap();
        assert!(s.stress[0].abs() < 0.002 * elastic.stress[0].abs());
        let before = s.stress[0];
        inc.rate = [-1., 0., 0., 0., 0., 0.];
        inc.plastic_factor = [0.2; 2];
        let mut increment = State::default();
        op.advance(&mut increment, input(inc.rate)).unwrap();
        op.advance(&mut s, inc).unwrap();
        assert!((s.stress[0] - before - increment.stress[0]).abs() < 1e-12);
    }
    #[test]
    fn inactive_and_invalid_steps_preserve_history() {
        let op = Stabilization::original(LOCAL).unwrap();
        let mut s = State::default();
        let mut inc = input([1.; 6]);
        inc.active = false;
        assert_eq!(op.advance(&mut s, inc).unwrap().elastic, [0.; 6]);
        assert_eq!(s.stress, [0.; 12]);
        inc.active = true;
        inc.rate[0] = f64::NAN;
        assert!(op.advance(&mut s, inc).is_err());
        assert_eq!(s.stress, [0.; 12]);
    }
}
