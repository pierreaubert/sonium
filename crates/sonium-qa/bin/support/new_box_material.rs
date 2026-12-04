//! Native preparation of the original LAW70 loading tables.

// Rust guideline compliant 2026-02-21
use super::{Model, number};

#[derive(Debug, serde::Serialize)]
pub struct Foam {
    pub initial_modulus: f64,
    pub maximum_modulus: f64,
    pub densification_strain: f64,
    pub modulus_growth: f64,
    pub rates: Vec<f64>,
    pub curves: Vec<Vec<[f64; 2]>>,
}

fn interpolate(curve: &[[f64; 2]], x: f64) -> f64 {
    let upper = curve
        .partition_point(|p| p[0] <= x)
        .clamp(1, curve.len() - 1);
    let [a, b] = [curve[upper - 1], curve[upper]];
    a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
}

fn reduce_once(curve: &mut Vec<[f64; 2]>) -> Result<(), String> {
    if curve.len() <= 100 {
        return Ok(());
    }
    // These original curves need only one Visvalingam-Whyatt removal.
    // Reject larger inputs instead of silently approximating iterative updates.
    if curve.len() != 101 {
        return Err("unsupported table reduction size".into());
    }
    let index = (1..curve.len() - 1)
        .filter(|&i| curve[i] != [0., 0.])
        .min_by(|&i, &j| {
            let area = |k: usize| {
                let [a, b, c] = [curve[k - 1], curve[k], curve[k + 1]];
                (a[0] * b[1] + b[0] * c[1] + c[0] * a[1] - a[0] * c[1] - b[0] * a[1] - c[0] * b[1])
                    .abs()
            };
            area(i).total_cmp(&area(j))
        })
        .ok_or("no removable table point")?;
    curve.remove(index);
    Ok(())
}

impl Model {
    /// Prepares LAW70 tables from original functions without reading reference output.
    ///
    /// # Errors
    /// Rejects unsupported material modes, curve grids, or reduction sizes.
    pub fn foam(&self) -> Result<Foam, String> {
        let rows = &self.cards["/MAT/LAW70/1"];
        let elastic = rows[2]
            .split_whitespace()
            .map(number::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let options = rows[3]
            .split_whitespace()
            .map(number::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        if elastic.len() != 4
            || elastic[1] != 0.
            || options.len() != 7
            || options[2] != 4.
            || options[3] != 0.
            || options[4] != 4.
        {
            return Err("unsupported LAW70 fixture mode".into());
        }
        let mut rates = Vec::new();
        let mut curves = Vec::new();
        for row in &rows[4..] {
            let v: Vec<_> = row.split_whitespace().collect();
            let function = number::<usize>(v[0])?;
            rates.push(number::<f64>(v[1])?);
            let scale = number::<f64>(v[2])?;
            let input = self.cards[&format!("/FUNCT/{function}")]
                .iter()
                .skip(1)
                .map(|r| {
                    let v = r
                        .split_whitespace()
                        .map(number::<f64>)
                        .collect::<Result<Vec<_>, _>>()?;
                    if v.len() != 2 {
                        return Err("invalid foam function".into());
                    }
                    Ok([v[0], v[1] * scale])
                })
                .collect::<Result<Vec<_>, String>>()?;
            let mut curve = Vec::new();
            for pair in input.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                if a[0] < 0. && b[0] < 0. {
                    continue;
                }
                curve.push(if a[0] <= 0. && b[0] > 0. { [0., 0.] } else { a });
            }
            curve.push(*input.last().ok_or("empty foam function")?);
            for p in &mut curve {
                if p[0] == 0. {
                    p[1] = 0.;
                }
            }
            reduce_once(&mut curve)?;
            curves.push(curve);
        }
        let mut grid: Vec<_> = curves.iter().flatten().map(|p| p[0]).collect();
        grid.sort_by(f64::total_cmp);
        grid.dedup();
        curves = curves
            .iter()
            .map(|c| grid.iter().map(|&x| [x, interpolate(c, x)]).collect())
            .collect();
        // Remove crossings between neighboring rate curves before enforcing
        // monotonicity in strain, in the same order as LAW70 initialization.
        for k in 1..curves.len() {
            for i in 1..grid.len() {
                let d0 = curves[k][i - 1][1] - curves[k - 1][i - 1][1];
                let d1 = curves[k][i][1] - curves[k - 1][i][1];
                if d0 * d1 < 0. {
                    curves[k][i][1] = 1.1 * curves[k - 1][i][1];
                }
            }
        }
        for c in &mut curves {
            for i in 1..c.len() {
                c[i][1] = c[i][1].max(c[i - 1][1]);
            }
        }
        if grid.len() > 100 {
            let mut reduced = curves[0].clone();
            reduce_once(&mut reduced)?;
            let new_grid: Vec<_> = reduced.iter().map(|p| p[0]).collect();
            curves = curves
                .iter()
                .map(|c| new_grid.iter().map(|&x| [x, interpolate(c, x)]).collect())
                .collect();
        }
        let initial_modulus = elastic[0];
        let maximum_modulus = elastic[2];
        let mut densification_strain = elastic[3];
        let mut onset = 1_f64;
        let mut effective = 1_f64;
        let mut changed = false;
        for c in &curves {
            for pair in c.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                if (b[1] - a[1]) / (b[0] - a[0]) >= maximum_modulus && a[0] > 0. {
                    onset = onset.min(a[0]);
                    changed = true;
                    if a[0] == onset {
                        effective = effective.min((onset - a[1] / maximum_modulus).abs());
                    }
                }
            }
        }
        let modulus_growth = if changed {
            densification_strain = onset;
            (maximum_modulus - initial_modulus) / effective
        } else {
            (maximum_modulus - initial_modulus) / densification_strain
        };
        Ok(Foam {
            initial_modulus,
            maximum_modulus,
            densification_strain,
            modulus_growth,
            rates,
            curves,
        })
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct FoamState {
    pub modulus: f64,
    pub inelastic_norm: f64,
    pub strain_norm: f64,
    pub loading: bool,
    pub reference_work: f64,
    pub maximum_reference_work: f64,
    pub previous_static_yield: f64,
}

impl Foam {
    pub fn initial_state(&self) -> FoamState {
        FoamState {
            modulus: self.initial_modulus,
            inelastic_norm: 0.,
            strain_norm: 0.,
            loading: true,
            reference_work: 0.,
            maximum_reference_work: 0.,
            previous_static_yield: 1.,
        }
    }

    fn loading_yield(&self, norm: f64, rate: f64) -> f64 {
        let x = norm.min(self.densification_strain);
        let upper = self
            .rates
            .partition_point(|r| *r <= rate)
            .clamp(1, self.rates.len() - 1);
        let fraction = (rate - self.rates[upper - 1]) / (self.rates[upper] - self.rates[upper - 1]);
        let a = interpolate(&self.curves[upper - 1], x);
        let b = interpolate(&self.curves[upper], x);
        a + (b - a) * fraction + self.maximum_modulus * (norm - self.densification_strain).max(0.)
    }

    /// Updates the original IFLAG=4, nu=0 LAW70 hysteretic stress.
    ///
    /// Strain uses engineering shear. The caller supplies the filtered strain
    /// rate used by LAW70; temporal filtering belongs to the element update.
    ///
    /// # Errors
    /// Rejects nonfinite strains and invalid rates or constitutive states.
    pub fn update(
        &self,
        state: &mut FoamState,
        strain: [f64; 6],
        rate: f64,
    ) -> Result<[f64; 6], String> {
        if strain.iter().any(|x| !x.is_finite())
            || !rate.is_finite()
            || rate < 0.
            || !state.modulus.is_finite()
            || state.modulus <= 0.
        {
            return Err("invalid LAW70 state or strain".into());
        }
        let norm = (strain[..3].iter().map(|x| x * x).sum::<f64>()
            + 0.5 * strain[3..].iter().map(|x| x * x).sum::<f64>())
        .sqrt();
        let delta = norm - state.strain_norm;
        let loading = delta >= 0.;
        let yield_stress = self.loading_yield(norm, rate);
        let inelastic = (norm - yield_stress / state.modulus).max(0.);
        let increment = self.modulus_growth * (inelastic - state.inelastic_norm);
        let modulus = if loading == state.loading {
            state.modulus
                + if loading {
                    increment.max(0.)
                } else {
                    increment.min(0.)
                }
        } else {
            state.modulus
        };
        state.modulus = modulus.clamp(self.initial_modulus, self.maximum_modulus);
        state.inelastic_norm = if loading {
            state.inelastic_norm.max(inelastic)
        } else {
            state.inelastic_norm.min(inelastic)
        };
        // The starter stores the static yield at the original EPS_MAX (0.8)
        // before replacing the engine densification threshold with 0.98.
        let static_yield = if norm >= self.densification_strain {
            interpolate(&self.curves[0], 0.8)
                + self.maximum_modulus * (norm - self.densification_strain)
        } else {
            interpolate(&self.curves[0], norm)
        };
        state.reference_work = (state.reference_work
            + 0.5 * (static_yield + state.previous_static_yield) * delta)
            .max(0.);
        state.maximum_reference_work = state.maximum_reference_work.max(state.reference_work);
        let mut factor = yield_stress / (state.modulus * norm).max(1e-20);
        if !loading && state.maximum_reference_work > 0. {
            // Original SHAPE=2 and HYS=1e-20; applies to every stress component.
            factor *= 1.
                - (1. - 1e-20)
                    * (1. - (state.reference_work / state.maximum_reference_work).powi(2));
        }
        let stress = std::array::from_fn(|i| {
            state.modulus * strain[i] * if i < 3 { 1. } else { 0.5 } * factor
        });
        state.strain_norm = norm;
        state.loading = loading;
        state.previous_static_yield = static_yield;
        Ok(stress)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Case;
    use super::*;
    #[test]
    fn foam_rest_and_loading_direction_are_physical() {
        let foam = Model::original(Case::Brick).unwrap().foam().unwrap();
        let mut state = foam.initial_state();
        assert_eq!(foam.update(&mut state, [0.; 6], 0.).unwrap(), [0.; 6]);
        let mut compression = foam.initial_state();
        let stress = foam
            .update(&mut compression, [-0.2, 0., 0., 0., 0., 0.], 0.)
            .unwrap();
        assert!((stress[0] + 5.512667e-6).abs() < 1e-14);
        assert!(stress[1..].iter().all(|x| *x == 0.));
        let mut shear = foam.initial_state();
        let shear_stress = foam
            .update(&mut shear, [0., 0., 0., 0.2 * 2_f64.sqrt(), 0., 0.], 0.)
            .unwrap();
        assert!((shear_stress[3] * 2_f64.sqrt() + stress[0]).abs() < 1e-14);
        let mut fresh = foam.initial_state();
        let loaded = foam
            .update(&mut fresh, [-0.1, 0., 0., 0., 0., 0.], 0.)
            .unwrap();
        let unloaded = foam
            .update(&mut compression, [-0.1, 0., 0., 0., 0., 0.], 0.)
            .unwrap();
        assert!(unloaded[0].abs() < loaded[0].abs());
        assert!(foam.update(&mut state, [f64::NAN; 6], 0.).is_err());
    }

    #[test]
    fn prepared_tables_match_retained_starter() {
        let foam = Model::original(Case::Brick).unwrap().foam().unwrap();
        let expected:Vec<Vec<[f64;2]>>=serde_json::from_str(include_str!("../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/NEW_BOX_V11/BOX_GRBRICK/processed_loading_tables.json")).unwrap();
        assert_eq!(foam.rates, vec![0., 0.01, 0.1, 1.]);
        assert_eq!(foam.densification_strain, 0.98);
        for (actual, expected) in foam.curves.iter().zip(&expected) {
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                for i in 0..2 {
                    assert!((a[i] - b[i]).abs() < 1e-12, "{a:?} != {b:?}");
                }
            }
        }
        assert_eq!(foam.curves.len(), expected.len());
    }
}
