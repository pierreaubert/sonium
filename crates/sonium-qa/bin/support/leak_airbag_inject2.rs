//! Original AIRBAG1 predefined gases and five-species INJECT2 card mapping.
//!
//! Preserves starter literal rounding and runtime two-endpoint mass-law sampling.
//! Chamber evolution and lagged porosity losses belong to the thermodynamic driver.

// Rust guideline compliant 2026-02-21
use sonium_qa::rad_parse::{CardKind, DeckCard, RadDeck, TypedCard};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Gas {
    pub(crate) molecular_mass: f64,
    /// CPA,CPB,CPC,CPD,CPE,CPF in cp(T)=a+bT+cT²+dT³+e/T²+fT⁴.
    pub(crate) cp: [f64; 6],
    pub(crate) universal: f64,
}
impl Gas {
    /// Maps the original selected predefined gas in kg/mm/ms working units.
    ///
    /// # Errors
    /// Rejects names outside the five original LEAK species.
    pub(crate) fn predefined(name: &str) -> Result<Self, String> {
        // HM_READ_MATGAS assigns default-REAL literals to my_real before conversion.
        let (mw, cp): (f32, [f32; 6]) = match name {
            "AIR" => (
                0.02896,
                [26.789065, 7.7213e-3, -1.8027e-6, 1.4705e-10, 1.1359e4, 0.],
            ),
            "N2" => (
                0.02801,
                [26.092, 8.2188e-3, -1.9761e-6, 1.5927e-10, 4.4434e4, 0.],
            ),
            "CO2" => (
                0.04401,
                [24.99735, 5.5187e-2, -3.3691e-5, 7.9484e-9, -1.3664e5, 0.],
            ),
            "H2O" => (
                0.01802,
                [30.092, 6.8325e-3, 6.7934e-6, -2.5345e-9, 8.2139e4, 0.],
            ),
            "H2" => (
                0.00202,
                [33.066178, -1.1363e-2, 1.1433e-5, -2.7729e-9, -1.5856e5, 0.],
            ),
            _ => return Err("unsupported original predefined gas".into()),
        };
        let molecular_mass = mw as f64;
        // Preserve the starter's SI-to-working-unit product order.
        let length = 0.001_f64;
        let time = 0.001_f64;
        let cp_scale = length * length / (time * time);
        let universal = (8.314472_f32 as f64) / 1. / length / length * (time * time);
        let cp = cp.map(|v| (v as f64) / molecular_mass * 1. / cp_scale);
        Ok(Self {
            molecular_mass,
            cp,
            universal,
        })
    }
    pub(crate) fn constant(self) -> f64 {
        self.universal / self.molecular_mass
    }
    pub(crate) fn cp_at(self, t: f64) -> f64 {
        let [a, b, c, d, e, f] = self.cp;
        a + b * t + c * t * t + d * t * t * t + e / (t * t) + f * t * t * t * t
    }
    pub(crate) fn enthalpy(self, t: f64) -> f64 {
        let [a, b, c, d, e, f] = self.cp;
        t * (a + 0.5 * b * t + (1. / 3.) * c * t * t + 0.25 * d * t * t * t - e / (t * t)
            + 0.2 * f * t * t * t * t)
    }
}
#[derive(Debug, Clone)]
pub(crate) struct Curve {
    pub(crate) points: Vec<[f64; 2]>,
}
impl Curve {
    /// Validates a finite piecewise-linear original function.
    ///
    /// # Errors
    /// Rejects an empty table, nonfinite values or unordered abscissae.
    pub(crate) fn new(points: Vec<[f64; 2]>) -> Result<Self, String> {
        if points.is_empty()
            || points.iter().flatten().any(|v| !v.is_finite())
            || points.windows(2).any(|p| p[0][0] >= p[1][0])
        {
            return Err("invalid original injector function".into());
        }
        Ok(Self { points })
    }
    /// Evaluates FINTER's regular table branch with nearest-endpoint rounding.
    ///
    /// # Errors
    /// Rejects nonfinite query or overflowing interpolation.
    pub(crate) fn evaluate(&self, x: f64) -> Result<f64, String> {
        if !x.is_finite() {
            return Err("invalid injector function argument".into());
        }
        if self.points.len() == 1 {
            return Ok(self.points[0][1]);
        }
        let hi = self.points[1..]
            .iter()
            .position(|p| p[0] >= x)
            .map_or(self.points.len() - 1, |i| i + 1);
        let [x0, y0] = self.points[hi - 1];
        let [x1, y1] = self.points[hi];
        let dx1 = x - x0;
        let dx2 = x1 - x;
        let div = (x1 - x0).max(1e-16);
        let slope = (y1 - y0) / div;
        let y = if dx1 <= dx2 {
            y0 + dx1 * slope
        } else {
            y1 - dx2 * slope
        };
        if !y.is_finite() {
            return Err("overflowing injector interpolation".into());
        }
        Ok(y)
    }
}
#[derive(Debug, Clone)]
pub(crate) struct Injector {
    pub(crate) gases: [Gas; 5],
    pub(crate) molar_fractions: [f64; 5],
    pub(crate) mass_law: Curve,
    pub(crate) temperature_law: Curve,
    pub(crate) mass_scale: f64,
    pub(crate) temperature_scale: f64,
    pub(crate) time_scale: f64,
    pub(crate) start: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    pub(crate) mixture_molecular_mass: f64,
    pub(crate) mass_levels: [f64; 5],
    pub(crate) enthalpies: [f64; 5],
}
impl Injector {
    /// Samples the original cumulative INJECT2 mass levels and inlet enthalpies.
    ///
    /// The source averages both function endpoints, replacing a nonpositive
    /// preceding relative time with the current one. Species mass fractions
    /// follow molecular mass times molar fraction divided by mixture mass.
    ///
    /// # Errors
    /// Rejects invalid time, scales, composition or nonfinite function output.
    pub(crate) fn sample(&self, time: f64, dt: f64) -> Result<Sample, String> {
        if !time.is_finite()
            || !dt.is_finite()
            || dt < 0.
            || !self.start.is_finite()
            || [self.mass_scale, self.temperature_scale, self.time_scale]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
            || self
                .molar_fractions
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("invalid original injector sample input".into());
        }
        let mut mixture = 0.;
        for (g, f) in self.gases.iter().zip(self.molar_fractions) {
            mixture += g.molecular_mass * f;
        }
        if !mixture.is_finite() || mixture <= 0. {
            return Err("invalid original injector mixture".into());
        }
        let mut out = Sample {
            mixture_molecular_mass: mixture,
            mass_levels: [0.; 5],
            enthalpies: [0.; 5],
        };
        if time < self.start {
            return Ok(out);
        }
        let current = (time - self.start) / self.time_scale;
        let previous = (time - dt - self.start) / self.time_scale;
        let previous = if previous <= 0. { current } else { previous };
        let temperature = self.temperature_scale * self.temperature_law.evaluate(current)?;
        if temperature <= 0. || !temperature.is_finite() {
            return Err("invalid original injector temperature".into());
        }
        let level = 0.5
            * self.mass_scale
            * (self.mass_law.evaluate(current)? + self.mass_law.evaluate(previous)?);
        for i in 0..5 {
            out.mass_levels[i] =
                level * self.gases[i].molecular_mass * self.molar_fractions[i] / mixture;
            out.enthalpies[i] = self.gases[i].enthalpy(temperature);
        }
        if out
            .mass_levels
            .iter()
            .chain(&out.enthalpies)
            .any(|v| !v.is_finite())
        {
            return Err("overflowing original injector sample".into());
        }
        Ok(out)
    }
}
#[derive(Debug, Clone)]
pub(crate) struct Configuration {
    pub(crate) initial_gas: Gas,
    pub(crate) injector: Injector,
    pub(crate) surface: i64,
    pub(crate) external_pressure: f64,
    pub(crate) temperature: f64,
    pub(crate) viscosity: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct InitialGas {
    pub(crate) gamma: f64,
    pub(crate) constant: f64,
    pub(crate) mass: f64,
    pub(crate) enthalpy: f64,
    pub(crate) volume_allowance: f64,
}
fn card(deck: &RadDeck, kind: CardKind, id: i64) -> Result<&DeckCard, String> {
    let c: Vec<_> = deck
        .cards
        .iter()
        .filter(|c| c.kind == kind && c.id == Some(id))
        .collect();
    if c.len() != 1 {
        return Err(format!("missing or ambiguous gas card {kind}/{id}"));
    }
    Ok(c[0])
}
fn number(c: &DeckCard, row: usize, col: usize) -> Result<f64, String> {
    c.fields
        .get(row)
        .and_then(|r| r.get(col))
        .ok_or_else(|| "missing original gas field".to_string())?
        .parse()
        .map_err(|_| "invalid original gas scalar".to_string())
}
fn integer(c: &DeckCard, row: usize, col: usize) -> Result<i64, String> {
    c.fields
        .get(row)
        .and_then(|r| r.get(col))
        .ok_or_else(|| "missing original gas identifier".to_string())?
        .parse()
        .map_err(|_| "invalid original gas identifier".to_string())
}
fn gas(deck: &RadDeck, id: i64) -> Result<Gas, String> {
    let c = card(deck, CardKind::MatGasPredef, id)?;
    let name = c
        .fields
        .first()
        .and_then(|r| r.first())
        .ok_or("missing predefined gas name")?;
    Gas::predefined(name)
}
fn curve(deck: &RadDeck, id: i64) -> Result<Curve, String> {
    let c = card(deck, CardKind::Funct, id)?;
    let points = c
        .fields
        .iter()
        .map(|r| {
            if r.len() != 2 {
                return Err("unsupported original injector function row".to_string());
            }
            Ok([
                r[0].parse().map_err(|_| "invalid injector abscissa")?,
                r[1].parse().map_err(|_| "invalid injector ordinate")?,
            ])
        })
        .collect::<Result<_, String>>()?;
    Curve::new(points)
}
impl Configuration {
    /// Parses the selected original AIRBAG1/INJECT2 branch from the physical deck.
    ///
    /// # Errors
    /// Rejects different working units, multiple/directional injectors, variable
    /// molar fractions, nondefault scales or unsupported equilibrium controls.
    pub(crate) fn from_deck(deck: &RadDeck) -> Result<Self, String> {
        let begins: Vec<_> = deck
            .cards
            .iter()
            .filter_map(|c| {
                if let Some(TypedCard::Begin(b)) = &c.typed {
                    Some(b)
                } else {
                    None
                }
            })
            .collect();
        let expected = ["kg".to_string(), "mm".to_string(), "ms".to_string()];
        if begins.len() != 1
            || begins[0].input.as_ref() != Some(&expected)
            || begins[0].work.as_ref() != Some(&expected)
        {
            return Err("unsupported original gas working units".into());
        }
        let c = card(deck, CardKind::MonvolAirbag1, 1)?;
        if integer(c, 3, 0)? != 1
            || integer(c, 2, 4)? != 0
            || (0..5).any(|i| number(c, 1, i).map_or(true, |v| v != 0. && v != 1.))
            || (2..6).any(|i| number(c, 4, i) != Ok(0.))
        {
            return Err("unsupported original AIRBAG1 controls".into());
        }
        let property = card(deck, CardKind::PropInject2, integer(c, 4, 0)?)?;
        if integer(property, 0, 0)? != 5 || integer(property, 0, 1)? != 0 {
            return Err("unsupported original INJECT2 controls".into());
        }
        let mut gases = Vec::new();
        let mut fractions = [0.; 5];
        for (i, f) in fractions.iter_mut().enumerate() {
            if integer(property, 2 + i, 2)? != 0 {
                return Err("variable injector molar fractions are unsupported".into());
            }
            gases.push(gas(deck, integer(property, 2 + i, 0)?)?);
            *f = number(property, 2 + i, 1)?;
        }
        if fractions.iter().any(|v| !v.is_finite() || *v < 0.)
            || (fractions.iter().sum::<f64>() - 1.).abs() > 1e-14
        {
            return Err("invalid original injector molar fractions".into());
        }
        let default_scale = |column| -> Result<f64, String> {
            let v = number(property, 1, column)?;
            if !v.is_finite() || v < 0. {
                return Err("invalid injector scale".into());
            }
            Ok(if v == 0. { 1. } else { v })
        };
        let sensor = card(deck, CardKind::SensorTime, integer(c, 4, 1)?)?;
        let temperature = number(c, 2, 3)?;
        let temperature = if temperature == 0. { 295. } else { temperature };
        let external_pressure = number(c, 2, 2)?;
        let viscosity = number(c, 2, 1)?;
        // HM_READ_MONVOL_TYPE7 selects EM02 when the input Mu is zero.
        let viscosity = if viscosity == 0. { 0.01 } else { viscosity };
        if !temperature.is_finite()
            || temperature <= 0.
            || !external_pressure.is_finite()
            || external_pressure <= 0.
            || !viscosity.is_finite()
            || viscosity < 0.
        {
            return Err("invalid original gas initialization parameters".into());
        }
        let injector = Injector {
            gases: gases.try_into().map_err(|_| "injector species count")?,
            molar_fractions: fractions,
            mass_law: curve(deck, integer(property, 1, 0)?)?,
            temperature_law: curve(deck, integer(property, 1, 1)?)?,
            mass_scale: default_scale(2)?,
            temperature_scale: default_scale(3)?,
            time_scale: default_scale(4)?,
            start: number(sensor, 0, 0)?,
        };
        injector.sample(injector.start, 0.)?;
        Ok(Self {
            initial_gas: gas(deck, integer(c, 2, 0)?)?,
            injector,
            surface: integer(c, 0, 0)?,
            external_pressure,
            temperature,
            viscosity,
        })
    }
    /// Computes the original equilibrium initial gas state from surface geometry.
    ///
    /// # Errors
    /// Rejects nonpositive geometry or nonfinite/unstable derived caloric state.
    pub(crate) fn initial(&self, volume: f64, area: f64) -> Result<InitialGas, String> {
        if [volume, area].iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err("invalid original gas geometry".into());
        }
        let volume_allowance = (1e-4 * area.powf(1.5) - volume.abs()).max(0.);
        let gas = self.initial_gas;
        let t = self.temperature;
        let t2 = t * t;
        let constant = gas.constant();
        let cp = gas.cp_at(t);
        let gamma = cp / (cp - constant);
        let mass = self.external_pressure * (volume + volume_allowance) / (constant * t);
        let [a, b, c, d, e, f] = gas.cp;
        let energy = t * (a + 0.5 * b * t + (1. / 3.) * c * t2 - constant);
        let energy = energy + 0.25 * d * t2 * t2 - e / t + 0.2 * f * t2 * t2 * t;
        let enthalpy = energy + constant * t;
        if [volume_allowance, constant, gamma, mass, enthalpy]
            .iter()
            .any(|v| !v.is_finite())
            || gamma <= 1.
            || mass <= 0.
        {
            return Err("invalid derived original gas state".into());
        }
        Ok(InitialGas {
            gamma,
            constant,
            mass,
            enthalpy,
            volume_allowance,
        })
    }
}
