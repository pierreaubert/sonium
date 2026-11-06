//! Analytic LAW58 yarn crimp, coupled tension, damping, and reference stress.
//!
//! This point law implements the no-hysteresis, untabulated FABR_A path.
//! The shell caller supplies convected yarn increments, total shear tangent,
//! shell strain trace, and geometry. It must also assemble forces and work.
//! Tabulated curves and hysteretic unloading require a separate implementation.

// Rust guideline compliant 2026-10-09

/// Physical analytic FABR_A material parameters.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58Card {
    /// Warp and weft tensile moduli.
    pub young: [f64; 2],
    /// Warp and weft quadratic force softening coefficients.
    pub softening: [f64; 2],
    /// Yarn bending reduction factor.
    pub flex: f64,
    /// Initial and post-locking shear moduli.
    pub shear: [f64; 2],
    /// Shear locking angle in degrees, strictly between zero and ninety.
    pub locking_angle: f64,
    /// Fiber viscosity coefficient.
    pub damping: f64,
    /// Warp and weft yarn counts per unit transverse length.
    pub yarn_count: [u32; 2],
    /// Initial relative yarn crimp elongations.
    pub crimp: [f64; 2],
    /// Minimum relative area for elastic stress attenuation.
    pub minimum_area: f64,
    /// Initial stress release factor during unloading.
    pub zero_stress: f64,
}

/// Committed state of one analytic LAW58 integration point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fabric58State {
    /// Physical elastic stress `[xx, yy, xy, yz, zx]` after attenuation.
    pub stress: [f64; 5],
    /// Unscaled engineering yarn stresses before reference subtraction.
    pub yarn_stress: [f64; 2],
    /// Elastic shear before reference subtraction and attenuation.
    pub shear_stress: f64,
    /// Accumulated true strains along the two convected yarns.
    pub strain: [f64; 2],
    /// Total tangent of the current yarn shear angle.
    pub shear_tangent: f64,
    /// Warp and weft crimp spring deflections.
    pub crimp: [f64; 2],
    /// Initial unshifted shear stress from the material axes.
    pub initial_shear_stress: f64,
    /// Membrane stresses retained for reference-state subtraction.
    pub reference_stress: [f64; 3],
    /// Initial characteristic element length.
    pub characteristic_length: f64,
    /// Current warp and weft fiber lengths.
    pub yarn_length: [f64; 2],
    /// QBAT warp attenuation, between zero and one.
    pub warp: f64,
}

/// Caller kinematics and geometry for a single accepted material update.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58Step {
    /// Incremental true yarn strains, total shear tangent, and transverse shear increments.
    pub increment: [f64; 5],
    /// Total shell normal strains, whose sum supplies the shell strain trace.
    pub shell_strain: [f64; 2],
    /// Force epoch time.
    pub time: f64,
    /// Time before which reference stresses are retained without elastic force.
    pub reference_start: f64,
    /// Nonnegative timestep; zero selects the initial force evaluation.
    pub dt: f64,
    /// Positive physical density.
    pub density: f64,
    /// Positive current shell area.
    pub area: f64,
    /// Positive integration layer thickness.
    pub layer_thickness: f64,
    /// Positive current characteristic element length.
    pub characteristic_length: f64,
    /// Transverse shear correction supplied by the shell caller.
    pub shear_factor: f64,
    /// Whether this is the single-point QBAT path with warp attenuation.
    pub single_point: bool,
}

/// Elastic and viscous LAW58 stresses with timestep stability data.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58Response {
    /// Physical elastic stress `[xx, yy, xy, yz, zx]`.
    pub stress: [f64; 5],
    /// Viscous stress in the same component order, reported separately.
    pub viscous_stress: [f64; 5],
    /// Elastic sound speed including current yarn geometry.
    pub sound_speed: f64,
    /// Maximum yarn damping modulus.
    pub maximum_viscosity: f64,
}

/// Processed analytic LAW58 material with independent yarn crimp mechanics.
#[derive(Debug, Clone, Copy)]
pub struct ExplicitFabric58 {
    card: Fabric58Card,
    span: [f64; 2],
    length: [f64; 2],
    height: [f64; 2],
    stiffness: [f64; 2],
    softening: [f64; 2],
    bending: [f64; 2],
    locking_tangent: f64,
    locking_shear: f64,
    locking_offset: f64,
}

impl ExplicitFabric58 {
    /// Processes an analytic material card into yarn and shear coefficients.
    ///
    /// # Errors
    /// Rejects nonfinite or inadmissible parameters and overflowing coefficients.
    pub fn new(card: Fabric58Card) -> Result<Self, String> {
        let positive = [
            card.young[0],
            card.young[1],
            card.flex,
            card.shear[0],
            card.shear[1],
            card.crimp[0],
            card.crimp[1],
        ];
        let nonnegative = [
            card.softening[0],
            card.softening[1],
            card.damping,
            card.minimum_area,
            card.zero_stress,
        ];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.)
            || nonnegative.iter().any(|v| !v.is_finite() || *v < 0.)
            || card.yarn_count.contains(&0)
            || !card.locking_angle.is_finite()
            || !(0. ..90.).contains(&card.locking_angle)
            || card.locking_angle == 0.
        {
            return Err("invalid analytic LAW58 material card".into());
        }
        let span = [
            1. / f64::from(card.yarn_count[1]),
            1. / f64::from(card.yarn_count[0]),
        ];
        let length = std::array::from_fn(|d| span[d] * (1. + card.crimp[d]));
        let height = std::array::from_fn(|d| (length[d] * length[d] - span[d] * span[d]).sqrt());
        let stiffness = std::array::from_fn(|d| card.young[d] / f64::from(card.yarn_count[d]));
        let softening = std::array::from_fn(|d| card.softening[d] / f64::from(card.yarn_count[d]));
        let bending = std::array::from_fn(|d| card.flex * stiffness[d] * height[d] / length[d]);
        let locking_tangent = (card.locking_angle * std::f64::consts::PI / 180.).tan();
        let locking_shear = card.shear[1] / (1. + locking_tangent * locking_tangent);
        let locking_offset = locking_tangent * (card.shear[0] - locking_shear);
        if span
            .iter()
            .chain(&length)
            .chain(&height)
            .chain(&stiffness)
            .chain(&softening)
            .chain(&bending)
            .chain([&locking_tangent, &locking_shear, &locking_offset])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing analytic LAW58 coefficients".into());
        }
        Ok(Self {
            card,
            span,
            length,
            height,
            stiffness,
            softening,
            bending,
            locking_tangent,
            locking_shear,
            locking_offset,
        })
    }

    /// Initializes orthogonal or skewed yarns without applying reference deformation.
    ///
    /// Geometry-based material-axis construction and reference folding belong to
    /// the shell initializer. This operation receives their shear tangent and length.
    ///
    /// # Errors
    /// Rejects invalid geometry or overflowing initial shear stress.
    pub fn initialize(&self, shear_tangent: f64, length: f64) -> Result<Fabric58State, String> {
        let initial_shear_stress = shear_tangent * self.card.shear[0];
        if !shear_tangent.is_finite()
            || !length.is_finite()
            || length <= 0.
            || !initial_shear_stress.is_finite()
        {
            return Err("invalid LAW58 initial geometry".into());
        }
        Ok(Fabric58State {
            stress: [0.; 5],
            yarn_stress: [0.; 2],
            shear_stress: 0.,
            strain: [0.; 2],
            shear_tangent,
            crimp: [0.; 2],
            initial_shear_stress,
            reference_stress: [0.; 3],
            characteristic_length: length,
            yarn_length: [0.; 2],
            warp: 1.,
        })
    }

    fn fiber(&self, d: usize, elongation: f64) -> (f64, f64) {
        self.fiber_with_cap(d, elongation, 1e30)
    }

    fn fiber_with_cap(&self, d: usize, elongation: f64, unsoftened_cap: f64) -> (f64, f64) {
        // The source caps its quadratic force where its derivative reaches zero.
        let cap = if self.softening[d] == 0. {
            unsoftened_cap
        } else {
            self.stiffness[d] / self.softening[d]
        };
        if elongation >= cap {
            (0.5 * self.stiffness[d] * cap, 0.)
        } else {
            (
                (self.stiffness[d] - 0.5 * self.softening[d] * elongation) * elongation,
                self.stiffness[d] - self.softening[d] * elongation,
            )
        }
    }

    fn solve_crimp(
        &self,
        old: [f64; 2],
        span: [f64; 2],
        viscosity: [f64; 2],
        iterations: usize,
        fiber_cap: f64,
    ) -> [f64; 2] {
        let mut crimp = old;
        let mut change = [0.; 2];
        for _ in 0..iterations {
            for d in 0..2 {
                let height = self.height[d] + crimp[d];
                let length = (span[d] * span[d] + height * height).sqrt();
                let inverse_length = 1. / length;
                let sine = height * inverse_length;
                let (force, tangent) = self.fiber_with_cap(d, length - self.length[d], fiber_cap);
                let residual =
                    self.bending[d] * crimp[d] + force * height / length + viscosity[d] * change[d];
                let derivative = self.bending[d]
                    + tangent * sine * sine
                    + force * inverse_length * (1. - sine * sine)
                    + viscosity[d];
                crimp[d] -= residual / derivative;
                change[d] = crimp[d] - old[d];
            }
        }
        if crimp[0] + crimp[1] < 0. {
            let old = 0.5 * (old[0] - old[1]);
            let mut y = old;
            let mut dy = 0.;
            for _ in 0..iterations {
                let height = [self.height[0] + y, self.height[1] - y];
                let length: [f64; 2] =
                    std::array::from_fn(|d| (span[d] * span[d] + height[d] * height[d]).sqrt());
                let inverse_length = length.map(|v| 1. / v);
                let sine: [f64; 2] = std::array::from_fn(|d| height[d] * inverse_length[d]);
                let fiber: [(f64, f64); 2] = std::array::from_fn(|d| {
                    self.fiber_with_cap(d, length[d] - self.length[d], fiber_cap)
                });
                let residual = (self.bending[0] + self.bending[1]) * y + fiber[0].0 * sine[0]
                    - fiber[1].0 * sine[1]
                    + (viscosity[0] + viscosity[1]) * dy;
                // Preserve the sequential Newton derivative in CM58_REFSTA/SIGEPS58C.
                let derivative = self.bending[0]
                    + self.bending[1]
                    + fiber[0].1 * sine[0] * sine[0]
                    + fiber[0].0 * inverse_length[0] * (1. - sine[0] * sine[0])
                    + fiber[1].1 * sine[1] * sine[1]
                    + fiber[1].0 * inverse_length[1] * (1. - sine[1] * sine[1])
                    + viscosity[0]
                    + viscosity[1];
                y -= residual / derivative;
                // Preserve the source's order: displacement change precedes clamping.
                dy = y - old;
                y = if y > 0. {
                    y.min(self.height[1])
                } else {
                    y.max(-self.height[0])
                };
            }
            crimp = [y, -y];
        }
        crimp
    }

    /// Advances the distinct undamped reference preload and returns unshifted membrane stress.
    ///
    /// `yarn_increment` contains two incremental true yarn strains and the
    /// current total shear tangent. `shell_strain` supplies the shell strain
    /// trace. The caller transforms stresses and integrates reference work.
    ///
    /// CM58_REFSTA uses five undamped Newton iterations, its own transverse
    /// stretch floor, and a different force cap from the runtime update. It
    /// updates strain/crimp/reference offsets while leaving runtime stress,
    /// yarn stress and yarn-length observation histories untouched.
    ///
    /// # Errors
    /// Rejects invalid inputs or nonfinite responses without changing the state.
    pub fn reference_update(
        &self,
        state: &mut Fabric58State,
        yarn_increment: [f64; 3],
        shell_strain: [f64; 2],
    ) -> Result<[f64; 3], String> {
        if yarn_increment
            .iter()
            .chain(&shell_strain)
            .chain(&state.strain)
            .chain(&state.crimp)
            .chain([&state.initial_shear_stress])
            .any(|v| !v.is_finite())
        {
            return Err("invalid LAW58 reference preload inputs".into());
        }
        let mut next = *state;
        next.strain = std::array::from_fn(|d| state.strain[d] + yarn_increment[d]);
        let engineering = next.strain.map(|v| v.exp() - 1.);
        let span: [f64; 2] = std::array::from_fn(|d| self.span[d] * (1. + engineering[d]));
        // CM58_REFSTA uses EP20, versus EP30 in SIGEPS58C.
        next.crimp = self.solve_crimp(state.crimp, span, [0.; 2], 5, 1e20);
        let length: [f64; 2] = std::array::from_fn(|d| {
            let height = self.height[d] + next.crimp[d];
            (span[d] * span[d] + height * height).sqrt()
        });
        let trace = (shell_strain[0] + shell_strain[1]).exp();
        let stress: [f64; 2] = std::array::from_fn(|d| {
            let ratio = if trace != 0. {
                let transverse = trace / (engineering[d] + 1.).max(1e-6);
                f64::from(self.card.yarn_count[d]) / transverse
            } else {
                0.
            };
            let force = self.fiber_with_cap(d, length[d] - self.length[d], 1e20).0;
            ratio * force * span[d] / length[d]
        });
        let tan = yarn_increment[2];
        let shear = if tan > self.locking_tangent {
            self.locking_shear * tan + self.locking_offset - state.initial_shear_stress
        } else if tan < -self.locking_tangent {
            self.locking_shear * tan - self.locking_offset - state.initial_shear_stress
        } else {
            self.card.shear[0] * tan - state.initial_shear_stress
        };
        let response = [stress[0], stress[1], shear];
        if response
            .iter()
            .chain(&next.strain)
            .chain(&next.crimp)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite LAW58 reference preload response".into());
        }
        next.shear_tangent = tan;
        if self.card.zero_stress != 0. {
            next.reference_stress = response;
        }
        *state = next;
        Ok(response)
    }

    /// Commits one convected-yarn update, preserving state if the update fails.
    ///
    /// The three fixed Newton iterations, coupled tensile crimp constraint,
    /// current-mass damping, zero-stress release and attenuation follow SIGEPS58C.
    /// Shear input is a total angle tangent, unlike the normal yarn increments.
    ///
    /// # Errors
    /// Rejects invalid kinematics, geometry, state, or nonfinite derived stresses.
    pub fn update(
        &self,
        state: &mut Fabric58State,
        step: Fabric58Step,
    ) -> Result<Fabric58Response, String> {
        let positive = [
            step.density,
            step.area,
            step.layer_thickness,
            step.characteristic_length,
            state.characteristic_length,
        ];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !step.dt.is_finite()
            || step.dt < 0.
            || step
                .increment
                .iter()
                .chain(&step.shell_strain)
                .chain([
                    &step.time,
                    &step.reference_start,
                    &step.shear_factor,
                    &state.warp,
                ])
                .any(|v| !v.is_finite())
            || !(0. ..=1.).contains(&state.warp)
            || step.shear_factor < 0.
            || state
                .stress
                .iter()
                .chain(&state.strain)
                .chain(&state.crimp)
                .chain(&state.reference_stress)
                .any(|v| !v.is_finite())
            || !state.initial_shear_stress.is_finite()
        {
            return Err("invalid LAW58 point update".into());
        }
        let mut next = *state;
        let mut increment = step.increment;
        if step.single_point && state.warp != 1. {
            increment[0] *= state.warp;
            increment[1] *= state.warp;
            increment[2] = state.initial_shear_stress / self.card.shear[0] * (1. - state.warp)
                + increment[2] * state.warp;
        }
        next.strain = std::array::from_fn(|d| state.strain[d] + increment[d]);
        // Keep exp(x)-1 and 1+epsilon as separate operations, as in the source.
        let engineering = next.strain.map(|v| v.exp() - 1.);
        let span: [f64; 2] = std::array::from_fn(|d| self.span[d] * (1. + engineering[d]));
        let inverse_dt = step.dt / (step.dt * step.dt).max(1e-20);
        let mass = step.density * step.area * step.layer_thickness * 0.25;
        let viscosity: [f64; 2] = self
            .bending
            .map(|k| (mass * k).sqrt() * inverse_dt * (1. / 3.));
        // Runtime uses three damped iterations; preload uses five undamped ones.
        let crimp = self.solve_crimp(state.crimp, span, viscosity, 3, 1e30);
        next.crimp = crimp;
        let length: [f64; 2] = std::array::from_fn(|d| {
            let height = self.height[d] + crimp[d];
            (span[d] * span[d] + height * height).sqrt()
        });
        next.yarn_length = length;
        next.yarn_stress = std::array::from_fn(|d| {
            self.fiber(d, length[d] - self.length[d]).0 * span[d] / length[d]
        });
        let trace = (step.shell_strain[0] + step.shell_strain[1]).exp();
        let transverse: [f64; 2] =
            std::array::from_fn(|d| (trace / (engineering[d] + 1.)).max(1e-6));
        let ratio: [f64; 2] =
            std::array::from_fn(|d| f64::from(self.card.yarn_count[d]) / transverse[d]);
        let tan = increment[2];
        let (mut shear, shear_tangent) = if tan > self.locking_tangent {
            (
                self.locking_shear * tan + self.locking_offset,
                self.locking_shear,
            )
        } else if tan < -self.locking_tangent {
            (
                self.locking_shear * tan - self.locking_offset,
                self.locking_shear,
            )
        } else {
            (self.card.shear[0] * tan, self.card.shear[0])
        };
        shear -= state.initial_shear_stress;
        next.shear_tangent = tan;
        next.shear_stress = shear;
        let transverse_shear = self.card.shear[0] * step.shear_factor;
        let mut stress = [
            next.yarn_stress[0] * ratio[0],
            next.yarn_stress[1] * ratio[1],
            shear,
            state.stress[3] + transverse_shear * increment[3],
            state.stress[4] + transverse_shear * increment[4],
        ];
        let damping = (step.density * step.area * step.layer_thickness * 0.5).sqrt();
        let viscous_modulus: [f64; 2] = std::array::from_fn(|d| {
            self.card.damping
                * damping
                * (f64::from(self.card.yarn_count[d]) * self.stiffness[d]).sqrt()
        });
        let viscous_stress = [
            inverse_dt * increment[0] * viscous_modulus[0],
            inverse_dt * increment[1] * viscous_modulus[1],
            0.,
            0.,
            0.,
        ];
        // SIGEPS58C forms TAN2 before multiplying it by the shear tangent.
        let tan_squared = tan * tan;
        let sine = tan / (1. + tan_squared).sqrt();
        let stiffness = (self.stiffness[0] * ratio[0]).max(self.stiffness[1] * ratio[1])
            * (1. + sine)
            + shear_tangent * tan_squared;
        let minimum_length = (length[0] / self.length[0]).min(length[1] / self.length[1])
            * state.characteristic_length;
        let mut sound_speed =
            (stiffness / step.density).sqrt() * step.characteristic_length / minimum_length;
        if self.card.zero_stress != 0. {
            if step.time <= step.reference_start {
                next.reference_stress.copy_from_slice(&stress[..3]);
                stress[..3].fill(0.);
            } else {
                for (d, value) in stress[..3].iter_mut().enumerate() {
                    let difference = *value - state.stress[d] - state.reference_stress[d];
                    if state.reference_stress[d] > 0. && difference < 0. {
                        next.reference_stress[d] = (state.reference_stress[d]
                            + self.card.zero_stress * difference)
                            .max(0.);
                    } else if state.reference_stress[d] < 0. && difference > 0. {
                        next.reference_stress[d] = (state.reference_stress[d]
                            + self.card.zero_stress * difference)
                            .min(0.);
                    }
                    *value -= next.reference_stress[d];
                }
            }
        }
        if self.card.minimum_area > 0. {
            let end = 1. + 0.5 * (self.card.minimum_area - 1.);
            let inverse = if end > self.card.minimum_area {
                1. / (end - self.card.minimum_area)
            } else {
                0.
            };
            let factor = ((1. + engineering[0] + engineering[1] - self.card.minimum_area)
                * inverse)
                .clamp(0., 1.);
            stress = stress.map(|v| v * factor);
        }
        if step.single_point && state.warp != 1. {
            for v in &mut stress[..3] {
                *v *= state.warp;
            }
            if state.warp < 0.01 {
                sound_speed = (2. * self.stiffness[0].max(self.stiffness[1]) / step.density).sqrt();
            }
        }
        if stress
            .iter()
            .chain(&viscous_stress)
            .chain(&next.strain)
            .chain(&next.crimp)
            .chain(&next.reference_stress)
            .chain(&next.yarn_stress)
            .chain(&next.yarn_length)
            .chain(&viscous_modulus)
            .chain([&sound_speed, &next.shear_stress])
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite LAW58 material response".into());
        }
        next.stress = stress;
        *state = next;
        Ok(Fabric58Response {
            stress,
            viscous_stress,
            sound_speed,
            maximum_viscosity: viscous_modulus[0].max(viscous_modulus[1]),
        })
    }
}
