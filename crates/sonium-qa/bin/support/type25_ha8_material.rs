//! Eight-point HA8 LAW2 and failure evolution for the original TYPE25 aluminum.
//!
//! Contact topology and motion remain caller operations.
//! This does not claim full original hexahedral transient qualification.

// Rust guideline compliant 2026-10-09
use super::{
    failure::{ElementFailure, FailureUpdate},
    frame::Frame,
    ha8::{self, VolumeState},
};
use sonium_fem::physics::solid::plasticity::law2_solid::ExplicitLaw2Solid;

// Original /MAT/PLAS_JOHNS/1, in the deck's kg/mm/ms units.
const RHO: f64 = 2.7e-6;
const YOUNG: f64 = 70.;
const SHEAR: f64 = 35.;
const BULK: f64 = 70. / 3.;

fn pressure_from_density(density: f64) -> f64 {
    // Actual original IRESP=0 selects MMAIN's LAW2 compatibility branch.
    // SRHO3's volume-ratio compression belongs to the separate IRESP=1 path.
    BULK * (density / RHO - 1.)
}

/// MQVISCB's active explicit bulk pressure, independent of timestep DELTAX.
fn bulk_viscosity(
    density: f64,
    volume: f64,
    compression_rate: f64,
    activity: f64,
) -> Result<f64, &'static str> {
    if !density.is_finite()
        || density <= 0.
        || !volume.is_finite()
        || volume <= 0.
        || !compression_rate.is_finite()
        || !activity.is_finite()
        || !(0. ..=1.).contains(&activity)
    {
        return Err("invalid HA8 bulk viscosity input");
    }
    if activity < 1. {
        return Ok(0.);
    }
    // Original QA=1.1, QB=.05 and ONEP333=1.333. The volume is the
    // current Gauss-point volume, not centroid volume or the geometry length.
    let sound = ((1.333 * SHEAR + BULK) / RHO).sqrt();
    let compression = compression_rate.max(0.);
    let length = volume.powf(1. / 3.);
    let quadratic = (1.1 * 1.1) * compression;
    let pressure = density * compression * length * (quadratic * length + 0.05 * sound);
    if !pressure.is_finite() {
        return Err("HA8 bulk viscosity overflow");
    }
    Ok(pressure)
}

/// Persistent state at one of the original eight integration points.
#[derive(Clone, Copy, Debug)]
pub struct PointState {
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub volume: VolumeState,
    pub bulk_pressure: f64,
}

/// Source S8ZFINT3 point contributions to element-level output and feedback.
#[derive(Clone, Copy, Debug, Default)]
pub struct Averages {
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub density: f64,
    pub specific_energy: f64,
    pub bulk_pressure: f64,
}

impl Averages {
    /// Adds the source's centroid-normalized point contributions.
    ///
    /// Stress, plastic strain and density use OFF*V_current/V_centroid.
    /// Energy uses V_reference_point/V_reference_element without another OFF.
    /// These weights need not sum to one on a warped brick.
    ///
    /// # Errors
    /// Rejects invalid point states, activity, volumes and overflow.
    pub fn add(
        &mut self,
        point: &PointState,
        current_volume: f64,
        activity: f64,
        centroid_volume: f64,
        element_reference_volume: f64,
    ) -> Result<(), &'static str> {
        if !activity.is_finite()
            || !(0. ..=1.).contains(&activity)
            || [
                current_volume,
                centroid_volume,
                element_reference_volume,
                point.volume.reference_volume,
                point.volume.density,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.)
            || !point.plastic_strain.is_finite()
            || point.plastic_strain < 0.
            || !point.stress.iter().all(|x| x.is_finite())
            || !point.volume.specific_energy.is_finite()
            || !point.bulk_pressure.is_finite()
        {
            return Err("invalid HA8 point averaging input");
        }
        let weight = activity * current_volume / centroid_volume;
        let mut next = *self;
        for i in 0..6 {
            next.stress[i] += weight * point.stress[i];
        }
        next.plastic_strain += weight * point.plastic_strain;
        next.density += weight * point.volume.density;
        next.bulk_pressure += weight * point.bulk_pressure;
        next.specific_energy +=
            point.volume.specific_energy * point.volume.reference_volume / element_reference_volume;
        if !next
            .stress
            .iter()
            .chain(
                [
                    next.plastic_strain,
                    next.density,
                    next.specific_energy,
                    next.bulk_pressure,
                ]
                .iter(),
            )
            .all(|x| x.is_finite())
        {
            return Err("HA8 point averaging overflow");
        }
        *self = next;
        Ok(())
    }
}

/// All original HA8 point histories and the preceding element feedback.
#[derive(Clone, Debug)]
pub struct ElementState {
    pub points: [PointState; 8],
    pub averages: Averages,
    reference_volume: f64,
}

/// Coupled element forces and independent internal-energy observations.
#[derive(Debug)]
pub struct Response {
    /// Internal force in global coordinates, including source bulk viscosity.
    pub force: [[f64; 3]; 8],
    pub internal_energy: f64,
    pub effective_poisson: f64,
    /// Geometry lengths for source timestep stability, separate from viscosity AL.
    pub timestep_lengths: [f64; 8],
}

fn local_geometry(
    coordinates: &[[f64; 3]; 8],
) -> Result<(Frame, [[f64; 3]; 8], f64), &'static str> {
    let frame = Frame::new(coordinates)?;
    // Active SRCOOR3 rotates absolute gathered coordinates. Recentring at
    // node8 changes the source's cancellation once the frame deforms.
    let local = coordinates.map(|x| frame.local(x));
    let (_, volume) = ha8::centroid_geometry(&local)?;
    if !volume.is_finite() || volume <= 0. {
        return Err("invalid HA8 centroid volume");
    }
    Ok((frame, local, volume))
}

impl ElementState {
    /// Initializes all eight original active material points.
    ///
    /// # Errors
    /// Rejects nonfinite, inverted or degenerate geometry.
    pub fn new(coordinates: &[[f64; 3]; 8]) -> Result<Self, &'static str> {
        let (_, local, reference_volume) = local_geometry(coordinates)?;
        let operators = ha8::points(&local)?;
        let points = std::array::from_fn(|i| PointState {
            stress: [0.; 6],
            plastic_strain: 0.,
            volume: VolumeState {
                reference_volume: operators[i].volume,
                density: RHO,
                specific_energy: 0.,
            },
            bulk_pressure: 0.,
        });
        let mut averages = Averages::default();
        for point in ha8::VISIT_ORDER {
            averages.add(
                &points[point],
                operators[point].volume,
                1.,
                reference_volume,
                reference_volume,
            )?;
        }
        Ok(Self {
            points,
            averages,
            reference_volume,
        })
    }

    /// Advances all active HA8 material points and assembles their forces.
    ///
    /// The assumed Poisson coefficient uses the preceding element averages,
    /// matching S8ZSIGP3 before the Gauss loop. The caller supplies incoming
    /// point activities, then separately advances failure/deletion. Viscosity
    /// Timestep lengths follow the source's geometry and Gauss visit order.
    /// Bulk viscosity separately uses the current Gauss-volume cube root.
    /// Isotropic JCVT=2 uses identity material axes. Invalid
    /// input leaves every point history unchanged.
    ///
    /// # Errors
    /// Rejects inactive points (which require the separate deleted branch),
    /// invalid geometry, intervals, timestep lengths and nonfinite updates.
    pub fn advance(
        &mut self,
        coordinates: &[[f64; 3]; 8],
        velocity: &[[f64; 3]; 8],
        dt: f64,
        activity: [f64; 8],
    ) -> Result<Response, &'static str> {
        if activity.iter().any(|x| *x <= 0.) {
            return Err("inactive HA8 point requires coupled failure evolution");
        }
        self.advance_inner(coordinates, velocity, dt, activity, None)
    }

    /// Evolves material and point failure in the original source visit order.
    ///
    /// Each point enters with the running OFFL, advances material and work,
    /// then advances failure. Averages use outgoing OFF; current force retains
    /// incoming-scaled stress even on the positive-to-zero deletion visit.
    /// Both material and failure histories commit only after all visits succeed.
    /// This does not update contact topology or integrate nodal motion.
    ///
    /// # Errors
    /// Rejects invalid geometry, time, interval or point updates unchanged.
    pub fn advance_with_failure(
        &mut self,
        coordinates: &[[f64; 3]; 8],
        velocity: &[[f64; 3]; 8],
        dt: f64,
        failure: &mut ElementFailure,
        time: f64,
    ) -> Result<(Response, FailureUpdate), &'static str> {
        if !time.is_finite() {
            return Err("invalid HA8 failure time");
        }
        let incoming = failure.activity();
        let mut next = *failure;
        next.reset_interval();
        if incoming == 0. {
            if !dt.is_finite()
                || dt <= 0.
                || coordinates
                    .iter()
                    .flatten()
                    .chain(velocity.iter().flatten())
                    .any(|v| !v.is_finite())
            {
                return Err("invalid deleted HA8 material input");
            }
            // Fully deleted solids no longer supply constitutive stiffness or
            // Jacobian admissibility. Their free nodes may invert the abandoned
            // geometry while mass and previously accumulated work remain present.
            let internal_energy: f64 = ha8::VISIT_ORDER
                .into_iter()
                .map(|i| {
                    self.points[i].volume.specific_energy * self.points[i].volume.reference_volume
                })
                .sum();
            if !internal_energy.is_finite() {
                return Err("deleted HA8 energy overflow");
            }
            let update = next.advance([[0.; 6]; 8], [0.; 8], dt, time)?;
            for point in &mut self.points {
                point.stress = [0.; 6];
                point.bulk_pressure = 0.;
            }
            self.averages = Averages {
                specific_energy: internal_energy / self.reference_volume,
                ..Default::default()
            };
            *failure = next;
            return Ok((
                Response {
                    force: [[0.; 3]; 8],
                    internal_energy,
                    // No inactive-element stability or material-feedback contribution.
                    effective_poisson: 0.,
                    timestep_lengths: [0.; 8],
                },
                update,
            ));
        }
        let response = self.advance_inner(
            coordinates,
            velocity,
            dt,
            [incoming; 8],
            Some((&mut next, time)),
        )?;
        let update = FailureUpdate {
            point_activity: next.points().map(|p| p.activity()),
            next_activity: next.activity(),
            newly_deleted: incoming > 0. && next.activity() == 0.,
        };
        *failure = next;
        Ok((response, update))
    }

    fn advance_inner(
        &mut self,
        coordinates: &[[f64; 3]; 8],
        velocity: &[[f64; 3]; 8],
        dt: f64,
        activity: [f64; 8],
        mut failure: Option<(&mut ElementFailure, f64)>,
    ) -> Result<Response, &'static str> {
        if !dt.is_finite()
            || dt <= 0.
            || !velocity.iter().flatten().all(|v| v.is_finite())
            || activity
                .iter()
                .any(|x| !x.is_finite() || *x < 0. || *x > 1.)
        {
            return Err("invalid active HA8 material step");
        }
        let (frame, local, centroid_volume) = local_geometry(coordinates)?;
        let local_velocity = velocity.map(|v| frame.local(v));
        let poisson = ha8::effective_poisson(
            self.averages.stress,
            self.averages.plastic_strain,
            YOUNG,
            0.,
        )?;
        let operators = ha8::points_with_poisson(&local, poisson)?;
        let timestep_lengths =
            ha8::timestep_lengths(&local, operators.each_ref().map(|p| p.volume))?;
        let mut next = self.points;
        let mut averages = Averages::default();
        let mut resistance = [[0.; 3]; 8];
        let mut internal_energy = 0.;
        for i in ha8::VISIT_ORDER {
            let incoming = failure
                .as_ref()
                .map_or(activity[i], |(state, _)| state.activity());
            let old = self.points[i];
            let k = operators[i].kinematics(&local_velocity, dt, incoming)?;
            let density = old.volume.advance(RHO, operators[i].volume, &k)?;
            let law = ExplicitLaw2Solid::new(SHEAR * incoming, 0.15, 0.2, 0.6, 1e30)?;
            let update = law.update_rates(old.stress, old.plastic_strain, k.strain_rate, dt)?;
            let pressure = pressure_from_density(density.density);
            let stress = std::array::from_fn(|d| {
                (update.deviator[d] - if d < 3 { pressure } else { 0. }) * incoming
            });
            let compression_rate =
                (-(k.strain_rate[0] + k.strain_rate[1] + k.strain_rate[2])).max(0.);
            let q = bulk_viscosity(
                density.density,
                operators[i].volume,
                compression_rate,
                incoming,
            )?;
            let average_volume = operators[i].volume - 0.5 * density.volume_increment;
            let material_work = 0.5
                * average_volume
                * incoming
                * (0..6)
                    .map(|d| (old.stress[d] + stress[d]) * k.strain_increment[d])
                    .sum::<f64>();
            let viscous_work = -0.5 * density.volume_increment * (old.bulk_pressure + q) * incoming;
            let total = density.total_energy + material_work + viscous_work;
            let point = PointState {
                stress,
                plastic_strain: old.plastic_strain + update.plastic_increment,
                volume: VolumeState {
                    reference_volume: density.reference_volume,
                    density: density.density,
                    specific_energy: total / density.reference_volume,
                },
                bulk_pressure: q,
            };
            if !q.is_finite() || !total.is_finite() {
                return Err("nonfinite HA8 material work");
            }
            let outgoing = match failure.as_mut() {
                Some((state, time)) => {
                    state.visit(i, stress, update.plastic_increment, dt, *time)?
                }
                None => incoming,
            };
            averages.add(
                &point,
                operators[i].volume,
                outgoing,
                centroid_volume,
                self.reference_volume,
            )?;
            let force_stress = std::array::from_fn(|d| stress[d] - if d < 3 { q } else { 0. });
            operators[i].add_force(&force_stress, &mut resistance);
            internal_energy += total;
            next[i] = point;
        }
        let force = resistance.map(|f| frame.global(f).map(|x| -x));
        if !internal_energy.is_finite() || !force.iter().flatten().all(|x| x.is_finite()) {
            return Err("HA8 force or energy overflow");
        }
        self.points = next;
        self.averages = averages;
        Ok(Response {
            force,
            internal_energy,
            effective_poisson: poisson,
            timestep_lengths,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::nonlinear_solid::HEX_NODES;

    #[test]
    fn pressure_matches_actual_original_material_caller_exactly() {
        use std::io::Read;
        let compressed = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_pressure_caller_reference.json.gz"
        );
        let mut text = String::new();
        flate2::read::GzDecoder::new(&compressed[..])
            .read_to_string(&mut text)
            .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 5184);
        let mut wrong_response_differences = 0;
        for record in records {
            let value = |name: &str| record[name].as_f64().unwrap();
            assert_eq!(record["response_mode"], 0);
            let expected = value("pressure");
            assert_eq!(pressure_from_density(value("density")), expected);
            let wrong = BULK * (value("reference_volume") / value("current_volume") - 1.);
            wrong_response_differences += usize::from(wrong != expected);
        }
        assert!(
            wrong_response_differences > 0,
            "Controls must reject the other material-caller branch"
        );
    }

    #[test]
    fn rate_material_update_matches_compiled_original_m2law_exactly() {
        use std::io::Read;
        let compressed = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_law2_rates_reference.json.gz"
        );
        let mut text = String::new();
        flate2::read::GzDecoder::new(&compressed[..])
            .read_to_string(&mut text)
            .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 3456);
        for (index, record) in records.iter().enumerate() {
            let value = |name: &str| record[name].as_f64().unwrap();
            let law = ExplicitLaw2Solid::new(
                value("shear"),
                value("a"),
                value("b"),
                value("exponent"),
                value("cap"),
            )
            .unwrap();
            let actual = law
                .update_rates(
                    serde_json::from_value(record["stress"].clone()).unwrap(),
                    value("plastic_strain"),
                    serde_json::from_value(record["rate"].clone()).unwrap(),
                    value("dt"),
                )
                .unwrap();
            let expected: [f64; 6] =
                serde_json::from_value(record["expected_deviator"].clone()).unwrap();
            assert_eq!(actual.deviator, expected, "record {index} deviator");
            assert_eq!(
                actual.plastic_increment,
                value("expected_plastic_increment"),
                "record {index} plastic increment"
            );
            assert_eq!(
                actual.previous_yield,
                value("expected_previous_yield"),
                "record {index} yield"
            );
        }
    }

    #[test]
    fn local_coordinates_match_original_absolute_rotation_exactly() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_local_coordinates_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 1083);
        let mut recentered_derivative_mismatches = 0;
        for record in records {
            let coordinates: [[f64; 3]; 8] =
                serde_json::from_value(record["coordinates"].clone()).unwrap();
            let expected: [[f64; 3]; 8] =
                serde_json::from_value(record["local_coordinates"].clone()).unwrap();
            let (frame, actual, _) = local_geometry(&coordinates).unwrap();
            assert_eq!(actual, expected, "{}", record["case"]);
            let recentered =
                coordinates.map(|x| frame.local(std::array::from_fn(|d| x[d] - coordinates[7][d])));
            if ha8::centroid_geometry(&recentered).unwrap()
                != ha8::centroid_geometry(&expected).unwrap()
            {
                recentered_derivative_mismatches += 1;
            }
        }
        assert!(
            recentered_derivative_mismatches > 0,
            "Source controls must distinguish recentered Jacobian arithmetic"
        );
    }

    #[test]
    fn bulk_pressure_matches_source_and_rejects_timestep_length_substitution() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_viscosity_pressure_reference.json"
        ))
        .unwrap();
        let mut old_failures = 0;
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 72);
        for r in records {
            let get = |key: &str| r[key].as_f64().unwrap();
            let density = get("density");
            let rate = get("compression_rate");
            let activity = get("activity");
            let expected = get("bulk_pressure");
            let actual =
                bulk_viscosity(density, get("current_point_volume"), rate, activity).unwrap();
            assert_eq!(actual, expected);
            if activity == 1. && rate > 0. {
                let speed = rate * get("timestep_length");
                let wrong = density
                    * speed
                    * (1.1_f64.powi(2) * speed + 0.05 * ((1.333 * SHEAR + BULK) / RHO).sqrt());
                old_failures += usize::from((wrong - expected).abs() > 1e-14);
            }
        }
        assert_eq!(old_failures, 7);
    }

    #[test]
    fn fully_faded_material_visits_match_compiled_original_return_mapping() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_faded_material_reference.json"
        ))
        .unwrap();
        assert_eq!(fixture["shear"], 0.);
        let law = ExplicitLaw2Solid::new(0., 0.15, 0.2, 0.6, 1e30).unwrap();
        for row in fixture["records"].as_array().unwrap() {
            let out = law
                .update(
                    serde_json::from_value(row["stress"].clone()).unwrap(),
                    row["plastic_strain"].as_f64().unwrap(),
                    serde_json::from_value(row["increment"].clone()).unwrap(),
                )
                .unwrap();
            for (a, b) in out
                .deviator
                .iter()
                .zip(row["expected_deviator"].as_array().unwrap())
            {
                assert!((a - b.as_f64().unwrap()).abs() < 1e-14);
            }
            let expected = row["expected_plastic_increment"].as_f64().unwrap();
            assert!((out.plastic_increment - expected).abs() < 1e-13 * (1. + expected.abs()));
        }
    }

    #[test]
    fn localized_rupture_scales_later_visits_but_keeps_current_force_and_work() {
        let mut failure = ElementFailure::default();
        let stress = [[3., 0., 0., 0., 0., 0.]; 8];
        let mut seed = [0.; 8];
        seed[0] = 0.19;
        failure.advance(stress, seed, 1., 0.).unwrap();
        assert_eq!(failure.activity(), 1.);
        let old = HEX_NODES;
        let current = old.map(|[x, y, z]| [x + 0.1 * y, y, z]);
        let velocity = old.map(|[_, y, _]| [0.1 * y, 0., 0.]);
        let mut coupled = ElementState::new(&old).unwrap();
        let mut prescribed = coupled.clone();
        let mut incoming = [0.; 8];
        let mut outgoing = [0.; 8];
        incoming[0] = 1.;
        outgoing[0] = 0.8;
        let mut factor = 0.8;
        for i in ha8::VISIT_ORDER.into_iter().skip(1) {
            incoming[i] = factor;
            factor *= f64::from(0.8_f32);
            outgoing[i] = factor;
        }
        let expected = prescribed
            .advance(&current, &velocity, 1., incoming)
            .unwrap();
        let (actual, update) = coupled
            .advance_with_failure(&current, &velocity, 1., &mut failure, 1.)
            .unwrap();
        assert_eq!(update.point_activity, outgoing);
        assert_eq!(update.next_activity, factor);
        assert!(!update.newly_deleted);
        assert_eq!(failure.points()[0].failure_time(), Some(1.));
        for i in 1..8 {
            assert_eq!(failure.points()[i].damage(), 0.);
            assert_eq!(failure.points()[i].failure_time(), None);
        }
        assert_eq!(actual.force, expected.force);
        assert_eq!(actual.internal_energy, expected.internal_energy);
        assert!(actual.force.iter().flatten().any(|x| x.abs() > 1e-6));
        let (_, local, centroid) = local_geometry(&current).unwrap();
        let operators = ha8::points_with_poisson(&local, actual.effective_poisson).unwrap();
        let mut average = Averages::default();
        for i in ha8::VISIT_ORDER {
            assert_eq!(coupled.points[i].stress, prescribed.points[i].stress);
            average
                .add(
                    &coupled.points[i],
                    operators[i].volume,
                    outgoing[i],
                    centroid,
                    coupled.reference_volume,
                )
                .unwrap();
        }
        assert_eq!(coupled.averages.stress, average.stress);
        assert_ne!(coupled.averages.stress, prescribed.averages.stress);
        let zero = [[0.; 3]; 8];
        let mut deletion_force = None;
        for time in 2..6 {
            let (response, update) = coupled
                .advance_with_failure(&current, &zero, 1., &mut failure, f64::from(time))
                .unwrap();
            if update.newly_deleted {
                deletion_force = Some(response.force);
            } else if failure.activity() == 0. {
                assert!(response.force.iter().flatten().all(|x| *x == 0.));
            }
            assert_eq!(response.internal_energy, actual.internal_energy);
        }
        assert_eq!(failure.activity(), 0.);
        assert!(
            deletion_force
                .unwrap()
                .iter()
                .flatten()
                .any(|x| x.abs() > 0.)
        );
    }

    #[test]
    fn deleted_brick_may_invert_without_forces_or_losing_accumulated_energy() {
        let mut material = ElementState::new(&HEX_NODES).unwrap();
        let mut failure = ElementFailure::default();
        let mut increment = [0.; 8];
        increment[7] = 0.3;
        failure
            .advance([[3., 0., 0., 0., 0., 0.]; 8], increment, 1., 0.)
            .unwrap();
        for time in 1..6 {
            failure
                .advance([[0.; 6]; 8], [0.; 8], 1., f64::from(time))
                .unwrap();
        }
        assert_eq!(failure.activity(), 0.);
        for (i, p) in material.points.iter_mut().enumerate() {
            p.volume.specific_energy = 0.1 * (i + 1) as f64;
            p.stress = [2.; 6];
            p.bulk_pressure = 3.;
        }
        let energy: f64 = ha8::VISIT_ORDER
            .into_iter()
            .map(|i| {
                material.points[i].volume.specific_energy
                    * material.points[i].volume.reference_volume
            })
            .sum();
        let inverted = HEX_NODES.map(|[x, y, z]| [-x, y, z]);
        let mut live = ElementState::new(&HEX_NODES).unwrap();
        assert!(
            live.advance_with_failure(
                &inverted,
                &[[0.; 3]; 8],
                1.,
                &mut ElementFailure::default(),
                1.
            )
            .is_err()
        );
        for time in 6..9 {
            let (out, update) = material
                .advance_with_failure(&inverted, &[[1.; 3]; 8], 1., &mut failure, f64::from(time))
                .unwrap();
            assert_eq!(out.force, [[0.; 3]; 8]);
            assert_eq!(out.internal_energy, energy);
            assert!(!update.newly_deleted);
            assert_eq!(update.point_activity, [0.; 8]);
            assert_eq!(material.averages.stress, [0.; 6]);
            assert_eq!(material.averages.density, 0.);
            assert!(
                material
                    .points
                    .iter()
                    .all(|p| p.stress == [0.; 6] && p.bulk_pressure == 0.)
            );
        }
        let saved = material.points;
        assert!(
            material
                .advance_with_failure(&inverted, &[[0.; 3]; 8], 0., &mut failure, 9.)
                .is_err()
        );
        for (p, q) in material.points.iter().zip(saved) {
            assert_eq!(p.volume.specific_energy, q.volume.specific_energy);
        }
    }

    #[test]
    fn invalid_coupled_visit_preserves_both_material_and_failure() {
        let mut state = ElementState::new(&HEX_NODES).unwrap();
        let saved = state.clone();
        let mut failure = ElementFailure::default();
        let saved_failure = failure;
        // A late point overflows after earlier visits have updated local copies.
        state.points[7].volume.specific_energy = f64::MAX;
        state.points[7].volume.reference_volume = 2.;
        let before = state.clone();
        assert!(
            state
                .advance_with_failure(&HEX_NODES, &[[0.; 3]; 8], 1., &mut failure, 1.)
                .is_err()
        );
        assert_eq!(failure, saved_failure);
        for i in 0..8 {
            assert_eq!(state.points[i].stress, before.points[i].stress);
            assert_eq!(
                state.points[i].volume.specific_energy,
                before.points[i].volume.specific_energy
            );
        }
        state = saved;
        assert!(
            state
                .advance_with_failure(&HEX_NODES, &[[0.; 3]; 8], 1., &mut failure, f64::NAN)
                .is_err()
        );
        assert_eq!(failure, saved_failure);
    }

    #[test]
    fn point_forces_and_feedback_match_complete_compiled_s8zfint3() {
        let operators: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_operator_reference.json"
        ))
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_force_bulk_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 128);
        for r in records {
            let index = r["operator_record"].as_u64().unwrap() as usize;
            let op = &operators["records"][index];
            let coords: [[f64; 3]; 8] = serde_json::from_value(op["coordinates"].clone()).unwrap();
            let operator = &ha8::points_with_poisson(&coords, op["poisson"].as_f64().unwrap())
                .unwrap()[index % 8];
            let value = |name: &str| r[name].as_f64().unwrap();
            let state = PointState {
                stress: serde_json::from_value(r["stress"].clone()).unwrap(),
                plastic_strain: value("plastic_strain"),
                bulk_pressure: value("bulk_viscosity"),
                volume: VolumeState {
                    reference_volume: value("reference_volume"),
                    density: value("density"),
                    specific_energy: value("specific_energy"),
                },
            };
            let mut average = Averages::default();
            average
                .add(
                    &state,
                    operator.volume,
                    value("activity"),
                    value("centroid_volume"),
                    value("global_reference_volume"),
                )
                .unwrap();
            let mut resistance = [[0.; 3]; 8];
            operator.add_force(
                &std::array::from_fn(|i| {
                    state.stress[i] - if i < 3 { state.bulk_pressure } else { 0. }
                }),
                &mut resistance,
            );
            let expected: [[f64; 3]; 8] = serde_json::from_value(r["forces"].clone()).unwrap();
            for (actual, want) in resistance.iter().flatten().zip(expected.iter().flatten()) {
                assert!(
                    (actual + want).abs() < 1e-13 * (1. + want.abs()),
                    "record {index}"
                );
            }
            let expected: [f64; 6] =
                serde_json::from_value(r["mean_stress_contribution"].clone()).unwrap();
            for (actual, want) in average.stress.iter().zip(expected) {
                assert!((actual - want).abs() < 1e-13);
            }
            for (actual, name) in [
                (average.plastic_strain, "mean_plastic_strain_contribution"),
                (average.density, "mean_density_contribution"),
                (average.bulk_pressure, "mean_bulk_pressure_contribution"),
                (average.specific_energy, "mean_specific_energy_contribution"),
            ] {
                assert!((actual - value(name)).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn original_mesh_material_points_preserve_uniform_translation() {
        let model = super::super::model::original().unwrap();
        for brick in &model.bricks {
            let x = brick.geometry.coords;
            let mut state = ElementState::new(&x).unwrap();
            let response = state
                .advance(&x, &[[1., 2., 3.]; 8], 0.01, [1.; 8])
                .unwrap();
            assert!(response.force.iter().flatten().all(|f| f.abs() < 1e-10));
            assert!(response.internal_energy.abs() < 1e-12);
        }
    }

    #[test]
    fn uniform_elastic_extension_matches_closed_form_pressure_and_material_work() {
        let old = HEX_NODES;
        let stretch = 1.0001;
        let dt = 0.01;
        let current = old.map(|x| [stretch * x[0], x[1], x[2]]);
        let velocity =
            std::array::from_fn(|n| std::array::from_fn(|d| (current[n][d] - old[n][d]) / dt));
        let mut state = ElementState::new(&old).unwrap();
        let response = state.advance(&current, &velocity, dt, [1.; 8]).unwrap();
        assert!(
            response
                .timestep_lengths
                .iter()
                .all(|length| length.is_finite() && *length > 0.)
        );
        let delta = (stretch - 1.) / stretch;
        let strain = delta - 0.5 * delta * delta;
        let pressure = BULK * (1. / stretch - 1.);
        let expected = [
            (4. / 3.) * SHEAR * strain - pressure,
            -(2. / 3.) * SHEAR * strain - pressure,
            -(2. / 3.) * SHEAR * strain - pressure,
            0.,
            0.,
            0.,
        ];
        for point in &state.points {
            assert_eq!(point.plastic_strain, 0.);
            assert_eq!(point.bulk_pressure, 0.);
            for (a, b) in point.stress.iter().zip(expected) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        let energy = 0.25 * (8. * stretch + 8.) * expected[0] * strain;
        assert!((response.internal_energy - energy).abs() < 1e-13);
    }

    #[test]
    fn plastic_point_evolution_feeds_one_element_coefficient_on_next_step() {
        let mut coords = HEX_NODES;
        let mut state = ElementState::new(&coords).unwrap();
        for _ in 0..4 {
            let velocity = coords.map(|[x, y, _]| [0.5 * y + 0.2 * x * y, 0., 0.]);
            coords = std::array::from_fn(|n| {
                std::array::from_fn(|d| coords[n][d] + 0.01 * velocity[n][d])
            });
            let expected = ha8::effective_poisson(
                state.averages.stress,
                state.averages.plastic_strain,
                YOUNG,
                0.,
            )
            .unwrap();
            let response = state.advance(&coords, &velocity, 0.01, [1.; 8]).unwrap();
            assert_eq!(response.effective_poisson, expected);
            for d in 0..3 {
                assert!(response.force.iter().map(|f| f[d]).sum::<f64>().abs() < 1e-12);
            }
        }
        assert!(state.points.iter().any(|p| p.plastic_strain > 0.));
        let lo = state
            .points
            .iter()
            .map(|p| p.plastic_strain)
            .fold(f64::INFINITY, f64::min);
        let hi = state
            .points
            .iter()
            .map(|p| p.plastic_strain)
            .fold(0_f64, f64::max);
        assert!(hi - lo > 1e-4);
        assert!(state.averages.plastic_strain > 0.);
    }

    #[test]
    fn inactive_or_invalid_point_inputs_fail_before_mutating_histories() {
        let mut state = ElementState::new(&HEX_NODES).unwrap();
        let mut activity = [1.; 8];
        activity[7] = 0.;
        assert!(
            state
                .advance(&HEX_NODES, &[[0.; 3]; 8], 0.01, activity)
                .is_err()
        );
        for p in state.points {
            assert_eq!(p.stress, [0.; 6]);
            assert_eq!(p.plastic_strain, 0.);
        }
    }
}
