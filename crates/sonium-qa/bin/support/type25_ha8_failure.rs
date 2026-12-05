//! Original HA8 point damage and sequential shared element fading.
//!
//! Material stress/work precede this update. Point output averages use its
//! outgoing activities; each later visit inherits the running minimum.
//! Current-point force retains the computed stress.
//! Contact topology changes remain the caller's responsibility.

// Rust guideline compliant 2026-10-09
use super::ha8::VISIT_ORDER;
use sonium_fem::physics::solid::fracture::{
    ductile::JohnsonCookDamage,
    johnson_explicit::{JohnsonExplicitFailure, JohnsonFailureState},
};

/// Eight local damage histories and the shared incoming activity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementFailure {
    points: [JohnsonFailureState; 8],
    activity: f64,
    interval_limit: f64,
    damage_increments: [f64; 8],
    damage_dt: f64,
}

impl Default for ElementFailure {
    fn default() -> Self {
        Self {
            points: [JohnsonFailureState::default(); 8],
            activity: 1.,
            interval_limit: f64::INFINITY,
            damage_increments: [0.; 8],
            damage_dt: 0.,
        }
    }
}

/// Point averaging factors and the next-cycle element activity.
#[derive(Clone, Copy, Debug)]
pub struct FailureUpdate {
    pub point_activity: [f64; 8],
    pub next_activity: f64,
    pub newly_deleted: bool,
}

impl ElementFailure {
    /// Returns the read-only failure proposal for the next motion interval.
    ///
    /// Zero requests the caller's independently refined event floor. Infinity
    /// means no current damage-rate constraint, including unloading.
    pub fn interval_limit(&self) -> f64 {
        self.interval_limit
    }

    pub(super) fn reset_interval(&mut self) {
        self.interval_limit = f64::INFINITY;
        self.damage_increments = [0.; 8];
        self.damage_dt = 0.;
    }

    /// Predicts an interval resolving the latest positive plastic damage increments.
    pub(super) fn damage_interval(&self, increment_limit: f64) -> f64 {
        self.damage_increments
            .iter()
            .copied()
            .filter(|d| *d > 0.)
            .map(|increment| increment_limit * self.damage_dt / increment)
            .fold(f64::INFINITY, f64::min)
    }

    /// Returns the activity entering the next source visit.
    pub fn activity(&self) -> f64 {
        self.activity
    }

    /// Returns local point damage, outgoing activity and rupture times.
    pub fn points(&self) -> &[JohnsonFailureState; 8] {
        &self.points
    }

    /// Advances prescribed point inputs in the original Gauss visit order.
    ///
    /// Inputs are prescribed failure controls. A coupled material caller must
    /// instead evaluate each point with the current running activity before
    /// calling `visit`. Damage and rupture time remain local.
    ///
    /// # Errors
    /// Rejects invalid failure inputs without changing any point or activity.
    pub fn advance(
        &mut self,
        stress: [[f64; 6]; 8],
        plastic_increment: [f64; 8],
        dt: f64,
        time: f64,
    ) -> Result<FailureUpdate, &'static str> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid HA8 failure interval");
        }
        let mut next = *self;
        next.reset_interval();
        for i in VISIT_ORDER {
            next.visit(i, stress[i], plastic_increment[i], dt, time)?;
        }
        let point_activity = next.points.map(|p| p.activity());
        let next_activity = next.activity;
        let newly_deleted = self.activity > 0. && next_activity == 0.;
        *self = next;
        Ok(FailureUpdate {
            point_activity,
            next_activity,
            newly_deleted,
        })
    }

    /// Applies one MMAIN failure visit and reduces the running OFFL minimum.
    ///
    /// The caller uses a copy until all material points and forces succeed.
    pub(super) fn visit(
        &mut self,
        i: usize,
        stress: [f64; 6],
        plastic_increment: f64,
        dt: f64,
        time: f64,
    ) -> Result<f64, &'static str> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid HA8 failure interval");
        }
        // Original /FAIL/JOHNSON/1: D1=.1 D2=.1 D3=-.1, no rate/temperature.
        let law =
            JohnsonExplicitFailure::new(JohnsonCookDamage::new(0.1, 0.1, -0.1, 0., 0., 1e-20), 0.)?;
        let mut point = self.points[i];
        point.limit_activity(self.activity)?;
        law.advance(
            &mut point,
            stress,
            plastic_increment,
            plastic_increment / dt,
            0.,
            time,
        )?;
        // Observe the completed original visit without changing constitutive
        // state. This matches the declared source controller's postpass.
        let limit = if point.activity() > 0. && point.activity() < 1. {
            0.
        } else if point.activity() == 1.
            && point.damage() > 0.
            && point.damage() < 1.
            && plastic_increment > 0.
        {
            let p = (stress[0] + stress[1] + stress[2]) / 3.;
            let vm = (3.
                * (0.5
                    * ((stress[0] - p).powi(2)
                        + (stress[1] - p).powi(2)
                        + (stress[2] - p).powi(2))
                    + stress[3].powi(2)
                    + stress[4].powi(2)
                    + stress[5].powi(2)))
            .sqrt();
            let eps = 0.1 + 0.1 * (-0.1 * p / vm.max(1e-20)).exp();
            self.damage_increments[i] = plastic_increment / eps;
            self.damage_dt = dt;
            0.5 * (1. - point.damage()) * dt / (plastic_increment / eps)
        } else {
            f64::INFINITY
        };
        self.interval_limit = self.interval_limit.min(limit);
        self.points[i] = point;
        self.activity = self.activity.min(point.activity());
        Ok(point.activity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damage_resolution_matches_compiled_source_on_every_original_visit() {
        let original: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_failure_reference.json"
        ))
        .unwrap();
        let controls: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/damage_resolution_controller_reference.json"
        ))
        .unwrap();
        assert_eq!(
            controls["source_module_sha256"],
            "c3486d0ce0be1f73c7d7d9e34bf541629608f172cc15c3edc57acdb0c56427ba"
        );
        let mut count = 0;
        for control in controls["cases"].as_array().unwrap() {
            let case = original["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == control["name"])
                .unwrap();
            let dt = control["dt"].as_f64().unwrap();
            let maximum = control["maximum"].as_f64().unwrap();
            let damage = control["damage_increment_limit"].as_f64().unwrap();
            let mut state = ElementFailure::default();
            for (i, cycle) in case["cycles"].as_array().unwrap().iter().enumerate() {
                state
                    .advance(
                        serde_json::from_value(cycle["stress"].clone()).unwrap(),
                        serde_json::from_value(cycle["plastic_increment"].clone()).unwrap(),
                        dt,
                        cycle["time"].as_f64().unwrap(),
                    )
                    .unwrap();
                let actual = state
                    .interval_limit()
                    .min(state.damage_interval(damage))
                    .max(maximum / 65536.)
                    .min(maximum);
                let expected = control["limits"][i].as_f64().unwrap();
                assert!(
                    (actual - expected).abs() <= 1e-14 * expected,
                    "{}:cycle{i}: {actual} vs{expected}",
                    control["name"]
                );
                count += 1;
            }
        }
        assert_eq!(count, 432);
    }

    #[test]
    fn next_interval_matches_compiled_source_collector_on_all_original_visits() {
        let original = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_failure_reference.json"
        );
        let source: serde_json::Value = serde_json::from_slice(original).unwrap();
        let controls: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/failure_timestep_controller_reference.json"
        ))
        .unwrap();
        use sha2::{Digest, Sha256};
        assert_eq!(
            controls["original_failure_controls_sha256"],
            format!("{:x}", Sha256::digest(original))
        );
        assert_eq!(
            controls["source_module_sha256"],
            "ebc3afc24be07f6ee9c8361536b3b5239b5c470f74d8b37b2dbe7a6aefd6d532"
        );
        let mut count = 0;
        for control in controls["cases"].as_array().unwrap() {
            let case = source["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == control["name"])
                .unwrap();
            let dt = control["dt"].as_f64().unwrap();
            let maximum = control["maximum"].as_f64().unwrap();
            let mut state = ElementFailure::default();
            for (i, cycle) in case["cycles"].as_array().unwrap().iter().enumerate() {
                state
                    .advance(
                        serde_json::from_value(cycle["stress"].clone()).unwrap(),
                        serde_json::from_value(cycle["plastic_increment"].clone()).unwrap(),
                        dt,
                        cycle["time"].as_f64().unwrap(),
                    )
                    .unwrap();
                let actual = state.interval_limit().max(maximum / 65536.).min(maximum);
                let expected = control["limits"][i].as_f64().unwrap();
                assert!(
                    (actual - expected).abs() <= 1e-14 * expected,
                    "{} cycle{i},dt{dt},cap{maximum}: {actual} vs{expected}",
                    control["name"]
                );
                count += 1;
            }
        }
        assert_eq!(count, 216);
    }

    #[test]
    fn controller_releases_unloading_and_keeps_original_fading_visits() {
        let mut state = ElementFailure::default();
        state.advance([[0.; 6]; 8], [0.01; 8], 0.1, 0.).unwrap();
        assert!(state.interval_limit().is_finite());
        assert!(state.interval_limit() > 0.);
        let before = state.points().map(|point| point.damage());
        state.advance([[0.; 6]; 8], [0.; 8], 0.1, 0.1).unwrap();
        assert!(state.interval_limit().is_infinite());
        assert_eq!(state.points().map(|point| point.damage()), before);
        let fading = state.advance([[0.; 6]; 8], [1.; 8], 0.1, 0.2).unwrap();
        assert!(fading.next_activity > 0. && fading.next_activity < 1.);
        assert_eq!(state.interval_limit(), 0.);
        let deleted = state.advance([[0.; 6]; 8], [0.; 8], 0.1, 0.3).unwrap();
        assert_eq!(deleted.next_activity, 0.);
        // The visit that finishes deletion still retains earlier fading requests.
        state.advance([[0.; 6]; 8], [0.; 8], 0.1, 0.4).unwrap();
        assert!(state.interval_limit().is_infinite());
    }

    #[test]
    fn localized_rupture_matches_compiled_failure_and_shared_minimum() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/decks/type25_original/hexa8/ha8_failure_reference.json"
        ))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let mut state = ElementFailure::default();
            let mut deletions = 0;
            for cycle in case["cycles"].as_array().unwrap() {
                let update = state
                    .advance(
                        serde_json::from_value(cycle["stress"].clone()).unwrap(),
                        serde_json::from_value(cycle["plastic_increment"].clone()).unwrap(),
                        1.,
                        cycle["time"].as_f64().unwrap(),
                    )
                    .unwrap();
                deletions += usize::from(update.newly_deleted);
                for i in 0..8 {
                    for (actual, name) in [
                        (state.points()[i].damage(), "damage"),
                        (update.point_activity[i], "point_activity"),
                        (state.points[i].failure_time().unwrap_or(0.), "failure_time"),
                    ] {
                        let want = cycle[name][i].as_f64().unwrap();
                        assert!(
                            (actual - want).abs() < 1e-14,
                            "{} {} point {i}: {name}",
                            case["name"],
                            cycle["time"]
                        );
                    }
                }
                assert_eq!(
                    update.next_activity,
                    cycle["element_activity"].as_f64().unwrap()
                );
            }
            assert_eq!(state.activity(), 0.);
            assert_eq!(deletions, 1);
            assert!(
                state
                    .points
                    .iter()
                    .any(|p| p.damage() < 1. && p.failure_time().is_none())
            );
        }
    }

    #[test]
    fn late_invalid_point_cannot_commit_earlier_rupture() {
        let mut state = ElementFailure::default();
        let saved = state;
        let mut increment = [0.3; 8];
        increment[7] = f64::NAN;
        assert!(
            state
                .advance([[1., 0., 0., 0., 0., 0.]; 8], increment, 1., 1.)
                .is_err()
        );
        assert_eq!(state, saved);
    }
}
