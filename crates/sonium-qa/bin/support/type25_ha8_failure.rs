//! Original HA8 point damage and sequential shared element fading.
//!
//! Material stress/work precede this update. Point output averages use its
//! outgoing activities; each later visit inherits the running minimum.
//! Current-point force retains the computed stress.
//! Contact topology changes remain the caller's responsibility.

// Rust guideline compliant 2026-02-21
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
}

impl Default for ElementFailure {
    fn default() -> Self {
        Self {
            points: [JohnsonFailureState::default(); 8],
            activity: 1.,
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
        self.points[i] = point;
        self.activity = self.activity.min(point.activity());
        Ok(point.activity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localized_rupture_matches_compiled_failure_and_shared_minimum() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_failure_reference.json"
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
