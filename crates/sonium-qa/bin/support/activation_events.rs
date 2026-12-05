//! Original ACTIV/4 event semantics for the axisymmetric impact fixture.
//!
//! SENSOR_TIME observes time + dt, SENSOR_SENS uses current time, and DESACTI
//! executes at the beginning of a subsequent cycle. The dynamics caller must
//! preserve those phases. ELOFF only toggles the selected quad OFF flags here;
//! it does not directly remove nodal mass or reset material history.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/HYPE_0000.rad"
);
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum Status {
    Pending,
    Active,
    Finished,
}
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Sensor {
    pub status: Status,
    pub start: Option<f64>,
}
impl Default for Sensor {
    fn default() -> Self {
        Self {
            status: Status::Pending,
            start: None,
        }
    }
}
#[derive(Debug, serde::Serialize)]
pub struct Controller {
    pub time_sensors: [Sensor; 2],
    pub window_sensor: Sensor,
    pub selected_quads: Vec<usize>,
    pub quads_enabled: bool,
    trigger_time: f64,
    duration: f64,
    last_observation: Option<f64>,
    last_application: Option<f64>,
}
#[derive(Debug, PartialEq, serde::Serialize)]
pub struct Transition {
    pub time: f64,
    pub enabled: bool,
    pub quads: Vec<usize>,
}
impl Controller {
    /// Reads the hash-pinned original sensor and activation cards.
    ///
    /// # Errors
    /// Rejects altered cards or unsupported event controls.
    pub fn original() -> Result<Self, String> {
        if format!("{:x}", Sha256::digest(STARTER.as_bytes()))
            != "efb1b1e1dbf9cf2e4a9f4d3df878eea9109005a65fdd8b12b8e3d53d76ca2a38"
        {
            return Err("original ACTIV starter hash mismatch".into());
        }
        let mut cards = BTreeMap::<&str, Vec<&str>>::new();
        let mut key = "";
        for line in STARTER.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            if line.starts_with('/') {
                key = line.trim();
                cards.insert(key, Vec::new());
            } else if let Some(rows) = cards.get_mut(key) {
                rows.push(line);
            }
        }
        let numbers = |key: &str| -> Result<Vec<f64>, String> {
            cards
                .get(key)
                .ok_or_else(|| format!("missing event card {key}"))?
                .iter()
                .skip(1)
                .flat_map(|s| s.split_whitespace())
                .map(|s| s.parse::<f64>().map_err(|e| e.to_string()))
                .collect()
        };
        let time2 = numbers("/SENSOR/TIME/2")?;
        let time5 = numbers("/SENSOR/TIME/5")?;
        let window = numbers("/SENSOR/SENS/3")?;
        if time2 != [0.5]
            || time5 != time2
            || window != [0.5, 2., 0.]
            || numbers("/ACTIV/4")? != [3., 0., 18., 0., 0., 0., 0., 0., 1.]
            || numbers("/GRQUAD/QUAD/18")? != [904., 909., 914.]
        {
            return Err("unsupported original ACTIV controls".into());
        }
        Ok(Self {
            time_sensors: [Sensor::default(); 2],
            window_sensor: Sensor::default(),
            selected_quads: vec![904, 909, 914],
            quads_enabled: true,
            trigger_time: time2[0],
            duration: window[0],
            last_observation: None,
            last_application: None,
        })
    }
    /// Runs the original base-sensor then logical-sensor observation phase.
    ///
    /// # Errors
    /// Rejects nonfinite, negative or reversed observation time and invalid dt.
    pub fn observe(&mut self, time: f64, dt: f64) -> Result<(), String> {
        if !time.is_finite()
            || time < 0.
            || !dt.is_finite()
            || dt <= 0.
            || !(time + dt).is_finite()
            || self.last_observation.is_some_and(|t| time < t)
        {
            return Err("invalid ACTIV sensor observation".into());
        }
        for sensor in &mut self.time_sensors {
            if sensor.status == Status::Pending && time + dt >= self.trigger_time {
                sensor.status = Status::Active;
                sensor.start = Some(self.trigger_time);
            }
        }
        // SENSOR_SENS caches TSTART before activating from its parent. The
        // duration check in this cycle must use that old value, not the new one.
        let old_start = self.window_sensor.start;
        if self.window_sensor.status != Status::Finished {
            if self.time_sensors[0].status == Status::Active
                && self.window_sensor.status == Status::Pending
            {
                self.window_sensor.status = Status::Active;
                self.window_sensor.start = self.time_sensors[0].start;
            }
            if old_start.is_some_and(|start| time > start + self.duration) {
                self.window_sensor.status = Status::Finished;
                self.window_sensor.start = None;
            }
        }
        self.last_observation = Some(time);
        Ok(())
    }
    /// Applies DESACTI at the start of a dynamics cycle, returning a flag change.
    /// Subsequent material-state evolution while off belongs to the original
    /// element/material rules; this controller changes only the activation flag.
    ///
    /// # Errors
    /// Rejects nonfinite, negative or reversed application time.
    pub fn apply(&mut self, time: f64) -> Result<Option<Transition>, String> {
        if !time.is_finite() || time < 0. || self.last_application.is_some_and(|t| time < t) {
            return Err("invalid ACTIV application time".into());
        }
        let enabled = self.window_sensor.start.is_none_or(|start| time <= start);
        self.last_application = Some(time);
        if enabled == self.quads_enabled {
            return Ok(None);
        }
        self.quads_enabled = enabled;
        Ok(Some(Transition {
            time,
            enabled,
            quads: self.selected_quads.clone(),
        }))
    }
    pub fn element_enabled(&self, id: usize) -> bool {
        self.quads_enabled || !self.selected_quads.contains(&id)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn states_match_unmodified_original_fortran_sensor_routines() {
        let source = include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/sensor_reference.json"
        );
        let reference: serde_json::Value = serde_json::from_str(source).unwrap();
        let mut controller = Controller::original().unwrap();
        let code = |s: Status| match s {
            Status::Pending => 0,
            Status::Active => 1,
            Status::Finished => -1,
        };
        for record in reference["records"].as_array().unwrap() {
            controller
                .observe(
                    record["time"].as_f64().unwrap(),
                    record["dt"].as_f64().unwrap(),
                )
                .unwrap();
            let expected: Vec<_> = record["status"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(
                [
                    code(controller.time_sensors[0].status),
                    code(controller.window_sensor.status),
                    code(controller.time_sensors[1].status)
                ]
                .as_slice(),
                expected
            );
            assert_eq!(
                controller.window_sensor.start,
                record["window_start"].as_f64()
            );
        }
    }
    #[test]
    fn original_sensor_window_deactivates_then_reactivates_only_selected_quads() {
        let mut c = Controller::original().unwrap();
        assert!(c.apply(0.).unwrap().is_none());
        c.observe(0.49, 0.01).unwrap();
        assert_eq!(c.window_sensor.start, Some(0.5));
        assert!(c.apply(0.5).unwrap().is_none());
        assert!(!c.apply(0.5001).unwrap().unwrap().enabled);
        assert!(!c.element_enabled(904));
        assert!(c.element_enabled(905));
        c.observe(1., 0.001).unwrap();
        assert_eq!(c.window_sensor.status, Status::Active);
        assert!(c.apply(1.).unwrap().is_none());
        c.observe(1.001, 0.001).unwrap();
        assert_eq!(c.window_sensor.status, Status::Finished);
        assert!(c.apply(1.002).unwrap().unwrap().enabled);
        c.observe(1.01, 0.001).unwrap();
        assert_eq!(c.window_sensor.status, Status::Finished);
        assert!(c.apply(1.011).unwrap().is_none());
    }
    #[test]
    fn accumulated_clock_matches_refined_external_activation_cycles() {
        // Observed OFF transitions in the retained every-step OpenCourant
        // histories. RESOL's accumulated clock controls the strict comparisons.
        for (dt, off_cycle, on_cycle) in [(1e-5, 50_000, 100_002), (5e-6, 100_001, 200_001)] {
            let mut c = Controller::original().unwrap();
            let mut time = 0.;
            c.observe(time, dt).unwrap();
            let mut transitions = Vec::new();
            for cycle in 1..=on_cycle {
                time += dt;
                if let Some(event) = c.apply(time).unwrap() {
                    transitions.push((cycle, event.enabled));
                }
                c.observe(time, dt).unwrap();
            }
            assert_eq!(transitions, [(off_cycle, false), (on_cycle, true)]);
        }
    }
    #[test]
    fn cached_start_and_invalid_inputs_preserve_original_state_machine() {
        let mut c = Controller::original().unwrap();
        c.observe(1.1, 0.01).unwrap();
        assert_eq!(c.window_sensor.status, Status::Active);
        c.observe(1.11, 0.01).unwrap();
        assert_eq!(c.window_sensor.status, Status::Finished);
        let before = serde_json::to_value(&c).unwrap();
        assert!(c.observe(f64::NAN, 0.01).is_err());
        assert!(c.observe(0.1, 0.01).is_err());
        assert!(c.apply(-1.).is_err());
        assert_eq!(serde_json::to_value(&c).unwrap(), before);
    }
}
