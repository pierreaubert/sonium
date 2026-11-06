//! Serializable loaded passive networks and explicit discrete switch positions.

// Rust guideline compliant 2026-02-21

use crate::document::DocumentError;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Passive element law in SI units; parasitic losses are explicit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ElementLaw {
    /// Resistor, in ohms.
    Resistor { resistance_ohm: f64 },
    /// Inductor, in henries, with winding resistance in ohms.
    Inductor {
        inductance_h: f64,
        resistance_ohm: f64,
    },
    /// Capacitor, in farads, with series resistance in ohms.
    Capacitor {
        capacitance_f: f64,
        resistance_ohm: f64,
    },
    /// Exact zero-volt connection, without an artificial resistance.
    Wire,
}

/// One identified element between oriented circuit terminals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircuitElement {
    /// Stable component identity, including switched components.
    pub id: String,
    /// Positive and negative node labels; node zero is ground.
    pub nodes: [u32; 2],
    /// Physical element law.
    pub law: ElementLaw,
}

/// Driver electrical terminals, preserving driver identity and polarity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverTerminals {
    /// Product driver identity.
    pub driver_id: String,
    /// Positive and negative circuit nodes.
    pub nodes: [u32; 2],
}

/// Complete switched branch for one position of a control.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchPosition {
    /// Position name, such as `-2`, `0`, or `+2`.
    pub id: String,
    /// Elements connected only in this position.
    pub elements: Vec<CircuitElement>,
}

/// One discrete control; every solve explicitly selects its position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchControl {
    /// Stable control identity, such as `lf` or `hf`.
    pub id: String,
    /// Available, independently wired positions.
    pub positions: Vec<SwitchPosition>,
}

/// A selected discrete switch position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SwitchSetting {
    /// Control identity.
    pub control_id: String,
    /// Position identity within the control.
    pub position_id: String,
}

/// Loaded passive circuit connected to every product driver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassiveCircuit {
    /// Amplifier ideal-source terminals; source resistance is a separate element.
    pub source_nodes: [u32; 2],
    /// Always-connected elements.
    pub elements: Vec<CircuitElement>,
    /// Exactly one terminal pair for every physical product driver.
    pub drivers: Vec<DriverTerminals>,
    /// Discrete controls, each with a complete position definition.
    pub controls: Vec<SwitchControl>,
}

fn error(path: impl Into<String>, message: &str) -> DocumentError {
    DocumentError {
        path: path.into(),
        message: message.into(),
    }
}

impl PassiveCircuit {
    /// Enumerates every control combination in declared product order.
    ///
    /// At most sixteen controls and 256 states prevent a Cartesian explosion.
    /// A circuit without controls has one empty setting.
    ///
    /// # Errors
    /// Rejects more than sixteen controls, empty controls or over 256 combinations.
    pub fn switch_combinations(&self) -> Result<Vec<Vec<SwitchSetting>>, DocumentError> {
        if self.controls.len() > 16 {
            return Err(error(
                "circuit.controls",
                "switch sweep supports at most sixteen controls",
            ));
        }
        let mut count = 1usize;
        for control in &self.controls {
            count = count
                .checked_mul(control.positions.len())
                .filter(|n| (1..=256).contains(n))
                .ok_or_else(|| {
                    error(
                        "circuit.controls",
                        "switch sweep requires 1..=256 combinations",
                    )
                })?;
        }
        let mut combinations = vec![Vec::new()];
        for control in &self.controls {
            combinations = combinations
                .into_iter()
                .flat_map(|prefix| {
                    control.positions.iter().map(move |position| {
                        let mut settings = prefix.clone();
                        settings.push(SwitchSetting {
                            control_id: control.id.clone(),
                            position_id: position.id.clone(),
                        });
                        settings
                    })
                })
                .collect();
        }
        debug_assert_eq!(combinations.len(), count);
        Ok(combinations)
    }

    /// Validates component laws, identity coverage, terminals, and switch positions.
    ///
    /// # Errors
    /// Returns a named error for invalid values, IDs, or driver coverage.
    pub fn validate(&self, driver_ids: &[&str]) -> Result<(), DocumentError> {
        if self.source_nodes[0] == self.source_nodes[1] {
            return Err(error(
                "circuit.source_nodes",
                "source terminals must differ",
            ));
        }
        let ids: HashSet<_> = self.drivers.iter().map(|d| d.driver_id.as_str()).collect();
        if ids.len() != self.drivers.len()
            || ids.len() != driver_ids.len()
            || driver_ids.iter().any(|id| !ids.contains(id))
        {
            return Err(error(
                "circuit.drivers",
                "exactly one terminal pair is required for each product driver",
            ));
        }
        if self.drivers.iter().any(|d| d.nodes[0] == d.nodes[1]) {
            return Err(error("circuit.drivers", "driver terminals must differ"));
        }
        let mut controls = HashSet::new();
        let mut elements = HashSet::new();
        for element in &self.elements {
            validate_element(element, &mut elements)?;
        }
        for control in &self.controls {
            if control.id.trim().is_empty()
                || !controls.insert(control.id.as_str())
                || control.positions.is_empty()
            {
                return Err(error(
                    "circuit.controls",
                    "control IDs must be unique and positions nonempty",
                ));
            }
            let mut positions = HashSet::new();
            for position in &control.positions {
                if position.id.trim().is_empty() || !positions.insert(position.id.as_str()) {
                    return Err(error(
                        "circuit.positions",
                        "position IDs must be nonblank and unique",
                    ));
                }
                for element in &position.elements {
                    validate_element(element, &mut elements)?;
                }
            }
        }
        Ok(())
    }

    /// Selects exactly one position per control, without implicit defaults.
    ///
    /// # Errors
    /// Returns a named error for duplicate, missing, or unknown settings.
    pub fn selected_elements(
        &self,
        settings: &[SwitchSetting],
    ) -> Result<Vec<&CircuitElement>, DocumentError> {
        if settings.len() != self.controls.len() {
            return Err(error(
                "switch_states",
                "exactly one setting per control is required",
            ));
        }
        let mut seen = HashSet::new();
        let mut selected: Vec<_> = self.elements.iter().collect();
        for setting in settings {
            if !seen.insert(setting.control_id.as_str()) {
                return Err(error("switch_states", "duplicate control setting"));
            }
            let control = self
                .controls
                .iter()
                .find(|c| c.id == setting.control_id)
                .ok_or_else(|| error("switch_states", "unknown control"))?;
            let position = control
                .positions
                .iter()
                .find(|p| p.id == setting.position_id)
                .ok_or_else(|| error("switch_states", "unknown control position"))?;
            selected.extend(position.elements.iter());
        }
        Ok(selected)
    }
}

fn validate_element<'a>(
    element: &'a CircuitElement,
    seen: &mut HashSet<&'a str>,
) -> Result<(), DocumentError> {
    if element.id.trim().is_empty()
        || !seen.insert(&element.id)
        || element.nodes[0] == element.nodes[1]
    {
        return Err(error(
            "circuit.elements",
            "component IDs must be unique and terminals distinct",
        ));
    }
    let (main, resistance) = match element.law {
        ElementLaw::Resistor { resistance_ohm } => (resistance_ohm, 0.0),
        ElementLaw::Inductor {
            inductance_h,
            resistance_ohm,
        } => (inductance_h, resistance_ohm),
        ElementLaw::Capacitor {
            capacitance_f,
            resistance_ohm,
        } => (capacitance_f, resistance_ohm),
        ElementLaw::Wire => (1.0, 0.0),
    };
    if !main.is_finite() || main <= 0.0 || !resistance.is_finite() || resistance < 0.0 {
        return Err(error(
            format!("circuit.elements.{}", element.id),
            "component values must be finite, positive with nonnegative parasitic resistance",
        ));
    }
    Ok(())
}
