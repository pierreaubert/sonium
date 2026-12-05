//! Original LAW19 shell mechanics coupled to computed AIRBAGA1 pressure.
//!
//! Computes porous B-phase losses with the original INTBAG=0 contact policy,
//! then consumes them after the next drift. Original TYPE7/TYPE11 and plane-wall forces
//! are integrated internally. Full-case histories remain unqualified.

// Rust guideline compliant 2026-10-09
#[path = "leak_shell_dynamics.rs"]
pub(crate) mod mechanics;
#[path = "leak_monitored_timestep.rs"]
mod monitored_timestep;
#[path = "leak_multirate.rs"]
pub(crate) mod multirate;
#[path = "leak_airbag_outflow.rs"]
pub(crate) mod outflow;
#[path = "leak_airbag_permeability.rs"]
mod permeability;
#[path = "leak_airbag_surface.rs"]
pub(crate) mod surface;
#[path = "leak_airbag_thermo.rs"]
pub(crate) mod thermo;
use sonium_fem::physics::fluid::airbag::FabricContact;
use sonium_qa::rad_parse::RadDeck;
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LossRates {
    pub(crate) mass: [f64; 6],
    pub(crate) energy: [f64; 6],
}
#[derive(Debug, Clone)]
pub(crate) struct Coupled {
    pub(crate) mechanics: mechanics::Dynamics,
    pub(crate) gas: thermo::Thermodynamics,
    // Immutable after construction; shared so per-step state clones stay cheap.
    surface: std::sync::Arc<surface::Surface>,
    external_pressure: f64,
    current_area: f64,
    timestep_factor: f64,
    pub(crate) gas_timestep: f64,
    pub(crate) surface_density: f64,
    permeability: std::sync::Arc<permeability::Permeability>,
    pub(crate) consumed_outlet_mass: f64,
    pub(crate) consumed_outlet_enthalpy: f64,
    pub(crate) vent_mass: f64,
    pub(crate) vent_nominal_enthalpy: f64,
    // None preserves the original monolithic B-phase interval exactly.
    gas_interval: Option<f64>,
    // Flat mechanical-load gather: shell-load node order plus, per surface
    // face in DOMDEC2 quad-then-triangle order, its corner load slots.
    load_order: Vec<i64>,
    pressure_gather: Vec<(i64, [usize; 4], usize)>,
    gather_complete: bool,
}
fn positions(mechanics: &mechanics::Dynamics) -> BTreeMap<i64, [f64; 3]> {
    mechanics
        .nodes
        .iter()
        .map(|(&id, n)| (id, n.state.position))
        .collect()
}
fn flat_positions(
    surface: &surface::Surface,
    mechanics: &mechanics::Dynamics,
) -> Result<Vec<[f64; 3]>, String> {
    surface
        .node_order()
        .iter()
        .map(|id| {
            mechanics
                .nodes
                .get(id)
                .map(|n| n.state.position)
                .ok_or_else(|| format!("missing airbag surface node{id}"))
        })
        .collect()
}
impl Coupled {
    /// Initializes the physical mesh, closed surface, and original gas/injector configuration.
    ///
    /// # Errors
    /// Rejects invalid cards, incompatible surface geometry or failing gas/shell startup.
    pub(crate) fn new(path: &Path, factor: f64) -> Result<Self, String> {
        let deck = RadDeck::parse_file(path).map_err(|e| e.to_string())?;
        let config = thermo::config::Configuration::from_deck(&deck)?;
        let initial = mechanics::assembly::initial::initialize(path)?;
        let mut mechanics = mechanics::Dynamics::new(&initial)?;
        mechanics.enable_original_wall(&deck)?;
        mechanics.enable_original_edges(&deck, &initial)?;
        mechanics.enable_original_faces(&deck, &initial)?;
        let surface = surface::Surface::from_part_surface(&deck, config.surface)?;
        let load_order: Vec<i64> = mechanics.shell_loads.nodes.keys().copied().collect();
        let load_slots: BTreeMap<_, _> = load_order
            .iter()
            .enumerate()
            .map(|(slot, &id)| (id, slot))
            .collect();
        let mut pressure_gather = Vec::new();
        let mut gather_complete = true;
        for arity in [4, 3] {
            for (&id, nodes) in surface
                .faces
                .iter()
                .filter(|(_, nodes)| nodes.len() == arity)
            {
                let mut slots = [0_usize; 4];
                for (corner, node) in nodes.iter().enumerate() {
                    match load_slots.get(node) {
                        Some(&slot) => slots[corner] = slot,
                        None => gather_complete = false,
                    }
                }
                pressure_gather.push((id, slots, nodes.len()));
            }
        }
        let permeability = permeability::Permeability::from_deck(&deck, &surface)?;
        let geometry = surface.evaluate(
            &positions(&mechanics),
            config.external_pressure,
            0.,
            config.external_pressure,
        )?;
        let mut weighted_mass = 0.;
        let mut area = 0.;
        let mut initial_volume = 0.;
        // MONVOL_COMPUTE_VOLUME averages rho*thickness over current starter face area.
        for &id in &surface.starter_order {
            let face = &geometry.faces[&id];
            let element = initial
                .elements
                .get(&id)
                .ok_or("missing pressure-surface shell")?;
            weighted_mass += element.numerical.density * element.thickness * face.area;
            area += face.area;
            initial_volume += face.volume;
        }
        let surface_density = weighted_mass / area;
        // Starter MONVOL_COMPUTE_VOLUME sums faces directly. The engine's
        // six-bin geometry reduction belongs to the following A-phase, even
        // at time zero; using it for equilibrium suppresses startup leakage.
        let external_pressure = config.external_pressure;
        let mut gas =
            thermo::Thermodynamics::new(config, initial_volume, area, surface_density, factor)?;
        let gas_timestep = gas
            .advance(thermo::Step {
                time: 0.,
                dt: 0.,
                volume: geometry.volume,
                area: geometry.area,
                out_mass_rate: [0.; 6],
                out_energy_rate: [0.; 6],
            })?
            .timestep;
        Ok(Self {
            mechanics,
            gas,
            surface: std::sync::Arc::new(surface),
            external_pressure,
            current_area: geometry.area,
            timestep_factor: factor,
            gas_timestep,
            surface_density,
            permeability: std::sync::Arc::new(permeability),
            consumed_outlet_mass: 0.,
            consumed_outlet_enthalpy: 0.,
            vent_mass: 0.,
            vent_nominal_enthalpy: 0.,
            gas_interval: None,
            load_order,
            pressure_gather,
            gather_complete,
        })
    }
    pub(crate) fn timestep_limit(&self) -> f64 {
        // Element/contact kernels use the original .9 factor. Scale that
        // mechanical minimum once; AIRBAGA1 already uses the requested factor.
        let mechanical =
            self.mechanics.timestep_limit() * (self.timestep_factor / (0.9_f32 as f64));
        let candidate = self.gas_timestep.min(mechanical);
        let corrected = monitored_timestep::Parameters {
            gamma: self.gas.state.gamma,
            viscosity: self.gas.configuration().viscosity,
            pressure: self.gas.state.pressure,
            volume: self.gas.physical_volume(),
            area: self.current_area,
            surface_density: self.surface_density,
        }
        .evaluate(candidate)
        .unwrap_or(0.);
        // RESOL's literal 1.1 is a default-real constant, promoted to f64.
        // Invalid monitored-volume state returns zero so advance fails closed.
        if self.mechanics.previous_dt > 0. {
            corrected.min((1.1_f32 as f64) * self.mechanics.previous_dt)
        } else {
            corrected
        }
    }
    /// Returns the immutable original pressure-surface connectivity.
    pub(crate) fn pressure_surface(&self) -> &surface::Surface {
        &self.surface
    }

    /// Returns current surface geometry and computed pressure forces.
    ///
    /// # Errors
    /// Rejects nonphysical current surface geometry or pressure loads.
    pub(crate) fn pressure_loads(&self) -> Result<surface::Response, String> {
        self.surface.evaluate_positions(
            &flat_positions(&self.surface, &self.mechanics)?,
            self.gas.state.pressure,
            self.gas.state.viscous_pressure,
            self.external_pressure,
        )
    }
    /// Gathers shell resistance followed by individual original pressure contributions.
    ///
    /// # Errors
    /// Rejects incomplete pressure faces or missing physical scatter nodes.
    pub(crate) fn mechanical_loads(
        &self,
        pressure: &surface::Response,
    ) -> Result<BTreeMap<i64, [f64; 6]>, String> {
        if pressure.faces.keys().ne(self.surface.faces.keys()) {
            return Err("incomplete original pressure faces".into());
        }
        if !self.gather_complete {
            return Err("missing pressure gather node".into());
        }
        // Flat slots in shell-load order; the cached gather retains DOMDEC2
        // append order (external-ID quads, then triangles) after shell slots.
        let mut flat: Vec<[f64; 6]> = self
            .mechanics
            .shell_loads
            .nodes
            .values()
            .map(|load| load.force.map(|value| -value))
            .collect();
        for &(id, slots, len) in &self.pressure_gather {
            let face = &pressure.faces[&id];
            for corner in 0..len {
                let load = &mut flat[slots[corner]];
                for (axis, value) in load.iter_mut().take(3).enumerate() {
                    *value += face.force[corner][axis];
                }
            }
        }
        Ok(self.load_order.iter().copied().zip(flat).collect())
    }

    /// Previews the selected combined skyline load sequence without advancing motion.
    ///
    /// # Errors
    /// Rejects incomplete pressure data, invalid intervals or failing nodal projections.
    pub(crate) fn nodal_epoch(
        &self,
        pressure: &surface::Response,
        dt: f64,
    ) -> Result<BTreeMap<i64, mechanics::nodal::Response>, String> {
        self.mechanics
            .nodal_epoch_total(&self.mechanical_loads(pressure)?, dt)
    }

    /// Computes original B-phase flow with contact-independent porous area.
    ///
    /// Initialization admits only the source-validated INTBAG=0 interface setup.
    ///
    /// # Errors
    /// Rejects invalid current geometry or gas flow.
    pub(crate) fn original_porous_flow(&self) -> Result<(outflow::Flow, [f64; 2]), String> {
        self.porous_flow(&BTreeMap::new(), FabricContact::None)
    }
    /// Advances original porous flow without requiring structural contact coverage.
    ///
    /// # Errors
    /// Rejects invalid flow or coupled updates without committing state.
    pub(crate) fn advance_original_porous(
        &mut self,
        dt: f64,
    ) -> Result<(mechanics::Response, outflow::Flow), String> {
        self.advance_porous(dt, &BTreeMap::new(), FabricContact::None)
    }
    /// Computes current B-phase porous flow from explicitly supplied contact coverage.
    ///
    /// # Errors
    /// Rejects incomplete/invalid coverage, unsupported geometry or invalid gas flow.
    pub(crate) fn porous_flow(
        &self,
        coverage: &BTreeMap<i64, f64>,
        contact: FabricContact,
    ) -> Result<(outflow::Flow, [f64; 2]), String> {
        let geometry = self.pressure_loads()?;
        let areas = self
            .permeability
            .effective_areas(&geometry, coverage, contact)?;
        // AIRBAGB1 uses DT1 (the completed drift interval) in its common cap.
        let flow = outflow::evaluate(
            self.gas.configuration(),
            self.gas.state,
            self.gas.working_volume(),
            areas[0] + areas[1],
            self.gas_interval.unwrap_or(self.mechanics.previous_dt),
        )?;
        Ok((flow, areas))
    }
    /// Advances using original porous flow losses and explicit current contact coverage.
    ///
    /// # Errors
    /// Rejects invalid coverage/flow or failing coupled updates without committing state.
    pub(crate) fn advance_porous(
        &mut self,
        dt: f64,
        coverage: &BTreeMap<i64, f64>,
        contact: FabricContact,
    ) -> Result<(mechanics::Response, outflow::Flow), String> {
        let (flow, _) = self.porous_flow(coverage, contact)?;
        // AIRBAGA1 accumulates RBAGHOL(19:20) using the preceding B-phase
        // nominal rates (21:22) over the new completed drift DT1. Nominal
        // enthalpy differs from the species-weighted losses consumed by gas A.
        let vent_mass = self.vent_mass + flow.mass_rate * dt;
        let vent_nominal_enthalpy = self.vent_nominal_enthalpy + flow.nominal_energy_rate * dt;
        if !vent_mass.is_finite() || !vent_nominal_enthalpy.is_finite() {
            return Err("overflowing nominal vent history".into());
        }
        let response = self.advance(
            dt,
            LossRates {
                mass: flow.mass_by_species,
                energy: flow.energy_by_species,
            },
        )?;
        self.vent_mass = vent_mass;
        self.vent_nominal_enthalpy = vent_nominal_enthalpy;
        Ok((response, flow))
    }
    /// Advances nodal/shell motion and the following gas A-phase atomically.
    ///
    /// Loss rates are evaluated at the current epoch and consumed over this
    /// completed drift. Gas pressure then belongs to the next force epoch.
    ///
    /// # Errors
    /// Rejects excessive timesteps or failing geometry, mechanical or gas updates.
    /// Every node, shell, gas bucket, work history and time remains unchanged on failure.
    pub(crate) fn advance(
        &mut self,
        dt: f64,
        losses: LossRates,
    ) -> Result<mechanics::Response, String> {
        if self.gas_interval.is_some() {
            return Err("cannot switch from subcycled to original coupled integration".into());
        }
        if !dt.is_finite() || dt <= 0. || dt > self.timestep_limit() {
            return Err("invalid coupled gas/mechanical timestep".into());
        }
        let current = self.pressure_loads()?;
        let mut mechanics = self.mechanics.clone();
        let response = mechanics.advance_total(&self.mechanical_loads(&current)?, dt)?;
        let geometry = self.surface.evaluate_positions(
            &flat_positions(&self.surface, &mechanics)?,
            self.external_pressure,
            0.,
            self.external_pressure,
        )?;
        let mut gas = self.gas.clone();
        let updated = gas.advance(thermo::Step {
            time: mechanics.time,
            dt,
            volume: geometry.volume,
            area: geometry.area,
            out_mass_rate: losses.mass,
            out_energy_rate: losses.energy,
        })?;
        let consumed_outlet_mass = self.consumed_outlet_mass + losses.mass.iter().sum::<f64>() * dt;
        let consumed_outlet_enthalpy =
            self.consumed_outlet_enthalpy + losses.energy.iter().sum::<f64>() * dt;
        if !consumed_outlet_mass.is_finite() || !consumed_outlet_enthalpy.is_finite() {
            return Err("overflowing consumed gas loss history".into());
        }
        self.mechanics = mechanics;
        self.gas = gas;
        self.gas_timestep = updated.timestep;
        self.current_area = geometry.area;
        self.consumed_outlet_mass = consumed_outlet_mass;
        self.consumed_outlet_enthalpy = consumed_outlet_enthalpy;
        Ok(response)
    }
}
