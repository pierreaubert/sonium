//! Loaded passive multi-driver systems with shared chambers and separate ports.
//!
//! RMS exp(+i omega t) phasors are used throughout. Mechanical chamber coupling
//! is retained as a full electrical multiport, not independent driver loads.
//! Independent piston termination loads are the default. An explicit full
//! exterior pressure/volume-flow map instead closes all mutual driver/port
//! feedback through the same circuit. An explicit lossless rear-fluid map
//! replaces chamber compliance and complete bore inertance. Thermoviscous
//! losses and nonlinear flow remain outside this linear tier.

// Rust guideline compliant 2026-02-21

use crate::{AcousticMedium, PortSpec, baffled_piston_mechanical_radiation_impedance};
use num_complex::Complex64;
use sonium_compute::HostMatrix;
use sonium_fem::physics::coupled::lumped_circuit::network::{CircuitNetwork, ImpedanceFn};
use sonium_solvers::dense::DenseMatrix;
use sonium_speaker_contract::FidelityLabel;
use sonium_speaker_contract::circuit::ElementLaw;
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use std::collections::{BTreeMap, BTreeSet};

#[doc(inline)]
pub use sonium_speaker_contract::passive_result::{
    ExteriorAcousticLoadPoint, ExteriorAcousticLoadSweep, InteriorAcousticLoadPoint,
    InteriorAcousticLoadSweep, PassiveComponentPoint, PassiveDriverPoint, PassivePortPoint,
    PassivePowerLedger, PassiveSystemPoint, PassiveSystemSweep,
};

fn pair(z: Complex64) -> [f64; 2] {
    [z.re, z.im]
}
fn inverse(a: &HostMatrix<Complex64>) -> Result<HostMatrix<Complex64>, String> {
    let n = a.nrows();
    let dense = DenseMatrix::from_row_major_vec(n, n, a.as_slice().to_vec());
    let factors = sonium_solvers::direct::lu_factorize(&dense)
        .map_err(|e| format!("coupled system is singular: {e:?}"))?;
    let mut result = HostMatrix::from_elem(n, n, Complex64::new(0.0, 0.0));
    for col in 0..n {
        let mut rhs = vec![Complex64::new(0.0, 0.0); n];
        rhs[col] = Complex64::new(1.0, 0.0);
        let x = factors
            .solve(&rhs)
            .map_err(|e| format!("coupled inverse failed: {e:?}"))?;
        for row in 0..n {
            result[[row, col]] = x[row];
        }
    }
    Ok(result)
}
fn multiply(a: &HostMatrix<Complex64>, x: &[Complex64]) -> Vec<Complex64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[[i, j]] * x[j]).sum())
        .collect()
}
fn norm(x: &[Complex64]) -> f64 {
    x.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt()
}
fn element_impedance(law: &ElementLaw, omega: f64) -> Option<Complex64> {
    match *law {
        ElementLaw::Resistor { resistance_ohm } => Some(Complex64::new(resistance_ohm, 0.0)),
        ElementLaw::Inductor {
            inductance_h,
            resistance_ohm,
        } => Some(Complex64::new(resistance_ohm, omega * inductance_h)),
        ElementLaw::Capacitor {
            capacitance_f,
            resistance_ohm,
        } => Some(Complex64::new(
            resistance_ohm,
            -1.0 / (omega * capacitance_f),
        )),
        ElementLaw::Wire => None,
    }
}
fn add_current(kcl: &mut [Complex64], p: usize, n: usize, current: Complex64) {
    kcl[p] += current;
    kcl[n] -= current;
}

fn validate_exterior_sweep(
    document: &ProjectDocument,
    drive: &sonium_speaker_contract::legacy::UiDrive,
    spacing: sonium_speaker_contract::frequency_grid::FrequencySpacing,
    load: &ExteriorAcousticLoadSweep,
) -> Result<(), String> {
    let medium = AcousticMedium::standard_air();
    for (supplied, expected) in [
        (load.air_density_kg_per_m3, medium.density_kg_per_m3),
        (load.sound_speed_m_per_s, medium.sound_speed_m_per_s),
    ] {
        if !supplied.is_finite() || (supplied - expected).abs() > 1e-12 * expected {
            return Err(
                "exterior load medium must match the network density and sound speed".into(),
            );
        }
    }
    let ids: Vec<_> = document
        .product
        .drivers
        .iter()
        .map(|d| d.id.as_str())
        .chain(document.product.ports.iter().map(|p| p.id.as_str()))
        .collect();
    if load
        .source_ids
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        != ids
    {
        return Err(
            "exterior load source IDs must match all drivers then all ports in product order"
                .into(),
        );
    }
    if load.points.len() != drive.points {
        return Err("exterior load must cover the exact network frequency grid".into());
    }
    if load.port_internal_end_correction_m.len() != document.product.ports.len()
        || document.product.ports.iter().any(|port| {
            load.port_internal_end_correction_m
                .get(&port.id)
                .is_none_or(|value| !value.is_finite() || *value < 0.0)
        })
    {
        return Err("exterior load requires one explicit nonnegative internal end correction for every port".into());
    }
    let frequencies = spacing.frequencies(drive)?;
    for (point, frequency) in load.points.iter().zip(frequencies) {
        if !point.frequency_hz.is_finite()
            || (frequency - point.frequency_hz).abs() > 1e-12 * frequency
        {
            return Err("exterior load frequency does not match the selected network study".into());
        }
        validate_exterior_matrix(&point.impedance_pa_s_per_m3, ids.len())
            .map_err(|error| format!("exterior load at {frequency} Hz: {error}"))?;
    }
    Ok(())
}

fn validate_exterior_matrix(values: &[Vec<[f64; 2]>], n: usize) -> Result<(), String> {
    if values.len() != n
        || values.iter().any(|row| row.len() != n)
        || values.iter().flatten().flatten().any(|v| !v.is_finite())
    {
        return Err("impedance matrix dimensions or finite values are invalid".into());
    }
    let z = |i: usize, j: usize| Complex64::new(values[i][j][0], values[i][j][1]);
    let scale = values
        .iter()
        .flatten()
        .map(|v| v[0].hypot(v[1]))
        .fold(0.0_f64, f64::max);
    // Same reciprocity accuracy as the existing product radiation contract.
    let reciprocity_tolerance = 1e-6 * scale.max(1e-30);
    let mut hermitian = HostMatrix::from_elem(n, n, Complex64::new(0.0, 0.0));
    for i in 0..n {
        for j in 0..n {
            if (z(i, j) - z(j, i)).norm() > reciprocity_tolerance {
                return Err("exterior impedance is not reciprocal within 1e-6".into());
            }
            hermitian[[i, j]] = z(i, j) * 0.5 + z(j, i).conj() * 0.5;
        }
    }
    let resistance_scale = hermitian
        .as_slice()
        .iter()
        .map(|v| v.norm())
        .fold(0.0_f64, f64::max);
    // Roundoff floor is relative to the resistance, never to a large reactive
    // impedance that could hide an active radiation mode.
    let tolerance = 1e-10 * resistance_scale.max(1e-30);
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| hermitian[[i, i]].re.total_cmp(&hermitian[[j, j]].re))
            .expect("nonempty remaining principal block");
        if pivot != k {
            for j in 0..n {
                let temporary = hermitian[[k, j]];
                hermitian[[k, j]] = hermitian[[pivot, j]];
                hermitian[[pivot, j]] = temporary;
            }
            for i in 0..n {
                let temporary = hermitian[[i, k]];
                hermitian[[i, k]] = hermitian[[i, pivot]];
                hermitian[[i, pivot]] = temporary;
            }
        }
        let diagonal = hermitian[[k, k]].re;
        if diagonal < -tolerance {
            return Err("exterior impedance has an active acoustic mode".into());
        }
        if diagonal <= tolerance {
            if (k..n).any(|i| (k..n).any(|j| hermitian[[i, j]].norm() > tolerance)) {
                return Err(
                    "exterior impedance has an active or unresolved null acoustic mode".into(),
                );
            }
            break;
        }
        for i in k + 1..n {
            for j in k + 1..n {
                let update = hermitian[[i, k]] * hermitian[[k, j]] / diagonal;
                hermitian[[i, j]] -= update;
            }
        }
    }
    Ok(())
}

/// Solves a typed passive-system study with fully loaded driver terminals.
///
/// Retains shared-chamber mechanical coupling and each physical port's acoustic
/// branch. Uses RMS exp(+i omega t), explicit SI units, and average powers.
///
/// # Errors
/// Returns a named validation, resource, singularity, residual, or power error.
pub fn evaluate_passive_system(
    document: &ProjectDocument,
    study_id: &str,
) -> Result<PassiveSystemSweep, String> {
    evaluate_passive_system_impl(document, study_id, None, None)
}

/// Solves the passive network with full identified exterior acoustic feedback.
///
/// The supplied RMS exp(+i omega t) matrices map outward aperture volume flow
/// to average front pressure. They replace every independent piston load.
/// Every physical port requires an explicit internal end correction; the
/// document's total correction is not added to a resolved exterior load.
/// The returned result retains the exact supplied matrices and corrections.
///
/// # Errors
/// Rejects unmatched sources/frequencies, missing port corrections, nonfinite,
/// nonreciprocal or active loads, and the usual circuit/residual/power failures.
pub fn evaluate_passive_system_with_exterior_load(
    document: &ProjectDocument,
    study_id: &str,
    exterior: &ExteriorAcousticLoadSweep,
) -> Result<PassiveSystemSweep, String> {
    evaluate_passive_system_impl(document, study_id, Some(exterior), None)
}

/// Solve the circuit with complete lossless rear-fluid feedback.
///
/// All chamber compliance and port neck/end inertance are replaced by the
/// supplied FEM map. Default front terminations are complete baffled-piston
/// self loads, including the port outer-mouth reactance. Optional full exterior
/// feedback replaces those terminations; its inner corrections must be zero
/// because the interior already resolves the junctions and complete bores.
/// Outward circuit flow is negated before applying the inward-flow rear map.
///
/// # Errors
/// Rejects mismatched product, grid, source order, medium, invalid geometry
/// metadata, nonreciprocal or nonlossless rear maps, duplicate port inertance,
/// and existing circuit, exterior passivity and residual/power failures.
pub fn evaluate_passive_system_with_acoustic_loads(
    document: &ProjectDocument,
    study_id: &str,
    interior: &InteriorAcousticLoadSweep,
    exterior: Option<&ExteriorAcousticLoadSweep>,
) -> Result<PassiveSystemSweep, String> {
    evaluate_passive_system_impl(document, study_id, exterior, Some(interior))
}

fn evaluate_passive_system_impl(
    document: &ProjectDocument,
    study_id: &str,
    exterior: Option<&ExteriorAcousticLoadSweep>,
    interior: Option<&InteriorAcousticLoadSweep>,
) -> Result<PassiveSystemSweep, String> {
    document.validate().map_err(|e| e.to_string())?;
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id)
        .ok_or("unknown passive system study")?;
    if !study.study.enabled || study.study.fidelity != FidelityLabel::Lumped {
        return Err("passive system requires an enabled lumped study".into());
    }
    let Some(StudyInputs::PassiveSystem {
        drive,
        switch_states,
        frequency_spacing,
    }) = &study.inputs
    else {
        return Err("study does not carry passive system inputs".into());
    };
    // Bound dense multiport and MNA work before allocating user-controlled sizes.
    if document.product.drivers.len() > 32
        || document.product.ports.len() > 32
        || !(2..=2000).contains(&drive.points)
    {
        return Err(
            "passive system budget permits up to 32 drivers, 32 ports and 2000 frequencies".into(),
        );
    }
    let circuit = document
        .product
        .passive_circuit
        .as_ref()
        .ok_or("missing passive circuit")?;
    let elements = circuit
        .selected_elements(switch_states)
        .map_err(|e| e.to_string())?;
    let mut labels = BTreeSet::from([0, circuit.source_nodes[0], circuit.source_nodes[1]]);
    for element in &elements {
        labels.extend(element.nodes);
    }
    for terminals in &circuit.drivers {
        labels.extend(terminals.nodes);
    }
    if labels.len() > 256 {
        return Err("passive circuit exceeds the 256-node budget".into());
    }
    let nodes: BTreeMap<_, _> = labels
        .into_iter()
        .enumerate()
        .map(|(index, label)| (label, index))
        .collect();
    let medium = AcousticMedium::standard_air();
    let drivers = &document.product.drivers;
    let n = drivers.len();
    let terminals: Vec<_> = drivers
        .iter()
        .map(|d| {
            let t = circuit
                .drivers
                .iter()
                .find(|t| t.driver_id == d.id)
                .expect("validated driver coverage");
            (nodes[&t.nodes[0]], nodes[&t.nodes[1]])
        })
        .collect();
    let source_nodes = (
        nodes[&circuit.source_nodes[0]],
        nodes[&circuit.source_nodes[1]],
    );
    if let Some(load) = exterior {
        validate_exterior_sweep(document, drive, *frequency_spacing, load)?;
    }
    if let Some(load) = interior {
        crate::passive_interior::validate(document, drive, *frequency_spacing, load)?;
        if exterior.is_some_and(|outer| {
            outer
                .port_internal_end_correction_m
                .values()
                .any(|v| *v != 0.0)
        }) {
            return Err("resolved interior already owns the complete port bores and internal junctions; exterior inner corrections must be zero".into());
        }
    }
    let mut result = PassiveSystemSweep {
        schema_version: 1,
        model: if interior.is_some() {
            "loaded passive multi-driver/port network with resolved lossless rear-fluid feedback"
        } else if exterior.is_some() {
            "loaded passive multi-driver/port network with full exterior acoustic feedback"
        } else {
            "loaded passive multi-driver electromechanical network; lumped chambers and separate ports"
        }.into(),
        switch_states: switch_states.clone(),
        air_density_kg_per_m3: medium.density_kg_per_m3,
        sound_speed_m_per_s: medium.sound_speed_m_per_s,
        assumptions: vec![
            if interior.is_some() {
                "Lossless resolved rear-fluid matrices include cavity modes and complete port bores; spatial/mesh convergence is not established"
            } else {
                "Linear, compact uniform-pressure chambers and lumped port inertances; no internal modes or resolved flow"
            }.into(),
            if exterior.is_some() {
                "All mutual exterior driver/port pressure loads are retained; exterior discretization must be qualified separately"
            } else {
                "Independent baffled-piston front loads; exterior mutual radiation feedback is omitted"
            }.into(),
            "Coils and passive components are cold; nonlinear and thermal compression are omitted".into(),
            if interior.is_some() {
                "Resolved interior replaces all chamber compliance and neck/internal-end inertance; exterior owns outer-mouth loading"
            } else if exterior.is_some() {
                "Port mass uses physical length plus explicitly supplied internal end correction; exterior model owns outer-mouth loading"
            } else {
                "Port end-correction mass and piston radiation resistance are retained without an extra reactive end load"
            }.into(),
        ],
        exterior_load: exterior.cloned(),
        interior_load: interior.cloned(),
        points: Vec::with_capacity(drive.points),
    };
    let source_count = n + document.product.ports.len();
    // All acoustic unknowns are outward volume flows. This keeps the
    // pressure/flow matrix work-conjugate even when source areas differ.
    let areas: Vec<_> = drivers
        .iter()
        .map(|d| d.lumped.sd_m2)
        .chain(
            document
                .product
                .ports
                .iter()
                .map(|p| std::f64::consts::PI * p.radius_m.powi(2)),
        )
        .collect();
    let chambers: Vec<_> = drivers
        .iter()
        .map(|d| d.rear_chamber_id.as_str())
        .chain(document.product.ports.iter().map(|p| p.chamber_id.as_str()))
        .collect();
    for (index, frequency_hz) in frequency_spacing
        .frequencies(drive)?
        .into_iter()
        .enumerate()
    {
        let omega = std::f64::consts::TAU * frequency_hz;
        let mut radiation =
            HostMatrix::from_elem(source_count, source_count, Complex64::new(0.0, 0.0));
        let mut port_intrinsic = Vec::new();
        for (k, port) in document.product.ports.iter().enumerate() {
            let z = if interior.is_some() {
                // Complete bores and inner junctions are present in the FEM.
                // Front loading below owns only the exterior termination.
                Complex64::new(0.0, 0.0)
            } else if let Some(load) = exterior {
                // The exterior map owns the complete outer termination.
                // Do not evaluate or retain any independent piston load.
                Complex64::new(
                    0.0,
                    omega
                        * medium.density_kg_per_m3
                        * (port.length_m + load.port_internal_end_correction_m[&port.id])
                        / areas[n + k],
                )
            } else {
                PortSpec {
                    radius_m: port.radius_m,
                    length_m: port.length_m,
                    end_correction_m: port.end_correction_m,
                    resistance_pa_s_per_m3: 0.0,
                }
                .acoustic_impedance(frequency_hz, medium)
                .map_err(|e| e.to_string())?
            };
            if !z.is_finite() {
                return Err(format!(
                    "nonfinite internal port impedance at {frequency_hz} Hz"
                ));
            }
            port_intrinsic.push(Complex64::new(0.0, z.im));
            radiation[[n + k, n + k]] = if let Some(load) = interior.filter(|_| exterior.is_none())
            {
                let actual_area = load.interface_areas_m2[n + k];
                baffled_piston_mechanical_radiation_impedance(
                    (actual_area / std::f64::consts::PI).sqrt(),
                    frequency_hz,
                    medium,
                )
                .map_err(|e| e.to_string())?
                    / actual_area.powi(2)
            } else {
                Complex64::new(z.re, 0.0)
            };
        }
        let mut electrical = Vec::new();
        for (i, driver) in drivers.iter().enumerate() {
            let d = driver.lumped;
            if exterior.is_none() {
                radiation[[i, i]] = baffled_piston_mechanical_radiation_impedance(
                    (d.sd_m2 / std::f64::consts::PI).sqrt(),
                    frequency_hz,
                    medium,
                )
                .map_err(|e| e.to_string())?
                    / d.sd_m2.powi(2);
            }
            electrical.push(Complex64::new(d.re_ohm, omega * d.le_h));
        }
        if let Some(load) = exterior {
            for i in 0..source_count {
                for j in 0..source_count {
                    let [re, im] = load.points[index].impedance_pa_s_per_m3[i][j];
                    radiation[[i, j]] = Complex64::new(re, im);
                }
            }
        }
        let chamber_z: BTreeMap<_, _> = document
            .product
            .chambers
            .iter()
            .map(|chamber| {
                let compliance = chamber.volume_m3
                    / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));
                (
                    chamber.id.as_str(),
                    Complex64::new(0.0, -1.0 / (omega * compliance)),
                )
            })
            .collect();
        let mut acoustic = radiation.clone();
        for i in 0..source_count {
            if i < n {
                let d = drivers[i].lumped;
                acoustic[[i, i]] += Complex64::new(
                    d.rms_n_s_per_m,
                    omega * d.mms_kg - 1.0 / (omega * d.cms_m_per_n),
                ) / areas[i].powi(2);
            } else {
                acoustic[[i, i]] += port_intrinsic[i - n];
            }
            for j in 0..source_count {
                if let Some(load) =
                    interior.filter(|load| load.points[index].reference_mobility.is_none())
                {
                    let [re, im] = load.points[index].impedance_pa_s_per_m3[i][j];
                    acoustic[[i, j]] += Complex64::new(re, im);
                } else if interior.is_none() && chambers[i] == chambers[j] {
                    acoustic[[i, j]] += chamber_z[chambers[i]];
                }
            }
        }
        let reference = interior.and_then(|load| load.points[index].reference_mobility.as_ref());
        let acoustic_inverse = if let Some(reference) = reference {
            let g = |i: usize, j: usize| {
                let z = reference.outward_mobility_m3_per_pa_s[i][j];
                Complex64::new(z[0], z[1])
            };
            let mut closure =
                HostMatrix::from_elem(source_count, source_count, Complex64::default());
            for i in 0..source_count {
                for j in 0..source_count {
                    closure[[i, j]] = (0..source_count)
                        .map(|k| {
                            g(i, k)
                                * (acoustic[[k, j]]
                                    - if k == j {
                                        Complex64::new(reference.resistance_pa_s_per_m3[k], 0.)
                                    } else {
                                        Complex64::default()
                                    })
                        })
                        .sum();
                    if i == j {
                        closure[[i, j]] += 1.;
                    }
                }
            }
            let closure_inverse = inverse(&closure)?;
            let mut mobility =
                HostMatrix::from_elem(source_count, source_count, Complex64::default());
            for i in 0..source_count {
                for j in 0..source_count {
                    mobility[[i, j]] = (0..source_count)
                        .map(|k| closure_inverse[[i, k]] * g(k, j))
                        .sum();
                }
            }
            mobility
        } else {
            inverse(&acoustic)?
        };
        let mut electrical_load = HostMatrix::from_elem(n, n, Complex64::new(0.0, 0.0));
        for i in 0..n {
            for j in 0..n {
                electrical_load[[i, j]] = (drivers[i].lumped.bl_t_m / areas[i])
                    * acoustic_inverse[[i, j]]
                    * (drivers[j].lumped.bl_t_m / areas[j]);
            }
            electrical_load[[i, i]] += electrical[i];
        }
        let admittance = inverse(&electrical_load)?;
        let mut network = CircuitNetwork::new();
        network
            .add_coupled_admittance(terminals.clone(), admittance.clone())
            .map_err(|e| e.to_string())?;
        let source = network.add_voltage_source(source_nodes.0, source_nodes.1);
        let mut wires = BTreeMap::new();
        for element in &elements {
            let (p, n) = (nodes[&element.nodes[0]], nodes[&element.nodes[1]]);
            if let Some(z) = element_impedance(&element.law, omega) {
                network.add_impedance_port(p, n, ImpedanceFn::new(move |_| z));
            } else {
                wires.insert(element.id.as_str(), network.add_voltage_source(p, n));
            }
        }
        let solution = network
            .solve(omega, &[(source, Complex64::new(drive.voltage_vrms, 0.0))])
            .map_err(|e| format!("passive circuit at {frequency_hz} Hz: {e}"))?;
        let voltages: Vec<_> = terminals
            .iter()
            .map(|&(p, n)| solution.voltage_across(p, n))
            .collect();
        let currents = multiply(&admittance, &voltages);
        let forces: Vec<_> = (0..source_count)
            .map(|i| {
                if i < n {
                    currents[i] * (drivers[i].lumped.bl_t_m / areas[i])
                } else {
                    Complex64::new(0.0, 0.0)
                }
            })
            .collect();
        let volume_flows = multiply(&acoustic_inverse, &forces);
        let velocities: Vec<_> = (0..n).map(|i| volume_flows[i] / areas[i]).collect();
        let front_pressures = multiply(&radiation, &volume_flows);
        let physical_pressure = multiply(&acoustic, &volume_flows);
        let reference_effort: Option<Vec<_>> = reference.map(|r| {
            (0..source_count)
                .map(|i| {
                    forces[i] - physical_pressure[i] + r.resistance_pa_s_per_m3[i] * volume_flows[i]
                })
                .collect()
        });
        let source_current = solution.vsource_current(source);
        if source_current.norm() < 1e-18 {
            return Err(format!("open source circuit at {frequency_hz} Hz"));
        }
        let mut kcl = vec![Complex64::new(0.0, 0.0); nodes.len()];
        add_current(&mut kcl, source_nodes.0, source_nodes.1, -source_current);
        for (&(p, n), &current) in terminals.iter().zip(&currents) {
            add_current(&mut kcl, p, n, current);
        }
        let mut components = Vec::new();
        let mut circuit_loss = 0.0;
        for element in &elements {
            let (p, n) = (nodes[&element.nodes[0]], nodes[&element.nodes[1]]);
            let voltage = solution.voltage_across(p, n);
            let current = if let Some(z) = element_impedance(&element.law, omega) {
                voltage / z
            } else {
                -solution.vsource_current(wires[element.id.as_str()])
            };
            let loss = (voltage * current.conj()).re;
            circuit_loss += loss;
            add_current(&mut kcl, p, n, current);
            components.push(PassiveComponentPoint {
                component_id: element.id.clone(),
                voltage_rms_v: pair(voltage),
                current_rms_a: pair(current),
                dissipation_w: loss,
            });
        }
        let mut pressures = BTreeMap::new();
        for chamber in &document.product.chambers {
            let flow: Complex64 = chambers
                .iter()
                .zip(&volume_flows)
                .filter(|(id, _)| **id == chamber.id)
                .map(|(_, q)| *q)
                .sum();
            let pressure = if let Some(reference) = reference {
                reference.chamber_mean_pressure_per_effort[&chamber.id]
                    .iter()
                    .zip(reference_effort.as_ref().expect("reference efforts"))
                    .map(|(p, h)| Complex64::new(p[0], p[1]) * h)
                    .sum()
            } else if let Some(load) = interior {
                load.points[index].chamber_mean_pressure_per_flow[&chamber.id]
                    .iter()
                    .zip(&volume_flows)
                    .map(|(z, q)| -Complex64::new(z[0], z[1]) * q)
                    .sum()
            } else {
                -chamber_z[chamber.id.as_str()] * flow
            };
            pressures.insert(chamber.id.clone(), pressure);
        }
        let rear_pressures: Option<Vec<Complex64>> = if reference.is_some() {
            Some(
                physical_pressure
                    .iter()
                    .zip(&forces)
                    .map(|(p, f)| p - f)
                    .collect(),
            )
        } else {
            interior.map(|load| {
                load.points[index]
                    .impedance_pa_s_per_m3
                    .iter()
                    .map(|row| {
                        row.iter()
                            .zip(&volume_flows)
                            .map(|(z, q)| -Complex64::new(z[0], z[1]) * q)
                            .sum()
                    })
                    .collect()
            })
        };
        let mut ports = Vec::new();
        let mut port_power = 0.0;
        for (k, port) in document.product.ports.iter().enumerate() {
            let i = n + k;
            let flow = volume_flows[i];
            let outlet_area = interior.map(|load| load.interface_areas_m2[i]);
            let velocity = flow / outlet_area.unwrap_or(areas[i]);
            port_power += (front_pressures[i] * flow.conj()).re;
            ports.push(PassivePortPoint {
                port_id: port.id.clone(),
                volume_flow_rms_m3_per_s: pair(flow),
                outlet_mean_velocity_rms_m_per_s: pair(velocity),
                outlet_area_m2: outlet_area,
                outlet_mean_peak_mach: std::f64::consts::SQRT_2 * velocity.norm()
                    / medium.sound_speed_m_per_s,
            });
        }
        let mut ledger = PassivePowerLedger {
            source_w: drive.voltage_vrms * source_current.re,
            circuit_loss_w: circuit_loss,
            coil_loss_w: 0.0,
            suspension_loss_w: 0.0,
            driver_radiation_w: 0.0,
            port_radiation_w: port_power,
            interior_boundary_work_w: rear_pressures.as_ref().map_or(0.0, |p| {
                p.iter()
                    .zip(&volume_flows)
                    .map(|(p, q)| -(p * q.conj()).re)
                    .sum()
            }),
            closure_error_w: 0.0,
        };
        let mut driver_results = Vec::new();
        for (i, driver) in drivers.iter().enumerate() {
            ledger.coil_loss_w += driver.lumped.re_ohm * currents[i].norm_sqr();
            ledger.suspension_loss_w += driver.lumped.rms_n_s_per_m * velocities[i].norm_sqr();
            ledger.driver_radiation_w += (front_pressures[i] * volume_flows[i].conj()).re;
            driver_results.push(PassiveDriverPoint {
                driver_id: driver.id.clone(),
                terminal_voltage_rms_v: pair(voltages[i]),
                current_rms_a: pair(currents[i]),
                velocity_rms_m_per_s: pair(velocities[i]),
                peak_excursion_m: std::f64::consts::SQRT_2 * velocities[i].norm() / omega,
            });
        }
        ledger.closure_error_w = ledger.source_w
            - ledger.circuit_loss_w
            - ledger.coil_loss_w
            - ledger.suspension_loss_w
            - ledger.driver_radiation_w
            - ledger.port_radiation_w
            - ledger.interior_boundary_work_w;
        let mut residual = multiply(&acoustic, &volume_flows);
        for (value, force) in residual.iter_mut().zip(&forces) {
            *value -= force;
        }
        if let Some(reference) = reference {
            let h = reference_effort.as_ref().expect("reference efforts");
            residual = (0..source_count)
                .map(|i| {
                    let predicted: Complex64 = reference.outward_mobility_m3_per_pa_s[i]
                        .iter()
                        .zip(h)
                        .map(|(g, h)| Complex64::new(g[0], g[1]) * h)
                        .sum();
                    (volume_flows[i] - predicted) * reference.resistance_pa_s_per_m3[i]
                })
                .collect();
        }
        let mechanical_residual = norm(&residual) / norm(&forces).max(1e-20);
        let electrical_residual: Vec<_> = (0..n)
            .map(|i| {
                voltages[i] - electrical[i] * currents[i] - drivers[i].lumped.bl_t_m * velocities[i]
            })
            .collect();
        let coupling_residual =
            mechanical_residual.max(norm(&electrical_residual) / norm(&voltages).max(1e-20));
        let kcl_residual = norm(&kcl[1..]) / source_current.norm().max(1e-20);
        // Absolute floor handles vanishing drive; relative gates retain precision
        // for ordinary operating points. These are numerical, not hardware gates.
        if !coupling_residual.is_finite()
            || !kcl_residual.is_finite()
            || coupling_residual > 1e-8
            || kcl_residual > 1e-8
            || !ledger.closure_error_w.is_finite()
            || ledger.source_w < -1e-10
            || ledger.closure_error_w.abs() > 1e-10 + 1e-7 * ledger.source_w.abs()
        {
            return Err(format!(
                "passive-system residual/power gate failed at {frequency_hz} Hz"
            ));
        }
        let geometric_bounds = document.product.cabinet.as_ref().map(|cabinet| {
            let largest = cabinet.outer_size_m.into_iter().fold(0.0_f64, f64::max);
            frequency_hz <= medium.sound_speed_m_per_s / (4.0 * largest)
                && document.product.ports.iter().all(|p| {
                    frequency_hz
                        <= 0.5 * 1.8412 * medium.sound_speed_m_per_s
                            / (std::f64::consts::TAU * p.radius_m)
                })
        });
        result.points.push(PassiveSystemPoint {
            frequency_hz,
            within_conservative_lumped_geometry_bounds: geometric_bounds,
            impedance_ohm: pair(Complex64::new(drive.voltage_vrms, 0.0) / source_current),
            source_current_rms_a: pair(source_current),
            drivers: driver_results,
            ports,
            chamber_pressure_rms_pa: pressures.into_iter().map(|(id, p)| (id, pair(p))).collect(),
            exterior_pressure_rms_pa: exterior.map(|load| {
                load.source_ids
                    .iter()
                    .cloned()
                    .zip(front_pressures.iter().copied().map(pair))
                    .collect()
            }),
            interior_pressure_rms_pa: interior.zip(rear_pressures.as_ref()).map(|(load, p)| {
                load.source_ids
                    .iter()
                    .cloned()
                    .zip(p.iter().copied().map(pair))
                    .collect()
            }),
            components,
            circuit_kcl_relative_residual: kcl_residual,
            coupling_relative_residual: coupling_residual,
            power: ledger,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_speaker_contract::circuit::{CircuitElement, DriverTerminals, PassiveCircuit};
    use sonium_speaker_contract::document::{Chamber, Driver, SpeakerProduct, StudySpec};
    use sonium_speaker_contract::legacy::{UiDrive, UiDriver};
    use sonium_speaker_contract::{WorkbenchStudy, WorkbenchStudyKind};

    fn reference(drivers: usize, shared: bool) -> ProjectDocument {
        let model = UiDriver {
            re_ohm: 6.0,
            le_h: 0.0,
            bl_t_m: 5.0,
            mms_kg: 0.02,
            cms_m_per_n: 0.0005,
            rms_n_s_per_m: 1.0,
            sd_m2: 0.01,
            xmax_m: 0.005,
        };
        let mut physical = Vec::new();
        let mut chambers = Vec::new();
        let mut terminals = Vec::new();
        for i in 0..drivers {
            let chamber = if shared {
                "box-0".to_owned()
            } else {
                format!("box-{i}")
            };
            physical.push(Driver {
                rear_interface_position_m: None,
                id: format!("driver-{i}"),
                position_m: None,
                normal: [0.0, 0.0, 1.0],
                lumped: model,
                rear_chamber_id: chamber.clone(),
            });
            if i == 0 || !shared {
                chambers.push(Chamber {
                    geometry: None,
                    id: chamber,
                    volume_m3: 0.02,
                });
            }
            terminals.push(DriverTerminals {
                driver_id: format!("driver-{i}"),
                nodes: [1, 0],
            });
        }
        ProjectDocument {
            schema_version: 2,
            name: "passive-system-reference".into(),
            product: SpeakerProduct {
                motors: Vec::new(),
                passive_circuit: Some(PassiveCircuit {
                    source_nodes: [1, 0],
                    elements: Vec::new(),
                    drivers: terminals,
                    controls: Vec::new(),
                }),
                cabinet: None,
                drivers: physical,
                chambers,
                ports: Vec::new(),
            },
            studies: vec![StudySpec {
                study: WorkbenchStudy {
                    id: "system".into(),
                    kind: WorkbenchStudyKind::EnclosureSystem,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PassiveSystem {
                    frequency_spacing: Default::default(),
                    drive: UiDrive {
                        voltage_vrms: 1.0,
                        start_hz: 100.0,
                        end_hz: 400.0,
                        points: 3,
                    },
                    switch_states: Vec::new(),
                }),
            }],
            imports: Vec::new(),
        }
    }

    fn external(
        document: &ProjectDocument,
        matrix: &[Vec<Complex64>],
        internal: BTreeMap<String, f64>,
    ) -> ExteriorAcousticLoadSweep {
        let Some(StudyInputs::PassiveSystem { drive, .. }) = &document.studies[0].inputs else {
            panic!("test study");
        };
        let medium = AcousticMedium::standard_air();
        ExteriorAcousticLoadSweep {
            air_density_kg_per_m3: medium.density_kg_per_m3,
            sound_speed_m_per_s: medium.sound_speed_m_per_s,
            source_ids: document
                .product
                .drivers
                .iter()
                .map(|d| d.id.clone())
                .chain(document.product.ports.iter().map(|p| p.id.clone()))
                .collect(),
            port_internal_end_correction_m: internal,
            points: (0..drive.points)
                .map(|i| ExteriorAcousticLoadPoint {
                    frequency_hz: drive.start_hz
                        * (drive.end_hz / drive.start_hz)
                            .powf(i as f64 / (drive.points - 1) as f64),
                    impedance_pa_s_per_m3: matrix
                        .iter()
                        .map(|row| row.iter().map(|z| pair(*z)).collect())
                        .collect(),
                })
                .collect(),
        }
    }

    fn value(pair: [f64; 2]) -> Complex64 {
        Complex64::new(pair[0], pair[1])
    }

    #[test]
    fn explicit_linear_acquisition_requires_the_same_exterior_load_frequencies() {
        let mut document = reference(1, false);
        let Some(StudyInputs::PassiveSystem {
            drive,
            frequency_spacing,
            ..
        }) = &mut document.studies[0].inputs
        else {
            panic!()
        };
        *frequency_spacing = sonium_speaker_contract::frequency_grid::FrequencySpacing::Linear;
        drive.points = 4;
        let mut load = external(
            &document,
            &[vec![Complex64::new(2000., 3000.)]],
            BTreeMap::new(),
        );
        assert!(
            evaluate_passive_system_with_exterior_load(&document, "system", &load)
                .unwrap_err()
                .contains("frequency")
        );
        for (p, f) in load.points.iter_mut().zip([100., 200., 300., 400.]) {
            p.frequency_hz = f;
        }
        let result =
            evaluate_passive_system_with_exterior_load(&document, "system", &load).unwrap();
        assert_eq!(
            result
                .points
                .iter()
                .map(|p| p.frequency_hz)
                .collect::<Vec<_>>(),
            vec![100., 200., 300., 400.]
        );
        assert!(
            result
                .points
                .iter()
                .all(|p| p.power.closure_error_w.abs() < 1e-10)
        );
    }

    #[test]
    fn mutual_exterior_load_changes_real_terminal_impedance_and_preserves_power() {
        let document = reference(2, false);
        let self_load = Complex64::new(2000.0, 3000.0);
        let mutual = Complex64::new(700.0, 1000.0);
        let matrix = vec![vec![self_load, mutual], vec![mutual, self_load]];
        let load = external(&document, &matrix, BTreeMap::new());
        let result = evaluate_passive_system_with_exterior_load(&document, "system", &load)
            .expect("full reciprocal exterior coupling");
        let model = document.product.drivers[0].lumped;
        let medium = AcousticMedium::standard_air();
        for point in result.points {
            let omega = std::f64::consts::TAU * point.frequency_hz;
            let compliance = 0.02 / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));
            let mechanical = Complex64::new(
                model.rms_n_s_per_m,
                omega * model.mms_kg - 1.0 / (omega * model.cms_m_per_n),
            ) + model.sd_m2.powi(2)
                * (self_load + mutual + Complex64::new(0.0, -1.0 / (omega * compliance)));
            let coil = Complex64::new(model.re_ohm, omega * model.le_h);
            let driver_impedance = coil + model.bl_t_m.powi(2) / mechanical;
            assert!((value(point.impedance_ohm) - driver_impedance / 2.0).norm() < 1e-11);
            let velocity = model.bl_t_m / (coil * mechanical + model.bl_t_m.powi(2));
            for driver in &point.drivers {
                assert!((value(driver.velocity_rms_m_per_s) - velocity).norm() < 1e-11);
            }
            let expected_power =
                2.0 * (self_load.re + mutual.re) * (model.sd_m2 * velocity).norm_sqr();
            assert!((point.power.driver_radiation_w - expected_power).abs() < 1e-12);
            assert!(point.power.closure_error_w.abs() < 1e-12);
        }
    }

    #[test]
    fn port_and_driver_mutual_feedback_matches_independent_schur_solution() {
        let mut document = reference(1, false);
        document
            .product
            .ports
            .push(sonium_speaker_contract::document::Port {
                wall_thickness_m: None,
                id: "port".into(),
                chamber_id: "box-0".into(),
                position_m: None,
                radius_m: 0.03,
                length_m: 0.15,
                end_correction_m: 0.04,
            });
        let zdd = Complex64::new(2000.0, 3000.0);
        let zpp = Complex64::new(4000.0, 1000.0);
        let zdp = Complex64::new(500.0, 200.0);
        let matrix = vec![vec![zdd, zdp], vec![zdp, zpp]];
        let internal = 0.01;
        let load = external(
            &document,
            &matrix,
            BTreeMap::from([("port".into(), internal)]),
        );
        let result = evaluate_passive_system_with_exterior_load(&document, "system", &load)
            .expect("driver and port full exterior coupling");
        assert_eq!(
            result
                .exterior_load
                .as_ref()
                .expect("retained load")
                .source_ids,
            vec!["driver-0", "port"]
        );
        let medium = AcousticMedium::standard_air();
        let d = document.product.drivers[0].lumped;
        for point in result.points {
            let omega = std::f64::consts::TAU * point.frequency_hz;
            let zc = Complex64::new(
                0.0,
                -medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2) / (omega * 0.02),
            );
            let za = Complex64::new(
                d.rms_n_s_per_m,
                omega * d.mms_kg - 1.0 / (omega * d.cms_m_per_n),
            ) / d.sd_m2.powi(2);
            let duct = Complex64::new(
                0.0,
                omega * medium.density_kg_per_m3 * (0.15 + internal)
                    / (std::f64::consts::PI * 0.03_f64.powi(2)),
            );
            let effective = za + zdd + zc - (zdp + zc).powi(2) / (duct + zpp + zc);
            let beta = d.bl_t_m / d.sd_m2;
            let ze = Complex64::new(d.re_ohm, omega * d.le_h);
            let qd = beta / (ze * effective + beta.powi(2));
            let qp = -(zdp + zc) * qd / (duct + zpp + zc);
            assert!((value(point.drivers[0].velocity_rms_m_per_s) - qd / d.sd_m2).norm() < 1e-11);
            assert!((value(point.ports[0].volume_flow_rms_m3_per_s) - qp).norm() < 1e-13);
            assert!((value(point.impedance_ohm) - ze - beta.powi(2) / effective).norm() < 1e-10);
            assert!(
                (value(point.chamber_pressure_rms_pa["box-0"]) + zc * (qd + qp)).norm() < 1e-10
            );
            assert!(point.coupling_relative_residual < 1e-12);
            assert!(point.power.closure_error_w.abs() < 1e-12);
        }
    }

    #[test]
    fn default_paired_port_network_matches_independent_parallel_chamber_formula() {
        let mut document = reference(1, false);
        for id in ["left", "right"] {
            document
                .product
                .ports
                .push(sonium_speaker_contract::document::Port {
                    wall_thickness_m: None,
                    id: id.into(),
                    chamber_id: "box-0".into(),
                    position_m: None,
                    radius_m: 0.03,
                    length_m: 0.15,
                    end_correction_m: 0.04,
                });
        }
        let result =
            evaluate_passive_system(&document, "system").expect("independent port branches");
        let medium = AcousticMedium::standard_air();
        let d = document.product.drivers[0].lumped;
        for point in result.points {
            let omega = std::f64::consts::TAU * point.frequency_hz;
            let compliance = 0.02 / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));
            let port = PortSpec {
                radius_m: 0.03,
                length_m: 0.15,
                end_correction_m: 0.04,
                resistance_pa_s_per_m3: 0.0,
            }
            .acoustic_impedance(point.frequency_hz, medium)
            .expect("port load");
            let box_load =
                Complex64::new(1.0, 0.0) / (Complex64::new(0.0, omega * compliance) + 2.0 / port);
            let front = baffled_piston_mechanical_radiation_impedance(
                (d.sd_m2 / std::f64::consts::PI).sqrt(),
                point.frequency_hz,
                medium,
            )
            .expect("piston");
            let mechanical = Complex64::new(
                d.rms_n_s_per_m,
                omega * d.mms_kg - 1.0 / (omega * d.cms_m_per_n),
            ) + front
                + d.sd_m2.powi(2) * box_load;
            let ze = Complex64::new(d.re_ohm, omega * d.le_h);
            let velocity = d.bl_t_m / (ze * mechanical + d.bl_t_m.powi(2));
            assert!(
                (value(point.impedance_ohm) - ze - d.bl_t_m.powi(2) / mechanical).norm() < 1e-10
            );
            for port_result in point.ports {
                assert!(
                    (value(port_result.volume_flow_rms_m3_per_s)
                        + d.sd_m2 * velocity * box_load / port)
                        .norm()
                        < 1e-13
                );
            }
        }
    }

    #[test]
    fn explicit_internal_correction_replaces_total_and_preserves_linear_scaling() {
        let mut document = reference(1, false);
        document
            .product
            .ports
            .push(sonium_speaker_contract::document::Port {
                wall_thickness_m: None,
                id: "port".into(),
                chamber_id: "box-0".into(),
                position_m: None,
                radius_m: 0.03,
                length_m: 0.15,
                end_correction_m: 0.04,
            });
        let matrix = vec![
            vec![Complex64::new(2000.0, 3000.0), Complex64::new(500.0, 200.0)],
            vec![Complex64::new(500.0, 200.0), Complex64::new(4000.0, 1000.0)],
        ];
        let load = external(&document, &matrix, BTreeMap::from([("port".into(), 0.01)]));
        let first = evaluate_passive_system_with_exterior_load(&document, "system", &load)
            .expect("first drive");
        document.product.ports[0].end_correction_m = 0.40;
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut document.studies[0].inputs {
            drive.voltage_vrms *= 2.0;
        }
        let second = evaluate_passive_system_with_exterior_load(&document, "system", &load)
            .expect("double drive");
        for (a, b) in first.points.iter().zip(&second.points) {
            assert!((value(a.impedance_ohm) - value(b.impedance_ohm)).norm() < 1e-12);
            assert!(
                (2.0 * value(a.ports[0].volume_flow_rms_m3_per_s)
                    - value(b.ports[0].volume_flow_rms_m3_per_s))
                .norm()
                    < 1e-14
            );
            assert!((4.0 * a.power.source_w - b.power.source_w).abs() < 1e-12);
            for (id, pressure) in a.exterior_pressure_rms_pa.as_ref().expect("front pressure") {
                assert!(
                    (2.0 * value(*pressure)
                        - value(b.exterior_pressure_rms_pa.as_ref().expect("front pressure")[id]))
                    .norm()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn full_load_checks_active_modes_not_only_the_excited_state() {
        let p = |a, b, c| vec![vec![[a, 0.0], [b, 0.0]], vec![[b, 0.0], [c, 0.0]]];
        assert!(validate_exterior_matrix(&p(1.0, 1.1, 1.0), 2).is_err());
        assert!(
            validate_exterior_matrix(&p(1.0, -1.0, 1.0), 2).is_ok(),
            "passive null mode"
        );
        assert!(validate_exterior_matrix(&p(0.0, 0.0, -1e-8), 2).is_err());
        let reactive = vec![
            vec![[0.0, 1e12], [0.0, 1.0]],
            vec![[0.0, 1.0], [-1e-8, 1e12]],
        ];
        assert!(
            validate_exterior_matrix(&reactive, 2).is_err(),
            "large reactance cannot hide active resistance"
        );
        let nonreciprocal = vec![vec![[1.0, 0.0], [0.1, 0.0]], vec![[0.2, 0.0], [1.0, 0.0]]];
        assert!(validate_exterior_matrix(&nonreciprocal, 2).is_err());
        assert!(validate_exterior_matrix(&[vec![[f64::NAN, 0.0]]], 1).is_err());
    }

    #[test]
    fn exterior_handoff_rejects_source_grid_and_port_mapping_mismatches() {
        let mut document = reference(1, false);
        let matrix = vec![vec![Complex64::new(100.0, 0.0)]];
        let mut load = external(&document, &matrix, BTreeMap::new());
        load.air_density_kg_per_m3 *= 1.01;
        assert!(
            evaluate_passive_system_with_exterior_load(&document, "system", &load)
                .unwrap_err()
                .contains("medium")
        );
        load.air_density_kg_per_m3 = AcousticMedium::standard_air().density_kg_per_m3;
        load.source_ids[0] = "other-driver".into();
        assert!(evaluate_passive_system_with_exterior_load(&document, "system", &load).is_err());
        load.source_ids[0] = "driver-0".into();
        load.points[1].frequency_hz *= 1.001;
        assert!(evaluate_passive_system_with_exterior_load(&document, "system", &load).is_err());
        document
            .product
            .ports
            .push(sonium_speaker_contract::document::Port {
                wall_thickness_m: None,
                id: "port".into(),
                chamber_id: "box-0".into(),
                position_m: None,
                radius_m: 0.03,
                length_m: 0.15,
                end_correction_m: 0.04,
            });
        let matrix = vec![
            vec![Complex64::new(100.0, 0.0), Complex64::new(0.0, 0.0)],
            vec![Complex64::new(0.0, 0.0), Complex64::new(100.0, 0.0)],
        ];
        let load = external(&document, &matrix, BTreeMap::new());
        assert!(
            evaluate_passive_system_with_exterior_load(&document, "system", &load)
                .unwrap_err()
                .contains("internal end correction")
        );
    }

    #[test]
    fn series_capacitor_matches_independent_complex_rc_reference() {
        let mut document = reference(1, false);
        document.product.drivers[0].lumped.bl_t_m = 1e-12;
        let circuit = document.product.passive_circuit.as_mut().expect("circuit");
        circuit.drivers[0].nodes = [2, 0];
        circuit.elements.push(CircuitElement {
            id: "series-cap".into(),
            nodes: [1, 2],
            law: ElementLaw::Capacitor {
                capacitance_f: 0.0001,
                resistance_ohm: 0.0,
            },
        });
        let cutoff = 1.0 / (std::f64::consts::TAU * 6.0 * 0.0001);
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut document.studies[0].inputs {
            drive.start_hz = cutoff / 2.0;
            drive.end_hz = cutoff * 2.0;
        }
        let result = evaluate_passive_system(&document, "system").expect("RC network");
        let point = &result.points[1];
        assert!((point.drivers[0].terminal_voltage_rms_v[0] - 0.5).abs() < 1e-10);
        assert!((point.drivers[0].terminal_voltage_rms_v[1] - 0.5).abs() < 1e-10);
        assert!((point.impedance_ohm[0] - 6.0).abs() < 1e-10);
        assert!((point.impedance_ohm[1] + 6.0).abs() < 1e-10);
    }

    #[test]
    fn parallel_independent_drivers_halve_input_impedance_and_double_power() {
        let single = evaluate_passive_system(&reference(1, false), "system").expect("single");
        let double = evaluate_passive_system(&reference(2, false), "system")
            .expect("two independent drivers");
        for (a, b) in single.points.iter().zip(&double.points) {
            for axis in 0..2 {
                assert!((a.impedance_ohm[axis] - 2.0 * b.impedance_ohm[axis]).abs() < 1e-10);
            }
            assert!((b.power.source_w - 2.0 * a.power.source_w).abs() < 1e-10);
            assert!(
                (b.drivers[0].velocity_rms_m_per_s[0] - b.drivers[1].velocity_rms_m_per_s[0]).abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn opposite_driver_polarities_cancel_shared_chamber_pressure() {
        let mut document = reference(2, true);
        document
            .product
            .passive_circuit
            .as_mut()
            .expect("circuit")
            .drivers[1]
            .nodes = [0, 1];
        let result = evaluate_passive_system(&document, "system").expect("shared chamber");
        for point in result.points {
            let pressure = point.chamber_pressure_rms_pa["box-0"];
            assert!(pressure[0].hypot(pressure[1]) < 1e-9);
            let a = point.drivers[0].velocity_rms_m_per_s;
            let b = point.drivers[1].velocity_rms_m_per_s;
            assert!((a[0] + b[0]).hypot(a[1] + b[1]) < 1e-12);
            assert!(point.power.closure_error_w.abs() < 1e-10);
        }
    }

    #[test]
    fn paired_ports_preserve_symmetry_and_voltage_scaling() {
        let mut document = reference(3, false);
        for (i, id) in ["left", "right"].iter().enumerate() {
            document
                .product
                .ports
                .push(sonium_speaker_contract::document::Port {
                    wall_thickness_m: None,
                    id: (*id).into(),
                    chamber_id: "box-0".into(),
                    position_m: Some([i as f64 * 0.1, 0.0, 0.0]),
                    radius_m: 0.03,
                    length_m: 0.15,
                    end_correction_m: 0.04,
                });
        }
        let first =
            evaluate_passive_system(&document, "system").expect("three-driver paired-port system");
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut document.studies[0].inputs {
            drive.voltage_vrms = 2.0;
        }
        let second = evaluate_passive_system(&document, "system").expect("double voltage");
        for (a, b) in first.points.iter().zip(&second.points) {
            assert_eq!(a.drivers.len(), 3);
            assert_eq!(a.ports.len(), 2);
            for axis in 0..2 {
                assert!(
                    (a.ports[0].volume_flow_rms_m3_per_s[axis]
                        - a.ports[1].volume_flow_rms_m3_per_s[axis])
                        .abs()
                        < 1e-14
                );
                assert!(
                    (2.0 * a.ports[0].volume_flow_rms_m3_per_s[axis]
                        - b.ports[0].volume_flow_rms_m3_per_s[axis])
                        .abs()
                        < 1e-14
                );
                assert!((a.impedance_ohm[axis] - b.impedance_ohm[axis]).abs() < 1e-10);
            }
            assert!((4.0 * a.power.source_w - b.power.source_w).abs() < 1e-10);
        }
    }
    fn uniform_rear(document: &ProjectDocument) -> InteriorAcousticLoadSweep {
        use sonium_speaker_contract::passive_result::passive_product_sha256;
        let Some(StudyInputs::PassiveSystem {
            drive,
            frequency_spacing,
            ..
        }) = &document.studies[0].inputs
        else {
            panic!("study");
        };
        let medium = AcousticMedium::standard_air();
        let ids: Vec<_> = document
            .product
            .drivers
            .iter()
            .map(|d| d.id.clone())
            .chain(document.product.ports.iter().map(|p| p.id.clone()))
            .collect();
        let chambers: Vec<_> = document
            .product
            .drivers
            .iter()
            .map(|d| d.rear_chamber_id.clone())
            .chain(document.product.ports.iter().map(|p| p.chamber_id.clone()))
            .collect();
        let points = frequency_spacing
            .frequencies(drive)
            .unwrap()
            .into_iter()
            .map(|frequency_hz| {
                let z: BTreeMap<_, _> = document
                    .product
                    .chambers
                    .iter()
                    .map(|c| {
                        (
                            c.id.clone(),
                            [
                                0.0,
                                -medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2)
                                    / (std::f64::consts::TAU * frequency_hz * c.volume_m3),
                            ],
                        )
                    })
                    .collect();
                InteriorAcousticLoadPoint {
                    reference_mobility: None,
                    frequency_hz,
                    impedance_pa_s_per_m3: chambers
                        .iter()
                        .map(|a| {
                            chambers
                                .iter()
                                .map(|b| if a == b { z[a] } else { [0.0; 2] })
                                .collect()
                        })
                        .collect(),
                    chamber_mean_pressure_per_flow: z
                        .iter()
                        .map(|(id, value)| {
                            (
                                id.clone(),
                                chambers
                                    .iter()
                                    .map(|c| if c == id { *value } else { [0.0; 2] })
                                    .collect(),
                            )
                        })
                        .collect(),
                }
            })
            .collect();
        InteriorAcousticLoadSweep {
            product_sha256: passive_product_sha256(&document.product).unwrap(),
            air_density_kg_per_m3: medium.density_kg_per_m3,
            sound_speed_m_per_s: medium.sound_speed_m_per_s,
            source_ids: ids,
            source_chamber_ids: chambers,
            interface_areas_m2: document
                .product
                .drivers
                .iter()
                .map(|d| d.lumped.sd_m2)
                .chain(
                    document
                        .product
                        .ports
                        .iter()
                        .map(|p| std::f64::consts::PI * p.radius_m.powi(2)),
                )
                .collect(),
            chamber_geometry_fingerprints: document
                .product
                .chambers
                .iter()
                .map(|c| (c.id.clone(), "analytic-uniform-chamber-test".into()))
                .collect(),
            chamber_fluid_volumes_m3: document
                .product
                .chambers
                .iter()
                .map(|c| (c.id.clone(), c.volume_m3))
                .collect(),
            points,
        }
    }

    #[test]
    fn resolved_uniform_rear_replaces_compliance_once_with_correct_flow_sign() {
        for shared in [false, true] {
            let document = reference(2, shared);
            let old = evaluate_passive_system(&document, "system").unwrap();
            let load = uniform_rear(&document);
            let resolved =
                evaluate_passive_system_with_acoustic_loads(&document, "system", &load, None)
                    .unwrap();
            for (a, b) in old.points.iter().zip(&resolved.points) {
                for k in 0..2 {
                    assert!((a.impedance_ohm[k] - b.impedance_ohm[k]).abs() < 1e-12);
                }
                for (id, p) in &a.chamber_pressure_rms_pa {
                    for (a, b) in p.iter().zip(b.chamber_pressure_rms_pa[id]) {
                        assert!((a - b).abs() < 1e-12);
                    }
                }
                let rear = b.interior_pressure_rms_pa.as_ref().unwrap();
                for d in &document.product.drivers {
                    assert_eq!(rear[&d.id], b.chamber_pressure_rms_pa[&d.rear_chamber_id]);
                }
                assert!(b.power.interior_boundary_work_w.abs() < 1e-14);
            }
        }
    }

    #[test]
    fn resolved_rear_rejects_wrong_identity_grid_active_modes_and_continuity() {
        let document = reference(2, true);
        let load = uniform_rear(&document);
        let reject = |bad: &InteriorAcousticLoadSweep| {
            evaluate_passive_system_with_acoustic_loads(&document, "system", bad, None).unwrap_err()
        };
        let mut bad = load.clone();
        bad.product_sha256 = "other-product".into();
        assert!(reject(&bad).contains("product"));
        let mut bad = load.clone();
        bad.source_ids.swap(0, 1);
        assert!(reject(&bad).contains("order"));
        let mut bad = load.clone();
        bad.points[0].frequency_hz *= 1.01;
        assert!(reject(&bad).contains("frequency"));
        let mut bad = load.clone();
        bad.points[0].impedance_pa_s_per_m3[0][0][0] = 1.;
        assert!(reject(&bad).contains("lossless"));
        let mut bad = load.clone();
        bad.points[0]
            .chamber_mean_pressure_per_flow
            .get_mut("box-0")
            .unwrap()[0][1] *= 0.99;
        assert!(reject(&bad).contains("continuity"));
        let mut bad = load.clone();
        bad.chamber_fluid_volumes_m3.insert("box-0".into(), 1e-308);
        assert!(reject(&bad).contains("overflows"));
        let mut changed = document.clone();
        changed.product.chambers[0].volume_m3 *= 1.01;
        assert!(
            evaluate_passive_system_with_acoustic_loads(&changed, "system", &load, None)
                .unwrap_err()
                .contains("product")
        );
    }
    #[test]
    fn reference_resistance_cancels_with_full_mutual_exterior_and_rejects_invalid_energy() {
        let document = reference(2, true);
        let matrix = vec![
            vec![Complex64::new(2000., 300.), Complex64::new(500., 100.)],
            vec![Complex64::new(500., 100.), Complex64::new(4000., 200.)],
        ];
        let outer = external(&document, &matrix, BTreeMap::new());
        let original = uniform_rear(&document);
        let expected = evaluate_passive_system_with_acoustic_loads(
            &document,
            "system",
            &original,
            Some(&outer),
        )
        .unwrap();
        let mut final_load = original.clone();
        for scale in [0.01, 1., 100.] {
            let mut load = original.clone();
            let n = load.source_ids.len();
            for point in &mut load.points {
                let resistance: Vec<_> = load
                    .interface_areas_m2
                    .iter()
                    .map(|a| scale * 1.204 * 343. / a)
                    .collect();
                let mut a = HostMatrix::from_elem(n, n, Complex64::default());
                for i in 0..n {
                    for j in 0..n {
                        a[[i, j]] = value(point.impedance_pa_s_per_m3[i][j]);
                        if i == j {
                            a[[i, j]] += resistance[i];
                        }
                    }
                }
                let g = inverse(&a).unwrap();
                let mean = point
                    .chamber_mean_pressure_per_flow
                    .iter()
                    .map(|(id, row)| {
                        (
                            id.clone(),
                            (0..n)
                                .map(|j| {
                                    pair(
                                        -(0..n)
                                            .map(|i| value(row[i]) * g[[i, j]])
                                            .sum::<Complex64>(),
                                    )
                                })
                                .collect(),
                        )
                    })
                    .collect();
                point.reference_mobility = Some(
                    sonium_speaker_contract::passive_result::InteriorReferenceMobility {
                        resistance_pa_s_per_m3: resistance,
                        outward_mobility_m3_per_pa_s: (0..n)
                            .map(|i| (0..n).map(|j| pair(g[[i, j]])).collect())
                            .collect(),
                        chamber_mean_pressure_per_effort: mean,
                    },
                );
                point.impedance_pa_s_per_m3.clear();
                point.chamber_mean_pressure_per_flow.clear();
            }
            let actual = evaluate_passive_system_with_acoustic_loads(
                &document,
                "system",
                &load,
                Some(&outer),
            )
            .unwrap();
            for (a, b) in expected.points.iter().zip(&actual.points) {
                assert!((value(a.impedance_ohm) - value(b.impedance_ohm)).norm() < 1e-8);
                for (id, p) in a.interior_pressure_rms_pa.as_ref().unwrap() {
                    assert!(
                        (value(*p) - value(b.interior_pressure_rms_pa.as_ref().unwrap()[id]))
                            .norm()
                            < 1e-8
                    );
                }
            }
            final_load = load;
        }
        let mut bad = final_load.clone();
        bad.points[0]
            .reference_mobility
            .as_mut()
            .unwrap()
            .resistance_pa_s_per_m3[0] = -1.;
        assert!(
            evaluate_passive_system_with_acoustic_loads(&document, "system", &bad, None).is_err()
        );
        let mut bad = final_load.clone();
        for value in bad.points[0]
            .reference_mobility
            .as_mut()
            .unwrap()
            .outward_mobility_m3_per_pa_s
            .iter_mut()
            .flatten()
            .flatten()
        {
            *value *= 2.;
        }
        assert!(
            evaluate_passive_system_with_acoustic_loads(&document, "system", &bad, None).is_err()
        );
        let mut bad = final_load;
        bad.points[0]
            .reference_mobility
            .as_mut()
            .unwrap()
            .chamber_mean_pressure_per_effort
            .values_mut()
            .next()
            .unwrap()[0][0] += 1.;
        assert!(
            evaluate_passive_system_with_acoustic_loads(&document, "system", &bad, None).is_err()
        );
    }

    #[test]
    fn resolved_rear_and_exterior_keep_mutual_feedback_and_reject_duplicate_inner_mass() {
        let document = reference(2, true);
        let matrix = vec![
            vec![Complex64::new(2000., 300.), Complex64::new(500., 100.)],
            vec![Complex64::new(500., 100.), Complex64::new(4000., 200.)],
        ];
        let exterior = external(&document, &matrix, BTreeMap::new());
        let rear = uniform_rear(&document);
        let old =
            evaluate_passive_system_with_exterior_load(&document, "system", &exterior).unwrap();
        let resolved = evaluate_passive_system_with_acoustic_loads(
            &document,
            "system",
            &rear,
            Some(&exterior),
        )
        .unwrap();
        for (a, b) in old.points.iter().zip(&resolved.points) {
            for (a, b) in a.impedance_ohm.iter().zip(b.impedance_ohm) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        let mut document = reference(1, false);
        document
            .product
            .ports
            .push(sonium_speaker_contract::document::Port {
                wall_thickness_m: None,
                id: "port".into(),
                chamber_id: "box-0".into(),
                position_m: None,
                radius_m: 0.03,
                length_m: 0.15,
                end_correction_m: 0.04,
            });
        let rear = uniform_rear(&document);
        let mut exterior = external(&document, &matrix, BTreeMap::from([("port".into(), 0.01)]));
        let error = evaluate_passive_system_with_acoustic_loads(
            &document,
            "system",
            &rear,
            Some(&exterior),
        )
        .unwrap_err();
        assert!(error.contains("already owns the complete port bores"));
        exterior
            .port_internal_end_correction_m
            .insert("port".into(), 0.0);
        evaluate_passive_system_with_acoustic_loads(&document, "system", &rear, Some(&exterior))
            .expect("zero inner correction accepted");
    }
}
