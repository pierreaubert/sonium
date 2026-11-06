//! Canonical rear-fluid FEM feedback through the complete passive circuit.
//!
//! Prepares the actual chamber, exclusion and complete-bore meshes once.
//! Each frequency retains raw reciprocal unit-flow maps and nodal fields.
//! Evaluation closes the passive circuit and reconstructs coherent cavity
//! pressure using its solved outward flows with the opposite inward sign.
//! The optional finite reference basis solves a loaded pressure/flow block and
//! cancels its declared reference resistance when closing the physical circuit.
//! Raw flow condensation remains available; neither path establishes mesh accuracy.

// Rust guideline compliant 2026-02-21

use crate::{
    canonical_interior_mesh::{
        CanonicalChamberMesh, CanonicalInteriorMeshConfig, build_canonical_interior_meshes,
    },
    interior_load::{InteriorAcousticOperator, InteriorLoadDiagnostics},
    interior_reference::InteriorReferenceOperator,
};
use num_complex::Complex64;
use serde::Serialize;
use sonium_sim_speaker_modeling::{
    AcousticMedium, passive_system::evaluate_passive_system_with_acoustic_loads,
};
use sonium_speaker_contract::{
    document::{ProjectDocument, StudyInputs},
    passive_result::{
        ExteriorAcousticLoadSweep, InteriorAcousticLoadPoint, InteriorAcousticLoadSweep,
        PassiveSystemSweep, passive_product_sha256,
    },
};
use std::collections::BTreeMap;

/// One chamber's coherent RMS nodal pressure at one frequency.
#[derive(Debug, Clone, Serialize)]
pub struct ChamberPressureField {
    /// Canonical chamber identity.
    pub chamber_id: String,
    /// Nodal pressures in prepared mesh node order, in RMS pascals.
    pub nodal_pressure_rms_pa: Vec<[f64; 2]>,
    /// Physical source IDs and inward RMS flows in m³/s, in local source order.
    pub inward_flow_rms_m3_per_s: Vec<(String, [f64; 2])>,
    /// Numerical checks and declared input kind of the retained unit basis.
    pub basis_diagnostics: InteriorLoadDiagnostics,
}

/// A coupled passive-network sweep and its actual coherent interior fields.
#[derive(Debug, Clone, Serialize)]
pub struct InteriorSystemSweep {
    /// Circuit response, exact rear matrices, pressure averages and power ledger.
    pub network: PassiveSystemSweep,
    /// Frequency-major fields, each in prepared chamber order.
    pub fields: Vec<Vec<ChamberPressureField>>,
}

/// Bounded reusable rear-fluid maps with matching meshes and nodal unit fields.
#[derive(Debug, Clone)]
pub struct PreparedCanonicalInteriors {
    meshes: Vec<CanonicalChamberMesh>,
    operators: Vec<Vec<PreparedBasis>>,
    global_indices: Vec<Vec<usize>>,
    load: InteriorAcousticLoadSweep,
}

#[derive(Debug, Clone)]
enum PreparedBasis {
    Flow(InteriorAcousticOperator),
    Reference(InteriorReferenceOperator),
}
impl PreparedBasis {
    fn areas_m2(&self) -> &[f64] {
        match self {
            Self::Flow(o) => o.areas_m2(),
            Self::Reference(o) => o.areas_m2(),
        }
    }
    fn diagnostics(&self) -> &InteriorLoadDiagnostics {
        match self {
            Self::Flow(o) => o.diagnostics(),
            Self::Reference(o) => o.diagnostics(),
        }
    }
}

impl PreparedCanonicalInteriors {
    /// Prepare lossless rear-fluid feedback on a selected passive study grid.
    ///
    /// At most 64 frequencies and the existing sparse FEM per-chamber resource
    /// limits are admitted. No fallback to volume-equivalent geometry occurs.
    /// The maps may be reused for other switch studies on the exact same grid
    /// and product. Circuit and study validity are checked again at evaluation.
    ///
    /// # Errors
    /// Rejects invalid documents, nonpassive studies, unsupported geometry,
    /// resource overruns, missing source/chamber coverage and failed FEM solves.
    pub fn build(
        document: &ProjectDocument,
        study_id: &str,
        config: CanonicalInteriorMeshConfig,
    ) -> Result<Self, String> {
        Self::build_with_control(document, study_id, config, None)
    }

    fn build_with_control(
        document: &ProjectDocument,
        study_id: &str,
        config: CanonicalInteriorMeshConfig,
        control: Option<&crate::simulation::SimulationControl>,
    ) -> Result<Self, String> {
        if let Some(control) = control {
            control.check().map_err(|e| e.to_string())?;
        }
        document.validate().map_err(|e| e.to_string())?;
        let study = document
            .studies
            .iter()
            .find(|s| s.study.id == study_id)
            .ok_or("unknown interior-system study")?;
        if !study.study.enabled {
            return Err("interior-system study must be enabled".into());
        }
        let Some(StudyInputs::PassiveSystem {
            drive,
            frequency_spacing,
            ..
        }) = &study.inputs
        else {
            return Err("interior system requires passive-system study inputs".into());
        };
        if !(2..=64).contains(&drive.points) {
            return Err("interior dense reference requires 2..=64 frequencies".into());
        }
        let frequencies = frequency_spacing.frequencies(drive)?;
        let meshes = build_canonical_interior_meshes(document, config)?;
        let medium = AcousticMedium::standard_air();
        let ids: Vec<_> = document
            .product
            .drivers
            .iter()
            .map(|d| d.id.clone())
            .chain(document.product.ports.iter().map(|p| p.id.clone()))
            .collect();
        let source_chamber_ids: Vec<_> = document
            .product
            .drivers
            .iter()
            .map(|d| d.rear_chamber_id.clone())
            .chain(document.product.ports.iter().map(|p| p.chamber_id.clone()))
            .collect();
        let global_indices: Vec<Vec<usize>> = meshes
            .iter()
            .map(|mesh| {
                mesh.sources
                    .iter()
                    .map(|source| {
                        ids.iter()
                            .position(|id| *id == source.id)
                            .ok_or_else(|| format!("unknown interior source {}", source.id))
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let n = ids.len();
        let mut load = InteriorAcousticLoadSweep {
            product_sha256: passive_product_sha256(&document.product)?,
            air_density_kg_per_m3: medium.density_kg_per_m3,
            sound_speed_m_per_s: medium.sound_speed_m_per_s,
            source_ids: ids,
            source_chamber_ids,
            interface_areas_m2: vec![0.0; n],
            chamber_geometry_fingerprints: meshes
                .iter()
                .map(|m| {
                    (
                        m.chamber_id.clone(),
                        m.interior.geometry_fingerprint.clone(),
                    )
                })
                .collect(),
            chamber_fluid_volumes_m3: BTreeMap::new(),
            points: Vec::new(),
        };
        let mut operators = Vec::new();
        for frequency_hz in frequencies {
            let mut point = InteriorAcousticLoadPoint {
                reference_mobility: config.reference_mobility.then(|| {
                    sonium_speaker_contract::passive_result::InteriorReferenceMobility {
                        resistance_pa_s_per_m3: vec![0.; n],
                        outward_mobility_m3_per_pa_s: vec![vec![[0.; 2]; n]; n],
                        chamber_mean_pressure_per_effort: BTreeMap::new(),
                    }
                }),
                frequency_hz,
                impedance_pa_s_per_m3: if config.reference_mobility {
                    Vec::new()
                } else {
                    vec![vec![[0.0; 2]; n]; n]
                },
                chamber_mean_pressure_per_flow: BTreeMap::new(),
            };
            let mut frequency_operators = Vec::new();
            for (mesh, indices) in meshes.iter().zip(&global_indices) {
                if let Some(control) = control {
                    control.check().map_err(|e| e.to_string())?;
                    control.start_frequency(frequency_hz);
                }
                let operator = if config.reference_mobility {
                    PreparedBasis::Reference(InteriorReferenceOperator::build(
                        &mesh.interior,
                        &mesh.sources,
                        frequency_hz,
                        medium.density_kg_per_m3,
                        medium.sound_speed_m_per_s,
                        None,
                    )?)
                } else {
                    PreparedBasis::Flow(InteriorAcousticOperator::build(
                        &mesh.interior,
                        &mesh.sources,
                        frequency_hz,
                        medium.density_kg_per_m3,
                        medium.sound_speed_m_per_s,
                    )?)
                };
                let mut mean = vec![[0.0; 2]; n];
                for (i, &global_i) in indices.iter().enumerate() {
                    if load.source_chamber_ids[global_i] != mesh.chamber_id {
                        return Err("interior source is in the wrong chamber".into());
                    }
                    load.interface_areas_m2[global_i] = operator.areas_m2()[i];
                    match &operator {
                        PreparedBasis::Flow(o) => {
                            mean[global_i] = pair(o.volume_mean_pressure_per_flow()[i]);
                            for (j, &global_j) in indices.iter().enumerate() {
                                point.impedance_pa_s_per_m3[global_i][global_j] =
                                    pair(o.impedance()[i][j]);
                            }
                        }
                        PreparedBasis::Reference(o) => {
                            let r = point.reference_mobility.as_mut().expect("reference basis");
                            r.resistance_pa_s_per_m3[global_i] = o.resistance()[i];
                            mean[global_i] = pair(o.mean_pressure_per_effort()[i]);
                            for (j, &global_j) in indices.iter().enumerate() {
                                r.outward_mobility_m3_per_pa_s[global_i][global_j] =
                                    pair(o.mobility()[i][j]);
                            }
                        }
                    }
                }
                load.chamber_fluid_volumes_m3.insert(
                    mesh.chamber_id.clone(),
                    operator.diagnostics().fluid_volume_m3,
                );
                if let Some(r) = &mut point.reference_mobility {
                    r.chamber_mean_pressure_per_effort
                        .insert(mesh.chamber_id.clone(), mean);
                } else {
                    point
                        .chamber_mean_pressure_per_flow
                        .insert(mesh.chamber_id.clone(), mean);
                }
                frequency_operators.push(operator);
                if let Some(control) = control {
                    control.complete_frequency(frequency_hz);
                }
            }
            load.points.push(point);
            operators.push(frequency_operators);
        }
        Ok(Self {
            meshes,
            operators,
            global_indices,
            load,
        })
    }

    /// Return exact prepared chamber meshes in field order.
    pub fn meshes(&self) -> &[CanonicalChamberMesh] {
        &self.meshes
    }

    /// Return raw resolved load matrices and geometry/area/volume identities.
    pub fn load(&self) -> &InteriorAcousticLoadSweep {
        &self.load
    }

    /// Close a matching passive study and reconstruct its coherent pressure fields.
    ///
    /// # Errors
    /// Rejects any load/network mismatch, existing circuit or acoustic gates,
    /// or nonfinite field reconstruction. No drive or source flow is prescribed.
    pub fn evaluate(
        &self,
        document: &ProjectDocument,
        study_id: &str,
        exterior: Option<&ExteriorAcousticLoadSweep>,
    ) -> Result<InteriorSystemSweep, String> {
        let network =
            evaluate_passive_system_with_acoustic_loads(document, study_id, &self.load, exterior)?;
        let mut fields = Vec::new();
        for (point, operators) in network.points.iter().zip(&self.operators) {
            let outward: Vec<_> = point
                .drivers
                .iter()
                .zip(&document.product.drivers)
                .map(|(r, d)| {
                    Complex64::new(r.velocity_rms_m_per_s[0], r.velocity_rms_m_per_s[1])
                        * d.lumped.sd_m2
                })
                .chain(point.ports.iter().map(|p| {
                    Complex64::new(p.volume_flow_rms_m3_per_s[0], p.volume_flow_rms_m3_per_s[1])
                }))
                .collect();
            let mut chamber_fields = Vec::new();
            for ((mesh, indices), operator) in
                self.meshes.iter().zip(&self.global_indices).zip(operators)
            {
                let inward: Vec<_> = indices.iter().map(|&i| -outward[i]).collect();
                let pressure = match operator {
                    PreparedBasis::Flow(o) => o.pressure(&inward)?,
                    PreparedBasis::Reference(o) => {
                        let rear = point
                            .interior_pressure_rms_pa
                            .as_ref()
                            .ok_or("missing reference interface pressure")?;
                        let effort: Vec<_> = indices
                            .iter()
                            .enumerate()
                            .map(|(j, &i)| {
                                let p = rear[&self.load.source_ids[i]];
                                o.resistance()[j] * outward[i] - Complex64::new(p[0], p[1])
                            })
                            .collect();
                        o.pressure(&effort)?
                    }
                };
                chamber_fields.push(ChamberPressureField {
                    chamber_id: mesh.chamber_id.clone(),
                    nodal_pressure_rms_pa: pressure.into_iter().map(pair).collect(),
                    inward_flow_rms_m3_per_s: mesh
                        .sources
                        .iter()
                        .zip(inward)
                        .map(|(s, q)| (s.id.clone(), pair(q)))
                        .collect(),
                    basis_diagnostics: operator.diagnostics().clone(),
                });
            }
            fields.push(chamber_fields);
        }
        Ok(InteriorSystemSweep { network, fields })
    }
}

fn pair(z: Complex64) -> [f64; 2] {
    [z.re, z.im]
}

/// Execute a typed resolved-interior study with complete reopenable field data.
///
/// Default exterior loads are independent full complex baffled-piston self
/// loads. Each dense chamber solve is bounded and cancellation is checked at
/// chamber/frequency boundaries. No partial result is returned on cancellation.
///
/// # Errors
/// Rejects invalid selection, geometry/resource or numerical gates, failed
/// circuit/field solves, cancellation and malformed retained result data.
pub fn evaluate_canonical_interior_study(
    document: &ProjectDocument,
    study_id: &str,
    control: Option<&crate::simulation::SimulationControl>,
) -> Result<sonium_speaker_contract::interior_result::InteriorSystemResult, String> {
    use sonium_speaker_contract::interior_result::{
        InteriorChamberMesh, InteriorPressurePoint, InteriorSystemResult,
    };
    document.validate().map_err(|e| e.to_string())?;
    let study = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .ok_or("unknown or disabled resolved interior study")?;
    let Some(StudyInputs::ResolvedInterior {
        system_study_id,
        mesh,
    }) = &study.inputs
    else {
        return Err("selected study has no resolved interior inputs".into());
    };
    let prepared =
        PreparedCanonicalInteriors::build_with_control(document, system_study_id, *mesh, control)?;
    if let Some(control) = control {
        control.check().map_err(|e| e.to_string())?;
    }
    let solved = prepared.evaluate(document, system_study_id, None)?;
    let mut geometry = crate::canonical_interior_mesh::preview_prepared_canonical_interiors(
        document,
        study_id,
        *mesh,
        prepared.meshes(),
    )?;
    geometry.model = "canonical coupled rear-fluid FEM pressure geometry".into();
    geometry.assumptions[0] = format!(
        "Actual boundaries and nodal fields of {} independent lossless chamber meshes; coupled passive circuit feedback, complete physical bores and independent exterior piston self loads",
        prepared.meshes().len()
    );
    let mut offset = 0;
    let chambers = prepared
        .meshes()
        .iter()
        .map(|m| {
            let node_start = offset;
            offset += m.interior.mesh.nodes.len();
            InteriorChamberMesh {
                chamber_id: m.chamber_id.clone(),
                geometry_fingerprint: m.interior.geometry_fingerprint.clone(),
                node_start,
                node_count: m.interior.mesh.nodes.len(),
                tetrahedra: m
                    .interior
                    .mesh
                    .elements
                    .iter()
                    .map(|e| std::array::from_fn(|i| e.nodes[i] + node_start))
                    .collect(),
                quadratic_tetrahedra: (mesh.pressure_degree == 2).then(|| {
                    m.interior
                        .mesh
                        .elements
                        .iter()
                        .map(|e| std::array::from_fn(|i| e.nodes[i] + node_start))
                        .collect()
                }),
            }
        })
        .collect();
    let mut points = Vec::new();
    for (point, fields) in solved.network.points.iter().zip(solved.fields) {
        if let Some(control) = control {
            control.check().map_err(|e| e.to_string())?;
        }
        points.push(InteriorPressurePoint {
            frequency_hz: point.frequency_hz,
            nodal_pressure_rms_pa: fields
                .iter()
                .flat_map(|f| f.nodal_pressure_rms_pa.iter().copied())
                .collect(),
            maximum_basis_relative_residual: fields
                .iter()
                .map(|f| f.basis_diagnostics.maximum_relative_residual)
                .fold(0.0_f64, f64::max),
            maximum_basis_continuity_error: fields
                .iter()
                .map(|f| f.basis_diagnostics.maximum_continuity_error)
                .fold(0.0_f64, f64::max),
            maximum_basis_reciprocity_defect: fields
                .iter()
                .map(|f| f.basis_diagnostics.relative_reciprocity_defect)
                .fold(0.0_f64, f64::max),
        });
        if let Some(control) = control {
            control.complete_frequency(point.frequency_hz);
        }
    }
    let result=InteriorSystemResult {schema_version:1,model:"lossless resolved rear-fluid FEM and cold passive circuit with independent exterior piston self loads".into(),
        study_id:study_id.into(),system_study_id:system_study_id.clone(),geometry,chambers,network:solved.network,points};
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document() -> ProjectDocument {
        ProjectDocument::decode(&serde_json::json!({"schema_version":2,"name":"resolved cavity test","imports":[],
            "product":{"drivers":[{"id":"piston","position_m":[0.,0.1,0.],"rear_interface_position_m":[0.,0.1,0.],"normal":[0.,0.,1.],"rear_chamber_id":"box",
                "lumped":{"re_ohm":6.,"le_h":0.0003,"bl_t_m":5.,"mms_kg":0.01,"cms_m_per_n":0.001,"rms_n_s_per_m":1.,"sd_m2":0.002,"xmax_m":0.003}}],
                "chambers":[{"id":"box","volume_m3":0.008,"geometry":{"bounds":{"min_m":[-0.1,0.,-0.2],"max_m":[0.1,0.2,0.]}}}],"ports":[],
                "passive_circuit":{"source_nodes":[1,0],"elements":[],"drivers":[{"driver_id":"piston","nodes":[1,0]}],"controls":[]}},
            "studies":[{"study":{"id":"circuit","kind":"enclosure_system","fidelity":"lumped","enabled":true},"inputs":{"type":"passive_system","drive":{"voltage_vrms":1.,"start_hz":30.,"end_hz":60.,"points":3},"switch_states":[]}},
                {"study":{"id":"interior","kind":"enclosure_system","fidelity":"distributed","enabled":true},"inputs":{"type":"resolved_interior","system_study_id":"circuit","mesh":CanonicalInteriorMeshConfig::default()}}]
        }).to_string()).unwrap()
    }

    #[test]
    fn reference_coupling_matches_flow_condensation_with_identical_physical_fields() {
        let original = document();
        let raw = evaluate_canonical_interior_study(&original, "interior", None).unwrap();
        let mut reference = original.clone();
        if let Some(StudyInputs::ResolvedInterior { mesh, .. }) = &mut reference.studies[1].inputs {
            mesh.reference_mobility = true;
        }
        let finite = evaluate_canonical_interior_study(&reference, "interior", None).unwrap();
        finite.validate().unwrap();
        for ((a, b), (p, q)) in raw
            .network
            .points
            .iter()
            .zip(&finite.network.points)
            .zip(raw.points.iter().zip(&finite.points))
        {
            assert!(
                (Complex64::new(a.impedance_ohm[0], a.impedance_ohm[1])
                    - Complex64::new(b.impedance_ohm[0], b.impedance_ohm[1]))
                .norm()
                    < 1e-8
            );
            assert!(
                p.nodal_pressure_rms_pa
                    .iter()
                    .zip(&q.nodal_pressure_rms_pa)
                    .all(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-8)
            );
        }
        assert!(
            finite
                .network
                .interior_load
                .as_ref()
                .unwrap()
                .points
                .iter()
                .all(|p| p.reference_mobility.is_some() && p.impedance_pa_s_per_m3.is_empty())
        );
    }

    #[test]
    fn quadratic_resolved_study_retains_edge_fields_and_straight_named_traces() {
        let mut document = document();
        if let Some(StudyInputs::ResolvedInterior { mesh, .. }) = &mut document.studies[1].inputs {
            mesh.pressure_degree = 2;
        }
        let result = evaluate_canonical_interior_study(&document, "interior", None).unwrap();
        result.validate().unwrap();
        let chamber = &result.chambers[0];
        let quadratic = chamber.quadratic_tetrahedra.as_ref().unwrap();
        assert_eq!(quadratic.len(), chamber.tetrahedra.len());
        assert!(
            chamber.node_count
                > chamber
                    .tetrahedra
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
        );
        for point in &result.points {
            assert_eq!(point.nodal_pressure_rms_pa.len(), chamber.node_count);
            assert!(point.maximum_basis_continuity_error < 1e-8);
            let tet = chamber.tetrahedra[0];
            let center = std::array::from_fn(|axis| {
                tet.iter()
                    .map(|&i| result.geometry.geometry.nodes_m[i][axis])
                    .sum::<f64>()
                    / 4.0
            });
            let pressure = chamber
                .pressure_at(
                    0,
                    center,
                    &result.geometry.geometry.nodes_m,
                    &point.nodal_pressure_rms_pa,
                )
                .unwrap();
            assert!(pressure.iter().all(|v| v.is_finite()));
        }
        let reopened: sonium_speaker_contract::interior_result::InteriorSystemResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        reopened.validate().unwrap();
        assert_eq!(
            reopened.chambers[0].quadratic_tetrahedra,
            result.chambers[0].quadratic_tetrahedra
        );
    }

    #[test]
    fn resolved_study_routes_exact_mesh_fields_and_progress_without_legacy_lowering() {
        let document = document();
        assert_eq!(
            document.execution_worker("interior").unwrap(),
            sonium_speaker_contract::job::WorkerKind::Product
        );
        assert!(document.legacy_study("interior").is_err());
        let control = crate::simulation::SimulationControl::new(6);
        let result =
            evaluate_canonical_interior_study(&document, "interior", Some(&control)).unwrap();
        result.validate().unwrap();
        assert_eq!(result.points.len(), 3);
        assert_eq!(result.chambers.len(), 1);
        assert_eq!(control.progress().completed, 6);
        assert_eq!(result.geometry.requested_study_id, "interior");
        let encoded = serde_json::to_string(&result).unwrap();
        let reopened: sonium_speaker_contract::interior_result::InteriorSystemResult =
            serde_json::from_str(&encoded).unwrap();
        reopened.validate().unwrap();
        assert_eq!(
            reopened.points[0].nodal_pressure_rms_pa,
            result.points[0].nodal_pressure_rms_pa
        );
        let cancelled = crate::simulation::SimulationControl::new(6);
        cancelled.cancel();
        assert!(
            evaluate_canonical_interior_study(&document, "interior", Some(&cancelled))
                .unwrap_err()
                .to_lowercase()
                .contains("cancel")
        );
        assert_eq!(cancelled.progress().completed, 0);
    }

    #[test]
    fn resolved_study_rejects_disabled_cyclic_missing_geometry_and_excessive_grid() {
        let original = document();
        let mut document = original.clone();
        document.studies[1].study.enabled = false;
        assert!(evaluate_canonical_interior_study(&document, "interior", None).is_err());
        let mut document = original.clone();
        if let Some(StudyInputs::ResolvedInterior {
            system_study_id, ..
        }) = &mut document.studies[1].inputs
        {
            *system_study_id = "interior".into();
        }
        assert!(document.validate().is_err());
        let mut document = original.clone();
        document.product.chambers[0].geometry = None;
        assert!(document.validate().is_err());
        let mut document = original;
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut document.studies[0].inputs {
            drive.points = 65;
        }
        assert!(document.validate().is_err());
    }
}
