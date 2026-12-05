use num_complex::Complex64;
use sonium_materials::{ProvenanceClass, seed_pack};
use sonium_sim_speaker_modeling::axisymmetric_linear::{
    AxisymmetricLinearConfig, AxisymmetricLinearError, AxisymmetricLinearModel, RegionModulus,
    RegionModulusSpec, SURROUND,
};
use sonium_sim_speaker_modeling::field_export::SpeakerExportManifest;

#[test]
fn coupled_driver_enforces_material_domain_and_exports_provenance() {
    let mut material = seed_pack().unwrap().get("surround-rubber").unwrap().clone();
    material.provenance.class = ProvenanceClass::Computed;
    let config_at = |temperature_k| AxisymmetricLinearConfig {
        magnetic_radial_cells: 8,
        magnetic_axial_cells: 8,
        structural_radial_cells: 6,
        structural_axial_cells: 1,
        acoustic_axial_cells: 4,
        region_moduli: vec![RegionModulus {
            marker: SURROUND,
            spec: RegionModulusSpec::MaterialCurve {
                material: Box::new(material.clone()),
                temperature_k,
            },
        }],
        ..Default::default()
    };
    assert!(matches!(
        AxisymmetricLinearModel::build(config_at(800.0)),
        Err(AxisymmetricLinearError::InvalidRegionModulus(_))
    ));
    let model = AxisymmetricLinearModel::build(config_at(293.15)).unwrap();
    assert!(
        model
            .solve_frequency(1e7, Complex64::new(1.0, 0.0))
            .is_err()
    );
    let solution = model
        .solve_frequency(100.0, Complex64::new(1.0, 0.0))
        .unwrap();
    assert!(solution.solver.converged);
    let directory = tempfile::tempdir().unwrap();
    let export = model
        .export_solution(&solution, directory.path().join("driver.vtu"))
        .unwrap();
    let manifest: SpeakerExportManifest =
        serde_json::from_reader(std::fs::File::open(export.metadata_path).unwrap()).unwrap();
    assert_eq!(manifest.metadata.modulus_sources.len(), 1);
    let source = &manifest.metadata.modulus_sources[0];
    assert_eq!(source.material_id, material.id);
    assert_eq!(source.marker, SURROUND);
    assert_eq!(source.temperature_k, 293.15);
    assert_eq!(source.provenance, material.provenance);
}
