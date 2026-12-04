//! Physical time-history convention for the hash-pinned original Python tube.

// Rust guideline compliant 2026-02-21
use super::dynamics::Sample;
use std::collections::BTreeMap;

/// Maps native state to all 52 physical channels in the original reference.
/// The timestep is a numerical control and is not a physical observable.
///
/// QEPH elastic stabilization belongs to internal energy. Its viscous work
/// is EVIS(8), distinct from EHOUR; HIST2's total-energy channel excludes it.
/// Mass-injection energy is retained in the native conservation diagnostic,
/// but HIST2 does not subtract it from the reported total-energy channel.
pub fn channels(sample: &Sample) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    for (name, value) in [
        ("MASS", sample.mass),
        ("ADDED MASS", sample.added_mass),
        (
            "PERCENTAGE ADDED MASS",
            100. * sample.added_mass / (sample.mass - sample.added_mass),
        ),
        ("KINETIC ENERGY", sample.kinetic),
        ("ROTATION ENERGY", sample.rotation_energy),
        ("INTERNAL ENERGY", sample.internal),
        ("EXTERNAL WORK", sample.external_work),
        ("PLASTIC WORK", sample.plastic_work),
        (
            "NO NAME",
            sample.internal + sample.kinetic + sample.rotation_energy - sample.external_work,
        ),
    ] {
        values.insert(name.into(), value);
    }
    // The hash-pinned original contains no contacts, springs or open mass-flow
    // boundaries. QEPH physical stabilization does not populate global EHOUR.
    for name in [
        "CONTACT ENERGY",
        "DAMPING CONTACT ENERGY",
        "ELASTIC CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
        "HOURGLASS ENERGY",
        "INLET ENERGY",
        "INLET MASS",
        "OUTLET ENERGY",
        "OUTLET MASS",
        "SPRING ENERGY",
    ] {
        values.insert(name.into(), 0.);
    }
    for (d, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
        values.insert(format!("{axis}-MOMENTUM"), sample.momentum[d]);
    }
    for (i, name) in ["Upper", "Lower"].into_iter().enumerate() {
        for d in 0..6 {
            let value = if d < 3 {
                sample.primary_displacement[i][d]
            } else {
                sample.primary_velocity[i][d - 3]
            };
            values.insert(format!("TH NODES {} {name} ~{}", 1053 + i, d + 1), value);
        }
        for d in 0..9 {
            let value = if d < 6 {
                sample.rigid_impulse[i][d]
            } else {
                sample.rigid_rotation[i][d - 6]
            };
            values.insert(format!("TH RBODY {} {name} ~{}", i + 1, d + 1), value);
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn physical_channel_set_exactly_matches_original_reference() {
        let bytes = include_bytes!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/fine_reference.json.gz"
        );
        let mut source = String::new();
        flate2::read::GzDecoder::new(&bytes[..])
            .read_to_string(&mut source)
            .unwrap();
        let reference: serde_json::Value = serde_json::from_str(&source).unwrap();
        let expected: Vec<_> = reference["channels"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
            .cloned()
            .collect();
        let sample = Sample {
            mass: 1.,
            ..Sample::default()
        };
        assert_eq!(channels(&sample).into_keys().collect::<Vec<_>>(), expected);
        assert_eq!(expected.len(), 52);
    }

    #[test]
    fn reported_energy_preserves_hist2_convention() {
        let sample = Sample {
            mass: 1.05,
            added_mass: 0.05,
            internal: 20.,
            kinetic: 3.,
            rotation_energy: 2.,
            external_work: 26.,
            damping: 0.75,
            mass_injection_energy: 0.25,
            plastic_work: 4.,
            ..Sample::default()
        };
        let values = channels(&sample);
        assert_eq!(values["NO NAME"], -1.);
        assert_eq!(values["HOURGLASS ENERGY"], 0.);
        assert_eq!(values["PLASTIC WORK"], 4.);
        assert_eq!(values["PERCENTAGE ADDED MASS"], 5.);
    }
}
