//! Original FOAM429 history definitions, independent of external response values.

// Rust guideline compliant 2026-02-21
use super::{dynamics::Sample, native::Model};

pub fn channel(sample: &Sample, model: &Model, name: &str) -> Option<f64> {
    if let Some(rest) = name.strip_prefix("FOAM429D00_th_nodes ") {
        let (id, a) = rest.split_once(" ~")?;
        let id = id.parse::<usize>().ok()?.checked_sub(1)?;
        let a = a.parse::<usize>().ok()?;
        return match a {
            1..=3 => Some(sample.displacement.get(id)?[a - 1]),
            4..=6 => Some(sample.velocity.get(id)?[a - 4]),
            _ => None,
        };
    }
    if let Some(rest) = name.strip_prefix("FOAM429D00_th_3Dsolid ") {
        let (id, a) = rest.split_once(" ~")?;
        let id = id.parse::<usize>().ok()?.checked_sub(1)?;
        let brick = model.bricks.get(id)?;
        return match a.parse::<usize>().ok()? {
            1 => Some(1.),
            a @ 2..=7 => Some(sample.stress.get(id)?[a - 2]),
            8 => Some(sample.element_internal.get(id)? / brick.volume),
            9 => sample.density.get(id).copied(),
            10 | 11 => Some(0.),
            _ => None,
        };
    }
    if let Some(rest) = name.strip_prefix("Rigid bodies ") {
        let (body, a) = rest.rsplit_once(" ~")?;
        let p = match body {
            "1341 FOAM2D00_rbody_1" => 0,
            "1332 FOAM2D00_rbody_2" => 1,
            _ => return None,
        };
        let a = a.parse::<usize>().ok()?.checked_sub(1)?;
        return sample.rigid_body_history[p].get(a).copied();
    }
    if let Some(field) = name.strip_prefix("PRESS ") {
        // Deleted shells contribute no part history. Their retained rigid mass
        // and motion still contribute to the global totals.
        return match field {
            "IE" | "KE" | "HE" | "MASS" | "XMOM" | "YMOM" | "ZMOM" | "HEAT" | "ERODED" => Some(0.),
            _ => None,
        };
    }
    if let Some(field) = name.strip_prefix("FOAM LAW 33 ") {
        return Some(match field {
            "IE" => sample.internal,
            "KE" => sample.foam_kinetic,
            "HE" => sample.hourglass,
            "MASS" => {
                model.initial_mass() - model.platens.iter().map(|p| p.initial_mass).sum::<f64>()
            }
            "XMOM" => sample.foam_momentum[0],
            "YMOM" => sample.foam_momentum[1],
            "ZMOM" => sample.foam_momentum[2],
            "HEAT" | "ERODED" => 0.,
            _ => return None,
        });
    }
    Some(match name {
        "MASS" => model.initial_mass(),
        "INTERNAL ENERGY" => sample.internal,
        "KINETIC ENERGY" => sample.kinetic,
        "EXTERNAL WORK" => sample.external_work,
        "HOURGLASS ENERGY" => sample.hourglass,
        "X-MOMENTUM" => sample.momentum[0],
        "Y-MOMENTUM" => sample.momentum[1],
        "Z-MOMENTUM" => sample.momentum[2],
        // hist2.F emits ECONT for both fields here. i7for3.F IVIS2=0
        // accumulates elastic potential but does not book its normal viscous
        // loss into ECONTD (that accumulator serves other damping branches).
        "CONTACT ENERGY" | "ELASTIC CONTACT ENERGY" => sample.contact_elastic,
        "NO NAME" => sample.balance - sample.contact_damping,
        "DAMPING CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "PLASTIC WORK"
        | "ADDED MASS"
        | "PERCENTAGE ADDED MASS"
        | "ROTATION ENERGY"
        | "SPRING ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "OUTLET ENERGY"
        | "OUTLET MASS" => 0.,
        _ => return None,
    })
}
