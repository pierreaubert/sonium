//! Original targeted nodal added-mass control for the Python tube.
//!
//! The target is selected from translational nodal stiffness and original mass.
//! Mass and rotary inertia then grow independently at the fixed target timestep.

// Rust guideline compliant 2026-02-21
use super::{Model, frame};

/// Computes the original QEPH nodal timestep stiffness contributions.
///
/// # Errors
/// Rejects invalid geometry or nonfinite stiffness.
// CZCORC1 deliberately uses the decimal 0.7071, not sqrt(0.5).
#[allow(clippy::approx_constant)]
pub fn stiffness(local: [[f64; 3]; 4], area: f64, thickness: f64) -> Result<[[f64; 2]; 4], String> {
    if !thickness.is_finite() || thickness <= 0. {
        return Err("invalid QEPH timestep thickness".into());
    }
    super::qeph::Operators::area(local)?;
    let d13: [f64; 2] = std::array::from_fn(|d| 0.5 * (local[0][d] - local[2][d]));
    let d24: [f64; 2] = std::array::from_fn(|d| 0.5 * (local[1][d] - local[3][d]));
    let norm = |a: [f64; 2]| a[0] * a[0] + a[1] * a[1];
    let cross = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
    let l13 = norm(d13);
    let l24 = norm(d24);
    let ll = l13.max(l24);
    let hs = cross(local[1], local[3])
        .abs()
        .max(cross(local[0], local[2]).abs())
        / area;
    let r: [f64; 2] =
        std::array::from_fn(|d| local[1][d] + local[2][d] - local[0][d] - local[3][d]);
    let s: [f64; 2] =
        std::array::from_fn(|d| local[2][d] + local[3][d] - local[0][d] - local[1][d]);
    let a = norm(r).sqrt();
    let b = norm(s).sqrt();
    let fac1 = (0.25 * (a.max(b) / a.min(b) - 1.)).min(0.5) + 1.;
    // These unsuffixed Fortran literals are rounded to default REAL (f32)
    // before promotion, even in the pinned double-precision engine build.
    let aux = f64::from(3.413_f32) * (4. * area / (a * b) - f64::from(0.7071_f32)).max(0.);
    let faci = 2. * fac1 * (f64::from(0.78_f32) + f64::from(0.22_f32) * aux.powi(3));
    let length = area / (faci * (1.25 + hs) * ll).sqrt().max(1e-10);
    let viscous = (1_f64 + 0.015 * 0.015).sqrt() - 0.015;
    let effective = length * viscous;
    // CNCOEF3B and CNDT3 use the pre-update section thickness for both
    // volume and rotary stiffness when the original Ithick=1 is active.
    let k = 0.5 * area * thickness * (210000. / (1. - 0.3 * 0.3)) / (effective * effective);
    let kr = k * (thickness * thickness + area) / 12.;
    let result = std::array::from_fn(|i| {
        let factor = if i % 2 == 0 {
            (l24 / ll).sqrt()
        } else {
            (l13 / ll).sqrt()
        };
        [k * factor, kr * factor]
    });
    if result.iter().flatten().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("invalid QEPH nodal stiffness".into());
    }
    Ok(result)
}
/// Finds the unscaled squared target step for the requested global added mass.
///
/// # Errors
/// Rejects mismatched arrays, invalid mass/stiffness, or an empty eligible set.
pub fn target_squared(
    mass: &[f64],
    stiffness: &[f64],
    total: f64,
    fraction: f64,
) -> Result<f64, String> {
    if mass.len() != stiffness.len()
        || !total.is_finite()
        || total <= 0.
        || !fraction.is_finite()
        || fraction < 0.
        || mass
            .iter()
            .chain(stiffness)
            .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err("invalid targeted mass input".into());
    }
    let mut order: Vec<_> = (0..mass.len())
        .filter(|&i| mass[i] > 0. && stiffness[i] > 1e-20)
        .collect();
    order.sort_by(|&a, &b| (mass[a] / stiffness[a]).total_cmp(&(mass[b] / stiffness[b])));
    if order.is_empty() {
        return Err("no nodes eligible for targeted mass".into());
    }
    let mut m = 0.;
    let mut k = 0.;
    for &i in &order {
        let ratio = mass[i] / stiffness[i];
        if k > 0. && ratio * k - m > fraction * total {
            return Ok(2. * (fraction * total + m) / k);
        }
        m += mass[i];
        k += stiffness[i];
    }
    Ok(2. * (fraction * total + m) / k)
}
/// Applies the original monotone mass/inertia update and 1.00001 margin.
pub fn augment(current: f64, stiffness: f64, target_squared: f64) -> f64 {
    let required = 0.5 * stiffness * target_squared;
    if current < required {
        current.max(required * 1.00001)
    } else {
        current
    }
}

/// Condenses translational and rotary timestep stiffness onto the two rigid primaries.
pub(super) fn rigid_stiffness(
    model: &Model,
    position: &[[f64; 3]],
    nodal: &[[f64; 2]],
) -> [[f64; 2]; 2] {
    std::array::from_fn(|body| {
        let center = position[1053 + body];
        let mut result = [0.; 2];
        for &n in &model.groups[&(body + 1)] {
            // RGBODFP uses the full squared distance for its scalar rotational
            // timestep stiffness, before DTNODA augments the primary inertia.
            let r2: f64 = (0..3).map(|d| (position[n][d] - center[d]).powi(2)).sum();
            result[0] += nodal[n][0];
            result[1] += nodal[n][1] + r2 * nodal[n][0];
        }
        result
    })
}
/// Assembles initial stiffness and target from every original tube shell.
///
/// # Errors
/// Rejects invalid model geometry or an invalid mass target.
pub fn original(model: &Model) -> Result<(Vec<[f64; 2]>, f64), String> {
    let count = model.nodes.keys().copied().max().unwrap_or(0) + 1;
    let mut k = vec![[0.; 2]; count];
    let mut mass = vec![0.; count];
    for (&n, &m) in &model.nodal_mass {
        mass[n] = m;
    }
    for nodes in model.shells.values() {
        let f = frame::Frame::new(nodes.map(|n| model.nodes[&n]))?;
        // The original shell card starts at thickness 3.
        for (n, value) in nodes.iter().zip(stiffness(f.local, f.area, 3.)?) {
            for d in 0..2 {
                k[*n][d] += value[d];
            }
        }
    }
    let mut target_stiffness: Vec<_> = k.iter().map(|k| k[0]).collect();
    // Rigid slaves do not participate independently in DTNODA. Their masses
    // and stiffnesses have already been condensed onto each primary.
    for body in 0..2 {
        let primary = 1053 + body;
        mass[primary] = model.rigid_mass[body];
        for &n in &model.groups[&(body + 1)] {
            target_stiffness[primary] += target_stiffness[n];
            target_stiffness[n] = 0.;
            mass[n] = 0.;
        }
    }
    let target = target_squared(&mass, &target_stiffness, model.total_mass, 0.05)?;
    Ok((k, target))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deformed_original_mesh_stiffness_matches_engine_with_evolving_thickness() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/source_stiffness_state.json"
        ))
        .unwrap();
        let model = Model::original().unwrap();
        let positions = reference["positions"].as_object().unwrap();
        let elements = reference["elements"].as_object().unwrap();
        assert_eq!(positions.len(), model.nodes.len());
        assert_eq!(elements.len(), model.shells.len());
        let mut frozen_thickness_error = 0_f64;
        for (&id, nodes) in &model.shells {
            let frame =
                frame::Frame::new(nodes.map(|n| {
                    std::array::from_fn(|d| positions[&n.to_string()][d].as_f64().unwrap())
                }))
                .unwrap();
            let expected = elements[&id.to_string()].as_array().unwrap();
            let thickness = expected[3].as_f64().unwrap();
            assert!(thickness < 3.);
            let actual = stiffness(frame.local, frame.area, thickness).unwrap();
            let frozen = stiffness(frame.local, frame.area, 3.).unwrap();
            for component in 0..2 {
                // CNDT3 records the element stiffness before CUPDTN3 applies
                // diagonal factors; at least one diagonal factor equals one.
                let peak = actual.iter().map(|k| k[component]).fold(0_f64, f64::max);
                let reference = expected[component].as_f64().unwrap();
                assert!(
                    (peak / reference - 1.).abs() < 1e-10,
                    "element {id} component {component}: {peak} vs {reference}, area {} vs {}",
                    frame.area,
                    expected[2]
                );
                let frozen_peak = frozen.iter().map(|k| k[component]).fold(0_f64, f64::max);
                frozen_thickness_error =
                    frozen_thickness_error.max((frozen_peak / reference - 1.).abs());
            }
        }
        assert!(frozen_thickness_error > 1e-6);
    }
    #[test]
    fn condensed_primary_matches_original_engine_mass_and_rotary_inertia() {
        let model = Model::original().unwrap();
        let (k, t) = original(&model).unwrap();
        let mut position = vec![[0.; 3]; k.len()];
        for (&n, &p) in &model.nodes {
            position[n] = p;
        }
        let condensed = rigid_stiffness(&model, &position, &k);
        // RGBODFP trace at the first scaled cycle of the original external run.
        for body in 0..2 {
            let mass = augment(model.rigid_mass[body], condensed[body][0], t);
            let inertia = augment(model.rigid_inertia[body][2][2], condensed[body][1], t);
            assert!((mass - 1.5427784924658785e-5).abs() < 1e-17);
            assert!((inertia - 2.4728317339167874e-2).abs() < 1e-14);
        }
        // Redistribution inside a rigid ring must not change the primary's
        // translational scaling; independently scaling slaves would do so.
        let nodes: Vec<_> = model.groups[&1].iter().copied().collect();
        let mut redistributed = k.clone();
        let transfer = redistributed[nodes[0]][0] * 0.5;
        redistributed[nodes[0]][0] -= transfer;
        redistributed[nodes[1]][0] += transfer;
        let changed = rigid_stiffness(&model, &position, &redistributed);
        assert!((changed[0][0] / condensed[0][0] - 1.).abs() < 1e-14);
        let independently_scaled: f64 = nodes
            .iter()
            .map(|&n| augment(model.nodal_mass[&n], redistributed[n][0], t))
            .sum();
        assert!(independently_scaled > augment(model.rigid_mass[0], changed[0][0], t));
    }
    #[test]
    fn nonuniform_target_only_increases_limiting_nodes() {
        let t = target_squared(&[1., 1.], &[4., 1.], 2., 0.25).unwrap();
        assert_eq!(t, 0.75);
        assert!((augment(1., 4., t) - 1.500015).abs() < 1e-14);
        assert_eq!(augment(1., 1., t), 1.);
        assert_eq!(augment(2., 4., t), 2.);
    }
    #[test]
    fn original_initial_added_mass_matches_target_with_margin() {
        let model = Model::original().unwrap();
        let (k, t) = original(&model).unwrap();
        let added: f64 = model
            .nodal_mass
            .iter()
            .map(|(&n, &m)| augment(m, k[n][0], t) - m)
            .sum();
        let expected = model.total_mass * (1.05 * 1.00001 - 1.);
        assert!((added - expected).abs() < 1e-15);
        // Retained external first sample independently reports 2.939213e-5.
        assert!((added - 2.939213e-5).abs() < 1e-11);
        assert!(target_squared(&[], &[], 1., 0.05).is_err());
    }
}
