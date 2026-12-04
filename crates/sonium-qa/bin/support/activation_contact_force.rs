//! Original frictionless I3FOR2 node-segment forces and axisymmetric impulse.

// Rust guideline compliant 2026-02-21
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Input {
    pub kind: usize,
    pub impulse_sign: i32,
    pub main_stiffness: f64,
    pub secondary_stiffness: f64,
    pub gap: f64,
    pub dt: f64,
    pub endpoints: [[f64; 2]; 2],
    pub point: [f64; 2],
}
#[derive(Debug, serde::Serialize)]
pub struct Response {
    /// Actual nodal forces, ordered main endpoint 1, endpoint 2, secondary node.
    pub force: [[f64; 2]; 3],
    /// FSAV normal impulse, weighted by the secondary node's current radius.
    pub impulse: [f64; 2],
    /// Diagnostic 1/2 k penetration^2 times current radius. This is not the
    /// original TH contact-energy channel and is not a conserved potential
    /// when radius, segment selection or active constraints change.
    pub radius_weighted_penalty_potential: f64,
}

/// Evaluates the original zero-friction normal-contact branch.
///
/// # Errors
/// Rejects unsupported interface types, invalid stiffness/time/geometry or overflow.
pub fn evaluate(input: &Input) -> Result<Response, String> {
    if ![3, 5].contains(&input.kind)
        || ![-1, 1].contains(&input.impulse_sign)
        || [
            input.main_stiffness,
            input.secondary_stiffness,
            input.gap,
            input.dt,
        ]
        .iter()
        .chain(input.endpoints.iter().flatten())
        .chain(&input.point)
        .any(|v| !v.is_finite())
        || input.main_stiffness < 0.
        || (input.kind == 3 && input.secondary_stiffness < 0.)
        || input.gap < 0.
        || input.dt <= 0.
    {
        return Err("invalid ACTIV contact force input".into());
    }
    let a = input.endpoints[0];
    let b = input.endpoints[1];
    let edge = [b[0] - a[0], b[1] - a[1]];
    let length = (edge[0] * edge[0] + edge[1] * edge[1]).sqrt();
    if !length.is_finite() || length <= 0. {
        return Err("collapsed ACTIV contact segment".into());
    }
    let tangent = edge.map(|v| v / length);
    let normal = [tangent[1], -tangent[0]];
    let offset = [input.point[0] - a[0], input.point[1] - a[1]];
    let penetration = normal[0] * offset[0] + normal[1] * offset[1] - input.gap;
    let projection = (tangent[0] * offset[0] + tangent[1] * offset[1]) / length;
    let coordinate = 2. * projection - 1.;
    if !penetration.is_finite() || !projection.is_finite() || !coordinate.is_finite() {
        return Err("nonfinite ACTIV contact projection".into());
    }
    // ONEP05=1.05 admits 2.5% overhang. Normal-force weights are not clamped.
    if penetration > 0. || !(-1.05..=1.05).contains(&coordinate) {
        return Ok(Response {
            force: [[0.; 2]; 3],
            impulse: [0.; 2],
            radius_weighted_penalty_potential: 0.,
        });
    }
    let stiffness = if input.kind == 5 {
        if input.secondary_stiffness < 0. {
            0.
        } else {
            input.main_stiffness
        }
    } else {
        input.main_stiffness * input.secondary_stiffness
            / (input.main_stiffness + input.secondary_stiffness).max(1e-20)
    };
    let normal_force = normal.map(|n| n * penetration * stiffness);
    let force = [
        normal_force.map(|f| f * (1. - projection)),
        normal_force.map(|f| f * projection),
        normal_force.map(|f| -f),
    ];
    let impulse =
        normal_force.map(|f| f * f64::from(input.impulse_sign) * input.dt * input.point[0]);
    let radius_weighted_penalty_potential =
        0.5 * stiffness * penetration * penetration * input.point[0];
    if force
        .iter()
        .flatten()
        .chain(&impulse)
        .chain(std::iter::once(&radius_weighted_penalty_potential))
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite ACTIV contact force".into());
    }
    Ok(Response {
        force,
        impulse,
        radius_weighted_penalty_potential,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_radius_penalty_work_matches_potential_change() {
        let mut input = Input {
            kind: 5,
            impulse_sign: 1,
            main_stiffness: 4.,
            secondary_stiffness: 0.,
            gap: 0.,
            dt: 0.01,
            endpoints: [[1., 0.], [2., 0.]],
            point: [1.4, 0.1],
        };
        let before = evaluate(&input).unwrap();
        input.point[1] = 0.2;
        let after = evaluate(&input).unwrap();
        let work = 0.5 * (before.force[2][1] + after.force[2][1]) * 0.1 * input.point[0];
        assert!(
            (work + after.radius_weighted_penalty_potential
                - before.radius_weighted_penalty_potential)
                .abs()
                < 1e-14
        );
        input.point[1] = -0.1;
        assert_eq!(
            evaluate(&input).unwrap().radius_weighted_penalty_potential,
            0.
        );
    }
    #[test]
    fn forces_and_radius_weighted_impulse_match_original_i3for2() {
        let reference:serde_json::Value=serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_force_reference.json")).unwrap();
        for record in reference["records"].as_array().unwrap() {
            let input: Input = serde_json::from_value(record.clone()).unwrap();
            let actual = evaluate(&input).unwrap();
            let force: [[f64; 2]; 3] =
                serde_json::from_value(record["expected"]["force"].clone()).unwrap();
            let impulse: [f64; 2] =
                serde_json::from_value(record["expected"]["impulse"].clone()).unwrap();
            for (a, b) in actual
                .force
                .iter()
                .flatten()
                .chain(&actual.impulse)
                .zip(force.iter().flatten().chain(&impulse))
            {
                assert!(
                    (a - b).abs() < 1e-14 + 2e-12 * b.abs(),
                    "{a} != {b}: {record}"
                );
            }
            for d in 0..2 {
                assert!(actual.force.iter().map(|f| f[d]).sum::<f64>().abs() < 1e-14);
            }
        }
    }
}
