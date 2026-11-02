//! Early prescribed-state material observations for source-engine diagnostics.
//!
//! This trace reconstructs point operators and element contributions on source
//! kinematics. It does not advance independent motion or qualify a trajectory.

// Rust guideline compliant 2026-02-21
use super::{assembly::Assembly, frame::Frame, ha8};
use serde_json::{Value, json};

/// Samples undeleted point histories and reconstructed element forces.
///
/// `poisson` contains the preceding element feedback used by the current solve.
///
/// # Errors
/// Rejects missing feedback, invalid geometry or any partially deleted element.
pub fn sample(assembly: &Assembly, poisson: &[f64], dt: f64) -> Result<Value, String> {
    if poisson.len() != assembly.model.bricks.len() {
        return Err("material trace feedback coverage mismatch".into());
    }
    let mut result = serde_json::Map::new();
    for (i, brick) in assembly.model.bricks.iter().enumerate() {
        if brick.rigid {
            continue;
        }
        if assembly.failure[i].activity() != 1. {
            return Err("early material trace requires undegraded elements".into());
        }
        let coordinates = brick.nodes.map(|n| assembly.model.positions[&n]);
        let frame = Frame::new(&coordinates)?;
        let local = coordinates.map(|x| frame.local(x));
        let velocity = brick.nodes.map(|n| frame.local(assembly.velocity[&n]));
        let operators = ha8::points_with_poisson(&local, poisson[i])?;
        let initial_frame = Frame::new(&brick.geometry.coords)?;
        let initial_local = brick.geometry.coords.map(|x| initial_frame.local(x));
        let state = &assembly.material[i];
        let mut points = Vec::with_capacity(8);
        let mut resistance = [[0.; 3]; 8];
        for point in &operators {
            let kinematics = point.kinematics(&velocity, dt, 1.)?;
            points.push(json!({"rates":kinematics.strain_rate,"volume":point.volume}));
        }
        for point in ha8::VISIT_ORDER {
            let history = &state.points[point];
            points[point]["reference_volume"] = json!(history.volume.reference_volume);
            // IRESP=0 evolves VOLO but retains the separate response VOL0DP.
            let natural = sonium_fem::physics::solid::nonlinear_solid::HEX_NODES[point]
                .map(|x| x * ha8::GAUSS_POINT);
            points[point]["response_reference_volume"] =
                json!(ha8::gauss_geometry(&initial_local, natural)?.volume);
            points[point]["density"] = json!(history.volume.density);
            points[point]["plastic_strain"] = json!(history.plastic_strain);
            points[point]["bulk_pressure"] = json!(history.bulk_pressure);
            points[point]["stress"] = json!(history.stress);
            operators[point].add_force(
                &std::array::from_fn(|d| {
                    history.stress[d] - if d < 3 { history.bulk_pressure } else { 0. }
                }),
                &mut resistance,
            );
        }
        let force = resistance.map(|v| frame.global(v).map(|f| -f));
        result.insert(
            brick.id.to_string(),
            json!({
                "nodes":brick.nodes,"coordinates":local,"velocity":velocity,
                "axes":frame.axes,"poisson":poisson[i],"points":points,"force":force
            }),
        );
    }
    Ok(Value::Object(result))
}
