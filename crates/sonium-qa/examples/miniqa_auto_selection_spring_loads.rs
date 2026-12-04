//! Checks original spring load assembly and independent force/power identities.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/auto_selection_spring_loads.rs"]
mod native;
use serde::Deserialize;
#[derive(Debug, Deserialize)]
struct Control {
    cycle: usize,
    element: i64,
    pattern: usize,
    frame: [[f64; 3]; 3],
    length: f64,
    resultants: [f64; 6],
    force: [[f64; 3]; 2],
    moment: [[f64; 3]; 2],
    nodes: [[f64; 3]; 2],
    velocity: [[f64; 3]; 2],
    angular: [[f64; 3]; 2],
}
#[derive(Debug, Deserialize)]
struct Fixture {
    commit: String,
    controls: Vec<Control>,
    full_case_qualified: bool,
    physical_work_certified: bool,
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn identities(c: &Control, load: &native::Loads) -> Result<[f64; 5], String> {
    let sum: [f64; 3] = std::array::from_fn(|i| load.force[0][i] + load.force[1][i]);
    let arm = std::array::from_fn(|i| c.nodes[1][i] - c.nodes[0][i]);
    let torque = cross(arm, load.force[1]);
    let torque: [f64; 3] =
        std::array::from_fn(|i| torque[i] + load.moment[0][i] + load.moment[1][i]);
    let dv = std::array::from_fn(|i| c.velocity[1][i] - c.velocity[0][i]);
    let dw = std::array::from_fn(|i| c.angular[1][i] - c.angular[0][i]);
    let wsum = std::array::from_fn(|i| c.angular[1][i] + c.angular[0][i]);
    let rates = [
        dot(dv, c.frame[0]),
        dot(dv, c.frame[1]) - 0.5 * c.length * dot(wsum, c.frame[2]),
        dot(dv, c.frame[2]) + 0.5 * c.length * dot(wsum, c.frame[1]),
        dot(dw, c.frame[0]),
        dot(dw, c.frame[1]),
        dot(dw, c.frame[2]),
    ];
    let local: f64 = rates
        .iter()
        .zip(c.resultants)
        .map(|(rate, force)| rate * force)
        .sum();
    let raw_global = -(0..2)
        .map(|i| dot(load.force[i], c.velocity[i]) + dot(load.moment[i], c.angular[i]))
        .sum::<f64>();
    // Equal-and-opposite forces permit a Galilean shift to the first node.
    // Keep the direct sum too: its large common translation can cancel poorly.
    let global = -(dot(load.force[1], dv)
        + dot(load.moment[0], c.angular[0])
        + dot(load.moment[1], c.angular[1]));
    // A forward-error scale uses absolute work terms, including cancellations.
    // Net power alone can be nearly zero while each nodal term is large.
    let power_scale = 1.
        + rates
            .iter()
            .zip(c.resultants)
            .map(|(rate, force)| (rate * force).abs())
            .sum::<f64>()
        + load.force[1]
            .iter()
            .zip(dv)
            .map(|(force, v)| (force * v).abs())
            .sum::<f64>()
        + (0..2)
            .flat_map(|i| load.moment[i].iter().zip(c.angular[i]))
            .map(|(moment, w)| (moment * w).abs())
            .sum::<f64>();
    let scale = 1. + c.resultants.iter().map(|v| v.abs()).sum::<f64>() * (1. + c.length);
    let errors = [
        sum.iter().fold(0_f64, |m, v| m.max(v.abs())) / scale,
        torque.iter().fold(0_f64, |m, v| m.max(v.abs())) / scale,
        (global - local).abs() / power_scale,
        (raw_global - local).abs() / (1. + raw_global.abs() + local.abs()),
        (global - local).abs() / (1. + global.abs() + local.abs()),
    ];
    if errors[..3].iter().any(|v| !v.is_finite() || *v > 2e-12) {
        return Err(format!(
            "spring force, torque or virtual-power identity failed: {errors:?}"
        ));
    }
    Ok(errors)
}
fn fixture() -> Result<Fixture, String> {
    serde_json::from_reader(flate2::read::GzDecoder::new(
        include_bytes!(
            "../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/AMS/auto_element_selection/spring_load_source.json.gz"
        )
        .as_slice(),
    ))
    .map_err(|e| e.to_string())
}
fn validate() -> Result<serde_json::Value, String> {
    let fixture = fixture()?;
    if fixture.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
        || fixture.full_case_qualified
        || fixture.physical_work_certified
        || fixture.controls.len() != 1484
    {
        return Err("changed original spring load control scope".into());
    }
    let mut worst = 0_f64;
    let mut identities_worst = [0_f64; 5];
    for (i, c) in fixture.controls.iter().enumerate() {
        let cycle = if i / 28 < 4 {
            i / 28
        } else {
            (i / 28 - 3) * 1000
        };
        if c.cycle != cycle || c.element != 339 + (i / 4 % 7) as i64 || c.pattern != i % 4 {
            return Err("missing physical spring load epoch".into());
        }
        let result = native::loads(native::Input {
            frame: c.frame,
            length: c.length,
            resultants: c.resultants,
        })?;
        for (a, b) in result
            .force
            .iter()
            .chain(&result.moment)
            .flatten()
            .zip(c.force.iter().chain(&c.moment).flatten())
        {
            let error = (a - b).abs() / (1. + a.abs().max(b.abs()));
            worst = worst.max(error);
            if error > 2e-12 {
                return Err(format!("source R4CUM3 load changed: {a} != {b}"));
            }
        }
        for (worst, error) in identities_worst.iter_mut().zip(identities(c, &result)?) {
            *worst = worst.max(error);
        }
    }
    Ok(
        serde_json::json!({"case":"AMS/auto_element_selection","compiled_source_controls":1484,"maximum_scaled_error":worst,
        "force_torque_power_maximum_errors":identities_worst[..3],
        "direct_power_maximum_net_scaled_residual":identities_worst[3],
        "relative_velocity_power_maximum_net_scaled_residual":identities_worst[4],"full_case_qualified":false,"physical_work_certified":false,
        "scope":"Original spring nodal load operator, angular balance and instantaneous virtual power; full transient physical-work accounting remains separate."}),
    )
}
fn main() -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string_pretty(&validate()?).map_err(|e| e.to_string())?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_global_loads_match_source_and_independent_work() {
        validate().unwrap();
    }
    #[test]
    fn missing_shear_couple_is_rejected_by_virtual_work() {
        let fixture = fixture().unwrap();
        let c = fixture
            .controls
            .iter()
            .find(|c| c.cycle == 1000 && c.pattern == 2)
            .unwrap();
        let mut load = native::loads(native::Input {
            frame: c.frame,
            length: c.length,
            resultants: c.resultants,
        })
        .unwrap();
        load.moment = [[0.; 3]; 2];
        assert!(identities(c, &load).is_err());
    }
    #[test]
    fn nonfinite_force_is_rejected() {
        assert!(
            native::loads(native::Input {
                frame: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                length: 1.,
                resultants: [f64::NAN; 6]
            })
            .is_err()
        );
    }
}
