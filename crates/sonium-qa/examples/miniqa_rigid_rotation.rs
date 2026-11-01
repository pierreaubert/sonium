//! Diagnose ordered translation/rotation constraints in the complete ROTA fixture.
//!
//! Diagnostic companion to the permanent gate
//! `qa-fem-opencourant-rigid-rotation`, which certifies discrete-branch
//! parity at the original and halved steps. The accelerometer impulse
//! diverges under timestep refinement by construction of the ordered
//! constraints, so neither tool claims convergent physical motion.
// Rust guideline compliant 2026-02-21
use sonium_qa::rad::oc_golden::Golden;

const OMEGA: f64 = 2.0;
const END: f64 = 10.0;

#[derive(Clone, Copy)]
struct State {
    time: f64,
    position: [f64; 2],
    acceleration: [f64; 2],
}

// Independent planar derivation of the ordered constraint update. Translation
// BCS clears velocity before the rigid constraint supplies a chord velocity.
// The central-difference rotational correction adds h/2 * omega cross chord.
// Source contract: RGBODV, VELROT_EXPLICIT, and unfiltered ACCEL1. No sampled
// reference response enters this integration.
fn acceleration(position: [f64; 2], h: f64, first: bool) -> [f64; 2] {
    let [x, y] = position;
    let interval = if first { 0.5 * h } else { h };
    let angle = OMEGA * interval;
    let chord = if angle * angle > 1e-6 && angle * angle * (x * x + y * y) > 1e-8 {
        let (sine, cosine) = angle.sin_cos();
        [
            ((cosine - 1.0) * x - sine * y) / interval,
            (sine * x + (cosine - 1.0) * y) / interval,
        ]
    } else {
        [-OMEGA * y, OMEGA * x]
    };
    [
        (chord[0] - 0.5 * h * OMEGA * chord[1]) / interval,
        (chord[1] + 0.5 * h * OMEGA * chord[0]) / interval,
    ]
}

fn solve(h: f64) -> Result<Vec<State>, String> {
    if !h.is_finite() || !(1e-6..=0.01).contains(&h) {
        return Err("timestep must be finite and between 1e-6 and 0.01".into());
    }
    let count = (END / h).round() as usize;
    if (count as f64 * h - END).abs() > 1e-10 {
        return Err("timestep must divide the original duration".into());
    }
    let mut position = [1.0, 0.0];
    let mut run = Vec::with_capacity(count + 1);
    for i in 0..=count {
        let a = acceleration(position, h, i == 0);
        run.push(State {
            time: i as f64 * h,
            position,
            acceleration: a,
        });
        let interval = if i == 0 { 0.5 * h } else { h };
        for axis in 0..2 {
            position[axis] += h * interval * a[axis];
        }
    }
    Ok(run)
}

fn value(state: State, name: &str) -> Result<f64, String> {
    let value = match name {
        "Node selection for time history 2 ~1" => state.position[0] - 1.0,
        "Node selection for time history 2 ~2" => state.position[1],
        "NULL 2 accelnod2 ~1" => state.acceleration[0],
        "NULL 2 accelnod2 ~2" => state.acceleration[1],
        "NULL 1 rbody ~9" => OMEGA * state.time,
        "ROTATION ENERGY" | "EXTERNAL WORK" => {
            if state.time == 0.0 {
                0.0
            } else {
                0.5 * OMEGA * OMEGA
            }
        }
        // The massless fixture receives the engine's 1e-20 mass floor.
        "MASS" => 1e-20,
        "ADDED MASS"
        | "CONTACT ENERGY"
        | "DAMPING CONTACT ENERGY"
        | "ELASTIC CONTACT ENERGY"
        | "FRICTIONAL CONTACT ENERGY"
        | "HOURGLASS ENERGY"
        | "INLET ENERGY"
        | "INLET MASS"
        | "INTERNAL ENERGY"
        | "KINETIC ENERGY"
        | "NO NAME"
        | "OUTLET ENERGY"
        | "OUTLET MASS"
        | "PERCENTAGE ADDED MASS"
        | "PLASTIC WORK"
        | "SPRING ENERGY"
        | "X-MOMENTUM"
        | "Y-MOMENTUM"
        | "Z-MOMENTUM"
        | "NULL 1 accelnod1 ~1"
        | "NULL 1 accelnod1 ~2"
        | "NULL 1 accelnod1 ~3"
        | "NULL 2 accelnod2 ~3"
        | "NULL 1 rbody ~1"
        | "NULL 1 rbody ~2"
        | "NULL 1 rbody ~3"
        | "NULL 1 rbody ~4"
        | "NULL 1 rbody ~5"
        | "NULL 1 rbody ~6"
        | "NULL 1 rbody ~7"
        | "NULL 1 rbody ~8"
        | "Node selection for time history 1 ~1"
        | "Node selection for time history 1 ~2"
        | "Node selection for time history 1 ~3"
        | "Node selection for time history 1 ~4"
        | "Node selection for time history 1 ~5"
        | "Node selection for time history 1 ~6"
        | "Node selection for time history 2 ~3"
        | "Node selection for time history 2 ~4"
        | "Node selection for time history 2 ~5"
        | "Node selection for time history 2 ~6" => 0.0,
        _ => return Err(format!("unmapped history: {name}")),
    };
    Ok(value)
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("expected reference JSON path and integration timestep")?;
    let h: f64 = args
        .next()
        .ok_or("expected independent integration timestep")?
        .parse()
        .map_err(|e: std::num::ParseFloatError| e.to_string())?;
    let run = solve(h)?;
    let reference: Golden =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if reference.case != "KIN_CONSTRAINTS/RBODY/ROTA" {
        return Err("wrong reference case".into());
    }
    let mut budgets = std::collections::BTreeMap::new();
    for (name, channel) in &reference.channels {
        if name == "TIME STEP" {
            continue;
        }
        if channel.values.len() != reference.time.len() {
            return Err("history length mismatch".into());
        }
        let mut error = 0.0;
        let mut norm = 0.0;
        for (i, &t) in reference.time.iter().enumerate() {
            let index = (t / h).round() as usize;
            let state = *run.get(index).ok_or("reference time outside simulation")?;
            if (state.time - t).abs() > 2e-6 {
                return Err("reference is not on the integration grid".into());
            }
            let predicted = value(state, name)?;
            let observed = channel.values[i];
            if !observed.is_finite() || !t.is_finite() {
                return Err("nonfinite history".into());
            }
            let weight = 0.5
                * (reference.time.get(i + 1).copied().unwrap_or(t)
                    - if i == 0 { t } else { reference.time[i - 1] });
            error += weight * (predicted - observed).powi(2);
            norm += weight * observed.powi(2);
        }
        budgets.insert(
            name,
            error.sqrt() / (0.01 * norm.sqrt() + 1e-8 * END.sqrt()),
        );
    }
    let end = run.last().ok_or("empty trajectory")?;
    println!(
        "{}",
        serde_json::json!({"verified": false, "integration_step":h,
        "history_budgets":budgets,"final_position":end.position,
        "final_radius":end.position[0].hypot(end.position[1]),
        "limitation":"ordered discrete constraint reproduction; independent physical convergence not established"})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_chord_and_cross_product_have_distinct_radius_errors() {
        let chord = solve(0.001).unwrap();
        let cross = solve(0.0005).unwrap();
        let radius = |r: &[State]| {
            let p = r.last().unwrap().position;
            p[0].hypot(p[1])
        };
        assert!(radius(&chord) < 0.981);
        assert!((radius(&cross) - 1.0).abs() < 1e-7);
        // The constrained acceleration is an impulse, not centripetal acceleration.
        assert_eq!(chord[0].acceleration, [-4.0, 4000.0]);
        assert_eq!(cross[0].acceleration, [-4.0, 8000.0]);
    }
    #[test]
    fn invalid_steps_and_unmapped_channels_are_rejected() {
        for h in [0.0, -1.0, f64::NAN, f64::INFINITY, 0.003] {
            assert!(solve(h).is_err());
        }
        assert!(value(solve(0.001).unwrap()[0], "unexpected").is_err());
    }
}
