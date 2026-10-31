//! Inspect the complete accelerometer model without claiming transient parity.

// Rust guideline compliant 2026-02-21
#[path = "../bin/support/accelerometer_dynamics.rs"]
mod dynamics;
#[path = "../bin/support/accelerometers.rs"]
mod native;
#[path = "../bin/support/accelerometer_filter.rs"]
mod observation;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = native::Model::original()?;
    if std::env::args().nth(1).as_deref() == Some("--solve") {
        let dt = std::env::args().nth(2).ok_or("missing timestep")?.parse()?;
        let samples = dynamics::solve(&model, dt, 0.000025)?;
        let original: sonium_qa::rad::oc_golden::Golden =
            serde_json::from_str(include_str!("../goldens/miniqa/ACCELEROMETRES.json"))?;
        for name in original
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP")
        {
            if samples.last().and_then(|s| s.channel(name)).is_none() {
                return Err(format!("unmapped original channel {name}").into());
            }
        }
        println!("{}", serde_json::to_string(&samples)?);
        return Ok(());
    }
    let material = model.material.native()?;
    let motion = model.motion(model.end)?;
    let mut filter = observation::Accelerometer::default();
    if let Some(requested) = std::env::args().nth(1) {
        let dt: f64 = requested.parse()?;
        if !dt.is_finite() || dt <= 0. || model.end / dt > 1e7 {
            return Err("invalid accelerometer diagnostic timestep".into());
        }
        let steps = (model.end / dt).ceil() as usize;
        let dt = model.end / steps as f64;
        // Observation-only probe: prescribed rigid-grip velocity supplies the
        // input, including its initial zero-to-imposed-velocity impulse. The
        // full shell dynamics must independently supply this input in the gate.
        let mut previous = 0.;
        let mut samples = Vec::new();
        for n in 0..=steps {
            let time = n as f64 * dt;
            let velocity = model.motion(time.min(model.end))?.0;
            let kick = if n == 0 { 0.5 * dt } else { dt };
            filter.advance(
                [(velocity - previous) / kick, 0., 0.],
                model.cutoff,
                dt,
                kick,
            )?;
            previous = velocity;
            samples.push(serde_json::json!({"time":time,
                "acceleration":filter.acceleration,"velocity":filter.velocity}));
        }
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "observation_only":true,"native_parity_verified":false,"samples":samples
            }))?
        );
        return Ok(());
    }
    filter.advance([0.; 3], model.cutoff, model.end, model.end)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model": model,
            "final_imposed_velocity": motion.0,
            "final_imposed_displacement": motion.1,
            "native_parity_verified": false,
            "initial_native_yield": material.nominal_yield(0., 0.),
            "initial_filter": {"acceleration": filter.acceleration, "velocity": filter.velocity},
        }))?
    );
    Ok(())
}
