#[path = "../../sonium-sim-speaker-modeling/tests/pipeline_motor_extraction.rs"]
mod modeling;
#[path = "../../sonium-sim-speaker/tests/pipeline_loudspeaker.rs"]
mod speaker;
fn run() -> Result<(), String> {
    speaker::validate_loudspeaker_bem_pipeline()?;
    modeling::validate_motor_extraction_pipeline()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("FAILED: {error}");
        println!("FAILED");
        std::process::exit(1);
    }

    println!("SUCCESS");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_application_pipeline_physics() {
        run().expect("application pipelines should satisfy physics-level acceptance checks");
    }
}
