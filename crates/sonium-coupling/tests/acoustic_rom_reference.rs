#[path = "support/acoustic_rom_fixture.rs"]
mod fixture;
#[path = "support/acoustic_rom_gates.rs"]
mod gates;

#[test]
#[ignore = "full-order acoustic reference sweep"]
fn gate_sealed_rom_convergence() -> Result<(), String> {
    gates::gate_sealed_rom_convergence().map(|_| ())
}

#[test]
#[ignore = "full-order acoustic reference sweep"]
fn gate_damped_wall_rom() -> Result<(), String> {
    gates::gate_damped_wall_rom().map(|_| ())
}

#[test]
#[ignore = "full-order acoustic reference sweep"]
fn benchmark_sealed_sweep() -> Result<(), String> {
    gates::benchmark_sealed_sweep().map(|_| ())
}
