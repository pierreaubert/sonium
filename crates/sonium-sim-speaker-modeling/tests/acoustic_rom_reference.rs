#[path = "../../sonium-coupling/tests/support/acoustic_rom_fixture.rs"]
mod fixture;
#[path = "support/acoustic_rom_helmholtz.rs"]
mod gates;

#[test]
#[ignore = "full-order acoustic reference sweep"]
fn gate_coupled_rom_helmholtz() -> Result<(), String> {
    gates::gate_coupled_rom_helmholtz().map(|_| ())
}
