use sonium_fem::physics::fluid::ale::{BAR2_END_TIME, ImpactSlab};
use sonium_fem::physics::fluid::sph::Series;

/// Native series stamp count (subsamples the deck run length).
const NATIVE_STAMPS: usize = 200;

/// Native CFL number (matches the unit-test characterization).
const NATIVE_CFL: f64 = 0.5;

/// Native mass drift band (closed box; measured 1.1e-15).
const NATIVE_MASS_BAND: f64 = 1.0e-12;

/// Native total-energy drift band (closed box; measured 1.7e-6).
const NATIVE_ENERGY_BAND: f64 = 1.0e-4;

/// Native transverse momentum band (1D impact; measured 1.8e-12).
const NATIVE_TRANSVERSE_BAND: f64 = 1.0e-6;

/// Runs the native impact slab over the deck run length.
pub(crate) fn run_native() -> Result<Series, String> {
    let mut run = ImpactSlab::bar2_analog();
    run.run(BAR2_END_TIME, NATIVE_STAMPS, NATIVE_CFL)
        .map_err(|err| format!("{err:?}"))
}

/// Probes native-series invariants (qualitative bands, not vendor).
pub(crate) fn probe_native(series: &Series, mut probe: impl FnMut(&str, bool, &str)) {
    let mass = series.channel("MASS").unwrap_or(&[]);
    let mass_drift = if mass.is_empty() {
        f64::NAN
    } else {
        mass.iter()
            .map(|m| ((m - mass[0]) / mass[0]).abs())
            .fold(0.0f64, f64::max)
    };
    probe(
        "native-mass",
        mass_drift.is_finite() && mass_drift < NATIVE_MASS_BAND,
        &format!("worst drift {mass_drift:.3e} vs band {NATIVE_MASS_BAND:.0e}"),
    );
    let total = series.channel("TOTAL ENERGY").unwrap_or(&[]);
    let drift = if total.is_empty() {
        f64::NAN
    } else {
        total
            .iter()
            .map(|e| ((e - total[0]) / total[0]).abs())
            .fold(0.0f64, f64::max)
    };
    probe(
        "native-energy-drift",
        drift.is_finite() && drift < NATIVE_ENERGY_BAND,
        &format!("worst drift {drift:.3e} vs band {NATIVE_ENERGY_BAND:.0e}"),
    );
    let zmomentum = series.channel("Z-MOMENTUM").unwrap_or(&[]);
    let peak = zmomentum.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    probe(
        "native-rebound",
        !zmomentum.is_empty() && zmomentum[0] < 0.0 && peak > 0.5 * -zmomentum[0],
        &format!(
            "launch {} peak {peak}",
            zmomentum.first().unwrap_or(&f64::NAN)
        ),
    );
    let wall = series.channel("WALL PRESSURE").unwrap_or(&[]);
    let wall_peak = wall.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    probe(
        "native-wall-pulse",
        !wall.is_empty() && wall_peak > 1.05 * wall[0],
        &format!(
            "base {} peak {wall_peak:.6e}",
            wall.first().unwrap_or(&f64::NAN)
        ),
    );
    let quiet = series
        .channel("Y-MOMENTUM")
        .is_some_and(|channel| channel.iter().all(|v| v.abs() < NATIVE_TRANSVERSE_BAND))
        && series
            .channel("X-MOMENTUM")
            .is_some_and(|channel| channel.iter().all(|v| *v == 0.0));
    probe("native-transverse", quiet, "1D impact stays quiet");
}

#[test]
fn native_invariants() -> Result<(), String> {
    let series = run_native()?;
    probe_native(&series, |name, passed, detail| {
        assert!(passed, "{name}: {detail}")
    });
    Ok(())
}
