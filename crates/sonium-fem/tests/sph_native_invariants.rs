use sonium_fem::physics::fluid::sph::{CompressionRun, Series, WAVES_END_TIME};

/// Native series stamp count (nominal golden cadence for overlays).
const NATIVE_STAMPS: usize = 45;

/// Native total-energy drift band (wall work plus clipping plus
/// leapfrog error over the full run; measured 0.067).
const NATIVE_ENERGY_BAND: f64 = 0.10;

/// Runs the native impact column over the deck run length.
pub(crate) fn run_native() -> Result<Series, String> {
    let mut run = CompressionRun::waves_compression().map_err(|err| err.to_string())?;
    run.run(WAVES_END_TIME, NATIVE_STAMPS)
        .map_err(|err| err.to_string())
}

/// Probes native-series invariants (qualitative bands, not vendor).
pub(crate) fn probe_native(series: &Series, mut probe: impl FnMut(&str, bool, &str)) {
    let mass = series.channel("MASS").unwrap_or(&[]);
    probe(
        "native-mass",
        !mass.is_empty() && mass.iter().all(|m| *m == mass[0]),
        &format!("MASS constant at {}", mass.first().unwrap_or(&f64::NAN)),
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
        &format!("worst drift {drift:.3e} vs band {NATIVE_ENERGY_BAND}"),
    );
    let zmomentum = series.channel("Z-MOMENTUM").unwrap_or(&[]);
    probe(
        "native-rebound",
        zmomentum.first().is_some_and(|first| *first < 0.0)
            && zmomentum.last().is_some_and(|last| *last > 0.0),
        &format!(
            "zm {} -> {}",
            zmomentum.first().unwrap_or(&f64::NAN),
            zmomentum.last().unwrap_or(&f64::NAN)
        ),
    );
    let internal = series.channel("INTERNAL ENERGY").unwrap_or(&[]);
    let kinetic = series.channel("KINETIC ENERGY").unwrap_or(&[]);
    probe(
        "native-conversion",
        !internal.is_empty() && internal.last().unwrap() > kinetic.last().unwrap(),
        &format!(
            "final ie={} ke={}",
            internal.last().unwrap_or(&f64::NAN),
            kinetic.last().unwrap_or(&f64::NAN)
        ),
    );
    let quiet = ["X-MOMENTUM", "Y-MOMENTUM"].iter().all(|name| {
        series
            .channel(name)
            .is_some_and(|channel| channel.iter().all(|v| *v == 0.0))
    });
    probe("native-transverse", quiet, "no lateral motion bit-exact");
}

#[test]
fn native_invariants() -> Result<(), String> {
    let series = run_native()?;
    probe_native(&series, |name, passed, detail| {
        assert!(passed, "{name}: {detail}")
    });
    Ok(())
}
