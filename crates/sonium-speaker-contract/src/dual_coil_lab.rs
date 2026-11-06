//! Portable admission limits for the reduced two-coil Workbench study.

// Rust guideline compliant 2026-10-09
use crate::driver_lab::{choice, integer, number, study};
use crate::lab::{Project, Study};

pub(crate) fn definition() -> Study {
    let mut fields = vec![
        number("voltage", "Terminal voltage (V RMS)", 2.83, 0.001, 10.0),
        number("radius", "Rigid piston radius (m)", 0.165, 0.01, 0.2),
        number("mass", "Shared moving mass (kg)", 0.1, 0.001, 0.2),
        number("cms", "Shared compliance (m/N)", 0.0002, 0.00001, 0.01),
        number("rms", "Shared mechanical loss (N s/m)", 2.5, 0.01, 10.0),
        number("min_hz", "Sweep start (Hz)", 20.0, 10.0, 1000.0),
        number("max_hz", "Sweep end (Hz)", 1280.0, 100.0, 10000.0),
        integer("points", "Frequency samples", 8, 8, 128),
        choice("connection", "Terminal connection", &["series", "parallel"]),
        choice(
            "polarity",
            "Coil 2 terminal polarity",
            &["forward", "reversed"],
        ),
        number(
            "mutual",
            "Signed mutual inductance (H)",
            -0.0001,
            -0.01,
            0.01,
        ),
    ];
    for (index, gap, winding) in [
        (1, 1.0, ["forward", "reversed"]),
        (2, -1.0, ["reversed", "forward"]),
    ] {
        let key = |suffix: &str| format!("coil{index}_{suffix}");
        let label = |name: &str| format!("Coil {index} / {name}");
        fields.extend([
            number(&key("re"), &label("R at 20 C (ohm)"), 3.0, 0.1, 30.0),
            number(&key("le"), &label("Self inductance (H)"), 0.0003, 0.0, 0.01),
            number(
                &key("temperature"),
                &label("Prescribed temperature (C)"),
                20.0,
                -20.0,
                200.0,
            ),
            number(
                &key("alpha"),
                &label("Resistance coefficient (1/K)"),
                0.00393,
                0.0,
                0.01,
            ),
            number(
                &key("length"),
                &label("Active conductor length (m)"),
                7.0,
                0.1,
                100.0,
            ),
            number(&key("gap"), &label("Signed gap field (T)"), gap, -2.0, 2.0),
            choice(&key("winding"), &label("Winding orientation"), &winding),
        ]);
    }
    study(
        "dual_coil",
        "Two-coil assembly",
        "Assumed reduced rigid assembly. Separate gap/winding signs, terminal wiring, mutual inductance, prescribed temperatures and per-coil heating. Opposite-wiring comparison uses the same terminal voltage; no cooling, dual-gap FEM or dual-spider geometry.",
        fields,
    )
}

pub(crate) fn validate(project: &Project) -> Result<(), String> {
    let number = |key: &str| -> Result<f64, String> {
        project
            .parameters
            .get(key)
            .ok_or_else(|| format!("Missing {key}"))?
            .parse()
            .map_err(|_| format!("Invalid {key}"))
    };
    let bound = number("coil1_le")?.sqrt() * number("coil2_le")?.sqrt();
    if number("mutual")?.abs() > bound {
        return Err("Signed mutual inductance must satisfy |M| <= sqrt(L1 L2)".into());
    }
    for index in 1..=2 {
        let resistance = number(&format!("coil{index}_re"))?
            * (1.0
                + number(&format!("coil{index}_alpha"))?
                    * (number(&format!("coil{index}_temperature"))? - 20.0));
        if !resistance.is_finite() || resistance <= 0.0 {
            return Err(format!(
                "Coil {index} resistance at the prescribed temperature must be positive"
            ));
        }
    }
    Ok(())
}
