//! Emits every original physical history from independent native BOXBEAM motion.

// Rust guideline compliant 2026-10-09
#[path = "../bin/support/boxbeam_contact_work.rs"]
mod contact_work;
#[path = "../bin/support/boxbeam_history.rs"]
mod history;
#[expect(
    dead_code,
    reason = "The full trajectory and work audits consume the remaining candidate diagnostics."
)]
#[path = "../bin/support/boxbeam_dynamics.rs"]
mod native;
#[path = "../bin/support/boxbeam_shell_work.rs"]
mod shell_work;
#[path = "../bin/support/boxbeam_trajectory.rs"]
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "The permanent gate uses the checked entry point.")
)]
mod trajectory;
#[path = "../bin/support/boxbeam_work.rs"]
mod work;
#[path = "../bin/support/boxbeam_work_audit.rs"]
mod work_audit;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
};

#[derive(Debug)]
struct Options {
    output: Option<PathBuf>,
    end: f64,
    dt: f64,
    target: f64,
    work: bool,
}

fn run(options: &Options, writer: &mut dyn Write) -> Result<serde_json::Value, String> {
    trajectory::run(
        &trajectory::Controls {
            end: options.end,
            dt: options.dt,
            target: options.target,
            work: options.work,
        },
        writer,
    )
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut output = None;
    let mut end = None;
    let mut dt = 0.0015;
    let mut target = 0.0015;
    let mut work = false;
    if !args.len().is_multiple_of(2) {
        return Err(
            "usage:miniqa_boxbeam_history [--output PATH --end E --dt D --target T --work true]"
                .into(),
        );
    }
    for pair in args.as_chunks::<2>().0 {
        match pair[0].as_str() {
            "--output" => output = Some(PathBuf::from(&pair[1])),
            "--end" => end = Some(pair[1].parse::<f64>().map_err(|_| "invalid end")?),
            "--dt" => dt = pair[1].parse().map_err(|_| "invalid maximum dt")?,
            "--target" => target = pair[1].parse().map_err(|_| "invalid AMS target")?,
            "--work" => work = pair[1].parse().map_err(|_| "invalid work flag")?,
            _ => return Err("unknown BOXBEAM history option".into()),
        }
    }
    let options = Options {
        end: end.unwrap_or(if output.is_some() { 8.01 } else { 0.003 }),
        output,
        dt,
        target,
        work,
    };
    let result = if let Some(path) = &options.output {
        run(
            &options,
            &mut BufWriter::new(File::create_new(path).map_err(|e| e.to_string())?),
        )?
    } else {
        run(&options, &mut std::io::sink())?
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?
    );
    println!("SUCCESS: all37 independent BOXBEAM history observations;no full-case qualification");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;
    use std::collections::{BTreeMap, BTreeSet};
    #[test]
    fn checked_driver_preserves_history_work_and_final_endpoint_exactly() {
        let options = Options {
            output: None,
            end: 0.012,
            dt: 0.0015,
            target: 0.0015,
            work: true,
        };
        let mut original = Vec::new();
        let expected = run(&options, &mut original).unwrap();
        let mut checked = Vec::new();
        let (actual, audit) = trajectory::run_checked(
            &trajectory::Controls {
                end: options.end,
                dt: options.dt,
                target: options.target,
                work: true,
            },
            &mut checked,
        )
        .unwrap();
        assert_eq!(original, checked);
        assert_eq!(expected, actual);
        assert_eq!(
            audit.observations as u64,
            actual["steps"].as_u64().unwrap() + 1
        );
        assert!((audit.last_time - options.end).abs() < 1e-14);
        assert!(audit.worst_relative_accounted < 1e-11);
    }
    #[test]
    fn work_observation_preserves_all_37_histories_and_covers_the_final_drift() {
        let mut options = Options {
            output: None,
            end: 0.012,
            dt: 0.0015,
            target: 0.0015,
            work: false,
        };
        let mut plain = Vec::new();
        let baseline = run(&options, &mut plain).unwrap();
        options.work = true;
        let mut audited = Vec::new();
        let report = run(&options, &mut audited).unwrap();
        let parse = |bytes: Vec<u8>| {
            String::from_utf8(bytes)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
                .collect::<Vec<_>>()
        };
        let a = parse(plain);
        let mut b = parse(audited);
        assert_eq!(a.len(), b.len());
        for row in &mut b {
            assert!(row.as_object_mut().unwrap().remove("work").is_some());
        }
        assert_eq!(a, b);
        assert_eq!(baseline["steps"], report["steps"]);
        assert_eq!(report["work_audit"]["last"]["time"], report["time"]);
        assert!((report["time"].as_f64().unwrap() - 0.012).abs() < 1e-14);
        assert!(
            report["work_audit"]["worst_relative_accounted_total_balance"]
                .as_f64()
                .unwrap()
                < 1e-11
        );
        assert!(baseline.get("work_audit").is_none());
    }
    #[test]
    fn all_37_original_startup_channels_match_converter_precision() {
        let state = native::State::original().unwrap();
        let ledger = history::Ledger::new(&state);
        let step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let report = history::observe(&state, &step, &ledger).unwrap();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("goldens/miniqa-refined/AMS/boxbeam/original_reference.json.gz");
        let data: serde_json::Value =
            serde_json::from_reader(GzDecoder::new(File::open(path).unwrap())).unwrap();
        let mut expected = BTreeMap::new();
        for (key, value) in data["channels"].as_object().unwrap() {
            let mut name = key.split_whitespace().collect::<Vec<_>>().join(" ");
            if name == "TIME STEP" {
                continue;
            }
            if let Some(index) = name.strip_prefix("Wall 3 impacteur var ") {
                name = format!("Wall 3 impacteur ~{}", index.parse::<usize>().unwrap() - 32);
            }
            let array = value.get("values").unwrap_or(value).as_array().unwrap();
            expected.insert(name, array[0].as_f64().unwrap());
        }
        assert_eq!(expected.len(), 37);
        assert_eq!(
            expected.keys().collect::<BTreeSet<_>>(),
            report.channels.keys().collect()
        );
        for (name, value) in expected {
            assert!(
                (report.channels[&name] - value).abs() <= 1e-6 * value.abs() + 1e-8,
                "{name}:{} != {value}",
                report.channels[&name]
            );
        }
    }
    #[test]
    fn rigid_translation_has_analytical_global_and_part_energy() {
        let mut state = native::State::original().unwrap();
        for velocity in state.velocity.values_mut() {
            velocity[0] = 3.;
        }
        let ledger = history::Ledger::new(&state);
        let step = state
            .evaluate(native::Controls {
                maximum_dt: 0.0015,
                target: 0.0015,
                factor: 0.67,
                tolerance: 1e-11,
            })
            .unwrap();
        let report = history::observe(&state, &step, &ledger).unwrap();
        let mass: f64 = state.shells.model.nodes.values().map(|n| n.mass).sum();
        assert!((report.channels["KINETIC ENERGY"] - 4.5 * mass).abs() < 2e-12 * mass);
        assert!((report.channels["X-MOMENTUM"] - 3. * mass).abs() < 2e-12 * mass);
        let body_mass: f64 = state
            .shells
            .model
            .quads
            .values()
            .filter(|q| q.part == 1)
            .map(|q| {
                4. * q
                    .geometry
                    .lumped_masses(state.shells.model.material.density)[0]
            })
            .sum();
        assert!((report.channels["SHELL2 KE"] - 4.5 * body_mass).abs() < 2e-12 * body_mass);
        assert!(history::observe(&state, &step, &report.ledger).is_err());
    }
}
