//! Strict histories and independent work checks for the original onefile model.

// Rust guideline compliant 2026-02-21
use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_qa::{QaResult, QaStatus};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

const ID: &str = "fem.opencourant.onefile.native-parity.v1";
const END: f64 = 20.;
const OUTPUT: f64 = 0.001;
const TIMESTEPS: [f64; 2] = [1.25e-6, 6.25e-7];
const ORIGINAL: &str = "e06a0b1fbd3e0ed26b62ece4c08e142a3c30f7fda0612d30ce696bcd36c62e22";
const ENGINE: &str = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df";
const ROOT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/goldens/miniqa-refined/onefile_rad/"
);
// Same independent accounted-work bound as the original ball gates. The raw
// physical residual is a separate metric; this never certifies conservation.
const WORK_LIMIT: f64 = 1e-6;

#[derive(Clone, Debug)]
struct Series {
    time: Vec<f64>,
    channels: BTreeMap<String, Vec<f64>>,
}

fn number(value: &Value) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("missing or nonfinite number".into())
}
fn vector(value: &Value) -> Result<Vec<f64>, String> {
    value
        .as_array()
        .ok_or("missing numeric array")?
        .iter()
        .map(number)
        .collect()
}
fn checksum(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn validate(series: &Series, end: f64) -> Result<(), String> {
    if series.channels.len() != 111
        || series.time.len() < 2
        || series.time.first() != Some(&0.)
        || series
            .time
            .last()
            .is_none_or(|t| *t < end || *t > END + 1e-8)
        || series.time.iter().any(|t| !t.is_finite() || *t < 0.)
        || series.time.windows(2).any(|w| w[1] <= w[0])
        || series
            .channels
            .values()
            .any(|v| v.len() != series.time.len() || v.iter().any(|x| !x.is_finite()))
    {
        return Err("original111 histories or complete duration changed".into());
    }
    Ok(())
}

fn channels(row: &Value) -> Result<BTreeMap<String, f64>, String> {
    let o = &row["observation"];
    let mut out = BTreeMap::new();
    for (name, value) in [
        ("MASS", &o["mass"]),
        ("KINETIC ENERGY", &o["translational_kinetic"]),
        ("ROTATION ENERGY", &o["rotational_kinetic"]),
        ("INTERNAL ENERGY", &row["internal_energy"]),
        ("HOURGLASS ENERGY", &row["hourglass_work"]),
        ("PLASTIC WORK", &row["plastic_work"]),
        ("CONTACT ENERGY", &row["contact_energy"]),
        ("ELASTIC CONTACT ENERGY", &row["contact_energy"]),
        ("EXTERNAL WORK", &row["rigid_wall_reported_work"]),
    ] {
        out.insert(name.into(), number(value)?);
    }
    // Admission proves these original physical mechanisms are absent. TYPE7
    // IVIS2=0 does not book normal damping into the reported ECONTD channel.
    for name in [
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "SPRING ENERGY",
        "INLET ENERGY",
        "INLET MASS",
        "OUTLET ENERGY",
        "OUTLET MASS",
        "DAMPING CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
    ] {
        out.insert(name.into(), 0.);
    }
    let total = [
        "KINETIC ENERGY",
        "ROTATION ENERGY",
        "INTERNAL ENERGY",
        "CONTACT ENERGY",
        "HOURGLASS ENERGY",
    ]
    .iter()
    .map(|name| out[*name])
    .sum::<f64>()
        - out["EXTERNAL WORK"];
    out.insert("NO NAME".into(), total);
    for (d, axis) in ["X", "Y", "Z"].iter().enumerate() {
        out.insert(format!("{axis}-MOMENTUM"), number(&o["momentum"][d])?);
    }
    let parts = o["parts"]
        .as_array()
        .filter(|p| p.len() == 3)
        .ok_or("original part count changed")?;
    for (i, part) in parts.iter().enumerate() {
        for field in ["HEAT", "ERODED"] {
            out.insert(format!("PID {} {field}", i + 1), 0.);
        }
        for (name, field) in [
            ("MASS", "mass"),
            ("KE", "translational_kinetic"),
            ("IE", "internal"),
            ("HE", "hourglass"),
        ] {
            out.insert(format!("PID {} {name}", i + 1), number(&part[field])?);
        }
        for (d, axis) in ["X", "Y", "Z"].iter().enumerate() {
            out.insert(
                format!("PID {} {axis}MOM", i + 1),
                number(&part["momentum"][d])?,
            );
        }
    }
    for node in [1, 17, 33] {
        let key = node.to_string();
        let mut values = vector(&o["node_displacement"][&key])?;
        values.extend(vector(&o["node_velocity"][&key])?);
        if values.len() != 6 {
            return Err("original node history width changed".into());
        }
        for (i, value) in values.into_iter().enumerate() {
            out.insert(format!("CRA2AV3D00_th_nodes {node} ~{}", i + 1), value);
        }
    }
    for (field, prefix, width) in [
        (
            "shell_544",
            "CRA2AV3D00_th_Shell 544 CRA2AV3D00_th_Shell ~",
            11,
        ),
        ("section_1", "Sections 1 CRA2AD00_section_1 ~", 9),
    ] {
        let values = vector(&o[field])?;
        if values.len() != width {
            return Err("original element/section history width changed".into());
        }
        for (i, value) in values.into_iter().enumerate() {
            out.insert(format!("{prefix}{}", i + 1), value);
        }
    }
    for (i, (wall, name)) in [(850, 2), (851, 1), (852, 3), (853, 4)]
        .into_iter()
        .enumerate()
    {
        let values = vector(&o["wall_impulses"][i])?;
        if values.len() != 6 {
            return Err("original wall history width changed".into());
        }
        for (j, value) in values.into_iter().enumerate() {
            out.insert(
                format!("Rigid walls {wall} CRA2AD00_rigid_wall_{name} ~{}", j + 1),
                value,
            );
        }
    }
    if out.len() != 111 || out.values().any(|v| !v.is_finite()) {
        return Err("nonfinite or missing original mapped history".into());
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default)]
struct Work {
    initial: Option<(f64, f64, f64)>,
    raw: f64,
    accounted: f64,
    defect: f64,
}
impl Work {
    fn update(&mut self, row: &Value) -> Result<(), String> {
        let o = &row["observation"];
        let c = &row["contact_work_diagnostic"];
        let energy = number(&o["translational_kinetic"])?
            + number(&o["rotational_kinetic"])?
            + number(&row["internal_energy"])?
            + number(&row["hourglass_physical_work"])?
            + number(&row["contact_energy"])?
            + number(&c["normal_dissipation"])?;
        let work = number(&row["constraint_physical_work"])?;
        let defect = number(&c["geometric_defect"])? + number(&c["interpolation_defect"])?;
        // Earlier retained traces predate the elastic/viscous split but
        // include total physical hourglass work. Fresh runs report both.
        if row
            .get("hourglass_viscous_work")
            .map(number)
            .transpose()?
            .is_some_and(|work| work < 0.)
            || number(&c["normal_dissipation"])? < 0.
        {
            return Err("negative dissipated work".into());
        }
        let (initial, initial_work, initial_defect) =
            *self.initial.get_or_insert((energy, work, defect));
        if initial <= 0. {
            return Err("missing positive initial kinetic scale".into());
        }
        let raw = (energy - initial) - (work - initial_work);
        self.raw = self.raw.max(raw.abs() / initial);
        self.accounted = self
            .accounted
            .max((raw - (defect - initial_defect)).abs() / initial);
        self.defect = self.defect.max((defect - initial_defect).abs() / initial);
        if ![self.raw, self.accounted, self.defect]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err("nonfinite work balance".into());
        }
        Ok(())
    }
}

fn native(path: &Path, dt: f64) -> Result<(Series, Work), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader: Box<dyn BufRead> = if path.extension().is_some_and(|ext| ext == "gz") {
        Box::new(BufReader::new(flate2::read::GzDecoder::new(file)))
    } else {
        Box::new(BufReader::new(file))
    };
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    let meta: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
    if (
        meta["nodes"].as_u64(),
        meta["shells"].as_u64(),
        meta["end"].as_f64(),
        meta["dt"].as_f64(),
    ) != (Some(851), Some(768), Some(END), Some(dt))
        || meta["observation_phase"] != "after constrained acceleration, before motion"
        || meta["part_observation_phase"] != "after constitutive update, before wall projection"
        || meta["material_strain_epoch"] != "source endpoint correction"
        // Retained pre-variant diagnostics omitted these tags. The original
        // defaults are explicit here; fresh runs always emit every tag.
        || meta.get("contact_velocity_epoch").is_some_and(|v|v!="stored previous halfstep")
        || meta.get("hourglass_velocity_epoch").is_some_and(|v|v!="stored previous halfstep")
        || meta.get("hourglass_elastic_history_epoch").is_some_and(|v|v!="source endpoint")
        || meta["type7_quadratic_damping_ratio"] != 0.4
        || meta["shell_frame"] != "CNVEC3 ISHFRAM=2 /SHFRA/V4"
        || meta["membrane_transverse_motion_correction"] != "CDEFO3 IHBE<=1"
        || meta.get("hourglass_physical_work_rule").is_some_and(|v|v!="elastic drift mean + drift quadratic power")
        || meta["output_interval"] != OUTPUT
        || meta["startup_previous_dt"] != 0.
        || meta["shell_npt3_rule"]
            != serde_json::json!([
                [-0.75, 0.375, -0.18749992176890373],
                [0., 0.75, 0.],
                [0.75, 0.375, 0.18749992176890373]
            ])
    {
        return Err("original native physics, scope or observation metadata changed".into());
    }
    let mut series = Series {
        time: Vec::new(),
        channels: BTreeMap::new(),
    };
    let mut work = Work::default();
    let stride = (OUTPUT / dt).round() as u64;
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        if !line.ends_with('\n') {
            return Err("truncated native trace".into());
        }
        let row: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let index = series.time.len();
        let time = number(&row["time"])?;
        if row["step"].as_u64() != Some(index as u64 * stride)
            || (time - index as f64 * OUTPUT).abs() > 1e-10
        {
            return Err("missing native integration/output coverage".into());
        }
        let mapped = channels(&row)?;
        if index > 0 && series.channels.keys().ne(mapped.keys()) {
            return Err("native history names changed".into());
        }
        for (name, value) in mapped {
            series.channels.entry(name).or_default().push(value);
        }
        series.time.push(time);
        work.update(&row)?;
    }
    if series.time.len() != 20001 {
        return Err("incomplete original native trajectory".into());
    }
    validate(&series, END - 1e-10)?;
    Ok((series, work))
}

fn references() -> Result<[Series; 2], String> {
    let files = [
        (
            "further_resolved_fine_reference.json.gz",
            "e8f22b25493fdf1a9d07636a20da8b06e84964c5c5c7fb3bde0b8007191cec4f",
        ),
        (
            "deep_finer_reference.json.gz",
            "0a8e37957e3459a65f70cc75ed6e370847e6be5793d44309339f34ea6c4e4ef5",
        ),
    ];
    let jobs: Value = serde_json::from_str(include_str!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/onefile_rad/deep_reference_jobs.json"
    ))
    .map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (i, (name, sha)) in files.into_iter().enumerate() {
        let raw = std::fs::read(Path::new(ROOT).join(name)).map_err(|e| e.to_string())?;
        if checksum(&raw) != sha {
            return Err("original reference artifact changed".into());
        }
        let doc: Value = serde_json::from_reader(flate2::read::GzDecoder::new(&raw[..]))
            .map_err(|e| e.to_string())?;
        if doc["case"] != "onefile_rad"
            || doc["meta"]["normal_termination"] != true
            || doc["meta"]["exe_sha256"]["engine"] != ENGINE
            || jobs[i]["original_sha256"] != ORIGINAL
            || jobs[i]["end"] != 20
            || doc["meta"]["deck_sha256"]["starter"] != jobs[i]["modified_sha256"]
            || doc["meta"]["deck_sha256"]["engine"] != jobs[i]["modified_sha256"]
        {
            return Err("original source/deck provenance or normal termination changed".into());
        }
        let mut channels = BTreeMap::new();
        for (name, channel) in doc["channels"]
            .as_object()
            .ok_or("missing source histories")?
        {
            if name != "TIME STEP" {
                channels.insert(name.clone(), vector(&channel["values"])?);
            }
        }
        let series = Series {
            time: vector(&doc["time"])?,
            channels,
        };
        validate(&series, END - OUTPUT - 1e-8)?;
        out.push(series);
    }
    out.try_into()
        .map_err(|_| "missing original reference pair".into())
}

fn interpolate(time: &[f64], values: &[f64], t: f64) -> f64 {
    let hi = time.partition_point(|x| *x < t).min(time.len() - 1);
    let lo = hi.saturating_sub(1);
    if lo == hi {
        values[hi]
    } else {
        values[lo] + (t - time[lo]) / (time[hi] - time[lo]) * (values[hi] - values[lo])
    }
}
fn budget(a: &Series, av: &[f64], b: &Series, bv: &[f64], relative: f64) -> f64 {
    let end = a.time[a.time.len() - 1].min(b.time[b.time.len() - 1]);
    let mut knots: Vec<_> = a
        .time
        .iter()
        .chain(&b.time)
        .copied()
        .filter(|t| *t <= end)
        .collect();
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let (mut error, mut norm) = (0., 0.);
    for w in knots.windows(2) {
        let r = [w[0], w[1]].map(|t| interpolate(&b.time, bv, t));
        let d = [
            interpolate(&a.time, av, w[0]) - r[0],
            interpolate(&a.time, av, w[1]) - r[1],
        ];
        let width = (w[1] - w[0]) / 3.;
        error += width * (d[0] * d[0] + d[0] * d[1] + d[1] * d[1]);
        norm += width * (r[0] * r[0] + r[0] * r[1] + r[1] * r[1]);
    }
    error.sqrt() / (relative * norm.sqrt() + 1e-8 * end.sqrt())
}

fn compare(
    natives: &[Series; 2],
    refs: &[Series; 2],
    work: &[Work; 2],
) -> Result<QaResult, String> {
    for series in natives {
        validate(series, END - 1e-10)?;
    }
    for series in refs {
        validate(series, END - OUTPUT - 1e-8)?;
    }
    if natives
        .iter()
        .chain(refs)
        .any(|s| s.channels.keys().ne(refs[0].channels.keys()))
    {
        return Err("original history identities mismatch".into());
    }
    let mut result=QaResult::passed(ID).requested_backend("cpu").actual_backend("cpu")
        .input_checksum(ORIGINAL).reference("onefile_rad original engine; timestep/output refinement only")
        .reference_checksum("e8f22b25493fdf1a9d07636a20da8b06e84964c5c5c7fb3bde0b8007191cec4f:0a8e37957e3459a65f70cc75ed6e370847e6be5793d44309339f34ea6c4e4ef5")
        .dimension("851 original nodes,768 shells,original constraints and all111 histories,END20")
        .formulation("BT NPT3 LAW2,source TYPE7 and original walls; fresh native solves. Signed source contact defects and raw physical residual remain explicit; no physical-conservation certification")
        .tolerance("all histories:parity/source convergence1%;native convergence0.1%;absolute RMS1e-8;independently accounted work1e-6");
    for name in refs[0].channels.keys() {
        for (label, a, b, relative) in [
            ("source_convergence", &refs[0], &refs[1], 0.01),
            ("native_convergence", &natives[0], &natives[1], 0.001),
        ] {
            let key = format!("{label}:{name}");
            result = result
                .metric(
                    &key,
                    budget(a, &a.channels[name], b, &b.channels[name], relative),
                )
                .maximum(key, 1.);
        }
        for i in 0..2 {
            for j in 0..2 {
                let key = format!("parity:{i}:{j}:{name}");
                result = result
                    .metric(
                        &key,
                        budget(
                            &natives[i],
                            &natives[i].channels[name],
                            &refs[j],
                            &refs[j].channels[name],
                            0.01,
                        ),
                    )
                    .maximum(key, 1.);
            }
        }
    }
    for (i, audit) in work.iter().enumerate() {
        if audit.initial.is_none() {
            return Err("missing independent native work audit".into());
        }
        result = result
            .metric(format!("raw_physical_work_residual:{i}"), audit.raw)
            .metric(
                format!("signed_source_contact_defect_peak:{i}"),
                audit.defect,
            )
            .metric(format!("accounted_work_residual:{i}"), audit.accounted)
            .maximum(format!("accounted_work_residual:{i}"), WORK_LIMIT);
    }
    result = result.physical_residual(work.iter().map(|audit| audit.raw).fold(0., f64::max));
    if result.thresholds.iter().any(|(name, limit)| {
        result
            .metrics
            .get(name)
            .is_none_or(|value| !value.is_finite() || value > limit)
    }) {
        result.status = QaStatus::Failed;
    }
    Ok(result)
}

fn fresh(directory: &Path) -> Result<[(Series, Work); 2], String> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = TIMESTEPS
            .into_iter()
            .enumerate()
            .map(|(i, dt)| {
                scope.spawn(move || {
                    let path = directory.join(format!("native_level_{i}.jsonl"));
                    let mut writer =
                        BufWriter::new(File::create_new(&path).map_err(|e| e.to_string())?);
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(4)
                        .build()
                        .map_err(|e| e.to_string())?;
                    eprintln!(
                        "onefile level{i}: fresh END20 dt={dt}, artifact={}",
                        path.display()
                    );
                    pool.install(|| {
                        super::simulation::run(dt, OUTPUT, false, false, false, false, &mut writer)
                    })?;
                    writer.flush().map_err(|e| e.to_string())?;
                    eprintln!("onefile level{i}: native trajectory completed");
                    native(&path, dt)
                })
            })
            .collect();
        let mut results = Vec::new();
        for handle in handles {
            results.push(
                handle
                    .join()
                    .map_err(|_| "native solver thread panicked")??,
            );
        }
        results
            .try_into()
            .map_err(|_| "missing fresh native refinement pair".into())
    })
}

fn prepare_directory(directory: &Path) -> Result<(), String> {
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    if [
        "provenance.json",
        "native_level_0.jsonl",
        "native_level_1.jsonl",
    ]
    .iter()
    .any(|name| directory.join(name).exists())
    {
        return Err(
            "gate artifact directory already contains evidence; choose a fresh directory".into(),
        );
    }
    Ok(())
}

pub(super) fn main() -> ExitCode {
    let started = std::time::Instant::now();
    let result = (|| {
        let directory = if let Some(path) = std::env::var_os("MINIQA_ONEFILE_ARTIFACT_DIR") {
            PathBuf::from(path)
        } else {
            tempfile::Builder::new()
                .prefix("miniqa-onefile-gate-")
                .tempdir()
                .map_err(|e| e.to_string())?
                .keep()
        };
        prepare_directory(&directory)?;
        let executable=std::env::current_exe().map_err(|e|e.to_string())?;
        let jobs=serde_json::json!({"case":"onefile_rad","verified":false,
            "scope":"Two fresh independent fullEND20 native solves; original111 histories and independently accounted work. No physical-conservation certification.",
            "native_timesteps":TIMESTEPS,"output_interval":OUTPUT,"rayon_threads_per_level":4,
            "original_physical_sha256":ORIGINAL,
            "executed_binary_sha256":checksum(&std::fs::read(&executable).map_err(|e|e.to_string())?),
            "compiled_source_sha256":{
                "onefile_gate.rs":checksum(include_bytes!("onefile_gate.rs")),
                "onefile_run.rs":checksum(include_bytes!("onefile_run.rs")),
                "onefile_model.rs":checksum(include_bytes!("onefile_model.rs")),
                "onefile_step.rs":checksum(include_bytes!("onefile_step.rs")),
                "onefile_shells.rs":checksum(include_bytes!("onefile_shells.rs")),
                "onefile_self_contact.rs":checksum(include_bytes!("onefile_self_contact.rs")),
                "onefile_constraints.rs":checksum(include_bytes!("onefile_constraints.rs")),
                "onefile_moving_wall.rs":checksum(include_bytes!("onefile_moving_wall.rs")),
                "onefile_stationary_walls.rs":checksum(include_bytes!("onefile_stationary_walls.rs")),
                "onefile_observe.rs":checksum(include_bytes!("onefile_observe.rs")),
                "onefile_section.rs":checksum(include_bytes!("onefile_section.rs")),
                "onefile_nodes.rs":checksum(include_bytes!("onefile_nodes.rs")),
                "shell_law2.rs":checksum(include_bytes!("shell_law2.rs")),
                "shell_hourglass.rs":checksum(include_bytes!("shell_hourglass.rs"))}});
        let mut provenance=File::create_new(directory.join("provenance.json")).map_err(|e|e.to_string())?;
        serde_json::to_writer_pretty(&mut provenance,&jobs).map_err(|e|e.to_string())?;
        provenance.write_all(b"\n").map_err(|e|e.to_string())?;
        let [(a, aw), (b, bw)] = fresh(&directory)?;
        // No external response is read until both independent solves finish.
        let refs = references()?;
        let mut result=compare(&[a, b], &refs, &[aw, bw])?;
        for name in ["provenance.json","native_level_0.jsonl","native_level_1.jsonl"] {
            let path=directory.join(name);
            result=result.artifact_with_checksum(path.display().to_string(),checksum(&std::fs::read(&path).map_err(|e|e.to_string())?));
        }
        Ok(result)
    })()
    .unwrap_or_else(|error: String| QaResult::failed(ID, error));
    let result = result.elapsed_ms(started.elapsed().as_millis() as u64);
    let passed = result.status == QaStatus::Passed;
    println!(
        "QA_RESULT: {}",
        serde_json::to_string(&result).expect("finite QA result")
    );
    if passed {
        println!("SUCCESS: qa-fem-opencourant-onefile");
        ExitCode::SUCCESS
    } else {
        println!("FAILED: qa-fem-opencourant-onefile");
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previous_native_evidence_cannot_be_replayed_or_overwritten() {
        for name in [
            "provenance.json",
            "native_level_0.jsonl",
            "native_level_1.jsonl",
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join(name);
            std::fs::write(&path, b"prior evidence").unwrap();
            assert!(
                prepare_directory(root.path())
                    .unwrap_err()
                    .contains("fresh directory")
            );
            assert_eq!(std::fs::read(path).unwrap(), b"prior evidence");
        }
    }

    fn synthetic() -> (Series, Work) {
        (
            Series {
                time: vec![0., END],
                channels: (0..111)
                    .map(|i| (format!("physical{i}"), vec![1., 1.]))
                    .collect(),
            },
            Work {
                initial: Some((1., 0., 0.)),
                ..Work::default()
            },
        )
    }

    #[test]
    fn exact_union_norm_keeps_unshared_transients() {
        let a = Series {
            time: vec![0., 1., 2.],
            channels: BTreeMap::new(),
        };
        let b = Series {
            time: vec![0., 2.],
            channels: BTreeMap::new(),
        };
        let value = budget(&a, &[0., 1., 0.], &b, &[0., 0.], 0.01);
        assert!((value - (1_f64 / 3.).sqrt() / 1e-8).abs() < 1e-6);
        assert!(budget(&a, &[0., 1., 0.], &a, &[0., 1., 0.], 0.001) < 1e-12);
    }

    #[test]
    fn every_history_all_comparisons_and_independent_work_are_required() {
        let (series, work) = synthetic();
        let refs = [series.clone(), series.clone()];
        let natives = [series.clone(), series.clone()];
        let good = compare(&natives, &refs, &[work; 2]).unwrap();
        assert_eq!(good.status, QaStatus::Passed);
        assert_eq!(good.thresholds.len(), 668);
        let mut changed = natives.clone();
        changed[1].channels.get_mut("physical110").unwrap()[1] += 0.1;
        assert_eq!(
            compare(&changed, &refs, &[work; 2]).unwrap().status,
            QaStatus::Failed
        );
        changed = natives.clone();
        changed[0].channels.remove("physical110");
        assert!(compare(&changed, &refs, &[work; 2]).is_err());
        changed = natives.clone();
        changed[0].time[1] = END - 1.;
        assert!(compare(&changed, &refs, &[work; 2]).is_err());
        let mut bad = work;
        bad.accounted = 2. * WORK_LIMIT;
        assert_eq!(
            compare(&natives, &refs, &[bad, work]).unwrap().status,
            QaStatus::Failed
        );
        assert!(compare(&natives, &refs, &[Work::default(), work]).is_err());
    }

    #[test]
    fn raw_physical_work_and_independent_source_defects_remain_distinct() {
        let row = |internal: f64, defect: f64| {
            serde_json::json!({
            "observation":{"translational_kinetic":100.,"rotational_kinetic":0.},
            "internal_energy":internal,"hourglass_physical_work":0.,"contact_energy":0.,
            "contact_work_diagnostic":{"normal_dissipation":0.,"geometric_defect":defect,"interpolation_defect":0.},
            "constraint_physical_work":0.,"hourglass_viscous_work":0.})
        };
        let mut work = Work::default();
        work.update(&row(0., 0.)).unwrap();
        work.update(&row(0.01, 0.01)).unwrap();
        assert!(work.raw > 1e-6);
        assert!(work.accounted < 1e-12);
        assert!(work.defect > 1e-6);
        work.update(&row(0.02, 0.01)).unwrap();
        assert!(work.accounted > WORK_LIMIT);
        assert!(Work::default().update(&row(-100., 0.)).is_err());
    }

    #[test]
    fn complete_retained_pair_passes_and_work_corruption_is_detected() {
        let root = Path::new(ROOT);
        let (a, aw) = native(
            &root.join("native_source_calibrated_endpoint_final_coarse.jsonl.gz"),
            TIMESTEPS[0],
        )
        .unwrap();
        let (b, bw) = native(
            &root.join("native_source_calibrated_endpoint_final_fine.jsonl.gz"),
            TIMESTEPS[1],
        )
        .unwrap();
        let refs = references().unwrap();
        let result = compare(&[a, b], &refs, &[aw, bw]).unwrap();
        assert_eq!(result.status, QaStatus::Passed);
        assert_eq!(result.thresholds.len(), 668);
        assert!(aw.raw > 1e-5 && bw.raw > 1e-5);
        assert!(aw.accounted < 2e-8 && bw.accounted < 1e-8);
    }

    #[test]
    fn malformed_observation_and_original_variant_changes_are_rejected() {
        assert!(channels(&serde_json::json!({})).is_err());
        let temporary = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            temporary.path(),
            "{\"nodes\":851,\"shells\":768,\"end\":20,\"dt\":1.25e-6}\n",
        )
        .unwrap();
        assert!(
            native(temporary.path(), TIMESTEPS[0])
                .unwrap_err()
                .contains("metadata changed")
        );
    }
}
