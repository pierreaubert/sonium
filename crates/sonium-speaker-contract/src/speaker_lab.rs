//! Original Speaker Lab inputs, validation and lexical editor fields.
//!
//! Preserves the two-design legacy model without inventing a physical assembly.

// Rust guideline compliant 2026-02-21
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Complete bounded two-design Speaker Lab scientific input.
pub struct Project {
    /// Original project wire version, currently one.
    pub schema_version: u32,
    /// User label retained independently of model settings.
    pub name: String,
    /// Requested original execution backend.
    pub backend: Backend,
    /// External height, width and depth in meters.
    pub cabinet_m: [f64; 3], // Height, width, depth.
    /// Woofer and tweeter effective geometry radii in meters.
    pub driver_radius_m: [f64; 2],
    /// Baseline and candidate driver heights in the original centered frame.
    pub driver_y_m: [[f64; 2]; 2], // Baseline and candidate; woofer then tweeter.
    /// Original ideal active crossover frequency in hertz.
    pub crossover_hz: f64,
    /// Prescribed-mode peak reference piston velocity in meters per second.
    pub piston_velocity_peak_m_s: f64,
    /// First requested log-sweep frequency in hertz.
    pub frequency_start_hz: f64,
    /// Last requested log-sweep frequency in hertz.
    pub frequency_end_hz: f64,
    /// Original bounded frequency sample count.
    pub frequency_points: usize,
    /// Near and far forward section distances in meters.
    pub slice_distance_m: [f64; 2],
    /// Physical on-axis and vertical-polar receiver distance in meters.
    pub receiver_distance_m: f64,
    /// Original bounded CPU thread count.
    pub cpu_threads: usize,
    #[serde(default)]
    /// Original electrical/model settings; absent v1 fields use prescribed defaults.
    pub linear: LinearSettings,
}

/// Small-signal electrical and rear-load inputs; source parameters use SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearSettings {
    /// Prescribed, lumped or coupled original model selection.
    pub mode: String,
    /// Voltage-driven-mode RMS excitation in volts.
    pub voltage_rms_v: f64,
    /// Baseline and candidate woofer rear-load choices.
    pub enclosure: [String; 2],
    /// Baseline and candidate net woofer chamber volumes in liters.
    pub volume_litres: [f64; 2],
    /// Original sealed tweeter rear chamber volume in liters.
    pub tweeter_volume_litres: f64,
    /// Re, Le, BL, moving mass, compliance, mechanical resistance.
    pub drivers: [[f64; 6]; 2],
    /// Radius, length, total end correction, acoustic resistance, center y.
    pub port: [f64; 5],
    /// Ideal active first-order, LR2 or LR4 crossover family.
    pub crossover: String,
    /// Woofer and tweeter active voltage gains.
    pub voltage_gain: [f64; 2],
    /// Additional tweeter delay in milliseconds.
    pub tweeter_delay_ms: f64,
}
impl Default for LinearSettings {
    fn default() -> Self {
        Self {
            mode: "prescribed".into(),
            voltage_rms_v: 1.0,
            enclosure: ["sealed".into(), "sealed".into()],
            volume_litres: [10.0, 12.0],
            tweeter_volume_litres: 0.1,
            drivers: [
                [6.0, 0.0005, 6.0, 0.014, 0.0005, 1.0],
                [5.5, 0.00003, 2.5, 0.0003, 0.00005, 0.2],
            ],
            port: [0.018, 0.1, 0.025, 1000.0, -0.18],
            crossover: "first_order".into(),
            voltage_gain: [1.0, 1.0],
            tweeter_delay_ms: 0.0,
        }
    }
}
impl LinearSettings {
    fn fields(&self) -> Vec<String> {
        let mut v = vec![
            self.mode.clone(),
            self.voltage_rms_v.to_string(),
            self.enclosure[0].clone(),
            self.enclosure[1].clone(),
        ];
        v.extend(
            self.volume_litres
                .iter()
                .chain([&self.tweeter_volume_litres])
                .map(ToString::to_string),
        );
        v.extend(
            self.drivers
                .iter()
                .flatten()
                .chain(&self.port)
                .map(ToString::to_string),
        );
        v.push(self.crossover.clone());
        v.extend(
            self.voltage_gain
                .iter()
                .chain([&self.tweeter_delay_ms])
                .map(ToString::to_string),
        );
        v
    }
    fn from_fields(v: &[String]) -> Result<Self, String> {
        if v.len() != 28 {
            return Err("Invalid electrical project fields".into());
        }
        let n = |i: usize| {
            v[i].parse::<f64>()
                .map_err(|_| format!("{} needs a number", FIELD_LABELS[19 + i]))
        };
        Ok(Self {
            mode: v[0].clone(),
            voltage_rms_v: n(1)?,
            enclosure: [v[2].clone(), v[3].clone()],
            volume_litres: [n(4)?, n(5)?],
            tweeter_volume_litres: n(6)?,
            drivers: [
                [n(7)?, n(8)?, n(9)?, n(10)?, n(11)?, n(12)?],
                [n(13)?, n(14)?, n(15)?, n(16)?, n(17)?, n(18)?],
            ],
            port: [n(19)?, n(20)?, n(21)?, n(22)?, n(23)?],
            crossover: v[24].clone(),
            voltage_gain: [n(25)?, n(26)?],
            tweeter_delay_ms: n(27)?,
        })
    }
    fn validate(&self, p: &Project) -> Result<(), String> {
        if !["prescribed", "lumped", "coupled"].contains(&self.mode.as_str())
            || !["first_order", "lr2", "lr4"].contains(&self.crossover.as_str())
            || self
                .enclosure
                .iter()
                .any(|e| !["free_air", "sealed", "vented"].contains(&e.as_str()))
        {
            return Err("Unknown drive, enclosure or crossover model".into());
        }
        if self
            .drivers
            .iter()
            .flatten()
            .chain(&self.port)
            .chain(&self.volume_litres)
            .chain(&self.voltage_gain)
            .chain([
                &self.voltage_rms_v,
                &self.tweeter_volume_litres,
                &self.tweeter_delay_ms,
            ])
            .any(|n| !n.is_finite())
        {
            return Err("Electrical inputs must be finite".into());
        }
        if !(0.001..=10.0).contains(&self.voltage_rms_v)
            || self.tweeter_volume_litres <= 0.0
            || self.tweeter_delay_ms < 0.0
            || self.tweeter_delay_ms > 100.0
            || self.voltage_gain.iter().any(|g| *g < 0.01 || *g > 10.0)
        {
            return Err("Invalid RMS voltage, chamber, gain or delay".into());
        }
        for d in self.drivers {
            if d.iter().any(|n| *n < 0.0) || [d[0], d[2], d[3], d[4]].iter().any(|n| *n <= 0.0) {
                return Err(
                    "Driver Re, BL, mass and compliance must be positive; losses nonnegative"
                        .into(),
                );
            }
        }
        for d in self.drivers {
            if !(0.1..=100.0).contains(&d[0])
                || !(0.0..=0.1).contains(&d[1])
                || !(0.01..=100.0).contains(&d[2])
                || !(1e-6..=1.0).contains(&d[3])
                || !(1e-8..=1.0).contains(&d[4])
                || !(0.0..=100.0).contains(&d[5])
            {
                return Err(
                    "Driver inputs exceed the supported small-signal parameter range".into(),
                );
            }
        }
        let available = p.cabinet_m.iter().product::<f64>() * 1000.0;
        if self.volume_litres.iter().any(|v| {
            *v <= 0.0 || (self.mode != "prescribed" && *v + self.tweeter_volume_litres > available)
        }) {
            return Err("Net chamber volumes must fit inside cabinet volume".into());
        }
        let [r, l, end, loss, y] = self.port;
        if r <= 0.0 || l <= 0.0 || end < 0.0 || loss < 0.0 {
            return Err("Invalid port radius, length, end correction or resistance".into());
        }
        if self.mode != "prescribed" && self.enclosure.iter().any(|e| e == "vented") {
            if self.mode != "lumped" {
                return Err(
                    "Vented studies require lumped mode; resolved port feedback is not included"
                        .into(),
                );
            }
            let ceiling = 343.0 / (4.0 * p.cabinet_m.iter().copied().fold(l + end, f64::max));
            if p.frequency_end_hz > ceiling {
                return Err(format!(
                    "Compact vented model requires sweep end <= {ceiling:.0} Hz; use resolved modeling above this range"
                ));
            }
            if r >= p.cabinet_m[1] / 2.0
                || y.abs() + r >= p.cabinet_m[0] / 2.0
                || l >= p.cabinet_m[2]
                || p.driver_y_m.iter().any(|c| {
                    (y - c[0]).abs() <= r + p.driver_radius_m[0]
                        || (y - c[1]).abs() <= r + p.driver_radius_m[1]
                })
            {
                return Err("Port must fit the cabinet and clear both drivers".into());
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
/// Original execution backend selection; no implicit CPU fallback.
pub enum Backend {
    Cpu,
    Cuda,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: 1,
            name: "Two-way speaker".into(),
            backend: Backend::Cpu,
            cabinet_m: [0.4, 0.22, 0.28],
            driver_radius_m: [0.065, 0.013],
            driver_y_m: [[-0.08, 0.10], [-0.065, 0.075]],
            crossover_hz: 650.0,
            piston_velocity_peak_m_s: 0.001,
            frequency_start_hz: 200.0,
            frequency_end_hz: 1200.0,
            frequency_points: 12,
            slice_distance_m: [0.03, 0.93],
            receiver_distance_m: 1.0,
            cpu_threads: 4,
            linear: LinearSettings::default(),
        }
    }
}

impl Project {
    /// Validates the original bounded model without replacing its inputs.
    ///
    /// # Errors
    /// Rejects invalid geometry, sweep, drive, model choices or resource settings.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("Unsupported project version".into());
        }
        if self.name.trim().is_empty() || self.name.len() > 120 {
            return Err("Project name must contain 1–120 bytes".into());
        }
        let finite = self
            .cabinet_m
            .iter()
            .chain(self.driver_radius_m.iter())
            .chain(self.driver_y_m.iter().flatten())
            .chain(self.slice_distance_m.iter())
            .chain([
                &self.crossover_hz,
                &self.piston_velocity_peak_m_s,
                &self.frequency_start_hz,
                &self.frequency_end_hz,
                &self.receiver_distance_m,
            ]);
        if finite.into_iter().any(|x| !x.is_finite()) {
            return Err("All inputs must be finite".into());
        }
        // Bound preview resources; larger scientific studies belong in the native CLI.
        if self.cabinet_m.iter().any(|x| *x < 0.05 || *x > 0.8) {
            return Err("Cabinet dimensions must be 0.05–0.8 m".into());
        }
        if self.driver_radius_m.iter().any(|x| *x < 0.006 || *x > 0.15) {
            return Err("Driver radii must be 0.006–0.15 m".into());
        }
        for centres in self.driver_y_m {
            for (i, y) in centres.into_iter().enumerate() {
                if y.abs() + self.driver_radius_m[i] >= self.cabinet_m[0] / 2.0
                    || self.driver_radius_m[i] >= self.cabinet_m[1] / 2.0
                {
                    return Err("Drivers must fit inside the front baffle".into());
                }
            }
            if (centres[0] - centres[1]).abs() <= self.driver_radius_m.iter().sum::<f64>() {
                return Err("Driver apertures must not overlap".into());
            }
        }
        if self.frequency_start_hz < 20.0
            || self.frequency_end_hz > 1600.0
            || self.frequency_start_hz >= self.frequency_end_hz
            || !(2..=32).contains(&self.frequency_points)
        {
            return Err("Preview sweep: 20–1600 Hz, increasing endpoints, 2–32 points".into());
        }
        if !(20.0..=20000.0).contains(&self.crossover_hz)
            || !(1e-6..=0.01).contains(&self.piston_velocity_peak_m_s)
            || !(0.01..=1.0).contains(&self.slice_distance_m[0])
            || self.slice_distance_m[1] <= self.slice_distance_m[0]
            || self.slice_distance_m[1] > 3.0
            || !(0.1..=10.0).contains(&self.receiver_distance_m)
            || !(1..=16).contains(&self.cpu_threads)
        {
            return Err(
                "Invalid crossover, drive, receiver, slice extent, or CPU thread count".into(),
            );
        }
        self.linear.validate(self)?;
        Ok(())
    }

    /// Returns editable lexical values in the original field order.
    pub fn field_values(&self) -> Vec<String> {
        let mut fields = vec![
            self.name.clone(),
            self.cabinet_m[0].to_string(),
            self.cabinet_m[1].to_string(),
            self.cabinet_m[2].to_string(),
            self.driver_radius_m[0].to_string(),
            self.driver_radius_m[1].to_string(),
            self.driver_y_m[0][0].to_string(),
            self.driver_y_m[0][1].to_string(),
            self.driver_y_m[1][0].to_string(),
            self.driver_y_m[1][1].to_string(),
            self.crossover_hz.to_string(),
            self.piston_velocity_peak_m_s.to_string(),
            self.frequency_start_hz.to_string(),
            self.frequency_end_hz.to_string(),
            self.frequency_points.to_string(),
            self.slice_distance_m[0].to_string(),
            self.slice_distance_m[1].to_string(),
            self.receiver_distance_m.to_string(),
            self.cpu_threads.to_string(),
        ];
        fields.extend(self.linear.fields());
        fields
    }

    /// Applies complete lexical fields and validates the resulting project.
    ///
    /// # Errors
    /// Rejects missing, incomplete, nonnumeric or scientifically invalid fields.
    pub fn from_fields(fields: &[String], backend: Backend) -> Result<Self, String> {
        if fields.len() != FIELD_LABELS.len() {
            return Err("Incomplete project inputs".into());
        }
        let number = |i: usize| {
            fields[i]
                .parse::<f64>()
                .map_err(|_| format!("{} needs a number", FIELD_LABELS[i]))
        };
        let integer = |i: usize| {
            fields[i]
                .parse::<usize>()
                .map_err(|_| format!("{} needs a whole number", FIELD_LABELS[i]))
        };
        let p = Self {
            schema_version: 1,
            name: fields[0].clone(),
            backend,
            cabinet_m: [number(1)?, number(2)?, number(3)?],
            driver_radius_m: [number(4)?, number(5)?],
            driver_y_m: [[number(6)?, number(7)?], [number(8)?, number(9)?]],
            crossover_hz: number(10)?,
            piston_velocity_peak_m_s: number(11)?,
            frequency_start_hz: number(12)?,
            frequency_end_hz: number(13)?,
            frequency_points: integer(14)?,
            slice_distance_m: [number(15)?, number(16)?],
            receiver_distance_m: number(17)?,
            cpu_threads: integer(18)?,
            linear: LinearSettings::from_fields(&fields[19..])?,
        };
        p.validate()?;
        Ok(p)
    }
}

/// Stable legacy editor labels corresponding to the lexical field order.
pub const FIELD_LABELS: [&str; 47] = [
    "Project name",
    "Cabinet height (m)",
    "Cabinet width (m)",
    "Cabinet depth (m)",
    "Woofer radius (m)",
    "Tweeter radius (m)",
    "Baseline woofer y (m)",
    "Baseline tweeter y (m)",
    "Candidate woofer y (m)",
    "Candidate tweeter y (m)",
    "Crossover (Hz)",
    "Peak piston drive (m/s)",
    "Sweep start (Hz)",
    "Sweep end (Hz)",
    "Sweep points",
    "Slice near (m)",
    "Slice far (m)",
    "On-axis distance (m)",
    "CPU threads",
    "Drive: prescribed / lumped / coupled",
    "Input drive (V RMS)",
    "Baseline box: free_air / sealed / vented",
    "Candidate box type",
    "Baseline net volume (litres)",
    "Candidate net volume (litres)",
    "Tweeter chamber (litres)",
    "Woofer Re (ohm)",
    "Woofer Le (H)",
    "Woofer BL (T m)",
    "Woofer Mms (kg)",
    "Woofer Cms (m/N)",
    "Woofer Rms (N s/m)",
    "Tweeter Re (ohm)",
    "Tweeter Le (H)",
    "Tweeter BL (T m)",
    "Tweeter Mms (kg)",
    "Tweeter Cms (m/N)",
    "Tweeter Rms (N s/m)",
    "Port radius (m)",
    "Port length (m)",
    "Port total end correction (m)",
    "Port resistance (Pa s/m³)",
    "Port centre y (m)",
    "Crossover: first_order / lr2 / lr4",
    "Woofer voltage gain",
    "Tweeter voltage gain",
    "Tweeter delay (ms)",
];
