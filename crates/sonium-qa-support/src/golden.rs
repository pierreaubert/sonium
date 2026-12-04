//! Serialized OpenCourant reference data shared by validation tests.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Golden JSON schema tag. Bump on any breaking shape change.
pub const GOLDEN_SCHEMA: &str = "opencourant-golden-v1";

/// Provenance block of a golden. Extends the `probes.json` shape with
/// everything needed to reproduce or invalidate the harvest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenMeta {
    /// Human stamp, e.g. `OpenRadioss linux64_gf CommitID 33e68517`.
    pub engine: String,
    /// Full 40-hex engine CommitID parsed from the `.out` banner.
    pub engine_commit: String,
    /// Starter/engine executable file names that ran.
    pub starter_exe: String,
    /// Engine executable file name that ran.
    pub engine_exe: String,
    /// sha256 (hex) of the harvested deck files.
    pub deck_sha256: DeckHashes,
    /// Starter deck file name inside the miniqa `data/` dir.
    pub starter_deck: String,
    /// Engine deck file names in run order.
    pub engine_decks: Vec<String>,
    /// Exact starter argv (after the exe) used for the harvest.
    pub starter_options: String,
    /// Exact engine argv per run, joined with ` ; `.
    pub engine_options: String,
    /// Vendor MPI mode (`smp`), domain count, thread count, precision.
    pub mpi: String,
    /// MPI domain count passed to the starter (`-np`).
    pub np: usize,
    /// `OMP_NUM_THREADS` used for the harvest.
    pub threads: usize,
    /// Engine precision (`dp`).
    pub precision: String,
    /// Harvest timestamp (RFC 3339, UTC).
    pub harvest_date: String,
    /// Deck unit system parsed from `/BEGIN` (mass, length, time).
    pub deck_units: Option<[String; 3]>,
    /// Deck rootname (`BESHV44` for `BESHV44_0000.rad`).
    pub rootname: String,
    /// Whether the engine `.out` reports `NORMAL TERMINATION`.
    pub normal_termination: bool,
    /// `th_to_csv` binary file name used for the T01 conversion.
    pub th_tool: String,
    /// sha256 of the binaries that produced the golden.
    pub exe_sha256: ExeHashes,
    /// Peak-preserving decimation applied at harvest (`None` = full).
    pub decimation: Option<Decimation>,
    /// Why this golden carries no TH grid. `None` means a full TH
    /// golden; `Some` marks a cycle-only golden (the converter could
    /// not produce a CSV) and explains why. Skipped when `None`, so
    /// full goldens keep their exact v1 shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub th_note: Option<String>,
    /// Local vendor-tree deviations this golden was harvested from
    /// (`None` = deck ran as shipped). Set explicitly via
    /// `--local-patches`; see `goldens/miniqa/PATCHES.md`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_patches: Option<String>,
}

/// sha256 (hex) of the harvest binaries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExeHashes {
    /// Starter binary digest.
    pub starter: String,
    /// Engine binary digest.
    pub engine: String,
    /// `th_to_csv` binary digest.
    pub th_to_csv: String,
}

/// Peak-preserving decimation record: uniform stride plus the kept
/// per-channel extrema (see `decimate_history`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decimation {
    /// Uniform stride over the harvest grid.
    pub stride: usize,
    /// Samples kept in the golden.
    pub kept: usize,
    /// Harvest-grid samples before decimation.
    pub of: usize,
}

/// Deck hashes. `engine` is `None` only for starter-only decks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckHashes {
    /// sha256 hex of the `_0000.rad` starter deck.
    pub starter: String,
    /// sha256 hex of the concatenated `_000N.rad` engine decks, in run
    /// order (hash of the byte concatenation, not of each file).
    pub engine: Option<String>,
}

/// One curated channel: full series plus key scalars and tolerances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenChannel {
    /// Samples in golden time order, one per `Golden::time` stamp.
    pub values: Vec<f64>,
    /// Last sample.
    #[serde(rename = "final")]
    pub final_value: f64,
    /// Minimum sample.
    pub min: f64,
    /// Maximum sample.
    pub max: f64,
    /// Absolute tolerance for replay.
    pub abs_tol: f64,
    /// Relative tolerance for replay.
    pub rel_tol: f64,
}

/// A checked-in golden: schema tag, provenance, shared time grid,
/// curated channels, and the engine last-cycle scalars.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Golden {
    /// Must equal [`GOLDEN_SCHEMA`].
    pub schema: String,
    /// miniqa-relative case dir, e.g. `LOIS/LOI2/BESH/input_44`.
    pub case: String,
    /// Harvest provenance.
    pub meta: GoldenMeta,
    /// Shared time grid in seconds (deck time unit).
    pub time: Vec<f64>,
    /// Curated channels keyed by whitespace-collapsed `th_to_csv`
    /// header (see `SCHEMA.md` for the dedup rule).
    pub channels: BTreeMap<String, GoldenChannel>,
    /// Last explicit-cycle scalars from the engine `.out`
    /// (`CYCLE`, `TIME`, `TSTEP`, `IENERGY`, ...).
    pub cycle: BTreeMap<String, f64>,
}
