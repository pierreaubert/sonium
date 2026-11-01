//! Semiconductor drift-diffusion: component forms,
//! Scharfetter-Gummel transport, and the coupled
//! Poisson/drift-diffusion (Gummel) device driver.

mod assembler;
mod driver;
mod forms;
mod materials;
mod scharfetter_gummel;

pub use assembler::*;
pub use driver::{
    CouplingStrategy, DriftDiffusionConfig, DriftDiffusionError, DriftDiffusionProblem,
    DriftDiffusionSolution, OhmicContact, solve_drift_diffusion,
};
pub use forms::*;
pub use materials::*;
pub use scharfetter_gummel::assemble_scharfetter_gummel_transport;
