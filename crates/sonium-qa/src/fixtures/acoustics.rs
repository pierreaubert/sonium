#[path = "../../../sonium-bem/tests/support/qa_acoustics.rs"]
mod bem;
#[path = "../../../sonium-solvers/tests/support/qa_helmholtz.rs"]
mod solver;
pub use bem::*;
pub use solver::*;
