//! Beam elements for frame analysis
//!
//! 2-node beam elements with axial + bending DOFs:
//! - **Euler-Bernoulli**: classical beam theory (no shear deformation)
//! - **Timoshenko**: includes shear deformation (better for thick beams)
//!
//! DOFs per node in 2D: `(u, v, theta)` — axial, transverse, rotation.
//!
//! Uses analytical element matrices (Hermite cubics for bending,
//! linear interpolation for axial) — no numerical quadrature needed.

mod corotational3d;
mod coupled_spring;
mod curved;
mod element;
mod element3d;
mod fiber;
mod fiber_beam;
mod planar_spring_beam;
mod pretension_spring;
mod props;
mod section;
mod section3d;
pub mod shape_opt;
mod spring;
mod tabulated_spring;
mod tapered;
mod warping;

pub use corotational3d::*;
#[doc(inline)]
pub use coupled_spring::{CoupledSpring6D, CoupledSpringResponse, CoupledSpringState};
pub use curved::*;
pub use element::*;
pub use element3d::*;
pub use fiber::*;
pub use fiber_beam::*;
#[doc(inline)]
pub use planar_spring_beam::{PlanarSpringBeam, PlanarSpringBeamResponse, PlanarSpringBeamState};
#[doc(inline)]
pub use pretension_spring::{PretensionSpring, PretensionSpringState};
pub use props::*;
pub use section::*;
pub use section3d::*;
pub use shape_opt::{HBeamShapeOpt, ShapeOptResult};
pub use spring::*;
#[doc(inline)]
pub use tabulated_spring::{SpringHardening, TabulatedSpring, TabulatedSpringState};
pub use tapered::*;
pub use warping::*;
