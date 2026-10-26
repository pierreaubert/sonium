//! Backend dispatch for the compressible movie simulations.

use sonium_fem::mesh::Mesh;
#[cfg(feature = "cuda")]
use sonium_fem::physics::fluid::compressible_flow::CompressibleDgGpuSolver as NativeSolver;
#[cfg(not(feature = "cuda"))]
use sonium_fem::physics::fluid::compressible_flow::CompressibleDgSolver as NativeSolver;
use sonium_fem::physics::fluid::compressible_flow::{
    CompressibleDgConfig, CompressibleDgState, CompressibleStepReport,
};

pub(super) struct MovieDgSolver<'a>(NativeSolver<'a>);

impl<'a> MovieDgSolver<'a> {
    pub(super) fn new(mesh: &'a Mesh, config: CompressibleDgConfig) -> Result<Self, String> {
        NativeSolver::new(mesh, config)
            .map(Self)
            .map_err(|e| format!("{e:?}"))
    }

    pub(super) fn start(&mut self, _state: &CompressibleDgState) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        self.0.set_state(_state).map_err(|e| e.to_string())?;
        eprintln!(
            "compressible backend={}",
            if cfg!(feature = "cuda") {
                "Cuda"
            } else {
                "Cpu"
            }
        );
        Ok(())
    }

    pub(super) fn step(
        &mut self,
        _state: &mut CompressibleDgState,
    ) -> Result<CompressibleStepReport, String> {
        #[cfg(feature = "cuda")]
        {
            let stable = self.0.stable_time_step().map_err(|e| e.to_string())?;
            self.0.step(stable).map_err(|e| e.to_string())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let stable = self
                .0
                .operator
                .stable_time_step(_state)
                .map_err(|e| format!("{e:?}"))?;
            self.0.step(_state, stable).map_err(|e| format!("{e:?}"))
        }
    }

    pub(super) fn fetch(&mut self, _state: &mut CompressibleDgState) -> Result<(), String> {
        #[cfg(feature = "cuda")]
        self.0.fetch_state(_state).map_err(|e| e.to_string())?;
        Ok(())
    }
}
