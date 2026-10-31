//! Explicit CPU Jacobi-PCG with reusable fused vector phases.
//!
//! The existing CPU operator supplies SpMV, preserving its inspected SIMD and
//! parallel dispatch. Only vector phases change. Fast mode reduces fixed chunks
//! and combines them in index order; deterministic modes use serial host order.
//! This candidate is opt-in: unsupported preconditioners and complex scalars keep
//! using the existing backend solver. Dot products must remain representable.

// Rust guideline compliant 2026-02-21
use crate::cpu::CpuBackend;
use crate::operator::DeviceOperator;
use crate::pcg::{PcgBackendConfig, PcgBackendError, PcgBackendStatus};
use crate::{Backend, Buffer, DeviceScalar, MemoryPool, ReductionMode};
use num_traits::Float;
use rayon::prelude::*;

// Fixed chunks bound parallel dispatch and retain the same reduction partition
// across warm solves and thread counts. This is an initial tuning parameter.
const CHUNK: usize = 4096;
// Keep written partial fields more than a cache line apart, including f32
// allocations whose base address is not cache-line aligned.
const PARTIAL_STRIDE: usize = 32;

/// Retain CPU Jacobi-PCG vectors and fused reduction scratch.
///
/// Supports f32/f64 through real floating-point scalar bounds. Preparation and
/// inverse-diagonal refresh validate positive finite entries. Fast reductions
/// may differ from SIMD BLAS ordering; deterministic modes use serial host order.
/// No architecture-specific kernel or default solver dispatch is changed.
pub struct CpuPcgJacobiWorkspace<T: DeviceScalar<Real = T> + Float> {
    n: usize,
    mode: ReductionMode,
    inverse: Buffer<T, CpuBackend>,
    r: Buffer<T, CpuBackend>,
    z: Buffer<T, CpuBackend>,
    p: Buffer<T, CpuBackend>,
    q: Buffer<T, CpuBackend>,
    partials: Buffer<T, CpuBackend>,
}

impl<T: DeviceScalar<Real = T> + Float> std::fmt::Debug for CpuPcgJacobiWorkspace<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuPcgJacobiWorkspace")
            .field("dimension", &self.n)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

fn invalid(reason: &str) -> PcgBackendError {
    PcgBackendError::InvalidArgument {
        reason: reason.into(),
    }
}

impl<T: DeviceScalar<Real = T> + Float> CpuPcgJacobiWorkspace<T> {
    /// Prepare quota-accounted vectors for a positive inverse diagonal.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite inverse entries, size overflow, quota
    /// exhaustion, allocation errors, and backend transfer errors.
    pub fn try_new(
        pool: &MemoryPool<CpuBackend>,
        inverse: &[T],
        mode: ReductionMode,
    ) -> Result<Self, PcgBackendError> {
        validate_inverse(inverse)?;
        let n = inverse.len();
        let partial_len = n
            .div_ceil(CHUNK)
            .max(1)
            .checked_mul(PARTIAL_STRIDE)
            .ok_or_else(|| invalid("reduction scratch extent overflow"))?;
        let allocate = |len| pool.try_alloc::<T>(len).map_err(super_error);
        let mut result = Self {
            n,
            mode,
            inverse: allocate(n)?,
            r: allocate(n)?,
            z: allocate(n)?,
            p: allocate(n)?,
            q: allocate(n)?,
            partials: allocate(partial_len)?,
        };
        pool.backend()
            .try_copy_h2d(inverse, result.inverse.raw_mut())?;
        Ok(result)
    }

    /// Replace a same-size inverse diagonal after complete admission.
    ///
    /// # Errors
    /// Rejects changed dimensions or nonpositive/nonfinite entries before
    /// mutation.
    pub fn try_update_inverse(&mut self, inverse: &[T]) -> Result<(), PcgBackendError> {
        if inverse.len() != self.n {
            return Err(invalid("inverse dimension changed"));
        }
        validate_inverse(inverse)?;
        self.inverse
            .raw_mut()
            .as_mut_slice()
            .copy_from_slice(inverse);
        Ok(())
    }

    /// Solve an admitted SPD system using fused CPU vector phases.
    ///
    /// `operator` must be fixed symmetric positive definite during the solve.
    /// A positive inverse diagonal is a fixed Jacobi action; AMG/ILU actions
    /// are not admitted by this specialized interface. Zero RHS produces zero
    /// solution. A nonzero initial guess is always certified before iteration.
    /// Successful convergence is certified by a freshly recomputed residual.
    /// Norms rescale when sum-of-squares overflows or underflows; unrepresentable
    /// recurrence dots or invalid curvature return checked breakdown.
    ///
    /// # Errors
    /// Rejects invalid dimensions, inputs or tolerance; propagates operator
    /// failures and reports nonpositive/nonfinite recurrence scalars as breakdown.
    pub fn try_solve<A: DeviceOperator<CpuBackend, T> + ?Sized>(
        &mut self,
        backend: &CpuBackend,
        operator: &A,
        rhs: &crate::cpu::HostBuffer<T>,
        initial: Option<&crate::cpu::HostBuffer<T>>,
        output: &mut crate::cpu::HostBuffer<T>,
        config: &PcgBackendConfig<T>,
    ) -> Result<PcgBackendStatus<T>, PcgBackendError> {
        if operator.n() != self.n
            || rhs.as_slice().len() != self.n
            || output.as_slice().len() != self.n
            || initial.is_some_and(|x| x.as_slice().len() != self.n)
        {
            return Err(invalid("CPU fused PCG dimension mismatch"));
        }
        let zero = <T as DeviceScalar>::zero();
        if !config.tolerance.is_finite()
            || config.tolerance < zero
            || rhs.as_slice().iter().any(|x| !x.is_finite())
            || initial.is_some_and(|x| x.as_slice().iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(
                "CPU fused PCG requires finite inputs and nonnegative tolerance",
            ));
        }
        let use_parallel = parallel(self.mode, self.n);
        let b_norm = stable_norm(rhs.as_slice());
        if !b_norm.is_finite() {
            return Err(invalid("RHS norm is unrepresentable"));
        }
        if b_norm == zero {
            output.as_mut_slice().fill(zero);
            return Ok(PcgBackendStatus {
                iterations: 0,
                final_residual: zero,
                recurrence_residual: zero,
                converged: true,
            });
        }
        if let Some(initial) = initial {
            output.as_mut_slice().copy_from_slice(initial.as_slice());
            operator.try_apply(backend, output, self.q.raw_mut())?;
            for ((r, b), q) in self
                .r
                .raw_mut()
                .as_mut_slice()
                .iter_mut()
                .zip(rhs.as_slice())
                .zip(self.q.raw().as_slice())
            {
                *r = *b - *q;
            }
        } else {
            output.as_mut_slice().fill(zero);
            self.r
                .raw_mut()
                .as_mut_slice()
                .copy_from_slice(rhs.as_slice());
        }
        let initial_residual = stable_norm(self.r.raw().as_slice()) / b_norm;
        if initial_residual <= config.tolerance {
            return Ok(PcgBackendStatus {
                iterations: 0,
                final_residual: initial_residual,
                recurrence_residual: initial_residual,
                converged: true,
            });
        }
        for ((z, r), inverse) in self
            .z
            .raw_mut()
            .as_mut_slice()
            .iter_mut()
            .zip(self.r.raw().as_slice())
            .zip(self.inverse.raw().as_slice())
        {
            *z = *r * *inverse;
        }
        self.p
            .raw_mut()
            .as_mut_slice()
            .copy_from_slice(self.z.raw().as_slice());
        let mut rho = backend.try_dot_with_mode(self.mode, self.r.raw(), self.z.raw())?;
        let mut recurrence_residual = initial_residual;
        for iteration in 0..config.max_iterations {
            operator.try_apply(backend, self.p.raw(), self.q.raw_mut())?;
            let pq = backend.try_dot_with_mode(self.mode, self.p.raw(), self.q.raw())?;
            if !rho.is_finite() || rho <= zero || !pq.is_finite() || pq <= zero {
                return Err(PcgBackendError::Breakdown { iteration });
            }
            let alpha = rho / pq;
            if !alpha.is_finite() {
                return Err(PcgBackendError::Breakdown { iteration });
            }
            let (rho_new, norm) = update(
                use_parallel,
                alpha,
                output.as_mut_slice(),
                self.r.raw_mut().as_mut_slice(),
                self.z.raw_mut().as_mut_slice(),
                self.p.raw().as_slice(),
                self.q.raw().as_slice(),
                self.inverse.raw().as_slice(),
                self.partials.raw_mut().as_mut_slice(),
            );
            if !rho_new.is_finite() || !norm.is_finite() {
                return Err(PcgBackendError::Breakdown { iteration });
            }
            recurrence_residual = norm / b_norm;
            if recurrence_residual <= config.tolerance {
                return self.certify(
                    backend,
                    operator,
                    rhs,
                    output,
                    b_norm,
                    iteration + 1,
                    config.tolerance,
                    recurrence_residual,
                );
            }
            if rho_new <= zero {
                return Err(PcgBackendError::Breakdown { iteration });
            }
            let beta = rho_new / rho;
            if !beta.is_finite() {
                return Err(PcgBackendError::Breakdown { iteration });
            }
            direction(
                use_parallel,
                beta,
                self.p.raw_mut().as_mut_slice(),
                self.z.raw().as_slice(),
            );
            rho = rho_new;
        }
        self.certify(
            backend,
            operator,
            rhs,
            output,
            b_norm,
            config.max_iterations,
            config.tolerance,
            recurrence_residual,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn certify<A: DeviceOperator<CpuBackend, T> + ?Sized>(
        &mut self,
        backend: &CpuBackend,
        operator: &A,
        rhs: &crate::cpu::HostBuffer<T>,
        output: &crate::cpu::HostBuffer<T>,
        b_norm: T,
        iterations: usize,
        tolerance: T,
        recurrence_residual: T,
    ) -> Result<PcgBackendStatus<T>, PcgBackendError> {
        operator.try_apply(backend, output, self.q.raw_mut())?;
        for ((q, b), ax) in self
            .r
            .raw_mut()
            .as_mut_slice()
            .iter_mut()
            .zip(rhs.as_slice())
            .zip(self.q.raw().as_slice())
        {
            *q = *b - *ax;
        }
        let residual = stable_norm(self.r.raw().as_slice()) / b_norm;
        if !residual.is_finite() {
            return Err(PcgBackendError::Breakdown {
                iteration: iterations,
            });
        }
        Ok(PcgBackendStatus {
            iterations,
            final_residual: residual,
            recurrence_residual,
            converged: residual <= tolerance,
        })
    }
}

fn super_error(error: crate::OomError) -> PcgBackendError {
    PcgBackendError::Allocation {
        label: "CPU fused workspace",
        reason: error.to_string(),
    }
}

fn validate_inverse<T: DeviceScalar<Real = T> + Float>(
    inverse: &[T],
) -> Result<(), PcgBackendError> {
    if inverse
        .iter()
        .any(|x| !x.is_finite() || *x <= <T as DeviceScalar>::zero())
    {
        return Err(invalid("Jacobi inverse must be finite and positive"));
    }
    Ok(())
}

fn parallel(mode: ReductionMode, n: usize) -> bool {
    if mode != ReductionMode::Fast || rayon::current_num_threads() < 2 {
        return false;
    }
    if std::env::var("SONIUM_SERIAL").is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "yes")) {
        return false;
    }
    let threshold = std::env::var("SONIUM_COMPUTE_PAR_THRESHOLD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| CHUNK.saturating_mul(rayon::current_num_threads()));
    n >= threshold
}

fn update<T: DeviceScalar<Real = T> + Float>(
    use_parallel: bool,
    alpha: T,
    x: &mut [T],
    r: &mut [T],
    z: &mut [T],
    p: &[T],
    q: &[T],
    inverse: &[T],
    partials: &mut [T],
) -> (T, T) {
    let count = if use_parallel {
        x.par_chunks_mut(CHUNK)
            .zip(r.par_chunks_mut(CHUNK))
            .zip(z.par_chunks_mut(CHUNK))
            .zip(p.par_chunks(CHUNK))
            .zip(q.par_chunks(CHUNK))
            .zip(inverse.par_chunks(CHUNK))
            .zip(partials.par_chunks_mut(PARTIAL_STRIDE))
            .for_each(|((((((x, r), z), p), q), inverse), out)| {
                update_chunk(alpha, x, r, z, p, q, inverse, out);
            });
        x.len().div_ceil(CHUNK)
    } else {
        update_chunk(alpha, x, r, z, p, q, inverse, &mut partials[..3]);
        1
    };
    let mut rho = <T as DeviceScalar>::zero();
    let mut rr = rho;
    let mut max = rho;
    for part in partials[..PARTIAL_STRIDE * count]
        .as_chunks::<PARTIAL_STRIDE>()
        .0
    {
        rho = rho + part[0];
        rr = rr + part[1];
        max = max.max(part[2]);
    }
    let norm = if rr.is_finite() && rr >= T::min_positive_value() {
        rr.sqrt()
    } else if max == <T as DeviceScalar>::zero() {
        max
    } else {
        stable_norm(r)
    };
    (rho, norm)
}

fn update_chunk<T: DeviceScalar<Real = T> + Float>(
    alpha: T,
    x: &mut [T],
    r: &mut [T],
    z: &mut [T],
    p: &[T],
    q: &[T],
    inverse: &[T],
    out: &mut [T],
) {
    let mut rho = <T as DeviceScalar>::zero();
    let mut rr = rho;
    let mut max = rho;
    for i in 0..x.len() {
        x[i] = x[i] + alpha * p[i];
        r[i] = r[i] - alpha * q[i];
        z[i] = inverse[i] * r[i];
        rho = rho + r[i] * z[i];
        rr = rr + r[i] * r[i];
        max = max.max(r[i].abs());
    }
    out[0] = rho;
    out[1] = rr;
    out[2] = max;
}

fn direction<T: DeviceScalar<Real = T> + Float>(use_parallel: bool, beta: T, p: &mut [T], z: &[T]) {
    let apply = |p: &mut [T], z: &[T]| {
        for (p, z) in p.iter_mut().zip(z) {
            *p = *z + beta * *p;
        }
    };
    if use_parallel {
        p.par_chunks_mut(CHUNK)
            .zip(z.par_chunks(CHUNK))
            .for_each(|(p, z)| apply(p, z));
    } else {
        apply(p, z);
    }
}

fn stable_norm<T: DeviceScalar<Real = T> + Float>(values: &[T]) -> T {
    let zero = <T as DeviceScalar>::zero();
    let mut scale = zero;
    for value in values {
        if value.is_nan() {
            return T::nan();
        }
        scale = scale.max(value.abs());
    }
    if !scale.is_finite() || scale == zero {
        return scale;
    }
    let sum = values
        .iter()
        .fold(zero, |a, v| a + (*v / scale) * (*v / scale));
    scale * sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_norm_handles_overflow_underflow_and_nonfinite() {
        for scale in [1e-200f64, 1e-160, 1e155] {
            let mut x = [0.0; 3];
            let mut r = [scale; 3];
            let mut z = [0.0; 3];
            let mut partials = [0.0; PARTIAL_STRIDE];
            let (rho, norm) = update(
                false,
                0.0,
                &mut x,
                &mut r,
                &mut z,
                &[0.0; 3],
                &[0.0; 3],
                &[1.0 / scale; 3],
                &mut partials,
            );
            assert!(rho.is_finite());
            assert!((norm / scale - 3.0f64.sqrt()).abs() < 1e-14);
        }
        let mut x = [0.0f32; 3];
        let mut r = [1e-22f32; 3];
        let mut z = [0.0f32; 3];
        let mut partials = [0.0f32; PARTIAL_STRIDE];
        let (_, norm) = update(
            false,
            0.0,
            &mut x,
            &mut r,
            &mut z,
            &[0.0; 3],
            &[0.0; 3],
            &[1e22; 3],
            &mut partials,
        );
        assert!((norm / 1e-22 - 3.0f32.sqrt()).abs() < 1e-6);
        assert!(stable_norm(&[f64::NAN]).is_nan());
        assert!(stable_norm(&[f64::INFINITY]).is_infinite());
        assert_eq!(stable_norm::<f64>(&[]), 0.0);
    }
}
