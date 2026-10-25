// CUDA2 control ABI: [status, completed iterations, first failure iteration, stage].
// Only one thread mutates this record, in stream order. Terminal states are frozen.

template <typename T>
__device__ void check_norm(const T* norms, unsigned index, int* control,
                          double tolerance, int maximum, int complete, int stage) {
    if (control[0] != 0) return;
    if (control[1] < 0 || control[1] > maximum) {
        control[0] = 2;
        control[2] = control[1];
        control[3] = stage;
        return;
    }
    // A completed iteration may not exceed the caller's iteration budget.
    if (complete && control[1] < maximum) ++control[1];
    const double norm = (double)norms[index];
    if (!isfinite(norm) || norm < 0.0) {
        control[0] = isfinite(norm) ? 2 : 3;
        control[2] = control[1];
        control[3] = stage;
    } else if (norm <= tolerance) {
        control[0] = 1;
    } else if (control[1] >= maximum) {
        control[0] = 4;
    }
}

extern "C" __global__ void sonium_krylov_check_norm_f32(
    const float* norms, unsigned index, int* control, double tolerance,
    int maximum, int complete, int stage) {
    check_norm(norms, index, control, tolerance, maximum, complete, stage);
}

extern "C" __global__ void sonium_krylov_check_norm_f64(
    const double* norms, unsigned index, int* control, double tolerance,
    int maximum, int complete, int stage) {
    check_norm(norms, index, control, tolerance, maximum, complete, stage);
}
