// Each thread owns one target row and four adjacent RHS columns. The small
// register tile reuses coefficients without a shared-memory race or atomics.
struct Z { double re, im; };
#ifdef COEFFICIENT_F32
struct Coefficient { float re, im; };
#else
using Coefficient = Z;
#endif
__device__ Z load_coefficient(Coefficient a) { return {a.re, a.im}; }
__device__ Z mul(Z a, Z b) {
  return {a.re*b.re-a.im*b.im, a.re*b.im+a.im*b.re};
}
constexpr unsigned int RHS_TILE=4;
extern "C" __global__ void mlfmm_dense_rows(
    const unsigned long long* offsets, const unsigned long long* tasks,
    const unsigned int* indices, const Coefficient* coefficients,
    const Z* input, Z* output, unsigned long long input_rows,
    unsigned long long output_rows, unsigned long long rhs,
    unsigned int conjugate) {
  unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  unsigned long long tiles=rhs/RHS_TILE+(rhs%RHS_TILE!=0);
  if(q>=output_rows*tiles) return;
  unsigned long long row=q%output_rows,first=(q/output_rows)*RHS_TILE;
  Z result[RHS_TILE];
  #pragma unroll
  for(unsigned int r=0;r<RHS_TILE;++r)
    result[r]=first+r<rhs?output[(first+r)*output_rows+row]:Z{0.,0.};
  for(unsigned long long t=offsets[row];t<offsets[row+1];++t) {
    const unsigned long long* task=tasks+4*t;
    Z dot[RHS_TILE]={{0.,0.},{0.,0.},{0.,0.},{0.,0.}};
    for(unsigned long long j=0;j<task[2];++j) {
      Z a=load_coefficient(coefficients[task[0]+j*task[3]]);
      if(conjugate) a.im=-a.im;
      unsigned int index=indices[task[1]+j];
      #pragma unroll
      for(unsigned int r=0;r<RHS_TILE;++r) {
        if(first+r<rhs) {
          Z z=mul(a,input[(first+r)*input_rows+index]);
          dot[r].re+=z.re; dot[r].im+=z.im;
        }
      }
    }
    #pragma unroll
    for(unsigned int r=0;r<RHS_TILE;++r) {
      result[r].re+=dot[r].re; result[r].im+=dot[r].im;
    }
  }
  #pragma unroll
  for(unsigned int r=0;r<RHS_TILE;++r)
    if(first+r<rhs) output[(first+r)*output_rows+row]=result[r];
}
extern "C" __global__ void mlfmm_translation_rows(
    const unsigned long long* offsets, const unsigned long long* edges,
    const Coefficient* coefficients, const Z* input, Z* output,
    unsigned long long input_rows, unsigned long long rows,
    unsigned long long source_points, unsigned long long target_points,
    unsigned long long rhs, unsigned int conjugate) {
  unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  unsigned long long points=source_points<target_points?source_points:target_points;
  unsigned long long tiles=rhs/RHS_TILE+(rhs%RHS_TILE!=0);
  if(q>=rows*tiles) return;
  unsigned long long row=q%rows,first=(q/rows)*RHS_TILE,cluster=row/target_points,point=row%target_points;
  if(point>=points) return;
  Z sum[RHS_TILE];
  #pragma unroll
  for(unsigned int r=0;r<RHS_TILE;++r)
    sum[r]=first+r<rhs?output[(first+r)*rows+row]:Z{0.,0.};
  for(unsigned long long edge=offsets[cluster];edge<offsets[cluster+1];++edge) {
    Z a=load_coefficient(coefficients[edges[2*edge+1]*points+point]);
    if(conjugate) a.im=-a.im;
    unsigned long long source=edges[2*edge]*source_points+point;
    #pragma unroll
    for(unsigned int r=0;r<RHS_TILE;++r) {
      if(first+r<rhs) {
        Z value=mul(a,input[(first+r)*input_rows+source]);
        sum[r].re+=value.re; sum[r].im+=value.im;
      }
    }
  }
  #pragma unroll
  for(unsigned int r=0;r<RHS_TILE;++r)
    if(first+r<rhs) output[(first+r)*rows+row]=sum[r];
}
