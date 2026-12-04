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
// Widen each value before address arithmetic, including products of u32 words.
__device__ unsigned long long metadata(const void* data, unsigned long long i, unsigned int narrow) {
  return narrow ? static_cast<const unsigned int*>(data)[i] :
                  static_cast<const unsigned long long*>(data)[i];
}
extern "C" __global__ void mlfmm_dense_rows(
    const void* offsets, const void* tasks, unsigned int narrow,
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
  for(unsigned long long t=metadata(offsets,row,narrow), end=metadata(offsets,row+1,narrow);t<end;++t) {
    unsigned long long coefficient=metadata(tasks,4*t,narrow), index_start=metadata(tasks,4*t+1,narrow);
    unsigned long long count=metadata(tasks,4*t+2,narrow), stride=metadata(tasks,4*t+3,narrow);
    Z dot[RHS_TILE]={{0.,0.},{0.,0.},{0.,0.},{0.,0.}};
    for(unsigned long long j=0;j<count;++j) {
      Z a=load_coefficient(coefficients[coefficient+j*stride]);
      if(conjugate) a.im=-a.im;
      unsigned int index=indices[index_start+j];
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
    const void* offsets, const void* edges, unsigned int narrow,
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
  for(unsigned long long edge=metadata(offsets,cluster,narrow), end=metadata(offsets,cluster+1,narrow);edge<end;++edge) {
    Z a=load_coefficient(coefficients[metadata(edges,2*edge+1,narrow)*points+point]);
    if(conjugate) a.im=-a.im;
    unsigned long long source=metadata(edges,2*edge,narrow)*source_points+point;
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
