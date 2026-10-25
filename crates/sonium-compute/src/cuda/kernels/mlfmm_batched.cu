// Target-owned Complex64 hierarchy stages. Each thread owns one output/RHS.
struct Z { double re, im; };
__device__ Z mul(Z a, Z b) {
  return {a.re*b.re-a.im*b.im, a.re*b.im+a.im*b.re};
}
extern "C" __global__ void mlfmm_dense_rows(
    const unsigned long long* offsets, const unsigned long long* tasks,
    const unsigned int* indices, const Z* coefficients,
    const Z* input, Z* output, unsigned long long input_rows,
    unsigned long long output_rows, unsigned long long rhs,
    unsigned int conjugate) {
  unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(q>=output_rows*rhs) return;
  unsigned long long row=q%output_rows, column=q/output_rows;
  Z result=output[q];
  for(unsigned long long t=offsets[row];t<offsets[row+1];++t) {
    const unsigned long long* task=tasks+4*t;
    Z dot={0.,0.};
    for(unsigned long long j=0;j<task[2];++j) {
      Z a=coefficients[task[0]+j*task[3]];
      if(conjugate) a.im=-a.im;
      Z z=mul(a,input[column*input_rows+indices[task[1]+j]]);
      dot.re+=z.re; dot.im+=z.im;
    }
    result.re+=dot.re; result.im+=dot.im;
  }
  output[q]=result;
}
extern "C" __global__ void mlfmm_translation_rows(
    const unsigned long long* offsets, const unsigned long long* edges,
    const Z* coefficients, const Z* input, Z* output,
    unsigned long long clusters, unsigned long long points,
    unsigned long long rhs, unsigned int conjugate) {
  unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  unsigned long long rows=clusters*points;
  if(q>=rows*rhs) return;
  unsigned long long row=q%rows,column=q/rows,cluster=row/points,point=row%points;
  Z sum=output[q];
  for(unsigned long long edge=offsets[cluster];edge<offsets[cluster+1];++edge) {
    Z a=coefficients[edges[2*edge+1]*points+point];
    if(conjugate) a.im=-a.im;
    Z value=mul(a,input[column*rows+edges[2*edge]*points+point]);
    sum.re+=value.re; sum.im+=value.im;
  }
  output[q]=sum;
}
