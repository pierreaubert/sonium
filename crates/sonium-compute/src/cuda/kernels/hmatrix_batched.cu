// Complex64 H-matrix arenas: each thread owns one rank/RHS or output row/RHS.
struct Z { double re,im; };
__device__ Z product(Z a,Z b){return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};}
extern "C" __global__ void hmatrix_project(const unsigned long long* tasks,const Z* coefficients,const int* indices,const Z* input,Z* projection,
    unsigned long long n,unsigned long long rank,unsigned long long rhs,unsigned int conjugate){
    unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=rank*rhs)return;
    unsigned long long r=q%rank,column=q/rank;const unsigned long long* t=tasks+4*r;Z sum={0.,0.};
    for(unsigned long long j=0;j<t[2];++j){Z a=coefficients[t[0]+j*t[3]];if(conjugate)a.im=-a.im;Z z=product(a,input[column*n+indices[t[1]+j]]);sum.re+=z.re;sum.im+=z.im;}
    projection[q]=sum;
}
extern "C" __global__ void hmatrix_combine(const unsigned long long* dense_offsets,const unsigned long long* dense,const unsigned long long* low_offsets,const unsigned long long* low,
    const Z* coefficients,const int* indices,const Z* input,const Z* projection,Z* output,unsigned long long n,unsigned long long rank,unsigned long long rhs,unsigned int conjugate){
    unsigned long long q=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;if(q>=n*rhs)return;
    unsigned long long row=q%n,column=q/n;Z sum={0.,0.};
    for(unsigned long long entry=dense_offsets[row];entry<dense_offsets[row+1];++entry){const unsigned long long* t=dense+4*entry;Z dot={0.,0.};
        for(unsigned long long j=0;j<t[2];++j){Z a=coefficients[t[0]+j*t[3]];if(conjugate)a.im=-a.im;Z z=product(a,input[column*n+indices[t[1]+j]]);dot.re+=z.re;dot.im+=z.im;}
        sum.re+=dot.re;sum.im+=dot.im;}
    for(unsigned long long entry=low_offsets[row];entry<low_offsets[row+1];++entry){const unsigned long long* t=low+3*entry;Z dot={0.,0.};
        for(unsigned long long j=0;j<t[2];++j){Z a=coefficients[t[0]+j];if(conjugate)a.im=-a.im;Z z=product(a,projection[column*rank+t[1]+j]);dot.re+=z.re;dot.im+=z.im;}
        sum.re+=dot.re;sum.im+=dot.im;}
    output[q]=sum;
}
