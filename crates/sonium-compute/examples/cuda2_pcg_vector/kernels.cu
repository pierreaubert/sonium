// Benchmark-only wrappers for v2 vector arithmetic with host scalar arguments.
extern "C" __global__ void host_vectors(unsigned n,const double* b,double* x,
    double* r,double* z,double* p,const double* q,const double* inv,
    double alpha,double* partial,int initial) {
    pcg_vectors(n,b,x,r,z,p,q,inv,alpha,partial,initial);
}
extern "C" __global__ void host_direction(unsigned n,const double* z,
    double* p,double beta) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) p[i]=z[i]+beta*p[i];
}
// Parallel partial finalization. Only the resulting three doubles return to
// host; alpha, beta, curvature and stopping decisions remain host-controlled.
extern "C" __global__ void host_reduce(unsigned blocks,const double* partial,double* output) {
    __shared__ double rho[256],rn[256],bn[256];
    unsigned t=threadIdx.x; double sum=0,rs=0,bs=0;
    for(unsigned k=t;k<blocks;k+=256) {sum+=partial[3*k];rs=fmax(rs,partial[3*k+1]);bs=fmax(bs,partial[3*k+2]);}
    rho[t]=sum;rn[t]=rs;bn[t]=bs;__syncthreads();
    for(unsigned d=128;d;d>>=1) {if(t<d){rho[t]+=rho[t+d];rn[t]=fmax(rn[t],rn[t+d]);bn[t]=fmax(bn[t],bn[t+d]);}__syncthreads();}
    rs=rn[0];bs=bn[0];__syncthreads();double rr=0,bb=0;
    for(unsigned k=t;k<blocks;k+=256) {double r=rs==0?0:partial[3*k+1]/rs,b=bs==0?0:partial[3*k+2]/bs;rr+=r*r;bb+=b*b;}
    rn[t]=rr;bn[t]=bb;__syncthreads();
    for(unsigned d=128;d;d>>=1) {if(t<d){rn[t]+=rn[t+d];bn[t]+=bn[t+d];}__syncthreads();}
    if(!t) {output[0]=rho[0];output[1]=rs*sqrt(rn[0]);output[2]=bs*sqrt(bn[0]);}
}
