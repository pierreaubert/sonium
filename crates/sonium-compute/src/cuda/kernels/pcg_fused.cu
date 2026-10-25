// Real Jacobi PCG: stream-ordered phases, no inter-block synchronization.
#define THREADS 256
// Control ABI shared with krylov_control.cu. Only scalar phases mutate it.
__device__ void pcg_fail(int* c, int status, int stage) {
    if (c[0] == 0) { c[0] = status; c[2] = c[1]; c[3] = stage; }
}
template<class T> __device__ void pcg_vectors(
    unsigned n, const T* b, T* x, T* r, T* z, T* p, const T* q,
    const T* inverse, const double* s, const int* c, double* partial, int initial) {
    if (c[0] != 0) return;
    __shared__ double rho[THREADS], rn[THREADS], bn[THREADS];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    double v = 0, w = 0, bi = 0;
    if (i < n) {
        T ri;
        if (initial) { ri = b[i] - q[i]; bi = (double)b[i]; }
        else { T a = (T)s[1]; x[i] += a * p[i]; ri = r[i] - a * q[i]; }
        T zi = inverse[i] * ri;
        r[i] = ri; z[i] = zi;
        if (initial) p[i] = zi;
        v = (double)ri * (double)zi; w = fabs((double)ri);
        if (!isfinite((double)x[i]) || !isfinite((double)ri) || !isfinite((double)zi)) v = __longlong_as_double(0x7ff8000000000000LL);
    }
    rho[t] = v; rn[t] = w; bn[t] = fabs(bi); __syncthreads();
    // First reduce maxima, then accumulate scaled squares. This avoids both
    // overflow from r*r and expensive repeated hypot calls in every tree node.
    for (unsigned d = THREADS / 2; d; d >>= 1) {
        if (t < d) { rho[t] += rho[t+d]; rn[t] = fmax(rn[t],rn[t+d]); bn[t] = fmax(bn[t],bn[t+d]); }
        __syncthreads();
    }
    double rs=rn[0], bs=bn[0]; __syncthreads();
    double rw=rs==0 ? 0 : w/rs, bw=bs==0 ? 0 : bi/bs;
    rn[t]=rw*rw; bn[t]=bw*bw; __syncthreads();
    for (unsigned d = THREADS / 2; d; d >>= 1) {
        if(t<d) { rn[t]+=rn[t+d]; bn[t]+=bn[t+d]; } __syncthreads();
    }
    if (!t) { partial[3*blockIdx.x] = rho[0]; partial[3*blockIdx.x+1] = rs*sqrt(rn[0]); partial[3*blockIdx.x+2] = bs*sqrt(bn[0]); }
}
template<class T> __device__ void pcg_dot(unsigned n, const T* p, const T* q, const int* c, double* partial) {
    if (c[0] != 0) return;
    __shared__ double sum[THREADS]; unsigned t=threadIdx.x, i=blockIdx.x*blockDim.x+t;
    sum[t] = i<n ? (double)p[i]*(double)q[i] : 0; __syncthreads();
    for (unsigned d=THREADS/2; d; d>>=1) { if(t<d) sum[t]+=sum[t+d]; __syncthreads(); }
    if(!t) partial[3*blockIdx.x] = sum[0];
}
template<class T> __device__ void pcg_direction(unsigned n, const T* z, T* p, const double* s, const int* c) {
    if (c[0] != 0) return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) p[i]=z[i]+(T)s[2]*p[i];
}
// Unscaled squaring is confined to dot products. Norms use scaled reductions to avoid
// overflow/underflow in representable Euclidean norms. Dot overflow terminates.
__device__ void pcg_finalize(unsigned blocks, const double* partial, double* s,
                             int* c, double tolerance, int maximum, int phase, double scalar_max) {
    if(c[0] != 0) return;
    double rho=0, norm=0, bnorm=0;
    double rs=0, bs=0;
    for(unsigned k=0;k<blocks;k++) { rho+=partial[3*k]; if(phase!=1) { rs=fmax(rs,partial[3*k+1]); bs=fmax(bs,partial[3*k+2]); } }
    if(phase!=1) {
        for(unsigned k=0;k<blocks;k++) { double r=rs==0?0:partial[3*k+1]/rs, b=bs==0?0:partial[3*k+2]/bs; norm+=r*r; bnorm+=b*b; }
        norm=rs*sqrt(norm); bnorm=bs*sqrt(bnorm);
    }
    if(phase==1) {
        if(!isfinite(rho)||!isfinite(s[0])) { pcg_fail(c,3,1); return; }
        if(rho<=0 || s[0]<=0) { pcg_fail(c,2,1); return; }
        double alpha=s[0]/rho;
        if(!isfinite(alpha)||fabs(alpha)>scalar_max) { pcg_fail(c,3,1); return; }
        s[1]=alpha; return;
    }
    if(phase==0) { s[4]=bnorm; s[5]=tolerance*(bnorm==0 ? 1 : bnorm); }
    else c[1]++;
    s[3]=norm;
    if(!isfinite(rho)||!isfinite(norm)||!isfinite(s[5])) { pcg_fail(c,3,phase==0?0:2); return; }
    if(norm<=s[5]) { c[0]=1; return; }
    if(c[1]>=maximum) { c[0]=4; return; }
    if(rho<=0) { pcg_fail(c,2,phase==0?0:2); return; }
    if(phase==2) {
        if(!isfinite(s[0])||s[0]<=0) { pcg_fail(c,2,2); return; }
        double beta=rho/s[0];
        if(!isfinite(beta)||fabs(beta)>scalar_max) { pcg_fail(c,3,2); return; }
        s[2]=beta;
    }
    s[0]=rho;
}
#define WRAP(T,S) \
extern "C" __global__ void pcg_vectors_##S(unsigned n,const T* b,T* x,T* r,T* z,T* p,const T* q,const T* inv,const double* s,const int* c,double* part,int initial) { pcg_vectors(n,b,x,r,z,p,q,inv,s,c,part,initial); } \
extern "C" __global__ void pcg_dot_##S(unsigned n,const T* p,const T* q,const int* c,double* part) { pcg_dot(n,p,q,c,part); } \
extern "C" __global__ void pcg_direction_##S(unsigned n,const T* z,T* p,const double* s,const int* c) { pcg_direction(n,z,p,s,c); }
WRAP(float,f32)
WRAP(double,f64)
extern "C" __global__ void pcg_finalize_kernel(unsigned blocks,const double* part,double* s,int* c,double tolerance,int maximum,int phase,double scalar_max) { pcg_finalize(blocks,part,s,c,tolerance,maximum,phase,scalar_max); }
