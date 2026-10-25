// Materialize r=b-Ax once, retaining scaled sum-of-squares partials.
// Launch boundaries provide global ordering; no inter-block spin barriers.
struct C32 { float re, im; };
struct C64 { double re, im; };
__device__ float residual_value(float b, float ax) { return b-ax; }
__device__ double residual_value(double b, double ax) { return b-ax; }
__device__ C32 residual_value(C32 b, C32 ax) { return {b.re-ax.re,b.im-ax.im}; }
__device__ C64 residual_value(C64 b, C64 ax) { return {b.re-ax.re,b.im-ax.im}; }
__device__ double magnitude(float x) { return fabs((double)x); }
__device__ double magnitude(double x) { return fabs(x); }
__device__ double magnitude(C32 x) { return hypot((double)x.re,(double)x.im); }
__device__ double magnitude(C64 x) { return hypot(x.re,x.im); }

__device__ void merge_pair(double &scale, double &sum, double other_scale, double other_sum) {
    if (isnan(scale) || isnan(other_scale)) { scale=nan(""); sum=1.0; return; }
    if (isinf(scale)) { sum=1.0; return; }
    if (isinf(other_scale)) { scale=other_scale; sum=1.0; return; }
    if (other_scale == 0.0) return;
    if (scale < other_scale) {
        const double ratio=scale/other_scale;
        sum=other_sum+sum*ratio*ratio; scale=other_scale;
    } else {
        const double ratio=other_scale/scale;
        sum+=other_sum*ratio*ratio;
    }
}

__device__ void reduce_pair(double &scale, double &sum, double *shared) {
    const unsigned t=threadIdx.x;
    shared[t]=scale; shared[t+256]=sum;
    __syncthreads();
    for (unsigned stride=128; stride; stride>>=1) {
        if (t < stride) merge_pair(shared[t],shared[t+256],shared[t+stride],shared[t+stride+256]);
        __syncthreads();
    }
    scale=shared[0]; sum=shared[256];
}

template<typename T>
__device__ void residual_norm(const T *b,T *ax,unsigned long long n,double *partial,double *norm,double *shared) {
    double scale=0.0,sum=0.0;
    for (unsigned long long i=(unsigned long long)blockIdx.x*256+threadIdx.x;
         i<n;i+=(unsigned long long)gridDim.x*256) {
        const T residual=residual_value(b[i],ax[i]);
        ax[i]=residual;
        merge_pair(scale,sum,magnitude(residual),1.0);
    }
    reduce_pair(scale,sum,shared);
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) norm[0]=scale==0.0 ? 0.0 : scale*sqrt(sum);
        else { partial[2*blockIdx.x]=scale; partial[2*blockIdx.x+1]=sum; }
    }
}

#define ENTRY(TYPE,SUFFIX) \
extern "C" __global__ void sonium_residual_norm_##SUFFIX(const TYPE *b,TYPE *ax,unsigned long long n,double *partial,double *norm) { \
    __shared__ double shared[512]; residual_norm(b,ax,n,partial,norm,shared); \
}
ENTRY(float,f32)
ENTRY(double,f64)
ENTRY(C32,c32)
ENTRY(C64,c64)
extern "C" __global__ void sonium_residual_norm_finish(const double *partial,unsigned groups,double *norm) {
    __shared__ double shared[512];
    double scale=0.0,sum=0.0;
    for (unsigned i=threadIdx.x;i<groups;i+=256) merge_pair(scale,sum,partial[2*i],partial[2*i+1]);
    reduce_pair(scale,sum,shared);
    if (threadIdx.x == 0) norm[0]=scale==0.0 ? 0.0 : scale*sqrt(sum);
}
