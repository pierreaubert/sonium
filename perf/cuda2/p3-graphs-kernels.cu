// Prepared f64/c64 CGS2 Arnoldi kernels. No cross-block synchronization.
struct C { double re, im; };
__device__ C c(double re=0, double im=0) { return {re,im}; }
__device__ C add(C a,C b) { return c(a.re+b.re,a.im+b.im); }
__device__ C sub(C a,C b) { return c(a.re-b.re,a.im-b.im); }
__device__ C mul(C a,C b) { return c(a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re); }
__device__ C conjv(C a) { return c(a.re,-a.im); }
__device__ C scale(C a,double s) { return c(a.re*s,a.im*s); }
__device__ double mag(C a) { return hypot(a.re,a.im); }
__device__ bool finite(C a) { return isfinite(a.re)&&isfinite(a.im); }
// Evaluate (a*b+c*d)/denominator * 2^(-denominator_exponent) without
// overflowing intermediate products/sums or discarding a tiny output component.
__device__ double divide_component(double a,double b,double c,double d,
                                   double denominator,int denominator_exponent) {
    int ae=0,be=0,ce=0,de=0;
    double am=frexp(a,&ae),bm=frexp(b,&be),cm=frexp(c,&ce),dm=frexp(d,&de);
    bool first=a!=0&&b!=0,second=c!=0&&d!=0;
    if(!first&&!second) return 0;
    int first_exponent=ae+be,second_exponent=ce+de;
    int exponent=first ? first_exponent : second_exponent;
    if(second&&second_exponent>exponent) exponent=second_exponent;
    double sum=(first?scalbn(am*bm,first_exponent-exponent):0)
              +(second?scalbn(cm*dm,second_exponent-exponent):0);
    return scalbn(sum/denominator,exponent-denominator_exponent);
}
__device__ C divide(C a,C b) {
    // Normalize the denominator, then rescale each output component separately.
    // Scaling the entire numerator would erase a representable tiny component
    // when its real/imaginary magnitudes span the double exponent range.
    if(!finite(a)||!finite(b)) return c(__longlong_as_double(0x7ff8000000000000LL));
    double m=fmax(fabs(b.re),fabs(b.im)); int exponent=0;
    frexp(m,&exponent);
    C bs=c(scalbn(b.re,-exponent),scalbn(b.im,-exponent));
    double denominator=bs.re*bs.re+bs.im*bs.im;
    return c(divide_component(a.re,bs.re,a.im,bs.im,denominator,exponent),
             divide_component(a.im,bs.re,-a.re,bs.im,denominator,exponent));
}
template<typename T> __device__ C get(const T* a,unsigned long long i);
template<> __device__ C get<double>(const double* a,unsigned long long i) { return c(a[i]); }
template<> __device__ C get<C>(const C* a,unsigned long long i) { return a[i]; }
template<typename T> __device__ void put(T* a,unsigned long long i,C x);
template<> __device__ void put<double>(double* a,unsigned long long i,C x) { a[i]=x.re; }
template<> __device__ void put<C>(C* a,unsigned long long i,C x) { a[i]=x; }
__device__ void fail(int* control,int* cycle,int status,int stage) {
    if(control[0]!=0) return;
    control[0]=status; control[2]=control[1]; control[3]=stage;
    cycle[0]=status; cycle[1]=control[1];
}
template<typename T> __device__ void reset(unsigned n,T* x,int* control,int* cycle,int zero) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i==0) { control[0]=0; control[1]=0; control[2]=-1; control[3]=-1; cycle[0]=0; cycle[1]=0; }
    if(zero&&i<n) put(x,i,c());
}
template<typename T> __device__ void residual(unsigned n,const T* b,T* w) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) put(w,i,sub(get(b,i),get(w,i)));
}
template<typename T> __device__ void norm(unsigned n,const T* x,double* result,unsigned slot) {
    // One CTA owns the complete reduction. max-then-scaled sum prevents
    // overflow/underflow from squaring an otherwise representable norm.
    __shared__ double s[256];
    double m=0; bool bad=false;
    for(unsigned i=threadIdx.x;i<n;i+=256) {
        C v=get(x,i); bad=bad||!finite(v); m=fmax(m,mag(v));
    }
    s[threadIdx.x]=bad?__longlong_as_double(0x7ff0000000000000LL):m; __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) { if(threadIdx.x<stride) s[threadIdx.x]=fmax(s[threadIdx.x],s[threadIdx.x+stride]); __syncthreads(); }
    m=s[0];
    // Every warp must consume the shared maximum before scratch is reused.
    __syncthreads();
    if(!isfinite(m)||m==0) { if(threadIdx.x==0) result[slot]=m; return; }
    double sum=0;
    for(unsigned i=threadIdx.x;i<n;i+=256) { C v=get(x,i); double re=v.re/m,im=v.im/m; sum+=re*re+im*im; }
    s[threadIdx.x]=sum; __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) { if(threadIdx.x<stride) s[threadIdx.x]+=s[threadIdx.x+stride]; __syncthreads(); }
    if(threadIdx.x==0) result[slot]=m*sqrt(s[0]);
}
template<typename T> __device__ void observe(const double* norms,T* g,int* control,int* cycle,double tol,int budget,int initial) {
    if(control[0]!=0) return;
    double scale=norms[0]==0?1:norms[0], beta=norms[1], relative=beta/scale;
    if(!isfinite(scale)||!isfinite(beta)||!isfinite(relative)) { fail(control,cycle,3,1); return; }
    if(beta==0||(tol>0&&relative<=tol)) { control[0]=1; return; }
    if(control[1]>=budget) { control[0]=4; return; }
    // An invariant subspace with an uncertified residual is a true breakdown.
    if(!initial&&cycle[0]==5) { fail(control,cycle,2,4); return; }
    cycle[0]=0; cycle[1]=control[1]; put(g,0,c(beta));
}
template<typename T> __device__ void initialize(unsigned n,const T* w,T* v,T* basis,const double* norms,const int* control,unsigned* index) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i==0) *index=0;
    if(control[0]==0&&i<n) { C raw=get(w,i); C value=c(raw.re/norms[1],raw.im/norms[1]); put(v,i,value); put(basis,i,value); }
}
template<typename T> __device__ void project(unsigned n,unsigned j,unsigned ld,const T* basis,const T* w,T* coefficients,T* h,const int* control,const int* cycle,int pass) {
    if(control[0]!=0||cycle[0]!=0) return;
    __shared__ C sums[256]; unsigned k=blockIdx.x; C sum=c();
    for(unsigned i=threadIdx.x;i<n;i+=256) sum=add(sum,mul(conjv(get(basis,(unsigned long long)k*n+i)),get(w,i)));
    sums[threadIdx.x]=sum; __syncthreads();
    for(unsigned stride=128;stride;stride>>=1) { if(threadIdx.x<stride) sums[threadIdx.x]=add(sums[threadIdx.x],sums[threadIdx.x+stride]); __syncthreads(); }
    if(threadIdx.x==0) {
        put(coefficients,k,sums[0]); unsigned index=j*ld+k;
        put(h,index,pass?add(get(h,index),sums[0]):sums[0]);
    }
}
template<typename T> __device__ void update(unsigned n,unsigned j,const T* basis,const T* coefficients,T* w,const T* z,T* saved_z,const int* control,const int* cycle,int pass) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(control[0]!=0||cycle[0]!=0||i>=n) return;
    C value=get(w,i);
    for(unsigned k=0;k<=j;k++) value=sub(value,mul(get(coefficients,k),get(basis,(unsigned long long)k*n+i)));
    put(w,i,value);
    if(!pass) put(saved_z,(unsigned long long)j*n+i,get(z,i));
}
template<typename T> __device__ void rotate(unsigned j,unsigned ld,T* h,double* cs,T* sn,T* g,const double* norms,int* control,int* cycle,double tol,int budget) {
    if(control[0]!=0||cycle[0]!=0) return;
    double next=norms[1];
    if(!isfinite(next)) { fail(control,cycle,3,2); return; }
    put(h,j*ld+j+1,c(next));
    for(unsigned k=0;k<=j+1;k++) if(!finite(get(h,j*ld+k))) { fail(control,cycle,3,2); return; }
    for(unsigned k=0;k<j;k++) {
        C a=get(h,j*ld+k),b=get(h,j*ld+k+1),s=get(sn,k);
        put(h,j*ld+k,add(scale(a,cs[k]),mul(s,b)));
        put(h,j*ld+k+1,add(scale(b,cs[k]),scale(mul(conjv(s),a),-1)));
    }
    C a=get(h,j*ld+j), b=get(h,j*ld+j+1); double am=mag(a),bm=mag(b),length=hypot(am,bm); C s,r;
    if(length==0) { fail(control,cycle,2,3); return; }
    if(!isfinite(length)) { fail(control,cycle,3,3); return; }
    if(am==0) { cs[j]=0; s=c(b.re/bm,-b.im/bm); r=c(bm); }
    else { C phase=c(a.re/am,a.im/am); cs[j]=am/length; s=mul(phase,c(b.re/length,-b.im/length)); r=scale(phase,length); }
    put(sn,j,s); put(h,j*ld+j,r); put(h,j*ld+j+1,c());
    C old=get(g,j); put(g,j,scale(old,cs[j])); put(g,j+1,scale(mul(conjv(s),old),-1));
    if(!finite(get(g,j+1))) { fail(control,cycle,3,3); return; }
    control[1]++; cycle[1]=control[1];
    double rhs_scale=norms[0]==0?1:norms[0];
    if(next==0) cycle[0]=5; // Keep happy breakdown provisional until certification.
    else if(mag(get(g,j+1))/rhs_scale<=tol||control[1]>=budget) cycle[0]=1;
}
template<typename T> __device__ void normalize(unsigned n,unsigned j,const T* w,T* v,T* basis,const double* norms,const int* control,const int* cycle) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(control[0]==0&&cycle[0]==0&&i<n) { C raw=get(w,i); C value=c(raw.re/norms[1],raw.im/norms[1]); put(v,i,value); put(basis,(unsigned long long)(j+1)*n+i,value); }
}
template<typename T> __device__ void backsolve(unsigned active,unsigned ld,const T* h,const T* g,T* y,int* control,int* cycle) {
    if(control[0]!=0) return;
    for(int k=(int)active-1;k>=0;k--) {
        C rhs=get(g,k),diag=get(h,k*ld+k);
        for(unsigned i=k+1;i<active;i++) rhs=sub(rhs,mul(get(h,i*ld+k),get(y,i)));
        if(mag(diag)==0) { fail(control,cycle,2,4); return; }
        C value=divide(rhs,diag);
        if(!finite(value)) { fail(control,cycle,3,4); return; }
        put(y,k,value);
    }
}
template<typename T> __device__ void combine(unsigned n,unsigned active,const T* saved_z,const T* y,T* x,const int* control) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(control[0]!=0||i>=n) return;
    C value=get(x,i);
    for(unsigned k=0;k<active;k++) value=add(value,mul(get(saved_z,(unsigned long long)k*n+i),get(y,k)));
    put(x,i,value);
}
#define EXPORT(T,S) \
extern "C" __global__ void gmres_reset_##S(unsigned n,T* x,int* control,int* cycle,int zero) { reset(n,x,control,cycle,zero); } \
extern "C" __global__ void gmres_residual_##S(unsigned n,const T* b,T* w) { residual(n,b,w); } \
extern "C" __global__ void gmres_norm_##S(unsigned n,const T* x,double* r,unsigned slot) { norm(n,x,r,slot); } \
extern "C" __global__ void gmres_observe_##S(const double* norms,T* g,int* control,int* cycle,double tol,int budget,int initial) { if(threadIdx.x==0) observe(norms,g,control,cycle,tol,budget,initial); } \
extern "C" __global__ void gmres_initialize_##S(unsigned n,const T* w,T* v,T* basis,const double* norms,const int* control,unsigned* index) { initialize(n,w,v,basis,norms,control,index); } \
extern "C" __global__ void gmres_project_##S(unsigned n,unsigned j,unsigned ld,const T* basis,const T* w,T* coefficients,T* h,const int* control,const int* cycle,int pass) { project(n,j,ld,basis,w,coefficients,h,control,cycle,pass); } \
extern "C" __global__ void gmres_update_##S(unsigned n,unsigned j,const T* basis,const T* coefficients,T* w,const T* z,T* saved_z,const int* control,const int* cycle,int pass) { update(n,j,basis,coefficients,w,z,saved_z,control,cycle,pass); } \
extern "C" __global__ void gmres_rotate_##S(unsigned j,unsigned ld,T* h,double* cs,T* sn,T* g,const double* norms,int* control,int* cycle,double tol,int budget) { if(threadIdx.x==0) rotate(j,ld,h,cs,sn,g,norms,control,cycle,tol,budget); } \
extern "C" __global__ void gmres_normalize_##S(unsigned n,unsigned j,const T* w,T* v,T* basis,const double* norms,const int* control,const int* cycle) { normalize(n,j,w,v,basis,norms,control,cycle); } \
extern "C" __global__ void gmres_backsolve_##S(unsigned active,unsigned ld,const T* h,const T* g,T* y,int* control,int* cycle) { if(threadIdx.x==0) backsolve(active,ld,h,g,y,control,cycle); } \
extern "C" __global__ void gmres_combine_##S(unsigned n,unsigned active,const T* z,const T* y,T* x,const int* control) { combine(n,active,z,y,x,control); }
EXPORT(double,f64)
EXPORT(C,c64)

// A sentinel selects the private device index for the fixed-capacity graph.
// Static per-index and uncaptured submissions use the same arithmetic wrappers.
__device__ unsigned active_index(unsigned baked,const unsigned* index) {
    return baked==0xffffffffu?*index:baked;
}
extern "C" __global__ void gmres_advance_index(unsigned* index,const int* control,const int* cycle,unsigned capacity) {
    if(threadIdx.x==0&&control[0]==0&&cycle[0]==0&&*index<capacity) ++*index;
}
#define EXPORT_INDEXED(T,S) \
extern "C" __global__ void gmres_project_indexed_##S(unsigned n,unsigned baked,unsigned ld,const T* basis,const T* w,T* coefficients,T* h,const int* control,const int* cycle,int pass,const unsigned* index,unsigned capacity) { \
    unsigned j=active_index(baked,index); \
    if(j>=capacity||blockIdx.x>j) return; \
    project(n,j,ld,basis,w,coefficients,h,control,cycle,pass); } \
extern "C" __global__ void gmres_update_indexed_##S(unsigned n,unsigned baked,const T* basis,const T* coefficients,T* w,const T* z,T* saved_z,const int* control,const int* cycle,int pass,const unsigned* index,unsigned capacity) { \
    unsigned j=active_index(baked,index); if(j>=capacity) return; \
    update(n,j,basis,coefficients,w,z,saved_z,control,cycle,pass); } \
extern "C" __global__ void gmres_rotate_indexed_##S(unsigned baked,unsigned ld,T* h,double* cs,T* sn,T* g,const double* norms,int* control,int* cycle,double tol,int budget,const unsigned* index,unsigned capacity) { \
    if(threadIdx.x!=0) return; unsigned j=active_index(baked,index); \
    if(j>=capacity) { fail(control,cycle,2,7); return; } \
    rotate(j,ld,h,cs,sn,g,norms,control,cycle,tol,budget); } \
extern "C" __global__ void gmres_normalize_indexed_##S(unsigned n,unsigned baked,const T* w,T* v,T* basis,const double* norms,const int* control,const int* cycle,const unsigned* index,unsigned capacity) { \
    unsigned j=active_index(baked,index); if(j>=capacity) return; \
    normalize(n,j,w,v,basis,norms,control,cycle); }
EXPORT_INDEXED(double,f64)
EXPORT_INDEXED(C,c64)
