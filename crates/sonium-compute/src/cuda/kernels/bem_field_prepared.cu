// Appended to bem_kernels.cu after Complex64/cmul_f64 helpers.
// One receiver owns its pressure and requested derivatives. Source samples and
// resident traces are staged once per block, with barriers reached by all lanes.
extern "C" __global__ void sonium_bem_field_prepared_c64(
    const double* samples, const double* points,
    const Complex64* pressure, const Complex64* velocity,
    const unsigned int* offsets, const unsigned int* indices,
    const Complex64* correction, Complex64* output,
    unsigned long long n_sources, unsigned long long n_points,
    double k, double pressure_factor, double tau, unsigned int channels
) {
    const unsigned int lane = threadIdx.x;
    const unsigned long long row = (unsigned long long)blockIdx.x*blockDim.x+lane;
    // 128 source samples are reused by 128 receivers; 11 KiB shared storage.
    __shared__ double geometry[128][7];
    __shared__ Complex64 pp[128], vv[128];
    const bool active = row < n_points;
    const unsigned long long replacement_begin=active ? offsets[row] : 0;
    const unsigned long long replacement_end=active ? offsets[row+1] : 0;
    unsigned long long replacement_cursor=replacement_begin;
    double x[3] = {0.,0.,0.};
    if (active) for (int a=0;a<3;++a) x[a]=points[3*row+a];
    Complex64 sums[4] = {{0.,0.},{0.,0.},{0.,0.},{0.,0.}};
    const Complex64 iw = {0.,pressure_factor};
    const unsigned long long count=7*n_sources;
    for (unsigned long long first=0;first<count;first+=blockDim.x) {
        const unsigned long long sample=first+lane;
        if(sample<count) {
            for(int a=0;a<7;++a) geometry[lane][a]=samples[7*sample+a];
            pp[lane]=pressure[sample/7]; vv[lane]=velocity[sample/7];
        }
        __syncthreads();
        if(active) {
            const unsigned int tile=(unsigned int)((count-first)<blockDim.x ? count-first : blockDim.x);
            for(unsigned int q=0;q<tile;++q) {
                const unsigned long long source=(first+q)/7;
                // Ordered CSR merge skips the complete base contribution for
                // corrected pairs. Adding absolute coefficients avoids losing
                // a finite near gradient to subtraction of enormous 7p terms.
                while(replacement_cursor<replacement_end && indices[replacement_cursor]<source) ++replacement_cursor;
                if(replacement_cursor<replacement_end && indices[replacement_cursor]==source) continue;
                double u[3]; double r2=0.;
                for(int a=0;a<3;++a) {u[a]=geometry[q][a]-x[a];r2+=u[a]*u[a];}
                const double r=sqrt(r2), inverse=1./r;
                for(int a=0;a<3;++a) u[a]*=inverse;
                const double projection=u[0]*geometry[q][3]+u[1]*geometry[q][4]+u[2]*geometry[q][5];
                double sine,cosine; sincos(k*r,&sine,&cosine);
                const double scale=geometry[q][6]*inverse/12.56637061435917295385;
                const Complex64 g={cosine*scale,sine*scale};
                const Complex64 z={-inverse,k};
                const Complex64 d=cscale_f64(cmul_f64(g,z),projection);
                sums[0]=cadd_f64(sums[0],cadd_f64(cmul_f64(pp[q],d),cscale_f64(cmul_f64(cmul_f64(iw,vv[q]),g),-1.)));
                if(channels==4) {
                    const Complex64 b=cadd_f64(cmul_f64(z,z),Complex64{inverse*inverse,0.});
                    for(int a=0;a<3;++a) {
                        const Complex64 dxg=cscale_f64(cmul_f64(g,z),-u[a]);
                        const Complex64 dxd=cscale_f64(cmul_f64(g,cadd_f64(cscale_f64(b,projection*u[a]),cscale_f64(z,(geometry[q][3+a]-projection*u[a])*inverse))),-1.);
                        sums[a+1]=cadd_f64(sums[a+1],cadd_f64(cmul_f64(pp[q],dxd),cscale_f64(cmul_f64(cmul_f64(iw,vv[q]),dxg),-1.)));
                    }
                }
            }
        }
        __syncthreads();
    }
    if(active) {
        const unsigned int width=2*channels;
        for(unsigned long long entry=replacement_begin;entry<replacement_end;++entry) {
            const unsigned long long source=indices[entry];
            for(unsigned int c=0;c<channels;++c) {
                const Complex64 d=correction[width*entry+2*c];
                const Complex64 g=correction[width*entry+2*c+1];
                sums[c]=cadd_f64(sums[c],cadd_f64(cmul_f64(pressure[source],d),cscale_f64(cmul_f64(cmul_f64(iw,velocity[source]),g),-1.)));
            }
        }
        for(unsigned int c=0;c<channels;++c) output[channels*row+c]=cscale_f64(sums[c],tau);
    }
}
