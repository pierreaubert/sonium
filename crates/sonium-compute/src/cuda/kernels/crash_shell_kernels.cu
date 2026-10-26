// Appended to shell_explicit_kernels.cu to share its checked J2 radial return.
// Constant-thickness Belytschko–Tsay Q4 kernel, matching q4_crash_forces.
enum { CRASH_INPUT = 154, CRASH_OUTPUT = 34 };

extern "C" __global__ void sonium_crash_q4_f64(
    const double *input,const double *material,const double *quadrature,
    double *history,double *output,unsigned int elements,unsigned int layers,
    double dt,unsigned int *status) {
    unsigned int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=elements) return;
    const double *g=input+size_t(e)*CRASH_INPUT;
    const double *bm=g+2,*bb=g+26,*bs=g+62,*gamma=g+86,*hg=g+90;
    const double *u=g+97,*v=g+121,*frame=g+145;
    double *state=history+size_t(e)*(7u*layers+2u);
    double membrane[3]={0.0},curvature[3]={0.0},shear_rate[2]={0.0};
    for(int node=0;node<4;node++) {
        double disp[6];
        for(int i=0;i<6;i++) disp[i]=v[6*node+i]*dt;
        for(int row=0;row<3;row++) {
            membrane[row]+=bm[row*8+node*2]*disp[0]+bm[row*8+node*2+1]*disp[1];
            curvature[row]+=(bb[row*12+node*3]*disp[2]+bb[row*12+node*3+1]*disp[3])+bb[row*12+node*3+2]*disp[4];
        }
        for(int row=0;row<2;row++)
            shear_rate[row]+=(bs[row*12+node*3]*disp[2]/dt+bs[row*12+node*3+1]*disp[3]/dt)+bs[row*12+node*3+2]*disp[4]/dt;
    }
    double n[3]={0.0},m[3]={0.0},q[2],plastic_power=0.0;
    for(unsigned int layer=0;layer<layers;layer++) {
        double *old=state+7u*layer;
        double z=quadrature[3u*layer],weight=quadrature[3u*layer+1],moment=quadrature[3u*layer+2];
        double dx=membrane[0]+z*curvature[0],dy=membrane[1]+z*curvature[1];
        double dxy=membrane[2]+z*curvature[2],dz=0.0;
        ShellStressUpdate update=shell_return3d(material,old,dx,dy,dz,dxy);
        for(int iteration=0;iteration<25;iteration++) {
            double inplane=fabs(update.stress[0])+fabs(update.stress[1]);
            if(fabs(update.stress[2])<=1e-9*fmax(inplane,1.0)) break;
            if(!isfinite(update.czz)||update.czz<=0.0) { atomicOr(status,1u); return; }
            dz-=update.stress[2]/update.czz;
            update=shell_return3d(material,old,dx,dy,dz,dxy);
        }
        const int index[3]={0,1,5};
        for(int i=0;i<3;i++) { n[i]+=weight*update.stress[index[i]]; m[i]+=moment*update.stress[index[i]]; }
        double mises=sqrt((update.stress[0]*update.stress[0]-update.stress[0]*update.stress[1])
            +update.stress[1]*update.stress[1]+3.0*update.stress[5]*update.stress[5]);
        plastic_power+=((weight*mises)*update.delta_gamma)/dt;
        for(int i=0;i<6;i++) old[i]=update.stress[i];
        old[6]+=update.delta_gamma;
        for(int i=0;i<7;i++) if(!isfinite(old[i])) atomicOr(status,1u);
    }
    for(int i=0;i<2;i++) {
        state[7u*layers+i]+=shear_rate[i]*dt;
        double factor=(material[6]*material[1])*g[1];
        q[i]=factor*state[7u*layers+i];
    }
    double force[24]={0.0},hg_power=0.0;
    for(int node=0;node<4;node++) {
        for(int row=0;row<3;row++) {
            force[node*6]+=(g[0]*bm[row*8+node*2])*n[row];
            force[node*6+1]+=(g[0]*bm[row*8+node*2+1])*n[row];
            for(int i=0;i<3;i++) force[node*6+2+i]+=(g[0]*bb[row*12+node*3+i])*m[row];
        }
        for(int row=0;row<2;row++) for(int i=0;i<3;i++)
            force[node*6+2+i]+=(g[0]*bs[row*12+node*3+i])*q[row];
    }
    // Preserve the reference component order in the hourglass energy sum.
    for(int pass=0;pass<5;pass++) {
        int component=pass;
        int viscous=(pass<2?0:(pass==2?4:2));
        double modal_v=0.0,modal_u=0.0;
        for(int node=0;node<4;node++) { modal_v+=gamma[node]*v[node*6+component]; modal_u+=gamma[node]*u[node*6+component]; }
        double modal=hg[viscous]*modal_v+hg[viscous+1]*modal_u;
        for(int node=0;node<4;node++) {
            double f=gamma[node]*modal;
            force[node*6+component]+=f; hg_power+=f*v[node*6+component];
        }
    }
    if(hg[6]>0.0) for(int node=0;node<4;node++) {
        double f=hg[6]*u[node*6+5]; force[node*6+5]+=f; hg_power+=f*v[node*6+5];
    }
    double *out=output+size_t(e)*CRASH_OUTPUT;
    // Columns are the host geometry's ex, ey, ez axes. Preserve its sum order.
    for(int node=0;node<4;node++) for(int block=0;block<2;block++) for(int i=0;i<3;i++) {
        int base=node*6+3*block;
        out[base+i]=(frame[i]*force[base]+frame[3+i]*force[base+1])+frame[6+i]*force[base+2];
    }
    for(int i=0;i<3;i++) { out[24+i]=n[i]; out[27+i]=m[i]; }
    for(int i=0;i<2;i++) out[30+i]=q[i];
    out[32]=hg_power; out[33]=plastic_power*g[0];
    for(int i=0;i<CRASH_OUTPUT;i++) if(!isfinite(out[i])) atomicOr(status,1u);
}
