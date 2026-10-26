// Diagonal finite-strain J2 specialization for the uniaxial necking bar.
// Positive diagonal deformation increments preserve diagonal stress and Fp.
// All transverse Newton iterations, Voce returns and element assembly run here.
// Compile with --fmad=false, as for the reference corotational shell kernels.
enum { BAR_STATE = 10 };

struct BarUpdate { double stress[3], tangent[9], gamma; bool yielding; };

__device__ double bar_yield(const double *m, double ep) {
    return m[2] + m[3] * (1.0 - exp(-m[4] * ep));
}
__device__ double bar_hardening(const double *m, double ep) {
    return m[3] * m[4] * exp(-m[4] * ep);
}

__device__ BarUpdate bar_update(const double *m, const double *old, double dx, double dt) {
    const double g=m[0], k=m[1], g2=2.0*g;
    double f[3]={exp(dx),exp(dt),exp(dt)}, strain[3], rotation[3], rotated[3];
    double max_strain=0.0;
    for(int i=0;i<3;i++) {
        double eigen=fmax(f[i]*f[i],1e-30);
        strain[i]=0.5*log(eigen);
        rotation[i]=f[i]*(1.0/sqrt(eigen));
        rotated[i]=(rotation[i]*old[i])*rotation[i];
        max_strain=fmax(max_strain,fabs(strain[i]));
    }
    BarUpdate out;
    out.gamma=0.0; out.yielding=false;
    double lambda=k-2.0*g/3.0;
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) out.tangent[3*i+j]=lambda+(i==j?g2:0.0);
    if(max_strain<1e-14) {
        for(int i=0;i<3;i++) out.stress[i]=rotated[i];
    } else {
        double volume=(strain[0]+strain[1])+strain[2];
        double mean=(rotated[0]+rotated[1]+rotated[2])/3.0;
        double trial[3];
        for(int i=0;i<3;i++) trial[i]=(rotated[i]-mean)+g2*(strain[i]-volume/3.0);
        double q=sqrt(3.0*(0.5*((trial[0]*trial[0]+trial[1]*trial[1])+trial[2]*trial[2])));
        double pressure=mean+k*volume, yield=bar_yield(m,old[3]);
        if(q-yield<=0.0) {
            for(int i=0;i<3;i++) out.stress[i]=trial[i]+pressure;
        } else {
            double hard=bar_hardening(m,old[3]);
            double gamma=(q-yield)/(3.0*g+hard);
            for(int iteration=0;iteration<20;iteration++) {
                double ep=old[3]+gamma;
                hard=bar_hardening(m,ep);
                double residual=q-3.0*g*gamma-bar_yield(m,ep);
                if(fabs(residual)<=1e-13*fmax(q,yield)) break;
                gamma+=residual/(3.0*g+hard);
            }
            hard=bar_hardening(m,old[3]+gamma);
            double theta=1.0-3.0*g*gamma/q;
            double theta_bar=1.0/(1.0+hard/(3.0*g))-(1.0-theta);
            for(int i=0;i<3;i++) {
                out.stress[i]=theta*trial[i]+pressure;
                for(int j=0;j<3;j++) {
                    double value=k;
                    value+=g2*theta*(i==j?2.0/3.0:-1.0/3.0);
                    value-=3.0*g*theta_bar*(trial[i]/q)*(trial[j]/q);
                    out.tangent[3*i+j]=value;
                }
            }
            out.gamma=gamma; out.yielding=true;
        }
    }
    // FiniteStrainJ2Material rotates its algorithmic tangent into spatial axes.
    for(int i=0;i<3;i++) for(int j=0;j<3;j++)
        out.tangent[3*i+j]=(((rotation[i]*rotation[i])*rotation[j])*rotation[j])*out.tangent[3*i+j];
    return out;
}

__device__ void bar_commit_fp(const double *old, const BarUpdate &update, double *state) {
    for(int i=0;i<3;i++) state[4+i]=old[4+i];
    if(!update.yielding||update.gamma<=0.0) return;
    double mean=(update.stress[0]+update.stress[1]+update.stress[2])/3.0;
    double dev[3];
    for(int i=0;i<3;i++) dev[i]=update.stress[i]-mean;
    // von_mises_c1 subtracts the remaining roundoff mean once more.
    double residual_mean=(dev[0]+dev[1]+dev[2])/3.0;
    double q2=0.0;
    for(int i=0;i<3;i++) q2+=(dev[i]-residual_mean)*(dev[i]-residual_mean);
    double q=sqrt(1.5*q2);
    if(q<=1e-15) return;
    double flow[3],norm=0.0;
    for(int i=0;i<3;i++) { flow[i]=(1.5*update.gamma/q)*dev[i]; norm=fmax(norm,fabs(flow[i])); }
    int squarings=0;
    while(norm>0.5) {
        for(int i=0;i<3;i++) flow[i]*=0.5;
        norm*=0.5; squarings++;
    }
    double result[3]={1.0,1.0,1.0}, term[3]={1.0,1.0,1.0};
    for(int k=1;k<32;k++) {
        double delta=0.0;
        for(int i=0;i<3;i++) {
            term[i]=(term[i]*flow[i])*(1.0/double(k));
            result[i]+=term[i]; delta=fmax(delta,fabs(term[i]));
        }
        if(delta<1e-16) break;
    }
    for(int k=0;k<squarings;k++) for(int i=0;i<3;i++) result[i]*=result[i];
    for(int i=0;i<3;i++) state[4+i]=result[i]*old[4+i];
}

extern "C" __global__ void sonium_bar_points_f64(
    const double *material,const double *areas,const double *u,const double *history,
    double *trial,double *forces,double *stiffness,unsigned int n,unsigned int *status) {
    unsigned int point=blockIdx.x*blockDim.x+threadIdx.x;
    if(point>=2u*n) return;
    unsigned int element=point/2u;
    double axial=1.0+(u[element+1]-u[element])/(1.0/double(n));
    if(!isfinite(axial)||axial<=0.0) { atomicOr(status,1u); return; }
    const double *old=history+size_t(point)*BAR_STATE;
    double dx=log(axial/old[7]), dt=-0.5*dx;
    for(int iteration=0;iteration<30;iteration++) {
        BarUpdate update=bar_update(material,old,dx,dt);
        double residual=0.5*(update.stress[1]+update.stress[2]);
        double transverse=update.tangent[4]+update.tangent[5];
        if(!isfinite(transverse)||transverse<=0.0) { atomicOr(status,1u); return; }
        if(fabs(residual)/material[2]<1e-12) {
            double lateral=old[8]*exp(dt),slope=-update.tangent[3]/transverse;
            double condensed=update.tangent[0]+(update.tangent[1]+update.tangent[2])*slope;
            double area=(areas[point]*lateral)*lateral;
            forces[point]=0.5*(area*update.stress[0]);
            stiffness[point]=0.5*((area/axial)*(condensed+2.0*update.stress[0]*slope))/(1.0/double(n));
            double *state=trial+size_t(point)*BAR_STATE;
            for(int i=0;i<3;i++) state[i]=update.stress[i];
            state[3]=old[3]+update.gamma;
            bar_commit_fp(old,update,state);
            state[7]=axial; state[8]=lateral; state[9]=update.yielding?1.0:0.0;
            for(int i=0;i<BAR_STATE;i++) if(!isfinite(state[i])) atomicOr(status,1u);
            if(!isfinite(forces[point])||!isfinite(stiffness[point])) atomicOr(status,1u);
            return;
        }
        dt-=residual/transverse;
    }
    atomicOr(status,1u);
}

extern "C" __global__ void sonium_bar_assemble_f64(
    const double *forces,const double *stiffness,double *residual,double *diagonal,
    double *upper,unsigned int n) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>n) return;
    double r=0.0,d=0.0;
    if(i>0) for(unsigned int q=0;q<2;q++) { r+=forces[2u*(i-1u)+q]; d+=stiffness[2u*(i-1u)+q]; }
    if(i<n) {
        double off=0.0;
        for(unsigned int q=0;q<2;q++) { r-=forces[2u*i+q]; d+=stiffness[2u*i+q]; off-=stiffness[2u*i+q]; }
        upper[i]=off;
    }
    residual[i]=r; diagonal[i]=d;
}
