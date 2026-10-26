// Resident T3 corotational J2 shell forces and explicit integration.
// Mirrors shell/elastoplastic.rs, shell/nonlinear.rs and plasticity/return_mapping.rs.
// Compile with --fmad=false to retain the CPU operation ordering.
// NVRTC supplies device math and size_t without host system headers.
constexpr double SHELL_EPSILON = 2.2204460492503131e-16;

// Packed, immutable per-element geometry: frame(9), relative points(9),
// area/thickness/drilling(3), CST B(18), and four DKT B matrices(4*27).
enum { SHELL_GEOM_STRIDE = 147, SHELL_MEMBRANE = 21, SHELL_BENDING = 39 };
// One committed thickness point: stress(6), equivalent plastic strain(1),
// committed total engineering strain(6). Five Simpson points per triangle.
enum { SHELL_POINT_STRIDE = 13, SHELL_STATE_STRIDE = 65 };

__device__ double shell_dot3(const double *a, const double *b) {
    return (a[0]*b[0] + a[1]*b[1]) + a[2]*b[2];
}

__device__ void shell_cross3(const double *a, const double *b, double *c) {
    c[0]=a[1]*b[2]-a[2]*b[1];
    c[1]=a[2]*b[0]-a[0]*b[2];
    c[2]=a[0]*b[1]-a[1]*b[0];
}

__device__ void shell_to_local(const double *r, const double *v, double *out) {
    for (int i=0;i<3;i++) out[i]=(r[i]*v[0]+r[3+i]*v[1])+r[6+i]*v[2];
}

__device__ void shell_relative_rotation(const double *reference, const double *r, double *v) {
    double relative[9]={0.0};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++)
        for(int k=0;k<3;k++) relative[3*i+j]+=reference[3*k+i]*r[3*k+j];
    v[0]=0.5*(relative[7]-relative[5]);
    v[1]=0.5*(relative[2]-relative[6]);
    v[2]=0.5*(relative[3]-relative[1]);
}

__device__ void shell_rotation(const double *p, double *r) {
    double a[3],b[3],normal[3];
    for(int i=0;i<3;i++) { a[i]=p[3+i]-p[i]; b[i]=p[6+i]-p[i]; }
    double length=sqrt(shell_dot3(a,a));
    shell_cross3(a,b,normal);
    double area2=sqrt(shell_dot3(normal,normal));
    if(!isfinite(length)||length<=SHELL_EPSILON||!isfinite(area2)||area2<=SHELL_EPSILON) {
        for(int i=0;i<9;i++) r[i]=(i%4==0)?1.0:0.0;
        return;
    }
    double ex[3],ey[3],ez[3];
    for(int i=0;i<3;i++) { ex[i]=a[i]/length; ez[i]=normal[i]/area2; }
    shell_cross3(ez,ex,ey);
    for(int i=0;i<3;i++) { r[3*i]=ex[i]; r[3*i+1]=ey[i]; r[3*i+2]=ez[i]; }
}

__device__ void shell_rotation_variation(const double *p,const double *r,int node,int component,double *variation) {
    double a[3],b[3],normal[3];
    for(int i=0;i<3;i++) { a[i]=p[3+i]-p[i]; b[i]=p[6+i]-p[i]; }
    shell_cross3(a,b,normal);
    double length=sqrt(shell_dot3(a,a)),area2=sqrt(shell_dot3(normal,normal));
    if(!isfinite(length)||length<=SHELL_EPSILON||!isfinite(area2)||area2<=SHELL_EPSILON) {
        for(int i=0;i<9;i++) variation[i]=0.0;
        return;
    }
    double ex[3]={r[0],r[3],r[6]},ez[3]={r[2],r[5],r[8]};
    double da[3]={0.0},db[3]={0.0},de[3],dz[3],dy[3],first[3],second[3],dn[3];
    da[component]=double(node==1)-double(node==0);
    db[component]=double(node==2)-double(node==0);
    double along=shell_dot3(ex,da);
    for(int i=0;i<3;i++) de[i]=(da[i]-ex[i]*along)/length;
    shell_cross3(da,b,first); shell_cross3(a,db,second);
    for(int i=0;i<3;i++) dn[i]=first[i]+second[i];
    double normal_change=shell_dot3(ez,dn);
    for(int i=0;i<3;i++) dz[i]=(dn[i]-ez[i]*normal_change)/area2;
    shell_cross3(dz,ex,first); shell_cross3(ez,de,second);
    for(int i=0;i<3;i++) {
        dy[i]=first[i]+second[i];
        variation[3*i]=de[i]; variation[3*i+1]=dy[i]; variation[3*i+2]=dz[i];
    }
}

__device__ void shell_local_state(const int *nodes,const double *g,const double *u,
                                 double *points,double *r,double *global,double *local,double *membrane) {
    size_t anchor=size_t(nodes[0])*6;
    for(int node=0;node<3;node++) {
        size_t base=size_t(nodes[node])*6;
        for(int c=0;c<6;c++) global[6*node+c]=u[base+c];
        for(int c=0;c<3;c++) points[3*node+c]=g[9+3*node+c]+(u[base+c]-u[anchor+c]);
    }
    shell_rotation(points,r);
    for(int node=0;node<3;node++) {
        shell_to_local(r,global+6*node,local+6*node);
        shell_to_local(r,global+6*node+3,local+6*node+3);
    }
    const int positions[6]={0,1,6,7,12,13};
    for(int i=0;i<3;i++) {
        membrane[i]=0.0;
        for(int j=0;j<6;j++) membrane[i]+=g[SHELL_MEMBRANE+6*i+j]*local[positions[j]];
    }
}

__device__ void shell_curvature(const double *g,const double *local,int gp,double *curvature) {
    const int positions[9]={2,3,4,8,9,10,14,15,16};
    const double *b=g+SHELL_BENDING+27*gp;
    for(int i=0;i<3;i++) {
        curvature[i]=0.0;
        for(int j=0;j<9;j++) curvature[i]+=b[9*i+j]*local[positions[j]];
    }
}

struct ShellStressUpdate { double stress[6],czz,delta_gamma; };

// material = nu, G, K, initial yield stress, isotropic modulus, elastic Czz.
// Kinematic and nonlinear hardening are rejected by the host staging API.
__device__ ShellStressUpdate shell_return3d(const double *material,const double *old,
                                          double dx,double dy,double dz,double dxy) {
    double g=material[1],k=material[2],g2=2.0*g;
    double volume=(dx+dy)+dz,old_pressure=(old[0]+old[1]+old[2])/3.0;
    double strain[6]={dx-volume/3.0,dy-volume/3.0,dz-volume/3.0,0.0,0.0,dxy/2.0};
    double trial[6];
    for(int i=0;i<6;i++) trial[i]=old[i]-(i<3?old_pressure:0.0)+g2*strain[i];
    double j2=0.5*((trial[0]*trial[0]+trial[1]*trial[1])+trial[2]*trial[2]);
    j2+=trial[3]*trial[3]; j2+=trial[4]*trial[4]; j2+=trial[5]*trial[5];
    double q=sqrt(3.0*j2),pressure=old_pressure+k*volume;
    double yield=material[3]+material[4]*old[6],f=q-yield;
    ShellStressUpdate result;
    if(f<=0.0) {
        for(int i=0;i<6;i++) result.stress[i]=trial[i]+(i<3?pressure:0.0);
        result.czz=material[5]; result.delta_gamma=0.0;
    } else {
        double gamma=f/(3.0*g+material[4]);
        double ratio=1.0-3.0*g*gamma/q;
        for(int i=0;i<6;i++) result.stress[i]=ratio*trial[i]+(i<3?pressure:0.0);
        double theta_bar=1.0/(1.0+material[4]/(3.0*g))-(1.0-ratio);
        double direction=trial[2]/q;
        result.czz=k;
        result.czz+=g2*ratio*(2.0/3.0);
        result.czz-=3.0*g*theta_bar*direction*direction;
        result.delta_gamma=gamma;
    }
    return result;
}

__device__ ShellStressUpdate shell_plane_stress(const double *material,const double *old,
                                              double dx,double dy,double dxy,double *out_dz,bool final_recompute) {
    double dz=-material[0]/(1.0-material[0])*(dx+dy);
    ShellStressUpdate result;
    for(int iteration=0;iteration<20;iteration++) {
        result=shell_return3d(material,old,dx,dy,dz,dxy);
        if(fabs(result.stress[2])<1e-12||fabs(result.czz)<1e-30) break;
        dz-=result.stress[2]/result.czz;
    }
    // CPU commit_element_state recomputes after the last correction; the
    // read-only plane-stress trial returns the last evaluated trial instead.
    if(final_recompute) result=shell_return3d(material,old,dx,dy,dz,dxy);
    *out_dz=dz;
    return result;
}

extern "C" __global__ void sonium_shell_stress_f64(
    const int *nodes,const double *geometry,const double *material,const double *history,
    const double *u,double *point_stress,unsigned int elements,unsigned int *error) {
    unsigned int slot=blockIdx.x*blockDim.x+threadIdx.x;
    if(slot>=elements*20u) return;
    unsigned int element=slot/20u; int gp=int((slot%20u)/5u),ip=int(slot%5u);
    const double *g=geometry+size_t(element)*SHELL_GEOM_STRIDE;
    double points[9],r[9],global[18],local[18],membrane[3],curvature[3];
    shell_local_state(nodes+size_t(element)*3,g,u,points,r,global,local,membrane);
    shell_curvature(g,local,gp,curvature);
    const double zeta[5]={-1.0,-0.5,0.0,0.5,1.0};
    const double *old=history+size_t(element)*SHELL_STATE_STRIDE+ip*SHELL_POINT_STRIDE;
    double z=zeta[ip]*(g[19]/2.0),dz;
    double dx=membrane[0]+z*curvature[0]-old[7];
    double dy=membrane[1]+z*curvature[1]-old[8];
    double dxy=membrane[2]+z*curvature[2]-old[12];
    ShellStressUpdate stress=shell_plane_stress(material,old,dx,dy,dxy,&dz,false);
    const int keep[3]={0,1,5};
    for(int i=0;i<3;i++) {
        point_stress[size_t(slot)*3+i]=stress.stress[keep[i]];
        if(!isfinite(stress.stress[keep[i]])) atomicOr(error,1u);
    }
}

extern "C" __global__ void sonium_shell_project_commit_f64(
    const int *nodes,const double *geometry,const double *material,double *history,
    const double *u,const double *point_stress,double *forces,unsigned int elements,
    unsigned int commit,unsigned int *error) {
    unsigned int element=blockIdx.x*blockDim.x+threadIdx.x;
    if(element>=elements) return;
    const double *g=geometry+size_t(element)*SHELL_GEOM_STRIDE;
    double points[9],r[9],global[18],local[18],membrane[3];
    shell_local_state(nodes+size_t(element)*3,g,u,points,r,global,local,membrane);
    double force[18]={0.0};
    const int membrane_pos[6]={0,1,6,7,12,13};
    const int bending_pos[9]={2,3,4,8,9,10,14,15,16};
    const double zeta[5]={-1.0,-0.5,0.0,0.5,1.0};
    const double weight[5]={1.0/6.0,4.0/6.0,2.0/6.0,4.0/6.0,1.0/6.0};
    const double *stress=point_stress+size_t(element)*60;
    double n[3]={0.0};
    for(int ip=0;ip<5;ip++) for(int k=0;k<3;k++)
        n[k]+=(weight[ip]*(g[19]/2.0))*stress[ip*3+k];
    for(int mi=0;mi<6;mi++) for(int k=0;k<3;k++)
        force[membrane_pos[mi]]+=g[SHELL_MEMBRANE+k*6+mi]*n[k]*g[18];
    for(int gp=1;gp<4;gp++) {
        const double *b=g+SHELL_BENDING+27*gp;
        double m[3]={0.0};
        for(int ip=0;ip<5;ip++) {
            double wt=weight[ip]*(g[19]/2.0),z=zeta[ip]*(g[19]/2.0);
            for(int k=0;k<3;k++) m[k]+=wt*z*stress[(gp*5+ip)*3+k];
        }
        for(int bi=0;bi<9;bi++) for(int k=0;k<3;k++)
            force[bending_pos[bi]]+=(1.0/3.0)*g[18]*b[k*9+bi]*m[k];
    }
    for(int node=0;node<3;node++) force[node*6+5]+=g[20]*local[node*6+5];
    double projected[18]={0.0};
    for(int node=0;node<3;node++) for(int component=0;component<3;component++) {
        double variation[9],rigid_variation[3];
        shell_rotation_variation(points,r,node,component,variation);
        shell_relative_rotation(g,variation,rigid_variation);
        for(int other=0;other<3;other++) {
            double relative[3],motion[3]={0.0},frame_motion[3],direct_motion[3],frame_theta[3];
            for(int i=0;i<3;i++) relative[i]=points[3*other+i]-points[i];
            motion[component]=double(node==other)-double(node==0);
            shell_to_local(variation,relative,frame_motion);
            shell_to_local(r,motion,direct_motion);
            shell_to_local(variation,global+6*other+3,frame_theta);
            for(int i=0;i<3;i++)
                projected[6*node+component]+=force[6*other+i]*(frame_motion[i]+direct_motion[i])
                    +force[6*other+3+i]*(frame_theta[i]-rigid_variation[i]);
        }
        for(int i=0;i<3;i++) projected[6*node+3+component]+=r[3*component+i]*force[6*node+3+i];
    }
    for(int i=0;i<18;i++) {
        forces[size_t(element)*18+i]=projected[i];
        if(!isfinite(projected[i])) atomicOr(error,1u);
    }
    if(commit) {
        double curvature[3]; shell_curvature(g,local,0,curvature);
        for(int ip=0;ip<5;ip++) {
            double *old=history+size_t(element)*SHELL_STATE_STRIDE+ip*SHELL_POINT_STRIDE;
            double z=zeta[ip]*(g[19]/2.0),dz;
            double total[3]={membrane[0]+z*curvature[0],membrane[1]+z*curvature[1],membrane[2]+z*curvature[2]};
            ShellStressUpdate stress=shell_plane_stress(material,old,total[0]-old[7],total[1]-old[8],total[2]-old[12],&dz,true);
            for(int i=0;i<6;i++) old[i]=stress.stress[i];
            old[6]+=stress.delta_gamma;
            old[7]=total[0]; old[8]=total[1]; old[9]+=dz;
            old[10]=0.0; old[11]=0.0; old[12]=total[2];
            for(int i=0;i<SHELL_POINT_STRIDE;i++) if(!isfinite(old[i])) atomicOr(error,1u);
        }
    }
}

extern "C" __global__ void sonium_shell_assemble_advance_f64(
    const int *offsets,const int *slots,const double *element_forces,const double *mass,
    const unsigned int *constraints,const double *external,double *u,double *v,
    double *internal,unsigned int dofs,double dt,double prescribed,double decay,
    unsigned int advance,unsigned int *error) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=dofs) return;
    unsigned int node=i/6u,component=i%6u;
    double force=0.0;
    for(int p=offsets[node];p<offsets[node+1];p++) force+=element_forces[size_t(slots[p])*6+component];
    internal[i]=force;
    if(!isfinite(force)) atomicOr(error,1u);
    if(!advance) return;
    if(constraints[i]==2u) { u[i]=prescribed; v[i]=0.0; }
    else if(constraints[i]==1u) v[i]=0.0;
    else {
        double acceleration=(external[i]-force)/mass[i];
        v[i]+=dt*acceleration;
        u[i]+=dt*v[i];
    }
    v[i]*=decay;
    if(!isfinite(u[i])||!isfinite(v[i])) atomicOr(error,1u);
}
