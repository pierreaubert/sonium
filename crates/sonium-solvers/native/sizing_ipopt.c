// Independent IPOPT arm for the sizing_kkt Rust example.
// cc -O2 sizing_ipopt.c $(pkg-config --cflags --libs ipopt) -lm -o sizing_ipopt
#include <IpStdCInterface.h>
#include <math.h>
#include <stdio.h>
#include <time.h>

enum { N = 31 };
struct stats { int objective, accepted, rejected; };

static Bool objective(Index n, Number *x, Bool fresh, Number *val, UserDataPtr data) {
    ((struct stats*)data)->objective++;
    *val = 0;
    for (int i = 0; i < n; i++) *val += 0.5*x[i]*x[i];
    return TRUE;
}
static Bool gradient(Index n, Number *x, Bool fresh, Number *grad, UserDataPtr data) {
    for (int i = 0; i < n; i++) grad[i] = x[i];
    return TRUE;
}
static Bool constraints(Index n, Number *x, Bool fresh, Index m, Number *g, UserDataPtr data) {
    for (int i = 0; i < n; i++) g[i] = x[i]+x[(i+1)%n]-2;
    return TRUE;
}
static Bool jac(Index n, Number *x, Bool fresh, Index m, Index nnz, Index *rows,
                Index *cols, Number *v, UserDataPtr data) {
    for (int i = 0; i < n; i++) {
        if (v) { v[2*i] = v[2*i+1] = 1; }
        else { rows[2*i] = rows[2*i+1] = i; cols[2*i] = i; cols[2*i+1] = (i+1)%n; }
    }
    return TRUE;
}
static Bool hess(Index n, Number *x, Bool fresh, Number weight, Index m, Number *dual,
                 Bool new_dual, Index nnz, Index *rows, Index *cols, Number *v, UserDataPtr data) {
    for (int i = 0; i < n; i++) {
        if (v) v[i] = weight;
        else rows[i] = cols[i] = i;
    }
    return TRUE;
}
static Bool iteration(Index mode, Index iter, Number f, Number primal, Number dual,
                      Number mu, Number step, Number regularization, Number ad, Number ap,
                      Index trials, UserDataPtr data) {
    struct stats *s = data;
    s->accepted = iter;
    if (iter && trials > 1) s->rejected += trials-1;
    return TRUE;
}
int main(void) {
    double lo[N], hi[N], gl[N], gu[N], x[N], dual[N], g[N], f;
    struct stats s = {0};
    for (int i=0;i<N;i++) {lo[i]=-1e20; hi[i]=1e20; gl[i]=0; gu[i]=1e20; x[i]=0.75;}
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC,&start);
    IpoptProblem p = CreateIpoptProblem(N,lo,hi,N,gl,gu,2*N,N,0,objective,constraints,gradient,jac,hess);
    if (!p || !AddIpoptNumOption(p,"tol",1e-9) || !AddIpoptNumOption(p,"bound_relax_factor",0)
        || !AddIpoptIntOption(p,"print_level",0) || !SetIntermediateCallback(p,iteration)) return 1;
    int status = IpoptSolve(p,x,g,&f,dual,NULL,NULL,&s);
    clock_gettime(CLOCK_MONOTONIC,&end);
    FreeIpoptProblem(p);
    if (status != Solve_Succeeded) {fprintf(stderr,"IPOPT status %d\n",status); return 1;}
    double kkt=0;
    for (int i=0;i<N;i++) {
        double margin=x[i]+x[(i+1)%N]-2;
        kkt=fmax(kkt,fmax(-margin,dual[i]));
        kkt=fmax(kkt,fabs(dual[i]*margin));
        kkt=fmax(kkt,fabs(x[i]+dual[i]+dual[(i+N-1)%N]));
        if (!isfinite(x[i]) || !isfinite(dual[i]) || fabs(x[i]-1)>1e-7) return 1;
    }
    printf("solver,n,accepted,rejected,objective_evals,kkt_inf,seconds\n");
    printf("ipopt,%d,%d,%d,%d,%.12g,%.9f\n",N,s.accepted,s.rejected,s.objective,kkt,
           (double)(end.tv_sec-start.tv_sec)+(end.tv_nsec-start.tv_nsec)*1e-9);
    return kkt>1e-8;
}
