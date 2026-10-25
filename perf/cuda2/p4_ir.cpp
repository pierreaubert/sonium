// Isolated cuSOLVER precision experiment; no production linkage or dispatch.
// Compile with the installed CUDA SDK; documented commands live in p4-ir.md.
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void solver_check(cusolverStatus_t e) {
    if (e != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSOLVER status " + std::to_string(e));
}
struct Device {
    void* p = nullptr;
    explicit Device(size_t bytes) { cuda_check(cudaMalloc(&p, bytes)); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    double* d() const { return static_cast<double*>(p); }
    int* i() const { return static_cast<int*>(p); }
};
struct Handle {
    cusolverDnHandle_t h = nullptr;
    Handle() { solver_check(cusolverDnCreate(&h)); }
    ~Handle() { if (h) cusolverDnDestroy(h); }
};
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }
struct Certificate { double relative_residual, backward_error, forward_error; bool valid; };
static Certificate certify(const std::vector<double>& a, const std::vector<double>& b,
                           const std::vector<double>& x, const std::vector<double>& expected, int n) {
    long double r2=0,b2=0,rinf=0,ainf=0,xinf=0,binf=0,forward=0;
    bool finite=true;
    for(int row=0;row<n;++row) {
        long double ax=0,asum=0;
        for(int col=0;col<n;++col) { ax+=(long double)a[row+col*n]*x[col]; asum+=std::abs(a[row+col*n]); }
        long double r=std::abs(ax-b[row]); r2+=r*r; b2+=(long double)b[row]*b[row];
        rinf=std::max(rinf,r); ainf=std::max(ainf,asum); xinf=std::max(xinf,std::abs((long double)x[row]));
        binf=std::max(binf,std::abs((long double)b[row])); forward=std::max(forward,std::abs((long double)x[row]-expected[row]));
        finite=finite && std::isfinite(x[row]);
    }
    double residual=std::sqrt(r2/b2), backward=rinf/(ainf*xinf+binf);
    return {residual,backward,(double)forward,finite && std::isfinite(residual) && std::isfinite(backward) && residual<=1e-12 && backward<=1e-12};
}
static void number(double value) { if(std::isfinite(value)) std::cout<<value; else std::cout<<"null"; }
int main(int argc,char** argv) {
 try {
    int n=argc>1?std::stoi(argv[1]):256;
    std::string family=argc>2?argv[2]:"well";
    if((n!=256 && n!=1024) || (family!="well" && family!="ill")) throw std::runtime_error("expected 256|1024 well|ill");
    Handle handle;
    std::vector<double> a(n*n),b(n),expected(n),actual(n);
    for(int i=0;i<n;++i) expected[i]=(i%13)/13.0-0.4;
    for(int col=0;col<n;++col) for(int row=0;row<n;++row)
        a[row+col*n]=family=="ill" ? 1.0+(row==col?1e-9:0.0) : (row==col ? n+2.0 : ((row*13+col*7)%19)/19.0-0.5);
    for(int row=0;row<n;++row) { long double sum=0; for(int col=0;col<n;++col) sum+=(long double)a[row+col*n]*expected[col]; b[row]=(double)sum; }
    // FNV-1a fixture identity over explicit IEEE f64 little-endian bytes.
    uint64_t fixture_hash=14695981039346656037ull;
    for(const auto* values : {&a,&b}) for(double value : *values) {
        uint64_t bits=0;std::memcpy(&bits,&value,sizeof(bits));
        for(int byte=0;byte<8;++byte) { fixture_hash^=(bits>>(byte*8))&255;fixture_hash*=1099511628211ull; }
    }
    auto setup_start=Clock::now();
    Device da(n*n*sizeof(double)),db(n*sizeof(double)),dx(n*sizeof(double)),piv(n*sizeof(int)),info(sizeof(int)),factor_info(sizeof(int));
    cuda_check(cudaMemcpy(da.p,a.data(),n*n*sizeof(double),cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(db.p,b.data(),n*sizeof(double),cudaMemcpyHostToDevice));
    int lwork=0;
    solver_check(cusolverDnDgetrf_bufferSize(handle.h,n,n,da.d(),n,&lwork));
    Device work((size_t)lwork*sizeof(double));
    size_t ir_bytes=0;
    auto ir_probe=cusolverDnDSgesv_bufferSize(handle.h,n,1,da.d(),n,piv.i(),db.d(),n,dx.d(),n,nullptr,&ir_bytes);
    if(ir_probe!=CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("DSgesv bufferSize status "+std::to_string(ir_probe));
    Device ir_work(std::max(ir_bytes,(size_t)1));
    cuda_check(cudaDeviceSynchronize());
    double prepare_ms=elapsed(setup_start);
    cudaDeviceProp prop{}; cuda_check(cudaGetDeviceProperties(&prop,0));
    int runtime=0;cuda_check(cudaRuntimeGetVersion(&runtime));
    std::cout<<std::setprecision(17)<<"{\"fixture_hash\":\"fnv1a64:"<<std::hex<<fixture_hash<<std::dec<<"\",\"n\":"<<n<<",\"nrhs\":1,\"family\":\""<<family<<"\",\"device\":\""<<prop.name<<"\",\"cuda_runtime\":"<<runtime
      <<",\"cusolver_header\":\""<<CUSOLVER_VER_MAJOR<<'.'<<CUSOLVER_VER_MINOR<<'.'<<CUSOLVER_VER_PATCH<<'.'<<CUSOLVER_VER_BUILD
      <<"\",\"prepare_ms\":"<<prepare_ms<<",\"fp64_workspace_bytes\":"<<(size_t)lwork*sizeof(double)<<",\"ir_workspace_bytes\":"<<ir_bytes
      <<",\"condition_description\":\""<<(family=="ill"?"J+1e-9I; exact 2-norm condition approximately (n+1e-9)/1e-9; float32 conversion loses diagonal perturbation":"strictly diagonally dominant general real matrix")<<"\",\"samples\":[";
    bool first=true;
    const bool diagnostic_only=argc>3 && std::string(argv[3])=="diagnostic-only";
    for(int round=0;round<(diagnostic_only?0:4);++round) for(int sample=0;sample<(round==0?3:10);++sample) for(int order=0;order<2;++order) {
        bool ir=(order==(sample%2));
        cuda_check(cudaMemcpy(da.p,a.data(),n*n*sizeof(double),cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(db.p,b.data(),n*sizeof(double),cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(dx.p,db.p,n*sizeof(double),cudaMemcpyDeviceToDevice));
        cuda_check(cudaMemset(info.p,0,sizeof(int)));cuda_check(cudaDeviceSynchronize());
        int niters=0,status_info=0; double factor_ms=0,solve_ms=0,warm_ms=0;
        cusolverStatus_t status=CUSOLVER_STATUS_SUCCESS;
        auto total_start=Clock::now();
        if(ir) {
            status=cusolverDnDSgesv(handle.h,n,1,da.d(),n,piv.i(),db.d(),n,dx.d(),n,ir_work.p,ir_bytes,&niters,info.i());
            cuda_check(cudaDeviceSynchronize());
        } else {
            auto phase_start=Clock::now();
            status=cusolverDnDgetrf(handle.h,n,n,da.d(),n,work.d(),piv.i(),info.i());
            cuda_check(cudaDeviceSynchronize());factor_ms=elapsed(phase_start);
            cuda_check(cudaMemcpy(&status_info,info.p,sizeof(int),cudaMemcpyDeviceToHost));
            if(status!=CUSOLVER_STATUS_SUCCESS || status_info!=0) throw std::runtime_error("full-precision factor failed");
            phase_start=Clock::now();
            status=cusolverDnDgetrs(handle.h,CUBLAS_OP_N,n,1,da.d(),n,piv.i(),dx.d(),n,info.i());
            cuda_check(cudaDeviceSynchronize());solve_ms=elapsed(phase_start);
        }
        double total_ms=elapsed(total_start);
        if(!ir) {
            // Primary matched cold scope: one final sync, no intervening info
            // readback. Separate factor/solve observations above are diagnostic.
            cuda_check(cudaMemcpy(da.p,a.data(),n*n*sizeof(double),cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(dx.p,db.p,n*sizeof(double),cudaMemcpyDeviceToDevice));
            cuda_check(cudaDeviceSynchronize());
            auto t=Clock::now();
            solver_check(cusolverDnDgetrf(handle.h,n,n,da.d(),n,work.d(),piv.i(),factor_info.i()));
            status=cusolverDnDgetrs(handle.h,CUBLAS_OP_N,n,1,da.d(),n,piv.i(),dx.d(),n,info.i());
            cuda_check(cudaDeviceSynchronize());total_ms=elapsed(t);
            int factor_status=0;
            cuda_check(cudaMemcpy(&factor_status,factor_info.p,sizeof(int),cudaMemcpyDeviceToHost));
            if(factor_status!=0) throw std::runtime_error("matched FP64 factor failed");
        }
        cuda_check(cudaMemcpy(&status_info,info.p,sizeof(int),cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(actual.data(),dx.p,n*sizeof(double),cudaMemcpyDeviceToHost));
        auto certificate=certify(a,b,actual,expected,n);
        if(status!=CUSOLVER_STATUS_SUCCESS || status_info!=0 || !certificate.valid) throw std::runtime_error(std::string(ir?"IR":"FP64")+" failed status/certificate, niter="+std::to_string(niters));
        if(!ir) {
            // A separate retained-factor scope includes input-preserving D2D copy
            // and a final sync, matching the public retained solve's data motion.
            auto t=Clock::now();cuda_check(cudaMemcpyAsync(dx.p,db.p,n*sizeof(double),cudaMemcpyDeviceToDevice));
            solver_check(cusolverDnDgetrs(handle.h,CUBLAS_OP_N,n,1,da.d(),n,piv.i(),dx.d(),n,info.i()));
            cuda_check(cudaDeviceSynchronize());warm_ms=elapsed(t);
            cuda_check(cudaMemcpy(actual.data(),dx.p,n*sizeof(double),cudaMemcpyDeviceToHost));
            if(!certify(a,b,actual,expected,n).valid) throw std::runtime_error("retained solve certificate failed");
        }
        if(round>0) {
            if(!first) { std::cout<<','; }
            first=false;
            std::cout<<"{\"round\":"<<round<<",\"sample\":"<<sample<<",\"path\":\""<<(ir?"fp32_factor_fp64_IR":"fp64_LU")<<"\",\"total_factor_solve_ms\":"<<total_ms
             <<",\"factor_ms\":";if(ir)std::cout<<"null";else number(factor_ms);
            std::cout<<",\"solve_ms\":";if(ir)std::cout<<"null";else number(solve_ms);
            std::cout<<",\"retained_solve_ms\":";if(ir)std::cout<<"null";else number(warm_ms);
            std::cout<<",\"niters\":"<<niters<<",\"fp64_fallback\":"<<(ir && niters<0?"true":"false")<<",\"status\":"<<status<<",\"info\":"<<status_info
             <<",\"true_relative_residual\":"<<certificate.relative_residual<<",\"backward_error\":"<<certificate.backward_error<<",\"max_forward_error\":"<<certificate.forward_error<<'}';
        }
    }
    std::cout<<"]";
    if(family=="well" && n==256) {
        // Explicitly exhaust a strict one-iteration diagnostic to exercise
        // stagnation handling independently of the default-policy timings.
        cusolverDnIRSParams_t params=nullptr;
        cusolverDnIRSInfos_t infos=nullptr;
        solver_check(cusolverDnIRSParamsCreate(&params));
        solver_check(cusolverDnIRSInfosCreate(&infos));
        solver_check(cusolverDnIRSParamsSetSolverPrecisions(params,CUSOLVER_R_64F,CUSOLVER_R_32F));
        solver_check(cusolverDnIRSParamsSetRefinementSolver(params,CUSOLVER_IRS_REFINE_CLASSICAL));
        solver_check(cusolverDnIRSParamsSetMaxIters(params,1));
        solver_check(cusolverDnIRSParamsSetTol(params,1e-30));
        solver_check(cusolverDnIRSParamsEnableFallback(params));
        size_t diagnostic_bytes=0;
        solver_check(cusolverDnIRSXgesv_bufferSize(handle.h,params,n,1,&diagnostic_bytes));
        Device diagnostic_work(std::max(diagnostic_bytes,(size_t)1));
        cuda_check(cudaMemcpy(da.p,a.data(),n*n*sizeof(double),cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(db.p,b.data(),n*sizeof(double),cudaMemcpyHostToDevice));
        int niters=0,status_info=0;
        solver_check(cusolverDnIRSXgesv(handle.h,params,infos,n,1,da.p,n,db.p,n,dx.p,n,diagnostic_work.p,diagnostic_bytes,&niters,info.i()));
        cuda_check(cudaDeviceSynchronize());
        cuda_check(cudaMemcpy(&status_info,info.p,sizeof(int),cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(actual.data(),dx.p,n*sizeof(double),cudaMemcpyDeviceToHost));
        auto certificate=certify(a,b,actual,expected,n);
        if(status_info!=0 || niters>=0 || !certificate.valid) throw std::runtime_error("strict iteration-exhaustion fallback not certified");
        std::cout<<",\"strict_iteration_exhaustion_diagnostic\":{\"max_iterations\":1,\"vendor_tolerance_parameter\":1e-30,\"niters\":"<<niters
          <<",\"fp64_fallback\":true,\"true_relative_residual\":"<<certificate.relative_residual<<",\"backward_error\":"<<certificate.backward_error<<'}';
        solver_check(cusolverDnIRSInfosDestroy(infos));
        solver_check(cusolverDnIRSParamsDestroy(params));
    }
    std::cout<<"}\n";
    return 0;
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
