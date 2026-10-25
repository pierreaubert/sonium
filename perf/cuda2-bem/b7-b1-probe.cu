// Standalone benchmark: production chart formulas, optional derivative fusion,
// and bounded CPU preparation / GPU chart evaluation overlap. No backend API.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "bem_kernels.cu"
#include "b7-b1-generated.cuh"
using Pair=SoniumBemQuadraturePairC64;
using Sample=SoniumBemQuadratureSampleC64;
using Out=SoniumBemRegularPairOutF64;
using Clock=std::chrono::steady_clock;
#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while(0)
double elapsed(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Slot {
 Pair *hp=nullptr,*dp=nullptr; Sample *hs=nullptr,*ds=nullptr; Out *hv=nullptr,*hd=nullptr,*dv=nullptr,*dd=nullptr;
 cudaStream_t stream{}; bool pending=false; int generation=-1; size_t n,q;
 static size_t bytes(size_t n,size_t q) {return n*(sizeof(Pair)+q*sizeof(Sample)+2*sizeof(Out));}
 Slot(size_t count,size_t nodes):n(count),q(nodes) {
  CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  CHECK(cudaMallocHost(&hp,n*sizeof(Pair))); CHECK(cudaMallocHost(&hs,n*q*sizeof(Sample)));
  CHECK(cudaMallocHost(&hv,n*sizeof(Out))); CHECK(cudaMallocHost(&hd,n*sizeof(Out)));
  CHECK(cudaMalloc(&dp,n*sizeof(Pair))); CHECK(cudaMalloc(&ds,n*q*sizeof(Sample)));
  CHECK(cudaMalloc(&dv,n*sizeof(Out))); CHECK(cudaMalloc(&dd,n*sizeof(Out)));
 }
 ~Slot(){cudaStreamSynchronize(stream);cudaFree(dp);cudaFree(ds);cudaFree(dv);cudaFree(dd);cudaFreeHost(hp);cudaFreeHost(hs);cudaFreeHost(hv);cudaFreeHost(hd);cudaStreamDestroy(stream);}
};
// Seven-point degree-five triangle rule, normalized to unit area. Complete
// 1x or 4x affine subtriangles; no near/singular accuracy claim is made.
const double u7[7]={1./3,.059715871789770,.470142064105115,.470142064105115,.797426985353087,.101286507323456,.101286507323456};
const double v7[7]={1./3,.470142064105115,.059715871789770,.470142064105115,.101286507323456,.797426985353087,.101286507323456};
const double w7[7]={.225,.132394152788506,.132394152788506,.132394152788506,.125939180544827,.125939180544827,.125939180544827};
void prepare(Slot& s,int generation,bool mixed) {
 const std::array<std::array<double,6>,4> sub={{{0,0,.5,0,0,.5},{.5,0,1,0,.5,.5},{0,.5,.5,.5,0,1},{.5,0,.5,.5,0,.5}}};
 for(size_t i=0;i<s.n;++i) {
  // Every panel chart is distinct. Future batches change geometry, so the
  // pipeline does not rebuild an unchanged/shared far-panel chart gratuitously.
  const double scale=.75+.01*double((i+generation)%31);
  const double ox=2.*double(i%64)+.013*generation,oy=2.*double(i/64),oz=.003*generation;
  Pair p={};p.source_point[0]=ox+.21*scale+.01*std::sin(double(i+generation));p.source_point[1]=oy+.23*scale;p.source_point[2]=oz+.2*scale+.002*generation;
  p.source_normal[0]=.3;p.source_normal[1]=.4;p.source_normal[2]=std::sqrt(.75);p.sample_offset=i*s.q;p.sample_count=s.q;s.hp[i]=p;
  for(size_t j=0;j<s.q;++j){
   const auto tri=s.q==7?std::array<double,6>{0,0,1,0,0,1}:sub[(j/7)%4];
   const size_t t=j%7;Sample z={};
   const double jac=std::abs((tri[2]-tri[0])*(tri[5]-tri[1])-(tri[4]-tri[0])*(tri[3]-tri[1]));
   z.position[0]=ox+scale*(tri[0]+u7[t]*(tri[2]-tri[0])+v7[t]*(tri[4]-tri[0]));
   z.position[1]=oy+scale*(tri[1]+u7[t]*(tri[3]-tri[1])+v7[t]*(tri[5]-tri[1]));z.position[2]=oz;
   z.field_normal[2]=1.;z.edge_direction[0]=1.;z.weight=.5*w7[t]*jac*scale*scale;z.basis_weight=1.;z.kind=mixed?j%3:0;s.hs[i*s.q+j]=z;
  }
 }
}
void upload(Slot&s) {CHECK(cudaMemcpyAsync(s.dp,s.hp,s.n*sizeof(Pair),cudaMemcpyHostToDevice,s.stream));CHECK(cudaMemcpyAsync(s.ds,s.hs,s.n*s.q*sizeof(Sample),cudaMemcpyHostToDevice,s.stream));}
void launch(Slot&s,double k,bool combined) {
 unsigned grid=(s.n+127)/128;
 if(combined) probe_combined<<<grid,128,0,s.stream>>>(s.dp,s.ds,s.dd,s.dv,k,1.,s.n*s.q,s.n,0,1,0,1);
 else {
  sonium_bem_quadrature_pair_c64<<<grid,128,0,s.stream>>>(s.dp,s.ds,s.dv,k,1.,s.n*s.q,s.n,0,1,0,1);
  sonium_bem_quadrature_pair_c64_derivative<<<grid,128,0,s.stream>>>(s.dp,s.ds,s.dd,k,1.,s.n*s.q,s.n,0,1,0,1);
 }
 CHECK(cudaGetLastError());
}
void download(Slot&s){CHECK(cudaMemcpyAsync(s.hv,s.dv,s.n*sizeof(Out),cudaMemcpyDeviceToHost,s.stream));CHECK(cudaMemcpyAsync(s.hd,s.dd,s.n*sizeof(Out),cudaMemcpyDeviceToHost,s.stream));}
void wait(Slot&s){CHECK(cudaStreamSynchronize(s.stream));}
double relative(const std::vector<double>&a,const std::vector<double>&b){double num=0,den=0;for(size_t i=0;i<a.size();++i){num=std::hypot(num,a[i]-b[i]);den=std::hypot(den,b[i]);}return num/std::max(den,1e-300);}
std::vector<double> flat(const Out*p,size_t n){auto v=reinterpret_cast<const double*>(p);return {v,v+n*8};}
double checksum(Slot&s){double sum=0;for(size_t i=0;i<s.n;++i) sum+=s.hv[i].g.re+s.hd[i].e.im;return sum;}
int main(int argc,char**argv) try {
 bool smoke=argc>1&&std::string(argv[1])=="smoke";CHECK(cudaSetDevice(0));CHECK(cudaFree(0));
 std::cout<<std::setprecision(17)<<"{\"schema\":\"sonium.cuda2-bem.b7-b1-probe/v1\",\"fixture_recipe\":\"distinct translated/scaled complete panel charts; future batches change geometry\",\"rows\":[";bool comma=false;
 for(size_t n:smoke?std::vector<size_t>{64}:std::vector<size_t>{4096,65536})for(size_t q:smoke?std::vector<size_t>{28}:std::vector<size_t>{7,28})for(double k:smoke?std::vector<double>{.5}:std::vector<double>{.5,25.}) {
  Slot s(n,q);prepare(s,0,false);upload(s);launch(s,k,false);download(s);wait(s);auto bv=flat(s.hv,n),bd=flat(s.hd,n);
  launch(s,k,true);download(s);wait(s);double ve=relative(flat(s.hv,n),bv),de=relative(flat(s.hd,n),bd);if(ve>1e-12||de>1e-12)throw std::runtime_error("fusion parity");
  prepare(s,0,true);upload(s);launch(s,k,false);download(s);wait(s);auto mv=flat(s.hv,n),md=flat(s.hd,n);launch(s,k,true);download(s);wait(s);
  double mixed=std::max(relative(flat(s.hv,n),mv),relative(flat(s.hd,n),md));if(mixed>1e-12)throw std::runtime_error("regularized channel parity");
  const double h=1e-5*std::max(1.,k);launch(s,k+h,false);download(s);wait(s);auto plus=flat(s.hv,n);launch(s,k-h,false);download(s);wait(s);auto minus=flat(s.hv,n);for(size_t i=0;i<plus.size();++i)plus[i]=(plus[i]-minus[i])/(2*h);
  double fd=relative(plus,md);if(fd>1e-6)throw std::runtime_error("analytic derivative finite difference");
  prepare(s,0,false);upload(s);for(int w=0;w<3;++w){launch(s,k,false);launch(s,k,true);}wait(s);
  cudaFuncAttributes fa{},va{},da{};CHECK(cudaFuncGetAttributes(&fa,probe_combined));CHECK(cudaFuncGetAttributes(&va,sonium_bem_quadrature_pair_c64));CHECK(cudaFuncGetAttributes(&da,sonium_bem_quadrature_pair_c64_derivative));
  if(comma)std::cout<<',';comma=true;std::cout<<"{\"kind\":\"derivative_fusion\",\"pairs\":"<<n<<",\"samples_per_pair\":"<<q<<",\"k\":"<<k<<",\"value_error\":"<<ve<<",\"derivative_error\":"<<de<<",\"mixed_regularized_error\":"<<mixed<<",\"finite_difference_error\":"<<fd<<",\"registers\":["<<va.numRegs<<','<<da.numRegs<<','<<fa.numRegs<<"],\"local_bytes\":["<<va.localSizeBytes<<','<<da.localSizeBytes<<','<<fa.localSizeBytes<<"],\"device_bytes\":"<<Slot::bytes(n,q)<<",\"samples\":[";
  bool sc=false;for(int r=0;r<(smoke?1:3);++r)for(int t=0;t<(smoke?1:10);++t)for(int z=0;z<2;++z){bool fused=(r+t+z)%2;auto start=Clock::now();launch(s,k,fused);wait(s);double ms=elapsed(start);if(sc)std::cout<<',';sc=true;std::cout<<"{\"round\":"<<r<<",\"sample\":"<<t<<",\"arm\":\""<<(fused?"combined":"separate")<<"\",\"ms\":"<<ms<<'}';}std::cout<<"]}";
 }
 const size_t pn=2048,pq=28,batches=8,budget=64ull<<20,bytes=2*Slot::bytes(pn,pq);if(bytes>budget)throw std::runtime_error("double buffer budget");
 Slot a(pn,pq),b(pn,pq);
 auto pipeline=[&](bool overlap,std::vector<std::vector<double>>* capture=nullptr){
  double total=0;Slot* slots[2]={&a,&b};
  auto consume=[&](Slot&s){wait(s);total+=checksum(s);if(capture){auto values=flat(s.hv,s.n);auto deriv=flat(s.hd,s.n);values.insert(values.end(),deriv.begin(),deriv.end());(*capture)[s.generation]=std::move(values);}s.pending=false;};
  for(int i=0;i<batches;++i){Slot&s=*slots[overlap?i%2:0];if(s.pending)consume(s);prepare(s,i,false);upload(s);launch(s,5.,true);download(s);s.pending=true;s.generation=i;if(!overlap)consume(s);}
  for(Slot*s:slots)if(s->pending)consume(*s);return total;
 };
 std::vector<std::vector<double>> base_outputs(batches),candidate_outputs(batches);
 double bs=pipeline(false,&base_outputs),cs=pipeline(true,&candidate_outputs);
 double pe=std::abs(bs-cs)/std::max(std::abs(bs),1e-300),full_error=0;
 for(int i=0;i<batches;++i)full_error=std::max(full_error,relative(candidate_outputs[i],base_outputs[i]));
 if(pe>1e-12||full_error>1e-12)throw std::runtime_error("pipeline output parity");
 for(int w=0;w<3;++w){pipeline(false);pipeline(true);}
 if(comma)std::cout<<',';std::cout<<"{\"kind\":\"chart_pipeline\",\"pairs_per_batch\":"<<pn<<",\"samples_per_pair\":"<<pq<<",\"batches\":"<<batches<<",\"relative_checksum_error\":"<<pe<<",\"all_output_relative_error\":"<<full_error<<",\"baseline_active_slot_device_bytes\":"<<Slot::bytes(pn,pq)<<",\"candidate_active_slots_device_bytes\":"<<bytes<<",\"coexisting_explicit_device_bytes\":"<<bytes<<",\"coexisting_pinned_host_bytes\":"<<bytes<<",\"candidate_pinned_host_bytes\":"<<bytes<<",\"manual_device_budget_bytes\":"<<budget<<",\"samples\":[";
 bool sc=false;for(int r=0;r<(smoke?1:3);++r)for(int t=0;t<(smoke?1:10);++t)for(int z=0;z<2;++z){bool overlap=(r+t+z)%2;auto start=Clock::now();double sum=pipeline(overlap);double ms=elapsed(start);if(!std::isfinite(sum))throw std::runtime_error("nonfinite pipeline");if(sc)std::cout<<',';sc=true;std::cout<<"{\"round\":"<<r<<",\"sample\":"<<t<<",\"arm\":\""<<(overlap?"overlap":"serial")<<"\",\"ms\":"<<ms<<'}';}std::cout<<"]}]}\n";return 0;
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
